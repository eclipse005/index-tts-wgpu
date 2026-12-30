//! Pure-Rust multilingual text normalization, Japanese morphological segmentation,
//! pronunciation annotations, glossary, and token-budget segmentation.
//!
//! Covers IndexTTS-2.5 multilingual text normalization natively in pure Rust with
//! zero FST/NeMo/Python dependencies:
//! - `zh` / `zhen` / `zh/en` / `en/zh` / `yue` / `en` / `es` / `fr` / `pt` / `de` / `cs`:
//!   ported from `spoken-tn` (Apache-2.0)
//! - `it` / `ru`: conservative percent & km/h expansions from `spoken-tn`
//! - `ar`: pure-Rust Modern Standard Arabic normalizer (Western & Arabic-Indic digits)
//! - `ja`: pure-Rust Japanese normalizer + MeCab 102 memory-mapped segmenter (`INDEX_TTS_JA_DIC`
//!   or model dir, with built-in pure-Rust fallback when no dictionary is present)

pub mod ar;
mod common;
pub mod cs;
pub mod de;
pub mod en;
pub mod es;
pub mod fr;
pub mod ja;
pub mod ja_seg;
pub mod pt;
pub mod zh;

use anyhow::{bail, Context, Result};
use fancy_regex::Regex;
use std::collections::HashSet;
use std::path::Path;
use unicode_general_category::{get_general_category, GeneralCategory};
use unicode_normalization::UnicodeNormalization;

use crate::tiktoken::Tiktoken;
pub use self::ja_seg::discover_ja_dic_dir;
use self::ja_seg::JaSegmenter;

const PINYIN_TONE_PATTERN: &str = r"(?i)(?<![a-z])((?:[bpmfdtnlgkhjqxzcsryw]|[zcs]h)?(?:[aeiouüv]|[ae]i|u[aio]|ao|ou|i[aue]|[uüv]e|[uvü]ang?|uai|[aeiuv]n|[aeio]ng|ia[no]|i[ao]ng)|ng|er)([1-5])";
const NAME_PATTERN: &str = r"[\u4e00-\u9fff]+(?:[-·—][\u4e00-\u9fff]+){1,2}";
const TECH_TERM_PATTERN: &str = r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+";
const ENGLISH_CONTRACTION_PATTERN: &str =
    r"(?i)(what|where|who|which|how|t?here|it|s?he|that|this)'s";

/// Regex matching paired raw special-token blocks, standalone special tokens, or `<word|pron>`.
const PROTECTED_INPUT_PATTERN: &str =
    r"(?s)<\|(SPECIAL_TOKEN_\d+)\|>(?:(?!<\|\1\|>).)+<\|\1\|>|<\|SPECIAL_TOKEN_\d+\|>|<[^|>\n]+\|[^>\n]+>";

#[derive(Debug, Clone)]
pub enum GlossaryEntry {
    Shared(String),
    ByLang { zh: Option<String>, en: Option<String> },
}

struct GlossaryRule {
    term: String,
    entry: GlossaryEntry,
    re: regex::Regex,
}

pub struct TextNormalizer {
    ja_seg: JaSegmenter,
    glossary: Vec<GlossaryRule>,
    re_pron: Regex,
    re_protected_input: Regex,
    re_pinyin: Regex,
    re_name: Regex,
    re_tech: Regex,
    re_url: Regex,
    re_numeric_keep: Regex,
    re_contraction: Regex,
    re_email: Regex,
    re_h_space: Regex,
    re_tag: Regex,
    re_jqx_pinyin: Regex,
}

impl TextNormalizer {
    /// Load pure-Rust TN, discovering a MeCab dictionary only from `INDEX_TTS_JA_DIC`.
    pub fn load() -> Result<Self> {
        Self::load_with_model_dir(None)
    }

    /// Load pure-Rust TN plus optional MeCab dictionary discovery (`INDEX_TTS_JA_DIC`, then `model_dir`).
    pub fn load_with_model_dir(model_dir: Option<&Path>) -> Result<Self> {
        let ja_dic_dir = discover_ja_dic_dir(model_dir);
        Self::load_with_ja_dic(ja_dic_dir.as_deref())
    }

    /// Load pure-Rust TN with an explicit MeCab dictionary directory (if any).
    pub fn load_with_ja_dic(ja_dic_dir: Option<&Path>) -> Result<Self> {
        Ok(Self {
            ja_seg: JaSegmenter::load(ja_dic_dir),
            glossary: Vec::new(),
            re_pron: Regex::new(r"<([^|>\n]+)\|([^>\n]+)>")?,
            re_protected_input: Regex::new(PROTECTED_INPUT_PATTERN)?,
            re_pinyin: Regex::new(PINYIN_TONE_PATTERN)?,
            re_name: Regex::new(NAME_PATTERN)?,
            re_tech: Regex::new(TECH_TERM_PATTERN)?,
            re_url: Regex::new(r"(?i)(?:https?://|www\.)[^\s<>]+")?,
            re_numeric_keep: Regex::new(r"[\d０-９]+(?:[:.．:：,，][\d０-９]+)+")?,
            re_contraction: Regex::new(ENGLISH_CONTRACTION_PATTERN)?,
            re_email: Regex::new(r"^[a-zA-Z0-9]+@[a-zA-Z0-9]+\.[a-zA-Z]+$")?,
            re_h_space: Regex::new(r"\s*<H>\s*")?,
            re_tag: Regex::new(r"<\|([^|]+)\|>")?,
            re_jqx_pinyin: Regex::new(r"(?i)([jqx])[uü](n|e|an)*(\d)")?,
        })
    }

    pub fn has_ja_mecab_dict(&self) -> bool {
        self.ja_seg.has_mecab_dict()
    }

    /// True when `INDEX_TTS_JA_DIC` was explicitly set but could not be loaded.
    pub fn ja_dic_invalid_explicit(&self) -> bool {
        self.ja_seg.explicit_ja_dic_invalid()
    }

    /// Load glossary from YAML with full replacement semantics (like `load_glossary_from_yaml`).
    pub fn load_glossary_yaml(&mut self, path: &Path) -> Result<()> {
        if !path.is_file() {
            return Ok(());
        }
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("read glossary {}", path.display()))?;
        let mut parsed: Vec<(String, GlossaryEntry)> = Vec::new();
        let mut current_key: Option<String> = None;
        let mut zh_val: Option<String> = None;
        let mut en_val: Option<String> = None;
        let flush = |dst: &mut Vec<(String, GlossaryEntry)>,
                     k: &mut Option<String>,
                     zh: &mut Option<String>,
                     en: &mut Option<String>| {
            if let Some(key) = k.take() {
                dst.push((
                    key,
                    GlossaryEntry::ByLang {
                        zh: zh.take(),
                        en: en.take(),
                    },
                ));
            }
        };
        for raw in text.lines() {
            let uncommented = strip_yaml_comment(raw);
            let trimmed = uncommented.trim();
            if trimmed.is_empty() {
                continue;
            }
            let indented = uncommented.starts_with(' ') || uncommented.starts_with('\t');
            if !indented {
                flush(&mut parsed, &mut current_key, &mut zh_val, &mut en_val);
                if let Some((k, v)) = split_yaml_kv(trimmed) {
                    let key = unquote(k.trim());
                    if key.is_empty() {
                        continue;
                    }
                    if v.trim().is_empty() {
                        current_key = Some(key);
                    } else {
                        parsed.push((key, GlossaryEntry::Shared(unquote(v.trim()))));
                    }
                }
            } else if current_key.is_some() {
                if let Some((lk, lv)) = split_yaml_kv(trimmed) {
                    let v = unquote(lv.trim());
                    match lk.trim() {
                        "zh" => zh_val = Some(v),
                        "en" => en_val = Some(v),
                        _ => {}
                    }
                }
            }
        }
        flush(&mut parsed, &mut current_key, &mut zh_val, &mut en_val);
        self.replace_glossary(parsed);
        Ok(())
    }

    /// Incrementally add/update glossary entries (like Python `dict.update` / `load_glossary`).
    pub fn load_glossary(&mut self, entries: impl IntoIterator<Item = (String, GlossaryEntry)>) {
        for (term, entry) in entries {
            if term.is_empty() {
                continue;
            }
            if let Some(existing) = self.glossary.iter_mut().find(|r| r.term == term) {
                if let Some(re) = build_glossary_re(&term) {
                    existing.entry = entry;
                    existing.re = re;
                }
            } else if let Some(re) = build_glossary_re(&term) {
                self.glossary.push(GlossaryRule { term, entry, re });
            }
        }
        self.sort_glossary();
    }

    fn replace_glossary(&mut self, entries: Vec<(String, GlossaryEntry)>) {
        self.glossary.clear();
        self.load_glossary(entries);
    }

    fn sort_glossary(&mut self) {
        self.glossary
            .sort_by(|a, b| b.term.len().cmp(&a.term.len()).then_with(|| a.term.cmp(&b.term)));
    }

    pub fn save_glossary_yaml(&self, path: &Path) -> Result<()> {
        let mut out = String::new();
        for rule in &self.glossary {
            match &rule.entry {
                GlossaryEntry::Shared(s) => {
                    out.push_str(&format!("{}: {}\n", yaml_quote(&rule.term), yaml_quote(s)));
                }
                GlossaryEntry::ByLang { zh, en } => {
                    out.push_str(&format!("{}:\n", yaml_quote(&rule.term)));
                    if let Some(z) = zh {
                        out.push_str(&format!("  zh: {}\n", yaml_quote(z)));
                    }
                    if let Some(e) = en {
                        out.push_str(&format!("  en: {}\n", yaml_quote(e)));
                    }
                }
            }
        }
        std::fs::write(path, out).with_context(|| format!("write glossary {}", path.display()))
    }

    pub fn clean_chars(&self, text: &str, zh_dollar: bool) -> String {
        let s = text
            .replace("...", "…")
            .replace(",,,", "…")
            .replace("，，，", "…")
            .replace("……", "…");
        let mut out = String::with_capacity(s.len());
        for ch in s.chars() {
            match ch {
                '：' | '；' | ';' | '，' | '、' | ':' => out.push(','),
                '。' => out.push('.'),
                '！' => out.push('!'),
                '？' => out.push('?'),
                '\n' => out.push(' '),
                '·' | '—' | '～' | '~' => out.push('-'),
                '“' | '”' | '"' | '‘' | '’' | '（' | '）' | '(' | ')' | '《' | '》' | '【'
                | '】' | '[' | ']' | '「' | '」' => out.push('\''),
                '$' if zh_dollar => out.push('.'),
                // Arabic letters, tashkeel, and Arabic `،` `؛` `؟` are preserved untouched.
                _ => out.push(ch),
            }
        }
        out
    }

    fn use_chinese(&self, s: &str) -> bool {
        let has_zh = s.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
        let has_alpha = s.chars().any(|c| c.is_ascii_alphabetic());
        if has_zh || !has_alpha || fancy_is_match(&self.re_email, s) {
            return true;
        }
        fancy_is_match(&self.re_pinyin, s)
    }

    fn stash_protected(&self, text: &str) -> (String, Vec<(String, String)>) {
        let mut saved = Vec::new();
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        for m in fancy_matches(&self.re_protected_input, text) {
            if m.start() < last || m.end() > text.len() || !text.is_char_boundary(m.start()) || !text.is_char_boundary(m.end()) {
                continue;
            }
            out.push_str(&text[last..m.start()]);
            let key = pua_placeholder(saved.len());
            out.push_str(&key);
            saved.push((key, text[m.start()..m.end()].to_string()));
            last = m.end();
        }
        out.push_str(&text[last..]);
        (out, saved)
    }

    fn map_outside_protected<F>(&self, text: &str, mut f: F) -> String
    where
        F: FnMut(&str) -> String,
    {
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        for m in fancy_matches(&self.re_protected_input, text) {
            if m.start() < last || !text.is_char_boundary(m.start()) || !text.is_char_boundary(m.end()) {
                continue;
            }
            out.push_str(&f(&text[last..m.start()]));
            out.push_str(&text[m.start()..m.end()]);
            last = m.end();
        }
        if last < text.len() {
            out.push_str(&f(&text[last..]));
        }
        out
    }

    fn apply_glossary(&self, text: &str, lang: &str) -> String {
        if self.glossary.is_empty() {
            return text.to_string();
        }
        let mut out = text.to_string();
        for rule in &self.glossary {
            // Never match inside PUA protection sentinels.
            if rule.term.chars().any(is_placeholder_char) {
                continue;
            }
            let repl = match &rule.entry {
                GlossaryEntry::Shared(s) => s.as_str(),
                GlossaryEntry::ByLang { zh, en } => match lang {
                    "zh" => zh.as_deref().unwrap_or(rule.term.as_str()),
                    _ => en.as_deref().unwrap_or(rule.term.as_str()),
                },
            };
            if repl.chars().any(is_placeholder_char) {
                continue;
            }
            out = rule.re.replace_all(&out, regex::NoExpand(repl)).into_owned();
        }
        out
    }

    fn save_tech(&self, text: &str) -> (String, Vec<String>) {
        let url_ranges: Vec<(usize, usize)> = fancy_matches(&self.re_url, text)
            .into_iter()
            .map(|m| (m.start(), m.end()))
            .collect();
        let mut seen = HashSet::new();
        let mut terms = Vec::new();
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        for m in fancy_matches(&self.re_tech, text) {
            if m.start() < last || !text.is_char_boundary(m.start()) || !text.is_char_boundary(m.end()) {
                continue;
            }
            let in_url = url_ranges.iter().any(|&(s, e)| m.start() < e && m.end() > s);
            if in_url || is_weekday_range(m.as_str()) {
                continue;
            }
            out.push_str(&text[last..m.start()]);
            out.push_str(&m.as_str().replace('-', "<H>"));
            last = m.end();
            let s = m.as_str().to_string();
            if seen.insert(s.clone()) {
                terms.push(s);
            }
        }
        out.push_str(&text[last..]);
        (out, terms)
    }

    fn save_pinyin(&self, text: &str) -> (String, Vec<String>) {
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        for m in fancy_matches(&self.re_pinyin, text) {
            let s = m.as_str().to_string();
            if seen.insert(s.clone()) {
                list.push(s);
            }
        }
        let mut out = text.to_string();
        for (i, p) in list.iter().enumerate() {
            let tag = idx_to_alpha(i);
            out = out.replace(p, &format!("<pinyin_{tag}>"));
        }
        (out, list)
    }

    fn correct_pinyin(&self, p: &str) -> String {
        if !matches!(p.chars().next(), Some('j' | 'q' | 'x' | 'J' | 'Q' | 'X')) {
            return p.to_string();
        }
        self.re_jqx_pinyin
            .replace_all(p, "${1}v${2}${3}")
            .to_ascii_uppercase()
    }

    fn save_names(&self, text: &str) -> (String, Vec<String>) {
        let mut seen = HashSet::new();
        let mut list = Vec::new();
        for m in fancy_matches(&self.re_name, text) {
            let s = m.as_str().to_string();
            if seen.insert(s.clone()) {
                list.push(s);
            }
        }
        let mut out = text.to_string();
        for (i, n) in list.iter().enumerate() {
            let tag = idx_to_alpha(i);
            out = out.replace(n, &format!("<n_{tag}>"));
        }
        (out, list)
    }

    fn restore_tech(&self, text: &str, tech: &[String]) -> String {
        if tech.is_empty() {
            text.to_string()
        } else {
            self.re_h_space.replace_all(text, "-").into_owned()
        }
    }

    /// Normalize Chinese/English mixed text with content-based `use_chinese` routing.
    pub fn normalize(&self, raw: &str) -> String {
        let (protected, pron_ph) = self.stash_protected(raw);
        let pre = preprocess_unicode(&protected);
        let is_zh = self.use_chinese(&pre);
        let text = self
            .re_contraction
            .replace_all(&pre, "$1 is")
            .into_owned();
        let result = if is_zh {
            let text = self.apply_glossary(&text, "zh");
            let (t1, tech) = self.save_tech(text.trim_end());
            let (t2, pinyin) = self.save_pinyin(&t1);
            let (t3, names) = self.save_names(&t2);
            let mut result = zh::normalize_zh(&t3);
            for (i, n) in names.iter().enumerate() {
                result = result.replace(&format!("<n_{}>", idx_to_alpha(i)), n);
            }
            for (i, p) in pinyin.iter().enumerate() {
                result = result.replace(
                    &format!("<pinyin_{}>", idx_to_alpha(i)),
                    &self.correct_pinyin(p),
                );
            }
            let result = self.restore_tech(&result, &tech);
            self.clean_chars(&result, true)
        } else {
            let text = self.apply_glossary(&text, "en");
            let (t1, tech) = self.save_tech(&text);
            let result = en::normalize_en(&t1, |_| false, None);
            let result = self.restore_tech(&result, &tech);
            self.clean_chars(&result, false)
        };
        restore_stashed(result, pron_ph)
    }

    /// Language-aware pure-Rust normalization covering `zh`, `zhen`, `zh/en`, `en/zh`, `yue`,
    /// `en`, `es`, `fr`, `pt`, `de`, `cs`, `it`, `ru`, `ar`, and `ja` (plus regional tags such
    /// as `zh-CN`, `en-US`, `pt-BR`). Raw `<word|pron>` and `<|SPECIAL_TOKEN_N|>` spans are protected.
    pub fn normalize_for_lang(&self, raw: &str, lang: &str) -> String {
        let l = canonical_tn_lang(lang);
        if matches!(l, "zh" | "zhen" | "zh/en" | "en/zh" | "en") {
            return self.normalize(raw);
        }
        let (protected, pron_ph) = self.stash_protected(raw);
        let text = preprocess_unicode(&protected);
        let result = match l {
            "yue" => {
                let text = self.apply_glossary(&text, "zh");
                let (t1, tech) = self.save_tech(text.trim_end());
                let (t2, pinyin) = self.save_pinyin(&t1);
                let (t3, names) = self.save_names(&t2);
                let mut result = zh::normalize_yue(&t3);
                for (i, n) in names.iter().enumerate() {
                    result = result.replace(&format!("<n_{}>", idx_to_alpha(i)), n);
                }
                for (i, p) in pinyin.iter().enumerate() {
                    result = result.replace(
                        &format!("<pinyin_{}>", idx_to_alpha(i)),
                        &self.correct_pinyin(p),
                    );
                }
                let result = self.restore_tech(&result, &tech);
                self.clean_chars(&result, true)
            }
            "es" => {
                let text = self.apply_glossary(&text, "en");
                let (t1, tech) = self.save_tech(&text);
                let result = es::normalize_es(&t1);
                let result = self.restore_tech(&result, &tech);
                self.clean_chars(&result, false)
            }
            "fr" => {
                let text = self.apply_glossary(&text, "en");
                let (t1, tech) = self.save_tech(&text);
                let result = fr::normalize_fr(&t1);
                let result = self.restore_tech(&result, &tech);
                self.clean_chars(&result, false)
            }
            "pt" => {
                let text = self.apply_glossary(&text, "en");
                let (t1, tech) = self.save_tech(&text);
                let result = pt::normalize_pt(&t1);
                let result = self.restore_tech(&result, &tech);
                self.clean_chars(&result, false)
            }
            "de" => {
                let text = self.apply_glossary(&text, "en");
                let (t1, tech) = self.save_tech(&text);
                let result = de::normalize_de(&t1);
                let result = self.restore_tech(&result, &tech);
                self.clean_chars(&result, false)
            }
            "cs" => {
                let text = self.apply_glossary(&text, "en");
                let (t1, tech) = self.save_tech(&text);
                let result = cs::normalize_cs(&t1);
                let result = self.restore_tech(&result, &tech);
                self.clean_chars(&result, false)
            }
            "it" | "ru" => {
                let text = self.apply_glossary(&text, "en");
                let (t1, tech) = self.save_tech(&text);
                let result = normalize_conservative_percent_units(&t1, l);
                let result = self.restore_tech(&result, &tech);
                self.clean_chars(&result, false)
            }
            "ar" => {
                let text = self.apply_glossary(&text, "en");
                let (t1, tech) = self.save_tech(&text);
                self.restore_tech(&ar::normalize_ar(&t1), &tech)
            }
            "ja" => {
                let text = self.apply_glossary(&text, "zh");
                let (t1, tech) = self.save_tech(&text);
                let result = self.restore_tech(&ja::normalize_ja(&t1), &tech);
                self.clean_chars(&result, false)
            }
            _ => text,
        };
        restore_stashed(result, pron_ph)
    }

    /// Convert `<word|pron>` annotations to `<|SPECIAL_TOKEN_{1|2}|>PRON<|...|>` (or kana).
    pub fn apply_pronunciation_annotations(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len());
        let mut last = 0usize;
        for cap_res in self.re_pron.captures_iter(text) {
            let cap = match cap_res {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("[warn] pronunciation regex error: {e}");
                    continue;
                }
            };
            let (Some(m), Some(word), Some(pron)) = (cap.get(0), cap.get(1), cap.get(2)) else {
                continue;
            };
            if m.start() < last {
                continue;
            }
            let pron = pron.as_str().to_uppercase();
            out.push_str(&text[last..m.start()]);
            if is_kana(&pron) {
                out.push(' ');
                out.push_str(&pron);
                out.push(' ');
            } else {
                let has_zh = word.as_str().chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
                let tok = if has_zh {
                    "SPECIAL_TOKEN_2"
                } else {
                    "SPECIAL_TOKEN_1"
                };
                out.push_str(&format!("<|{tok}|>{pron}<|{tok}|>"));
            }
            last = m.end();
        }
        out.push_str(&text[last..]);
        out
    }

    /// Segment Japanese text outside `<|SPECIAL_TOKEN_N|>` and `<word|pron>` atomic spans.
    fn segment_ja_preserving_tags(&self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + text.len() / 3);
        let mut pos = 0usize;
        for m in fancy_matches(&self.re_protected_input, text) {
            if m.start() < pos || !text.is_char_boundary(m.start()) || !text.is_char_boundary(m.end()) {
                continue;
            }
            if m.start() > pos {
                out.push_str(&self.ja_seg.segment(&text[pos..m.start()]));
            }
            out.push_str(&text[m.start()..m.end()]);
            pos = m.end();
        }
        if pos < text.len() {
            out.push_str(&self.ja_seg.segment(&text[pos..]));
        }
        out
    }

    /// Full IndexTTS-2.5 text preprocessing (before segmentation).
    pub fn prepare_text(&self, text: &str, lang: &str, do_tn: bool) -> String {
        let l = canonical_tn_lang(lang);
        let mut t = if do_tn {
            self.normalize_for_lang(text, l)
        } else {
            let (protected, saved) = self.stash_protected(text);
            restore_stashed(preprocess_unicode(&protected), saved)
        };
        t = self.map_outside_protected(&t, |s| self.clean_chars(s, false));
        if matches!(l, "ja" | "zh" | "zhen" | "zh/en" | "en/zh" | "en") {
            t = self.map_outside_protected(&t, |s| s.to_lowercase());
        } else if l == "es" {
            t = self.map_outside_protected(&t, |s| s.to_uppercase());
        }
        // Segment JA before expanding `<word|pron>` so raw standalone special markers cannot
        // pair with newly generated annotation tags and expose pronunciation payloads to ja_seg.
        if l == "ja" {
            t = self.segment_ja_preserving_tags(&t);
        }
        t = self.apply_pronunciation_annotations(&t);
        // Only normalize tag casing on non-protected tag headers; inner special payloads are intact.
        self.re_tag
            .replace_all(&t, |caps: &fancy_regex::Captures<'_, str>| {
                let name = caps
                    .get(1)
                    .map(|m| m.as_str().to_uppercase())
                    .unwrap_or_default();
                format!("<|{name}|>")
            })
            .into_owned()
    }

    /// Split prepared text into token-budgeted segments, treating `max_tokens` as the caller
    /// per-segment cap (no hidden positional-capacity duplicate constant). Final segments are
    /// verified against `encode(lang_prefix + segment).len() <= max_tokens`.
    pub fn split_text_by_tokens(
        &self,
        tok: &Tiktoken,
        text: &str,
        max_tokens: usize,
        lang_prefix: &str,
    ) -> Result<Vec<String>> {
        self.split_text_by_tokens_with_limit(tok, text, max_tokens, lang_prefix, max_tokens)
    }

    /// Like `split_text_by_tokens`, additionally capping total segment length by
    /// `model_max_text_tokens` from `ModelCfg::max_text_tokens`.
    pub fn split_text_by_tokens_with_limit(
        &self,
        tok: &Tiktoken,
        text: &str,
        max_tokens: usize,
        lang_prefix: &str,
        model_max_text_tokens: usize,
    ) -> Result<Vec<String>> {
        let prefix_len = tok.encode(lang_prefix)?.len();
        let cap = max_tokens.min(model_max_text_tokens);
        if cap <= prefix_len {
            bail!(
                "max_tokens ({max_tokens}, model cap {model_max_text_tokens}) must exceed lang_prefix token length ({prefix_len})"
            );
        }
        let fits = |s: &str| -> Result<bool> {
            Ok(tok.encode(&format!("{lang_prefix}{s}"))?.len() <= cap)
        };
        if fits(text)? {
            return Ok(vec![text.to_string()]);
        }

        let mut atomic_pieces: Vec<(&str, bool)> = Vec::new();
        let mut pos = 0usize;
        for m in fancy_matches(&self.re_protected_input, text) {
            if m.start() < pos || !text.is_char_boundary(m.start()) || !text.is_char_boundary(m.end()) {
                continue;
            }
            if m.start() > pos {
                atomic_pieces.push((&text[pos..m.start()], false));
            }
            atomic_pieces.push((&text[m.start()..m.end()], true));
            pos = m.end();
        }
        if pos < text.len() {
            atomic_pieces.push((&text[pos..], false));
        }

        let mut chunks: Vec<String> = Vec::new();
        for (piece, atomic) in atomic_pieces {
            if atomic {
                if !fits(piece)? {
                    let n = tok.encode(&format!("{lang_prefix}{piece}"))?.len();
                    bail!("atomic span exceeds token budget {cap} (needs {n} tokens including prefix)");
                }
                chunks.push(piece.to_string());
                continue;
            }
            for part in split_after_sentence_punct(piece) {
                if part.is_empty() {
                    continue;
                }
                if fits(part)? {
                    chunks.push(part.to_string());
                    continue;
                }
                let mut current = String::new();
                for ch in part.chars() {
                    let mut cand = current.clone();
                    cand.push(ch);
                    if !current.is_empty() && !fits(&cand)? {
                        chunks.push(std::mem::take(&mut current));
                        let single = ch.to_string();
                        if !fits(&single)? {
                            bail!("single character {ch:?} exceeds token budget {cap} including prefix");
                        }
                        current = single;
                    } else {
                        current = cand;
                    }
                }
                if !current.is_empty() {
                    if !fits(&current)? {
                        bail!("character chunk exceeds token budget {cap} including prefix");
                    }
                    chunks.push(current);
                }
            }
        }

        let mut segments = Vec::new();
        let mut current = String::new();
        for chunk in chunks {
            let mut cand = current.clone();
            cand.push_str(&chunk);
            if !current.is_empty() && !fits(&cand)? {
                segments.push(std::mem::take(&mut current));
                current = chunk;
            } else {
                current = cand;
            }
        }
        if !current.is_empty() {
            segments.push(current);
        }
        for seg in &segments {
            if !fits(seg)? {
                bail!("final segment exceeds token budget {cap} including prefix");
            }
        }
        if segments.is_empty() {
            bail!("input text could not be split within token budget {cap}");
        }
        Ok(segments)
    }

    /// Low-VRAM pre-TN punctuation splitter: never breaks protected `<...>` spans, URLs,
    /// or numeric/time/decimal tokens (`14:30`, `3.14`, `2026.12.30`).
    pub fn split_text_by_punctuation(&self, text: &str, max_chars: usize) -> Vec<String> {
        let mut ranges: Vec<(usize, usize)> = Vec::new();
        for re in [&self.re_protected_input, &self.re_url, &self.re_numeric_keep] {
            for m in fancy_matches(re, text) {
                ranges.push((m.start(), m.end()));
            }
        }
        ranges.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::new();
        for (s, e) in ranges {
            if let Some(last) = merged.last_mut() {
                if s <= last.1 {
                    last.1 = last.1.max(e);
                    continue;
                }
            }
            merged.push((s, e));
        }
        let in_protected = |pos: usize| merged.iter().any(|&(s, e)| pos >= s && pos < e);

        let mut parts: Vec<&str> = Vec::new();
        let mut start = 0usize;
        for (i, ch) in text.char_indices() {
            let is_delim = matches!(
                ch,
                '，' | '。' | '！' | '？' | '、' | '；' | '：' | ',' | '.' | '!' | '?' | ';' | ':' | '،' | '؛' | '؟' | '\n'
            );
            if is_delim && !in_protected(i) {
                let end = i + ch.len_utf8();
                parts.push(&text[start..end]);
                start = end;
            }
        }
        if start < text.len() {
            parts.push(&text[start..]);
        }

        let mut segments = Vec::new();
        let mut current = String::new();
        for part in parts {
            if part.is_empty() {
                continue;
            }
            if current.chars().count() + part.chars().count() <= max_chars {
                current.push_str(part);
            } else {
                if !current.is_empty() {
                    segments.push(std::mem::take(&mut current));
                }
                current = part.to_string();
            }
        }
        if !current.is_empty() {
            segments.push(current);
        }
        segments
    }
}

fn canonical_tn_lang(lang: &str) -> &str {
    let trimmed = lang.trim();
    for (alias, code) in [
        ("zh-cn", "zh"),
        ("zh-tw", "zh"),
        ("zh-hans", "zh"),
        ("zh-hant", "zh"),
        ("cmn", "zh"),
        ("en-us", "en"),
        ("en-gb", "en"),
        ("en-au", "en"),
    ] {
        if trimmed.eq_ignore_ascii_case(alias) {
            return code;
        }
    }
    for (prefix, code) in [
        ("zh/en", "zh/en"),
        ("en/zh", "en/zh"),
        ("zhen", "zhen"),
        ("yue", "yue"),
        ("zh", "zh"),
        ("en", "en"),
        ("es", "es"),
        ("fr", "fr"),
        ("pt", "pt"),
        ("de", "de"),
        ("cs", "cs"),
        ("it", "it"),
        ("ru", "ru"),
        ("ar", "ar"),
        ("ja", "ja"),
    ] {
        if trimmed.eq_ignore_ascii_case(prefix) {
            return code;
        }
        let pb = prefix.as_bytes();
        let tb = trimmed.as_bytes();
        if tb.len() > pb.len() && tb[pb.len()] == b'-' && tb[..pb.len()].eq_ignore_ascii_case(pb) {
            return code;
        }
    }
    trimmed
}

fn normalize_conservative_percent_units(text: &str, language: &str) -> String {
    static RES: std::sync::OnceLock<(regex::Regex, regex::Regex, regex::Regex)> =
        std::sync::OnceLock::new();
    let (re_kmh, re_ru_kmh, re_pct) = RES.get_or_init(|| {
        (
            regex::Regex::new(r"(?i)\bkm/h\b").unwrap(),
            regex::Regex::new(r"(?i)\b(?:km/h|км/ч)\b").unwrap(),
            regex::Regex::new(r"(\d+(?:[,.]\d+)?)\s*%").unwrap(),
        )
    });
    let s = match language {
        "it" => {
            let a = re_kmh.replace_all(text, "chilometri all'ora");
            re_pct.replace_all(&a, "$1 per cento").into_owned()
        }
        "ru" => re_ru_kmh.replace_all(text, "километров в час").into_owned(),
        _ => text.to_string(),
    };
    common::collapse_ws(&s)
}

fn split_after_sentence_punct(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    for (i, ch) in text.char_indices() {
        if matches!(ch, '，' | '。' | '！' | '？' | '、' | '；' | '：' | ',' | '.' | '!' | '?' | ';' | ':' | '،' | '؛' | '؟' | '\n') {
            let end = i + ch.len_utf8();
            parts.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        parts.push(&text[start..]);
    }
    parts
}

fn fancy_matches<'t>(re: &Regex, text: &'t str) -> Vec<fancy_regex::Match<'t>> {
    let mut out = Vec::new();
    for item in re.find_iter(text) {
        match item {
            Ok(m) => out.push(m),
            Err(e) => eprintln!("[warn] TN regex backtrack/match error: {e}"),
        }
    }
    out
}

fn fancy_is_match(re: &Regex, text: &str) -> bool {
    match re.is_match(text) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("[warn] TN regex match error: {e}");
            false
        }
    }
}

/// Shared Unicode preprocessing run on already-stashed text before language TN:
/// NFC, all Unicode decimal digits -> ASCII digits, numeric fullwidth `：`/`．` -> `:`/`.`,
/// minus `−` -> `-`, and curly quotes -> straight quotes for contractions. Arabic letters,
/// tashkeel, and Arabic `،` `؛` `؟` pass through unchanged.
fn preprocess_unicode(text: &str) -> String {
    let nfc: String = text.nfc().collect();
    let chars: Vec<char> = nfc
        .chars()
        .map(|c| {
            let mapped = ascii_decimal_digit(c);
            match mapped {
                '\u{2019}' | '\u{2018}' => '\'',
                '\u{201C}' | '\u{201D}' => '"',
                '\u{2212}' => '-',
                other => other,
            }
        })
        .collect();
    let mut out = String::with_capacity(nfc.len());
    for (i, &ch) in chars.iter().enumerate() {
        let prev = i.checked_sub(1).and_then(|j| chars.get(j)).copied();
        let next = chars.get(i + 1).copied();
        let digit_neighbors = prev.is_some_and(|c| c.is_ascii_digit())
            && next.is_some_and(|c| c.is_ascii_digit());
        match ch {
            '：' if digit_neighbors => out.push(':'),
            '．' if digit_neighbors => out.push('.'),
            _ => out.push(ch),
        }
    }
    out
}

fn ascii_decimal_digit(c: char) -> char {
    if c.is_ascii() || get_general_category(c) != GeneralCategory::DecimalNumber {
        return c;
    }
    let mut first = c as u32;
    while let Some(prev) = first.checked_sub(1).and_then(char::from_u32) {
        if get_general_category(prev) != GeneralCategory::DecimalNumber {
            break;
        }
        first -= 1;
    }
    char::from_digit((c as u32 - first) % 10, 10).unwrap_or(c)
}

fn is_placeholder_char(c: char) -> bool {
    ('\u{E000}'..='\u{F8FF}').contains(&c)
}

fn pua_placeholder(mut n: usize) -> String {
    // Base-14 little-endian PUA digits delimited by U+E000 / U+E001: contains zero ASCII
    // letters, digits, or punctuation, so case conversion, TN, and glossary never touch it.
    let mut out = String::from("\u{E000}");
    loop {
        out.push(char::from_u32(0xE100 + (n % 14) as u32).unwrap_or('\u{E100}'));
        n /= 14;
        if n == 0 {
            break;
        }
    }
    out.push('\u{E001}');
    out
}

fn restore_stashed(mut text: String, saved: Vec<(String, String)>) -> String {
    for (key, val) in saved.into_iter().rev() {
        text = text.replace(&key, &val);
    }
    text
}

fn build_glossary_re(term: &str) -> Option<regex::Regex> {
    regex::Regex::new(&format!("(?i){}", regex::escape(term))).ok()
}

fn strip_yaml_comment(line: &str) -> &str {
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    let mut prev_ws = true;
    for (i, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            prev_ws = false;
            continue;
        }
        if double && ch == '\\' {
            escaped = true;
            prev_ws = false;
            continue;
        }
        if !double && ch == '\'' {
            single = !single;
        } else if !single && ch == '"' {
            double = !double;
        } else if !single && !double && ch == '#' && prev_ws {
            return &line[..i];
        }
        prev_ws = ch.is_whitespace();
    }
    line
}

fn split_yaml_kv(s: &str) -> Option<(&str, &str)> {
    let mut single = false;
    let mut double = false;
    let mut escaped = false;
    for (i, ch) in s.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if double && ch == '\\' {
            escaped = true;
            continue;
        }
        if !double && ch == '\'' {
            single = !single;
        } else if !single && ch == '"' {
            double = !double;
        } else if !single && !double && ch == ':' {
            return Some((&s[..i], &s[i + 1..]));
        }
    }
    None
}

fn unquote(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && t.starts_with('"') && t.ends_with('"') {
        let inner = &t[1..t.len() - 1];
        let mut out = String::with_capacity(inner.len());
        let mut chars = inner.chars().peekable();
        while let Some(c) = chars.next() {
            if c == '\\' {
                match chars.next() {
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some(other) => {
                        out.push('\\');
                        out.push(other);
                    }
                    None => out.push('\\'),
                }
            } else {
                out.push(c);
            }
        }
        out
    } else if t.len() >= 2 && t.starts_with('\'') && t.ends_with('\'') {
        t[1..t.len() - 1].replace("''", "'")
    } else {
        t.to_string()
    }
}

fn yaml_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(c),
        }
    }
    out.push('"');
    out
}

fn is_weekday_range(term: &str) -> bool {
    const DAYS: &[&str] = &["mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri", "sat", "sun"];
    let Some((a, b)) = term.split_once('-') else {
        return false;
    };
    let a = a.to_ascii_lowercase();
    let b = b.to_ascii_lowercase();
    DAYS.contains(&a.as_str()) && DAYS.contains(&b.as_str())
}

fn idx_to_alpha(mut n: usize) -> String {
    let mut out = String::new();
    loop {
        out.insert(0, (b'a' + (n % 26) as u8) as char);
        if n < 26 {
            break;
        }
        n = n / 26 - 1;
    }
    out
}

fn is_kana(s: &str) -> bool {
    !s.is_empty()
        && (s.chars().all(|c| ('\u{3040}'..='\u{309f}').contains(&c))
            || s.chars().all(|c| ('\u{30a0}'..='\u{30ff}').contains(&c)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn test_tn() -> TextNormalizer {
        TextNormalizer::load_with_ja_dic(None).expect("pure-Rust TN load")
    }

    fn temp_target_file(name: &str) -> PathBuf {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("target")
            .join(format!("tn-test-{}-{seq}-{name}", std::process::id()))
    }

    fn synthetic_tiktoken() -> (Tiktoken, PathBuf) {
        const B64: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        let mut content = String::new();
        for b in 0u8..=255 {
            let a = B64[(b >> 2) as usize] as char;
            let c = B64[((b & 3) << 4) as usize] as char;
            content.push_str(&format!("{a}{c}== {b}\n"));
        }
        let path = temp_target_file("vocab.tiktoken");
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, content).unwrap();
        let tok = Tiktoken::load_with_languages(&path, 99).unwrap();
        (tok, path)
    }

    #[test]
    fn unicode_preprocessing_digits_punctuation_quotes_and_arabic() {
        let pre = preprocess_unicode("２０２６年 ３.１４ ３．１４ １４：３０ −5");
        assert_eq!(pre, "2026年 3.14 3.14 14:30 -5");

        let tn = test_tn();
        let en = tn.normalize_for_lang("It’s where’s", "en").to_lowercase();
        assert!(en.contains("it is") && en.contains("where is"), "curly contraction failed: {en}");

        // Arabic-Indic digits, tashkeel, and Arabic punctuation survive preprocessing.
        let ar_src = "فكلُّها١٢٣٫٥٪، كَتَبَ؛ أَهذا؟";
        let ar_pre = preprocess_unicode(ar_src);
        assert!(ar_pre.contains('ُ') && ar_pre.contains('ّ') && ar_pre.contains('،') && ar_pre.contains('؛') && ar_pre.contains('؟'));

        let ar = tn.prepare_text("١٢٣٫٥٪ فكلُّها", "ar", true);
        assert!(!ar.chars().any(|c| c.is_ascii_digit() || ('\u{0660}'..='\u{0669}').contains(&c)), "ar digits left: {ar}");
        assert!(ar.contains("بالمئة") && ar.contains('ُ'), "ar percent/tashkeel missing: {ar}");

        let zh = tn.prepare_text("２０２６年", "zh", true);
        assert!(!zh.chars().any(|c| c.is_ascii_digit()), "fullwidth year not normalized: {zh}");
    }

    #[test]
    fn raw_special_tokens_preserved_across_languages_and_modes() {
        let tn = test_tn();
        let raw = "AbC<|SPECIAL_TOKEN_2|>KeepCase9中Xy<|SPECIAL_TOKEN_2|>Z<|SPECIAL_TOKEN_3|>";
        for lang in ["zh", "en", "ja", "es", "ar"] {
            for do_tn in [true, false] {
                let out = tn.prepare_text(raw, lang, do_tn);
                assert!(out.contains("<|SPECIAL_TOKEN_2|>KeepCase9中Xy<|SPECIAL_TOKEN_2|>"), "{lang} do_tn={do_tn}: {out}");
                assert!(out.contains("<|SPECIAL_TOKEN_3|>"), "{lang} standalone tag altered: {out}");
            }
        }
        let pron_norm = tn.normalize_for_lang("请<行|XING2>读", "zh");
        assert!(pron_norm.contains("<行|XING2>"), "pron annotation altered by TN: {pron_norm}");
        let ja_seg_out = tn.prepare_text("<行|xing2>と日本語", "ja", false);
        assert!(ja_seg_out.contains("<|SPECIAL_TOKEN_2|>XING2<|SPECIAL_TOKEN_2|>"), "pron payload lost: {ja_seg_out}");
    }

    #[test]
    fn tech_protection_skips_weekday_ranges_and_urls() {
        let tn = test_tn();
        let (protected, terms) = tn.save_tech("Mon-Fri GPT-5 https://example.com/foo-bar-baz");
        assert!(!terms.iter().any(|t| t == "Mon-Fri" || t.contains("example")), "bad tech terms: {terms:?}");
        assert!(protected.contains("Mon-Fri"));
        assert!(protected.contains("https://example.com/foo-bar-baz"));
        assert!(protected.contains("GPT<H>5"));

        let (mixed, _) = tn.save_tech("foo-bar https://example.com/foo-bar");
        assert_eq!(mixed, "foo<H>bar https://example.com/foo-bar");
    }

    #[test]
    fn en_mixed_routing_and_arabic_clean_chars() {
        let tn = test_tn();
        let mixed = tn.normalize_for_lang("Hello 2026年世界", "en");
        assert!(!mixed.chars().any(|c| c.is_ascii_digit()), "mixed EN+ZH did not route to zh TN: {mixed}");
        let pinyin_en = tn.normalize_for_lang("say xuan4", "en");
        assert!(pinyin_en.contains("XVAN4"), "EN+pinyin routing failed: {pinyin_en}");
        let pure = tn.prepare_text("It's $12.50 at 14:30 in 2026.", "en", true);
        assert!(pure.contains("it is") && !pure.chars().any(|c| c.is_ascii_digit()), "pure en regression: {pure}");

        let cleaned = tn.clean_chars("كَتَبَ：؛،、。！？“”（）—～· ،؛؟", false);
        for ch in ['：', '；', '，', '、', '。', '！', '？', '“', '”', '（', '）', '—', '～', '·'] {
            assert!(!cleaned.contains(ch), "clean_chars left {ch}: {cleaned}");
        }
        assert!(cleaned.contains('،') && cleaned.contains('؛') && cleaned.contains('؟') && cleaned.contains('َ'));
        let ar = tn.prepare_text("سعر ١٠元：تجربة！ ،؛؟", "ar", true);
        assert!(ar.contains('،') && ar.contains('؛') && ar.contains('؟'), "ar punctuation stripped: {ar}");
    }

    #[test]
    fn glossary_merge_replace_comments_escapes_and_literal_dollar() {
        let mut tn = test_tn();
        tn.load_glossary([
            ("old".to_string(), GlossaryEntry::Shared("OLDVAL".to_string())),
            ("TermA".to_string(), GlossaryEntry::Shared("first".to_string())),
        ]);
        tn.load_glossary([("TermA".to_string(), GlossaryEntry::Shared("second".to_string()))]);
        assert_eq!(tn.apply_glossary("old TermA", "en"), "OLDVAL second");

        let path1 = temp_target_file("g1.yaml");
        let path2 = temp_target_file("g2.yaml");
        std::fs::create_dir_all(path1.parent().unwrap()).unwrap();
        std::fs::write(
            &path1,
            concat!(
                "NVMe: N-V-M-E  # inline comment\n",
                "\"a:b\\\"q\\\\z\": \"price $1 # not comment\" # real comment\n",
                "multi:\n",
                "  zh: 中文读法 # c\n",
                "  en: en $1\n",
            ),
        )
        .unwrap();
        tn.load_glossary_yaml(&path1).unwrap();
        assert_eq!(tn.glossary.len(), 3, "load_glossary_yaml must replace, not append");
        let out = tn.apply_glossary("nvme A:B\"Q\\Z multi", "en");
        assert_eq!(out, "N-V-M-E price $1 # not comment en $1");
        let out_zh = tn.apply_glossary("multi", "zh");
        assert_eq!(out_zh, "中文读法");

        tn.save_glossary_yaml(&path2).unwrap();
        let mut tn2 = test_tn();
        tn2.load_glossary_yaml(&path2).unwrap();
        assert_eq!(tn2.apply_glossary("nvme A:B\"Q\\Z multi", "en"), out);
        assert_eq!(tn2.apply_glossary("multi", "zh"), "中文读法");

        // Glossary terms must never rewrite protected pronunciation/special payloads or PUA placeholders.
        tn2.load_glossary([
            ("XING2".to_string(), GlossaryEntry::Shared("SHOULD_NOT_TOUCH".to_string())),
            ("\u{E000}\u{E100}\u{E001}".to_string(), GlossaryEntry::Shared("BAD".to_string())),
        ]);
        let protected_out = tn2.normalize_for_lang("读<行|XING2>和<|SPECIAL_TOKEN_2|>XING2<|SPECIAL_TOKEN_2|>", "zh");
        assert!(protected_out.contains("<行|XING2>") && protected_out.contains("<|SPECIAL_TOKEN_2|>XING2<|SPECIAL_TOKEN_2|>"), "glossary collided with protected span: {protected_out}");
        let _ = std::fs::remove_file(path1);
        let _ = std::fs::remove_file(path2);
    }

    #[test]
    fn token_budget_rejects_small_budget_and_oversized_atomic() {
        let tn = test_tn();
        let (tok, path) = synthetic_tiktoken();
        let prefix = "<|zh|> "; // 1 special token + 1 space token = 2 tokens
        let prefix_len = tok.encode(prefix).unwrap().len();
        assert!(prefix_len > 0);
        assert!(tn.split_text_by_tokens(&tok, "abc", prefix_len, prefix).is_err());

        let atomic = "<|SPECIAL_TOKEN_2|>ABCDEFGHIJKLMNOPQRSTUVWXYZ<|SPECIAL_TOKEN_2|>";
        assert!(tn.split_text_by_tokens(&tok, atomic, prefix_len + 4, prefix).is_err());

        // '中' encodes as 3 byte tokens in the synthetic vocab, exceeding a 1-token content budget.
        assert!(tn.split_text_by_tokens(&tok, "中", prefix_len + 1, prefix).is_err());

        let segs = tn.split_text_by_tokens_with_limit(&tok, "hello world this is a longer sentence", prefix_len + 6, prefix, 20).unwrap();
        assert!(segs.len() > 1);
        for s in segs {
            assert!(tok.encode(&format!("{prefix}{s}")).unwrap().len() <= prefix_len + 6);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn low_vram_split_preserves_time_decimal_url_and_pron() {
        let tn = test_tn();
        let text = "上午14:30开会，详见https://example.com/a.b-c，值3.14与<going|G OW1>，结束。";
        let segs = tn.split_text_by_punctuation(text, 20);
        let joined = segs.concat();
        assert_eq!(joined, text);
        for s in &segs {
            assert!(!s.contains("14:3\n") && !s.ends_with("14:"), "split time: {s}");
        }
        let time_parts: Vec<&str> = segs.iter().map(|s| s.as_str()).collect();
        assert!(time_parts.iter().any(|s| s.contains("14:30")), "14:30 was split: {segs:?}");
        assert!(time_parts.iter().any(|s| s.contains("https://example.com/a.b-c")), "URL split: {segs:?}");
        assert!(time_parts.iter().any(|s| s.contains("<going|G OW1>")), "pron annotation split: {segs:?}");
        assert!(time_parts.iter().any(|s| s.contains("3.14")), "decimal split: {segs:?}");

        let text2 = "全角１４：３０と3,14を確認する文です。";
        let segs2 = tn.split_text_by_punctuation(text2, 8);
        assert_eq!(segs2.concat(), text2);
        assert!(segs2.iter().any(|s| s.contains("１４：３０")), "fullwidth time split: {segs2:?}");
        assert!(segs2.iter().any(|s| s.contains("3,14")), "comma decimal split: {segs2:?}");
    }

    #[test]
    fn standalone_marker_adjacent_to_generated_pron_pair_stays_atomic() {
        let tn = test_tn();
        let prepared = tn.prepare_text("<|SPECIAL_TOKEN_1|><going|G OW1>日本語です", "ja", true);
        assert!(
            prepared.contains("<|SPECIAL_TOKEN_1|>G OW1<|SPECIAL_TOKEN_1|>"),
            "raw standalone marker paired with generated pron tag: {prepared}"
        );

        let (tok, path) = synthetic_tiktoken();
        let pair = "<|SPECIAL_TOKEN_1|>G OW1<|SPECIAL_TOKEN_1|>";
        let text = format!("{} {pair} {}", "word ".repeat(6), "tail ".repeat(6));
        let segs = tn.split_text_by_tokens(&tok, &text, 20, "<|zh|> ").unwrap();
        assert_eq!(segs.concat(), text);
        for s in &segs {
            assert_eq!(s.matches("<|SPECIAL_TOKEN_1|>").count() % 2, 0, "pair split across budget boundary: {s:?}");
        }

        let spaced = tn.prepare_text("<|SPECIAL_TOKEN_1|>hello <going|G OW1>", "en", true);
        assert!(spaced.contains("<|SPECIAL_TOKEN_1|>G OW1<|SPECIAL_TOKEN_1|>"), "generated pair payload damaged: {spaced}");
        let segs2 = tn.split_text_by_tokens(&tok, &spaced, 22, "<|zh|> ").unwrap();
        assert_eq!(segs2.concat(), spaced);
        assert!(segs2.iter().any(|s| s.contains("<|SPECIAL_TOKEN_1|>G OW1<|SPECIAL_TOKEN_1|>")), "generated pair split under tight budget: {segs2:?}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn ported_european_tn_languages_regional_tags_and_utf8_safety() {
        let tn = test_tn();

        // FR
        let fr_out = tn.prepare_text("Le 15/11/2026 à 14:30, 250 € et 2,4 kg.", "fr", true);
        assert!(fr_out.contains("quinze novembre") && fr_out.contains("euros") && fr_out.contains("kilogrammes"), "fr: {fr_out}");
        assert!(!fr_out.chars().any(|c| c.is_ascii_digit()), "fr left digits: {fr_out}");

        // PT (including regional tag)
        let pt_out = tn.prepare_text("O pacote pesa 2,4 kg e custa R$ 12,50 em 14/03/2026.", "pt-BR", true);
        assert!(pt_out.contains("reais") && pt_out.contains("quilogramas"), "pt: {pt_out}");
        assert!(!pt_out.chars().any(|c| c.is_ascii_digit()), "pt left digits: {pt_out}");

        // DE (preserves German noun capitalization)
        let de_out = tn.prepare_text("Der Zug fährt um 14:30 Uhr ab bei −12 °C.", "de", true);
        assert!(de_out.contains("Der Zug") && de_out.contains("vierzehn Uhr dreißig") && de_out.contains("minus zwölf Grad Celsius"), "de: {de_out}");
        assert!(!de_out.chars().any(|c| c.is_ascii_digit()), "de left digits: {de_out}");

        // CS
        let cs_out = tn.prepare_text("Rohlík za 5,30 Kč, sleva 20%, s 20% slevou, voda 57 °C.", "cs", true);
        assert!(cs_out.contains("korun") && cs_out.contains("dvacet procent") && cs_out.contains("dvacetiprocentní slevou") && cs_out.contains("stupňů Celsia"), "cs: {cs_out}");
        assert!(!cs_out.chars().any(|c| c.is_ascii_digit()), "cs left digits: {cs_out}");

        // IT / RU conservative percent & km/h
        let it_out = tn.prepare_text("Velocità di 120 km/h, aumento del 15%.", "it", true);
        assert!(it_out.contains("chilometri all'ora") && it_out.contains("15 per cento"), "it: {it_out}");
        let ru_out = tn.prepare_text("Скорость 120 км/ч.", "ru", true);
        assert!(ru_out.contains("километров в час"), "ru: {ru_out}");

        // Multi-byte UTF-8 unknown lang must never panic in canonical_tn_lang.
        assert_eq!(canonical_tn_lang("a中b"), "a中b");
        assert_eq!(canonical_tn_lang("zh-CN"), "zh");
        assert_eq!(canonical_tn_lang("en-GB"), "en");

        // Idempotency across all newly ported languages.
        for (lang, text) in [
            ("fr", "Le 14/07/2026 à 18h30, 25% de 1 200 €."),
            ("pt", "Em 14/07/2026, 25% de R$ 1.200."),
            ("de", "Am 14.07.2026 um 18:30 Uhr, 12,5% von 38.000 €."),
            ("cs", "Verze 2.1.3, s 5 lidmi, 2 + 3 = 5."),
            ("it", "Velocità di 120 km/h, aumento del 15%."),
            ("ru", "Скорость 120 км/ч."),
        ] {
            let once = tn.prepare_text(text, lang, true);
            let twice = tn.prepare_text(&once, lang, true);
            assert_eq!(once, twice, "non-idempotent for {lang}: {once:?} -> {twice:?}");
        }
    }
}
