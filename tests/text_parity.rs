use anyhow::Result;
use index_tts_wgpu::config::Paths;
use index_tts_wgpu::golden;
use index_tts_wgpu::tiktoken::{lang_to_token, Tiktoken};
use index_tts_wgpu::tn::{discover_ja_dic_dir, TextNormalizer};
use std::path::PathBuf;

fn gdir() -> PathBuf {
    std::env::var_os("INDEX_TTS_GOLDEN")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(concat!(env!("CARGO_MANIFEST_DIR"), "/.golden")))
}

#[test]
fn pure_rust_multilingual_tn_and_tiktoken_match_golden() -> Result<()> {
    let paths = Paths::discover(None)?;
    let tok = Tiktoken::load(&paths.tokenizer)?;
    println!("tiktoken vocab size: {}", tok.vocab_size());

    // Pure-Rust TN requires no FSTs; only an optional MeCab dictionary for Japanese spacing.
    let explicit_ja_env = std::env::var_os("INDEX_TTS_JA_DIC").map(PathBuf::from);
    if let Some(ref dir) = explicit_ja_env {
        assert!(
            dir.is_dir(),
            "INDEX_TTS_JA_DIC explicitly set to nonexistent directory: {}",
            dir.display()
        );
        for name in ["sys.dic", "unk.dic", "matrix.bin", "char.bin"] {
            assert!(
                dir.join(name).is_file(),
                "INDEX_TTS_JA_DIC directory {} missing {name}",
                dir.display()
            );
        }
    }
    let ja_dic = discover_ja_dic_dir(paths.gpt.parent());
    println!("ja_dic: {ja_dic:?}");
    if let Some(ref explicit) = explicit_ja_env {
        assert_eq!(
            ja_dic.as_ref(),
            Some(explicit),
            "explicit INDEX_TTS_JA_DIC must be selected (never silently fall back to model dir or heuristic)"
        );
    }
    let tn = TextNormalizer::load_with_ja_dic(ja_dic.as_deref())?;
    assert!(
        !tn.ja_dic_invalid_explicit(),
        "explicit INDEX_TTS_JA_DIC failed to load as a valid MeCab 102 dictionary"
    );
    if explicit_ja_env.is_some() {
        assert!(
            tn.has_ja_mecab_dict(),
            "expected MeCab dict to load from explicit {ja_dic:?}"
        );
    }

    let text = "大家好，这是一段测试语音。";
    let lang = "ZH";
    let lang_prefix = format!("<|{}|> ", lang.to_ascii_lowercase());
    let prepared = tn.prepare_text(text, lang, true);
    println!("prepared: {prepared:?}");
    let segs = tn.split_text_by_tokens(&tok, &prepared, 120, &lang_prefix)?;
    assert_eq!(segs.len(), 1);
    let ids = tok.encode(&format!("{lang_prefix}{}", segs[0]))?;
    let want_ids: Vec<u32> = golden::read_npy(&gdir().join("text_ids.npy"))?
        .data
        .iter()
        .map(|&v| v as u32)
        .collect();
    assert_eq!(ids, want_ids, "text_ids mismatch");

    let want_lang = golden::read_npy(&gdir().join("lang_id.npy"))?.data[0] as u32;
    assert_eq!(lang_to_token(lang), want_lang, "lang_id mismatch");

    // Pronunciation annotations and special tags
    let ann = tn.prepare_text("请读<行|XING2>和<going|G OW1 . IH0 NG>。", "ZH", true);
    assert!(
        ann.contains("<|SPECIAL_TOKEN_2|>XING2<|SPECIAL_TOKEN_2|>"),
        "zh pron annotation failed: {ann}"
    );
    assert!(
        ann.contains("<|SPECIAL_TOKEN_1|>G OW1 . IH0 NG<|SPECIAL_TOKEN_1|>"),
        "en pron annotation failed: {ann}"
    );
    let ann_ids = tok.encode(&format!("<|zh|> {ann}"))?;
    assert!(ann_ids.iter().all(|&id| (id as usize) < tok.vocab_size()));

    // Raw special tokens keep inner case and payload in all modes.
    let raw_sp = tn.prepare_text("X<|SPECIAL_TOKEN_2|>MiXeD9中<|SPECIAL_TOKEN_2|>", "EN", true);
    assert!(
        raw_sp.contains("<|SPECIAL_TOKEN_2|>MiXeD9中<|SPECIAL_TOKEN_2|>"),
        "raw special payload changed: {raw_sp}"
    );

    // ZH pure-Rust TN (dates, currency, time, percent)
    let zh_norm = tn.prepare_text("今天是2026年12月29日14:30，售价99.5元，涨幅15.8%。", "ZH", true);
    println!("zh_norm: {zh_norm:?}");
    assert!(!zh_norm.chars().any(|c| c.is_ascii_digit()), "zh TN left digits: {zh_norm}");
    assert!(zh_norm.contains("年") && zh_norm.contains("月") && zh_norm.contains("点"), "zh date/time words missing: {zh_norm}");

    // YUE pure-Rust TN
    let yue_norm = tn.prepare_text("今日2026年12月30日，賣120蚊。", "YUE", true);
    println!("yue_norm: {yue_norm:?}");
    assert!(!yue_norm.chars().any(|c| c.is_ascii_digit()), "yue TN left digits: {yue_norm}");
    assert!(yue_norm.contains("年") && yue_norm.contains("一百二十蚊"), "yue expected words missing: {yue_norm}");

    // EN pure-Rust TN (contractions, currency, year, time)
    let en_norm = tn.prepare_text("It's $12.50 at 14:30 in 2026.", "EN", true);
    println!("en_norm: {en_norm:?}");
    assert!(!en_norm.chars().any(|c| c.is_ascii_digit()), "en TN left digits: {en_norm}");
    assert!(en_norm.contains("it is") && en_norm.contains("twelve"), "en expected words missing: {en_norm}");

    // ES pure-Rust TN (uppercase convention, euro, percent)
    let es_norm = tn.prepare_text("En 2026 cuesta 12,50 € con un 15%.", "ES", true);
    println!("es_norm: {es_norm:?}");
    assert!(!es_norm.chars().any(|c| c.is_ascii_digit()), "es TN left digits: {es_norm}");
    assert!(es_norm.contains("EUROS") && es_norm.contains("POR CIENTO"), "es expected words missing: {es_norm}");

    // AR pure-Rust TN (Arabic-Indic digits, percentage, currency, preserves tashkeel & ،؛؟)
    let ar_norm = tn.prepare_text("في ٢٠٢٦-١٢-٣٠ ارتفع السعر ١٥٫٨٪ إلى $12.50.", "AR", true);
    println!("ar_norm: {ar_norm:?}");
    assert!(
        !ar_norm.chars().any(|c| c.is_ascii_digit() || ('\u{0660}'..='\u{0669}').contains(&c)),
        "ar TN left digits: {ar_norm}"
    );
    assert!(ar_norm.contains("دولار") && ar_norm.contains("بالمئة"), "ar expected words missing: {ar_norm}");
    let ar_pure = tn.prepare_text("فكلُّها خياراتٌ اتَّخذتَها بنفسِك، كشخصٍ بالغٍ يتحمّلُ مسؤوليّتَه كاملةً", "AR", true);
    assert!(ar_pure.contains('،') && ar_pure.contains('ُ'), "arabic comma/tashkeel must be preserved: {ar_pure}");

    // JA pure-Rust TN + word segmentation
    let ja_norm = tn.prepare_text("今日は2026年12月30日14:30です。¥1,234で15.8%増。", "JA", true);
    println!("ja_norm: {ja_norm:?}");
    assert!(!ja_norm.chars().any(|c| c.is_ascii_digit()), "ja TN left digits: {ja_norm}");
    let ja_compact: String = ja_norm.chars().filter(|c| *c != ' ').collect();
    assert!(ja_norm.contains(' ') && ja_compact.contains("十四時三十分") && ja_compact.contains("年"), "ja segmentation/time words expected: {ja_norm}");

    // FR / PT / DE / CS / IT / RU pure-Rust TN (ported from spoken-tn)
    let fr_norm = tn.prepare_text("Versez 250 € le 15/11/2026 à 14:30.", "FR", true);
    assert!(!fr_norm.chars().any(|c| c.is_ascii_digit()) && fr_norm.contains("euros"), "fr TN failed: {fr_norm}");
    let pt_norm = tn.prepare_text("Custa R$ 12,50 e pesa 2,4 kg.", "PT", true);
    assert!(!pt_norm.chars().any(|c| c.is_ascii_digit()) && pt_norm.contains("reais"), "pt TN failed: {pt_norm}");
    let de_norm = tn.prepare_text("Der Zug fährt um 14:30 Uhr bei −12 °C.", "DE", true);
    assert!(!de_norm.chars().any(|c| c.is_ascii_digit()) && de_norm.contains("Der Zug"), "de TN failed: {de_norm}");
    let cs_norm = tn.prepare_text("Rohlík za 5,30 Kč, 20% sleva.", "CS", true);
    assert!(!cs_norm.chars().any(|c| c.is_ascii_digit()) && cs_norm.contains("korun"), "cs TN failed: {cs_norm}");
    let it_norm = tn.prepare_text("Velocità di 120 km/h, +15%.", "IT", true);
    assert!(it_norm.contains("chilometri all'ora") && it_norm.contains("per cento"), "it TN failed: {it_norm}");
    let ru_norm = tn.prepare_text("Скорость 120 км/ч.", "RU", true);
    assert!(ru_norm.contains("километров в час"), "ru TN failed: {ru_norm}");

    if tn.has_ja_mecab_dict() {
        let s = tn.prepare_text("翻訳ツールのおかげで外国のサイトもよく見るようになった。", "JA", true);
        println!("ja_mecab: {s:?}");
        assert_eq!(
            s,
            "翻訳 ツール の おかげ で 外国 の サイト も よく 見る よう に なっ た .",
            "MeCab unidic-lite spacing diverged from fugashi"
        );
        let s2 = tn.prepare_text("ちょうど 探しに行こうかなって 思っていたんだ。", "JA", true);
        assert_eq!(
            s2,
            "ちょうど 探し に 行こう か な って 思っ て い た ん だ .",
            "MeCab unidic-lite spacing (with existing spaces) diverged from fugashi"
        );
    }

    // Tech term hyphen protection & pinyin tone preservation
    let tech = tn.normalize("GPT-5是模型");
    println!("tech: {tech:?}");
    assert!(tech.contains("GPT-") && !tech.contains("减"), "tech protection failed: {tech}");
    let py = tn.normalize("拼音xuan4和ju1。");
    println!("pinyin: {py:?}");
    assert!(py.contains("XVAN4") && py.contains("JV1"), "pinyin protection failed: {py}");

    // Long text splitting stays within budget (ZH & AR punctuation)
    let long = "这是一段非常长的测试文本，用来验证分段逻辑是否能正确控制每段token数不超过预算限制。".repeat(8);
    let long_segs = tn.split_text_by_tokens(&tok, &long, 60, &lang_prefix)?;
    assert!(long_segs.len() > 1);
    for (i, s) in long_segs.iter().enumerate() {
        let l = tok.encode(&format!("{lang_prefix}{s}"))?.len();
        assert!(l <= 60, "seg {i} len {l} > 60");
    }
    let ar_long = "هذه جملة عربية طويلة، وهذه جملة أخرى؛ هل تعمل؟ ".repeat(10);
    let ar_segs = tn.split_text_by_tokens(&tok, &ar_long, 60, "<|ar|> ")?;
    assert!(ar_segs.len() > 1);
    for (i, s) in ar_segs.iter().enumerate() {
        let l = tok.encode(&format!("<|ar|> {s}"))?.len();
        assert!(l <= 60, "ar seg {i} len {l} > 60");
    }

    Ok(())
}
