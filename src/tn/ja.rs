// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Japanese (ja) text normalizer (zero FST/NeMo dependencies).
//!
//! Original pure-Rust implementation in this project (IndexTTS-wgpu pure-Rust TN wave),
//! licensed under Apache-2.0.
//!
//! Expands Arabic and fullwidth digits inside dates, times, percentages, currencies,
//! ranges, decimals, and standalone integers into standard Japanese kanji/kana forms
//! matching IndexTTS-2.5's Japanese tokenizer distribution.

use super::common::{next_char, next_is_dot_alnum, prev_char, replace_bounded};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const JA_DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

/// Largest magnitude handled by the structured scale tables (兆: q <= 9999).
const JA_STRUCTURED_LIMIT: i128 = 10_000_000_000_000_000;

fn normalize_fw_digits(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_digit = false;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        let next_is_digit = chars
            .peek()
            .is_some_and(|c| c.is_ascii_digit() || ('０'..='９').contains(c));
        let mapped = match ch {
            '０'..='９' => (b'0' + (ch as u32 - '０' as u32) as u8) as char,
            '％' => '%',
            '￥' => '¥',
            '＄' => '$',
            // Fullwidth colon between digits (`１４：３０`) becomes ASCII `:` for time rules.
            '：' if prev_digit && next_is_digit => ':',
            '\u{2212}' => '-',
            _ => ch,
        };
        prev_digit = ch.is_ascii_digit() || ('０'..='９').contains(&ch);
        out.push(mapped);
    }
    out
}

fn under_10000(mut n: i128) -> String {
    if !(0..10_000).contains(&n) {
        // Defensive: never index JA_DIGITS out of bounds.
        return ja_int_to_words(n);
    }
    let mut out = String::new();
    let units = [(1000, '千'), (100, '百'), (10, '十')];
    for (val, ch) in units {
        let q = n / val;
        if q > 0 {
            if q > 1 {
                out.push(JA_DIGITS[q as usize]);
            }
            out.push(ch);
            n %= val;
        }
    }
    if n > 0 {
        out.push(JA_DIGITS[n as usize]);
    }
    out
}

/// Convert an integer into standard Japanese kanji numerals.
pub fn ja_int_to_words(n: i128) -> String {
    if n < 0 {
        let mag = n.unsigned_abs();
        if mag >= JA_STRUCTURED_LIMIT as u128 {
            return format!("マイナス{}", ja_digits_to_words(&mag.to_string()));
        }
        return format!("マイナス{}", ja_int_to_words(mag as i128));
    }
    if n == 0 {
        return "零".to_string();
    }
    if n >= JA_STRUCTURED_LIMIT {
        // Beyond 兆 (q would exceed 9999): read digit-by-digit.
        return ja_digits_to_words(&n.to_string());
    }
    let scales = [(1_000_000_000_000i128, '兆'), (100_000_000, '億'), (10_000, '万')];
    let mut rem = n;
    let mut out = String::new();
    for (val, ch) in scales {
        let q = rem / val;
        if q > 0 {
            out.push_str(&under_10000(q));
            out.push(ch);
            rem %= val;
        }
    }
    if rem > 0 {
        out.push_str(&under_10000(rem));
    }
    out
}

fn ja_digits_to_words(digits: &str) -> String {
    digits
        .chars()
        .filter_map(|c| c.to_digit(10).map(|d| JA_DIGITS[d as usize]))
        .collect()
}

fn ja_int_part_to_words(ip: &str) -> String {
    if ip.is_empty() {
        return "零".to_string();
    }
    match ip.parse::<i128>() {
        Ok(v) => ja_int_to_words(v),
        Err(_) if ip.bytes().all(|b| b.is_ascii_digit()) => ja_digits_to_words(ip),
        Err(_) => ip.to_string(),
    }
}

pub fn ja_decimal_to_words(raw: &str) -> String {
    let s = raw.trim().replace(',', "");
    let (neg, body) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.as_str()),
    };
    let head = if neg { "マイナス" } else { "" };
    if let Some((ip, fp)) = body.split_once('.') {
        let int_words = ja_int_part_to_words(ip);
        let frac = fp.trim_end_matches('0');
        if frac.is_empty() {
            format!("{head}{int_words}")
        } else {
            format!("{head}{int_words}点{}", ja_digits_to_words(frac))
        }
    } else if !body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()) {
        format!("{head}{}", ja_int_part_to_words(body))
    } else {
        raw.to_string()
    }
}

fn ja_num_boundary(s: &str, start: usize, end: usize) -> bool {
    let left_ok = prev_char(s, start).is_none_or(|c| !c.is_ascii_alphanumeric());
    let right_ok = next_char(s, end).is_none_or(|c| !c.is_ascii_alphanumeric());
    left_ok && right_ok
}

/// Integer-token boundary: also rejects the leading `3` of a decimal like `3.2g`
/// whose decimal match was rejected because of a trailing ASCII letter.
fn ja_int_boundary(s: &str, start: usize, end: usize) -> bool {
    ja_num_boundary(s, start, end) && !next_is_dot_alnum(s, end)
}

struct JaRes {
    iso_date: Regex,
    time_hms: Regex,
    time_hm: Regex,
    pct: Regex,
    yen_left: Regex,
    usd_left: Regex,
    eur_left: Regex,
    gbp_left: Regex,
    range: Regex,
    decimal: Regex,
    int_tok: Regex,
}

fn ja_res() -> &'static JaRes {
    static R: OnceLock<JaRes> = OnceLock::new();
    R.get_or_init(|| JaRes {
        iso_date: Regex::new(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})").unwrap(),
        time_hms: Regex::new(r"(\d{1,2}):(\d{2}):(\d{2})").unwrap(),
        time_hm: Regex::new(r"(\d{1,2}):(\d{2})").unwrap(),
        pct: Regex::new(r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*%").unwrap(),
        yen_left: Regex::new(r"¥\s*(\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        usd_left: Regex::new(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        eur_left: Regex::new(r"€\s*(\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        gbp_left: Regex::new(r"£\s*(\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        range: Regex::new(r"(\d+(?:\.\d+)?)\s*[-–—~〜～]\s*(\d+(?:\.\d+)?)").unwrap(),
        decimal: Regex::new(r"-?\d+(?:,\d{3})*\.\d+").unwrap(),
        int_tok: Regex::new(r"-?\d+(?:,\d{3})*").unwrap(),
    })
}

/// Normalize Japanese text by expanding numeric entities into natural Japanese kanji/kana forms.
pub fn normalize_ja(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let has_digit = text
        .chars()
        .any(|c| c.is_ascii_digit() || ('０'..='９').contains(&c));
    if !has_digit {
        return text.to_string();
    }
    let r = ja_res();
    let mut s = normalize_fw_digits(text);

    s = replace_bounded(&r.iso_date, &s, ja_num_boundary, |c: &Captures| {
        let y = c[1].parse::<i128>().unwrap_or(0);
        let m = c[2].parse::<i128>().unwrap_or(0);
        let d = c[3].parse::<i128>().unwrap_or(0);
        if (1..=12).contains(&m) && (1..=31).contains(&d) {
            format!("{}年{}月{}日", ja_int_to_words(y), ja_int_to_words(m), ja_int_to_words(d))
        } else {
            c[0].to_string()
        }
    });
    s = replace_bounded(&r.time_hms, &s, ja_num_boundary, |c: &Captures| {
        let h = c[1].parse::<i128>().unwrap_or(0);
        let m = c[2].parse::<i128>().unwrap_or(0);
        let sec = c[3].parse::<i128>().unwrap_or(0);
        if h <= 23 && m <= 59 && sec <= 59 {
            format!("{}時{}分{}秒", ja_int_to_words(h), ja_int_to_words(m), ja_int_to_words(sec))
        } else {
            c[0].to_string()
        }
    });
    s = replace_bounded(&r.time_hm, &s, ja_num_boundary, |c: &Captures| {
        let h = c[1].parse::<i128>().unwrap_or(0);
        let m = c[2].parse::<i128>().unwrap_or(0);
        if h <= 23 && m <= 59 {
            if m == 0 {
                format!("{}時", ja_int_to_words(h))
            } else {
                format!("{}時{}分", ja_int_to_words(h), ja_int_to_words(m))
            }
        } else {
            c[0].to_string()
        }
    });
    s = r
        .pct
        .replace_all(&s, |c: &Captures| format!("{}パーセント", ja_decimal_to_words(&c[1])))
        .into_owned();
    s = r
        .yen_left
        .replace_all(&s, |c: &Captures| format!("{}円", ja_decimal_to_words(&c[1])))
        .into_owned();
    s = r
        .usd_left
        .replace_all(&s, |c: &Captures| format!("{}ドル", ja_decimal_to_words(&c[1])))
        .into_owned();
    s = r
        .eur_left
        .replace_all(&s, |c: &Captures| format!("{}ユーロ", ja_decimal_to_words(&c[1])))
        .into_owned();
    s = r
        .gbp_left
        .replace_all(&s, |c: &Captures| format!("{}ポンド", ja_decimal_to_words(&c[1])))
        .into_owned();
    s = replace_bounded(&r.range, &s, ja_num_boundary, |c: &Captures| {
        format!("{}から{}", ja_decimal_to_words(&c[1]), ja_decimal_to_words(&c[2]))
    });
    s = replace_bounded(&r.decimal, &s, ja_num_boundary, |c: &Captures| {
        ja_decimal_to_words(&c[0])
    });
    s = replace_bounded(&r.int_tok, &s, ja_int_boundary, |c: &Captures| {
        let clean = c[0].replace(',', "");
        if clean.len() > 1 && clean.starts_with('0') {
            ja_digits_to_words(&clean)
        } else {
            ja_decimal_to_words(&clean)
        }
    });
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn japanese_cardinals_and_entities() {
        assert_eq!(ja_int_to_words(0), "零");
        assert_eq!(ja_int_to_words(10), "十");
        assert_eq!(ja_int_to_words(123), "百二十三");
        assert_eq!(ja_int_to_words(2026), "二千二十六");
        assert_eq!(ja_int_to_words(12_345), "一万二千三百四十五");
        assert_eq!(ja_int_to_words(-3), "マイナス三");

        let s = normalize_ja("今日は2026年12月30日です。¥1,234で15.8％増。");
        assert_eq!(s, "今日は二千二十六年十二月三十日です。千二百三十四円で十五点八パーセント増。");
        let t = normalize_ja("14:30に$12.50払った。");
        assert_eq!(t, "十四時三十分に十二点五ドル払った。");
    }

    #[test]
    fn japanese_large_numbers_and_min_i128_do_not_panic() {
        let big = ja_int_to_words(10_000_000_000_000_000);
        assert_eq!(big, ja_digits_to_words("10000000000000000"));
        assert!(!big.chars().any(|c| c.is_ascii_digit()), "{big}");

        let huge = normalize_ja("100000000000000000000");
        assert_eq!(huge, ja_digits_to_words("100000000000000000000"));
        assert!(!huge.chars().any(|c| c.is_ascii_digit()), "{huge}");

        let min_words = ja_int_to_words(i128::MIN);
        assert!(min_words.starts_with("マイナス"), "{min_words}");
        assert!(!min_words.chars().any(|c| c.is_ascii_digit()), "{min_words}");
        assert_eq!(
            min_words,
            format!(
                "マイナス{}",
                ja_digits_to_words(&i128::MIN.unsigned_abs().to_string())
            )
        );
    }

    #[test]
    fn japanese_under_10000_defensive_guard() {
        assert_eq!(under_10000(9999), "九千九百九十九");
        assert_eq!(under_10000(10_000), "一万");
        assert_eq!(
            under_10000(10_000_000_000_000_000),
            ja_digits_to_words("10000000000000000")
        );
    }

    #[test]
    fn japanese_ascii_unit_suffixes_are_not_half_converted() {
        assert_eq!(normalize_ja("3.2g"), "3.2g");
        assert_eq!(normalize_ja("10km"), "10km");
        assert_eq!(normalize_ja("5G"), "5G");
        // Plain fullwidth decimals still convert when no ASCII unit letter follows.
        assert_eq!(normalize_ja("３.２"), "三点二");
    }

    #[test]
    fn japanese_times_with_ascii_and_fullwidth_colon() {
        assert_eq!(normalize_ja("14:30"), "十四時三十分");
        assert_eq!(normalize_ja("１４：３０"), "十四時三十分");
        assert_eq!(normalize_ja("１４：３０に会う"), "十四時三十分に会う");
        assert_eq!(normalize_ja("9:00"), "九時");
    }
}
