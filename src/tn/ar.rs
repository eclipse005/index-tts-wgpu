// SPDX-License-Identifier: Apache-2.0
//! Pure-Rust Modern Standard Arabic (ar) text normalizer (zero FST/NeMo dependencies).
//!
//! Original pure-Rust implementation in this project (IndexTTS-wgpu pure-Rust TN wave),
//! licensed under Apache-2.0.
//!
//! Converts Western (`0-9`), Arabic-Indic (`٠-٩`), and Extended Arabic-Indic (`۰-۹`)
//! digits in dates, times, percentages, currencies, ranges, decimals, and integers
//! into spoken Arabic words while preserving Arabic letters, tashkeel, and RTL order.

use super::common::{collapse_ws, next_char, prev_char, replace_bounded};
use regex::{Captures, Regex};
use std::sync::OnceLock;

const AR_ONES: &[&str] = &[
    "صفر",
    "واحد",
    "اثنان",
    "ثلاثة",
    "أربعة",
    "خمسة",
    "ستة",
    "سبعة",
    "ثمانية",
    "تسعة",
    "عشرة",
    "أحد عشر",
    "اثنا عشر",
    "ثلاثة عشر",
    "أربعة عشر",
    "خمسة عشر",
    "ستة عشر",
    "سبعة عشر",
    "ثمانية عشر",
    "تسعة عشر",
];

const AR_TENS: &[&str] = &[
    "",
    "عشرة",
    "عشرون",
    "ثلاثون",
    "أربعون",
    "خمسون",
    "ستون",
    "سبعون",
    "ثمانون",
    "تسعون",
];

const AR_HUNDREDS: &[&str] = &[
    "",
    "مئة",
    "مئتان",
    "ثلاثمئة",
    "أربعمئة",
    "خمسمئة",
    "ستمئة",
    "سبعمئة",
    "ثمانمئة",
    "تسعمئة",
];

const AR_MONTHS: &[&str] = &[
    "",
    "يناير",
    "فبراير",
    "مارس",
    "أبريل",
    "مايو",
    "يونيو",
    "يوليو",
    "أغسطس",
    "سبتمبر",
    "أكتوبر",
    "نوفمبر",
    "ديسمبر",
];

fn normalize_ar_digits(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\u{0660}'..='\u{0669}' => {
                out.push((b'0' + (ch as u32 - 0x0660) as u8) as char);
            }
            '\u{06F0}'..='\u{06F9}' => {
                out.push((b'0' + (ch as u32 - 0x06F0) as u8) as char);
            }
            '\u{066B}' => out.push('.'),
            '\u{066C}' => {}
            '\u{066A}' => out.push('%'),
            _ => out.push(ch),
        }
    }
    out
}

/// Largest magnitude handled by the structured scale tables (trillions: q <= 999).
const AR_STRUCTURED_LIMIT: i128 = 1_000_000_000_000_000;

fn under_1000(n: i128) -> String {
    if !(0..1000).contains(&n) {
        // Defensive: never index AR_ONES/AR_TENS/AR_HUNDREDS out of bounds.
        return ar_int_to_words(n);
    }
    if n < 20 {
        return AR_ONES[n as usize].to_string();
    }
    if n < 100 {
        let (t, r) = ((n / 10) as usize, n % 10);
        return if r == 0 {
            AR_TENS[t].to_string()
        } else {
            format!("{} و{}", AR_ONES[r as usize], AR_TENS[t])
        };
    }
    let (h, r) = ((n / 100) as usize, n % 100);
    if r == 0 {
        AR_HUNDREDS[h].to_string()
    } else {
        format!("{} و{}", AR_HUNDREDS[h], under_1000(r))
    }
}

fn scale_group(q: i128, sg: &str, dual: &str, pl: &str, acc_sg: &str) -> String {
    match q {
        0 => String::new(),
        1 => sg.to_string(),
        2 => dual.to_string(),
        3..=10 => format!("{} {pl}", under_1000(q)),
        _ => format!("{} {acc_sg}", under_1000(q)),
    }
}

/// Convert an integer into Modern Standard Arabic words.
pub fn ar_int_to_words(n: i128) -> String {
    if n < 0 {
        let mag = n.unsigned_abs();
        if mag >= AR_STRUCTURED_LIMIT as u128 {
            return format!("سالب {}", ar_digits_to_words(&mag.to_string()));
        }
        return format!("سالب {}", ar_int_to_words(mag as i128));
    }
    if n == 0 {
        return AR_ONES[0].to_string();
    }
    if n < 1000 {
        return under_1000(n);
    }
    if n >= AR_STRUCTURED_LIMIT {
        // Beyond the 10^12 scale table (q would exceed 999): speak digit-by-digit.
        return ar_digits_to_words(&n.to_string());
    }

    let scales: &[(i128, &str, &str, &str, &str)] = &[
        (1_000_000_000_000, "تريليون", "تريليونان", "تريليونات", "تريليون"),
        (1_000_000_000, "مليار", "ملياران", "مليارات", "مليار"),
        (1_000_000, "مليون", "مليونان", "ملايين", "مليون"),
        (1_000, "ألف", "ألفان", "آلاف", "ألف"),
    ];
    let mut rem = n;
    let mut parts = Vec::new();
    for &(val, sg, dual, pl, acc_sg) in scales {
        let q = rem / val;
        if q > 0 {
            parts.push(scale_group(q, sg, dual, pl, acc_sg));
            rem %= val;
        }
    }
    if rem > 0 {
        parts.push(under_1000(rem));
    }
    parts.join(" و")
}

fn ar_digits_to_words(digits: &str) -> String {
    digits
        .chars()
        .filter_map(|c| c.to_digit(10).map(|d| AR_ONES[d as usize]))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Speak an integer part; values beyond `i128` fall back to digit-by-digit words.
fn ar_int_part_to_words(ip: &str) -> String {
    if ip.is_empty() {
        return AR_ONES[0].to_string();
    }
    match ip.parse::<i128>() {
        Ok(v) => ar_int_to_words(v),
        Err(_) if ip.bytes().all(|b| b.is_ascii_digit()) => ar_digits_to_words(ip),
        Err(_) => ip.to_string(),
    }
}

/// Convert a decimal/integer string (Western digits, no thousands commas) to Arabic words.
pub fn ar_decimal_to_words(raw: &str) -> String {
    let s = raw.trim().replace(',', "");
    let (neg, body) = match s.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, s.as_str()),
    };
    let head = if neg { "سالب " } else { "" };
    if let Some((ip, fp)) = body.split_once('.') {
        let int_words = ar_int_part_to_words(ip);
        let frac = fp.trim_end_matches('0');
        if frac.is_empty() {
            format!("{head}{int_words}")
        } else {
            format!("{head}{int_words} فاصلة {}", ar_digits_to_words(frac))
        }
    } else if body.parse::<i128>().is_ok()
        || (!body.is_empty() && body.bytes().all(|b| b.is_ascii_digit()))
    {
        format!("{head}{}", ar_int_part_to_words(body))
    } else {
        raw.to_string()
    }
}

/// Arabic currency unit forms: singular, dual (2), plural (3..=10), and 11+/default.
struct ArUnit {
    one: &'static str,
    two: &'static str,
    few: &'static str,
    many: &'static str,
}

const AR_USD: ArUnit = ArUnit {
    one: "دولار",
    two: "دولاران",
    few: "دولارات",
    many: "دولار",
};
const AR_CENT: ArUnit = ArUnit {
    one: "سنت",
    two: "سنتان",
    few: "سنتات",
    many: "سنت",
};
const AR_EUR: ArUnit = ArUnit {
    one: "يورو",
    two: "يوروان",
    few: "يوروات",
    many: "يورو",
};
const AR_GBP: ArUnit = ArUnit {
    one: "جنيه إسترليني",
    two: "جنيهان إسترلينيان",
    few: "جنيهات إسترلينية",
    many: "جنيه إسترليني",
};
const AR_PENNY: ArUnit = ArUnit {
    one: "بنس",
    two: "بنسان",
    few: "بنسات",
    many: "بنس",
};
const AR_SAR: ArUnit = ArUnit {
    one: "ريال سعودي",
    two: "ريالان سعوديان",
    few: "ريالات سعودية",
    many: "ريال سعودي",
};
const AR_HALALA: ArUnit = ArUnit {
    one: "هللة",
    two: "هللتان",
    few: "هللات",
    many: "هللة",
};
const AR_AED: ArUnit = ArUnit {
    one: "درهم إماراتي",
    two: "درهمان إماراتيان",
    few: "دراهم إماراتية",
    many: "درهم إماراتي",
};
const AR_FILS: ArUnit = ArUnit {
    one: "فلس",
    two: "فلسان",
    few: "فلوس",
    many: "فلس",
};
const AR_EGP: ArUnit = ArUnit {
    one: "جنيه مصري",
    two: "جنيهان مصريان",
    few: "جنيهات مصرية",
    many: "جنيه مصري",
};
const AR_PIASTRE: ArUnit = ArUnit {
    one: "قرش",
    two: "قرشان",
    few: "قروش",
    many: "قرش",
};

fn ar_unit_phrase(words: &str, value: Option<i128>, unit: &ArUnit) -> String {
    match value {
        // The Arabic dual already means "two", so it replaces the numeral.
        Some(2) => unit.two.to_string(),
        Some(3..=10) => format!("{words} {}", unit.few),
        Some(1) => format!("{words} {}", unit.one),
        _ => format!("{words} {}", unit.many),
    }
}

fn ar_currency_words(raw: &str, unit: &ArUnit, sub: &ArUnit) -> String {
    let clean = raw.replace(',', "");
    if let Some((ip, fp)) = clean.split_once('.') {
        let maj_val = ip.parse::<i128>().ok();
        let maj_phrase = ar_unit_phrase(&ar_int_part_to_words(ip), maj_val, unit);
        let mut frac = fp.to_string();
        let sub_val = if frac.len() <= 2 {
            while frac.len() < 2 {
                frac.push('0');
            }
            frac.parse::<i128>().ok()
        } else {
            return format!("{} {}", ar_decimal_to_words(&clean), unit.many);
        };
        match sub_val {
            Some(0) => maj_phrase,
            _ => {
                let sub_phrase = ar_unit_phrase(&ar_int_part_to_words(&frac), sub_val, sub);
                format!("{maj_phrase} و{sub_phrase}")
            }
        }
    } else {
        let v = clean.parse::<i128>().ok();
        ar_unit_phrase(&ar_int_part_to_words(&clean), v, unit)
    }
}

fn ar_num_boundary(s: &str, start: usize, end: usize) -> bool {
    let left_ok = prev_char(s, start).is_none_or(|c| !c.is_ascii_alphanumeric());
    let right_ok = next_char(s, end).is_none_or(|c| !c.is_ascii_alphanumeric());
    left_ok && right_ok
}

struct ArRes {
    iso_date: Regex,
    slash_date: Regex,
    time_hms: Regex,
    time_hm: Regex,
    pct_right: Regex,
    pct_left: Regex,
    usd_left: Regex,
    usd_right: Regex,
    eur_left: Regex,
    gbp_left: Regex,
    sar_right: Regex,
    aed_right: Regex,
    egp_right: Regex,
    range: Regex,
    decimal: Regex,
    int_tok: Regex,
}

fn ar_res() -> &'static ArRes {
    static R: OnceLock<ArRes> = OnceLock::new();
    R.get_or_init(|| ArRes {
        iso_date: Regex::new(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})").unwrap(),
        slash_date: Regex::new(r"(\d{1,2})/(\d{1,2})/(\d{4})").unwrap(),
        time_hms: Regex::new(r"(\d{1,2}):(\d{2}):(\d{2})").unwrap(),
        time_hm: Regex::new(r"(\d{1,2}):(\d{2})").unwrap(),
        pct_right: Regex::new(r"(-?\d+(?:,\d{3})*(?:\.\d+)?)\s*%").unwrap(),
        pct_left: Regex::new(r"%\s*(-?\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        usd_left: Regex::new(r"\$\s*(\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        usd_right: Regex::new(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*\$").unwrap(),
        eur_left: Regex::new(r"€\s*(\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        gbp_left: Regex::new(r"£\s*(\d+(?:,\d{3})*(?:\.\d+)?)").unwrap(),
        sar_right: Regex::new(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*ر\.س").unwrap(),
        aed_right: Regex::new(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*د\.إ").unwrap(),
        egp_right: Regex::new(r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*ج\.م").unwrap(),
        range: Regex::new(r"(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)").unwrap(),
        decimal: Regex::new(r"-?\d+(?:,\d{3})*\.\d+").unwrap(),
        int_tok: Regex::new(r"-?\d+(?:,\d{3})*").unwrap(),
    })
}

/// Normalize Arabic text by expanding numeric entities into Modern Standard Arabic words.
pub fn normalize_ar(text: &str) -> String {
    if text.is_empty() {
        return String::new();
    }
    let has_digit = text.chars().any(|c| {
        c.is_ascii_digit() || ('\u{0660}'..='\u{0669}').contains(&c) || ('\u{06F0}'..='\u{06F9}').contains(&c)
    });
    if !has_digit {
        return collapse_ws(text);
    }
    let r = ar_res();
    // Only normalize Arabic-Indic digits/separators into ASCII forms for parsing;
    // Arabic letters, tashkeel, and Arabic punctuation remain untouched.
    let mut s = normalize_ar_digits(&text.replace('\u{2212}', "-"));

    s = replace_bounded(&r.iso_date, &s, ar_num_boundary, |c: &Captures| {
        let y = c[1].parse::<i128>().unwrap_or(0);
        let m = c[2].parse::<usize>().unwrap_or(0);
        let d = c[3].parse::<i128>().unwrap_or(0);
        if (1..=12).contains(&m) && (1..=31).contains(&d) {
            format!("{} {} {}", ar_int_to_words(d), AR_MONTHS[m], ar_int_to_words(y))
        } else {
            c[0].to_string()
        }
    });
    s = replace_bounded(&r.slash_date, &s, ar_num_boundary, |c: &Captures| {
        let d = c[1].parse::<i128>().unwrap_or(0);
        let m = c[2].parse::<usize>().unwrap_or(0);
        let y = c[3].parse::<i128>().unwrap_or(0);
        if (1..=12).contains(&m) && (1..=31).contains(&d) {
            format!("{} {} {}", ar_int_to_words(d), AR_MONTHS[m], ar_int_to_words(y))
        } else {
            c[0].to_string()
        }
    });
    s = replace_bounded(&r.time_hms, &s, ar_num_boundary, |c: &Captures| {
        let h = c[1].parse::<i128>().unwrap_or(0);
        let m = c[2].parse::<i128>().unwrap_or(0);
        let sec = c[3].parse::<i128>().unwrap_or(0);
        if h <= 23 && m <= 59 && sec <= 59 {
            format!(
                "{} و{} دقيقة و{} ثانية",
                ar_int_to_words(h),
                ar_int_to_words(m),
                ar_int_to_words(sec)
            )
        } else {
            c[0].to_string()
        }
    });
    s = replace_bounded(&r.time_hm, &s, ar_num_boundary, |c: &Captures| {
        let h = c[1].parse::<i128>().unwrap_or(0);
        let m = c[2].parse::<i128>().unwrap_or(0);
        if h <= 23 && m <= 59 {
            if m == 0 {
                ar_int_to_words(h)
            } else {
                format!("{} و{} دقيقة", ar_int_to_words(h), ar_int_to_words(m))
            }
        } else {
            c[0].to_string()
        }
    });
    s = r
        .pct_right
        .replace_all(&s, |c: &Captures| format!("{} بالمئة", ar_decimal_to_words(&c[1])))
        .into_owned();
    s = r
        .pct_left
        .replace_all(&s, |c: &Captures| format!("{} بالمئة", ar_decimal_to_words(&c[1])))
        .into_owned();
    s = r
        .usd_left
        .replace_all(&s, |c: &Captures| {
            ar_currency_words(&c[1], &AR_USD, &AR_CENT)
        })
        .into_owned();
    s = r
        .usd_right
        .replace_all(&s, |c: &Captures| {
            ar_currency_words(&c[1], &AR_USD, &AR_CENT)
        })
        .into_owned();
    s = r
        .eur_left
        .replace_all(&s, |c: &Captures| {
            ar_currency_words(&c[1], &AR_EUR, &AR_CENT)
        })
        .into_owned();
    s = r
        .gbp_left
        .replace_all(&s, |c: &Captures| {
            ar_currency_words(&c[1], &AR_GBP, &AR_PENNY)
        })
        .into_owned();
    s = r
        .sar_right
        .replace_all(&s, |c: &Captures| {
            ar_currency_words(&c[1], &AR_SAR, &AR_HALALA)
        })
        .into_owned();
    s = r
        .aed_right
        .replace_all(&s, |c: &Captures| {
            ar_currency_words(&c[1], &AR_AED, &AR_FILS)
        })
        .into_owned();
    s = r
        .egp_right
        .replace_all(&s, |c: &Captures| {
            ar_currency_words(&c[1], &AR_EGP, &AR_PIASTRE)
        })
        .into_owned();
    s = replace_bounded(&r.range, &s, ar_num_boundary, |c: &Captures| {
        format!("{} إلى {}", ar_decimal_to_words(&c[1]), ar_decimal_to_words(&c[2]))
    });
    s = replace_bounded(&r.decimal, &s, ar_num_boundary, |c: &Captures| {
        ar_decimal_to_words(&c[0])
    });
    s = replace_bounded(&r.int_tok, &s, ar_num_boundary, |c: &Captures| {
        let raw = &c[0];
        // Read long zero-padded digit sequences (e.g. phone/code) and numbers beyond
        // the structured scale range (>= 10^15) digit-by-digit.
        let clean = raw.replace(',', "");
        let digits = clean.strip_prefix('-').unwrap_or(&clean);
        if (clean.len() > 1 && clean.starts_with('0')) || digits.len() > 15 {
            if clean.starts_with('-') {
                format!("سالب {}", ar_digits_to_words(digits))
            } else {
                ar_digits_to_words(digits)
            }
        } else {
            ar_decimal_to_words(&clean)
        }
    });
    collapse_ws(&s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arabic_cardinals_and_entities() {
        assert_eq!(ar_int_to_words(0), "صفر");
        assert_eq!(ar_int_to_words(25), "خمسة وعشرون");
        assert_eq!(ar_int_to_words(2026), "ألفان وستة وعشرون");
        assert_eq!(ar_int_to_words(1_000_005), "مليون وخمسة");
        assert_eq!(ar_int_to_words(-7), "سالب سبعة");

        let s = normalize_ar("في ٢٠٢٦-١٢-٣٠ ارتفع السعر ١٥٫٨٪ إلى $12.50.");
        assert!(!s.chars().any(|c| c.is_ascii_digit() || ('\u{0660}'..='\u{0669}').contains(&c)), "{s}");
        assert!(s.contains("ديسمبر"), "{s}");
        assert!(s.contains("بالمئة"), "{s}");
        assert!(s.contains("دولار"), "{s}");

        // Pure tashkeel text stays completely untouched.
        let pure = "فكلُّها خياراتٌ اتَّخذتَها بنفسِك، كشخصٍ بالغٍ يتحمّلُ مسؤوليّتَه كاملةً";
        assert_eq!(normalize_ar(pure), pure);
    }

    #[test]
    fn arabic_large_numbers_and_min_i128_do_not_panic() {
        let big = ar_int_to_words(1_000_000_000_000_000);
        assert_eq!(big, ar_digits_to_words("1000000000000000"));
        assert!(!big.chars().any(|c| c.is_ascii_digit()), "{big}");

        let huge = ar_int_to_words(1_000_000_000_000_000_000);
        assert_eq!(huge, ar_digits_to_words("1000000000000000000"));

        assert_eq!(
            normalize_ar("1000000000000000"),
            ar_digits_to_words("1000000000000000")
        );
        assert_eq!(
            normalize_ar("$1000000000000000"),
            format!("{} دولار", ar_digits_to_words("1000000000000000"))
        );
        for input in ["1000000000000000", "1000000000000000000", "$1000000000000000"] {
            let out = normalize_ar(input);
            assert!(!out.chars().any(|c| c.is_ascii_digit()), "{input} -> {out}");
            assert!(
                out.chars().any(|c| ('\u{0621}'..='\u{064A}').contains(&c)),
                "{input} -> {out}"
            );
        }

        let min_words = ar_int_to_words(i128::MIN);
        assert!(min_words.starts_with("سالب "), "{min_words}");
        assert!(!min_words.chars().any(|c| c.is_ascii_digit()), "{min_words}");
        assert_eq!(
            min_words,
            format!(
                "سالب {}",
                ar_digits_to_words(&i128::MIN.unsigned_abs().to_string())
            )
        );
    }

    #[test]
    fn arabic_under_1000_defensive_guard() {
        assert_eq!(under_1000(999), "تسعمئة وتسعة وتسعون");
        assert_eq!(under_1000(1000), "ألف");
        assert_eq!(
            under_1000(1_000_000_000_000_000),
            ar_digits_to_words("1000000000000000")
        );
    }

    #[test]
    fn arabic_currency_dual_and_plural() {
        assert_eq!(normalize_ar("$1"), "واحد دولار");
        assert_eq!(normalize_ar("$2"), "دولاران");
        assert_eq!(normalize_ar("$5"), "خمسة دولارات");
        assert_eq!(normalize_ar("$12"), "اثنا عشر دولار");
        assert_eq!(normalize_ar("$2.50"), "دولاران وخمسون سنت");
        assert_eq!(normalize_ar("$3.02"), "ثلاثة دولارات وسنتان");
        assert_eq!(normalize_ar("€2"), "يوروان");
    }

    #[test]
    fn arabic_preserves_tashkeel_and_punctuation() {
        let s = normalize_ar("مرحباً، العدد ١٢؛ هل؟ ٣٫٥٪");
        assert!(s.contains('،'), "{s}");
        assert!(s.contains('؛'), "{s}");
        assert!(s.contains('؟'), "{s}");
        assert!(!s
            .chars()
            .any(|c| c.is_ascii_digit() || ('\u{0660}'..='\u{0669}').contains(&c)));
        assert!(s.contains("اثنا عشر"), "{s}");
        assert_eq!(
            s,
            "مرحباً، العدد اثنا عشر؛ هل؟ ثلاثة فاصلة خمسة بالمئة"
        );
    }
}
