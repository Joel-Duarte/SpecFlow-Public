use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use chrono::{DateTime, Datelike, Duration, NaiveDate, Utc, Weekday};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "state", content = "value", rename_all = "snake_case")]
pub enum ArgValueState<T = Value> {
    Known(T),
    InferredFromContext(T),
    Predicted(T),
    Ambiguous(Vec<T>),
    Missing,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ExtractedSlots {
    pub location: Option<String>,
    pub retracted_locations: Vec<String>,
    pub date: Option<String>,
    pub range: Option<String>,
    pub time: Option<String>,
    #[serde(default)]
    pub end_time: Option<String>,
    pub recipient: Option<String>,
    pub subject: Option<String>,
    pub body: Option<String>,
    #[serde(default)]
    pub units: Option<String>,
    #[serde(default)]
    pub person_name: Option<String>,
    #[serde(default)]
    pub email_from: Option<String>,
    #[serde(default)]
    pub unread_only: bool,
    #[serde(default)]
    pub search_query: Option<String>,
    #[serde(default)]
    pub folder: Option<String>,
    #[serde(default)]
    pub origin: Option<String>,
    #[serde(default)]
    pub destination: Option<String>,
    #[serde(default)]
    pub cabin: Option<String>,
    #[serde(default)]
    pub max_price: Option<f64>,
    #[serde(default)]
    pub expression: Option<String>,
    #[serde(default)]
    pub unit_value: Option<f64>,
    #[serde(default)]
    pub from_unit: Option<String>,
    #[serde(default)]
    pub to_unit: Option<String>,
    #[serde(default)]
    pub event_title: Option<String>,
    #[serde(default)]
    pub attendees: Vec<String>,
    #[serde(default)]
    pub in_stock_only: bool,
    #[serde(default)]
    pub identifier_token: Option<String>,
    pub negated: bool,
    pub had_correction: bool,
    pub correction_count: usize,
}

pub fn normalize_for_match(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        let folded = match ch {
            'á' | 'à' | 'â' | 'ã' | 'ä' | 'Á' | 'À' | 'Â' | 'Ã' | 'Ä' => 'a',
            'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
            'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
            'ó' | 'ò' | 'ô' | 'õ' | 'ö' | 'Ó' | 'Ò' | 'Ô' | 'Õ' | 'Ö' => 'o',
            'ú' | 'ù' | 'û' | 'ü' | 'Ú' | 'Ù' | 'Û' | 'Ü' => 'u',
            'ç' | 'Ç' => 'c',
            'ñ' | 'Ñ' => 'n',
            _ => ch.to_ascii_lowercase(),
        };
        out.push(folded);
    }
    out
}

pub fn tokenize_words(normalized: &str) -> Vec<&str> {
    normalized
        .split(|c: char| !c.is_alphanumeric() && c != '@' && c != '.' && c != '-' && c != '_')
        .map(|tok| tok.trim_matches(|c: char| c == '.' || c == '-' || c == '_'))
        .filter(|tok| !tok.is_empty())
        .collect()
}

const HARD_NEGATION_PHRASES: &[&str] = &[
    "never mind",
    "nevermind",
    "don't",
    "dont",
    "do not",
    "cancel",
    "forget it",
    "stop",
    "scratch that",
    "no thanks",
    "skip it",
    "esquece",
    "cancela",
    "cancelar",
    "nao quero",
    "deixa para la",
    "deixa pra la",
    "nao facas",
    "nao faz",
    "nao precisa",
    "nao envies",
    "nao manda",
];

const CORRECTION_MARKERS: &[&str] = &[
    "actually",
    "wait",
    "i mean",
    "instead",
    "sorry",
    "make that",
    "na verdade",
    "espera",
    "afinal",
    "quer dizer",
    "em vez de",
];

const KNOWN_CITIES: &[(&str, &str)] = &[
    ("new york", "New York"),
    ("nova iorque", "New York"),
    ("nova york", "New York"),
    ("san francisco", "San Francisco"),
    ("los angeles", "Los Angeles"),
    ("san diego", "San Diego"),
    ("sao paulo", "São Paulo"),
    ("porto", "Porto"),
    ("lisbon", "Lisbon"),
    ("lisboa", "Lisbon"),
    ("london", "London"),
    ("londres", "London"),
    ("madrid", "Madrid"),
    ("madri", "Madrid"),
    ("paris", "Paris"),
    ("berlin", "Berlin"),
    ("berlim", "Berlin"),
    ("tokyo", "Tokyo"),
    ("toquio", "Tokyo"),
    ("faro", "Faro"),
    ("coimbra", "Coimbra"),
    ("braga", "Braga"),
    ("portland", "Portland"),
    ("springfield", "Springfield"),
    ("seattle", "Seattle"),
    ("boston", "Boston"),
    ("chicago", "Chicago"),
    ("denver", "Denver"),
    ("austin", "Austin"),
    ("miami", "Miami"),
    ("atlanta", "Atlanta"),
    ("toronto", "Toronto"),
    ("dublin", "Dublin"),
    ("amsterdam", "Amsterdam"),
    ("zurich", "Zurich"),
    ("rome", "Rome"),
    ("sydney", "Sydney"),
    ("singapore", "Singapore"),
    ("dallas", "Dallas"),
    ("phoenix", "Phoenix"),
    ("philadelphia", "Philadelphia"),
    ("houston", "Houston"),
    ("vancouver", "Vancouver"),
    ("barcelona", "Barcelona"),
    ("milan", "Milan"),
    ("vienna", "Vienna"),
    ("prague", "Prague"),
    ("stockholm", "Stockholm"),
    ("oslo", "Oslo"),
    ("montreal", "Montreal"),
    ("minneapolis", "Minneapolis"),
];

const IATA_CODES: &[&str] = &[
    "sfo", "jfk", "bos", "sea", "lax", "ord", "den", "lhr", "lis", "opo", "cdg", "mia", "atl",
    "aus", "dfw", "yyz", "ams", "fra", "mad", "bcn", "ewr", "pdx", "phx", "iah",
];

const KNOWN_FOLDERS: &[&str] = &[
    "documents",
    "downloads",
    "finance",
    "projects",
    "receipts",
    "reports",
    "notes",
    "work",
    "personal",
    "desktop",
    "archive",
    "shared",
    "legal",
    "engineering",
    "marketing",
    "sales",
    "contracts",
    "invoices",
    "handbook",
    "taxes",
];

const LOCATION_STOPWORDS: &[&str] = &[
    "the",
    "a",
    "an",
    "my",
    "your",
    "our",
    "today",
    "tomorrow",
    "yesterday",
    "next",
    "this",
    "that",
    "here",
    "there",
    "now",
    "hoje",
    "amanha",
    "ontem",
    "proximo",
    "proxima",
    "meu",
    "minha",
    "seu",
    "sua",
    "um",
    "uma",
    "o",
    "os",
    "as",
    "que",
    "email",
    "emails",
    "mail",
    "inbox",
    "calendar",
    "weather",
    "tempo",
    "clima",
    "reuniao",
    "agenda",
    "meeting",
    "meetings",
    "event",
    "events",
    "monday",
    "tuesday",
    "wednesday",
    "thursday",
    "friday",
    "saturday",
    "sunday",
    "segunda",
    "terca",
    "quarta",
    "quinta",
    "sexta",
    "sabado",
    "domingo",
    "documents",
    "downloads",
    "finance",
    "projects",
    "receipts",
    "reports",
    "notes",
    "work",
    "personal",
    "desktop",
    "archive",
    "shared",
    "legal",
    "engineering",
    "marketing",
    "sales",
    "contracts",
    "invoices",
    "handbook",
    "taxes",
    "folder",
    "directory",
    "file",
    "files",
    "document",
    "fahrenheit",
    "celsius",
    "kelvin",
    "metric",
    "imperial",
    "miles",
    "kilometers",
    "meters",
    "feet",
    "pounds",
    "kilograms",
    "grams",
    "ounces",
    "liters",
    "gallons",
    "stock",
    "detail",
    "details",
    "summary",
    "budget",
    "total",
    "english",
    "portuguese",
    "unread",
    "recent",
    "contact",
    "contacts",
    "phone",
    "number",
    "address",
    "flight",
    "flights",
    "product",
    "products",
    "ticket",
    "tickets",
    "catalog",
    "inventory",
    "support",
    "issue",
];

const PERSON_STOPWORDS: &[&str] = &[
    "the",
    "a",
    "an",
    "my",
    "your",
    "our",
    "any",
    "all",
    "some",
    "me",
    "for",
    "of",
    "to",
    "from",
    "in",
    "on",
    "at",
    "about",
    "with",
    "contact",
    "contacts",
    "phone",
    "number",
    "email",
    "emails",
    "mail",
    "address",
    "inbox",
    "message",
    "messages",
    "unread",
    "recent",
    "latest",
    "new",
    "weather",
    "forecast",
    "calendar",
    "meeting",
    "meetings",
    "event",
    "events",
    "schedule",
    "file",
    "files",
    "document",
    "documents",
    "folder",
    "flight",
    "flights",
    "location",
    "city",
    "product",
    "products",
    "catalog",
    "ticket",
    "tickets",
    "stock",
    "stocks",
    "ticker",
    "quote",
    "price",
    "today",
    "tomorrow",
    "yesterday",
    "next",
    "this",
    "that",
    "here",
    "there",
    "please",
    "info",
    "details",
    "directory",
    "book",
    "up",
    "out",
    "who",
    "what",
    "when",
    "where",
    "how",
];

const UNIT_ALIASES: &[(&str, &str)] = &[
    ("kilometers", "km"),
    ("kilometer", "km"),
    ("kilometres", "km"),
    ("kilometre", "km"),
    ("km", "km"),
    ("miles", "miles"),
    ("mile", "miles"),
    ("mi", "miles"),
    ("meters", "meters"),
    ("meter", "meters"),
    ("metres", "meters"),
    ("metre", "meters"),
    ("feet", "feet"),
    ("foot", "feet"),
    ("ft", "feet"),
    ("centimeters", "cm"),
    ("centimeter", "cm"),
    ("cm", "cm"),
    ("millimeters", "mm"),
    ("millimeter", "mm"),
    ("mm", "mm"),
    ("inches", "inches"),
    ("inch", "inches"),
    ("yards", "yards"),
    ("yard", "yards"),
    ("yd", "yards"),
    ("kilograms", "kg"),
    ("kilogram", "kg"),
    ("kilos", "kg"),
    ("kilo", "kg"),
    ("kg", "kg"),
    ("pounds", "pounds"),
    ("pound", "pounds"),
    ("lbs", "pounds"),
    ("lb", "pounds"),
    ("grams", "grams"),
    ("gram", "grams"),
    ("ounces", "ounces"),
    ("ounce", "ounces"),
    ("oz", "ounces"),
    ("celsius", "celsius"),
    ("fahrenheit", "fahrenheit"),
    ("kelvin", "kelvin"),
    ("liters", "liters"),
    ("liter", "liters"),
    ("litres", "liters"),
    ("litre", "liters"),
    ("gallons", "gallons"),
    ("gallon", "gallons"),
    ("gal", "gallons"),
    ("milliliters", "ml"),
    ("milliliter", "ml"),
    ("ml", "ml"),
    ("cups", "cups"),
    ("cup", "cups"),
    ("mph", "mph"),
    ("kph", "kph"),
    ("kmh", "kph"),
    ("hours", "hours"),
    ("hour", "hours"),
    ("hrs", "hours"),
    ("minutes", "minutes"),
    ("minute", "minutes"),
    ("mins", "minutes"),
    ("seconds", "seconds"),
    ("second", "seconds"),
    ("secs", "seconds"),
    ("gigabytes", "gb"),
    ("gigabyte", "gb"),
    ("gb", "gb"),
    ("megabytes", "mb"),
    ("megabyte", "mb"),
    ("mb", "mb"),
];

pub fn extract_slots(text: &str, now_wall: DateTime<Utc>) -> ExtractedSlots {
    let normalized = normalize_for_match(text);
    extract_slots_with_normalized(text, &normalized, now_wall)
}

pub(crate) fn extract_slots_with_normalized(
    text: &str,
    normalized: &str,
    now_wall: DateTime<Utc>,
) -> ExtractedSlots {
    let mut slots = ExtractedSlots::default();

    let (segments, correction_count) = split_correction_segments(normalized);
    slots.correction_count = correction_count;
    slots.had_correction = correction_count > 0;

    let active_segment = segments.last().copied().unwrap_or(normalized);
    let has_corr = slots.had_correction;
    let has_digit = normalized.as_bytes().iter().any(u8::is_ascii_digit);
    slots.negated = is_negated(normalized, active_segment, has_corr);

    if has_digit {
        extract_unit_conversion(active_segment, normalized, &mut slots);
    }
    extract_units_preference(normalized, &mut slots);
    extract_travel_route(&segments, normalized, &mut slots);

    if segments.len() > 1 {
        let mut prior_locations = Vec::new();
        for seg in &segments[..segments.len() - 1] {
            if let Some(loc) = extract_location_from_segment(seg)
                && !prior_locations.contains(&loc)
            {
                prior_locations.push(loc);
            }
        }
        let active_loc = extract_location_from_segment(active_segment);
        if let Some(loc) = active_loc {
            slots.retracted_locations = prior_locations
                .into_iter()
                .filter(|prev| prev != &loc)
                .collect();
            slots.location = Some(loc);
        } else if !slots.negated {
            slots.location = prior_locations.pop();
        } else {
            slots.retracted_locations = prior_locations;
        }
    } else {
        slots.location = extract_location_from_segment(normalized);
    }

    let (date, range) = extract_date_and_range(active_segment, now_wall)
        .or_else(|| {
            has_corr
                .then(|| extract_date_and_range(normalized, now_wall))
                .flatten()
        })
        .unwrap_or((None, None));
    slots.date = date;
    slots.range = range;

    if has_digit {
        let (start_time, end_time) = extract_clock_times(active_segment)
            .or_else(|| has_corr.then(|| extract_clock_times(normalized)).flatten())
            .unwrap_or((None, None));
        slots.time = start_time;
        slots.end_time = end_time;
        slots.max_price = extract_max_price(active_segment)
            .or_else(|| has_corr.then(|| extract_max_price(normalized)).flatten());
    }

    slots.unread_only = is_unread_only(normalized);
    slots.in_stock_only = contains_phrase(normalized, "in stock")
        || contains_phrase(normalized, "available now")
        || contains_phrase(normalized, "currently available");

    slots.cabin = extract_cabin(active_segment)
        .or_else(|| has_corr.then(|| extract_cabin(normalized)).flatten());
    slots.folder = extract_folder(active_segment)
        .or_else(|| has_corr.then(|| extract_folder(normalized)).flatten());

    extract_email_fields(text, normalized, &mut slots);
    extract_email_from(text, active_segment, normalized, &mut slots);
    extract_person_name(text, active_segment, normalized, &mut slots);
    extract_event_fields(normalized, &mut slots);

    if slots.from_unit.is_none() || slots.to_unit.is_none() {
        slots.expression = extract_expression(text, active_segment).or_else(|| {
            has_corr
                .then(|| extract_expression(text, normalized))
                .flatten()
        });
    }

    slots.identifier_token = extract_identifier_token(text, normalized, &slots);
    slots.search_query = extract_search_query(active_segment, normalized, &slots)
        .map(|q| restore_surface_case(text, &q));

    slots
}

fn restore_surface_case(raw_text: &str, lower_query: &str) -> String {
    if raw_text.len() == raw_text.to_ascii_lowercase().len() {
        let raw_lower = raw_text.to_ascii_lowercase();
        if let Some(pos) = raw_lower.find(lower_query)
            && let Some(slice) = raw_text.get(pos..pos + lower_query.len())
        {
            return slice.to_owned();
        }
    }
    lower_query.to_owned()
}

fn correction_spans(normalized: &str) -> Vec<(usize, usize)> {
    let mut split_points: Vec<(usize, usize)> = Vec::new();
    for marker in CORRECTION_MARKERS {
        let mut start = 0;
        while let Some(idx) = normalized[start..].find(marker) {
            let abs = start + idx;
            let end = abs + marker.len();
            if is_word_boundary(normalized, abs, end) {
                split_points.push((abs, end));
            }
            start = end;
        }
    }

    split_points.sort_by_key(|&(s, _)| s);
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (s, e) in split_points {
        if let Some(last) = merged.last_mut()
            && s <= last.1 + 2
        {
            last.1 = last.1.max(e);
            continue;
        }
        merged.push((s, e));
    }

    merged
}

pub(crate) fn latest_correction_tail(text: &str) -> &str {
    let normalized = normalize_for_match(text);
    let Some(&(_, end)) = correction_spans(&normalized).last() else {
        return text;
    };
    let skip = normalized[..end].chars().count();
    text.char_indices()
        .nth(skip)
        .map_or("", |(offset, _)| &text[offset..])
}

fn split_correction_segments(normalized: &str) -> (Vec<&str>, usize) {
    let merged = correction_spans(normalized);
    if merged.is_empty() {
        return (vec![normalized], 0);
    }
    let mut segments = Vec::with_capacity(merged.len() + 1);
    let mut cursor = 0;
    for &(s, e) in &merged {
        let before = normalized[cursor..s].trim();
        if !before.is_empty() {
            segments.push(before);
        }
        cursor = e;
    }
    let tail = normalized[cursor..].trim();
    if !tail.is_empty() {
        segments.push(tail);
    }
    if segments.is_empty() {
        segments.push(normalized);
    }
    (segments, merged.len())
}

fn is_negated(full: &str, active_segment: &str, had_correction: bool) -> bool {
    for phrase in HARD_NEGATION_PHRASES {
        if contains_phrase(active_segment, phrase) {
            return true;
        }
        if !had_correction && active_segment.len() != full.len() && contains_phrase(full, phrase) {
            return true;
        }
    }
    let tokens = tokenize_words(active_segment);
    if tokens.len() <= 2 && tokens.iter().any(|&t| t == "no" || t == "nao") {
        return true;
    }
    false
}

pub(crate) fn contains_phrase(haystack: &str, phrase: &str) -> bool {
    let mut start = 0;
    while let Some(idx) = haystack[start..].find(phrase) {
        let abs = start + idx;
        let end = abs + phrase.len();
        if is_word_boundary(haystack, abs, end) {
            return true;
        }
        start = end;
    }
    false
}

fn is_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let before_ok = text[..start]
        .chars()
        .next_back()
        .map(|c| !c.is_alphanumeric())
        .unwrap_or(true);
    let after_ok = text[end..]
        .chars()
        .next()
        .map(|c| !c.is_alphanumeric())
        .unwrap_or(true);
    before_ok && after_ok
}

fn is_location_stopword(word: &str) -> bool {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| LOCATION_STOPWORDS.iter().copied().collect())
        .contains(word)
}

fn is_person_stopword(word: &str) -> bool {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| PERSON_STOPWORDS.iter().copied().collect())
        .contains(word)
}

fn single_city_map() -> &'static HashMap<&'static str, &'static str> {
    static MAP: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
    MAP.get_or_init(|| {
        KNOWN_CITIES
            .iter()
            .filter(|&&(alias, _)| !alias.contains(' '))
            .copied()
            .collect()
    })
}

fn iata_set() -> &'static HashSet<&'static str> {
    static SET: OnceLock<HashSet<&'static str>> = OnceLock::new();
    SET.get_or_init(|| IATA_CODES.iter().copied().collect())
}

fn lookup_two_word_city(first: &str, second: &str) -> Option<&'static str> {
    match (first, second) {
        ("new", "york") | ("nova", "iorque") | ("nova", "york") => Some("New York"),
        ("san", "francisco") => Some("San Francisco"),
        ("los", "angeles") => Some("Los Angeles"),
        ("san", "diego") => Some("San Diego"),
        ("sao", "paulo") => Some("São Paulo"),
        _ => None,
    }
}

fn lookup_known_city_at(words: &[&str], idx: usize) -> Option<(String, usize)> {
    if idx + 1 < words.len()
        && let Some(canonical) = lookup_two_word_city(words[idx], words[idx + 1])
    {
        return Some((canonical.to_owned(), 2));
    }
    let single = words[idx];
    if let Some(&canonical) = single_city_map().get(single) {
        return Some((canonical.to_owned(), 1));
    }
    if iata_set().contains(single) {
        return Some((single.to_ascii_uppercase(), 1));
    }
    None
}

fn extract_location_from_segment(segment: &str) -> Option<String> {
    let words = tokenize_words(segment);
    let cities = single_city_map();
    let mut best_canonical: Option<&'static str> = None;
    let mut i = 0;
    while i < words.len() {
        if i + 1 < words.len()
            && let Some(canonical) = lookup_two_word_city(words[i], words[i + 1])
        {
            best_canonical = Some(canonical);
            i += 2;
            continue;
        }
        if let Some(&canonical) = cities.get(words[i]) {
            best_canonical = Some(canonical);
        }
        i += 1;
    }
    if let Some(canonical) = best_canonical {
        return Some(canonical.to_owned());
    }

    for i in 0..words.len() {
        let is_loc_cue = matches!(
            words[i],
            "in" | "em" | "for" | "para" | "no" | "na" | "locate" | "resolve"
        ) || (words[i] == "is" && i > 0 && words[i - 1] == "where")
            || (words[i] == "of" && i > 0 && matches!(words[i - 1], "coordinates" | "timezone"));
        if is_loc_cue
            && let Some(&candidate) = words.get(i + 1)
            && candidate.len() >= 3
            && candidate.chars().all(|c| c.is_alphabetic())
            && !is_location_stopword(candidate)
            && lookup_unit(candidate).is_none()
        {
            return Some(title_case(candidate));
        }
    }
    None
}

fn extract_travel_route(segments: &[&str], full: &str, slots: &mut ExtractedSlots) {
    let has_travel_cue = contains_any_word(
        full,
        &[
            "flight",
            "flights",
            "fly",
            "flying",
            "airline",
            "airfare",
            "nonstop",
            "roundtrip",
            "plane",
            "airport",
        ],
    );

    let parse_route = |seg: &str| -> (Option<String>, Option<String>) {
        let words = tokenize_words(seg);
        let mut origin: Option<String> = None;
        let mut dest: Option<String> = None;

        for i in 0..words.len() {
            if matches!(words[i], "from" | "out" | "leaving" | "departing") {
                let start = if words[i] == "out" && words.get(i + 1) == Some(&"of") {
                    i + 2
                } else {
                    i + 1
                };
                if start < words.len() {
                    if let Some((city, consumed)) = lookup_known_city_at(&words, start) {
                        origin = Some(city);
                        let after = start + consumed;
                        if words.get(after) == Some(&"to")
                            && after + 1 < words.len()
                            && let Some((dest_city, _)) = lookup_known_city_at(&words, after + 1)
                        {
                            dest = Some(dest_city);
                        }
                    } else if has_travel_cue
                        && words[start].len() >= 3
                        && words[start].chars().all(|c| c.is_alphabetic())
                        && !LOCATION_STOPWORDS.contains(&words[start])
                        && lookup_unit(words[start]).is_none()
                    {
                        origin = Some(title_case(words[start]));
                    }
                }
            } else if words[i] == "to" && i + 1 < words.len() {
                if let Some((city, _)) = lookup_known_city_at(&words, i + 1) {
                    if has_travel_cue || origin.is_some() {
                        dest = Some(city);
                    }
                } else if has_travel_cue
                    && origin.is_some()
                    && words[i + 1].len() >= 3
                    && words[i + 1].chars().all(|c| c.is_alphabetic())
                    && !LOCATION_STOPWORDS.contains(&words[i + 1])
                    && lookup_unit(words[i + 1]).is_none()
                {
                    dest = Some(title_case(words[i + 1]));
                }
            }
        }
        (origin, dest)
    };

    if segments.len() > 1 {
        let mut prior_origin = None;
        let mut prior_dest = None;
        for seg in &segments[..segments.len() - 1] {
            let (o, d) = parse_route(seg);
            if o.is_some() {
                prior_origin = o;
            }
            if d.is_some() {
                prior_dest = d;
            }
        }
        let active = segments.last().copied().unwrap_or(full);
        let (act_o, act_d) = parse_route(active);
        let active_city = extract_city_only(active);

        match (act_o, act_d) {
            (Some(o), Some(d)) => {
                slots.origin = Some(o);
                slots.destination = Some(d);
            }
            (Some(o), None) => {
                slots.origin = Some(o);
                slots.destination = prior_dest;
            }
            (None, Some(d)) => {
                slots.origin = prior_origin;
                slots.destination = Some(d);
            }
            (None, None) => {
                if has_travel_cue
                    && let Some(city) = active_city
                    && prior_origin.is_some()
                {
                    slots.origin = prior_origin;
                    slots.destination = Some(city);
                } else {
                    slots.origin = prior_origin;
                    slots.destination = prior_dest;
                }
            }
        }
    } else {
        let (o, d) = parse_route(full);
        slots.origin = o;
        slots.destination = d;
    }
}

fn extract_city_only(seg: &str) -> Option<String> {
    let words = tokenize_words(seg);
    for i in 0..words.len() {
        if let Some((city, _)) = lookup_known_city_at(&words, i) {
            return Some(city);
        }
    }
    None
}

fn lookup_unit(tok: &str) -> Option<&'static str> {
    for &(alias, canonical) in UNIT_ALIASES {
        if alias == tok {
            return Some(canonical);
        }
    }
    None
}

fn split_number_and_attached_unit(tok: &str) -> Option<(f64, &'static str)> {
    let digit_end = tok
        .bytes()
        .take_while(|&b| b.is_ascii_digit() || b == b'.' || b == b'-')
        .count();
    if digit_end == 0 || digit_end == tok.len() {
        return None;
    }
    let num = tok[..digit_end].parse::<f64>().ok()?;
    let suffix = &tok[digit_end..];
    let unit = match suffix {
        "c" => Some("celsius"),
        "f" => Some("fahrenheit"),
        "k" => Some("kelvin"),
        "m" => Some("meters"),
        "g" => Some("grams"),
        "l" => Some("liters"),
        other => lookup_unit(other),
    }?;
    Some((num, unit))
}

fn parse_unit_token_in_conversion(tok: &str) -> Option<&'static str> {
    if let Some(u) = lookup_unit(tok) {
        return Some(u);
    }
    match tok {
        "c" => Some("celsius"),
        "f" => Some("fahrenheit"),
        "k" => Some("kelvin"),
        "m" => Some("meters"),
        "g" => Some("grams"),
        "l" => Some("liters"),
        _ => None,
    }
}

fn extract_unit_conversion(active: &str, full: &str, slots: &mut ExtractedSlots) {
    for seg in [active, full] {
        let words = tokenize_words(seg);
        if words.len() < 3 {
            continue;
        }
        for i in 0..words.len() {
            if let Some((val, from_u)) = split_number_and_attached_unit(words[i])
                && i + 2 < words.len()
                && matches!(words[i + 1], "to" | "into" | "in" | "as")
            {
                let target_idx = if words.get(i + 2) == Some(&"degrees") {
                    i + 3
                } else {
                    i + 2
                };
                if let Some(&target_tok) = words.get(target_idx)
                    && let Some(to_u) = parse_unit_token_in_conversion(target_tok)
                {
                    slots.unit_value = Some(val);
                    slots.from_unit = Some(from_u.to_owned());
                    slots.to_unit = Some(to_u.to_owned());
                    return;
                }
            }

            if let Ok(val) = words[i].parse::<f64>() {
                let mut u_idx = i + 1;
                if words.get(u_idx) == Some(&"degrees") {
                    u_idx += 1;
                }
                if let Some(&from_tok) = words.get(u_idx)
                    && let Some(from_u) = lookup_unit(from_tok)
                {
                    let prep_idx = u_idx + 1;
                    if let Some(&prep) = words.get(prep_idx)
                        && matches!(prep, "to" | "into" | "in" | "as")
                    {
                        let mut t_idx = prep_idx + 1;
                        if words.get(t_idx) == Some(&"degrees") {
                            t_idx += 1;
                        }
                        if let Some(&to_tok) = words.get(t_idx)
                            && let Some(to_u) = parse_unit_token_in_conversion(to_tok)
                        {
                            slots.unit_value = Some(val);
                            slots.from_unit = Some(from_u.to_owned());
                            slots.to_unit = Some(to_u.to_owned());
                            return;
                        }
                    }
                }
            }

            if words[i] == "many"
                && i + 3 < words.len()
                && let Some(to_u) = lookup_unit(words[i + 1])
                && matches!(words[i + 2], "in" | "are")
            {
                let mut num_idx = i + 3;
                if words.get(num_idx) == Some(&"in") {
                    num_idx += 1;
                }
                if let Some(&num_tok) = words.get(num_idx) {
                    if let Some((val, from_u)) = split_number_and_attached_unit(num_tok) {
                        slots.unit_value = Some(val);
                        slots.from_unit = Some(from_u.to_owned());
                        slots.to_unit = Some(to_u.to_owned());
                        return;
                    }
                    if let Ok(val) = num_tok.parse::<f64>()
                        && let Some(&from_tok) = words.get(num_idx + 1)
                        && let Some(from_u) = lookup_unit(from_tok)
                    {
                        slots.unit_value = Some(val);
                        slots.from_unit = Some(from_u.to_owned());
                        slots.to_unit = Some(to_u.to_owned());
                        return;
                    }
                }
            }
        }
    }
}

fn extract_units_preference(normalized: &str, slots: &mut ExtractedSlots) {
    if slots.from_unit.is_some() && slots.to_unit.is_some() {
        return;
    }
    let words = tokenize_words(normalized);
    if words.iter().any(|&w| w == "fahrenheit" || w == "imperial") {
        slots.units = Some("fahrenheit".to_owned());
    } else if words.iter().any(|&w| w == "celsius" || w == "metric") {
        slots.units = Some("celsius".to_owned());
    }
}

fn extract_cabin(segment: &str) -> Option<String> {
    if contains_phrase(segment, "premium economy") {
        Some("premium_economy".to_owned())
    } else if contains_phrase(segment, "business class") || contains_phrase(segment, "in business")
    {
        Some("business".to_owned())
    } else if contains_phrase(segment, "first class") {
        Some("first".to_owned())
    } else if contains_phrase(segment, "economy") {
        Some("economy".to_owned())
    } else {
        None
    }
}

fn extract_max_price(segment: &str) -> Option<f64> {
    let cleaned = segment.replace(['$', '€', '£', ','], " ");
    let words = tokenize_words(&cleaned);
    for i in 0..words.len() {
        let cue_len = if matches!(words[i], "under" | "below" | "budget") {
            1
        } else if (words[i] == "less" && words.get(i + 1) == Some(&"than"))
            || (matches!(words[i], "at" | "up")
                && matches!(words.get(i + 1), Some(&"most" | &"to")))
        {
            2
        } else if words[i] == "max" || words[i] == "maximum" {
            if words.get(i + 1) == Some(&"price") {
                2
            } else {
                1
            }
        } else {
            0
        };

        if cue_len > 0
            && let Some(&tok) = words.get(i + cue_len)
            && let Ok(val) = tok.parse::<f64>()
            && val > 0.0
        {
            return Some(val);
        }
    }
    None
}

fn extract_folder(segment: &str) -> Option<String> {
    let words = tokenize_words(segment);
    for i in 0..words.len() {
        if matches!(words[i], "folder" | "directory") {
            if i > 0
                && words[i - 1].len() >= 2
                && !matches!(
                    words[i - 1],
                    "the" | "a" | "my" | "in" | "this" | "that" | "search" | "find"
                )
            {
                return Some(title_case(words[i - 1]));
            }
            if let Some(&next) = words.get(i + 1)
                && next.len() >= 2
                && !matches!(next, "for" | "about" | "with" | "named" | "called")
            {
                return Some(title_case(next));
            }
        }
        if matches!(words[i], "in" | "under" | "inside") {
            let mut idx = i + 1;
            if words.get(idx) == Some(&"the") || words.get(idx) == Some(&"my") {
                idx += 1;
            }
            if let Some(&cand) = words.get(idx)
                && KNOWN_FOLDERS.contains(&cand)
            {
                return Some(title_case(cand));
            }
        }
    }
    None
}

fn is_unread_only(normalized: &str) -> bool {
    contains_phrase(normalized, "unread")
        || contains_phrase(normalized, "not read")
        || contains_phrase(normalized, "nao lidos")
        || contains_phrase(normalized, "nao lidas")
}

fn extract_email_from(raw: &str, active: &str, full: &str, slots: &mut ExtractedSlots) {
    if slots.origin.is_some() && slots.destination.is_some() {
        return;
    }
    let has_travel = contains_any_word(
        full,
        &["flight", "flights", "fly", "flying", "airline", "airfare"],
    );
    if has_travel {
        return;
    }

    for seg in [active, full] {
        let words = tokenize_words(seg);
        for i in 0..words.len() {
            if words[i] == "from"
                && let Some(&first) = words.get(i + 1)
            {
                if first.contains('@') && first.contains('.') {
                    if let Some(raw_email) = find_raw_token_matching(raw, first) {
                        slots.email_from = Some(raw_email);
                    } else {
                        slots.email_from = Some(first.to_owned());
                    }
                    return;
                }
                if first.len() >= 2
                    && first.chars().all(|c| c.is_alphabetic())
                    && !PERSON_STOPWORDS.contains(&first)
                    && lookup_known_city_at(&words, i + 1).is_none()
                    && !KNOWN_FOLDERS.contains(&first)
                {
                    let mut name = title_case(first);
                    if let Some(&second) = words.get(i + 2)
                        && second.len() >= 2
                        && second.chars().all(|c| c.is_alphabetic())
                        && !PERSON_STOPWORDS.contains(&second)
                        && !matches!(
                            second,
                            "about"
                                | "regarding"
                                | "saying"
                                | "mentioning"
                                | "containing"
                                | "subject"
                                | "yesterday"
                                | "today"
                                | "tomorrow"
                                | "last"
                                | "this"
                                | "in"
                                | "on"
                        )
                    {
                        name.push(' ');
                        name.push_str(&title_case(second));
                    }
                    slots.email_from = Some(name);
                    return;
                }
            }
        }
    }
}

fn find_raw_token_matching(raw: &str, normalized_target: &str) -> Option<String> {
    for tok in raw.split_whitespace() {
        let cleaned = tok.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '@' && c != '.' && c != '-' && c != '_'
        });
        if normalize_for_match(cleaned) == normalized_target {
            return Some(cleaned.to_owned());
        }
    }
    None
}

fn extract_person_name(raw: &str, active: &str, full: &str, slots: &mut ExtractedSlots) {
    let _ = (raw, full);
    let segs: &[&str] = &[active];
    for &seg in segs {
        let raw_tokens: Vec<&str> = seg.split_whitespace().collect();
        for (idx, raw_tok) in raw_tokens.iter().enumerate() {
            let trimmed = raw_tok
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '\u{2019}');
            if let Some(stem) = trimmed
                .strip_suffix("'s")
                .or_else(|| trimmed.strip_suffix("\u{2019}s"))
                && stem.len() >= 2
                && stem.chars().all(|c| c.is_alphabetic())
                && !is_person_stopword(stem)
            {
                let name = if idx > 0 {
                    let prev = raw_tokens[idx - 1].trim_matches(|c: char| !c.is_alphabetic());
                    if prev.len() >= 2
                        && prev.chars().all(|c| c.is_alphabetic())
                        && !is_person_stopword(prev)
                    {
                        format!("{} {}", title_case(prev), title_case(stem))
                    } else {
                        title_case(stem)
                    }
                } else {
                    title_case(stem)
                };
                slots.person_name = Some(name);
                return;
            }
        }

        let words = tokenize_words(seg);
        for i in 0..words.len() {
            let cue_next = if matches!(words[i], "contact" | "contacts") {
                if matches!(
                    words.get(i + 1),
                    Some(&"for" | &"info" | &"details" | &"named")
                ) {
                    if matches!(words.get(i + 1), Some(&"info" | &"details"))
                        && words.get(i + 2) == Some(&"for")
                    {
                        Some(i + 3)
                    } else {
                        Some(i + 2)
                    }
                } else {
                    Some(i + 1)
                }
            } else if matches!(words[i], "number" | "phone" | "address")
                && matches!(words.get(i + 1), Some(&"for" | &"of"))
            {
                Some(i + 2)
            } else if words[i] == "is" && i > 0 && words[i - 1] == "who" {
                Some(i + 1)
            } else if words[i] == "up" && i > 0 && matches!(words[i - 1], "look" | "pull") {
                if matches!(words.get(i + 1), Some(&"contact")) {
                    Some(i + 2)
                } else {
                    Some(i + 1)
                }
            } else if matches!(words[i], "lookup" | "reach" | "find")
                || (words[i] == "to" && i > 0 && matches!(words[i - 1], "switch" | "change"))
                || (words[i] == "it" && i > 0 && words[i - 1] == "make")
                || (words[i] == "for"
                    && i > 0
                    && matches!(
                        words[i - 1],
                        "email" | "phone" | "number" | "contact" | "search"
                    ))
            {
                Some(i + 1)
            } else {
                None
            };

            if let Some(idx) = cue_next
                && let Some(&first) = words.get(idx)
                && first.len() >= 2
                && first.chars().all(|c| c.is_alphabetic())
                && !is_person_stopword(first)
                && lookup_known_city_at(&words, idx).is_none()
            {
                let mut name = title_case(first);
                if let Some(&second) = words.get(idx + 1)
                    && second.len() >= 2
                    && second.chars().all(|c| c.is_alphabetic())
                    && !is_person_stopword(second)
                    && !matches!(
                        second,
                        "in" | "on" | "at" | "for" | "about" | "from" | "with" | "and" | "or"
                    )
                {
                    name.push(' ');
                    name.push_str(&title_case(second));
                }
                slots.person_name = Some(name);
                return;
            }
        }
    }

    if slots.person_name.is_none()
        && let Some(from) = &slots.email_from
        && !from.contains('@')
    {
        slots.person_name = Some(from.clone());
    }
}

fn extract_event_fields(normalized: &str, slots: &mut ExtractedSlots) {
    let has_create_cue = contains_phrase(normalized, "create event")
        || contains_phrase(normalized, "create an event")
        || contains_phrase(normalized, "create a meeting")
        || contains_phrase(normalized, "schedule a meeting")
        || contains_phrase(normalized, "schedule meeting")
        || contains_phrase(normalized, "book a meeting")
        || contains_phrase(normalized, "add an event")
        || contains_phrase(normalized, "add event")
        || contains_phrase(normalized, "new event")
        || contains_phrase(normalized, "new meeting")
        || contains_phrase(normalized, "set up a meeting");

    if !has_create_cue {
        return;
    }

    let title_stops = [
        " at ",
        " on ",
        " from ",
        " with ",
        " tomorrow",
        " today",
        " for ",
        " until ",
    ];
    slots.event_title = extract_clause_after(
        normalized,
        &[
            "titled ",
            "called ",
            "named ",
            "create event ",
            "create an event ",
            "create a meeting ",
            "schedule a meeting ",
            "schedule meeting ",
            "book a meeting ",
            "add an event ",
            "add event ",
            "new event ",
            "new meeting ",
            "set up a meeting ",
        ],
        &title_stops,
    )
    .map(|raw_title| {
        raw_title
            .split_whitespace()
            .map(title_case)
            .collect::<Vec<_>>()
            .join(" ")
    });

    if let Some(with_clause) = extract_clause_after(
        normalized,
        &["with "],
        &[
            " at ",
            " on ",
            " from ",
            " tomorrow",
            " today",
            " titled ",
            " called ",
        ],
    ) {
        let mut attendees = Vec::new();
        for part in with_clause.split([',']) {
            for sub in part.split(" and ") {
                let trimmed = sub.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if trimmed.contains('@') && trimmed.contains('.') {
                    attendees.push(trimmed.to_owned());
                } else {
                    let words: Vec<&str> = trimmed
                        .split_whitespace()
                        .filter(|w| !PERSON_STOPWORDS.contains(w))
                        .collect();
                    if !words.is_empty() && words.len() <= 2 {
                        let name = words
                            .iter()
                            .map(|w| title_case(w))
                            .collect::<Vec<_>>()
                            .join(" ");
                        attendees.push(name);
                    }
                }
            }
        }
        slots.attendees = attendees;
    }
}

fn extract_expression(_raw: &str, segment: &str) -> Option<String> {
    let raw_words: Vec<&str> = segment
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| matches!(c, '?' | ',' | '.' | '!')))
        .filter(|t| !t.is_empty())
        .collect();
    for i in 0..raw_words.len() {
        let (pct_str, next_idx) = if let Some(pct) = raw_words[i].strip_suffix('%')
            && pct.parse::<f64>().is_ok()
        {
            (pct, i + 1)
        } else if raw_words[i].parse::<f64>().is_ok() && raw_words.get(i + 1) == Some(&"percent") {
            (raw_words[i], i + 2)
        } else {
            continue;
        };

        let prep_idx = if matches!(
            raw_words.get(next_idx),
            Some(&"tip" | &"tax" | &"discount" | &"fee" | &"interest")
        ) {
            next_idx + 1
        } else {
            next_idx
        };

        if matches!(raw_words.get(prep_idx), Some(&"of" | &"on"))
            && let Some(&base_tok) = raw_words.get(prep_idx + 1)
        {
            let clean_base = base_tok.trim_start_matches(['$', '€', '£']);
            if clean_base.parse::<f64>().is_ok() {
                return Some(format!("{pct_str}% of {clean_base}"));
            }
        }
    }

    if let Some(expr) = extract_symbolic_math(segment) {
        return Some(expr);
    }

    extract_spoken_math(segment)
}

fn extract_symbolic_math(segment: &str) -> Option<String> {
    let mut best: Option<String> = None;
    let chars: Vec<char> = segment.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let is_start = chars[i].is_ascii_digit() || chars[i] == '(';
        if !is_start {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len()
            && (chars[i].is_ascii_digit()
                || matches!(
                    chars[i],
                    '+' | '-' | '*' | '/' | '(' | ')' | '.' | ' ' | 'x'
                ))
        {
            if chars[i] == 'x' {
                let prev_space = i > start && chars[i - 1] == ' ';
                let next_space = i + 1 < chars.len() && chars[i + 1] == ' ';
                if !(prev_space && next_space) {
                    break;
                }
            }
            i += 1;
        }
        let candidate = segment[start..i].trim();
        if looks_like_iso_date(candidate) {
            continue;
        }
        let has_op = candidate
            .chars()
            .any(|c| matches!(c, '+' | '-' | '*' | '/'))
            || candidate.contains(" x ");
        let num_count = candidate
            .split(|c: char| !c.is_ascii_digit() && c != '.')
            .filter(|s| !s.is_empty() && s.parse::<f64>().is_ok())
            .count();
        if has_op && num_count >= 2 {
            let normalized_expr = candidate.replace(" x ", " * ");
            let compact = normalized_expr
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ");
            if best.as_ref().is_none_or(|b| compact.len() > b.len()) {
                best = Some(compact);
            }
        }
    }
    best
}

fn looks_like_iso_date(s: &str) -> bool {
    s.len() == 10 && NaiveDate::parse_from_str(s, "%Y-%m-%d").is_ok()
}

fn extract_spoken_math(segment: &str) -> Option<String> {
    let raw_tokens: Vec<&str> = segment
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| matches!(c, '?' | ',' | '.' | '!')))
        .filter(|t| !t.is_empty())
        .collect();

    let mut expr_parts: Vec<String> = Vec::new();
    let mut op_count = 0usize;
    let mut idx = 0;

    while idx < raw_tokens.len() {
        let tok = raw_tokens[idx];
        let clean_num = tok.trim_start_matches(['$', '€', '£']);
        if clean_num.parse::<f64>().is_ok() && !tok.contains(':') {
            expr_parts.push(clean_num.to_owned());
            idx += 1;
            continue;
        }
        if !expr_parts.is_empty() {
            if tok == "plus" {
                expr_parts.push("+".to_owned());
                op_count += 1;
                idx += 1;
                continue;
            }
            if tok == "minus" {
                expr_parts.push("-".to_owned());
                op_count += 1;
                idx += 1;
                continue;
            }
            if tok == "times" {
                expr_parts.push("*".to_owned());
                op_count += 1;
                idx += 1;
                continue;
            }
            if tok == "multiplied" && raw_tokens.get(idx + 1) == Some(&"by") {
                expr_parts.push("*".to_owned());
                op_count += 1;
                idx += 2;
                continue;
            }
            if tok == "divided" && raw_tokens.get(idx + 1) == Some(&"by") {
                expr_parts.push("/".to_owned());
                op_count += 1;
                idx += 2;
                continue;
            }
            if op_count > 0 {
                break;
            }
            expr_parts.clear();
        }
        idx += 1;
    }

    while expr_parts
        .last()
        .is_some_and(|p| matches!(p.as_str(), "+" | "-" | "*" | "/"))
    {
        expr_parts.pop();
    }

    if op_count > 0 && expr_parts.len() >= 3 {
        Some(expr_parts.join(" "))
    } else {
        None
    }
}

fn extract_identifier_token(raw: &str, normalized: &str, slots: &ExtractedSlots) -> Option<String> {
    let words = tokenize_words(normalized);
    for i in 0..words.len() {
        if matches!(
            words[i],
            "ticket" | "case" | "issue" | "order" | "ticker" | "symbol"
        ) && let Some(&next) = words.get(i + 1)
            && next.len() >= 2
            && next.len() <= 16
            && !matches!(
                next,
                "for" | "about" | "status" | "lookup" | "price" | "quote" | "number" | "id" | "is"
            )
            && (next.contains('-')
                || next.chars().any(|c| c.is_ascii_digit())
                || words[i] == "ticker"
                || words[i] == "symbol")
        {
            return Some(next.to_ascii_uppercase());
        }
        if matches!(words[i], "id" | "number")
            && i > 0
            && matches!(words[i - 1], "ticket" | "case" | "issue" | "order")
            && let Some(&next) = words.get(i + 1)
            && next.len() >= 2
        {
            return Some(next.to_ascii_uppercase());
        }
    }

    for raw_tok in raw.split_whitespace() {
        let cleaned = raw_tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
        if cleaned.contains('-')
            && cleaned.len() >= 4
            && !looks_like_iso_date(cleaned)
            && let Some((prefix, suffix)) = cleaned.split_once('-')
            && prefix.len() >= 2
            && prefix.chars().all(|c| c.is_ascii_alphabetic())
            && !suffix.is_empty()
            && suffix.chars().all(|c| c.is_ascii_digit())
        {
            return Some(cleaned.to_ascii_uppercase());
        }

        if (2..=5).contains(&cleaned.len())
            && cleaned.chars().all(|c| c.is_ascii_uppercase())
            && !matches!(
                cleaned,
                "AM" | "PM" | "US" | "UK" | "EU" | "TV" | "AI" | "HR" | "ID" | "OK" | "NO" | "IT"
            )
            && slots.origin.as_deref() != Some(cleaned)
            && slots.destination.as_deref() != Some(cleaned)
        {
            return Some(cleaned.to_owned());
        }
    }
    None
}

fn extract_search_query(active: &str, full: &str, slots: &ExtractedSlots) -> Option<String> {
    let stop_markers = [
        " in the ",
        " in my ",
        " in documents",
        " in downloads",
        " in finance",
        " in projects",
        " in receipts",
        " in reports",
        " in notes",
        " in work",
        " in personal",
        " in archive",
        " in shared",
        " in legal",
        " in engineering",
        " in contracts",
        " in folder",
        " under documents",
        " under finance",
        " under projects",
        " under receipts",
        " under $",
        " below $",
        " under ",
        " below ",
        " less than ",
        " max price",
        " from ",
        " saying ",
        " body ",
        " subject ",
        " today",
        " tomorrow",
        " yesterday",
        " in stock",
        " please",
        ". ",
        "? ",
        "! ",
        "; ",
    ];

    let segs: &[&str] = if active.len() == full.len() {
        &[active]
    } else {
        &[active, full]
    };
    for &seg in segs {
        if let Some(q) = extract_clause_after(
            seg,
            &[
                "about ",
                "regarding ",
                "mentioning ",
                "containing ",
                "matching ",
                "named ",
                "called ",
                "titled ",
                "keyword ",
                "for ",
            ],
            &stop_markers,
        ) && let Some(cleaned) = clean_search_query(&q, slots)
        {
            return Some(cleaned);
        }

        if let Some(q) = extract_clause_after(
            seg,
            &["find ", "search ", "locate ", "open "],
            &stop_markers,
        ) && let Some(cleaned) = clean_search_query(&q, slots)
        {
            return Some(cleaned);
        }
    }
    None
}

fn clean_search_query(raw: &str, slots: &ExtractedSlots) -> Option<String> {
    let mut words: Vec<&str> = raw
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| matches!(c, ',' | '.' | '?' | '!' | '"' | '\'')))
        .filter(|w| !w.is_empty())
        .collect();

    let leading_noise = [
        "the",
        "a",
        "an",
        "my",
        "any",
        "some",
        "all",
        "me",
        "emails",
        "email",
        "mail",
        "messages",
        "message",
        "unread",
        "recent",
        "latest",
        "files",
        "file",
        "documents",
        "document",
        "docs",
        "doc",
        "products",
        "product",
        "items",
        "item",
        "catalog",
        "tickets",
        "ticket",
        "support",
        "contacts",
        "contact",
        "in",
        "on",
    ];
    while words.first().is_some_and(|w| leading_noise.contains(w)) {
        words.remove(0);
    }

    let trailing_noise = [
        "file",
        "files",
        "document",
        "documents",
        "doc",
        "docs",
        "email",
        "emails",
        "mail",
        "message",
        "messages",
        "folder",
        "directory",
        "please",
        "now",
        "only",
        "ticket",
        "tickets",
        "product",
        "products",
        "item",
        "items",
        "catalog",
    ];
    while words.last().is_some_and(|w| trailing_noise.contains(w)) {
        words.pop();
    }

    if words.is_empty() {
        return None;
    }
    let joined = words.join(" ");
    if let Some(loc) = &slots.location
        && joined.eq_ignore_ascii_case(loc)
    {
        return None;
    }
    if let Some(folder) = &slots.folder
        && joined.eq_ignore_ascii_case(folder)
    {
        return None;
    }
    if joined.len() < 2 {
        return None;
    }
    Some(joined)
}

fn contains_any_word(normalized: &str, candidates: &[&str]) -> bool {
    let words = tokenize_words(normalized);
    words.iter().any(|w| candidates.contains(w))
}

fn title_case(word: &str) -> String {
    let mut chars = word.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => {
            let mut out = String::with_capacity(word.len());
            out.push(first.to_ascii_uppercase());
            out.push_str(chars.as_str());
            out
        }
    }
}

fn extract_date_and_range(
    segment: &str,
    now_wall: DateTime<Utc>,
) -> Option<(Option<String>, Option<String>)> {
    let today = now_wall.date_naive();
    let tokens = tokenize_words(segment);

    for tok in &tokens {
        if tok.len() == 10 && NaiveDate::parse_from_str(tok, "%Y-%m-%d").is_ok() {
            return Some((Some((*tok).to_owned()), None));
        }
    }

    if contains_phrase(segment, "this week") || contains_phrase(segment, "esta semana") {
        return Some((None, Some("this_week".to_owned())));
    }
    if contains_phrase(segment, "next week") || contains_phrase(segment, "proxima semana") {
        return Some((None, Some("next_week".to_owned())));
    }

    if tokens.iter().any(|&t| t == "today" || t == "hoje") {
        return Some((Some(today.format("%Y-%m-%d").to_string()), None));
    }
    if tokens.iter().any(|&t| t == "tomorrow" || t == "amanha") {
        let d = today + Duration::days(1);
        return Some((Some(d.format("%Y-%m-%d").to_string()), None));
    }
    if tokens.iter().any(|&t| t == "yesterday" || t == "ontem") {
        let d = today - Duration::days(1);
        return Some((Some(d.format("%Y-%m-%d").to_string()), None));
    }

    for &tok in &tokens {
        if let Some(wd) = parse_weekday(tok) {
            let d = next_weekday(today, wd);
            return Some((Some(d.format("%Y-%m-%d").to_string()), None));
        }
    }

    if tokens
        .iter()
        .any(|&t| matches!(t, "next" | "proximo" | "proxima" | "upcoming"))
    {
        return Some((None, Some("next_event".to_owned())));
    }

    None
}

fn parse_weekday(token: &str) -> Option<Weekday> {
    match token {
        "monday" | "segunda" => Some(Weekday::Mon),
        "tuesday" | "terca" => Some(Weekday::Tue),
        "wednesday" | "quarta" => Some(Weekday::Wed),
        "thursday" | "quinta" => Some(Weekday::Thu),
        "friday" | "sexta" => Some(Weekday::Fri),
        "saturday" | "sabado" => Some(Weekday::Sat),
        "sunday" | "domingo" => Some(Weekday::Sun),
        _ => None,
    }
}

fn next_weekday(from: NaiveDate, target: Weekday) -> NaiveDate {
    let from_num = from.weekday().num_days_from_monday() as i64;
    let target_num = target.num_days_from_monday() as i64;
    let mut diff = target_num - from_num;
    if diff <= 0 {
        diff += 7;
    }
    from + Duration::days(diff)
}

fn extract_clock_times(segment: &str) -> Option<(Option<String>, Option<String>)> {
    let mut found = Vec::new();
    let words: Vec<&str> = segment
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != ':'))
        .filter(|t| !t.is_empty())
        .collect();
    for (idx, &tok) in words.iter().enumerate() {
        if let Some((h_str, m_str)) = tok.split_once(':')
            && let (Ok(h), Ok(m)) = (h_str.parse::<u8>(), m_str.parse::<u8>())
            && h < 24
            && m < 60
        {
            found.push(format!("{h:02}:{m:02}"));
            continue;
        }
        if let Some(stripped) = tok.strip_suffix("pm")
            && let Ok(h) = stripped.parse::<u8>()
            && (1..=12).contains(&h)
        {
            let h24 = if h == 12 { 12 } else { h + 12 };
            found.push(format!("{h24:02}:00"));
            continue;
        }
        if let Some(stripped) = tok.strip_suffix("am")
            && let Ok(h) = stripped.parse::<u8>()
            && (1..=12).contains(&h)
        {
            let h24 = if h == 12 { 0 } else { h };
            found.push(format!("{h24:02}:00"));
            continue;
        }
        if let Ok(h) = tok.parse::<u8>()
            && (1..=12).contains(&h)
            && let Some(&meridiem) = words.get(idx + 1)
            && matches!(meridiem, "am" | "pm")
        {
            let h24 = if meridiem == "pm" {
                if h == 12 { 12 } else { h + 12 }
            } else if h == 12 {
                0
            } else {
                h
            };
            found.push(format!("{h24:02}:00"));
        }
    }
    if found.is_empty() {
        None
    } else {
        let start = found.first().cloned();
        let end = found.get(1).cloned();
        Some((start, end))
    }
}

fn extract_email_fields(raw: &str, normalized: &str, slots: &mut ExtractedSlots) {
    let raw_words: Vec<&str> = raw.split_whitespace().collect();
    for &w in &raw_words {
        let cleaned = w.trim_matches(|c: char| {
            !c.is_alphanumeric() && c != '@' && c != '.' && c != '-' && c != '_'
        });
        if cleaned.contains('@') && cleaned.contains('.') && cleaned.len() >= 5 {
            slots.recipient = Some(cleaned.to_owned());
            break;
        }
    }

    if slots.recipient.is_none() {
        let norm_words = tokenize_words(normalized);
        for i in 0..norm_words.len() {
            let is_recipient_cue = (norm_words[i] == "to" || norm_words[i] == "para")
                && i > 0
                && matches!(
                    norm_words[i - 1],
                    "email" | "mail" | "send" | "enviar" | "envia" | "mandar" | "manda"
                );
            let is_direct_email_cue = matches!(norm_words[i], "email" | "mail")
                && norm_words.get(i + 1).is_some_and(|&next| {
                    !matches!(
                        next,
                        "to" | "para"
                            | "about"
                            | "sobre"
                            | "subject"
                            | "assunto"
                            | "from"
                            | "address"
                            | "for"
                            | "inbox"
                    )
                });
            if (is_recipient_cue || is_direct_email_cue)
                && let Some(&name) = norm_words.get(i + 1)
                && name.len() >= 2
                && !LOCATION_STOPWORDS.contains(&name)
                && !PERSON_STOPWORDS.contains(&name)
            {
                slots.recipient = Some(title_case(name));
                break;
            }
        }
    }

    slots.subject = extract_clause_after(
        normalized,
        &["subject ", "about ", "assunto ", "sobre "],
        &[
            "saying ",
            "body ",
            "message ",
            "a dizer ",
            "dizendo ",
            "mensagem ",
        ],
    );
    slots.body = extract_clause_after(
        normalized,
        &[
            "saying ",
            "body ",
            "message ",
            "a dizer ",
            "dizendo ",
            "mensagem ",
        ],
        &["subject ", "assunto "],
    );
}

fn extract_clause_after(text: &str, markers: &[&str], stop_markers: &[&str]) -> Option<String> {
    for marker in markers {
        if let Some(idx) = text.find(marker) {
            let rest = text[idx + marker.len()..].trim();
            let mut end = rest.len();
            for stop in stop_markers {
                if let Some(stop_idx) = rest.find(stop) {
                    end = end.min(stop_idx);
                }
            }
            let clause = rest[..end]
                .trim()
                .trim_matches(|c: char| c == ',' || c == '.' || c == '?' || c == '!');
            if !clause.is_empty() {
                return Some(clause.to_owned());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::extract_slots;
    use chrono::Utc;

    #[test]
    fn extracts_possessive_full_person_name_and_pull_up() {
        let slots = extract_slots(
            "Pull up Clara Jensen's full contact details, including her phone number.",
            Utc::now(),
        );
        assert_eq!(slots.person_name.as_deref(), Some("Clara Jensen"));

        let corrected = extract_slots(
            "Look up Elena Costa. Actually, wrong person. Give me Maria Silva\u{2019}s email address.",
            Utc::now(),
        );
        assert_eq!(corrected.person_name.as_deref(), Some("Maria Silva"));

        let switched = extract_slots(
            "Look up Elena Costa. Actually, switch to David Kim. Tell me his email address.",
            Utc::now(),
        );
        assert_eq!(switched.person_name.as_deref(), Some("David Kim"));
    }

    #[test]
    fn extracts_percentage_noun_expression() {
        let slots = extract_slots("Calculate 18% tip on $245.", Utc::now());
        assert_eq!(slots.expression.as_deref(), Some("18% of 245"));
        let spoken = extract_slots("Calculate 18 percent tip on 245", Utc::now());
        assert_eq!(spoken.expression.as_deref(), Some("18% of 245"));
    }
}
