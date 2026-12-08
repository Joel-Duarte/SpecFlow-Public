use serde_json::{Map, Number, Value};

use crate::predict::slots::{ExtractedSlots, contains_phrase, normalize_for_match, tokenize_words};
use crate::types::{CanonicalArgs, ToolId, ToolSpec};

pub(crate) enum CompiledSchemaValidator {
    Fast(FastSchemaChecker),
    Full(jsonschema::Validator),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SimpleJsonType {
    String,
    Number,
    Integer,
    Boolean,
    Array,
    Object,
    Null,
}

impl SimpleJsonType {
    fn from_str(s: &str) -> Option<Self> {
        match s {
            "string" => Some(Self::String),
            "number" => Some(Self::Number),
            "integer" => Some(Self::Integer),
            "boolean" => Some(Self::Boolean),
            "array" => Some(Self::Array),
            "object" => Some(Self::Object),
            "null" => Some(Self::Null),
            _ => None,
        }
    }

    #[inline]
    fn matches(self, v: &Value) -> bool {
        match self {
            Self::String => v.is_string(),
            Self::Number => v.is_number(),
            Self::Integer => v.is_i64() || v.is_u64(),
            Self::Boolean => v.is_boolean(),
            Self::Array => v.is_array(),
            Self::Object => v.is_object(),
            Self::Null => v.is_null(),
        }
    }
}

struct FastFieldRule {
    name: String,
    ty: Option<SimpleJsonType>,
    enum_vals: Option<Vec<Value>>,
}

pub(crate) struct FastSchemaChecker {
    required: Vec<String>,
    fields: Vec<FastFieldRule>,
    additional_properties: bool,
}

impl FastSchemaChecker {
    fn try_compile(schema: &Value) -> Option<Self> {
        let obj = schema.as_object()?;
        for key in obj.keys() {
            if !matches!(
                key.as_str(),
                "type"
                    | "properties"
                    | "required"
                    | "additionalProperties"
                    | "$schema"
                    | "title"
                    | "description"
            ) {
                return None;
            }
        }
        if let Some(ty) = obj.get("type")
            && ty.as_str() != Some("object")
        {
            return None;
        }
        let additional_properties = match obj.get("additionalProperties") {
            None => true,
            Some(Value::Bool(b)) => *b,
            Some(_) => return None,
        };
        let mut required = Vec::new();
        if let Some(req_val) = obj.get("required") {
            let arr = req_val.as_array()?;
            for item in arr {
                required.push(item.as_str()?.to_owned());
            }
        }
        let mut fields = Vec::new();
        if let Some(props_val) = obj.get("properties") {
            let props = props_val.as_object()?;
            for (prop_name, prop_schema) in props {
                let prop_obj = prop_schema.as_object()?;
                for pk in prop_obj.keys() {
                    if !matches!(
                        pk.as_str(),
                        "type" | "description" | "title" | "enum" | "default"
                    ) {
                        return None;
                    }
                }
                let ty = match prop_obj.get("type") {
                    None => None,
                    Some(v) => Some(SimpleJsonType::from_str(v.as_str()?)?),
                };
                let enum_vals = match prop_obj.get("enum") {
                    None => None,
                    Some(v) => Some(v.as_array()?.clone()),
                };
                fields.push(FastFieldRule {
                    name: prop_name.clone(),
                    ty,
                    enum_vals,
                });
            }
        }
        Some(Self {
            required,
            fields,
            additional_properties,
        })
    }

    #[inline]
    fn is_valid(&self, args: &Value) -> bool {
        let Some(map) = args.as_object() else {
            return false;
        };
        for req in &self.required {
            if !map.contains_key(req) {
                return false;
            }
        }
        for (k, v) in map {
            if let Some(rule) = self.fields.iter().find(|f| &f.name == k) {
                if let Some(ty) = rule.ty
                    && !ty.matches(v)
                {
                    return false;
                }
                if let Some(enums) = &rule.enum_vals
                    && !enums.contains(v)
                {
                    return false;
                }
            } else if !self.additional_properties {
                return false;
            }
        }
        true
    }
}

impl CompiledSchemaValidator {
    pub(crate) fn compile(schema: &Value) -> Option<Self> {
        if let Some(fast) = FastSchemaChecker::try_compile(schema) {
            return Some(Self::Fast(fast));
        }
        jsonschema::validator_for(schema).ok().map(Self::Full)
    }

    #[inline]
    pub(crate) fn is_valid(&self, args: &Value) -> bool {
        match self {
            Self::Fast(fast) => fast.is_valid(args),
            Self::Full(full) => full.is_valid(args),
        }
    }
}

#[derive(Debug, Clone)]
pub struct L0Candidate {
    pub tool: ToolId,
    pub args: CanonicalArgs,
    pub p_tool: f32,
    pub p_args_given_tool: f32,
    pub p_stable_given_args: f32,
    pub ready: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolFamily {
    WeatherForecast,
    LocationResolve,
    CalendarNext,
    CalendarList,
    CalendarCreate,
    EmailSend,
    EmailSearch,
    ContactsSearch,
    FilesSearch,
    TravelFlights,
    CalcEvaluate,
    CalcConvertUnits,
    Other,
}

const WEATHER_KEYWORDS: &[&str] = &[
    "weather",
    "forecast",
    "temperature",
    "rain",
    "sunny",
    "umbrella",
    "snow",
    "humid",
    "wind",
    "tempo",
    "clima",
    "previsao",
    "temperatura",
    "chover",
    "chuva",
];

const LOCATION_RESOLVE_KEYWORDS: &[&str] = &[
    "locate",
    "geocode",
    "coordinates",
    "timezone",
    "disambiguate",
    "resolve",
];

const CALENDAR_KEYWORDS: &[&str] = &[
    "calendar",
    "meeting",
    "meetings",
    "appointment",
    "appointments",
    "schedule",
    "event",
    "events",
    "agenda",
    "calendario",
    "reuniao",
    "reunioes",
    "compromisso",
    "evento",
    "eventos",
];

const EMAIL_KEYWORDS: &[&str] = &[
    "email",
    "emails",
    "mail",
    "inbox",
    "correio",
    "mensagem",
    "mensagens",
    "message",
    "messages",
];

const EMAIL_SEND_VERBS: &[&str] = &[
    "send", "write", "compose", "reply", "enviar", "envia", "mandar", "manda", "escrever",
];

const EMAIL_SEARCH_CUES: &[&str] = &[
    "search", "find", "check", "look", "show", "list", "unread", "inbox", "recent", "latest",
    "any", "from", "read",
];

const CONTACTS_KEYWORDS: &[&str] = &[
    "contact",
    "contacts",
    "phone",
    "directory",
    "reach",
    "lookup",
];

const FILES_KEYWORDS: &[&str] = &[
    "file",
    "files",
    "document",
    "documents",
    "doc",
    "docs",
    "pdf",
    "spreadsheet",
    "folder",
    "slides",
    "deck",
    "handbook",
    "memo",
    "contract",
    "contracts",
    "receipt",
    "receipts",
    "report",
    "reports",
    "proposal",
    "roadmap",
];

const TRAVEL_KEYWORDS: &[&str] = &[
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
];

const CALC_KEYWORDS: &[&str] = &[
    "calculate",
    "compute",
    "evaluate",
    "math",
    "percent",
    "plus",
    "minus",
    "times",
    "multiplied",
    "divided",
    "tip",
    "sum",
    "total",
];

const CONVERT_KEYWORDS: &[&str] = &["convert", "conversion", "equivalent"];

pub fn is_l0_known_tool(spec: &ToolSpec) -> bool {
    classify_tool_family(spec) != ToolFamily::Other
}

pub fn predict_l0(
    text: &str,
    slots: &ExtractedSlots,
    catalog: &[ToolSpec],
    is_final: bool,
) -> Vec<L0Candidate> {
    if slots.negated || text.trim().is_empty() || catalog.is_empty() {
        return Vec::new();
    }
    let normalized = normalize_for_match(text);
    let words = tokenize_words(&normalized);
    predict_l0_with_normalized(text, &normalized, &words, slots, catalog, is_final, None)
}

pub(crate) fn predict_l0_with_normalized(
    text: &str,
    normalized: &str,
    words: &[&str],
    slots: &ExtractedSlots,
    catalog: &[ToolSpec],
    is_final: bool,
    validators: Option<&[Option<CompiledSchemaValidator>]>,
) -> Vec<L0Candidate> {
    if slots.negated || text.trim().is_empty() || catalog.is_empty() {
        return Vec::new();
    }

    let weather_hits = count_keyword_hits(words, WEATHER_KEYWORDS);
    let location_hits = count_keyword_hits(words, LOCATION_RESOLVE_KEYWORDS)
        + usize::from(
            contains_phrase(normalized, "where is")
                || contains_phrase(normalized, "where's")
                || contains_phrase(normalized, "which city")
                || contains_phrase(normalized, "location info")
                || contains_phrase(normalized, "city info")
                || contains_phrase(normalized, "find location")
                || contains_phrase(normalized, "places named")
                || contains_phrase(normalized, "cities named")
                || contains_phrase(normalized, "locations named"),
        );
    let calendar_hits = count_keyword_hits(words, CALENDAR_KEYWORDS);
    let email_noun_hits = count_keyword_hits(words, EMAIL_KEYWORDS);
    let email_send_verb_hits = count_keyword_hits(words, EMAIL_SEND_VERBS);
    let email_search_cue_hits = count_keyword_hits(words, EMAIL_SEARCH_CUES);
    let files_hits =
        count_keyword_hits(words, FILES_KEYWORDS) + usize::from(slots.folder.is_some());
    let travel_hits = count_keyword_hits(words, TRAVEL_KEYWORDS);
    let contacts_hits = count_keyword_hits(words, CONTACTS_KEYWORDS)
        + usize::from(
            contains_phrase(normalized, "phone number")
                || contains_phrase(normalized, "email address")
                || contains_phrase(normalized, "address book")
                || contains_phrase(normalized, "who is")
                || contains_phrase(normalized, "number for")
                || (slots.person_name.is_some()
                    && files_hits == 0
                    && weather_hits == 0
                    && location_hits == 0
                    && (contains_phrase(normalized, "look up")
                        || contains_phrase(normalized, "search for"))),
        );
    let calc_hits = count_keyword_hits(words, CALC_KEYWORDS);
    let convert_hits = count_keyword_hits(words, CONVERT_KEYWORDS);

    let has_calendar_list = catalog
        .iter()
        .any(|s| classify_tool_family(s) == ToolFamily::CalendarList);
    let has_calendar_create = catalog
        .iter()
        .any(|s| classify_tool_family(s) == ToolFamily::CalendarCreate);
    let has_email_search = catalog
        .iter()
        .any(|s| classify_tool_family(s) == ToolFamily::EmailSearch);

    let is_calendar_create = has_calendar_create
        && (contains_phrase(normalized, "create event")
            || contains_phrase(normalized, "create an event")
            || contains_phrase(normalized, "create a meeting")
            || contains_phrase(normalized, "schedule a meeting")
            || contains_phrase(normalized, "schedule meeting")
            || contains_phrase(normalized, "book a meeting")
            || contains_phrase(normalized, "add an event")
            || contains_phrase(normalized, "add event")
            || contains_phrase(normalized, "new event")
            || contains_phrase(normalized, "new meeting")
            || contains_phrase(normalized, "set up a meeting")
            || contains_phrase(normalized, "criar evento")
            || contains_phrase(normalized, "marcar reuniao"));

    let is_calendar_next = words
        .iter()
        .any(|&w| matches!(w, "next" | "upcoming" | "proximo" | "proxima"));

    let is_calendar_list = has_calendar_list
        && !is_calendar_next
        && !is_calendar_create
        && (words
            .iter()
            .any(|&w| matches!(w, "list" | "all" | "meetings" | "events" | "schedule"))
            || contains_phrase(normalized, "what do i have")
            || contains_phrase(normalized, "what meetings")
            || contains_phrase(normalized, "what events")
            || contains_phrase(normalized, "show my calendar")
            || contains_phrase(normalized, "this week")
            || contains_phrase(normalized, "next week")
            || slots.date.is_some());

    let is_contact_email_addr = contains_phrase(normalized, "email address")
        || contains_phrase(normalized, "email for")
        || contains_phrase(normalized, "phone number");

    let is_email_send = !is_contact_email_addr
        && (email_send_verb_hits > 0
            && (email_noun_hits > 0
                || slots.recipient.is_some()
                || slots.subject.is_some()
                || slots.body.is_some())
            || (email_noun_hits > 0 && !has_email_search && email_search_cue_hits == 0)
            || (email_noun_hits > 0
                && (slots.body.is_some()
                    || (slots.recipient.is_some()
                        && slots.email_from.is_none()
                        && !slots.unread_only))));

    let is_email_search = !is_email_send
        && !is_contact_email_addr
        && (email_noun_hits > 0 || slots.unread_only)
        && (email_search_cue_hits > 0 || slots.unread_only || slots.email_from.is_some());

    let has_unit_conversion =
        (slots.unit_value.is_some() && slots.from_unit.is_some() && slots.to_unit.is_some())
            || (convert_hits > 0 && (slots.from_unit.is_some() || slots.to_unit.is_some()));

    let has_location_resolve = catalog
        .iter()
        .any(|s| classify_tool_family(s) == ToolFamily::LocationResolve);
    let is_ambiguous_city = has_location_resolve
        && slots.location.as_deref().is_some_and(|loc| {
            let l = loc.to_ascii_lowercase();
            matches!(l.as_str(), "portland" | "springfield" | "cambridge")
                && !normalized.contains("oregon")
                && !normalized.contains("maine")
                && !normalized.contains("illinois")
                && !normalized.contains("massachusetts")
                && !normalized.contains("uk")
                && !normalized.contains("england")
        });

    let mut candidates = Vec::new();

    for (idx, spec) in catalog.iter().enumerate() {
        let family = classify_tool_family(spec);
        let base_p_tool = match family {
            ToolFamily::WeatherForecast if weather_hits > 0 && !is_ambiguous_city => {
                (0.76 + 0.08 * weather_hits as f32).min(0.96)
            }
            ToolFamily::LocationResolve
                if (is_ambiguous_city && (weather_hits > 0 || location_hits > 0))
                    || (location_hits > 0 && weather_hits == 0 && travel_hits == 0) =>
            {
                let hits = location_hits.max(1);
                (0.78 + 0.08 * hits as f32).min(0.95)
            }
            ToolFamily::CalendarCreate if is_calendar_create => {
                (0.82 + 0.06 * calendar_hits.max(1) as f32).min(0.96)
            }
            ToolFamily::CalendarList if is_calendar_list && calendar_hits > 0 => {
                (0.80 + 0.06 * calendar_hits as f32).min(0.96)
            }
            ToolFamily::CalendarNext
                if calendar_hits > 0 && !is_calendar_create && !is_calendar_list =>
            {
                (0.78 + 0.07 * calendar_hits as f32).min(0.96)
            }
            ToolFamily::EmailSend if is_email_send => {
                let hits = email_noun_hits + email_send_verb_hits;
                (0.74 + 0.08 * hits.max(1) as f32).min(0.95)
            }
            ToolFamily::EmailSearch if is_email_search => {
                let hits = email_noun_hits + email_search_cue_hits + usize::from(slots.unread_only);
                (0.76 + 0.06 * hits.max(1) as f32).min(0.95)
            }
            ToolFamily::ContactsSearch if contacts_hits > 0 && !is_email_send => {
                (0.78 + 0.07 * contacts_hits as f32).min(0.95)
            }
            ToolFamily::FilesSearch if files_hits > 0 && !is_email_send && !is_email_search => {
                (0.76 + 0.07 * files_hits as f32).min(0.95)
            }
            ToolFamily::TravelFlights if travel_hits > 0 => {
                (0.80 + 0.07 * travel_hits as f32).min(0.96)
            }
            ToolFamily::CalcConvertUnits if has_unit_conversion || convert_hits > 0 => {
                let bonus = usize::from(has_unit_conversion) + convert_hits;
                (0.78 + 0.08 * bonus as f32).min(0.96)
            }
            ToolFamily::CalcEvaluate
                if !has_unit_conversion
                    && convert_hits == 0
                    && (slots.expression.is_some() || calc_hits > 0) =>
            {
                let bonus = calc_hits + usize::from(slots.expression.is_some());
                (0.78 + 0.07 * bonus as f32).min(0.96)
            }
            _ => continue,
        };

        let (args_value, p_args) = build_args_for_tool(spec, family, slots, normalized);
        let ready = match validators.and_then(|v| v.get(idx)).and_then(|v| v.as_ref()) {
            Some(validator) => validator.is_valid(&args_value),
            None => validate_args_against_schema(&spec.schema.input_schema, &args_value),
        };
        let p_args_given_tool = if ready {
            p_args
        } else {
            (p_args * 0.45).min(0.45)
        };

        let mut p_stable: f32 = if is_final { 0.96 } else { 0.88 };
        if slots.had_correction {
            p_stable = if is_final { 0.82 } else { 0.62 };
        }
        if !ready {
            p_stable *= 0.75;
        }

        if let Ok(args) = CanonicalArgs::from_value(&args_value) {
            candidates.push(L0Candidate {
                tool: spec.id.clone(),
                args,
                p_tool: base_p_tool,
                p_args_given_tool,
                p_stable_given_args: p_stable.clamp(0.05, 0.99),
                ready,
            });
        }
    }

    candidates.sort_by(|a, b| {
        let ja = a.p_tool * a.p_args_given_tool * a.p_stable_given_args;
        let jb = b.p_tool * b.p_args_given_tool * b.p_stable_given_args;
        jb.total_cmp(&ja).then_with(|| a.tool.cmp(&b.tool))
    });
    candidates
}

pub fn build_generic_args(spec: &ToolSpec, slots: &ExtractedSlots) -> (Value, f32, bool) {
    build_generic_args_with_text(spec, slots, "")
}

pub fn build_generic_args_with_text(
    spec: &ToolSpec,
    slots: &ExtractedSlots,
    text: &str,
) -> (Value, f32, bool) {
    let normalized = normalize_for_match(text);
    build_generic_args_with_normalized(spec, slots, &normalized, None)
}

pub(crate) fn build_generic_args_with_normalized(
    spec: &ToolSpec,
    slots: &ExtractedSlots,
    normalized: &str,
    validator: Option<&CompiledSchemaValidator>,
) -> (Value, f32, bool) {
    let family = classify_tool_family(spec);
    let (args_val, p_args) = build_args_for_tool(spec, family, slots, normalized);
    let ready = match validator {
        Some(v) => v.is_valid(&args_val),
        None => validate_args_against_schema(&spec.schema.input_schema, &args_val),
    };
    let adjusted_p_args = if ready {
        p_args
    } else {
        (p_args * 0.45).min(0.45)
    };
    (args_val, adjusted_p_args, ready)
}

pub fn validate_args_against_schema(schema: &Value, args: &Value) -> bool {
    match jsonschema::validator_for(schema) {
        Ok(validator) => validator.is_valid(args),
        Err(_) => false,
    }
}

#[inline]
fn contains_ascii_icase(haystack: &str, needle: &[u8]) -> bool {
    let h = haystack.as_bytes();
    if needle.len() > h.len() {
        return false;
    }
    h.windows(needle.len())
        .any(|win| win.eq_ignore_ascii_case(needle))
}

fn classify_tool_family(spec: &ToolSpec) -> ToolFamily {
    let id = spec.id.as_str();
    let name = spec.name.as_str();

    if contains_ascii_icase(id, b"weather")
        || contains_ascii_icase(name, b"weather")
        || contains_ascii_icase(name, b"forecast")
    {
        ToolFamily::WeatherForecast
    } else if id.eq_ignore_ascii_case("location.resolve")
        || name.eq_ignore_ascii_case("location.resolve")
        || (contains_ascii_icase(id, b"location") && contains_ascii_icase(id, b"resolve"))
    {
        ToolFamily::LocationResolve
    } else if contains_ascii_icase(id, b"calendar") || contains_ascii_icase(name, b"calendar") {
        if contains_ascii_icase(id, b"create") || contains_ascii_icase(name, b"create") {
            ToolFamily::CalendarCreate
        } else if contains_ascii_icase(id, b"list") || contains_ascii_icase(name, b"list") {
            ToolFamily::CalendarList
        } else {
            ToolFamily::CalendarNext
        }
    } else if contains_ascii_icase(id, b"email")
        || contains_ascii_icase(id, b"mail")
        || contains_ascii_icase(name, b"email")
    {
        if contains_ascii_icase(id, b"search") || contains_ascii_icase(name, b"search") {
            ToolFamily::EmailSearch
        } else if contains_ascii_icase(id, b"send")
            || contains_ascii_icase(name, b"send")
            || id.eq_ignore_ascii_case("email")
        {
            ToolFamily::EmailSend
        } else {
            ToolFamily::Other
        }
    } else if contains_ascii_icase(id, b"contacts.search")
        || contains_ascii_icase(name, b"contacts.search")
    {
        ToolFamily::ContactsSearch
    } else if contains_ascii_icase(id, b"files.search")
        || contains_ascii_icase(name, b"files.search")
    {
        ToolFamily::FilesSearch
    } else if contains_ascii_icase(id, b"travel.search_flights")
        || contains_ascii_icase(name, b"travel.search_flights")
        || contains_ascii_icase(id, b"search_flights")
    {
        ToolFamily::TravelFlights
    } else if contains_ascii_icase(id, b"calc.convert_units")
        || contains_ascii_icase(name, b"calc.convert_units")
    {
        ToolFamily::CalcConvertUnits
    } else if contains_ascii_icase(id, b"calc.evaluate")
        || contains_ascii_icase(name, b"calc.evaluate")
    {
        ToolFamily::CalcEvaluate
    } else {
        ToolFamily::Other
    }
}

fn build_args_for_tool(
    spec: &ToolSpec,
    family: ToolFamily,
    slots: &ExtractedSlots,
    normalized_text: &str,
) -> (Value, f32) {
    let mut map = Map::new();
    let props = spec
        .schema
        .input_schema
        .get("properties")
        .and_then(Value::as_object);

    let has_prop = |name: &str| props.is_some_and(|p| p.contains_key(name));

    match family {
        ToolFamily::WeatherForecast => {
            if let Some(loc) = &slots.location {
                if has_prop("location") || props.is_none() {
                    map.insert("location".to_owned(), Value::String(loc.clone()));
                } else if has_prop("city") {
                    map.insert("city".to_owned(), Value::String(loc.clone()));
                }
            }
            if let Some(date) = &slots.date
                && has_prop("date")
            {
                map.insert("date".to_owned(), Value::String(date.clone()));
            }
            if let Some(units) = &slots.units
                && has_prop("units")
            {
                map.insert("units".to_owned(), Value::String(units.clone()));
            }
            let p_args = if slots.location.is_some() { 0.93 } else { 0.30 };
            (Value::Object(map), p_args)
        }
        ToolFamily::LocationResolve => {
            let query = slots.location.as_ref().or(slots.search_query.as_ref());
            if let Some(q) = query
                && (has_prop("query") || props.is_none())
            {
                map.insert("query".to_owned(), Value::String(q.clone()));
            }
            let p_args = if query.is_some() { 0.92 } else { 0.28 };
            (Value::Object(map), p_args)
        }
        ToolFamily::CalendarNext => {
            if let Some(date) = &slots.date
                && has_prop("date")
            {
                map.insert("date".to_owned(), Value::String(date.clone()));
            }
            if let Some(range) = &slots.range {
                if has_prop("range") {
                    map.insert("range".to_owned(), Value::String(range.clone()));
                }
            } else if slots.date.is_none() && has_prop("range") {
                map.insert("range".to_owned(), Value::String("next_event".to_owned()));
            }
            let p_args = if slots.date.is_some() || slots.range.is_some() {
                0.92
            } else {
                0.86
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::CalendarList => {
            if let Some(date) = &slots.date
                && has_prop("date")
            {
                map.insert("date".to_owned(), Value::String(date.clone()));
            }
            if let Some(range) = &slots.range
                && has_prop("range")
            {
                map.insert("range".to_owned(), Value::String(range.clone()));
            }
            let p_args = if slots.date.is_some() || slots.range.is_some() {
                0.92
            } else {
                0.84
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::CalendarCreate => {
            if let Some(title) = &slots.event_title
                && has_prop("title")
            {
                map.insert("title".to_owned(), Value::String(title.clone()));
            }
            if let Some(start) = build_event_timestamp(slots.date.as_deref(), slots.time.as_deref())
                && has_prop("start_time")
            {
                map.insert("start_time".to_owned(), Value::String(start));
            }
            if let Some(end) =
                build_event_timestamp(slots.date.as_deref(), slots.end_time.as_deref())
                && has_prop("end_time")
            {
                map.insert("end_time".to_owned(), Value::String(end));
            }
            if !slots.attendees.is_empty() && has_prop("attendees") {
                map.insert(
                    "attendees".to_owned(),
                    Value::Array(slots.attendees.iter().cloned().map(Value::String).collect()),
                );
            }
            let filled = usize::from(slots.event_title.is_some())
                + usize::from(slots.time.is_some())
                + usize::from(slots.end_time.is_some() || !slots.attendees.is_empty());
            let p_args = match filled {
                3 => 0.90,
                2 => 0.80,
                1 => 0.45,
                _ => 0.25,
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::EmailSend => {
            if let Some(to) = &slots.recipient {
                if has_prop("to") || props.is_none() {
                    map.insert("to".to_owned(), Value::String(to.clone()));
                } else if has_prop("recipient") {
                    map.insert("recipient".to_owned(), Value::String(to.clone()));
                }
            }
            if let Some(subject) = &slots.subject
                && has_prop("subject")
            {
                map.insert("subject".to_owned(), Value::String(subject.clone()));
            }
            if let Some(body) = &slots.body
                && has_prop("body")
            {
                map.insert("body".to_owned(), Value::String(body.clone()));
            }
            let filled = usize::from(slots.recipient.is_some())
                + usize::from(slots.subject.is_some())
                + usize::from(slots.body.is_some());
            let p_args = match filled {
                3 => 0.90,
                2 => 0.72,
                1 => 0.50,
                _ => 0.25,
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::EmailSearch => {
            if let Some(q) = &slots.search_query
                && has_prop("query")
            {
                map.insert("query".to_owned(), Value::String(q.clone()));
            }
            if let Some(from) = &slots.email_from
                && has_prop("from")
            {
                map.insert("from".to_owned(), Value::String(from.clone()));
            }
            if slots.unread_only && has_prop("unread_only") {
                map.insert("unread_only".to_owned(), Value::Bool(true));
            }
            let p_args = if !map.is_empty() { 0.91 } else { 0.75 };
            (Value::Object(map), p_args)
        }
        ToolFamily::ContactsSearch => {
            let person = slots
                .person_name
                .as_ref()
                .or(slots.recipient.as_ref())
                .or(slots.search_query.as_ref());
            if let Some(name) = person
                && (has_prop("query") || props.is_none())
            {
                map.insert("query".to_owned(), Value::String(name.clone()));
            }
            let p_args = if person.is_some() { 0.92 } else { 0.28 };
            (Value::Object(map), p_args)
        }
        ToolFamily::FilesSearch => {
            if let Some(q) = &slots.search_query
                && has_prop("query")
            {
                map.insert("query".to_owned(), Value::String(q.clone()));
            }
            if let Some(folder) = &slots.folder
                && has_prop("folder")
            {
                map.insert("folder".to_owned(), Value::String(folder.clone()));
            }
            let p_args = if slots.search_query.is_some() || slots.folder.is_some() {
                0.91
            } else {
                0.40
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::TravelFlights => {
            if let Some(origin) = &slots.origin
                && has_prop("origin")
            {
                map.insert("origin".to_owned(), Value::String(origin.clone()));
            }
            if let Some(dest) = &slots.destination
                && has_prop("destination")
            {
                map.insert("destination".to_owned(), Value::String(dest.clone()));
            }
            if let Some(date) = &slots.date
                && has_prop("date")
            {
                map.insert("date".to_owned(), Value::String(date.clone()));
            }
            if let Some(cabin) = &slots.cabin
                && has_prop("cabin")
            {
                map.insert("cabin".to_owned(), Value::String(cabin.clone()));
            }
            if let Some(price) = slots.max_price
                && has_prop("max_price")
                && let Some(num) = Number::from_f64(price)
            {
                map.insert("max_price".to_owned(), Value::Number(num));
            }
            let p_args = match (slots.origin.is_some(), slots.destination.is_some()) {
                (true, true) => 0.93,
                (true, false) | (false, true) => 0.45,
                (false, false) => 0.25,
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::CalcEvaluate => {
            if let Some(expr) = &slots.expression
                && (has_prop("expression") || props.is_none())
            {
                map.insert("expression".to_owned(), Value::String(expr.clone()));
            }
            let p_args = if slots.expression.is_some() {
                0.94
            } else {
                0.28
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::CalcConvertUnits => {
            if let Some(val) = slots.unit_value
                && has_prop("value")
                && let Some(num) = Number::from_f64(val)
            {
                map.insert("value".to_owned(), Value::Number(num));
            }
            if let Some(from_u) = &slots.from_unit
                && has_prop("from_unit")
            {
                map.insert("from_unit".to_owned(), Value::String(from_u.clone()));
            }
            if let Some(to_u) = &slots.to_unit
                && has_prop("to_unit")
            {
                map.insert("to_unit".to_owned(), Value::String(to_u.clone()));
            }
            let filled = usize::from(slots.unit_value.is_some())
                + usize::from(slots.from_unit.is_some())
                + usize::from(slots.to_unit.is_some());
            let p_args = match filled {
                3 => 0.94,
                2 => 0.55,
                1 => 0.35,
                _ => 0.22,
            };
            (Value::Object(map), p_args)
        }
        ToolFamily::Other => build_schema_driven_args(props, slots, normalized_text),
    }
}

fn build_schema_driven_args(
    props: Option<&Map<String, Value>>,
    slots: &ExtractedSlots,
    normalized_text: &str,
) -> (Value, f32) {
    let mut map = Map::new();
    let Some(props) = props else {
        return (Value::Object(map), 0.78);
    };

    for (prop_name, prop_schema) in props {
        let key = prop_name.as_str();
        let prop_type = prop_schema
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or("string");

        if let Some(enum_vals) = prop_schema.get("enum").and_then(Value::as_array)
            && !normalized_text.is_empty()
        {
            for val in enum_vals {
                if let Some(s) = val.as_str() {
                    let norm_s = normalize_for_match(s);
                    if !norm_s.is_empty() && contains_phrase(normalized_text, &norm_s) {
                        map.insert(prop_name.clone(), Value::String(s.to_owned()));
                        break;
                    }
                }
            }
            if map.contains_key(prop_name) {
                continue;
            }
        }

        match key {
            "location" | "city" if prop_type == "string" => {
                if let Some(loc) = &slots.location {
                    map.insert(prop_name.clone(), Value::String(loc.clone()));
                }
            }
            "date" if prop_type == "string" => {
                if let Some(date) = &slots.date {
                    map.insert(prop_name.clone(), Value::String(date.clone()));
                }
            }
            "to" | "recipient" if prop_type == "string" => {
                if let Some(to) = &slots.recipient {
                    map.insert(prop_name.clone(), Value::String(to.clone()));
                }
            }
            "from" | "sender" if prop_type == "string" => {
                if let Some(from) = &slots.email_from {
                    map.insert(prop_name.clone(), Value::String(from.clone()));
                }
            }
            "query" | "q" | "search" | "keyword" if prop_type == "string" => {
                if let Some(q) = slots.search_query.as_ref().or(slots.location.as_ref()) {
                    map.insert(prop_name.clone(), Value::String(q.clone()));
                }
            }
            "folder" | "directory" if prop_type == "string" => {
                if let Some(folder) = &slots.folder {
                    map.insert(prop_name.clone(), Value::String(folder.clone()));
                }
            }
            "max_price" | "price_limit" | "budget" if matches!(prop_type, "number" | "integer") => {
                if let Some(price) = slots.max_price
                    && let Some(num) = Number::from_f64(price)
                {
                    map.insert(prop_name.clone(), Value::Number(num));
                }
            }
            "in_stock_only" | "available_only" if prop_type == "boolean" => {
                if slots.in_stock_only {
                    map.insert(prop_name.clone(), Value::Bool(true));
                }
            }
            "unread_only" if prop_type == "boolean" => {
                if slots.unread_only {
                    map.insert(prop_name.clone(), Value::Bool(true));
                }
            }
            "ticker" | "symbol" | "ticket_id" | "case_id" | "order_id" | "issue_id" | "id"
                if prop_type == "string" =>
            {
                if let Some(tok) = &slots.identifier_token {
                    map.insert(prop_name.clone(), Value::String(tok.clone()));
                }
            }
            _ => {}
        }
    }

    let p_args = if map.is_empty() { 0.78 } else { 0.88 };
    (Value::Object(map), p_args)
}

fn build_event_timestamp(date: Option<&str>, time: Option<&str>) -> Option<String> {
    match (date, time) {
        (Some(d), Some(t)) => Some(format!("{d}T{t}:00Z")),
        (None, Some(t)) => Some(t.to_owned()),
        _ => None,
    }
}

fn count_keyword_hits(words: &[&str], keywords: &[&str]) -> usize {
    words.iter().filter(|w| keywords.contains(w)).count()
}

#[cfg(test)]
mod tests {
    use super::predict_l0;
    use crate::predict::slots::extract_slots;
    use crate::types::{SchemaVersion, ToolId, ToolSchema, ToolSpec, UpstreamId};
    use chrono::Utc;
    use serde_json::json;
    use std::collections::BTreeSet;

    #[test]
    fn ambiguous_city_weather_routes_to_location_resolve() {
        let catalog = vec![
            ToolSpec {
                id: ToolId::new("weather.forecast"),
                name: "weather.forecast".to_owned(),
                description: "Get weather forecast".to_owned(),
                upstream: UpstreamId::new("mock"),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({
                        "type": "object",
                        "properties": {
                            "location": {"type": "string"}
                        },
                        "required": ["location"]
                    }),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["weather.read".to_owned()]),
            },
            ToolSpec {
                id: ToolId::new("location.resolve"),
                name: "location.resolve".to_owned(),
                description: "Resolve ambiguous location".to_owned(),
                upstream: UpstreamId::new("mock"),
                schema: ToolSchema {
                    version: SchemaVersion::new("1"),
                    input_schema: json!({
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"}
                        },
                        "required": ["query"]
                    }),
                    output_schema: None,
                },
                required_scopes: BTreeSet::from(["location.read".to_owned()]),
            },
        ];
        let text = "Check the weekend forecast for Portland please.";
        let slots = extract_slots(text, Utc::now());
        let cands = predict_l0(text, &slots, &catalog, true);
        assert!(!cands.is_empty());
        assert_eq!(cands[0].tool.as_str(), "location.resolve");
        assert_eq!(cands[0].args.to_value().unwrap()["query"], "Portland");
    }
}
