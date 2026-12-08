use chrono::{DateTime, Datelike, Duration, NaiveDate, Utc, Weekday};
use serde_json::{Map, Value};

use crate::policy::ToolEquivalencePolicy;
use crate::types::{AuthContext, CanonicalArgs, ToolId};

pub fn canonicalize_tool_args(
    tool: &ToolId,
    raw: &Value,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> CanonicalArgs {
    canonicalize_tool_args_with_schema(tool, raw, None, auth, now_wall)
}

pub fn canonicalize_tool_args_with_schema(
    tool: &ToolId,
    raw: &Value,
    schema: Option<&Value>,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> CanonicalArgs {
    canonicalize_tool_args_with_policy(
        tool,
        raw,
        schema,
        &ToolEquivalencePolicy::default(),
        auth,
        now_wall,
    )
}

pub fn canonicalize_tool_args_with_policy(
    _tool: &ToolId,
    raw: &Value,
    schema: Option<&Value>,
    equivalence: &ToolEquivalencePolicy,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> CanonicalArgs {
    let normalized = canonicalize_value_with_policy(raw, schema, equivalence, auth, now_wall);
    CanonicalArgs::from_value(&normalized).unwrap_or_else(|_| {
        CanonicalArgs::from_value(raw).unwrap_or_else(|_| CanonicalArgs::empty_object())
    })
}

pub fn canonicalize_canonical_args(
    tool: &ToolId,
    args: &CanonicalArgs,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> CanonicalArgs {
    canonicalize_canonical_args_with_schema(tool, args, None, auth, now_wall)
}

pub fn canonicalize_canonical_args_with_schema(
    tool: &ToolId,
    args: &CanonicalArgs,
    schema: Option<&Value>,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> CanonicalArgs {
    canonicalize_canonical_args_with_policy(
        tool,
        args,
        schema,
        &ToolEquivalencePolicy::default(),
        auth,
        now_wall,
    )
}

pub fn canonicalize_canonical_args_with_policy(
    tool: &ToolId,
    args: &CanonicalArgs,
    schema: Option<&Value>,
    equivalence: &ToolEquivalencePolicy,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> CanonicalArgs {
    if equivalence.is_strict() {
        return args.clone();
    }
    match args.to_value() {
        Ok(val) => {
            canonicalize_tool_args_with_policy(tool, &val, schema, equivalence, auth, now_wall)
        }
        Err(_) => args.clone(),
    }
}

pub fn canonicalize_value(
    _tool_name: &str,
    raw: &Value,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> Value {
    canonicalize_value_with_schema("", raw, None, auth, now_wall)
}

pub fn canonicalize_value_with_schema(
    _tool_name: &str,
    raw: &Value,
    schema: Option<&Value>,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> Value {
    canonicalize_value_with_policy(
        raw,
        schema,
        &ToolEquivalencePolicy::default(),
        auth,
        now_wall,
    )
}

pub fn canonicalize_value_with_policy(
    raw: &Value,
    schema: Option<&Value>,
    equivalence: &ToolEquivalencePolicy,
    auth: &AuthContext,
    now_wall: DateTime<Utc>,
) -> Value {
    if equivalence.is_strict() {
        return raw.clone();
    }
    let Some(obj) = raw.as_object() else {
        return raw.clone();
    };

    let ref_date = local_reference_date(now_wall, &auth.timezone);
    let schema_props = schema
        .and_then(|s| s.get("properties"))
        .and_then(Value::as_object);
    let required_keys: Vec<&str> = schema
        .and_then(|s| s.get("required"))
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default();

    let mut out = Map::new();
    for (k, v) in obj {
        let is_required = required_keys.contains(&k.as_str());
        if !is_required {
            if equivalence.strip_null_optional && v.is_null() {
                continue;
            }
            if equivalence.strip_empty_optional_strings
                && v.as_str().is_some_and(|s| s.trim().is_empty())
                && schema_props
                    .and_then(|p| p.get(k))
                    .and_then(|p| p.get("type"))
                    .and_then(Value::as_str)
                    == Some("string")
            {
                continue;
            }
            if let Some(default_val) = equivalence.omit_defaults.get(k)
                && default_val == v
            {
                continue;
            }
        }

        let mut next_val = v.clone();
        if equivalence.resolve_relative_dates.contains(k)
            && let Some(s) = next_val.as_str()
            && let Some(iso) = resolve_strict_date_expr(s, ref_date)
        {
            next_val = Value::String(iso);
        } else if equivalence.case_insensitive_fields.contains(k)
            && let Some(s) = next_val.as_str()
        {
            next_val = Value::String(collapse_whitespace(s).to_ascii_lowercase());
        } else if equivalence.normalize_json_numbers
            && let Value::Number(n) = &next_val
            && schema_props
                .and_then(|p| p.get(k))
                .and_then(|p| p.get("type"))
                .and_then(Value::as_str)
                == Some("number")
            && n.as_i64().is_none()
            && n.as_u64().is_none()
            && let Some(f) = n.as_f64()
            && f.is_finite()
            && f.fract() == 0.0
            && f >= (i64::MIN as f64)
            && f <= (i64::MAX as f64)
        {
            next_val = Value::Number((f as i64).into());
        }

        out.insert(k.clone(), next_val);
    }

    Value::Object(out)
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn tz_offset_hours(tz: &str) -> i64 {
    match tz.trim() {
        "UTC" | "Etc/UTC" | "GMT" | "Europe/London" | "Europe/Lisbon" => 0,
        "Europe/Paris" | "Europe/Berlin" | "Europe/Madrid" => 1,
        "America/New_York" => -5,
        "America/Chicago" => -6,
        "America/Denver" => -7,
        "America/Los_Angeles" => -8,
        "Asia/Tokyo" => 9,
        _ => 0,
    }
}

fn local_reference_date(now_wall: DateTime<Utc>, timezone: &str) -> NaiveDate {
    if let Ok(offset) = timezone.parse::<chrono::FixedOffset>() {
        return now_wall.with_timezone(&offset).date_naive();
    }
    let shifted = now_wall + Duration::hours(tz_offset_hours(timezone));
    shifted.date_naive()
}

pub fn resolve_strict_date_expr(raw: &str, ref_date: NaiveDate) -> Option<String> {
    let cleaned = raw.trim().to_ascii_lowercase();
    if cleaned.len() == 10 && NaiveDate::parse_from_str(&cleaned, "%Y-%m-%d").is_ok() {
        return Some(cleaned);
    }
    let resolved = match cleaned.as_str() {
        "today" => Some(ref_date),
        "tomorrow" => Some(ref_date + Duration::days(1)),
        "yesterday" => Some(ref_date - Duration::days(1)),
        _ => None,
    };
    resolved.map(|d| d.format("%Y-%m-%d").to_string())
}

pub fn resolve_date_expr(raw: &str, ref_date: NaiveDate) -> Option<String> {
    let cleaned = collapse_whitespace(raw).to_ascii_lowercase();
    if cleaned.len() == 10 && NaiveDate::parse_from_str(&cleaned, "%Y-%m-%d").is_ok() {
        return Some(cleaned);
    }
    let resolved = match cleaned.as_str() {
        "today" | "tonight" | "this morning" | "this afternoon" | "this evening" | "now" => {
            Some(ref_date)
        }
        "tomorrow" | "tomorrow morning" | "tomorrow afternoon" | "tomorrow evening" => {
            Some(ref_date + Duration::days(1))
        }
        "yesterday" => Some(ref_date - Duration::days(1)),
        "day after tomorrow" => Some(ref_date + Duration::days(2)),
        other => parse_weekday_expr(other, ref_date),
    };
    resolved.map(|d| d.format("%Y-%m-%d").to_string())
}

fn parse_weekday_expr(lower: &str, ref_date: NaiveDate) -> Option<NaiveDate> {
    let (force_next, word) = if let Some(rest) = lower.strip_prefix("next ") {
        (true, rest.trim())
    } else if let Some(rest) = lower.strip_prefix("this ") {
        (false, rest.trim())
    } else {
        (false, lower)
    };
    let target = match word {
        "monday" | "mon" => Weekday::Mon,
        "tuesday" | "tue" => Weekday::Tue,
        "wednesday" | "wed" => Weekday::Wed,
        "thursday" | "thu" => Weekday::Thu,
        "friday" | "fri" => Weekday::Fri,
        "saturday" | "sat" => Weekday::Sat,
        "sunday" | "sun" => Weekday::Sun,
        _ => return None,
    };
    let cur = ref_date.weekday().num_days_from_monday() as i64;
    let tgt = target.num_days_from_monday() as i64;
    let mut delta = (tgt - cur).rem_euclid(7);
    if delta == 0 && force_next {
        delta = 7;
    }
    Some(ref_date + Duration::days(delta))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};

    use chrono::TimeZone;
    use serde_json::json;

    use super::*;
    use crate::types::{PolicyEpoch, PrincipalId, TenantId};

    fn test_auth(tz: &str) -> AuthContext {
        AuthContext {
            tenant: TenantId::new("t1"),
            principal: PrincipalId::new("u1"),
            scopes: BTreeSet::from(["weather.read".to_owned()]),
            policy_epoch: PolicyEpoch(1),
            locale: "en-US".to_owned(),
            timezone: tz.to_owned(),
        }
    }

    #[test]
    fn strict_default_preserves_exact_wire_arguments() {
        let now = Utc.with_ymd_and_hms(2026, 12, 4, 15, 0, 0).unwrap();
        let auth = test_auth("UTC");

        let flight_tomorrow = canonicalize_tool_args(
            &ToolId::new("travel.search_flights"),
            &json!({"origin": "Lisbon", "destination": "Madrid", "date": "tomorrow", "cabin": "economy"}),
            &auth,
            now,
        );
        let flight_iso_no_cabin = canonicalize_tool_args(
            &ToolId::new("travel.search_flights"),
            &json!({"origin": "LIS", "destination": "MAD", "date": "2026-12-05"}),
            &auth,
            now,
        );
        assert_ne!(flight_tomorrow, flight_iso_no_cabin);

        let unit_short = canonicalize_tool_args(
            &ToolId::new("calc.convert_units"),
            &json!({"value": 100, "from_unit": "km", "to_unit": "mi"}),
            &auth,
            now,
        );
        let unit_long = canonicalize_tool_args(
            &ToolId::new("calc.convert_units"),
            &json!({"value": 100, "from_unit": "kilometers", "to_unit": "miles"}),
            &auth,
            now,
        );
        assert_ne!(unit_short, unit_long);

        let expr_spaced = canonicalize_tool_args(
            &ToolId::new("calc.evaluate"),
            &json!({"expression": "15% of 320"}),
            &auth,
            now,
        );
        let expr_compact = canonicalize_tool_args(
            &ToolId::new("calc.evaluate"),
            &json!({"expression": "15%of320"}),
            &auth,
            now,
        );
        assert_ne!(expr_spaced, expr_compact);
    }

    #[test]
    fn explicit_equivalence_policy_applies_only_contracted_rules() {
        let now = Utc.with_ymd_and_hms(2026, 12, 4, 15, 0, 0).unwrap();
        let auth = test_auth("UTC");
        let wx_tool = ToolId::new("weather.forecast");
        let wx_policy = ToolEquivalencePolicy {
            resolve_relative_dates: BTreeSet::from(["date".to_owned()]),
            omit_defaults: BTreeMap::from([("units".to_owned(), json!("metric"))]),
            ..ToolEquivalencePolicy::default()
        };

        let a = canonicalize_tool_args_with_policy(
            &wx_tool,
            &json!({"location": "Tokyo", "date": "tomorrow", "units": "metric"}),
            None,
            &wx_policy,
            &auth,
            now,
        );
        let b = canonicalize_tool_args_with_policy(
            &wx_tool,
            &json!({"location": "Tokyo", "date": "2026-12-05"}),
            None,
            &wx_policy,
            &auth,
            now,
        );
        assert_eq!(a, b);

        // Typos like "todays" must NEVER be equated to "today"
        let typo = canonicalize_tool_args_with_policy(
            &wx_tool,
            &json!({"location": "Lisbon", "date": "todays"}),
            None,
            &wx_policy,
            &auth,
            now,
        );
        let today = canonicalize_tool_args_with_policy(
            &wx_tool,
            &json!({"location": "Lisbon", "date": "today"}),
            None,
            &wx_policy,
            &auth,
            now,
        );
        assert_ne!(typo, today);

        // Location is NOT case-folded unless explicitly contracted
        let lower_loc = canonicalize_tool_args_with_policy(
            &wx_tool,
            &json!({"location": "tokyo", "date": "tomorrow"}),
            None,
            &wx_policy,
            &auth,
            now,
        );
        assert_ne!(a, lower_loc);

        // Numeric normalization applies only when schema type == "number" and value is finite whole
        let calc_schema = json!({
            "type": "object",
            "properties": {
                "value": {"type": "number"},
                "from_unit": {"type": "string"},
                "to_unit": {"type": "string"}
            }
        });
        let num_policy = ToolEquivalencePolicy {
            normalize_json_numbers: true,
            ..ToolEquivalencePolicy::default()
        };
        let c_int = canonicalize_tool_args_with_policy(
            &ToolId::new("calc.convert_units"),
            &json!({"value": 100, "from_unit": "km", "to_unit": "mi"}),
            Some(&calc_schema),
            &num_policy,
            &auth,
            now,
        );
        let c_flt = canonicalize_tool_args_with_policy(
            &ToolId::new("calc.convert_units"),
            &json!({"value": 100.0, "from_unit": "km", "to_unit": "mi"}),
            Some(&calc_schema),
            &num_policy,
            &auth,
            now,
        );
        assert_eq!(c_int, c_flt);
    }
}
