use serde_json::Value;
use specflow_core::fast_path::{FastPathRegistry, FastPathRenderer};
use specflow_core::types::EvidenceItem;

struct CalcEvaluateRenderer;
impl FastPathRenderer for CalcEvaluateRenderer {
    fn tool_name(&self) -> &str {
        "calc.evaluate"
    }

    fn try_render(&self, item: &EvidenceItem, _verified_args: &Value) -> Option<String> {
        let expr = item.data.get("expression")?.as_str()?;
        let result = item.data.get("result")?;
        let formatted = format_number(result)?;
        Some(format!("{expr} equals {formatted}."))
    }
}

struct CalcConvertRenderer;
impl FastPathRenderer for CalcConvertRenderer {
    fn tool_name(&self) -> &str {
        "calc.convert_units"
    }

    fn try_render(&self, item: &EvidenceItem, _verified_args: &Value) -> Option<String> {
        let input = format_number(
            item.data
                .get("input_value")
                .or_else(|| item.data.get("value"))?,
        )?;
        let from_u = item.data.get("from_unit")?.as_str()?;
        let output = format_number(
            item.data
                .get("result")
                .or_else(|| item.data.get("output_value"))?,
        )?;
        let to_u = item.data.get("to_unit")?.as_str()?;
        Some(format!("{input} {from_u} is {output} {to_u}."))
    }
}

struct WeatherForecastRenderer;
impl FastPathRenderer for WeatherForecastRenderer {
    fn tool_name(&self) -> &str {
        "weather.forecast"
    }

    fn allows_turn_text(&self, final_text: Option<&str>) -> bool {
        let Some(text) = final_text else {
            return true;
        };
        let lower = text.to_ascii_lowercase();
        !lower.contains("weekend")
            && !lower.contains("this week")
            && !lower.contains("next week")
            && !lower.contains("forecast for the next")
    }

    fn try_render(&self, item: &EvidenceItem, _verified_args: &Value) -> Option<String> {
        let loc = item.data.get("location")?.as_str()?;
        let temp = format_number(
            item.data
                .get("temperature_c")
                .or_else(|| item.data.get("temp_c"))?,
        )?;
        let cond = item
            .data
            .get("condition")
            .and_then(Value::as_str)
            .unwrap_or("clear")
            .replace('_', " ");
        let date = item.data.get("date").and_then(Value::as_str);
        match date {
            Some(d) if !d.is_empty() => Some(format!(
                "The forecast for {loc} on {d} is {cond} with a temperature of {temp} degrees Celsius."
            )),
            _ => Some(format!(
                "The weather in {loc} is {cond} at {temp} degrees Celsius."
            )),
        }
    }
}

struct CalendarNextEventRenderer;
impl FastPathRenderer for CalendarNextEventRenderer {
    fn tool_name(&self) -> &str {
        "calendar.next_event"
    }

    fn try_render(&self, item: &EvidenceItem, _verified_args: &Value) -> Option<String> {
        let title = item.data.get("title")?.as_str()?;
        let start = item
            .data
            .get("start_time")
            .or_else(|| item.data.get("start"))
            .and_then(Value::as_str)?;
        let location = item.data.get("location").and_then(Value::as_str);
        match location {
            Some(loc) if !loc.is_empty() => {
                Some(format!("Your next meeting is {title} at {start} in {loc}."))
            }
            _ => Some(format!("Your next meeting is {title} at {start}.")),
        }
    }
}

struct CalendarListEventsRenderer;
impl FastPathRenderer for CalendarListEventsRenderer {
    fn tool_name(&self) -> &str {
        "calendar.list_events"
    }

    fn try_render(&self, item: &EvidenceItem, _verified_args: &Value) -> Option<String> {
        let events = item.data.get("events")?.as_array()?;
        if events.is_empty() {
            return Some("You have no scheduled events.".to_owned());
        }
        let first_title = events[0].get("title").and_then(Value::as_str)?;
        let first_start = events[0]
            .get("start_time")
            .or_else(|| events[0].get("start"))
            .and_then(Value::as_str)?;
        if events.len() == 1 {
            Some(format!("You have 1 event: {first_title} at {first_start}."))
        } else {
            Some(format!(
                "You have {} events, starting with {first_title} at {first_start}.",
                events.len()
            ))
        }
    }
}

fn format_number(val: &Value) -> Option<String> {
    if let Some(i) = val.as_i64() {
        return Some(i.to_string());
    }
    if let Some(f) = val.as_f64() {
        if (f.fract()).abs() < 1e-6 {
            return Some(format!("{:.0}", f));
        }
        return Some(format!("{:.2}", f));
    }
    val.as_str().map(ToOwned::to_owned)
}

pub fn build_default_fast_path_registry() -> FastPathRegistry {
    let mut reg = FastPathRegistry::new();
    reg.register(Box::new(CalcEvaluateRenderer));
    reg.register(Box::new(CalcConvertRenderer));
    reg.register(Box::new(WeatherForecastRenderer));
    reg.register(Box::new(CalendarNextEventRenderer));
    reg.register(Box::new(CalendarListEventsRenderer));
    reg
}
