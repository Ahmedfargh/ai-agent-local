mod parser;

use chrono::{Local, NaiveDate, Utc};
use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};
use parser::{eval_expr, format_number};

pub struct DateTimeCalcTool;

#[derive(Deserialize, Default)]
struct DateTimeCalcParams {
    #[serde(default = "default_action")]
    action: String,
    #[serde(default)]
    expr: String,
    #[serde(default)]
    date1: String,
    #[serde(default)]
    date2: String,
}

fn default_action() -> String {
    "now".to_string()
}

impl DateTimeCalcTool {
    pub fn new() -> Self {
        Self
    }
}

impl Default for DateTimeCalcTool {
    fn default() -> Self {
        Self::new()
    }
}

impl AiTool for DateTimeCalcTool {
    fn name(&self) -> &str {
        "datetime_calc"
    }

    fn schema(&self) -> String {
        "datetime_calc(action?: \"now\"|\"calc\"|\"diff\", expr?: string, date1?: \"YYYY-MM-DD\", date2?: \"YYYY-MM-DD\") — current local/UTC time, math evaluator, date diff".to_string()
    }

    fn execute<'a>(&'a self, params: &'a str) -> ToolFuture<'a> {
        Box::pin(async move {
            let p = serde_json::from_str::<DateTimeCalcParams>(params).unwrap_or_else(|_| {
                let s = params.trim();
                if s.is_empty() || s.eq_ignore_ascii_case("now") {
                    DateTimeCalcParams::default()
                } else {
                    DateTimeCalcParams {
                        action: "calc".into(),
                        expr: s.into(),
                        ..Default::default()
                    }
                }
            });

            match p.action.as_str() {
                "now" => {
                    let local = Local::now();
                    let utc = Utc::now();
                    Ok(format!(
                        "local: {}\nutc: {}\nunix: {}",
                        local.format("%Y-%m-%d %H:%M:%S %:z (%A)"),
                        utc.format("%Y-%m-%dT%H:%M:%SZ"),
                        utc.timestamp()
                    ))
                }
                "calc" => {
                    if p.expr.trim().is_empty() {
                        return Err("Missing 'expr' for calc action".into());
                    }
                    let val = eval_expr(&p.expr)?;
                    if !val.is_finite() {
                        return Err("Math result is undefined (NaN or Inf)".into());
                    }
                    Ok(format_number(val))
                }
                "diff" => {
                    if p.date1.trim().is_empty() {
                        return Err("Missing 'date1' (YYYY-MM-DD) for diff action".into());
                    }
                    let d1 = parse_date(&p.date1)?;
                    let d2 = if p.date2.trim().is_empty() {
                        Local::now().date_naive()
                    } else {
                        parse_date(&p.date2)?
                    };
                    let days = (d2 - d1).num_days();
                    Ok(format!(
                        "{d1} -> {d2}: {days} days ({:.2} weeks)",
                        days as f64 / 7.0
                    ))
                }
                other => Err(format!(
                    "Unknown datetime_calc action '{other}'. Use: now, calc, diff"
                )),
            }
        })
    }
}

fn parse_date(raw: &str) -> Result<NaiveDate, String> {
    let trimmed = raw.trim();
    let date_part = trimmed.get(..10).unwrap_or(trimmed);
    NaiveDate::parse_from_str(date_part, "%Y-%m-%d")
        .map_err(|e| format!("Invalid date '{raw}' (expected YYYY-MM-DD): {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evaluates_math_precedence_and_functions() {
        assert_eq!(format_number(eval_expr("2 + 3 * 4").unwrap()), "14");
        assert_eq!(format_number(eval_expr("(2 + 3) ^ 2").unwrap()), "25");
        assert_eq!(format_number(eval_expr("sqrt(144) + abs(-3)").unwrap()), "15");
    }

    #[test]
    fn computes_date_difference() {
        let d1 = parse_date("2026-01-01").unwrap();
        let d2 = parse_date("2026-01-15").unwrap();
        assert_eq!((d2 - d1).num_days(), 14);
    }
}
