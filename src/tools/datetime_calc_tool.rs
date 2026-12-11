use chrono::{Local, NaiveDate, Utc};
use serde::Deserialize;

use crate::tools::interface::{AiTool, ToolFuture};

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

fn format_number(v: f64) -> String {
    let rounded = (v * 1e12).round() / 1e12;
    if (rounded - rounded.round()).abs() < 1e-11 && rounded.abs() < 1e15 {
        format!("{}", rounded.round() as i64)
    } else {
        format!("{rounded}")
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Num(f64),
    Ident(String),
    Op(char),
    LParen,
    RParen,
}

fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c.is_ascii_digit() || c == '.' {
            let start = i;
            let mut seen_dot = c == '.';
            i += 1;
            while i < chars.len() {
                let ch = chars[i];
                if ch.is_ascii_digit() {
                    i += 1;
                } else if ch == '.' && !seen_dot {
                    seen_dot = true;
                    i += 1;
                } else if (ch == 'e' || ch == 'E')
                    && i + 1 < chars.len()
                    && (chars[i + 1].is_ascii_digit()
                        || chars[i + 1] == '+'
                        || chars[i + 1] == '-')
                {
                    i += 2;
                } else {
                    break;
                }
            }
            let num_str: String = chars[start..i].iter().collect();
            let val: f64 = num_str
                .parse()
                .map_err(|_| format!("Invalid number '{num_str}'"))?;
            tokens.push(Token::Num(val));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            i += 1;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let name: String = chars[start..i].iter().collect();
            tokens.push(Token::Ident(name.to_ascii_lowercase()));
            continue;
        }
        match c {
            '+' | '-' | '*' | '/' | '%' | '^' => {
                tokens.push(Token::Op(c));
                i += 1;
            }
            '(' => {
                tokens.push(Token::LParen);
                i += 1;
            }
            ')' => {
                tokens.push(Token::RParen);
                i += 1;
            }
            _ => return Err(format!("Unexpected character '{c}' in expression")),
        }
    }

    Ok(tokens)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn parse_add_sub(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_mul_div()?;
        while let Some(Token::Op(op)) = self.peek().cloned() {
            if op != '+' && op != '-' {
                break;
            }
            self.next();
            let rhs = self.parse_mul_div()?;
            lhs = if op == '+' { lhs + rhs } else { lhs - rhs };
        }
        Ok(lhs)
    }

    fn parse_mul_div(&mut self) -> Result<f64, String> {
        let mut lhs = self.parse_power()?;
        while let Some(Token::Op(op)) = self.peek().cloned() {
            if op != '*' && op != '/' && op != '%' {
                break;
            }
            self.next();
            let rhs = self.parse_power()?;
            lhs = match op {
                '*' => lhs * rhs,
                '/' => {
                    if rhs == 0.0 {
                        return Err("Division by zero".into());
                    }
                    lhs / rhs
                }
                '%' => {
                    if rhs == 0.0 {
                        return Err("Modulo by zero".into());
                    }
                    lhs % rhs
                }
                _ => unreachable!(),
            };
        }
        Ok(lhs)
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_unary()?;
        if let Some(Token::Op('^')) = self.peek() {
            self.next();
            let exp = self.parse_power()?;
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek().cloned() {
            Some(Token::Op('-')) => {
                self.next();
                Ok(-self.parse_unary()?)
            }
            Some(Token::Op('+')) => {
                self.next();
                self.parse_unary()
            }
            _ => self.parse_primary(),
        }
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.next() {
            Some(Token::Num(n)) => Ok(n),
            Some(Token::LParen) => {
                let val = self.parse_add_sub()?;
                match self.next() {
                    Some(Token::RParen) => Ok(val),
                    _ => Err("Missing closing ')'".into()),
                }
            }
            Some(Token::Ident(name)) => {
                if matches!(self.peek(), Some(Token::LParen)) {
                    self.next();
                    let arg = self.parse_add_sub()?;
                    if !matches!(self.next(), Some(Token::RParen)) {
                        return Err(format!("Missing ')' after function '{name}'"));
                    }
                    eval_func(&name, arg)
                } else {
                    match name.as_str() {
                        "pi" => Ok(std::f64::consts::PI),
                        "e" => Ok(std::f64::consts::E),
                        _ => Err(format!("Unknown identifier '{name}'")),
                    }
                }
            }
            other => Err(format!("Unexpected token: {other:?}")),
        }
    }
}

fn eval_func(name: &str, arg: f64) -> Result<f64, String> {
    match name {
        "sqrt" => Ok(arg.sqrt()),
        "abs" => Ok(arg.abs()),
        "round" => Ok(arg.round()),
        "floor" => Ok(arg.floor()),
        "ceil" => Ok(arg.ceil()),
        "sin" => Ok(arg.sin()),
        "cos" => Ok(arg.cos()),
        "tan" => Ok(arg.tan()),
        "ln" => Ok(arg.ln()),
        "log10" => Ok(arg.log10()),
        _ => Err(format!("Unknown function '{name}'")),
    }
}

pub fn eval_expr(expr: &str) -> Result<f64, String> {
    let tokens = tokenize(expr)?;
    if tokens.is_empty() {
        return Err("Empty expression".into());
    }
    let mut parser = Parser { tokens, pos: 0 };
    let value = parser.parse_add_sub()?;
    if parser.pos < parser.tokens.len() {
        return Err("Unexpected trailing tokens in expression".into());
    }
    Ok(value)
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
