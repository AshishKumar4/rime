//! The one JSON reader of nvgpu-lean's exports (`facts-*.json`, `nvgpu-lean-ptx-ops`): a minimal document model
//! with no dependencies.

use std::collections::BTreeMap;

use crate::FactsError;

/// A JSON value.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            Self::Obj(m) => Some(m),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            Self::Arr(a) => Some(a),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

/// The value `text` holds, which is all of it but whitespace.
pub fn parse(text: &str) -> Result<JsonVal, FactsError> {
    let mut parser = JsonParser::new(text);
    let value = parser.parse_value()?;
    match parser.peek() {
        None => Ok(value),
        Some(_) => Err(FactsError::InvalidJson(format!("more after the value at offset {}", parser.pos))),
    }
}

struct JsonParser<'a> {
    text: &'a str,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            text: input,
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal, FactsError> {
        match self.peek() {
            Some(b'{') => self.parse_object(),
            Some(b'[') => self.parse_array(),
            Some(b'"') => self.parse_string().map(JsonVal::Str),
            Some(b't') => self.expect_lit(b"true", JsonVal::Bool(true)),
            Some(b'f') => self.expect_lit(b"false", JsonVal::Bool(false)),
            Some(b'n') => self.expect_lit(b"null", JsonVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            other => Err(FactsError::InvalidJson(format!(
                "unexpected byte {other:?} at offset {}",
                self.pos
            ))),
        }
    }

    fn expect_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, FactsError> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(FactsError::InvalidJson(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_string(&mut self) -> Result<String, FactsError> {
        self.skip_ws();
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err(FactsError::InvalidJson(format!(
                "expected '\"' at offset {}",
                self.pos
            )));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            // What stands before a quote or a backslash, taken whole: either is a character of its own.
            let start = self.pos;
            while self.bytes.get(self.pos).is_some_and(|b| !matches!(b, b'"' | b'\\')) {
                self.pos += 1;
            }
            out.push_str(self.text.get(start..self.pos).ok_or_else(|| {
                FactsError::InvalidJson(format!("a character split by an escape at offset {start}"))
            })?);
            let Some(&b) = self.bytes.get(self.pos) else { break };
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if self.pos >= self.bytes.len() {
                return Err(FactsError::InvalidJson("unterminated string escape".into()));
            }
            let esc = self.bytes[self.pos];
            self.pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'b' => out.push('\u{0008}'),
                b'f' => out.push('\u{000c}'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' => {
                    if self.pos + 4 > self.bytes.len() {
                        return Err(FactsError::InvalidJson("short \\u escape".into()));
                    }
                    let hex = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
                        .map_err(|e| FactsError::InvalidJson(e.to_string()))?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|e| FactsError::InvalidJson(e.to_string()))?;
                    self.pos += 4;
                    if let Some(ch) = char::from_u32(code) {
                        out.push(ch);
                    }
                }
                other => out.push(other as char),
            }
        }
        Err(FactsError::InvalidJson("unterminated string".into()))
    }

    fn parse_number(&mut self) -> Result<JsonVal, FactsError> {
        self.skip_ws();
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        while self.pos < self.bytes.len()
            && matches!(
                self.bytes[self.pos],
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-'
            )
        {
            self.pos += 1;
        }
        let slice = &self.text[start..self.pos];
        let val: f64 = slice
            .parse()
            .map_err(|e| FactsError::InvalidJson(format!("bad number {slice:?}: {e}")))?;
        Ok(JsonVal::Num(val))
    }

    fn parse_array(&mut self) -> Result<JsonVal, FactsError> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Arr(items));
                }
                other => {
                    return Err(FactsError::InvalidJson(format!(
                        "expected ',' or ']' in array, got {other:?} at {}",
                        self.pos
                    )));
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal, FactsError> {
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Obj(map));
        }
        loop {
            let key = self.parse_string()?;
            if self.peek() != Some(b':') {
                return Err(FactsError::InvalidJson(format!(
                    "expected ':' after key {key:?} at {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            map.insert(key, val);
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Obj(map));
                }
                other => {
                    return Err(FactsError::InvalidJson(format!(
                        "expected ',' or '}}' in object, got {other:?} at {}",
                        self.pos
                    )));
                }
            }
        }
    }
}
