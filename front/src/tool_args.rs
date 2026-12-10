//! Tool-call `function.arguments` as a client sends them back, read so that rendering keeps the
//! order of the arguments and the text of their values.
//!
//! The usual form is a JSON string: the arguments text this server returned. Its top level is
//! read by a strict scanner into `(key, value text)` spans in order; every span is validated by
//! a real `serde_json` parse before its text is used, so the meaning is what `serde_json` gives
//! the whole text. A JSON object sent as such is read member by member in document order.

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use std::collections::HashMap;
use std::fmt;

/// Most arguments (members, repeated keys included) one tool call may carry.
pub const MAX_CALL_ARGUMENTS: usize = 1024;
/// Largest arguments text of one tool call, in bytes.
pub const MAX_CALL_ARGUMENT_BYTES: usize = 4 << 20;
/// Largest total arguments text of all tool calls in one request, in bytes.
pub const MAX_REQUEST_ARGUMENT_BYTES: usize = 16 << 20;

/// `function.arguments` as sent.
#[derive(Clone, Debug, serde::Serialize)]
pub enum Arguments {
    /// A JSON string.
    Text(String),
    /// A JSON object, members in document order; a repeated key keeps its last value at the
    /// position of its first occurrence, as a JSON parser that keeps insertion order does.
    Object(Vec<(String, OrderedJson)>),
    /// Any other JSON value (rejected when rendered).
    Other,
}

/// A JSON value whose objects keep their members in document order.
#[derive(Clone, Debug, serde::Serialize)]
pub enum OrderedJson {
    Null,
    Bool(bool),
    U64(u64),
    I64(i64),
    F64(f64),
    Str(String),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

/// Keeps the first position and the last value of every key.
fn merge_repeated<V>(entries: Vec<(String, V)>) -> Vec<(String, V)> {
    let mut out: Vec<(String, V)> = Vec::with_capacity(entries.len());
    let mut at: HashMap<String, usize> = HashMap::new();
    for (key, value) in entries {
        match at.get(&key) {
            Some(&i) => out[i].1 = value,
            None => {
                at.insert(key.clone(), out.len());
                out.push((key, value));
            }
        }
    }
    out
}

struct OrderedVisitor;

impl<'de> Visitor<'de> for OrderedVisitor {
    type Value = OrderedJson;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON value")
    }

    fn visit_bool<E>(self, v: bool) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Bool(v))
    }

    fn visit_u64<E>(self, v: u64) -> Result<OrderedJson, E> {
        Ok(OrderedJson::U64(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<OrderedJson, E> {
        Ok(OrderedJson::I64(v))
    }

    fn visit_f64<E>(self, v: f64) -> Result<OrderedJson, E> {
        Ok(OrderedJson::F64(v))
    }

    fn visit_str<E>(self, v: &str) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Str(v.to_string()))
    }

    fn visit_string<E>(self, v: String) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Str(v))
    }

    fn visit_unit<E>(self) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Null)
    }

    fn visit_none<E>(self) -> Result<OrderedJson, E> {
        Ok(OrderedJson::Null)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<OrderedJson, A::Error> {
        let mut items = Vec::new();
        while let Some(item) = seq.next_element()? {
            items.push(item);
        }
        Ok(OrderedJson::Array(items))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<OrderedJson, A::Error> {
        let mut entries = Vec::new();
        while let Some(entry) = map.next_entry::<String, OrderedJson>()? {
            entries.push(entry);
        }
        Ok(OrderedJson::Object(merge_repeated(entries)))
    }
}

impl<'de> Deserialize<'de> for OrderedJson {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_any(OrderedVisitor)
    }
}

impl<'de> Deserialize<'de> for Arguments {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        Ok(match OrderedJson::deserialize(d)? {
            OrderedJson::Str(s) => Self::Text(s),
            OrderedJson::Object(entries) => Self::Object(entries),
            _ => Self::Other,
        })
    }
}

/// XTML type of a JSON value from the first byte of its (validated) text.
fn literal_type(literal: &str) -> &'static str {
    match literal.as_bytes().first() {
        Some(b'"') => "string",
        Some(b'{') => "object",
        Some(b'[') => "array",
        Some(b't' | b'f') => "boolean",
        Some(b'n') => "null",
        _ => "number",
    }
}

fn skip_ws(s: &str, i: usize) -> usize {
    i + s[i..].len() - s[i..].trim_start_matches([' ', '\t', '\n', '\r']).len()
}

/// Byte offset just past the JSON string literal that starts at `i` (`s[i] == '"'`).
fn json_string_end(s: &str, i: usize) -> Option<usize> {
    let b = s.as_bytes();
    let mut j = i + 1;
    while j < b.len() {
        match b[j] {
            b'\\' => j += 2,
            b'"' => return Some(j + 1),
            _ => j += 1,
        }
    }
    None
}

/// Byte offset just past the JSON value that starts at `i`, found without building it.
fn json_value_end(s: &str, i: usize) -> Option<usize> {
    let b = s.as_bytes();
    match *b.get(i)? {
        b'"' => json_string_end(s, i),
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut j = i;
            while j < b.len() {
                match b[j] {
                    b'"' => {
                        j = json_string_end(s, j)?;
                        continue;
                    }
                    b'{' | b'[' => depth += 1,
                    b'}' | b']' => {
                        depth = depth.checked_sub(1)?;
                        if depth == 0 {
                            return Some(j + 1);
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            None
        }
        _ => {
            let end = s[i..]
                .find([',', '}', ']', ' ', '\t', '\n', '\r'])
                .map_or(s.len(), |k| i + k);
            (end > i).then_some(end)
        }
    }
}

/// One top-level argument: key, XTML type, and its JSON text (a string value still encoded).
pub type ArgSpan<'s> = (String, &'static str, &'s str);

/// Reads `s` as one JSON object, top level only, in order. `Ok(None)` when `s` is not exactly
/// one well-formed JSON object (surrounding whitespace allowed): such text is rendered as it is.
/// Every key and value span is validated by `serde_json`, so malformed text is never passed on
/// as a typed argument. More than `MAX_CALL_ARGUMENTS` members is an error.
pub fn scan_object(s: &str) -> Result<Option<Vec<ArgSpan<'_>>>, String> {
    let mut i = skip_ws(s, 0);
    if s.as_bytes().get(i) != Some(&b'{') {
        return Ok(None);
    }
    i = skip_ws(s, i + 1);
    let mut spans: Vec<(String, &str)> = Vec::new();
    if s.as_bytes().get(i) == Some(&b'}') {
        return Ok((skip_ws(s, i + 1) == s.len()).then(Vec::new));
    }
    loop {
        if spans.len() == MAX_CALL_ARGUMENTS {
            return Err(format!(
                "a tool call has more than {MAX_CALL_ARGUMENTS} arguments"
            ));
        }
        if s.as_bytes().get(i) != Some(&b'"') {
            return Ok(None);
        }
        let Some(key_end) = json_string_end(s, i) else {
            return Ok(None);
        };
        let Ok(key) = serde_json::from_str::<String>(&s[i..key_end]) else {
            return Ok(None);
        };
        i = skip_ws(s, key_end);
        if s.as_bytes().get(i) != Some(&b':') {
            return Ok(None);
        }
        i = skip_ws(s, i + 1);
        let Some(end) = json_value_end(s, i) else {
            return Ok(None);
        };
        let literal = &s[i..end];
        // A full parse, so that numbers out of range are rejected as `serde_json` rejects them.
        if serde_json::from_str::<serde_json::Value>(literal).is_err() {
            return Ok(None);
        }
        spans.push((key, literal));
        i = skip_ws(s, end);
        match s.as_bytes().get(i) {
            Some(b'}') if skip_ws(s, i + 1) == s.len() => break,
            Some(b',') => i = skip_ws(s, i + 1),
            _ => return Ok(None),
        }
    }
    Ok(Some(
        merge_repeated(spans)
            .into_iter()
            .map(|(key, literal)| (key, literal_type(literal), literal))
            .collect(),
    ))
}

/// Python's `repr` of a float, which `json.dumps` writes: shortest round-trip digits, exponent
/// form below 1e-4 or from 1e16 on, otherwise at least one decimal.
fn python_float(f: f64) -> String {
    let sci = format!("{f:e}");
    let (mantissa, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if (-4..16).contains(&exp) {
        let fixed = format!("{f}");
        if fixed.contains('.') { fixed } else { format!("{fixed}.0") }
    } else {
        format!("{mantissa}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    }
}

/// Writes `v` as Python's `json.dumps(v, ensure_ascii=False)` does.
pub fn python_dump(v: &OrderedJson, out: &mut String) {
    match v {
        OrderedJson::Null => out.push_str("null"),
        OrderedJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        OrderedJson::U64(n) => out.push_str(&n.to_string()),
        OrderedJson::I64(n) => out.push_str(&n.to_string()),
        OrderedJson::F64(f) => out.push_str(&python_float(*f)),
        OrderedJson::Str(s) => out.push_str(&serde_json::to_string(s).unwrap_or_default()),
        OrderedJson::Array(items) => {
            out.push('[');
            for (k, item) in items.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                python_dump(item, out);
            }
            out.push(']');
        }
        OrderedJson::Object(entries) => {
            out.push('{');
            for (k, (key, item)) in entries.iter().enumerate() {
                if k > 0 {
                    out.push_str(", ");
                }
                out.push_str(&serde_json::to_string(key).unwrap_or_default());
                out.push_str(": ");
                python_dump(item, out);
            }
            out.push('}');
        }
    }
}

/// XTML type of a value read from an object sent as such.
pub fn ordered_type(v: &OrderedJson) -> &'static str {
    match v {
        OrderedJson::Null => "null",
        OrderedJson::Bool(_) => "boolean",
        OrderedJson::U64(_) | OrderedJson::I64(_) | OrderedJson::F64(_) => "number",
        OrderedJson::Str(_) => "string",
        OrderedJson::Array(_) => "array",
        OrderedJson::Object(_) => "object",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Map, Value, json};

    /// Deterministic xorshift generator.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn ws(r: &mut Rng) -> &'static str {
        ["", " ", "\n  ", "\t", "\r\n"][r.below(5) as usize]
    }

    fn random_key(r: &mut Rng) -> String {
        const KEYS: [&str; 7] = [
            "a",
            "path",
            "$serde_json::private::RawValue",
            "q\"uote",
            "ł🚀",
            "back\\slash",
            "a",
        ];
        serde_json::to_string(KEYS[r.below(7) as usize]).unwrap()
    }

    /// Random JSON text with whitespace everywhere it is allowed.
    fn random_json(r: &mut Rng, depth: u32) -> String {
        let leaf = depth > 6 || r.below(3) == 0;
        match if leaf { r.below(6) } else { 6 + r.below(2) } {
            0 => "null".into(),
            1 => ["true", "false"][r.below(2) as usize].into(),
            2 => ["0", "-1", "1.5", "1e2", "-2.5E-3", "18446744073709551617", "123456789012"]
                [r.below(7) as usize]
                .into(),
            3 => serde_json::to_string(["", "x\ny", "tab\t\"q\"", "\\u", "ł", "\u{1}"][r.below(6) as usize])
                .unwrap(),
            4 => "\"\\u0142\\n\\\"\"".into(),
            5 => "\"{\\\"nested\\\": [1]}\"".into(),
            6 => {
                let n = r.below(4);
                let items: Vec<String> = (0..n)
                    .map(|_| format!("{}{}{}", ws(r), random_json(r, depth + 1), ws(r)))
                    .collect();
                format!("[{}{}]", items.join(","), ws(r))
            }
            _ => random_object(r, depth + 1),
        }
    }

    fn random_object(r: &mut Rng, depth: u32) -> String {
        let n = r.below(5);
        let members: Vec<String> = (0..n)
            .map(|_| {
                let key = random_key(r);
                let value = random_json(r, depth + 1);
                format!("{}{key}{}:{}{value}{}", ws(r), ws(r), ws(r), ws(r))
            })
            .collect();
        format!("{{{}{}}}", members.join(","), ws(r))
    }

    #[test]
    fn scanned_members_reassemble_to_the_same_value() {
        let mut r = Rng(0x9e37_79b9_7f4a_7c15);
        for case in 0..3000 {
            let text = format!("{}{}{}", ws(&mut r), random_object(&mut r, 0), ws(&mut r));
            let whole: Value = serde_json::from_str(&text).unwrap();
            let spans = scan_object(&text).unwrap().unwrap_or_else(|| panic!("case {case}: {text}"));
            let mut rebuilt = Map::new();
            for (key, ty, literal) in &spans {
                let v: Value = serde_json::from_str(literal).unwrap();
                assert_eq!(*ty, literal_type(literal));
                assert!(rebuilt.insert(key.clone(), v).is_none(), "keys are unique");
            }
            assert_eq!(Value::Object(rebuilt), whole, "case {case}: {text}");
        }
    }

    #[test]
    fn malformed_or_trailing_text_is_not_read_as_arguments() {
        for bad in [
            "", "   ", "{", "}", "[1]", "\"s\"", "{\"a\" 1}", "{\"a\":}", "{\"a\":1,}", "{,}",
            "{\"a\":1} trailing", "{\"a\":1}}", "{\"a\":01}", "{\"a\":NaN}", "{\"a\":1junk}",
            "{\"a\":[1,]}", "{\"a\":\"x}", "{a:1}", "{\"a\":1 \"b\":2}", "{\"a\":\"\\q\"}",
            "{\"a\":tru}", "{\"a\":[}", "{\"a\":{\"b\":1}", "{\"\\ud800\":1}", "{\"a\":1e999}",
        ] {
            assert!(matches!(scan_object(bad), Ok(None)), "{bad:?}");
            if let Ok(v) = serde_json::from_str::<Value>(bad) {
                assert!(!v.is_object(), "{bad:?} is an object to serde_json");
            }
        }
        let deep = format!("{{\"a\":{}{}}}", "[".repeat(200), "]".repeat(200));
        assert!(matches!(scan_object(&deep), Ok(None)), "deeper than serde_json accepts");
    }

    #[test]
    fn repeated_keys_keep_the_last_value_at_the_first_position() {
        let spans = scan_object(r#"{"x":1,"y":"a","x":{"k":2}}"#).unwrap().unwrap();
        assert_eq!(spans, [("x".into(), "object", r#"{"k":2}"#), ("y".into(), "string", "\"a\"")]);
        let Arguments::Object(entries) =
            serde_json::from_str::<Arguments>(r#"{"x":1,"y":2,"x":3}"#).unwrap()
        else {
            panic!("object");
        };
        let keys: Vec<&str> = entries.iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, ["x", "y"]);
        assert!(matches!(entries[0].1, OrderedJson::U64(3)));
    }

    #[test]
    fn too_many_arguments_is_an_error() {
        let ok = format!("{{{}}}", (0..MAX_CALL_ARGUMENTS).map(|i| format!("\"k{i}\":0")).collect::<Vec<_>>().join(","));
        assert_eq!(scan_object(&ok).unwrap().unwrap().len(), MAX_CALL_ARGUMENTS);
        let many = format!("{{{}}}", vec!["\"x\":0"; MAX_CALL_ARGUMENTS + 1].join(","));
        assert!(scan_object(&many).unwrap_err().contains("more than"));
    }

    #[test]
    fn objects_dump_as_python_json_does() {
        let v: OrderedJson =
            serde_json::from_str(r#"{"k":[1,2],"x":"ł","f":1.5,"e":1e2,"big":1e20,"small":0.00001,"neg":-0.0,"s":"a\nb\u0001"}"#)
                .unwrap();
        let mut out = String::new();
        python_dump(&v, &mut out);
        assert_eq!(
            out,
            r#"{"k": [1, 2], "x": "ł", "f": 1.5, "e": 100.0, "big": 1e+20, "small": 1e-05, "neg": -0.0, "s": "a\nb\u0001"}"#
        );
        let special: Arguments = serde_json::from_value(json!({"$serde_json::private::RawValue": "\"ok\""})).unwrap();
        assert!(matches!(special, Arguments::Object(ref e) if e.len() == 1 && matches!(e[0].1, OrderedJson::Str(_))));
    }
}
