//! A reply the server generated must render back, in the next request's history, to the text
//! the model produced: the engine's prefix cache reaches into the previous answer only if the
//! re-rendered history tokenizes to the tokens it generated.

use kimi_serve::chat::{ChatMessage, RenderOptions, escape_attr, render_kimi_k3};
use kimi_serve::parser::{ParsedToolCall, parse_full};
use serde_json::{Value, json};

/// Renderer outputs of the upstream chat template (`encoding_k3.py`) for histories it was not
/// given by this server: they define the canonical prompt.
#[derive(serde::Deserialize)]
struct Golden {
    name: String,
    messages: Vec<ChatMessage>,
    expected: String,
}

#[test]
fn renders_upstream_template_goldens() {
    // Parsed straight from the file text, so dictionary arguments keep their key order.
    let cases: Vec<Golden> =
        serde_json::from_str(include_str!("fixtures/upstream_render_goldens.json")).unwrap();
    for case in cases {
        let text = render_kimi_k3(&case.messages, &RenderOptions::default()).unwrap().text;
        assert_eq!(text, known_deviation(&case.expected), "{}", case.name);
    }
}

/// The one place the renderer departs from the upstream template on purpose. Upstream reads an
/// arguments string as one object and ignores any text after its closing brace (Python's
/// `JSONDecoder.raw_decode`), so `  {"raw_num": 1e2, ...} trailing` becomes typed arguments.
/// This renderer keeps the meaning the arguments had before order preservation: a string that
/// is not exactly one JSON object (`serde_json` rejects trailing text) is rendered verbatim in a
/// raw `json` block.
fn known_deviation(expected: &str) -> String {
    const UPSTREAM: &str = concat!(
        "<|open|>argument key=\"raw_num\" type=\"number\"<|sep|>1e2<|close|>argument<|sep|>",
        "<|open|>argument key=\"arr\" type=\"array\"<|sep|>[1,2]<|close|>argument<|sep|>",
        "<|open|>argument key=\"s\" type=\"string\"<|sep|>a\nb<|close|>argument<|sep|>",
    );
    const RAW_BLOCK: &str = concat!(
        "<|open|>json type=\"object\"<|sep|>",
        "  {\"raw_num\": 1e2, \"arr\": [1,2], \"s\": \"a\\nb\"} trailing",
        "<|close|>json<|sep|>",
    );
    expected.replace(UPSTREAM, RAW_BLOCK)
}

/// The assistant message a client sends back for a parsed reply, as built from the response.
fn client_message(parsed: &(String, String, Vec<ParsedToolCall>), echo_reasoning: bool) -> ChatMessage {
    let (reasoning, content, calls) = parsed;
    let mut v = json!({"role": "assistant"});
    v["content"] = if content.is_empty() && !calls.is_empty() { Value::Null } else { json!(content) };
    if echo_reasoning && !reasoning.is_empty() {
        v["reasoning_content"] = json!(reasoning);
    }
    if !calls.is_empty() {
        v["tool_calls"] = serde_json::to_value(calls).unwrap();
    }
    serde_json::from_str(&v.to_string()).unwrap()
}

/// Byte offset, from the start of the model's output, of the first difference between the
/// prompt it was generated from plus its output and the next request's re-rendered history;
/// `None` when the history reproduces the output.
fn first_difference(thinking: bool, output: &str, echo_reasoning: bool) -> Option<usize> {
    let opts = RenderOptions {
        think: Some(thinking),
        ..Default::default()
    };
    let user = ChatMessage::text("user", "q");
    let prompt = render_kimi_k3(std::slice::from_ref(&user), &opts).unwrap().text;
    let original = format!("{prompt}{output}");
    let reply = client_message(&parse_full(output, thinking), echo_reasoning);
    let history = [user, reply, ChatMessage::text("user", "next")];
    let next = render_kimi_k3(&history, &opts).unwrap().text;
    let differ = original.bytes().zip(next.bytes()).position(|(a, b)| a != b);
    differ.or((next.len() < original.len()).then_some(next.len())).map(|i| i - prompt.len())
}

const READ_CALL: &str = concat!(
    "<|open|>tools<|sep|><|open|>call tool=\"read\" index=\"1\"<|sep|>",
    "<|open|>argument key=\"path\" type=\"string\"<|sep|>src/main.rs<|close|>argument<|sep|>",
    "<|open|>argument key=\"limit\" type=\"number\"<|sep|>200<|close|>argument<|sep|>",
    "<|close|>call<|sep|><|close|>tools<|sep|>",
);

const SEVERAL_CALLS: &str = concat!(
    "<|open|>tools<|sep|><|open|>call tool=\"edit\" index=\"1\"<|sep|>",
    "<|open|>argument key=\"path\" type=\"string\"<|sep|>a.rs<|close|>argument<|sep|>",
    "<|open|>argument key=\"old\" type=\"string\"<|sep|>fn a() {\n    \"x\"\n}<|close|>argument<|sep|>",
    "<|open|>argument key=\"edits\" type=\"array\"<|sep|>[{\"line\": 3, \"text\": \"ł\"}, null]<|close|>argument<|sep|>",
    "<|open|>argument key=\"opts\" type=\"object\"<|sep|>{\"dry\": true, \"by\": 1.5}<|close|>argument<|sep|>",
    "<|open|>argument key=\"all\" type=\"boolean\"<|sep|>false<|close|>argument<|sep|>",
    "<|close|>call<|sep|><|open|>call tool=\"ls\" index=\"2\"<|sep|><|close|>call<|sep|>",
    "<|open|>call tool=\"raw\" index=\"3\"<|sep|><|open|>json type=\"object\"<|sep|>[1, 2]<|close|>json<|sep|><|close|>call<|sep|>",
    "<|close|>tools<|sep|>",
);

const END: &str = "<|close|>message<|sep|>";

/// (case, thinking, model output, expected first difference with the reasoning echoed, without)
fn round_trip_cases() -> Vec<(&'static str, bool, String, Option<usize>, Option<usize>)> {
    let resp = |c: &str| format!("<|open|>response<|sep|>{c}<|close|>response<|sep|>");
    let think = |r: &str| format!("{r}<|close|>think<|sep|>");
    let reasoning = "Let me look at the file first.";
    vec![
        ("content only", true, format!("{}{}{END}", think(""), resp("Hello.")), None, None),
        ("reasoning + content", true, format!("{}{}{END}", think(reasoning), resp("Hello.")), None, Some(0)),
        ("reasoning + tool call", true, format!("{}{}{READ_CALL}{END}", think(reasoning), resp("")), None, Some(0)),
        ("content + tool call", true, format!("{}{}{READ_CALL}{END}", think(""), resp("Reading.")), None, None),
        ("reasoning + several tool calls", true, format!("{}{}{SEVERAL_CALLS}{END}", think(reasoning), resp("")), None, Some(0)),
        ("only a tool call", true, format!("{}{}{READ_CALL}{END}", think(""), resp("")), None, None),
        ("thinking off: content only", false, format!("Hello.<|close|>response<|sep|>{END}"), None, None),
        ("thinking off: content + tool calls", false, format!("Reading.<|close|>response<|sep|>{SEVERAL_CALLS}{END}"), None, None),
        ("thinking off: only a tool call", false, format!("<|close|>response<|sep|>{READ_CALL}{END}"), None, None),
        // Outputs that do not follow the template: what they cost, not a renderer artefact.
        (
            "tools straight after think, no response block",
            true,
            format!("{}{READ_CALL}{END}", think(reasoning)),
            Some(reasoning.len() + "<|close|>think<|sep|><|open|>".len()),
            Some(0),
        ),
        {
            let output = format!(
                "<|close|>response<|sep|><|open|>tools<|sep|><|open|>call tool=\"f\" index=\"1\"<|sep|><|open|>json type=\"object\"<|sep|>{{\"a\": 1}}<|close|>json<|sep|><|close|>call<|sep|><|close|>tools<|sep|>{END}"
            );
            // Rendered as a typed argument instead, from the tag name on.
            let at = output.find("<|open|>json").map(|i| i + "<|open|>".len());
            ("raw json block holding an object", false, output, at, at)
        },
    ]
}

#[test]
fn generated_replies_render_back_to_the_generated_text() {
    for (name, thinking, output, with_echo, without_echo) in round_trip_cases() {
        let got = (first_difference(thinking, &output, true), first_difference(thinking, &output, false));
        assert_eq!(got, (with_echo, without_echo), "{name}");
    }
}

/// Deterministic xorshift generator for the property test.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn pick<'a>(&mut self, items: &[&'a str]) -> &'a str {
        items[(self.next() % items.len() as u64) as usize]
    }
}

/// One argument in the model's markup: `(key, type, value text)`.
fn random_argument(r: &mut Rng, i: usize) -> (String, &'static str, String) {
    const KEYS: [&str; 7] = ["path", "z", "a", "Ключ", "k&\"q\"", "with space", "n"];
    const STRINGS: [&str; 10] = [
        "line\n", "tab\t", "quote\"", "back\\slash", "ł", "🚀", "plain", "  ", "</x>", "{\"not\": \"json\"}",
    ];
    const NUMBERS: [&str; 9] =
        ["0", "-1", "42", "1.5", "-0.25", "1e2", "1E-3", "12345678901234567890", "3.0"];
    const OBJECTS: [&str; 5] = [
        "{\"k\": [1, 2], \"x\": \"ł\"}",
        "{\"b\":1,\"a\":[]}",
        "{}",
        "{\"z\": {\"y\": \"q\\\"\\n\"}, \"a\": null}",
        "{\"emoji\": \"🚀\", \"n\": -0.5}",
    ];
    const ARRAYS: [&str; 4] = ["[1, \"two\", false]", "[]", "[{\"a\": null}]", "[[1,2],[3]]"];
    let key = format!("{}{i}", r.pick(&KEYS));
    let (ty, text) = match r.next() % 6 {
        0 => ("string", (0..r.next() % 4).map(|_| r.pick(&STRINGS)).collect::<String>()),
        1 => ("number", r.pick(&NUMBERS).to_string()),
        2 => ("boolean", r.pick(&["true", "false"]).to_string()),
        3 => ("null", "null".to_string()),
        4 => ("object", r.pick(&OBJECTS).to_string()),
        _ => ("array", r.pick(&ARRAYS).to_string()),
    };
    (key, ty, text)
}

fn call_markup(index: usize, name: &str, args: &[(String, &str, String)]) -> String {
    let mut s = format!("<|open|>call tool=\"{}\" index=\"{index}\"<|sep|>", escape_attr(name));
    for (key, ty, text) in args {
        s.push_str(&format!(
            "<|open|>argument key=\"{}\" type=\"{ty}\"<|sep|>{text}<|close|>argument<|sep|>",
            escape_attr(key)
        ));
    }
    s.push_str("<|close|>call<|sep|>");
    s
}

/// The tools block of the history's assistant message after one round trip.
fn rendered_tools(markup: &str) -> String {
    let parsed = parse_full(&format!("<|close|>response<|sep|>{markup}"), false);
    let reply = client_message(&parsed, true);
    let opts = RenderOptions {
        think: Some(false),
        ..Default::default()
    };
    let text = render_kimi_k3(&[ChatMessage::text("user", "q"), reply], &opts).unwrap().text;
    let start = text.find("<|open|>tools<|sep|>").unwrap();
    let end = text.find("<|close|>tools<|sep|>").unwrap() + "<|close|>tools<|sep|>".len();
    text[start..end].to_string()
}

#[test]
fn tool_call_arguments_round_trip_through_parser_and_renderer() {
    let mut r = Rng(0x2545_f491_4f6c_dd1d);
    for case in 0..500 {
        let mut markup = String::from("<|open|>tools<|sep|>");
        for index in 1..=1 + (r.next() % 3) as usize {
            let args: Vec<_> = (0..(r.next() % 6) as usize).map(|i| random_argument(&mut r, i)).collect();
            markup.push_str(&call_markup(index, if index == 2 { "f&\"g\"" } else { "tool" }, &args));
        }
        markup.push_str("<|close|>tools<|sep|>");
        assert_eq!(rendered_tools(&markup), markup, "case {case}");
    }
}

#[test]
fn repeated_argument_keys_keep_the_first_value() {
    // The parser streams arguments and never retracts them, so a repeated key keeps its first
    // value; the repetition is not reproduced.
    let args = [
        ("x".to_string(), "number", "1".to_string()),
        ("x".to_string(), "number", "2".to_string()),
    ];
    let markup = format!("<|open|>tools<|sep|>{}<|close|>tools<|sep|>", call_markup(1, "f", &args));
    let want = format!("<|open|>tools<|sep|>{}<|close|>tools<|sep|>", call_markup(1, "f", &args[..1]));
    assert_eq!(rendered_tools(&markup), want);
}
