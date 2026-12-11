use super::*;
use crate::chat::{CLOSE, END_OF_MSG, OPEN, ReservedMarkers, SEP};
use crate::tokenizer::IncrementalTokenize;
use crate::tool_args::MAX_REQUEST_ARGUMENT_BYTES;
use serde::Deserialize;
use serde_json::{Value, json};

fn bpe_fixture() -> Value {
    // All byte-level characters, with merges that make content and whitespace observable.
    let mut vocab = serde_json::Map::new();
    let mut extra = 256_u32;
    for byte in 0..=255_u8 {
        let cp = if matches!(byte, b'!'..=b'~' | 161..=172 | 174..=255) {
            u32::from(byte)
        } else {
            extra += 1;
            extra - 1
        };
        vocab.insert(char::from_u32(cp).unwrap().to_string(), json!(byte));
    }
    let merges = ["t h", "th e", "Ġ the", "Ġ Ġ"];
    for merge in merges {
        vocab.insert(merge.replace(' ', ""), json!(vocab.len()));
    }
    let added: Vec<_> = [OPEN, CLOSE, SEP, END_OF_MSG, "[EOS]"]
        .iter()
        .enumerate()
        .map(|(i, s)| {
            json!({"id": vocab.len() + i, "content": s, "normalized": false,
            "single_word": false, "lstrip": false, "rstrip": false, "special": i >= 3})
        })
        .collect();
    json!({
        "version": "1.0", "added_tokens": added, "normalizer": {"type":"NFC"},
        "pre_tokenizer": {"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
        "model": {"type":"BPE", "vocab":vocab, "merges":merges}
    })
}

fn tokenizer(config: Value, mode: IncrementalTokenize) -> KimiTokenizer {
    KimiTokenizer::from_bytes_with_mode(&serde_json::to_vec(&config).unwrap(), mode).unwrap()
}

#[test]
fn growing_and_edited_histories_match_one_shot_ids() {
    #[derive(Deserialize)]
    struct Case {
        messages: Vec<ChatMessage>,
    }
    let cases: Vec<Case> = serde_json::from_str(include_str!(
        "../../../tests/fixtures/upstream_render_goldens.json"
    ))
    .unwrap();
    let tok = tokenizer(bpe_fixture(), IncrementalTokenize::Check);
    assert_eq!(tok.reused_message_ids(), Some(0));
    let tools = [json!({"type":"function", "name":"lookup", "description":"[EOS]"})];
    for case in cases {
        for think in [true, false] {
            for n in 1..=case.messages.len() {
                let opts = RenderOptions {
                    think: Some(think),
                    tools: &tools,
                    ..Default::default()
                };
                tok.chat_prompt(&case.messages[..n], opts).unwrap();
            }
        }
    }

    let mut msgs: Vec<ChatMessage> = serde_json::from_value(json!([
        {"role":"user","content":[{"type":"text","text":"the  🚀<|end_"},{"type":"text","text":"of_msg|>"}]},
        {"role":"assistant","reasoning":"e\u{301}", "tool_calls":[
            {"id":"a", "function":{"name":"first", "arguments":"{\"b\":1,\"a\":2}"}},
            {"id":"b", "function":{"name":"second", "arguments":{}}}]},
        {"role":"tool","tool_call_id":"b","content":"second answer"}
    ])).unwrap();
    let initial = tok.chat_prompt(&msgs, RenderOptions::default()).unwrap().0;
    assert!(initial.text.contains("tool=\"second\" index=\"2\""));
    msgs.push(ChatMessage::text("user", "new"));
    // A later unresolved result changes the index of the earlier, resolved one.
    let mut unknown = ChatMessage::text("tool", "unknown");
    unknown.name = Some("other".into());
    msgs.push(unknown);
    let revised = tok.chat_prompt(&msgs, RenderOptions::default()).unwrap().0;
    assert!(revised.text.contains("tool=\"second\" index=\"1\""));
    msgs[0] = ChatMessage::text("user", "different branch");
    msgs[1].reasoning_content = None;
    tok.chat_prompt(
        &msgs,
        RenderOptions {
            reasoning_effort: Some("high"),
            tools: &tools,
            ..Default::default()
        },
    )
    .unwrap();
}

#[test]
fn edits_to_ordered_tool_arguments_invalidate_the_message() {
    let tok = tokenizer(bpe_fixture(), IncrementalTokenize::Check);
    let mut previous = Vec::new();
    for arguments in [
        r#"{"z":-0.0,"a":2}"#,
        r#"{"a":2,"z":-0.0}"#,
        r#"{"a":2,"z":0.0}"#,
        r#""{\"a\":2,\"z\":1E-4}""#,
    ] {
        let message = format!(
            r#"{{"role":"assistant","tool_calls":[{{"function":{{"name":"f","arguments":{arguments}}}}}]}}"#
        );
        let assistant: ChatMessage = serde_json::from_str(&message).unwrap();
        let (_, ids) = tok
            .chat_prompt(&[assistant], RenderOptions::default())
            .unwrap();
        assert_ne!(ids, previous);
        previous = ids;
    }
}

#[test]
fn hits_preserve_render_limits() {
    let tok = tokenizer(bpe_fixture(), IncrementalTokenize::Off);
    let reserved = ReservedMarkers::new(tok.reserved_markers());
    let opts = RenderOptions {
        reserved: Some(&reserved),
        ..Default::default()
    };
    let cache = ChatCache::new(false);
    let msgs = [
        ChatMessage::text("user", "context"),
        ChatMessage::text("assistant", "ok"),
    ];
    let (rendered, ids) = cache.encode(&tok, &msgs, &opts).unwrap();
    let (_, repeat) = cache.encode(&tok, &msgs, &opts).unwrap();
    assert_eq!(repeat, ids);
    assert!(cache.reused_message_ids() > 0);
    let tiny = RenderOptions {
        max_bytes: Some(rendered.new_turn_offset - 1),
        ..opts.clone()
    };
    let err = cache.encode(&tok, &msgs, &tiny).unwrap_err();
    assert!(
        matches!(err, PromptError::Render(s) if s == render_kimi_k3(&msgs, &tiny).unwrap_err())
    );

    // Whitespace in argument JSON consumes budget but produces no XTML or token IDs.
    let arg_len = crate::tool_args::MAX_CALL_ARGUMENT_BYTES / 2;
    let args = "{}".to_owned() + &" ".repeat(arg_len - 2);
    let assistant: ChatMessage = serde_json::from_value(json!({"role":"assistant",
        "tool_calls":[{"function":{"name":"f","arguments":args}}]}))
    .unwrap();
    cache
        .encode(&tok, std::slice::from_ref(&assistant), &opts)
        .unwrap();
    let overflow = vec![assistant; MAX_REQUEST_ARGUMENT_BYTES / arg_len + 1];
    let expected = render_kimi_k3(&overflow, &opts).unwrap_err();
    assert!(
        matches!(cache.encode(&tok, &overflow, &opts), Err(PromptError::Render(s)) if s == expected)
    );
}

#[test]
fn unsupported_tokenizers_use_full_prompt() {
    for mutate in [
        |c: &mut Value| c["added_tokens"][0]["normalized"] = json!(true),
        |c: &mut Value| c["added_tokens"][0]["single_word"] = json!(true),
        |c: &mut Value| c["added_tokens"][1]["content"] = json!(format!("{END_OF_MSG}{OPEN}")),
        |c: &mut Value| {
            c["truncation"] = json!({"max_length":7, "strategy":"LongestFirst", "stride":0})
        },
        |c: &mut Value| {
            c["post_processor"] = json!({"type":"TemplateProcessing",
            "single":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"A","type_id":0}}],
            "pair":[{"Sequence":{"id":"A","type_id":0}},{"Sequence":{"id":"B","type_id":1}}],
            "special_tokens":{}})
        },
        |c: &mut Value| c["padding"] = json!({"strategy":{"Fixed":512},"direction":"Right","pad_id":0,"pad_type_id":0,"pad_token":"x","pad_to_multiple_of":null}),
    ] {
        let mut cfg = bpe_fixture();
        mutate(&mut cfg);
        let tok = tokenizer(cfg, IncrementalTokenize::On);
        assert_eq!(tok.reused_message_ids(), None);
        let msgs = [ChatMessage::text("user", "some plain words")];
        let (rendered, ids) = tok.chat_prompt(&msgs, RenderOptions::default()).unwrap();
        assert_eq!(ids, tok.encode(&rendered.text).unwrap());
    }
    let mut random = bpe_fixture();
    random["model"]["dropout"] = json!(0.1);
    assert_eq!(
        tokenizer(random, IncrementalTokenize::On).reused_message_ids(),
        None
    );
}

#[test]
fn bounded_cache_evicts_and_bypasses_oversized_entries() {
    let mut entries = Entries::default();
    let entry = |n| Entry {
        text: "".into(),
        ids: vec![1; n].into_boxed_slice(),
        argument_bytes: 0,
    };
    // Force collisions to exercise byte comparisons on lookup, insertion and removal.
    let key = |bytes: Vec<u8>| CacheKey {
        hash: u64::from(bytes[0]),
        bytes,
    };
    for i in 0..=CACHE_ENTRIES {
        entries.insert(key(i.to_le_bytes().to_vec()), entry(1));
    }
    assert_eq!(entries.fifo.len(), CACHE_ENTRIES);
    assert!(
        entries
            .lookup(&key(0usize.to_le_bytes().to_vec()))
            .is_none()
    );
    assert!(
        entries
            .lookup(&key(1usize.to_le_bytes().to_vec()))
            .is_some()
    );
    entries.insert(key(vec![0]), entry(CACHE_BYTES / 4));
    assert_eq!(entries.fifo.len(), CACHE_ENTRIES);
    entries.insert(key(vec![1]), entry(CACHE_BYTES / 4 - 1));
    assert_eq!(entries.fifo.len(), 1);
    assert_eq!(entries.bytes, CACHE_BYTES - 3);
}

fn bench_tokenizer(mode: IncrementalTokenize) -> KimiTokenizer {
    match std::env::var_os("TOKENIZER_DIR") {
        Some(dir) => KimiTokenizer::open_dir_with_mode(std::path::Path::new(&dir), mode).unwrap(),
        None => tokenizer(bpe_fixture(), mode),
    }
}

#[test]
#[ignore = "release-mode render and tokenize benchmark; set TOKENIZER_DIR to use the serving tokenizer"]
fn incremental_tokenize_bench() {
    use std::time::Instant;
    let off = bench_tokenizer(IncrementalTokenize::Off);
    let on = bench_tokenizer(IncrementalTokenize::On);
    let opts = RenderOptions::default();
    let paragraph = "Inspect the function and its tests.\n    return the value + 1; // 中文\n";
    let unit_tokens = off.encode(&paragraph.repeat(64)).unwrap().len();
    for target in [4096, 32768, 92000, 131072] {
        let repeats = (64 * target / unit_tokens / 16).max(1);
        let mut history: Vec<_> = (0..16)
            .map(|i| {
                ChatMessage::text(
                    if i % 2 == 0 { "assistant" } else { "user" },
                    format!("Turn {i}\n{}", paragraph.repeat(repeats)),
                )
            })
            .collect();
        let (_, prior) = on.chat_prompt(&history, opts.clone()).unwrap();
        let mut full_us = Vec::new();
        let mut incremental_us = Vec::new();
        let mut prompt_len = 0;
        for run in 0..18 {
            // Each measured follow-up has the same cached history and a previously unseen suffix.
            history.push(ChatMessage::text(
                "assistant",
                format!("Completed task {target}-{run}."),
            ));
            history.push(ChatMessage::text(
                "user",
                format!("Continue with task {target}-{}.", run + 1),
            ));
            let start = Instant::now();
            let (reference, expected) = off.chat_prompt(&history, opts.clone()).unwrap();
            let baseline = start.elapsed().as_micros();
            let hits = on
                .reused_message_ids()
                .expect("unsupported serving tokenizer");
            let start = Instant::now();
            let (prompt, ids) = on.chat_prompt(&history, opts.clone()).unwrap();
            let incremental = start.elapsed().as_micros();
            assert!(on.reused_message_ids().unwrap() > hits);
            assert!(reference.text == prompt.text && ids == expected);
            prompt_len = ids.len();
            if run >= 3 {
                full_us.push(baseline);
                incremental_us.push(incremental);
            }
            history.truncate(16);
        }
        full_us.sort_unstable();
        incremental_us.sort_unstable();
        println!(
            "prompt_tokens={prompt_len} previous_prompt_tokens={} full_us={} incremental_us={} ids_equal=true",
            prior.len(),
            full_us[7],
            incremental_us[7]
        );
    }
}

#[test]
fn conflicting_duplicate_literal_falls_back() {
    let mut config = bpe_fixture();
    let joined = format!("{END_OF_MSG}{OPEN}");
    let mut declaration = config["added_tokens"][0].clone();
    declaration["id"] = json!(
        config["model"]["vocab"].as_object().unwrap().len()
            + config["added_tokens"].as_array().unwrap().len()
    );
    declaration["content"] = json!(joined);
    let declarations = config["added_tokens"].as_array_mut().unwrap();
    declarations.push(declaration.clone());
    declaration["normalized"] = json!(true);
    declarations.push(declaration);

    let off = tokenizer(config.clone(), IncrementalTokenize::Off);
    assert_eq!(off.encode(&joined).unwrap().len(), 1);
    let on = tokenizer(config, IncrementalTokenize::On);
    assert_eq!(on.reused_message_ids(), None);
    let messages = [ChatMessage::text("user", "question")];
    let opts = RenderOptions {
        think: Some(false),
        ..Default::default()
    };
    let (rendered, ids) = on.chat_prompt(&messages, opts.clone()).unwrap();
    assert!(rendered.text.contains(&joined));
    assert_eq!(ids, off.chat_prompt(&messages, opts).unwrap().1);
}

#[test]
fn followup_reuses_user_frame_across_thinking_modes() {
    let off = tokenizer(bpe_fixture(), IncrementalTokenize::Off);
    let on = tokenizer(bpe_fixture(), IncrementalTokenize::On);
    let user = ChatMessage::text("user", "the ".repeat(92_000));
    let disabled = RenderOptions {
        think: Some(false),
        ..Default::default()
    };
    let history = [user];
    let prior = off.chat_prompt(&history, disabled.clone()).unwrap().0;
    let (history_text, _) = prior.text.rsplit_once(END_OF_MSG).unwrap();
    let expected = off
        .encode(&format!("{history_text}{END_OF_MSG}"))
        .unwrap()
        .len();
    assert!(expected > 92_000);
    on.chat_prompt(&history, disabled).unwrap();
    assert_eq!(on.reused_message_ids(), Some(0));

    let mut followup = Vec::from(history);
    followup.push(ChatMessage::text("assistant", "done"));
    followup.push(ChatMessage::text("user", "continue"));
    let opts = RenderOptions::default();
    let (full, expected_ids) = off.chat_prompt(&followup, opts.clone()).unwrap();
    let (prompt, ids) = on.chat_prompt(&followup, opts).unwrap();
    assert_eq!(on.reused_message_ids(), Some(expected));
    assert_eq!(prompt.new_turn_offset, full.new_turn_offset);
    assert_eq!(prompt.starts_thinking, full.starts_thinking);
    assert!(prompt.text == full.text && ids == expected_ids);
}

#[test]
fn key_budgets_bypass_cache_without_losing_frames() {
    let cache = ChatCache::new(false);
    let options = RenderOptions {
        think: Some(false),
        ..Default::default()
    };
    let messages = [
        ChatMessage::text("user", "x".repeat(MAX_KEY_BYTES)),
        ChatMessage::text("user", "y".repeat(300)),
        ChatMessage::text("user", "z".repeat(300)),
    ];
    cache.available_key_bytes.store(600, Relaxed);
    let (prompt, segments) = cache.render_segments(&messages, &options).unwrap();
    assert!(prompt.text == render_kimi_k3(&messages, &options).unwrap().text);
    assert!(matches!(segments[0], Segment::Miss { key: None, .. }));
    assert!(matches!(segments[1], Segment::Miss { key: Some(_), .. }));
    assert!(matches!(segments[2], Segment::Miss { key: None, .. }));
    let (_, overlapping) = cache.render_segments(&messages[1..2], &options).unwrap();
    assert!(matches!(overlapping[0], Segment::Miss { key: None, .. }));
    drop((overlapping, segments));
    assert_eq!(cache.available_key_bytes.load(Relaxed), 600);
    let frame = Frame::Message {
        message: &messages[0],
        tool: None,
        thinking: None,
    };
    cache.available_key_bytes.store(CACHE_BYTES, Relaxed);
    assert!(cache.key(&frame).is_none());
    assert_eq!(cache.available_key_bytes.load(Relaxed), CACHE_BYTES);
}

#[test]
#[ignore = "requires TOKENIZER_DIR for the Kimi serving tokenizer"]
fn incremental_tokenize_realmark_replay() {
    #[derive(Deserialize)]
    struct Turn {
        append: Vec<ChatMessage>,
        prompt_tokens: usize,
    }
    #[derive(Deserialize)]
    struct Replay {
        tools: Vec<Value>,
        enable_thinking: bool,
        turns: Vec<Turn>,
    }

    // Lane 1 starts with the completed warm-up history. Each measured request then
    // appends the messages recorded since its predecessor, in wire order.
    let replay: Replay =
        serde_json::from_slice(include_bytes!("../../../tests/fixtures/realmark_p4.json")).unwrap();
    let dir = std::env::var_os("TOKENIZER_DIR")
        .expect("set TOKENIZER_DIR to the serving model directory");
    let dir = std::path::Path::new(&dir);
    let off = KimiTokenizer::open_dir(dir).unwrap();
    let on = KimiTokenizer::open_dir_with_mode(dir, IncrementalTokenize::On).unwrap();
    let options = RenderOptions {
        think: Some(replay.enable_thinking),
        tools: &replay.tools,
        ..Default::default()
    };
    assert_eq!(replay.turns.len(), 48);
    let mut messages = Vec::new();
    for (i, turn) in replay.turns.into_iter().enumerate() {
        messages.extend(turn.append);
        let before = on
            .reused_message_ids()
            .expect("unsupported serving tokenizer");
        let (reference, expected) = off.chat_prompt(&messages, options.clone()).unwrap();
        let (prompt, ids) = on.chat_prompt(&messages, options.clone()).unwrap();
        let reused = on.reused_message_ids().unwrap() - before;
        assert_eq!(
            expected.len(),
            turn.prompt_tokens,
            "recorded request {}",
            i + 1
        );
        assert!(
            reference.text == prompt.text && ids == expected,
            "request {}",
            i + 1
        );
        assert_eq!(reference.new_turn_offset, prompt.new_turn_offset);
        assert_eq!(reference.starts_thinking, prompt.starts_thinking);
        if i > 0 {
            assert!(reused > 0, "no history reuse on request {}", i + 1);
        }
        println!(
            "realmark_request={} prompt_tokens={} reused_message_ids={reused} ids_equal=true",
            i + 1,
            ids.len()
        );
    }
}

#[cfg(feature = "KIMI_VISION")]
#[test]
fn mixed_content_ids_match_reference_segments() {
    use crate::chat::{ContentPart, MessageContent};
    let mut msg = ChatMessage::text("user", "");
    msg.content = Some(MessageContent::Parts(vec![
        ContentPart::Text { text: "th".into() },
        ContentPart::Text { text: "e".into() },
        ContentPart::PreparedImage {
            width: 28,
            height: 28,
            tokens: 1,
        },
    ]));
    // build_chat_segments, encoded segment by segment with this fixture's BPE vocabulary.
    let expected = [
        260, 109, 101, 115, 115, 97, 103, 101, 32, 114, 111, 108, 101, 61, 34, 117, 115, 101, 114,
        34, 262, 256, 101, 60, 124, 109, 101, 100, 105, 97, 95, 98, 101, 103, 105, 110, 124, 62,
        105, 109, 97, 103, 101, 32, 50, 56, 120, 50, 56, 60, 124, 109, 101, 100, 105, 97, 95, 99,
        111, 110, 116, 101, 110, 116, 124, 62, 60, 124, 109, 101, 100, 105, 97, 95, 112, 97, 100,
        124, 62, 60, 124, 109, 101, 100, 105, 97, 95, 101, 110, 100, 124, 62, 261, 109, 101, 115,
        115, 97, 103, 101, 262, 263, 260, 109, 101, 115, 115, 97, 103, 101, 32, 114, 111, 108, 101,
        61, 34, 97, 115, 115, 105, 115, 116, 97, 110, 116, 34, 262, 260, 114, 101, 115, 112, 111,
        110, 115, 101, 262,
    ];
    for mode in [IncrementalTokenize::Off, IncrementalTokenize::Check] {
        let tokenizer = tokenizer(bpe_fixture(), mode);
        for _ in 0..2 {
            let (_, ids) = tokenizer
                .chat_prompt(
                    std::slice::from_ref(&msg),
                    RenderOptions {
                        think: Some(false),
                        ..Default::default()
                    },
                )
                .unwrap();
            assert_eq!(ids, expected);
        }
    }
}
