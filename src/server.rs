//! A small OpenAI-compatible server: /health, /v1/models and /v1/chat/completions (streamed or not).
//! One request at a time; a request that continues the previous conversation reuses its state.

use crate::cuda::Res;
use crate::engine::Engine;
use crate::run::{chat_tokens, generate_with, Options, Part, Stats};
use crate::vision::Vision;
use crate::tokenizer::Tokenizer;
use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};

/// Pictures arrive base64-encoded inside the JSON.
const MAX_BODY: usize = 32 << 20;

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

fn read_request(stream: &TcpStream) -> Res<Request> {
    let mut r = BufReader::new(stream.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let (method, path) = (parts.next().unwrap_or("").to_string(), parts.next().unwrap_or("").to_string());
    let mut length = 0;
    for _ in 0..100 {
        line.clear();
        if r.read_line(&mut line)? == 0 || line == "\r\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                length = value.trim().parse()?;
            }
        }
    }
    if length > MAX_BODY {
        return Err("request too large".into());
    }
    let mut body = vec![0; length];
    r.read_exact(&mut body)?;
    Ok(Request { method, path, body })
}

fn reply(stream: &mut TcpStream, status: &str, body: &Value) -> Res<()> {
    let body = body.to_string();
    write!(stream, "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    Ok(())
}

/// A picture's bytes from an OpenAI image part ({"image_url": {"url": "data:...;base64,..."}}) or an Anthropic one
/// ({"source": {"type": "base64", "data": ...}}).
fn picture(p: &Value) -> Res<Vec<u8>> {
    use base64::Engine as _;
    let url = p["image_url"]["url"].as_str().or(p["image_url"].as_str());
    let data = match (url, p["source"]["data"].as_str()) {
        (Some(u), _) => u.split_once(";base64,").map(|(_, d)| d).ok_or("only data: URLs with base64 pictures are read")?,
        (None, Some(d)) => d,
        _ => return Err("a picture part has no data".into()),
    };
    Ok(base64::engine::general_purpose::STANDARD.decode(data.trim())?)
}

/// (role, parts) of each message; content may be a string or a list of text and picture parts.
fn messages(v: &Value) -> Res<Vec<(String, Vec<Part>)>> {
    // Text must not be able to forge the markers that separate turns.
    let clean = |t: &str| t.replace("<|im_", "<| im_").replace("<|vision_", "<| vision_");
    let list = v["messages"].as_array().filter(|l| !l.is_empty()).ok_or("messages is required")?;
    list.iter()
        .map(|m| {
            let role = m["role"].as_str().ok_or("a message has no role")?;
            let parts = match &m["content"] {
                Value::String(s) => vec![Part::Text(clean(s))],
                Value::Array(parts) => parts
                    .iter()
                    .map(|p| match p["type"].as_str() {
                        Some("image_url") | Some("image") => picture(p).map(Part::Image),
                        _ => Ok(Part::Text(clean(p["text"].as_str().unwrap_or("")))),
                    })
                    .collect::<Res<Vec<_>>>()?,
                // null or missing content (Open WebUI sends some messages that way, e.g. after tool calls): empty text
                Value::Null => vec![Part::Text(String::new())],
                other => vec![Part::Text(clean(&other.to_string()))],
            };
            Ok((role.to_string(), parts))
        })
        .collect()
}

fn timings(s: &Stats) -> Value {
    json!({
        "prompt_n": s.prompt, "prompt_ms": s.prompt_seconds * 1e3, "prompt_per_second": s.prompt as f64 / s.prompt_seconds.max(1e-9),
        "predicted_n": s.generated, "predicted_ms": s.seconds * 1e3, "predicted_per_second": s.generated as f64 / s.seconds.max(1e-9),
    })
}

/// Hold back only a suffix that could become a stop sequence on the next
/// token. All offsets are UTF-8 boundaries. With no stops we forward directly.
#[derive(Default)]
struct Stops<'a> {
    patterns: Vec<&'a str>,
    pending: String,
    matched: bool,
}

impl<'a> Stops<'a> {
    fn parse(v: &'a Value) -> Res<Self> {
        let mut s = Self::default();
        match v {
            Value::Null => (),
            Value::String(x) => s.patterns.push(x),
            Value::Array(xs) => {
                for x in xs {
                    s.patterns.push(x.as_str().ok_or("stop must contain strings")?);
                }
            }
            _ => return Err("stop must be a string or array of strings".into()),
        }
        if s.patterns.iter().any(|p| p.is_empty()) {
            return Err("empty stop string".into());
        }
        Ok(s)
    }

    fn push(&mut self, piece: &str, emit: &mut impl FnMut(&str) -> bool) -> bool {
        if self.patterns.is_empty() { return emit(piece); }
        self.pending.push_str(piece);
        if let Some(i) = self.patterns.iter().filter_map(|p| self.pending.find(p)).min() {
            self.matched = true;
            if i > 0 { emit(&self.pending[..i]); }
            self.pending.clear();
            return false;
        }
        let cut = self.pending.char_indices().find(|(i, _)|
            self.patterns.iter().any(|p| p.starts_with(&self.pending[*i..])))
            .map_or(self.pending.len(), |(i, _)| i);
        let ok = cut == 0 || emit(&self.pending[..cut]);
        self.pending.drain(..cut);
        ok
    }
}

#[test]
fn stop_across_tokens() {
    let v = json!(["🦀end", "DONE"]);
    let mut stops = Stops::parse(&v).unwrap();
    let mut text = String::new();
    let mut write = |s: &str| { text.push_str(s); true };
    assert!(stops.push("hello 🦀e", &mut write));
    assert!(stops.push("cho DO", &mut write));
    assert!(!stops.push("NE ignored", &mut write));
    assert!(stops.matched && stops.pending.is_empty());
    assert_eq!(text, "hello 🦀echo ");
    assert!(Stops::parse(&json!([""])).is_err());
}

const THINK_END: &str = r"</think>";

/// Splits a Qwen3.6 reply at `</think>` into reasoning_content before it and content after it.
struct ThinkSplit {
    active: bool,
    pending: String,
}

impl ThinkSplit {
    fn new(active: bool) -> Self {
        Self { active, pending: String::new() }
    }

    fn push(&mut self, piece: &str, emit: &mut impl FnMut(bool, &str) -> bool) -> bool {
        if !self.active { return emit(false, piece); }
        self.pending.push_str(piece);
        if let Some(i) = self.pending.find(THINK_END) {
            let before = self.pending[..i].to_string();
            let after = self.pending[i + THINK_END.len()..].to_string();
            self.pending.clear();
            self.active = false;
            let ok = before.is_empty() || emit(true, &before);
            return ok && (after.is_empty() || emit(false, &after));
        }
        let cut = self.pending.char_indices().find(|(i, _)| THINK_END.starts_with(&self.pending[*i..]))
            .map_or(self.pending.len(), |(i, _)| i);
        let ok = cut == 0 || emit(true, &self.pending[..cut]);
        self.pending.drain(..cut);
        ok
    }

    fn finish(&mut self, emit: &mut impl FnMut(bool, &str) -> bool) -> bool {
        if self.pending.is_empty() { return true; }
        let rest = std::mem::take(&mut self.pending);
        emit(self.active, &rest)
    }
}

fn split_think(text: &str, active: bool) -> (&str, &str) {
    if !active { return ("", text); }
    match text.find(THINK_END) {
        Some(i) => (&text[..i], &text[i + THINK_END.len()..]),
        None => (text, ""),
    }
}

fn model_name(engine: &Engine) -> &'static str {
    if engine.plain { "qwen3.6-ada" } else { "qwen4-ada" }
}

fn chat(engine: &mut Engine, vision: Option<&Vision>, tokenizer: &Tokenizer, stream: &mut TcpStream, body: &[u8]) -> Res<()> {
    let v: Value = serde_json::from_slice(body)?;
    let base = model_name(engine);
    let thinking = engine.plain && !crate::flags::is("ADA_THINKING", "0");
    let _live = crate::run::Serving::begin();
    let (ids, spans) = chat_tokens(engine, vision, tokenizer, &messages(&v)?)?;
    if ids.len() + 1 >= engine.context {
        return Err(format!("the prompt is {} tokens; the context holds {}", ids.len(), engine.context).into());
    }
    let o = Options {
        max_tokens: v["max_tokens"].as_u64().or(v["max_completion_tokens"].as_u64()).unwrap_or(1024) as usize,
        temperature: v["temperature"].as_f64().unwrap_or(0.7) as f32,
        top_p: v["top_p"].as_f64().unwrap_or(0.95) as f32,
        // "<model>-mtp": the same model, drafting with its MTP layer
        mtp: v["model"].as_str().is_some_and(|m| {
            if engine.mtp.is_some() { m.ends_with("-mtp") } else { m == format!("{base}-copy") }
        }),
    };
    let mut stops = Stops::parse(&v["stop"])?;
    let usage = |s: &Stats| json!({"prompt_tokens": ids.len(), "completion_tokens": s.generated, "total_tokens": ids.len() + s.generated});
    if v["stream"].as_bool() != Some(true) {
        let mut text = String::new();
        let mut append = |t: &str| { text.push_str(t); true };
        let stats = generate_with(engine, tokenizer, &ids, spans, &o, &mut |t| stops.push(t, &mut append))?;
        text.push_str(&stops.pending);
        let finish = if stops.matched || stats.eos { "stop" } else { "length" };
        let (reasoning, content) = split_think(&text, thinking);
        let mut message = json!({"role": "assistant", "content": content});
        if !reasoning.is_empty() {
            message["reasoning_content"] = json!(reasoning);
        }
        return reply(stream, "200 OK", &json!({
            "object": "chat.completion", "model": base,
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": usage(&stats), "timings": timings(&stats),
        }));
    }
    write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n")?;
    let chunk = |delta: Value, finish: Value| json!({"object": "chat.completion.chunk", "model": base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    let gone = std::cell::Cell::new(false);
    let mut emit_think = |is_reasoning: bool, t: &str| {
        let delta = if is_reasoning { json!({"reasoning_content": t}) } else { json!({"content": t}) };
        // A client that hangs up ends the generation.
        let err = write!(stream, "data: {}\n\n", chunk(delta, Value::Null)).and_then(|_| stream.flush()).is_err();
        if err { gone.set(true); }
        !err
    };
    let mut think = ThinkSplit::new(thinking);
    let stats = generate_with(engine, tokenizer, &ids, spans, &o, &mut |t| {
        stops.push(t, &mut |visible| think.push(visible, &mut emit_think))
    })?;
    if !stops.pending.is_empty() {
        let _ = think.push(&stops.pending, &mut emit_think);
    }
    let _ = think.finish(&mut emit_think);
    if !gone.get() {
        let mut last = chunk(json!({}), json!(if stops.matched || stats.eos { "stop" } else { "length" }));
        last["usage"] = usage(&stats);
        last["timings"] = timings(&stats);
        write!(stream, "data: {last}\n\ndata: [DONE]\n\n")?;
    }
    Ok(())
}

fn handle(engine: &mut Engine, vision: Option<&Vision>, tokenizer: &Tokenizer, mut stream: TcpStream) -> Res<()> {
    stream.set_read_timeout(Some(std::time::Duration::from_secs(10)))?;
    stream.set_write_timeout(Some(std::time::Duration::from_secs(30)))?;
    let r = read_request(&stream)?;
    match (r.method.as_str(), r.path.as_str()) {
        ("GET", "/health") => reply(&mut stream, "200 OK", &json!({"status": "ok", "service": "ada", "model": model_name(engine), "max_context": engine.context})),
        ("GET", "/v1/models") => {
            let base = model_name(engine);
            let mut data = vec![json!({"id": base, "object": "model"})];
            if engine.mtp.is_some() {
                data.push(json!({"id": format!("{base}-mtp"), "object": "model"}));
            } else if engine.verifier.is_some() {
                data.push(json!({"id": format!("{base}-copy"), "object": "model"}));
            }
            reply(&mut stream, "200 OK", &json!({"object": "list", "data": data}))
        }
        // the prompt's length in tokens, as Anthropic's endpoint answers it
        ("POST", "/v1/messages/count_tokens") => match serde_json::from_slice::<Value>(&r.body).map_err(Into::into).and_then(|v| messages(&v)).and_then(|m| chat_tokens(engine, None, tokenizer, &m)) {
            Ok((ids, _)) => reply(&mut stream, "200 OK", &json!({"input_tokens": ids.len()})),
            Err(e) => reply(&mut stream, "400 Bad Request", &json!({"error": {"message": e.to_string()}})),
        },
        ("POST", "/v1/chat/completions") => chat(engine, vision, tokenizer, &mut stream, &r.body).or_else(|e| {
            eprintln!("request error: {e}");
            // The state may be half-fed: drop it rather than continue from it.
            engine.reset()?;
            reply(&mut stream, "400 Bad Request", &json!({"error": {"message": e.to_string()}}))
        }),
        _ => reply(&mut stream, "404 Not Found", &json!({"error": {"message": "not found"}})),
    }
}

pub fn serve(engine: &mut Engine, vision: Option<&Vision>, tokenizer: &Tokenizer, address: &str) -> Res<()> {
    let listener = TcpListener::bind(address)?;
    eprintln!("listening on http://{}", listener.local_addr()?);
    for stream in listener.incoming() {
        if let Err(e) = stream.map_err(Into::into).and_then(|s| handle(engine, vision, tokenizer, s)) {
            eprintln!("request failed: {e}");
        }
    }
    Ok(())
}
