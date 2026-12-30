// glimmer-tui: passive terminal dashboard for glimmer-forge.
//
// Spawns `glimmer-forge.exe serve` (unless --no-run / --stdin), polls
// /health and /metrics, parses the per-request completion line written by
// finish_seq in scheduler.rs, and polls nvidia-smi. Layout mirrors
// llama_tui.py: status, Hardware, Speed, Slots, then the raw server log
// tail at the bottom. Bare std only, no dependencies.
//
//   cargo run --manifest-path tui/Cargo.toml --release
//   glimmer-tui --exe .\glimmer-forge.exe --port 8080 -- ./extra/serve/args
//   glimmer-tui --stdin            # read server logs from a pipe
//   glimmer-tui --no-run           # server already running: metrics only

mod render;

use std::collections::{HashMap, VecDeque};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

// ---------------------------------------------------------------- config

#[derive(Clone, Debug)]
struct Config {
    exe: String,
    port: u16,
    url: String,
    no_run: bool,
    stdin_mode: bool,
    gpu: Option<u32>,
    min_decode: usize,
    min_prefill: usize,
    log_lines: usize,
    model: Option<String>,
    draft: Option<String>,
    mmproj: Option<String>,
    max_ctx: Option<String>,
    max_slots: Option<String>,
    max_batch: Option<String>,
    top_args: Vec<String>,
    extra_args: Vec<String>,
}

fn parse_args() -> Config {
    parse_args_from(std::env::args().skip(1).collect())
}

fn parse_args_from(args: Vec<String>) -> Config {
    let mut c = Config {
        exe: "glimmer-forge.exe".to_string(),
        port: 8080,
        url: String::new(),
        no_run: false,
        stdin_mode: false,
        gpu: None,
        min_decode: 16,
        min_prefill: 32,
        log_lines: 8,
        model: None,
        draft: None,
        mmproj: None,
        max_ctx: None,
        max_slots: None,
        max_batch: None,
        top_args: vec![],
        extra_args: vec![],
    };
    let mut i = 0;
    let mut passthrough = false;
    while i < args.len() {
        let a = args[i].clone();
        if passthrough {
            c.extra_args.push(a);
            i += 1;
            continue;
        }
        let set_next = |c: &mut Config, f: &dyn Fn(&mut Config, &str)| {
            if let Some(v) = args.get(i + 1) {
                f(c, v);
            }
        };
        let mut skip_next = false;
        let known_value_flag = matches!(a.as_str(), "--exe" | "--port" | "--url" | "--gpu" | "--min-decode" | "--min-prefill" | "--log-lines"
            | "--model" | "--draft" | "--mmproj" | "--max-ctx" | "--max-slots" | "--max-batch"
            | "--lora" | "--lora-scaled" | "--lora-scale"
            | "--adapter" | "--engram-tables" | "--engram-graft-alpha");
        match a.as_str() {
            "--" => passthrough = true,
            "--exe" => set_next(&mut c, &|c, v| c.exe = v.to_string()),
            "--port" => set_next(&mut c, &|c, v| { if let Ok(x) = v.parse() { c.port = x; } }),
            "--url" => set_next(&mut c, &|c, v| c.url = v.to_string()),
            "--no-run" => c.no_run = true,
            "--stdin" => c.stdin_mode = true,
            "--gpu" => set_next(&mut c, &|c, v| c.gpu = v.parse().ok()),
            "--min-decode" => set_next(&mut c, &|c, v| { if let Ok(x) = v.parse::<usize>() { c.min_decode = x; } }),
            "--min-prefill" => set_next(&mut c, &|c, v| { if let Ok(x) = v.parse::<usize>() { c.min_prefill = x; } }),
            "--log-lines" => set_next(&mut c, &|c, v| { if let Ok(x) = v.parse::<usize>() { c.log_lines = x.max(1); } }),
            "--model" => set_next(&mut c, &|c, v| c.model = Some(v.to_string())),
            "--draft" => set_next(&mut c, &|c, v| c.draft = Some(v.to_string())),
            "--mmproj" => set_next(&mut c, &|c, v| c.mmproj = Some(v.to_string())),
            "--max-ctx" => set_next(&mut c, &|c, v| c.max_ctx = Some(v.to_string())),
            "--max-slots" => set_next(&mut c, &|c, v| c.max_slots = Some(v.to_string())),
            "--max-batch" => set_next(&mut c, &|c, v| c.max_batch = Some(v.to_string())),
            // Top-level glimmer-forge flags: forwarded BEFORE `serve`,
            // unlike extra_args which land after it.
            "--lora" | "--lora-scaled" | "--lora-scale"
            | "--adapter" | "--engram-tables" | "--engram-graft-alpha" => {
                c.top_args.push(a.clone());
                set_next(&mut c, &|c, v| c.top_args.push(v.to_string()));
            }
            _ => {
                // Serve-only flags pass through: --host/--draft-slots take a
                // value, --flag=value is self-contained, bare positionals
                // (e.g. a stray "serve") are dropped — spawn adds it.
                if a.starts_with("--lora=") || a.starts_with("--lora-scaled=") || a.starts_with("--lora-scale=")
                    || a.starts_with("--adapter=") || a.starts_with("--engram-tables=") || a.starts_with("--engram-graft-alpha=") {
                    c.top_args.push(a);
                } else if a.starts_with("--") && !a.contains('=') && matches!(a.as_str(),
                    "--host" | "--draft-slots" | "--kv-ram-mib" | "--kv-cache-dir" | "--kv-cache-disk-gib") {
                    c.extra_args.push(a);
                    if let Some(v) = args.get(i + 1) {
                        c.extra_args.push(v.clone());
                        skip_next = true;
                    }
                } else if a.starts_with("--") {
                    c.extra_args.push(a);
                }
            }
        }
        i += if skip_next || known_value_flag { 2 } else { 1 };
    }
    if c.url.is_empty() {
        c.url = format!("http://127.0.0.1:{}", c.port);
    }
    c
}

// ---------------------------------------------------------------- state

#[derive(Clone, Debug)]
struct Entry { n: usize, ms: f64, tps: f64 }

#[derive(Clone, Debug)]
#[allow(dead_code)] // several fields are parsed for completeness / future panels
struct Completion {
    slot: usize,
    req: u64,
    df_slot: Option<usize>,
    prompt: usize,
    cached: usize,
    queue_ms: f64,
    prefill_ms: f64,
    prefill_tps: f64,
    gen: usize,
    gen_ms: f64,
    decode_tps: f64,
    spec_tps: f64,
    accept_pct: f64,
    elapsed_ms: f64,
    finish: String,
    at: Instant,
}

#[derive(Clone, Debug)]
struct SlotLive {
    req: u64,
    prompt: usize,
    cached: usize,
    started_at: Instant,
    prefill_ms: Option<f64>,
}

#[derive(Clone, Debug, Default)]
struct Live {
    ok: bool,
    model: String,
    max_ctx: u64,
    max_slots: u64,
    active: u64,
    waiting: u64,
    prompt_total: u64,
    cached_total: u64,
    gen_total: u64,
    spec_steps: u64,
    spec_accepted: u64,
    spec_draft_total: u64,
    spec_draft_acc: u64,
    spec_avg: f64,
    gen_samples: Vec<(Instant, u64)>,
    prompt_samples: Vec<(Instant, u64)>,
}

#[derive(Clone, Debug)]
struct Gpu {
    idx: String, name: String, load: f64,
    used_gib: Option<f64>, total_gib: Option<f64>,
    pw: Option<f64>, plim: Option<f64>, temp: Option<f64>, mhz: Option<f64>,
}

#[derive(Default)]
struct State {
    lines: VecDeque<String>,
    line_count: u64,
    last_line: Option<Instant>,
    ended: bool,
    child: String,
    dec: VecDeque<Entry>,
    pre: VecDeque<Entry>,
    dsp: VecDeque<f64>,
    live: Live,
    gpus: Vec<Gpu>,
    gpu_err: String,
    gpu_hist: HashMap<String, (VecDeque<f64>, VecDeque<f64>)>,
    ram: Option<(f64, f64)>,
    engram_disk: Option<(f64, f64)>, // (used GiB, total GiB) for the --engram-tables volume
    disk_io: Option<(f64, f64)>,     // (read MiB/s, write MiB/s) for that volume, last poll delta
    disk_io_hist: Option<VecDeque<f64>>, // (read + write) MiB/s history, last 60 polls
    slot_last: HashMap<usize, Completion>,
    slot_live: HashMap<usize, SlotLive>,
    vision_state: String,
    gpu_last_ok: Option<Instant>,
    gpu_fails: u32,
}

fn push_entry(d: &mut VecDeque<Entry>, e: Entry) {
    d.push_back(e);
    while d.len() > 5000 { d.pop_front(); }
}

fn live_gen_tps(l: &Live) -> Option<f64> {
    let (first, last) = (l.gen_samples.first()?, l.gen_samples.last()?);
    let dt = last.0.duration_since(first.0).as_secs_f64();
    if dt >= 0.4 && last.1 >= first.1 { Some((last.1 - first.1) as f64 / dt) } else { None }
}

fn live_prompt_tps(l: &Live) -> Option<f64> {
    let (first, last) = (l.prompt_samples.first()?, l.prompt_samples.last()?);
    let dt = last.0.duration_since(first.0).as_secs_f64();
    if dt >= 0.4 && last.1 >= first.1 { Some((last.1 - first.1) as f64 / dt) } else { None }
}

// ---------------------------------------------------------------- parsing

fn strip_ansi(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '\x1b' && chars.peek() == Some(&'[') {
            chars.next();
            for c2 in chars.by_ref() { if c2.is_ascii_alphabetic() { break; } }
        } else {
            out.push(c);
        }
    }
    out
}

fn num_after(t: &[&str], key: &str) -> Option<f64> {
    t.windows(2).find(|w| w[0] == key).and_then(|w| w[1].parse().ok())
}
fn strip_parens(s: &str) -> &str {
    s.trim_start_matches('(').trim_end_matches(')')
}
fn num_before(t: &[&str], key: &str) -> Option<f64> {
    t.windows(2).rev().find(|w| strip_parens(w[1]) == key)
        .and_then(|w| strip_parens(w[0]).parse().ok())
}
fn after_pos(t: &[&str], key: &str, off: usize) -> Option<f64> {
    t.iter().position(|x| *x == key)
        .and_then(|p| t.get(p + off).copied())
        .and_then(|s| s.trim_end_matches('%').parse().ok())
}
fn paren_tps(t: &[&str], from: usize) -> Option<f64> {
    // "(2246.0 tok/s)" splits into ["(2246.0", "tok/s)"] — number precedes the unit token.
    t.iter().enumerate().skip(from).find(|(_, x)| **x == "tok/s)")
        .and_then(|(i, _)| t.get(i.checked_sub(1)?).copied())
        .and_then(|s| strip_parens(s).parse().ok())
}

/// Parse one finish_seq line:
/// slot {s} req {id} df_slot={d} prompt {P} ({C} cached) queue {q} ms |
/// prefill {PN} tok in {PMS} ms ({PTPS} tok/s) | decode {D} tok in {DMS} ms
/// ({DTPS} tok/s) | spec {SPEC} tok/step ({ACC} accepted / {STEPS} steps) |
/// elapsed {E} ms finish={reason}
fn parse_completion(line: &str) -> Option<Completion> {
    if !line.contains("prefill ") || !line.contains("decode ") || !line.contains("spec ") {
        return None;
    }
    let t: Vec<&str> = line.split_whitespace().collect();
    let prefill_pos = t.iter().position(|x| *x == "prefill")?;
    let decode_pos = t.iter().position(|x| *x == "decode")?;
    t.iter().position(|x| *x == "spec")?;
    Some(Completion {
        slot: num_after(&t, "slot")? as usize,
        req: num_after(&t, "req")? as u64,
        df_slot: t.iter().find(|x| x.starts_with("df_slot="))
            .and_then(|x| x.trim_start_matches("df_slot=").parse().ok()),
        prompt: num_after(&t, "prompt")? as usize,
        cached: num_before(&t, "cached")? as usize,
        queue_ms: after_pos(&t, "queue", 1).unwrap_or(0.0),
        prefill_ms: after_pos(&t, "prefill", 4).unwrap_or(0.0),
        prefill_tps: paren_tps(&t, prefill_pos).unwrap_or(0.0),
        gen: after_pos(&t, "decode", 1).unwrap_or(0.0) as usize,
        gen_ms: after_pos(&t, "decode", 4).unwrap_or(0.0),
        decode_tps: paren_tps(&t, decode_pos).unwrap_or(0.0),
        spec_tps: after_pos(&t, "spec", 1).unwrap_or(0.0),
        accept_pct: after_pos(&t, "accept", 1).unwrap_or(0.0),
        elapsed_ms: after_pos(&t, "elapsed", 1).unwrap_or(0.0),
        finish: t.iter().find(|x| x.starts_with("finish="))
            .map(|x| x.trim_start_matches("finish=").to_string()).unwrap_or_else(|| "?".to_string()),
        at: Instant::now(),
    })
}

fn record_line(st: &Arc<Mutex<State>>, cfg: &Config, raw: &str) {
    let line = strip_ansi(raw.trim_end_matches(['\r', '\n']));
    let mut st = st.lock().unwrap();
    st.line_count += 1;
    st.last_line = Some(Instant::now());
    if let Some(v) = line.split("vision:").nth(1) {
        let v = v.trim();
        st.vision_state = if v.contains("loading mmproj swap") {
            "swapping in — loading mmproj".to_string()
        } else if v.contains("mmproj swap dropped") {
            "swapped out — idle".to_string()
        } else if v.contains("via resident mmproj") {
            "resident — encoding".to_string()
        } else if v.contains("image cache hit") {
            "cached image — no swap needed".to_string()
        } else if v.contains("resident — loaded at startup") {
            "resident — always loaded".to_string()
        } else if v.contains("swap enabled") || v.contains("swap selected") {
            "swap mode — idle (mmproj on disk)".to_string()
        } else if v.contains("resident load skipped") {
            "swap mode — idle (resident load failed)".to_string()
        } else {
            v.to_string()
        };
    }
    st.lines.push_back(line.clone());
    while st.lines.len() > 200 { st.lines.pop_front(); }
    if line.ends_with(" admitted") && line.contains("prompt ") {
        let t: Vec<&str> = line.split_whitespace().collect();
        if let (Some(slot), Some(req), Some(prompt), Some(cached)) = (
            num_after(&t, "slot").map(|v| v as usize),
            num_after(&t, "req").map(|v| v as u64),
            num_after(&t, "prompt").map(|v| v as usize),
            num_before(&t, "cached").map(|v| v as usize),
        ) {
            st.slot_live.insert(slot, SlotLive {
                req, prompt, cached, started_at: Instant::now(), prefill_ms: None,
            });
        }
        return;
    }
    if line.contains(" prompt done in ") {
        let t: Vec<&str> = line.split_whitespace().collect();
        if let (Some(slot), Some(req), Some(ms)) = (
            num_after(&t, "slot").map(|v| v as usize),
            num_after(&t, "req").map(|v| v as u64),
            after_pos(&t, "in", 1),
        ) {
            if let Some(live) = st.slot_live.get_mut(&slot) {
                if live.req == req { live.prefill_ms = Some(ms); }
            }
        }
        return;
    }
    if let Some(c) = parse_completion(&line) {
        let prompt_new = c.prompt.saturating_sub(c.cached);
        if c.gen_ms > 0.0 && c.gen >= cfg.min_decode {
            push_entry(&mut st.dec, Entry { n: c.gen, ms: c.gen_ms, tps: c.decode_tps });
            st.dsp.push_back(c.decode_tps);
            while st.dsp.len() > 80 { st.dsp.pop_front(); }
        }
        if c.prefill_ms > 0.0 && prompt_new >= cfg.min_prefill {
            push_entry(&mut st.pre, Entry { n: prompt_new, ms: c.prefill_ms, tps: c.prefill_tps });
        }
        st.slot_live.remove(&c.slot);
        st.slot_last.insert(c.slot, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_finish_line() {
        let line = "slot 3 req 12 df_slot=2 prompt 4096 (3900 cached) queue 12.4 ms | prefill 196 tok in 87.3 ms (2246.0 tok/s) | decode 512 tok in 9801.2 ms (52.2 tok/s) | spec 6.71 tok/step · accept 82.4% (1352 / 201 draft) | elapsed 9900.9 ms finish=stop";
        let c = parse_completion(line).expect("parsed");
        assert_eq!((c.slot, c.req, c.prompt, c.cached, c.gen), (3, 12, 4096, 3900, 512));
        assert_eq!(c.df_slot, Some(2));
        assert!((c.prefill_ms - 87.3).abs() < 0.01 && (c.decode_tps - 52.2).abs() < 0.01);
        assert!((c.queue_ms - 12.4).abs() < 0.01 && (c.elapsed_ms - 9900.9).abs() < 0.01);
        assert!((c.accept_pct - 82.4).abs() < 0.01 && (c.spec_tps - 6.71).abs() < 0.01);
        assert_eq!(c.finish, "stop");
    }

    #[test]
    fn serve_flags_pass_through() {
        let cfg = parse_args_from(vec![
            "--exe".into(), "glimmer-forge.exe".into(),
            "--port".into(), "8080".into(),
            "--model".into(), "m.gguf".into(),
            "--max-ctx".into(), "1234".into(),
            "serve".into(),
            "--host".into(), "127.0.0.1".into(),
            "--draft-slots".into(), "8".into(),
            "--kv-ram-mib".into(), "8192".into(),
            "--kv-cache-dir".into(), r"D:\ai\kv".into(),
        ]);
        assert_eq!(cfg.model.as_deref(), Some("m.gguf"));
        assert_eq!(cfg.max_ctx.as_deref(), Some("1234"));
        assert_eq!(cfg.port, 8080);
        assert_eq!(cfg.extra_args, vec![
            "--host", "127.0.0.1", "--draft-slots", "8",
            "--kv-ram-mib", "8192", "--kv-cache-dir", r"D:\ai\kv"]);
    }

    #[test]
    fn admitted_then_prompt_done_marks_slot_live() {
        let cfg = parse_args();
        let st = Arc::new(Mutex::new(State::default()));
        record_line(&st, &cfg, "slot 4 req 9 prompt 500000 (499000 cached) df_slot=2 admitted");
        {
            let st = st.lock().unwrap();
            let live = st.slot_live.get(&4).expect("live after admitted");
            assert_eq!((live.req, live.prompt, live.cached), (9, 500_000, 499_000));
            assert!(live.prefill_ms.is_none());
        }
        record_line(&st, &cfg, "slot 4 req 9 prompt done in 1234.5 ms");
        let st = st.lock().unwrap();
        assert_eq!(st.slot_live.get(&4).unwrap().prefill_ms, Some(1234.5));
    }

    #[test]
    fn prom_num_reads_prometheus_samples() {
        let body = "# HELP vllm:prompt_tokens_total prompt tokens\n\
                    # TYPE vllm:prompt_tokens_total counter\n\
                    vllm:prompt_tokens_total{model_name=\"muse\"} 12345\n\
                    vllm:prefix_cache_hits_total{model_name=\"muse\"} 9876\n\
                    forge_spec_steps_total 42\n\
                    forge_spec_draft_total 201\n\
                    forge_spec_draft_accepted 1352\n\
                    forge_spec_avg_tok_per_step 6.71\n\
                    forge_spec_draft_total_bucket{le=\"+Inf\"} 1\n";
        assert_eq!(prom_num(body, "vllm:prompt_tokens_total"), Some(12345.0));
        assert_eq!(prom_num(body, "vllm:prefix_cache_hits_total"), Some(9876.0));
        assert_eq!(prom_num(body, "forge_spec_steps_total"), Some(42.0));
        assert_eq!(prom_num(body, "forge_spec_draft_total"), Some(201.0));
        assert_eq!(prom_num(body, "forge_spec_draft_accepted"), Some(1352.0));
        assert_eq!(prom_num(body, "forge_spec_avg_tok_per_step"), Some(6.71));
        assert_eq!(prom_num(body, "vllm:missing"), None);
    }
}

// ---------------------------------------------------------------- http

fn json_num(body: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{key}\"");
    let rest = body.get(body.find(&pat)? + pat.len()..)?;
    let colon = rest.find(':')? + 1;
    let mut end = colon;
    for (off, ch) in rest[colon..].char_indices() {
        if ch.is_ascii_digit() || matches!(ch, '.' | '-' | 'e' | 'E' | '+') {
            end = colon + off + ch.len_utf8();
        } else { break; }
    }
    rest[colon..end].parse().ok()
}

/// Parse one sample from a Prometheus text-exposition body: matches a line
/// starting with `name` (optionally followed by `{labels}`) and returns its
/// trailing value. `/metrics` switched from JSON to Prometheus in v0.3.5.
fn prom_num(body: &str, name: &str) -> Option<f64> {
    for line in body.lines() {
        if line.starts_with('#') {
            continue;
        }
        let Some(rest) = line.strip_prefix(name) else { continue };
        if !matches!(rest.chars().next(), Some('{') | Some(' ') | Some('\t')) {
            continue; // e.g. "name_bucket" when looking for "name"
        }
        let val = rest.rsplit_once(' ')?.1;
        return val.parse().ok();
    }
    None
}

fn json_str(body: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\"");
    let rest = body.get(body.find(&pat)? + pat.len()..)?;
    let start = rest.find('"')? + 1;
    let end = rest[start..].find('"')? + start;
    Some(rest[start..end].to_string())
}

fn http_get(base: &str, path: &str) -> Option<String> {
    let (host, port) = parse_url(base)?;
    let addr: std::net::SocketAddr = format!("{host}:{port}").parse().ok()?;
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_millis(1500)).ok()?;
    s.set_read_timeout(Some(Duration::from_millis(1500))).ok()?;
    s.set_write_timeout(Some(Duration::from_millis(1500))).ok()?;
    s.write_all(format!("GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\nConnection: close\r\n\r\n").as_bytes()).ok()?;
    let mut buf = String::new();
    s.read_to_string(&mut buf).ok()?;
    buf.split_once("\r\n\r\n").map(|(_, body)| body.to_string())
}

fn parse_url(url: &str) -> Option<(String, u16)> {
    let after = url.trim_end_matches('/').strip_prefix("http://")?;
    let (host, port) = after.split_once(':')?;
    Some((host.to_string(), port.parse().ok()?))
}

fn poll_metrics(st: &Arc<Mutex<State>>, cfg: &Config) {
    loop {
        let mut next: Option<Live> = None;
        if let Some(health) = http_get(&cfg.url, "/health") {
            let mut l = Live::default();
            l.ok = true;
            l.model = json_str(&health, "model").unwrap_or_default();
            l.max_ctx = json_num(&health, "max_ctx").unwrap_or(0.0) as u64;
            l.max_slots = json_num(&health, "max_slots").unwrap_or(0.0) as u64;
            l.active = json_num(&health, "active_seqs").unwrap_or(0.0) as u64;
            if let Some(metrics) = http_get(&cfg.url, "/metrics") {
                l.waiting = prom_num(&metrics, "vllm:num_requests_waiting").unwrap_or(0.0) as u64;
                l.prompt_total = prom_num(&metrics, "vllm:prompt_tokens_total").unwrap_or(0.0) as u64;
                l.cached_total = prom_num(&metrics, "vllm:prefix_cache_hits_total").unwrap_or(0.0) as u64;
                l.gen_total = prom_num(&metrics, "vllm:generation_tokens_total").unwrap_or(0.0) as u64;
                l.spec_steps = prom_num(&metrics, "forge_spec_steps_total").unwrap_or(0.0) as u64;
                l.spec_accepted = prom_num(&metrics, "forge_spec_accepted_total").unwrap_or(0.0) as u64;
                l.spec_draft_total = prom_num(&metrics, "forge_spec_draft_total").unwrap_or(0.0) as u64;
                l.spec_draft_acc = prom_num(&metrics, "forge_spec_draft_accepted").unwrap_or(0.0) as u64;
                l.spec_avg = prom_num(&metrics, "forge_spec_avg_tok_per_step").unwrap_or(0.0);
            }
            next = Some(l);
        }
        let mut st = st.lock().unwrap();
        match next {
            Some(mut l) => {
                // Carry the rolling sample windows over from the previous
                // poll, or live_gen_tps/live_prompt_tps never see >1 sample.
                l.gen_samples = std::mem::take(&mut st.live.gen_samples);
                l.gen_samples.retain(|(t, _)| t.elapsed() < Duration::from_secs(3));
                l.gen_samples.push((Instant::now(), l.gen_total));
                l.prompt_samples = std::mem::take(&mut st.live.prompt_samples);
                l.prompt_samples.retain(|(t, _)| t.elapsed() < Duration::from_secs(3));
                l.prompt_samples.push((Instant::now(), l.prompt_total));
                st.live = l;
            }
            None => st.live.ok = false,
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

// ---------------------------------------------------------------- hardware

fn nv_first_line(s: &str) -> String {
    s.lines().next().unwrap_or("").trim().chars().take(110).collect()
}

fn nv_run(exe: &str, q: &str, idx: Option<u32>) -> Result<Vec<Gpu>, String> {
    let mut cmd = Command::new(exe);
    cmd.arg("--query-gpu=").arg(q).arg("--format=csv,noheader,nounits");
    if let Some(i) = idx { cmd.arg("-i").arg(i.to_string()); }
    match cmd.output() {
        Ok(out) if out.status.success() => {
            let gl: Vec<Gpu> = String::from_utf8_lossy(&out.stdout).lines().filter_map(|ln| {
                let p: Vec<&str> = ln.split(',').map(|x| x.trim()).collect();
                if p.len() >= 5 {
                    let at = |i: usize| p.get(i).and_then(|v| v.parse().ok());
                    Some(Gpu {
                        idx: p[0].to_string(), name: p[1].to_string(),
                        load: at(2).unwrap_or(0.0),
                        used_gib: at(3).map(|x| x / 1024.0),
                        total_gib: at(4).map(|x| x / 1024.0),
                        pw: at(5), plim: at(6), temp: at(7), mhz: at(8),
                    })
                } else { None }
            }).collect();
            if gl.is_empty() { Err("no GPUs reported".into()) } else { Ok(gl) }
        }
        Ok(out) => Err(format!("nvidia-smi failed: {}", nv_first_line(&String::from_utf8_lossy(&out.stderr)))),
        Err(e) => Err(format!("nvidia-smi not found: {e}")),
    }
}

fn smi_poll(cfg_gpu: Option<u32>) -> Result<Vec<Gpu>, String> {
    const NV_Q_FULL: &str = "index,name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm";
    const NV_Q_MIN: &str = "index,name,utilization.gpu,memory.used,memory.total";
    const NV_PATHS: [&str; 3] = [
        "nvidia-smi",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        r"C:\Windows\System32\nvidia-smi.exe",
    ];
    let mut last_err = String::new();
    for exe in NV_PATHS {
        for q in [NV_Q_FULL, NV_Q_MIN] {
            match nv_run(exe, q, cfg_gpu) {
                Ok(gl) => return Ok(gl),
                Err(e) => last_err = e,
            }
        }
    }
    Err(last_err)
}

#[cfg(windows)]
fn nvml_poll(cfg_gpu: Option<u32>) -> Result<Vec<Gpu>, String> {
    type Hmod = *mut std::ffi::c_void;
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> Hmod;
        fn GetProcAddress(h: Hmod, name: *const u8) -> *const std::ffi::c_void;
    }
    fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }
    fn sym<T: Copy>(h: Hmod, name: &str) -> Option<T> {
        let cname = std::ffi::CString::new(name).ok()?;
        let p = unsafe { GetProcAddress(h, cname.as_ptr() as *const u8) };
        if p.is_null() { None } else { Some(unsafe { *(&p as *const *const std::ffi::c_void as *const T) }) }
    }
    #[repr(C)]
    struct NvmlMemoryV2 { version: u32, total: u64, reserved: u64, free: u64, used: u64 }
    #[repr(C)]
    struct NvmlMemoryV1 { total: u64, free: u64, used: u64 }
    #[repr(C)]
    struct NvmlUtil { gpu: u32, memory: u32 }

    let mut hmod: Hmod = std::ptr::null_mut();
    for path in ["nvml.dll", r"C:\Program Files\NVIDIA Corporation\NVSMI\nvml.dll", r"C:\Windows\System32\nvml.dll"] {
        hmod = unsafe { LoadLibraryW(wide(path).as_ptr()) };
        if !hmod.is_null() { break; }
    }
    if hmod.is_null() { return Err("nvml.dll not found".into()); }
    let (Some(init), Some(count), Some(handle)) = (
        sym::<unsafe extern "system" fn() -> u32>(hmod, "nvmlInit_v2"),
        sym::<unsafe extern "system" fn(*mut u32) -> u32>(hmod, "nvmlDeviceGetCount_v2"),
        sym::<unsafe extern "system" fn(u32, *mut Hmod) -> u32>(hmod, "nvmlDeviceGetHandleByIndex_v2"),
    ) else { return Err("NVML: core symbols missing".into()); };
    let name_fn = sym::<unsafe extern "system" fn(Hmod, *mut u8, u32) -> u32>(hmod, "nvmlDeviceGetName");
    let temp_fn = sym::<unsafe extern "system" fn(Hmod, u32, *mut u32) -> u32>(hmod, "nvmlDeviceGetTemperature");
    let power_fn = sym::<unsafe extern "system" fn(Hmod, *mut u32) -> u32>(hmod, "nvmlDeviceGetPowerUsage");
    let limit_fn = sym::<unsafe extern "system" fn(Hmod, *mut u32) -> u32>(hmod, "nvmlDeviceGetPowerManagementLimit");
    let mem_fn_v2 = sym::<unsafe extern "system" fn(Hmod, *mut NvmlMemoryV2) -> u32>(hmod, "nvmlDeviceGetMemoryInfo_v2");
    let mem_fn_v1 = sym::<unsafe extern "system" fn(Hmod, *mut NvmlMemoryV1) -> u32>(hmod, "nvmlDeviceGetMemoryInfo");
    let util_fn = sym::<unsafe extern "system" fn(Hmod, *mut NvmlUtil) -> u32>(hmod, "nvmlDeviceGetUtilizationRates");
    let clock_fn = sym::<unsafe extern "system" fn(Hmod, u32, *mut u32) -> u32>(hmod, "nvmlDeviceGetClockInfo");

    if unsafe { init() } != 0 { return Err("NVML: nvmlInit failed".into()); }
    let mut n: u32 = 0;
    if unsafe { count(&mut n) } != 0 || n == 0 { return Err("NVML: no GPUs".into()); }
    let mut out = Vec::new();
    for idx in 0..n {
        if let Some(want) = cfg_gpu { if idx != want { continue; } }
        let mut dev: Hmod = std::ptr::null_mut();
        if unsafe { handle(idx, &mut dev) } != 0 { continue; }
        let mut name = String::from("GPU");
        if let Some(f) = name_fn {
            let mut buf = [0u8; 96];
            if unsafe { f(dev, buf.as_mut_ptr(), buf.len() as u32) } == 0 {
                let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
                name = String::from_utf8_lossy(&buf[..end]).into_owned();
            }
        }
        fn query_u32(f: Option<unsafe extern "system" fn(Hmod, u32, *mut u32) -> u32>, dev: Hmod, arg: u32) -> Option<f64> {
            let mut v = 0u32;
            let f = f?;
            if unsafe { f(dev, arg, &mut v) } == 0 { Some(v as f64) } else { None }
        }
        fn query_w(f: Option<unsafe extern "system" fn(Hmod, *mut u32) -> u32>, dev: Hmod) -> Option<f64> {
            let mut v = 0u32;
            let f = f?;
            if unsafe { f(dev, &mut v) } == 0 { Some(v as f64 / 1000.0) } else { None }
        }
        let temp = query_u32(temp_fn, dev, 0);
        let pw = query_w(power_fn, dev);
        let plim = query_w(limit_fn, dev);
        let mhz = query_u32(clock_fn, dev, 1);
        let mem = mem_fn_v2.and_then(|f| {
            let mut m = NvmlMemoryV2 { version: 2, total: 0, reserved: 0, free: 0, used: 0 };
            if unsafe { f(dev, &mut m) } == 0 { Some((m.used, m.total)) } else { None }
        }).or_else(|| mem_fn_v1.and_then(|f| {
            let mut m = NvmlMemoryV1 { total: 0, free: 0, used: 0 };
            if unsafe { f(dev, &mut m) } == 0 { Some((m.used, m.total)) } else { None }
        }));
        let (used_gib, total_gib) = match mem {
            Some((used, total)) => (Some(used as f64 / (1 << 30) as f64), Some(total as f64 / (1 << 30) as f64)),
            None => (None, None),
        };
        let load = match util_fn {
            Some(f) => {
                let mut u = NvmlUtil { gpu: 0, memory: 0 };
                if unsafe { f(dev, &mut u) } == 0 { u.gpu as f64 } else { 0.0 }
            }
            None => 0.0,
        };
        out.push(Gpu {
            idx: idx.to_string(), name, load, used_gib, total_gib, pw, plim, temp, mhz,
        });
    }
    if out.is_empty() { Err("NVML: no devices".into()) } else { Ok(out) }
}

#[cfg(not(windows))]
fn nvml_poll(_cfg_gpu: Option<u32>) -> Result<Vec<Gpu>, String> {
    Err("NVML is Windows-only".into())
}

fn gpu_loop(st: &Arc<Mutex<State>>, cfg: &Config) {
    loop {
        let result = nvml_poll(cfg.gpu)
            .or_else(|e| smi_poll(cfg.gpu).map_err(|s| format!("{e} · {s}")));
        match result {
            Ok(gl) => {
                let mut st = st.lock().unwrap();
                st.gpus = gl;
                st.gpu_err.clear();
                st.gpu_fails = 0;
                st.gpu_last_ok = Some(Instant::now());
                for g in &st.gpus.clone() {
                    let h = st.gpu_hist.entry(g.idx.clone()).or_default();
                    h.0.push_back(g.load);
                    h.1.push_back(match (g.used_gib, g.total_gib) {
                        (Some(u), Some(t)) if t > 0.0 => u / t * 100.0,
                        _ => 0.0,
                    });
                    while h.0.len() > 60 { h.0.pop_front(); }
                    while h.1.len() > 60 { h.1.pop_front(); }
                }
            }
            Err(err) => {
                let mut st = st.lock().unwrap();
                st.gpu_err = err;
                st.gpu_fails += 1;
            }
        }
        if let Some((used, total)) = ram_now() {
            st.lock().unwrap().ram = Some((used, total));
        }
        if let Some(sample) = disk_now(cfg) {
            let mut st = st.lock().unwrap();
            st.engram_disk = Some((sample.used_gib, sample.total_gib));
            if let (Some(r), Some(w)) = (sample.read_mibs, sample.write_mibs) {
                st.disk_io = Some((r, w));
                let hist = st.disk_io_hist.get_or_insert_with(VecDeque::new);
                hist.push_back(r + w);
                while hist.len() > 60 { hist.pop_front(); }
            }
        }
        std::thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(windows)]
fn ram_now() -> Option<(f64, f64)> {
    #[repr(C)]
    struct MemStatusEx {
        length: u32, load: u32,
        total_phys: u64, avail_phys: u64, total_pf: u64, avail_pf: u64,
        total_virt: u64, avail_virt: u64, avail_ext_virt: u64,
    }
    extern "system" { fn GlobalMemoryStatusEx(m: *mut MemStatusEx) -> bool; }
    let mut m = MemStatusEx {
        length: std::mem::size_of::<MemStatusEx>() as u32, load: 0,
        total_phys: 0, avail_phys: 0, total_pf: 0, avail_pf: 0,
        total_virt: 0, avail_virt: 0, avail_ext_virt: 0,
    };
    if !unsafe { GlobalMemoryStatusEx(&mut m) } { return None; }
    Some(((m.total_phys - m.avail_phys) as f64 / 2f64.powi(30), m.total_phys as f64 / 2f64.powi(30)))
}

#[cfg(not(windows))]
fn ram_now() -> Option<(f64, f64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    let (mut total, mut avail) = (None, None);
    for ln in text.lines() {
        let mut it = ln.split(':');
        if let (Some(k), Some(v)) = (it.next(), it.next()) {
            let kb: i64 = v.split_whitespace().next()?.parse().ok()?;
            if k == "MemTotal" { total = Some(kb as f64 * 1024.0); }
            if k == "MemAvailable" { avail = Some(kb as f64 * 1024.0); }
        }
    }
    Some(((total? - avail?) / 2f64.powi(30), total? / 2f64.powi(30)))
}

/// Volume holding the `--engram-tables` path: `D:` for `D:\ai\models`, `/` on
/// Unix. None when the flag is absent (no engram, nothing to monitor).
fn engram_disk_root(cfg: &Config) -> Option<String> {
    let mut it = cfg.top_args.iter();
    while let Some(a) = it.next() {
        if let Some(v) = a.strip_prefix("--engram-tables=") {
            return Some(v.to_string());
        }
        if a == "--engram-tables" {
            return it.next().cloned();
        }
    }
    None
}

/// One disk poll: capacity (GiB) plus live read/write rates (MiB/s) for
/// the --engram-tables volume.
struct DiskSample {
    used_gib: f64,
    total_gib: f64,
    read_mibs: Option<f64>,
    write_mibs: Option<f64>,
}

#[cfg(windows)]
fn disk_now(cfg: &Config) -> Option<DiskSample> {
    let root = engram_disk_root(cfg)?;
    let drive: String = root.chars().take(1).collect::<String>().to_ascii_uppercase();
    if !drive.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return None;
    }
    let path = format!("{drive}:\\");
    let wide: Vec<u16> = path.encode_utf16().chain(Some(0)).collect();
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> bool;
    }
    let (mut free_avail, mut total) = (0u64, 0u64);
    if !unsafe {
        GetDiskFreeSpaceExW(wide.as_ptr(), &mut free_avail, &mut total, std::ptr::null_mut())
    } {
        return None;
    }
    let (read_mibs, write_mibs) = disk_io_rates(&wide);
    Some(DiskSample {
        used_gib: (total.saturating_sub(free_avail)) as f64 / 2f64.powi(30),
        total_gib: total as f64 / 2f64.powi(30),
        read_mibs,
        write_mibs,
    })
}

/// Read/write rates (MiB/s) for the disk behind `D:\`, from the PDH
/// "PhysicalDisk" counters (the same numbers Task Manager shows).
/// The instance is resolved by drive letter via PdhEnumObjectItems;
/// the query is cached across polls and two collections are needed
/// before a rate exists.
#[cfg(windows)]
static DISK_PDH: std::sync::OnceLock<DiskPdh> = std::sync::OnceLock::new();

#[cfg(windows)]
struct DiskPdh {
    query: *mut std::ffi::c_void,
    read: *mut std::ffi::c_void,
    write: *mut std::ffi::c_void,
}

#[cfg(windows)]
unsafe impl Send for DiskPdh {}
#[cfg(windows)]
unsafe impl Sync for DiskPdh {}

#[cfg(windows)]
fn disk_io_rates(drive_path_wide: &[u16]) -> (Option<f64>, Option<f64>) {
    type Hmod = *mut std::ffi::c_void;
    type PdhStatus = u32;
    type PdhQuery = *mut std::ffi::c_void;
    type PdhCounter = *mut std::ffi::c_void;
    // PDH_FMT_COUNTERVALUE_DOUBLE: CStatus first, then DoubleValue.
    #[repr(C)]
    struct PdhDouble { c_status: u32, double_value: f64 }
    #[repr(C)]
    struct PdhObjectItems {
        p_instance_names: *mut u16,
        p_counter_names: *mut u16,
        sz_instance_list: u32,
        sz_counter_list: u32,
        c_instance_names: u32,
        c_counter_names: u32,
        dw_flags: u32,
    }
    const PDH_CSTATUS_NO_COUNTERDATA: u32 = 0x8000_07d4;
    const PDH_CSTATUS_BAD_COUNTERNAME: u32 = 0x8000_07d7;
    extern "system" {
        fn LoadLibraryW(name: *const u16) -> Hmod;
        fn GetProcAddress(h: Hmod, name: *const u8) -> *const std::ffi::c_void;
    }
    fn wide(s: &str) -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() }
    fn sym<T: Copy>(h: Hmod, name: &str) -> Option<T> {
        let cname = std::ffi::CString::new(name).ok()?;
        let p = unsafe { GetProcAddress(h, cname.as_ptr() as *const u8) };
        if p.is_null() { None } else { Some(unsafe { *(&p as *const *const std::ffi::c_void as *const T) }) }
    }
    let hmod = unsafe { LoadLibraryW(wide("pdh.dll").as_ptr()) };
    if hmod.is_null() { return (None, None); }
    let (Some(open_query), Some(enum_items), Some(add_counter), Some(collect),
         Some(get_double), Some(pdh_free)) = (
        sym::<unsafe extern "system" fn(*const u16, *mut PdhQuery, *mut PdhStatus) -> PdhStatus>(hmod, "PdhOpenQuery"),
        sym::<unsafe extern "system" fn(PdhQuery, *const u16, *const u16, *mut *mut std::ffi::c_void, u32) -> PdhStatus>(hmod, "PdhEnumObjectItems"),
        sym::<unsafe extern "system" fn(PdhQuery, *const u16, *mut PdhCounter, *mut PdhStatus) -> PdhStatus>(hmod, "PdhAddCounter"),
        sym::<unsafe extern "system" fn(PdhQuery, *mut std::ffi::c_void, *mut PdhStatus) -> PdhStatus>(hmod, "PdhCollectQueryData"),
        sym::<unsafe extern "system" fn(PdhCounter, *mut PdhStatus, *mut PdhDouble) -> PdhStatus>(hmod, "PdhGetDoubleCounterValue"),
        sym::<unsafe extern "system" fn(*mut std::ffi::c_void, *mut PdhStatus) -> PdhStatus>(hmod, "PdhFree"),
    ) else { return (None, None); };
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let drive: String = drive_path_wide.iter().take_while(|&&c| c != 0)
        .take(1).map(|&c| c as u8 as char).collect::<String>().to_ascii_uppercase();
    let pdh = DISK_PDH.get_or_init(|| {
        let mut query: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut err: u32 = 0;
        if unsafe { open_query(std::ptr::null(), &mut query, &mut err) } != 0 || query.is_null() {
            return DiskPdh { query: std::ptr::null_mut(), read: std::ptr::null_mut(), write: std::ptr::null_mut() };
        }
        let mut items: *mut std::ffi::c_void = std::ptr::null_mut();
        let obj = wide("PhysicalDisk");
        if unsafe { enum_items(query, std::ptr::null(), obj.as_ptr(), &mut items, 0) } != 0
            || items.is_null() {
            return DiskPdh { query, read: std::ptr::null_mut(), write: std::ptr::null_mut() };
        }
        let items_ptr = items;
        let items = unsafe { &*(items_ptr as *const PdhObjectItems) };
        let mut instance: Option<String> = None;
        unsafe {
            let names = items.p_instance_names;
            let mut offset: usize = 0;
            for _ in 0..items.c_instance_names {
                let mut end = offset;
                while !(*names.add(end) == 0) { end += 1; }
                let units: Vec<u16> = (offset..end).map(|i| *names.add(i)).collect();
                let name = String::from_utf16_lossy(&units);
                if name.contains(&format!("{drive}:")) { instance = Some(name); break; }
                offset = end + 1;
            }
            let mut free_err: u32 = 0;
            pdh_free(items_ptr, &mut free_err);
        }
        let Some(instance) = instance else {
            return DiskPdh { query, read: std::ptr::null_mut(), write: std::ptr::null_mut() };
        };
        let mut read: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut write: *mut std::ffi::c_void = std::ptr::null_mut();
        let mut e: u32 = 0;
        let rpath = wide(&format!(r"\PhysicalDisk({instance})\Disk Read Bytes/sec"));
        let wpath = wide(&format!(r"\PhysicalDisk({instance})\Disk Write Bytes/sec"));
        unsafe {
            let r_status = add_counter(query, rpath.as_ptr(), &mut read, &mut e);
            let w_status = add_counter(query, wpath.as_ptr(), &mut write, &mut e);
            if r_status != 0 || w_status != 0 || read.is_null() || write.is_null() {
                return DiskPdh { query, read: std::ptr::null_mut(), write: std::ptr::null_mut() };
            }
        }
        DiskPdh { query, read, write }
    });
    if pdh.query.is_null() || pdh.read.is_null() || pdh.write.is_null() {
        return (None, None);
    }
    let mut err: u32 = 0;
    unsafe {
        if collect(pdh.query, std::ptr::null_mut(), &mut err) != 0 {
            return (None, None);
        }
    }
    let get = |h: *mut std::ffi::c_void| -> Option<f64> {
        let mut v = PdhDouble { c_status: 0, double_value: 0.0 };
        let mut e: u32 = 0;
        if unsafe { get_double(h, &mut e, &mut v) } != 0 { return None; }
        // First collect has no data yet; that's expected, not an error.
        if v.c_status == PDH_CSTATUS_NO_COUNTERDATA { return None; }
        if v.c_status == PDH_CSTATUS_BAD_COUNTERNAME { return None; }
        if v.double_value.is_finite() { Some(v.double_value) } else { None }
    };
    let (r, w) = (get(pdh.read), get(pdh.write));
    (r.map(|b| b / 2f64.powi(20)), w.map(|b| b / 2f64.powi(20)))
}

#[cfg(not(windows))]
fn disk_now(cfg: &Config) -> Option<DiskSample> {
    let root = engram_disk_root(cfg)?;
    #[repr(C)]
    struct StatVfs {
        f_bsize: u64,
        f_frsize: u64,
        f_blocks: u64,
        f_bfree: u64,
        f_bavail: u64,
        f_files: u64,
        f_ffree: u64,
        f_favail: u64,
        f_flag: u64,
        f_namemax: u64,
    }
    extern "C" {
        fn statvfs(path: *const std::os::raw::c_char, buf: *mut StatVfs) -> i32;
    }
    let cpath = std::ffi::CString::new(root.clone()).ok()?;
    let mut st = StatVfs {
        f_bsize: 0, f_frsize: 0, f_blocks: 0, f_bfree: 0, f_bavail: 0,
        f_files: 0, f_ffree: 0, f_favail: 0, f_flag: 0, f_namemax: 0,
    };
    if unsafe { statvfs(cpath.as_ptr(), &mut st) } != 0 {
        return None;
    }
    let total = (st.f_blocks as f64) * (st.f_bsize as f64) / 2f64.powi(30);
    let free = (st.f_bavail as f64) * (st.f_bsize as f64) / 2f64.powi(30);
    let (read_mibs, write_mibs) = diskstats_io(&root);
    Some(DiskSample {
        used_gib: total - free,
        total_gib: total,
        read_mibs,
        write_mibs,
    })
}

/// Cumulative bytes read/written for the device backing `path`, from
/// /proc/diskstats (sector counts × 512). Matches by major:minor from stat.
/// State is kept in a thread-local so each poll can diff against the last.
#[cfg(not(windows))]
thread_local! {
    static DISKSTATS_PREV: std::cell::RefCell<Option<(u64, u64, std::time::Instant)>> =
        std::cell::RefCell::new(None);
}
#[cfg(not(windows))]
fn diskstats_io(path: &str) -> (Option<f64>, Option<f64>) {
    use std::os::unix::fs::MetadataExt;
    let dev = match std::fs::metadata(path) { Ok(m) => m.dev(), Err(_) => return (None, None) };
    let (major, minor) = ((dev >> 8) & 0xfff, dev & 0xff);
    let text = match std::fs::read_to_string("/proc/diskstats") { Ok(t) => t, Err(_) => return (None, None) };
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.len() < 14 { continue; }
        let (Some(m), Some(n)) = (f[0].parse::<u64>().ok(), f[1].parse::<u64>().ok()) else { continue };
        if m == major && n == minor {
            let to_bytes = |s: &str| s.parse::<u64>().ok().map(|sec| sec * 512);
            let (Some(r), Some(w)) = (to_bytes(f[3]), to_bytes(f[7])) else { return (None, None) };
            return DISKSTATS_PREV.with(|prev| {
                let mut prev = prev.borrow_mut();
                let now = std::time::Instant::now();
                let out: Option<(f64, f64)> = match *prev {
                    Some((pr, pw, at)) if r >= pr && w >= pw => {
                        let dt = now.duration_since(at).as_secs_f64();
                        if dt > 0.0 {
                            Some(((r - pr) as f64 / dt / 2f64.powi(20),
                                  (w - pw) as f64 / dt / 2f64.powi(20)))
                        } else { None }
                    }
                    _ => None,
                };
                *prev = Some((r, w, now));
                match out {
                    Some((r_mibs, w_mibs)) => (Some(r_mibs), Some(w_mibs)),
                    None => (None, None),
                }
            });
        }
    }
    (None, None)
}

// ---------------------------------------------------------------- terminal

#[cfg(unix)]
#[repr(C)]
struct Termios {
    c_iflag: u32, c_oflag: u32, c_cflag: u32, c_lflag: u32,
    c_line: u8, c_cc: [u8; 32], c_ispeed: u32, c_ospeed: u32,
}
#[cfg(unix)]
#[derive(Clone, Copy)]
struct RawState { iflag: u32, oflag: u32, cflag: u32, lflag: u32, cc: [u8; 32] }
#[cfg(windows)]
struct RawState { input: Option<u32>, output: u32 }

#[cfg(unix)]
fn enter_raw() -> Option<RawState> {
    extern "C" {
        fn tcgetattr(fd: i32, term: *mut Termios) -> i32;
        fn tcsetattr(fd: i32, action: i32, term: *const Termios) -> i32;
        fn tcflush(fd: i32, queue: i32) -> i32;
    }
    let mut t = unsafe { std::mem::zeroed::<Termios>() };
    if unsafe { tcgetattr(0, &mut t) } != 0 { return None; }
    let saved = RawState { iflag: t.c_iflag, oflag: t.c_oflag, cflag: t.c_cflag,
                           lflag: t.c_lflag, cc: t.c_cc };
    t.c_iflag &= !(0x0002 | 0x0040);            // IXON | ICRNL
    t.c_oflag &= !0x0001;                        // OPOST
    t.c_lflag &= !(0x0008 | 0x0002 | 0x8000 | 0x0001); // ECHO | ICANON | IEXTEN | ISIG
    t.c_cc[6] = 1; t.c_cc[5] = 0;                // VMIN, VTIME
    unsafe { tcsetattr(0, 1, &t) };              // TCSADRAIN: flush queued output first
    unsafe { tcflush(0, 0) };                    // TCIFLUSH: drop stale queued input
    Some(saved)
}
#[cfg(unix)]
fn exit_raw(saved: Option<RawState>) {
    if let Some(s) = saved {
        extern "C" { fn tcsetattr(fd: i32, action: i32, term: *const Termios) -> i32; }
        let mut t = unsafe { std::mem::zeroed::<Termios>() };
        t.c_iflag = s.iflag; t.c_oflag = s.oflag; t.c_cflag = s.cflag;
        t.c_lflag = s.lflag; t.c_cc = s.cc;
        unsafe { tcsetattr(0, 1, &t) };            // TCSADRAIN
    }
}
#[cfg(windows)]
fn enter_raw() -> Option<RawState> {
    extern "system" {
        fn GetStdHandle(which: u32) -> isize;
        fn GetConsoleMode(h: isize, mode: *mut u32) -> bool;
        fn SetConsoleMode(h: isize, mode: u32) -> bool;
        fn FlushConsoleInputBuffer(h: isize) -> bool;
    }
    let h_in = unsafe { GetStdHandle(-10i32 as u32) }; // STD_INPUT_HANDLE
    let h_out = unsafe { GetStdHandle(-11i32 as u32) }; // STD_OUTPUT_HANDLE
    let mut mode_out = 0u32;
    if !unsafe { GetConsoleMode(h_out, &mut mode_out) } { return None; }
    // PROCESSED_OUTPUT | VIRTUAL_TERMINAL_PROCESSING
    unsafe { SetConsoleMode(h_out, mode_out | 0x0001 | 0x0004) };
    // Keep ENABLE_PROCESSED_INPUT so Ctrl+C arrives as byte 0x03, not a
    // console-control event. Clear everything that would make ReadFile
    // return INPUT_RECORD structs instead of key bytes, or swallow input.
    let mut mode_in = 0u32;
    let input = if unsafe { GetConsoleMode(h_in, &mut mode_in) } {
        unsafe {
            SetConsoleMode(h_in, mode_in & !(0x0002 | 0x0004 | 0x0020 | 0x0010 | 0x0080 | 0x0040));
            // Discard keystrokes queued before launch (e.g. a Ctrl+C from
            // the previous command) so they don't quit us on the first read.
            FlushConsoleInputBuffer(h_in);
        }
        Some(mode_in)
    } else {
        None
    };
    Some(RawState { input, output: mode_out })
}
#[cfg(windows)]
fn exit_raw(saved: Option<RawState>) {
    if let Some(s) = saved {
        extern "system" {
            fn GetStdHandle(which: u32) -> isize;
            fn SetConsoleMode(h: isize, mode: u32) -> bool;
            fn FlushConsoleInputBuffer(h: isize) -> bool;
        }
        unsafe {
            if let Some(mode_in) = s.input {
                // Discard keystrokes queued during the run so they don't
                // dump into the shell prompt the moment echo returns.
                FlushConsoleInputBuffer(GetStdHandle(-10i32 as u32));
                SetConsoleMode(GetStdHandle(-10i32 as u32), mode_in);
            }
            SetConsoleMode(GetStdHandle(-11i32 as u32), s.output);
        }
    }
}

fn term_size() -> (usize, usize) {
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Winsize { row: u16, col: u16, x: u16, y: u16 }
        extern "C" { fn ioctl(fd: i32, request: u64, ...) -> i32; }
        let mut ws = Winsize { row: 0, col: 0, x: 0, y: 0 };
        if unsafe { ioctl(1, 0x5413, &mut ws as *mut Winsize) } == 0 && ws.col > 0 && ws.row > 0 {
            return (ws.col as usize, ws.row as usize);
        }
        (100, 30)
    }
    #[cfg(windows)]
    {
        #[repr(C)]
        struct Coord { x: i16, y: i16 }
        #[repr(C)]
        struct SmallRect { left: i16, top: i16, right: i16, bottom: i16 }
        #[repr(C)]
        struct Csbi { size: Coord, cursor: Coord, attr: u16, window: SmallRect, scroll: SmallRect }
        extern "system" {
            fn GetStdHandle(which: u32) -> isize;
            fn GetConsoleScreenBufferInfo(h: isize, info: *mut Csbi) -> bool;
        }
        let mut info = Csbi {
            size: Coord { x: 0, y: 0 }, cursor: Coord { x: 0, y: 0 }, attr: 0,
            window: SmallRect { left: 0, top: 0, right: 0, bottom: 0 },
            scroll: SmallRect { left: 0, top: 0, right: 0, bottom: 0 },
        };
        if unsafe { GetConsoleScreenBufferInfo(GetStdHandle(-11i32 as u32), &mut info) } {
            return ((info.window.right - info.window.left + 1).max(1) as usize,
                    (info.window.bottom - info.window.top + 1).max(1) as usize);
        }
        (100, 30)
    }
}

fn start_key_reader(wake: Arc<Mutex<Vec<u8>>>) {
    std::thread::spawn(move || {
        let stdin = std::io::stdin();
        for b in stdin.bytes().flatten() {
            // q / Esc only — Ctrl+C (0x03) is Windows Terminal's copy key;
            // treating it as quit meant copying anything killed the TUI.
            if matches!(b, b'q' | b'Q' | 0x1B) {
                wake.lock().unwrap().push(b);
                return;
            }
        }
    });
}

fn poll_quit(wake: &Arc<Mutex<Vec<u8>>>) -> bool { !wake.lock().unwrap().is_empty() }

// ---------------------------------------------------------------- child / stdin

fn spawn_reader<R: Read + Send + 'static>(r: R, st: Arc<Mutex<State>>, cfg: Config) {
    std::thread::spawn(move || {
        let mut rd = BufReader::new(r);
        let mut line = String::new();
        loop {
            line.clear();
            match rd.read_line(&mut line) {
                Ok(0) => break,
                Ok(_) => record_line(&st, &cfg, &line),
                Err(_) => break,
            }
        }
        st.lock().unwrap().ended = true;
    });
}

fn spawn_child(cfg: &Config, st: &Arc<Mutex<State>>) -> Option<Child> {
    let mut cmd = Command::new(&cfg.exe);
    for (flag, val) in [
        ("--model", &cfg.model),
        ("--draft", &cfg.draft),
        ("--mmproj", &cfg.mmproj),
        ("--max-ctx", &cfg.max_ctx),
        ("--max-slots", &cfg.max_slots),
        ("--max-batch", &cfg.max_batch),
    ] {
        if let Some(v) = val {
            cmd.arg(flag).arg(v);
        }
    }
    cmd.args(&cfg.top_args).arg("serve").arg("--port").arg(cfg.port.to_string())
        .args(&cfg.extra_args)
        .stdin(Stdio::null()) // key-reader thread owns the console; don't split keystrokes
        .stdout(Stdio::piped()).stderr(Stdio::piped());
    match cmd.spawn() {
        Ok(mut child) => {
            st.lock().unwrap().child = "running".to_string();
            if let Some(o) = child.stdout.take() {
                spawn_reader(o, Arc::clone(st), cfg.clone());
            }
            if let Some(e) = child.stderr.take() {
                spawn_reader(e, Arc::clone(st), cfg.clone());
            }
            Some(child)
        }
        Err(e) => {
            st.lock().unwrap().child = format!("spawn failed: {e} (try --exe path/to/glimmer-forge.exe)");
            None
        }
    }
}

fn write_frame(bytes: &[u8]) {
    let mut out = std::io::stdout().lock();
    let _ = out.write_all(bytes);
    let _ = out.flush();
}

// ---------------------------------------------------------------- main

fn main() {
    let cfg = parse_args();
    let st: Arc<Mutex<State>> = Arc::new(Mutex::new(State {
        child: if cfg.stdin_mode { "--stdin".to_string() }
               else if cfg.no_run { "not started (--no-run)".to_string() }
               else { "starting…".to_string() },
        ..Default::default()
    }));
    let mut child: Option<Child> = None;
    if cfg.stdin_mode {
        let stdin = std::io::stdin();
        spawn_reader(stdin, Arc::clone(&st), cfg.clone());
    } else if !cfg.no_run {
        child = spawn_child(&cfg, &st);
    }
    std::thread::spawn({ let s = Arc::clone(&st); let c = cfg.clone(); move || poll_metrics(&s, &c) });
    std::thread::spawn({ let s = Arc::clone(&st); let c = cfg.clone(); move || gpu_loop(&s, &c) });
    let wake: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
    let saved = enter_raw();
    start_key_reader(Arc::clone(&wake));
    let mut out = std::io::stdout();
    let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[?7l"); // alt screen, hide cursor, disable autowrap
    let _ = out.flush();
    // Even a panic in term_size/write_frame/poll_quit must land on the
    // cleanup below — child killed, alt screen left, modes restored.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        frame_loop(&st, &cfg, &wake);
    }));
    if let Some(mut c) = child { let _ = c.kill(); }
    let _ = out.write_all(b"\x1b[?25h\x1b[?7h\x1b[?1049l"); // show cursor, re-enable autowrap, leave alt screen
    let _ = out.flush();
    exit_raw(saved);
}

fn frame_loop(st: &Arc<Mutex<State>>, cfg: &Config, wake: &Arc<Mutex<Vec<u8>>>) {
    let mut last_lines: Vec<String> = Vec::new();
    let mut last_size: Option<(usize, usize)> = None;
    loop {
        let (w, h) = term_size();
        // A panicking frame (poisoned lock, bad metric) must not kill the
        // loop — and with it, the child it is supposed to supervise.
        let lines = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            render::render(st, cfg, w, h)
        })) {
            Ok(lines) => lines.into_iter().map(|ln| render::trunc_line(&ln, w)).collect::<Vec<_>>(),
            Err(_) => {
                std::thread::sleep(Duration::from_millis(250));
                if poll_quit(wake) { break; }
                continue;
            }
        };
        // Only rewrite rows whose text changed; on a resize, force a full
        // repaint so stale rows from the old geometry can't linger.
        let resized = last_size != Some((w, h));
        if resized { last_lines.clear(); }
        let mut buf = String::from("\x1b[?25l");
        let mut any_changed = false;
        for (i, ln) in lines.iter().enumerate().take(h) {
            if last_lines.get(i).map(String::as_str) != Some(ln.as_str()) {
                any_changed = true;
                // Absolute cursor per line: no reliance on \n translation or
                // previous-frame cursor state, so a repaint can't smear rows.
                buf.push_str(&format!("\x1b[{};1H\x1b[2K{}", i + 1, ln));
            }
        }
        if any_changed {
            // Clear anything below the last rendered row.
            buf.push_str(&format!("\x1b[{};1H\x1b[J", lines.len().min(h) + 1));
            write_frame(buf.as_bytes());
            last_lines = lines.iter().take(h).cloned().collect();
        }
        last_size = Some((w, h));
        if poll_quit(wake) { break; }
        // 2 fps idle, 4 fps while a slot is live — live tok/s and `Xs in`
        // counters are the only things that actually move between polls.
        let busy = st.lock().unwrap().slot_live.is_empty() == false;
        std::thread::sleep(Duration::from_millis(if busy { 250 } else { 500 }));
    }
}

