use super::*;
use std::sync::{Arc, Mutex};

const GOLD: &str = "\x1b[38;2;201;162;39m";
const BOLD: &str = "\x1b[1m";
const DIM: &str = "\x1b[2m";
const GREEN: &str = "\x1b[32m";
const YELLOW: &str = "\x1b[33m";
const RED: &str = "\x1b[31m";
const GREY: &str = "\x1b[90m";
const RESET: &str = "\x1b[0m";
const BLOCKS: [char; 8] = ['\u{2581}', '\u{2582}', '\u{2583}', '\u{2584}', '\u{2585}', '\u{2586}', '\u{2587}', '\u{2588}'];

fn visible_len(s: &str) -> usize {
    let mut n = 0;
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\x1b' && it.peek() == Some(&'[') {
            it.next(); // consume the '['
            for c2 in it.by_ref() { if c2.is_ascii_alphabetic() { break; } }
        } else { n += 1; }
    }
    n
}

fn trunc(s: &str, w: usize) -> String {
    if visible_len(s) <= w { return s.to_string(); }
    let mut out = String::new();
    let mut n = 0;
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c == '\x1b' && it.peek() == Some(&'[') {
            out.push(c);
            if let Some(bracket) = it.next() { out.push(bracket); }
            for c2 in it.by_ref() { out.push(c2); if c2.is_ascii_alphabetic() { break; } }
        } else if n < w {
            out.push(c);
            n += 1;
        } else if c == '\x1b' && it.peek() == Some(&'[') {
            // Past the cap: keep trailing escapes (e.g. RESET) so the
            // cursor isn't left coloured.
            out.push(c);
            if let Some(bracket) = it.next() { out.push(bracket); }
            for c2 in it.by_ref() { out.push(c2); if c2.is_ascii_alphabetic() { break; } }
        }
    }
    out
}

fn pad_to(s: &str, w: usize) -> String {
    let n = visible_len(s);
    if n >= w { trunc(s, w) } else { format!("{s}{}", " ".repeat(w - n)) }
}

/// Public wrapper around `trunc` for the frame loop's last-resort width
/// guard: every emitted row must fit in `w` columns, whatever a panel
/// produced.
pub fn trunc_line(s: &str, w: usize) -> String {
    trunc(s, w)
}

fn bar(frac: f64, w: usize, color: Option<&str>) -> String {
    let frac = frac.clamp(0.0, 1.0);
    let n = (frac * w as f64).round() as usize;
    let c = color.unwrap_or(if frac < 0.7 { GREEN } else if frac < 0.9 { YELLOW } else { RED });
    format!("{c}{}{RESET}{GREY}{}{RESET}", "█".repeat(n.min(w)), "░".repeat(w.saturating_sub(n)))
}

fn spark(vals: &[f64], lo: f64, hi: Option<f64>, w: usize) -> String {
    let v: Vec<f64> = vals.iter().take(w).cloned().collect();
    if v.is_empty() { return String::new(); }
    let hi = hi.unwrap_or_else(|| v.iter().cloned().fold(0.0f64, f64::max));
    let rng = (hi - lo).max(1e-9);
    v.iter().map(|x| BLOCKS[((x - lo) / rng * 7.999).clamp(0.0, 7.999) as usize]).collect()
}

fn panel(title: &str, inner: Vec<String>, width: usize) -> Vec<String> {
    let mut out = vec![format!(
        "{GREY}\u{250C}─ {GOLD}{BOLD}{title}{RESET}{GREY} {}{RESET}",
        "─".repeat(width.saturating_sub(visible_len(title) + 4)))];
    for ln in inner {
        out.push(format!("{GREY}│{RESET} {}{GREY} │{RESET}",
            pad_to(&trunc(&ln, width.saturating_sub(4)), width.saturating_sub(4))));
    }
    out.push(format!("{GREY}└{}\u{2518}{RESET}", "─".repeat(width.saturating_sub(2))));
    out
}

fn hw_line(label: &str, body: String, tail: String, bw: usize) -> String {
    format!("{label:<4}  {}{DIM}  {RESET}{tail}", pad_to(&body, bw))
}

fn gpu_box(st: &State, g: &Gpu, bw: usize) -> Vec<String> {
    let mut lines = vec![format!("{BOLD}GPU {}{RESET}  {DIM}{}{RESET}", g.idx, g.name)];
    lines.push(hw_line("load", bar(g.load / 100.0, bw, None), format!("{:.0}%", g.load), bw));
    let vram_frac = match (g.used_gib, g.total_gib) {
        (Some(u), Some(t)) => u / t.max(1e-9),
        _ => 0.0,
    };
    let vram = match (g.used_gib, g.total_gib) {
        (Some(u), Some(t)) => format!("{u:.1}/{t:.1} GiB"),
        _ => "VRAM ?".to_string(),
    };
    lines.push(hw_line("VRAM", bar(vram_frac, bw, None), vram, bw));
    let (hl, hm) = st.gpu_hist.get(&g.idx)
        .map(|(a, b)| (a.clone(), b.clone())).unwrap_or_default();
    let sp = |v: VecDeque<f64>| pad_to(&spark(&v.into_iter().collect::<Vec<_>>(), 0.0, Some(100.0), bw), bw);
    lines.push(hw_line("hist", sp(hl), format!("{DIM}load trend{RESET}"), bw));
    lines.push(hw_line("", sp(hm), format!("{DIM}memory trend{RESET}"), bw));
    let pwr = match (g.pw, g.plim) {
        (Some(p), Some(l)) => format!("{p:.0}/{l:.0} W"),
        (Some(p), None) => format!("{p:.0} W"),
        _ => "– W".to_string(),
    };
    let temp = g.temp.map(|t| format!("{t:.0}°C")).unwrap_or_else(|| "?°C".into());
    let mhz = g.mhz.map(|m| format!("{m:.0}MHz")).unwrap_or_else(|| "?MHz".into());
    lines.push(hw_line("pwr", format!("{pwr}·{temp}·{mhz}"), String::new(), bw));
    lines
}

fn hardware(st: &State, width: usize) -> Vec<String> {
    let bw_full = if width >= 100 { 28 } else { width.saturating_sub(38).clamp(6, 28) };
    let mut out: Vec<String> = vec![];
    if st.gpus.is_empty() {
        let body = if st.gpu_err.is_empty() {
            format!("{DIM}waiting for nvidia-smi…{RESET}")
        } else {
            format!("{RED}{}{RESET}", st.gpu_err)
        };
        out.push(hw_line("GPU", body, String::new(), bw_full));
    } else if st.gpus.len() > 1 && width >= 70 {
        // Side-by-side boxes, two per row; each column gets half the panel.
        let col_w = width.saturating_sub(6) / 2; // panel borders (4) + 2-space gutter
        let bw = col_w.saturating_sub(22).clamp(4, 28);
        for pair in st.gpus.chunks(2) {
            let boxes: Vec<Vec<String>> = pair.iter().map(|g| gpu_box(st, g, bw)).collect();
            let max = boxes.iter().map(|b| b.len()).max().unwrap_or(0);
            for i in 0..max {
                let left = boxes[0].get(i).map(|l| pad_to(l, col_w))
                    .unwrap_or_else(|| " ".repeat(col_w));
                if boxes.len() > 1 {
                    let right = boxes[1].get(i).map(|l| pad_to(l, col_w))
                        .unwrap_or_else(|| " ".repeat(col_w));
                    out.push(format!("{left}  {right}"));
                } else {
                    out.push(left);
                }
            }
        }
    } else {
        for g in &st.gpus {
            out.extend(gpu_box(st, g, bw_full));
        }
    }
    if let Some((used, total)) = st.engram_disk {
        if !st.gpus.is_empty() { out.push(String::new()); }
        // Utilization bar with the % used beside it, then live read/write
        // rates (Task Manager style). Rates appear after the first two
        // PDH collections; the % is always shown.
        let pct = used / total.max(1e-9) * 100.0;
        let io = match st.disk_io {
            Some((r, w)) => format!(" · {r:.1} MiB/s R · {w:.1} MiB/s W"),
            None => String::new(),
        };
        out.push(hw_line("n-gram disk", bar(pct / 100.0, bw_full, None),
            format!("{pct:.0}% used{io}"), bw_full));
        // Trend of the activity (read + write MiB/s): the capacity % barely
        // moves, so a capacity sparkline looked flat/broken.
        if let Some(hist) = &st.disk_io_hist {
            let vals: Vec<f64> = hist.iter().cloned().collect();
            let spark = pad_to(&spark(&vals, 0.0, None, bw_full), bw_full);
            out.push(hw_line("", spark, format!("{DIM}usage trend{RESET}"), bw_full));
        }
    }
    if let Some((used, total)) = st.ram {
        if !st.gpus.is_empty() { out.push(String::new()); }
        out.push(hw_line("RAM", bar(used / total.max(1e-9), bw_full, None),
            format!("{:.1} GiB / {:.1} GiB", used, total), bw_full));
    }
    if !st.gpus.is_empty() && st.gpu_fails > 0 {
        let age = st.gpu_last_ok.map(|t| t.elapsed().as_secs()).unwrap_or(0);
        out.push(format!("{DIM}nvidia-smi: last ok {age}s ago · {} missed poll(s){RESET}", st.gpu_fails));
    }
    panel("Hardware", out, width)
}

fn speed_row(name: &str, d: &VecDeque<Entry>, detail: String, show_n: bool) -> String {
    let (last, avg, top, low, count) = if d.is_empty() {
        ("–".to_string(), "–".to_string(), "–".to_string(), "–".to_string(), 0usize)
    } else {
        let last = format!("{:.1}", d.back().unwrap().tps);
        let wavg = d.iter().map(|x| x.n as f64).sum::<f64>() / (d.iter().map(|x| x.ms).sum::<f64>() / 1000.0);
        (last, format!("{wavg:.1}"), format!("{:.1}", d.iter().map(|x| x.tps).fold(f64::NEG_INFINITY, f64::max)),
         format!("{:.1}", d.iter().map(|x| x.tps).fold(f64::INFINITY, f64::min)), d.len())
    };
    if show_n {
        format!("{name:<8}{last:>8} {avg:>8} {top:>8} {low:>8} {count:>9}  {detail}")
    } else {
        format!("{name:<8}{last:>8} {avg:>8} {top:>8} {low:>8}  {detail}")
    }
}

fn speeds(st: &State, width: usize) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    match (st.live.ok, live_gen_tps(&st.live)) {
        (true, Some(t)) => {
            let (decoding, prefilling) = phase_counts(st);
            if decoding == 0 && prefilling > 0 {
                out.push(format!("{DIM}now            {YELLOW}{BOLD}prefilling ×{prefilling}{RESET}"))
            } else {
                out.push(format!("{DIM}now            {GREEN}{BOLD}{t:.1} tok/s{RESET}{DIM}  ({} decoding){RESET}",
                    if decoding > 0 { decoding } else { st.live.active as usize }))
            }
        }
        (true, None) => out.push(format!("{DIM}now            idle{RESET}")),
        _ => out.push(format!("{DIM}now            – (metrics off){RESET}")),
    }
    let show_n = width >= 64;
    out.push(String::new());
    if show_n {
        out.push(format!("{DIM}{:<8}{:>8} {:>8} {:>8} {:>8} {:>9}  draft · cache{RESET}", "tokens/s", "last", "avg", "top", "low", "requests"));
    } else {
        out.push(format!("{DIM}{:<8}{:>8} {:>8} {:>8} {:>8}  draft · cache{RESET}", "tokens/s", "last", "avg", "top", "low"));
    }
    let l = &st.live;
    let dec_detail = if l.spec_draft_total > 0 {
        format!("dflash {:.0}% accept · {:.2} tok/step",
            l.spec_draft_acc as f64 / l.spec_draft_total as f64 * 100.0, l.spec_avg)
    } else if l.spec_steps > 0 {
        format!("dflash {:.2} tok/step", l.spec_avg)
    } else { "–".to_string() };
    let pre_detail = if l.prompt_total > 0 {
        format!("cache hit {:.1}%", l.cached_total as f64 / l.prompt_total as f64 * 100.0)
    } else { "–".to_string() };
    out.push(speed_row("decode", &st.dec, dec_detail, show_n));
    out.push(speed_row("prefill", &st.pre, pre_detail, show_n));
    out.push(String::new());
    let dsp: Vec<f64> = st.dsp.iter().cloned().collect();
    let lo = dsp.iter().cloned().fold(f64::INFINITY, f64::min);
    let w = (width.saturating_sub(18)).clamp(8, 50);
    out.push(format!("{DIM}decode trend  {RESET}{}", pad_to(&spark(&dsp, if dsp.is_empty() { 0.0 } else { lo }, None, w), w)));
    panel("Speed", out, width)
}

fn format_num(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, ch) in s.chars().rev().enumerate() {
        if i > 0 && i % 3 == 0 { out.push(','); }
        out.push(ch);
    }
    out.chars().rev().collect()
}

fn slots(st: &State, width: usize, max_rows: usize) -> Vec<String> {
    let total = if st.live.max_slots > 0 { st.live.max_slots as usize } else { 8 };
    let busy = (st.live.active as usize).min(total);
    let mut items: Vec<String> = vec![];
    items.push(format!("{busy} of {total} busy · {} idle{}",
        total.saturating_sub(busy),
        if st.live.waiting > 0 { format!(" · {} waiting", st.live.waiting) } else { String::new() }));
    let max_ctx = st.live.max_ctx;
    let budget = max_rows.saturating_sub(1).min(16); // header already pushed
    let mut shown = 0usize;
    // Live requests first: admitted (prefill) then first-token (decoding).
    let mut live: Vec<(usize, &SlotLive)> = st.slot_live.iter().map(|(k, v)| (*k, v)).collect();
    live.sort_by_key(|(_, v)| std::cmp::Reverse(v.started_at));
    for (id, v) in &live {
        if shown >= budget { break; }
        let ctx = if max_ctx > 0 {
            format!(" · {}/{} ctx ({:.1}%)", format_num(v.prompt as u64), format_num(max_ctx),
                v.prompt as f64 / max_ctx as f64 * 100.0)
        } else { String::new() };
        let info = if v.prefill_ms.is_none() {
            format!("reading prompt · {} ({} cached){} · {}s in",
                format_num(v.prompt as u64), format_num(v.cached as u64), ctx,
                v.started_at.elapsed().as_secs())
        } else {
            format!("decoding · prompt {} ({} cached){} · prefill {:.0} ms · {}s in",
                format_num(v.prompt as u64), format_num(v.cached as u64), ctx,
                v.prefill_ms.unwrap_or(0.0), v.started_at.elapsed().as_secs())
        };
        // Plain text only: the coloured state word and context bar rendered
        // as escape-code fragments in Windows Terminal on this box.
        items.push(format!("slot {id:<3}  {info}"));
        shown += 1;
    }
    // Then the most recent completions, skipping slots still live.
    let mut recent: Vec<(usize, &Completion)> = st.slot_last.iter()
        .filter(|(k, _)| !st.slot_live.contains_key(k)).map(|(k, v)| (*k, v)).collect();
    recent.sort_by_key(|(_, c)| std::cmp::Reverse(c.at));
    for (id, c) in &recent {
        if shown >= budget { break; }
        items.push(format!("slot {id:<3}  last req {}: {} gen @ {:.1} tok/s · spec {:.0}% accept · {:.2} tok/step · {}s ago · finish={}",
            c.req, c.gen, c.decode_tps, c.accept_pct, c.spec_tps, c.at.elapsed().as_secs(), c.finish));
        shown += 1;
    }
    if live.len() + recent.len() > shown {
        items.push(format!("{DIM}+{} more{RESET}", live.len() + recent.len() - shown));
    }
    if live.is_empty() && recent.is_empty() {
        items.push(format!("{DIM}no activity yet — rows fill as requests arrive{RESET}"));
    }
    let title = if st.live.ok { format!("Slots  {busy}/{total} busy") } else { "Slots".to_string() };
    panel(&title, items, width)
}

/// Phase split from per-slot log-line tracking: `prefill_ms: None` means the
/// slot is still prefill-ing, `Some` means it has started decoding. Falls back
/// to (None, None) when log parsing has no live slots (e.g. attached mid-run),
/// so callers can fall back to the server's aggregate `active_seqs`.
fn phase_counts(st: &State) -> (usize, usize) {
    if st.slot_live.is_empty() {
        return (0, 0);
    }
    let decoding = st.slot_live.values().filter(|v| v.prefill_ms.is_some()).count();
    (decoding, st.slot_live.len() - decoding)
}

fn status_line(st: &State, cfg: &Config, width: usize) -> Vec<String> {
    let l = &st.live;
    let mut out = vec![if !l.ok {
        format!("{DIM} ● waiting for server on {}…{RESET}", cfg.url)
    } else {
        let (decoding, prefilling) = phase_counts(st);
        if decoding + prefilling > 0 {
            let mut s = if decoding > 0 {
                format!("{GREEN} ● {RESET}{BOLD}decoding ×{decoding}{RESET}")
            } else {
                format!("{YELLOW} ● {RESET}{BOLD}prefilling ×{prefilling}{RESET}")
            };
            if decoding > 0 && prefilling > 0 {
                s += &format!("{DIM} · {YELLOW}prefilling ×{prefilling}{RESET}");
            }
            if let Some(t) = live_gen_tps(l) {
                s += &format!("{DIM}  ·  {GREEN}{t:.1} decode tok/s{RESET}");
            }
            if let Some(t) = live_prompt_tps(l) {
                s += &format!("{DIM}  ·  {YELLOW}{t:.1} prefill tok/s{RESET}");
            }
            if l.waiting > 0 { s += &format!("{DIM}  ·  {} waiting{RESET}", l.waiting); }
            s += &format!("{DIM}   {} of {} busy · {}{RESET}", l.active, l.max_slots.max(1), l.model);
            s
        } else if l.active > 0 {
            // Log parsing has no live slots yet: report the aggregate only.
            let mut s = format!("{GREEN} ● {RESET}{BOLD}busy ×{}{RESET}", l.active);
            if let Some(t) = live_gen_tps(l) {
                s += &format!("{DIM}  ·  {GREEN}{t:.1} decode tok/s{RESET}");
            }
            if let Some(t) = live_prompt_tps(l) {
                s += &format!("{DIM}  ·  {YELLOW}{t:.1} prefill tok/s{RESET}");
            }
            if l.waiting > 0 { s += &format!("{DIM}  ·  {} waiting{RESET}", l.waiting); }
            s += &format!("{DIM}   {} of {} busy · {}{RESET}", l.active, l.max_slots.max(1), l.model);
            s
        } else if l.waiting > 0 {
            let mut s = format!("{YELLOW} ● {RESET}{BOLD}prefill queue ×{}{RESET}", l.waiting);
            if let Some(t) = live_prompt_tps(l) {
                s += &format!("{DIM}  ·  {YELLOW}{t:.1} prefill tok/s{RESET}");
            }
            s += &format!("{DIM}   waiting for a free slot · {}{RESET}", l.model);
            s
        } else {
            format!("{GREY} ● {RESET}{BOLD}idle{RESET}{DIM}   {} slots free · {}{RESET}",
                l.max_slots.max(1), l.model)
        }
    }];
    if !st.vision_state.is_empty() {
        out.push(format!("{DIM}vision: {}{RESET}", st.vision_state));
    }
    // Truncate both lines to the terminal width: an over-long model name
    // used to wrap into the row_count; if it did, the vision line below
    // would slide down and get overwritten on the next repaint.
    out.iter_mut().for_each(|l| *l = trunc(l, width));
    out
}

fn footer(st: &State) -> String {
    let mut f = format!("{} log lines", st.line_count);
    if let Some(t) = st.last_line {
        f += &format!("  ·  last {}s ago", t.elapsed().as_secs());
    }
    if st.ended { f += "  ·  log stream ended"; }
    else if st.line_count == 0 { f += "  ·  waiting for logs…"; }
    f += &format!("  ·  live metrics {} · server: {} · ctrl+c to quit",
        if st.live.ok { "on" } else { "off" }, st.child);
    format!("{DIM}{f}{RESET}")
}

pub fn render(st: &Arc<Mutex<State>>, cfg: &Config, width: usize, height: usize) -> Vec<String> {
    let width = width.max(40);
    let st = st.lock().unwrap();
    let mut out = status_line(&st, &cfg, width);
    out.push(String::new());
    let top_len = out.len();
    let hw = hardware(&st, width);
    let hw_len = hw.len();
    out.extend(hw);
    let sp = speeds(&st, width);
    let sp_len = sp.len();
    out.extend(sp);
    // Slots gets whatever is left above a minimal log panel + footer.
    let slots_budget = height.saturating_sub(top_len + hw_len + sp_len + 1 + 3);
    let sl = slots(&st, width, slots_budget);
    let sl_len = sl.len();
    out.extend(sl);
    let log_budget = height.saturating_sub(top_len + hw_len + sp_len + sl_len + 1);
    if log_budget >= 3 {
        let log_n = log_budget.saturating_sub(2).min(cfg.log_lines);
        let inner: Vec<String> = if log_n == 0 || st.lines.is_empty() {
            vec![format!("{DIM}waiting for logs…{RESET}")]
        } else {
            st.lines.iter().rev().take(log_n).collect::<Vec<_>>().into_iter().rev()
                .map(|l| if l.is_empty() { " ".to_string() } else { l.clone() }).collect()
        };
        out.extend(panel("Glimmer log", inner, width));
    }
    out.push(footer(&st));
    // Always fill the terminal: the repaint loop clears every row it emits,
    // so a short frame must not leave stale rows from the previous one.
    while out.len() < height {
        out.push(String::new());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trunc_line_caps_visible_width_and_keeps_escapes() {
        let s = "\x1b[1m● decoding\x1b[0m   2m0.0 tok/s · very long model name";
        let t = trunc_line(s, 12);
        assert_eq!(visible_len(&t), 12, "got {t:?}");
        assert!(t.contains("\x1b[1m"), "bold prefix preserved: {t:?}");
        assert!(t.contains("\x1b[0m"), "reset preserved: {t:?}");
    }

    #[test]
    fn trunc_line_leaves_short_lines_alone() {
        assert_eq!(trunc_line("vision: ok", 40), "vision: ok");
    }
}
