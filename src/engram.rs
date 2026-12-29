//! Layer-1 sparse Engram graft (nxtlvltech Muse-Glimmer-1.5-Engram-L1-Graft-V3).
//!
//! A residual-stream additive hook before block 1's attention:
//!   h += alpha * gamma * clamp(sigmoid(<norm_h(h), norm_k(k)> / sqrt(d) + b_g) - tau, 0) * v
//! where `e` (6144-d) is gathered from the DeepSeek-V4.1 Layer-1 table by a
//! rolling hash over the last 4 donor tokens, keyed off the last <=256 bytes
//! of decoded text, and `v`/`k` are 6656x6144 projections of RMSNorm(e).
//!
//! Host side: `observe` runs from `stage_inputs_async` (tokens + meta), one
//! bridge per SWA slot. `prep` gathers rows into a staging buffer; the
//! kernel (`glimmer_engram_graft`) runs from `enqueue_q4tc_layers` at il == 1.
//! Profile 1 (Q4TC) only — the caller bails on MixedIq.

use crate::cuda::{DevBuf, PinnedBuf};
use crate::ffi::TokenMeta;
use crate::tokenizer::Tokenizer;
use anyhow::{bail, Context, Result};
use rustc_hash::FxHashMap;
use safetensors::SafeTensors;
use std::collections::VecDeque;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer as HfTokenizer;

/// Offset read on both platforms (the Python reader uses `os.pread`).
fn read_at_exact(file: &File, buf: &mut [u8], offset: u64) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0;
        while done < buf.len() {
            let n = file.seek_read(&mut buf[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short read in engram row",
                ));
            }
            done += n;
        }
        return Ok(());
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        return file.read_exact_at(buf, offset);
    }
}

pub const D_HIDDEN: usize = 6656;
pub const D_ENGRAM: usize = 6144;
pub const N_ROWS_PER_POS: usize = 24;
const MAX_BRIDGES: usize = 64;

fn e4_lut() -> [f32; 256] {
    let mut out = [0f32; 256];
    for i in 0..256u32 {
        let (s, e, m) = ((i >> 7) & 1, (i >> 3) & 0xF, i & 7);
        let d = if e == 15 && m == 7 {
            0.0
        } else if e == 0 {
            m as f64 * f64::from_bits(0x3d800000) * f64::from_bits(1) // 2^-9
        } else {
            (1.0 + m as f64 / 8.0) * (2f64).powi(e as i32 - 7)
        };
        out[i as usize] = if s != 0 { -(d as f32) } else { d as f32 };
    }
    out
}

fn e8_lut() -> [f32; 256] {
    let mut out = [0f32; 256];
    for i in 0..256u32 {
        out[i as usize] = if i == 255 { 0.0 } else { (2f64).powi(i as i32 - 127) as f32 };
    }
    out
}

/// Causal UTF-8 bridge: holds back incomplete sequences, keeps the last
/// <=256 bytes of complete text, returns the window (or None).
struct Bridge {
    win: Vec<u8>,
    pend: Vec<u8>,
}

impl Bridge {
    fn new() -> Self {
        Self { win: Vec::new(), pend: Vec::new() }
    }
    fn reset(&mut self) {
        self.win.clear();
        self.pend.clear();
    }
    fn exp_len(lead: u8) -> usize {
        if lead <= 0x7F {
            1
        } else if (0xC2..=0xDF).contains(&lead) {
            2
        } else if (0xE0..=0xEF).contains(&lead) {
            3
        } else if (0xF0..=0xF4).contains(&lead) {
            4
        } else {
            0
        }
    }
    fn valid_cont(pend: &[u8], b: u8) -> bool {
        if !(0x80..=0xBF).contains(&b) {
            return false;
        }
        if pend.len() == 1 {
            let lead = pend[0];
            if lead == 0xE0 && b < 0xA0 || lead == 0xED && b > 0x9F || lead == 0xF0 && b < 0x90
                || lead == 0xF4 && b > 0x8F
            {
                return false;
            }
        }
        true
    }
    fn step(&mut self, bytes: &[u8]) -> Option<String> {
        for &b in bytes {
            if self.pend.is_empty() {
                let n = Self::exp_len(b);
                if n == 1 {
                    self.win.push(b);
                } else if n > 1 {
                    self.pend.push(b);
                } else {
                    self.win.clear();
                }
            } else if Self::valid_cont(&self.pend, b) {
                self.pend.push(b);
                if self.pend.len() == Self::exp_len(self.pend[0]) {
                    self.win.extend_from_slice(&self.pend);
                    self.pend.clear();
                }
            } else {
                self.pend.clear();
                self.win.clear();
                let n = Self::exp_len(b);
                if n == 1 {
                    self.win.push(b);
                } else if n > 1 {
                    self.pend.push(b);
                }
            }
        }
        if self.win.len() > 256 {
            let mut cut = self.win.len() - 256;
            while cut < self.win.len() && (self.win[cut] & 0xC0) == 0x80 {
                cut += 1;
            }
            self.win.drain(..cut);
        }
        if !self.pend.is_empty() || self.win.is_empty() {
            return None;
        }
        std::str::from_utf8(&self.win).ok().map(str::to_string)
    }
}

struct CacheInner {
    // Raw table rows: 256 B weight + 8 B scale, dequantized on use. Caching
    // bytes (not f32) makes the same RAM hold ~4x as many rows (b-line does
    // the same; its RowCache is GiB-budgeted on 264 B rows).
    map: FxHashMap<u32, Box<[u8; 264]>>,
    order: VecDeque<u32>,
}

pub(crate) struct TableReader {
    file: File,
    w_off: u64,
    s_off: u64,
    e4: [f32; 256],
    e8: [f32; 256],
    // Behind its own lock so a prefetch helper thread can read rows while the
    // main thread enqueues layers. The lock is only held around map ops, never
    // across a disk read (see `row`).
    cache: Mutex<CacheInner>,
    cap: usize,
}

fn cache_cap() -> usize {
    std::env::var("GLIMMER_ENGRAM_CACHE_ROWS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(4_194_304) // ~1.1 GiB of 264 B rows
}

impl TableReader {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let mut hlen = [0u8; 8];
        std::io::Read::read_exact(&mut file, &mut hlen)?;
        let hlen = u64::from_le_bytes(hlen) as usize;
        let mut hdr = vec![0u8; hlen];
        std::io::Read::read_exact(&mut file, &mut hdr)?;
        let hdr: serde_json::Value = serde_json::from_slice(&hdr)?;
        let base = 8 + hlen as u64;
        let off = |name: &str| -> Result<u64> {
            hdr.get(name)
                .and_then(|v| v.get("data_offsets"))
                .and_then(|o| o.as_array())
                .and_then(|a| a.first())
                .and_then(|v| v.as_u64())
                .map(|o| base + o)
                .ok_or_else(|| anyhow::anyhow!("missing tensor {name} in {path:?}"))
        };
        Ok(Self {
            file,
            w_off: off("layers.1.engram.embed.weight")?,
            s_off: off("layers.1.engram.embed.scale")?,
            e4: e4_lut(),
            e8: e8_lut(),
            cache: Mutex::new(CacheInner { map: FxHashMap::default(), order: VecDeque::new() }),
            cap: cache_cap(),
        })
    }

    /// Fetch one raw row (256 B weight + 8 B scale). Lock is held only for
    /// map lookup/insert; the disk reads happen unlocked so concurrent
    /// gathers don't serialize on I/O (a duplicate miss just reads twice).
    fn row_bytes(&self, id: u32) -> Result<[u8; 264]> {
        {
            let mut c = self.cache.lock().unwrap();
            if let Some(v) = c.map.get(&id).cloned() {
                // FIFO eviction only: touching `order` here is an O(cap) scan
                // per hit and serializes every parallel fill thread on the
                // lock. At ~1 GiB the working set mostly stays resident.
                return Ok(*v);
            }
        }
        let mut buf = [0u8; 264];
        read_at_exact(&self.file, &mut buf[..256], self.w_off + id as u64 * 256)
            .context("engram row weight read")?;
        read_at_exact(&self.file, &mut buf[256..], self.s_off + id as u64 * 8)
            .context("engram row scale read")?;
        let mut c = self.cache.lock().unwrap();
        if c.map.len() >= self.cap {
            if let Some(old) = c.order.pop_front() {
                c.map.remove(&old);
            }
        }
        c.map.insert(id, Box::new(buf));
        c.order.push_back(id);
        Ok(buf)
    }
}

/// Gather rows for every observed position into the pinned staging buffer.
/// Positions are independent (disjoint pin slots), so the work is split
/// across a scoped thread pool — disk reads overlap instead of serializing
/// through one thread. Runs on a helper thread from `take_prefetch`; the
/// main thread only waits for it at layer 1 (`engram_prefetch_join`).
pub fn fill_rows(reader: &TableReader, pending: &[Option<[u32; N_ROWS_PER_POS]>], base: *mut f32) -> Result<()> {
    let work = |base_addr: usize, start: usize, chunk: &[Option<[u32; N_ROWS_PER_POS]>]| -> Result<()> {
        let base = base_addr as *mut f32;
        for (k, entry) in chunk.iter().enumerate() {
            let row = unsafe { base.add((start + k) * D_ENGRAM) };
            let Some(hids) = entry else {
                unsafe { std::ptr::write_bytes(row, 0, D_ENGRAM) };
                continue;
            };
            for (h, &id) in hids.iter().enumerate() {
                let buf = reader.row_bytes(id)?;
                let dst = unsafe { row.add(h * 256) };
                for (c, (chunk, &scale)) in buf[..256].chunks_exact(32).zip(buf[256..].iter()).enumerate() {
                    let sc = reader.e8[scale as usize];
                    for (j, &b) in chunk.iter().enumerate() {
                        unsafe { *dst.add(c * 32 + j) = reader.e4[b as usize] * sc; }
                    }
                }
            }
        }
        Ok(())
    };
    if pending.len() < 32 {
        return work(base as usize, 0, pending);
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 8))
        .unwrap_or(4);
    let chunk_len = pending.len().div_ceil(threads);
    let base_addr = base as usize;
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for (start, chunk) in pending.chunks(chunk_len).enumerate() {
            let start = start * chunk_len;
            handles.push(s.spawn(move || work(base_addr, start, chunk)));
        }
        let mut first_err: Option<anyhow::Error> = None;
        for h in handles {
            if let Err(_e) = h.join() {
                first_err.get_or_insert_with(|| anyhow::anyhow!("engram fill thread panicked"));
            }
        }
        first_err.map_or(Ok(()), Err)
    })
}

pub struct EngramGraft {
    alpha: f32,
    tau: f32,
    gamma: f32,
    norm_e: DevBuf,
    norm_h: DevBuf,
    norm_k: DevBuf,
    w_val: DevBuf,
    w_key: DevBuf,
    gate_bias: f32,
    reader: Arc<TableReader>,
    primes: Vec<i64>,
    offsets: Vec<i64>,
    mult: [u64; 4],
    pad: i64,
    token_map: Vec<i64>,
    donor: HfTokenizer,
    id_to_bytes: Vec<Vec<u8>>,
    bos_id: u32,
    bridges: Vec<Bridge>,
    last_pos: Vec<Option<i32>>,
    pending: Vec<Option<[u32; N_ROWS_PER_POS]>>,
    pending_m: usize,
    last_prep_m: usize,
}

fn read_f32_tensor(st: &SafeTensors, name: &str) -> Result<Vec<f32>> {
    let view = st.tensor(name).map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
    if view.dtype() != safetensors::Dtype::F32 {
        bail!("{name} expected F32, got {:?}", view.dtype());
    }
    Ok(bytemuck::cast_slice::<u8, f32>(view.data()).to_vec())
}

fn read_bf16_bytes(st: &SafeTensors, name: &str) -> Result<Vec<u8>> {
    let view = st.tensor(name).map_err(|e| anyhow::anyhow!("{name}: {e}"))?;
    if view.dtype() != safetensors::Dtype::BF16 {
        bail!("{name} expected BF16, got {:?}", view.dtype());
    }
    if view.shape() != [D_HIDDEN, D_ENGRAM] {
        bail!("{name} expected [{D_HIDDEN}, {D_ENGRAM}], got {:?}", view.shape());
    }
    Ok(view.data().to_vec())
}

impl EngramGraft {
    pub fn load(
        adapter: &Path,
        tables_dir: &Path,
        alpha: f32,
        recipient: &Tokenizer,
    ) -> Result<Self> {
        // Header-first guard: never fs::read a multi-GB file (e.g. a model
        // shard mistaken for the graft) into RAM before checking it is the
        // graft adapter at all.
        {
            let mut f = std::fs::File::open(adapter)
                .with_context(|| format!("engram: open adapter {}", adapter.display()))?;
            let mut hlen = [0u8; 8];
            std::io::Read::read_exact(&mut f, &mut hlen)
                .context("engram: read adapter header length")?;
            let hlen = u64::from_le_bytes(hlen) as usize;
            let mut hdr = vec![0u8; hlen];
            std::io::Read::read_exact(&mut f, &mut hdr)
                .context("engram: read adapter header")?;
            let hdr: serde_json::Value = serde_json::from_slice(&hdr)
                .context("engram: parse adapter header JSON")?;
            const REQUIRED: [&str; 7] = [
                "layer1.engram_graft.norm_e.weight",
                "layer1.engram_graft.norm_h.weight",
                "layer1.engram_graft.norm_k.weight",
                "layer1.engram_graft.gate_bias",
                "layer1.engram_graft.gamma",
                "layer1.engram_graft.w_val.weight",
                "layer1.engram_graft.w_key.weight",
            ];
            let missing: Vec<&str> = REQUIRED
                .into_iter()
                .filter(|k| !hdr.as_object().is_some_and(|o| o.contains_key(*k)))
                .collect();
            if !missing.is_empty() {
                bail!(
                    "--adapter {} is not a Muse-Glimmer Engram L1 graft (missing {}); \
                     expected muse_engram_l1_graft_v3.safetensors, not a model shard",
                    adapter.display(),
                    missing.join(", ")
                );
            }
        }
        let bytes = std::fs::read(adapter).with_context(|| format!("engram: read adapter {}", adapter.display()))?;
        let st = SafeTensors::deserialize(&bytes).context("engram: parse adapter safetensors")?;
        let norm_e = read_f32_tensor(&st, "layer1.engram_graft.norm_e.weight")?;
        let norm_h = read_f32_tensor(&st, "layer1.engram_graft.norm_h.weight")?;
        let norm_k = read_f32_tensor(&st, "layer1.engram_graft.norm_k.weight")?;
        let gate_bias = read_f32_tensor(&st, "layer1.engram_graft.gate_bias")?[0];
        let gamma = read_f32_tensor(&st, "layer1.engram_graft.gamma")?[0];
        let mut f = std::fs::File::open(adapter).with_context(|| format!("engram: reopen adapter {}", adapter.display()))?;
        let mut hlen = [0u8; 8];
        std::io::Read::read_exact(&mut f, &mut hlen).context("engram: read adapter header length")?;
        let mut hdr = vec![0u8; u64::from_le_bytes(hlen) as usize];
        std::io::Read::read_exact(&mut f, &mut hdr).context("engram: read adapter header")?;
        let tau: f32 = serde_json::from_slice::<serde_json::Value>(&hdr)
            .ok()
            .and_then(|v| v.get("__metadata__").cloned())
            .and_then(|m| m.get("calibrated_tau").cloned())
            .and_then(|v| v.as_str().and_then(|s| s.parse().ok()))
            .unwrap_or(0.4);
        debug_assert_eq!(norm_e.len(), D_ENGRAM);
        debug_assert_eq!(norm_h.len(), D_HIDDEN);
        debug_assert_eq!(norm_k.len(), D_HIDDEN);

        let upload = |bytes: &[u8]| -> Result<DevBuf> {
            let mut pin = PinnedBuf::alloc(bytes.len()).context("engram: cudaMallocHost staging")?;
            pin.copy_from_bytes(bytes)?;
            let dev = DevBuf::alloc(bytes.len()).context("engram: cudaMalloc projection")?;
            dev.copy_from_pinned_async(&pin, bytes.len(), std::ptr::null_mut())?;
            Ok(dev)
        };
        let w_val = upload(&read_bf16_bytes(&st, "layer1.engram_graft.w_val.weight")?).context("engram: upload w_val")?;
        let w_key = upload(&read_bf16_bytes(&st, "layer1.engram_graft.w_key.weight")?).context("engram: upload w_key")?;
        let norm_e_dev = DevBuf::from_slice(&norm_e).context("engram: upload norm_e")?;
        let norm_h_dev = DevBuf::from_slice(&norm_h).context("engram: upload norm_h")?;
        let norm_k_dev = DevBuf::from_slice(&norm_k).context("engram: upload norm_k")?;

        let cfg_path = [tables_dir.join("engram-L1.json"), tables_dir.join("engram.json")]
            .into_iter()
            .find(|p| p.exists())
            .ok_or_else(|| anyhow::anyhow!("engram-L1.json / engram.json not found in {tables_dir:?}"))?;
        let cfg: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&cfg_path).with_context(|| format!("engram: read manifest {}", cfg_path.display()))?).context("engram: parse manifest JSON")?;
        let primes: Vec<i64> = cfg["primes"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("engram manifest: missing primes"))?
            .iter()
            .take(24)
            .filter_map(|v| v.as_i64())
            .collect();
        if primes.len() != 24 {
            bail!("engram manifest: expected 24 primes");
        }
        let mut offsets = Vec::with_capacity(24);
        let mut run = 0i64;
        for &p in &primes {
            offsets.push(run);
            run += p;
        }
        let mults: Vec<u64> = cfg["multipliers"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("engram manifest: missing multipliers"))?
            .iter()
            .take(4)
            .filter_map(|v| v.as_u64())
            .collect();
        if mults.len() != 4 {
            bail!("engram manifest: expected 4 multipliers");
        }
        let mut mult = [0u64; 4];
        mult.copy_from_slice(&mults);
        let token_map: Vec<i64> = cfg["token_map"]
            .as_array()
            .ok_or_else(|| anyhow::anyhow!("engram manifest: missing token_map"))?
            .iter()
            .filter_map(|v| v.as_i64())
            .collect();
        let pad = cfg["pad_id"].as_i64().ok_or_else(|| anyhow::anyhow!("engram manifest: missing pad_id"))?;

        let donor = HfTokenizer::from_file(tables_dir.join("tokenizer.json"))
            .map_err(|e| anyhow::anyhow!("donor tokenizer.json: {e}"))?;

        let mut st_path: Option<PathBuf> = None;
        for cand in [
            tables_dir.join("engram-tables/engram-L1.safetensors"),
            tables_dir.join("engram-layers.1/engram-L1.safetensors"),
            tables_dir.join("engram-L1.safetensors"),
            tables_dir.join("engram-table.safetensors"),
            tables_dir.join("model-00047-of-00048.safetensors"),
        ] {
            if cand.exists() {
                st_path = Some(cand);
                break;
            }
        }
        if st_path.is_none() {
            if let Some(tip) = cfg["tables_in_place"]["1"]["path"].as_str() {
                let p = PathBuf::from(tip);
                if p.exists() {
                    st_path = Some(p);
                }
            }
        }
        let st_path = st_path.ok_or_else(|| anyhow::anyhow!("Layer-1 Engram safetensors not found under {tables_dir:?}"))?;
        let reader = TableReader::open(&st_path).with_context(|| format!("engram: open table {}", st_path.display()))?;

        Ok(Self {
            alpha,
            tau,
            gamma,
            norm_e: norm_e_dev,
            norm_h: norm_h_dev,
            norm_k: norm_k_dev,
            w_val,
            w_key,
            gate_bias,
            reader: Arc::new(reader),
            primes,
            offsets,
            mult,
            pad,
            token_map,
            donor,
            id_to_bytes: recipient.id_to_bytes.clone(),
            bos_id: recipient.bos_id,
            bridges: (0..MAX_BRIDGES).map(|_| Bridge::new()).collect(),
            last_pos: vec![None; MAX_BRIDGES],
            pending: Vec::new(),
            pending_m: 0,
            last_prep_m: 0,
        })
    }

    fn hash_window(&self, text: &str) -> Option<[u32; N_ROWS_PER_POS]> {
        let enc = self.donor.encode(text, false).ok()?;
        let ids = enc.get_ids();
        if ids.is_empty() {
            return None;
        }
        let comp: Vec<i64> = ids
            .iter()
            .map(|&t| {
                if (t as usize) < self.token_map.len() {
                    self.token_map[t as usize]
                } else {
                    -1
                }
            })
            .collect();
        let pos = comp.len() - 1;
        let mut tok = [self.pad; 4];
        let mut blocked = false;
        for s in 0..4 {
            let (src, past) = if pos >= s {
                (comp[pos - s], false)
            } else {
                (comp[0], true)
            };
            blocked = blocked || past || src == -1;
            tok[s] = if blocked { self.pad } else { src };
        }
        let mask: u64 = u64::MAX;
        let mut rolling = (tok[0] as u64).wrapping_mul(self.mult[0]) & mask;
        let mut out = [0u32; N_ROWS_PER_POS];
        for i in 1..4 {
            rolling ^= (tok[i] as u64).wrapping_mul(self.mult[i]) & mask;
            let sr = rolling as i64; // top bit set => negative, matching Python
            for h in 0..8 {
                let idx = (i - 1) * 8 + h;
                out[idx] = (((sr % self.primes[idx]) + self.primes[idx]) % self.primes[idx] + self.offsets[idx]) as u32;
            }
        }
        Some(out)
    }

    /// Feed one forward's token batch (in position order) and record the
    /// hash inputs for every position. Called from `stage_inputs_async`.
    pub fn observe(&mut self, tokens: &[i32], meta: &[TokenMeta]) {
        self.pending = vec![None; tokens.len()];
        self.pending_m = tokens.len();
        for (idx, (&tok, m)) in tokens.iter().zip(meta.iter()).enumerate() {
            let slot = m.swa_slot as usize;
            if slot >= MAX_BRIDGES || tok < 0 {
                continue;
            }
            if m.pos == 0 || self.last_pos[slot].map_or(true, |p| m.pos < p) {
                self.bridges[slot].reset();
            }
            self.last_pos[slot] = Some(m.pos);
            if tok as u32 == self.bos_id {
                continue;
            }
            let Some(bytes) = self.id_to_bytes.get(tok as usize) else {
                continue;
            };
            if let Some(window) = self.bridges[slot].step(bytes) {
                self.pending[idx] = self.hash_window(&window);
            }
        }
    }

    /// Snapshot the pending hash ids (computed by `observe`) plus a handle to
    /// the row table, for a helper thread to gather rows while the main
    /// thread enqueues layers. Records `last_prep_m` here (what `apply`
    /// checks) so the worker only has to fill the pinned buffer.
    pub fn take_prefetch(&mut self) -> (Arc<TableReader>, Vec<Option<[u32; N_ROWS_PER_POS]>>) {
        self.last_prep_m = self.pending_m;
        (self.reader.clone(), std::mem::take(&mut self.pending))
    }

    pub fn apply(
        &self,
        residual: *mut std::ffi::c_void,
        stream: *mut std::ffi::c_void,
        m: usize,
        e_dev: &DevBuf,
    ) {
        if self.alpha == 0.0 || self.last_prep_m != m || m == 0 {
            return;
        }
        unsafe {
            crate::ffi::glimmer_engram_graft(
                residual,
                e_dev.ptr,
                self.w_val.ptr,
                self.w_key.ptr,
                self.norm_e.ptr,
                self.norm_h.ptr,
                self.norm_k.ptr,
                self.gate_bias,
                self.gamma,
                self.tau,
                (D_HIDDEN as f32).sqrt().recip(),
                self.alpha,
                m as i32,
                stream,
            );
        }
    }
}
