# Fork notes — TUI + Engram L1 graft

## Branches

- **`stable`** (`d2fca00`) — pre-engram state. TUI + upstream v0.3.1 merge. This
  is the fallback.
- **`feature/ngram-adapter`** — stable + all Engram work. Current tip `768eab3`.
- Repo: `peternguyen69/glimmer-forge-ngram` (both branches pushed,
  SHAs verified). Upstream is still `ApatheticMioz/glimmer-forge`; no PR yet.

## TUI (`tui/src/main.rs`, crate `glimmer-tui`)

Passive dashboard: spawns `glimmer-forge.exe serve` (unless `--no-run`/`--stdin`),
polls `/health` + `/metrics`, parses the per-request completion line, polls
`nvidia-smi`. Bare std, no dependencies.

**Its own flags**

| Flag | Default | Effect |
|---|---|---|
| `--exe` | `glimmer-forge.exe` | Server binary to spawn |
| `--port` | `8080` | Metrics/log port (server itself defaults to `18020` — pass `--port 18020` to match) |
| `--url` | — | Override server base URL |
| `--no-run` | off | Server already running; metrics only |
| `--stdin` | off | Read server logs from a pipe |
| `--gpu` | — | GPU index for `nvidia-smi` |
| `--min-decode` | 16 | Min decode batch shown as active |
| `--min-prefill` | 32 | Min prefill batch shown as active |
| `--log-lines` | 8 | Log tail lines at the bottom |
| `--model` / `--draft` / `--mmproj` | — | Forwarded to the server |
| `--max-ctx` / `--max-slots` / `--max-batch` | — | Forwarded to the server |

**Forwarding rules**: top-level flags — `--model --draft --mmproj --max-ctx
--max-slots --max-batch --lora --lora-scaled --lora-scale --adapter
--engram-tables --engram-graft-alpha` — are inserted **before** `serve`;
serve-only `--host`/`--draft-slots` pass through; everything after `--` is
extra serve args. `--lora-scaled` needs `path:scale` form.

**Serve flags** (`glimmer-forge serve`): `--host` (`127.0.0.1`), `--port`
(`18020`), `--alias` (`muse-glimmer-1.5-30b-int4`), `--no-draft`, `--no-vision`,
`--mmproj-vram-swap`, `--draft-slots` (8), `--mixed-batch`.

**Fixed along the way**: Ctrl-C / terminal restore, character leaks on exit,
the TUI clearing while the model kept running, `--lora-scaled` being rejected,
and the profile 1 vs 3 misdetection.

## Engram L1 graft (nxtlvltech Muse-Glimmer-1.5-Engram-L1-Graft-V3)

Residual-stream additive hook before block 1's attention: `h += alpha * gamma *
clamp(sigmoid(<norm_h, norm_k>/√d + b) − tau, 0) * v`, where `e` (6144-d) is
gathered from the DeepSeek-V4.1 Layer-1 table by a rolling hash over the last
4 donor tokens.

**Flags** (all top-level, before the subcommand)

| Flag | Default | Notes |
|---|---|---|
| `--adapter` | — | Graft file, e.g. `muse_engram_l1_graft_v3.safetensors` (156 MiB) |
| `--engram-tables` | — | Dir with `engram-L1.json` + donor `tokenizer.json` + Layer-1 shard |
| `--engram-graft-alpha` | `1.0` | Scales the graft; `0` disables the kernel call |

Rules: `--engram-tables` is required with `--adapter`; **Profile 1 (Q4TC) only**
— MixedIq bails. The header is validated first: a model shard (e.g.
`model-00047-of-00048.safetensors`) is rejected instantly instead of being
read whole into RAM.

**Memory model**: the table stays on the **SSD** — header-only open, 264-byte
rows fetched on demand via offset reads, host LRU capped at 32768 rows
(~805 MiB RAM). Fixed GPU cost only: `w_val` + `w_key` ≈ **164 MiB** + a
`max_batch × 6144 × 4` staging buffer. Nothing scales with context, so
dropping `--max-ctx` won't save you if the base model already fills the card.

**Kernel**: `cuda/kernels/engram.cu` (`glimmer_engram_graft`), called at
`il == 1` from `enqueue_q4tc_layers`. Windows/CUDA fixes applied: non-const
residual pointer, `cudaFuncAttributeMaxDynamicSharedMemorySize` (CUDA 12+
spelling), `seek_read` byte-count loop on Windows.
