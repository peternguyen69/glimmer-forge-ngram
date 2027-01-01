# Muse Glimmer 1.5 Q4_K on a single RTX 3090 - 1M context, TUI dashboard, DeepSeek Engram graft

Fork of [ApatheticMioz/glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge) - merged forward from upstream; this README only adds what's ours.

## What we added

- **`glimmer-tui`** - passive dashboard (spawn + `/metrics` polling + `nvidia-smi`).
- **Engram L1 graft** - nxtlvltech V3 adapter hooked in before block 1's attention. Ported from the b-line implementation: [`nxtlvlyt/b-line`](https://github.com/nxtlvlyt/b-line), adapter files from [`nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3`](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3).

## Model options

Two base model sets fit this build; everything else in the launch
command stays the same, only `--model` / `--draft` / `--mmproj` change.

| Set | `--model` | `--draft` | `--mmproj` | Source |
|---|---|---|---|---|
| Meta INT4 (default) | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) |
| Unsloth UD-Q4_K_XL | `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` | `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | `mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) |

The Unsloth set fits this build completely and is our recommended
default. Unsloth's `UD-Q4_K_XL` is converted directly from Meta's INT4
QAT checkpoint, matching the trained weights exactly for **99.90%** of
weights vs. **96.59%** for Meta's own GGUF — about 34x fewer mismatched
weights (28 million vs. ~950 million) at the same 15.7 GB file size
([Unsloth docs](https://unsloth.ai/docs/models/muse-glimmer)). In
theory that translates to a few percent better alignment with the
trained model. Its DFlash-2 drafter is likewise a direct INT4
conversion: **99.92%** exact vs. 77.57% for Meta's, with the vision
projector an exact conversion of Meta's INT4 weights.

## Get the files

| File | Kind | Source |
|---|---|---|
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | file | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) (Meta official, Q4_K) |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | file | Same repo (Meta DFlash-2 drafter) |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | file | Same repo (vision projector) |
| `Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf` | file | [spellbreak/Muse-Glimmer-1.5-30B-uncensored-GGUF](https://huggingface.co/spellbreak/Muse-Glimmer-1.5-30B-uncensored-GGUF) (Spellbreak F16 LoRA) |
| `muse_engram_l1_graft_v3.safetensors` | file | [nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3) |
| **Tables folder** | **folder** | `ds41-engram-l1` - DeepSeek-V4.1 Layer-1 shard folder containing `engram-L1.json`, donor `tokenizer.json`, and the Layer-1 shard (e.g. `engram-L1.safetensors`); layout per [b-line issue #94](https://github.com/nxtlvlyt/b-line/issues/94) |

## Making the Engram tables

The tables folder is built, not downloaded - following the graft repo's own
[Step 0](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3)
(its `make-engram-json.py` does the work). You need only **one** shard of
DeepSeek-V4.1, not the full checkpoint:

```bash
# 1. Download ONLY the Layer-1 shard + donor tokenizer.json (~94.6 GiB)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  model-00047-of-00048.safetensors tokenizer.json \
  --revision 8108c1f477ea07125394e8be834696f6f9b13cfe \
  --local-dir <TABLES>

# 2. Generate engram-L1.json into that folder (from the graft repo; needs `pip install tokenizers`)
python3 make-engram-json.py --tables-dir <TABLES> \
  --adapter <MODELS>\muse_engram_l1_graft_v3.safetensors \
  --out <TABLES>\engram-L1.json
```

**File vs. folder quirk:** every flag in the launch command points at a **file**
(`--model`, `--draft`, `--mmproj`, `--lora-scaled`, `--adapter`) - except
`--engram-tables`, which points at a **folder**. That folder must hold the
shard, `engram-L1.json`, and the donor `tokenizer.json`; the shard is read in
place via offset reads, never copied into memory.

## Build / get the executables

Both binaries land in `target\release\`: `glimmer-forge.exe` (server) and `glimmer-tui.exe` (dashboard). Two ways:

**Portable exe** - download the latest `*.tui.zip` plus `SHA256SUMS.txt` from our [releases](https://github.com/peternguyen69/glimmer-forge-ngram/releases). It bundles `glimmer-forge.exe`, `glimmer-tui.exe`, the CUDA 13.1 runtime DLLs (`cudart64_13.dll`, `cublas64_13.dll`, `cublasLt64_13.dll`), and this README - no CUDA Toolkit install needed on Windows, just an NVIDIA driver.

**From source** - requirements and commands are upstream's: Rust 1.87+, CUDA 12/13, MSVC Build Tools 2022 (Windows) or `GLIMMER_CUDA_ARCH=sm_86` on Linux. On Windows, first enter a DevShell so `nvcc` and the MSVC toolchain are on `PATH` (PowerShell):

```powershell
$vsPath = & "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
Import-Module "$vsPath\Common7\Tools\Microsoft.VisualStudio.DevShell.dll"
Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments "-arch=x64 -host_arch=x64"
```

Then clone *this* fork and run `cargo build --release` once - `tui` is a workspace member, so it produces both executables. (The harmless "profiles for the non root package will be ignored" warning is just about profile settings in the `tui` crate manifest.)

## Launch

```powershell
.\target\release\glimmer-tui.exe --exe .\target\release\glimmer-forge.exe `
  --model  "<MODELS>\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --draft  "<MODELS>\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf" `
  --mmproj "<MODELS>\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf" `
  --lora-scaled "<MODELS>\Muse-Glimmer-1.5-30B-uncensored-lora-F16.gguf:1.0" `
  --max-ctx 1048576 --max-slots 8 --max-batch 1024 `
  --adapter "<MODELS>\muse_engram_l1_graft_v3.safetensors" `
  --engram-tables "<TABLES>" --engram-graft-alpha 1.0 `
  serve --host 127.0.0.1 --port 8080 --draft-slots 8 --kv-ram-mib 8192
```

Replace `<MODELS>` and `<TABLES>` with your own folders. All flags except `--engram-tables` point at **files**; `--engram-tables` points at the **folder** holding the JSON + donor tokenizer + shard. Engram is Profile 1 (Q4TC) only.

For the **Unsloth UD-Q4_K_XL** set (see [Model options](#model-options)), only the three paths change:

```powershell
  --model  "<MODELS>\Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf" `
  --draft  "<MODELS>\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" `
  --mmproj "<MODELS>\mmproj-Muse-Glimmer-1.5-30B-Q4_K_M.gguf" `
```

## License and Attributions

Licensed under the MIT License; see [LICENSE](LICENSE). `src/planner.rs` adapts `HybridDraftPlanner`, `DraftEcho`, and `DRAFT_ODDS_TABLE` from [oscarsantanaarias/Sneo](https://github.com/oscarsantanaarias/Sneo) (MIT). Full attributions for OrtariaCore/Glimmer-3090, fjlmcm/glimmer-apex, lxe/mgx, HiDraft, ashhalliants/ninfer-3090, ggml-org/llama.cpp, and turboderp/exllamav3 are in [NOTICE](NOTICE).

## Thank you

This fork stands on a lot of other people's work - thank you to:

- **[ApatheticMioz / glimmer-forge](https://github.com/ApatheticMioz/glimmer-forge)** - the engine itself, profiles, and CUDA kernels we forked and merged forward.
- **[meta-models](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF)** - the Meta official Q4_K model, DFlash-2 drafter, and mmproj.
- **[Unsloth](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)** - the UD-Q4_K_XL main model and its DFlash-2 drafter, converted directly from Meta's INT4 QAT checkpoint.
- **[Spellbreak](https://huggingface.co/spellbreak/Muse-Glimmer-1.5-30B-uncensored-GGUF)** - the F16 uncensored LoRA.
- **[nxtlvltech](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-Engram-L1-Graft-V3)** - the Engram L1 graft V3 adapter this port is built around.
- **[nxtlvlyt / b-line](https://github.com/nxtlvlyt/b-line)** - the reference implementation the graft was ported from.
- **DeepSeek** - for V4.1, whose Layer-1 engram tables make the graft possible.
- And everyone upstream whose work is credited in [NOTICE](NOTICE): OrtariaCore, fjlmcm, lxe, ashhalliants, ggml-org, turboderp, and oscarsantanaarias.
