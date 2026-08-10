# vsx.exe — Local From-Scratch Model Engine & System Agent

**Date:** 2026-08-10
**Status:** Approved (design locked after hardware benchmarking)

## 1. Overview & Goals

Build a single standalone 64-bit Windows executable, `vsx.exe`, containing a
from-scratch neural language model (tokenizer, transformer, training loop) plus
a system-agent shell (terminal REPL, file read/write, command execution) and an
embedded OpenAI-compatible HTTP API server. Zero external runtime dependencies
(no .NET, Python, or third-party DLLs). The model is fully trained by the user
from their own text corpus — no outside weights, no baked-in censorship, no
refusal logic anywhere in the stack.

The binary is modular in source but produces ONE `vsx.exe`.

## 2. Hardware Profile (benchmarked 2026-08-10)

Measured on the target machine (AMD PRO A8-9600, Windows 10 Pro 64-bit):

| Property | Value |
|---|---|
| CPU | AMD PRO A8-9600 (Bristol Ridge/Excavator), 4 cores / 4 threads, ~3.1 GHz |
| Cache | 2 MB L2 total (~512 KB/core), NO L3 |
| RAM | 8 GB (7.4 GB usable; ~1.1 GB free at bench time) |
| GPU | AMD Radeon R7 Graphics (iGPU, 6 GCN CUs, shares system RAM) |
| Disk | 2x SATA HDD (500 GB + 160 GB), no SSD |
| AVX2 + FMA | CONFIRMED working (256-bit FMA executes correctly) |
| AVX-512 | Not available |

### Benchmark results (native AVX2 micro-benchmarks)

- Memory bandwidth (read+write stream): **~5.5 GB/s** — the hard DRAM ceiling.
- 256-bit AVX2 FMA, 1 accumulator, 512³: 1.7 GFLOPS (1T) / 4.1 (4T) — latency-bound.
- 256-bit AVX2 FMA, 8x8 register block, 512³: 2.3 GFLOPS (1T) / 5.2 (4T) — DRAM-bound.
- Cache-size sweep (8x8 kernel):
  - M=64: **12.29 GFLOPS (1T)** — cache-resident peak
  - M=256: **10.66 (1T) / 15.63 (4T)** — the practical training rate
  - M=512 (2 MiB working set): **2.33 (1T)** — 5x cache cliff
- 128-bit AVX FMA: 0.92 GFLOPS (1T) — slower than 256-bit on this chip.
- 256-bit mul+add (no FMA): 1.49 vs FMA 1.60 — FMA wins.

### Conclusions that shape the engine

1. **DRAM bandwidth (~5.5 GB/s) is the hard floor** for anything streaming
   from system memory. The iGPU shares the same bus and worsens it.
2. **Cache residency is the #1 performance lever.** Working sets must stay
   under ~256 KB/core to hold ~12 GFLOPS. Above ~512 KB per core, throughput
   drops 5x.
3. **AVX2 256-bit FMA with 8x8 register blocking** is the chosen kernel.
4. **FP16/INT8 weight storage** halves/quarters DRAM traffic on memory-bound
   parts — the second biggest lever.
5. **4 threads max**, split over batch/sequence, chunks sized for cache.
6. **GPU is not used** — the R7 iGPU (6 GCN units, shared RAM) would be slower
   than the CPU.

## 3. Module Layout (modular source → single exe)

```
myaimodel/
  src/
    config.h        — model/trainer/server constants (single tuning surface)
    tensor.h        — flat 1D float buffers, offsets, helpers
    gemm.h          — AVX2 8x8 register-blocked + cache-blocked GEMM,
                      FP32 in-cache kernels, FP16/INT8 dequant paths
    tokenizer.h/.cpp — byte-level BPE: train / encode / decode, save/load
    model.h/.cpp    — decoder-only transformer forward + generate
    trainer.h/.cpp  — manual backprop, AdamW, cosine LR, checkpoints
    agent.h/.cpp    — REPL, VSX system prompt, XML tag interceptor, exec
    server.h/.cpp   — Winsock2 HTTP/1.1 server, /v1/chat/completions,
                      minimal hand-rolled JSON
    main.cpp        — CLI dispatch: train / chat / serve
  data/             — user drops .txt corpus files here to train
  models/           — checkpoints (vsx.wts), tokenizer vocab (vsx.vocab)
  build.bat         — MSVC build → vsx.exe
  README.md
```

## 4. Engine Rules (bench-locked)

- **GEMM microkernel:** AVX2 `_mm256_fmadd_ps`, 8x8 tile (8 independent
  accumulators), k-blocked. Fallback scalar path for alignment/odd sizes.
- **Cache blocking:** every GEMM tiled so the streaming working set fits L2
  (KB ≤ 64, JB ≤ 64, i-range ≤ 64 rows per thread chunk). Weight matrices that
  fit cache (256×256 = 256 KB) are pinned and reused.
- **Precision:** FP32 compute, weights stored FP16 on disk and loaded as
  FP32 (with an INT8 dequant path available). Rationale: cut DRAM traffic.
- **Threading:** exactly 4 worker threads, parallel over batch/sequence rows;
  per-thread chunks sized for cache residency. Thread pool reused across calls.
- **Memory:** all buffers are flat 1D `std::vector<float>`, no per-call
  allocation in hot loops; allocator reuse.

## 5. The Model Brain (from scratch)

### Default config (config.h, tunable)
- `dim = 256`, `n_layers = 6`, `n_heads = 8`, `head_dim = 32`
- `max_seq_len = 512`, `vocab_size` set by BPE training (default target 12,288)
- ~10-15M params depending on vocab; FP32 model ≈ 40-60 MB, FP16 ≈ 20-30 MB

### Tokenizer — byte-level BPE
- Train from the user corpus: count byte pairs, merge most frequent until
  vocab target, save vocab (byte→id, merges) to `models/vsx.vocab`.
- Byte-level so any UTF-8 text works; encode/decode symmetric; unknown bytes
  handled via byte fallback.
- Single-threaded (BPE merge is sequential); corpus read once, tokenized once,
  cached in RAM.

### Transformer (decoder-only GPT-style)
- Token embedding; **RoPE** (rotary position embeddings) applied to Q/K — no
  learned position embedding table.
- Per layer: RMSNorm → multi-head self-attention (causal mask, KV cache,
  RoPE applied to Q/K) → RMSNorm → SwiGLU MLP.
- Final RMSNorm + tied-embedding LM head (weights shared with token embedding).
- KV cache sized for `max_seq_len`, reused across turns in chat.

### Inference / sampling
- Streaming token generation, temperature, top-k, top-p, repetition penalty,
  Ctrl+C interrupt. Greedy available.

## 6. Trainer (fully from scratch)

- **Backprop:** hand-written gradients for every layer (embedding, RMSNorm,
  RoPE attention Q/K/V/O, SwiGLU, cross-entropy softmax) — no autodiff lib.
- **Optimizer:** AdamW, cosine LR schedule with warmup, gradient clipping,
  weight decay.
- **Data pipeline:** read all `.txt` in `data/`, tokenize once, chunk into
  `max_seq_len` sequences, shuffle, batch (small batch, e.g. 4-8, to fit RAM).
- **Checkpoints:** custom binary `.wts` format (magic + config + vocab id +
  FP32 weights); FP16 write option. Written to `models/` on a timer and on
  graceful exit (HDD is slow — no per-step writes).
- **Loss:** streaming cross-entropy printed per step with progress.
- **Honest performance expectation:** ~12-16 GFLOPS realized → ~15-20 ms/token
  training for a 15M model → **~4 hours for a 1M-token corpus**. Result is a
  toy-but-real model: learns grammar, style, and coherent short replies.

## 7. Agent Shell (`vsx.exe chat`)

- REPL: reads input, prepends the VSX system prompt, streams model output.
- **XML tag interceptor** on the generated token stream:
  - `<write_file path="...">content</write_file>` → `std::ofstream`, creates
    parent dirs, returns ack into context.
  - `<read_file path="..." />` → reads file, feeds content back into context.
  - `<run_cmd>...</run_cmd>` → `CreateProcessA` via cmd.exe, captures stdout,
    feeds result back into context.
- Rolling session context (truncated to `max_seq_len` budget).
- Full native access — no sandbox, no refusal logic, nothing filtered.

## 8. HTTP Server (`vsx.exe serve`)

- Winsock2 (WSAStartup, `-lws2_32`), nonblocking accept loop + small thread
  pool (4 threads), HTTP/1.1.
- `POST /v1/chat/completions` — OpenAI request schema
  (`model`, `messages`, `temperature`, `max_tokens`, `stream`).
- Minimal hand-rolled JSON parser/writer (no external libs).
- `stream=true` → SSE token chunks; `stream=false` → single JSON completion.
- Bind `127.0.0.1:8080`. IDEs (VS Code Continue, Cursor) point baseURL at
  `http://127.0.0.1:8080/v1`.

## 9. Build & Toolchain

- `build.bat` locates the installed MSVC (VS 2022 Community,
  `vcvars64.bat`) and compiles:
  `cl /O2 /EHsc /std:c++17 /arch:AVX2 src/*.cpp /Fe:vsx.exe ws2_32.lib`
- MinGW equivalent (if installed): the user's specified
  `g++ -O3 -std=c++17 -march=native -ffast-math src/*.cpp -o vsx.exe -lws2_32`.
- Output: single standalone `vsx.exe`, depends only on Windows system DLLs.

## 10. Non-Goals

- No GPU acceleration (proven slower on this hardware).
- No external ML libraries, no JSON library, no HTTP library.
- No AVX-512, no L3-tuned kernels (no L3 present).
- No pre-trained weights shipped.

## 11. Success Criteria

- `build.bat` produces a working `vsx.exe` on this machine.
- `vsx.exe train` trains a small model on the user's corpus and writes
  `models/vsx.wts`.
- `vsx.exe chat` streams coherent replies AND executes
  `<write_file>/<read_file>/<run_cmd>` tags natively.
- `vsx.exe serve` answers OpenAI-format requests on `127.0.0.1:8080`.
- Throughput matches the benchmarked expectations (cache-resident GEMMs,
  4 threads, FP16 weights).
