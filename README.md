# VSX-MODEL

A from-scratch C++ transformer language model engine and system agent for 64-bit Windows.

**Zero external dependencies.** The model, the training loop, the tokenizer, the networking, and the agent runtime are all hand-written — SIMD GEMM kernels, manual backpropagation, byte-level BPE, an HTTP server, and a system agent are all built directly on the C++ standard library.

## Highlights

- **Transformer inference** — causal decoder with RMSNorm, RoPE, GQA attention, SwiGLU FFN, ~256-dim / 6-layer config.
- **Training from scratch** — manual backprop + AdamW (no autograd library), flat-tensor design for cache efficiency.
- **Hand-rolled AVX2 GEMM** — 8x8 FMA register-blocked kernel with k-blocking and a scalar tail fallback; multithreaded over rows.
- **Byte-level BPE tokenizer** — trains on any directory of text files, target vocab ~12k.
- **JSON + HTTP server** — serve the model over a REST API.
- **System agent** — agentic loop with tool calling via XML-intercepted responses, runs shell tools on your machine.

## Build

Requires [Visual Studio 2022](https://visualstudio.microsoft.com/) with the "Desktop development with C++" workload (MSVC x64). No other dependencies.

```bat
build.bat
```

This produces two binaries:

- `vsx.exe` — the engine CLI
- `vsx_tests.exe` — the test suite

> `build.bat` locates Visual Studio automatically via `vswhere`. It builds with `/O2 /std:c++17 /arch:AVX2`.

Run the tests:

```bat
vsx_tests.exe
```

## Current status

The project is under active development. Implemented so far:

- [x] Project scaffold + test harness
- [x] Flat tensor helpers + scalar matmul correctness oracle
- [x] AVX2 cache-blocked GEMM kernel (vs scalar oracle)
- [ ] Byte-level BPE tokenizer
- [ ] Transformer forward pass, generation, checkpointing
- [ ] Manual backprop + AdamW trainer
- [ ] Agent shell + XML tool interceptor
- [ ] JSON + HTTP server
- [ ] Full CLI wiring + `train_dir` command
- [ ] Sample corpus + end-to-end demo

## Planned CLI

```
vsx train  <data_dir>     train the model from scratch on a directory of text
vsx tokenize <text>       encode/decode text through the BPE tokenizer
vsx gen    <prompt>       generate text from the current checkpoint
vsx serve  [port]         start the HTTP inference server
vsx agent                 start the system agent shell
```

## Project layout

```
src/
  config.h       model dimensions, paths, utf8 console setup
  tensor.h       flat row-major tensor + scalar matmul oracle
  gemm.h         AVX2 8x8 cache-blocked GEMM kernel + scalar fallback
  main.cpp       CLI entry point
tests/
  run_tests.cpp  test suite (CHECK / CHECK_NEAR harness)
  main.cpp       test runner main
build.bat        MSVC build script (auto-detects VS via vswhere)
.github/workflows/
  build.yml      CI: build + run tests (push/PR)
  release.yml    build + create tag & GitHub Release on v* tags
```

## CI / Releases

Pushing to `main` or `feat/vsx-engine` triggers a CI build and test run on GitHub Actions (windows-latest, MSVC).

To cut a release:

```bash
git tag v0.1.0
git push origin v0.1.0
```

Or run the `release` workflow manually from the Actions tab with a version number — it creates the tag and attaches `vsx.exe` / `vsx_tests.exe` to a GitHub Release.

## License

[MIT](LICENSE) © 2026 VECTORIUSX
