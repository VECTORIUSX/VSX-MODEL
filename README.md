# VSX-MODEL

A from-scratch C++ transformer language model engine for 64-bit Windows.

**Zero external dependencies.** The GEMM kernels, tokenizer, forward pass, backpropagation, optimizer, and checkpoint format are all hand-written on the C++ standard library. No BLAS, no PyTorch, no llama.cpp, no GGUF.

## Status

| Component | State |
|---|---|
| Project scaffold + test harness | done |
| Flat tensor helpers + scalar matmul oracle | done |
| AVX2 cache-blocked GEMM kernel | done |
| Byte-level BPE tokenizer | done |
| Transformer forward, KV-cache generation, FP16 checkpoints | done |
| Manual backprop + AdamW trainer | done |
| Gradient verification (float32 sweep + double oracle) | done |
| JSON parser / serializer | planned |
| HTTP inference server | planned |
| CLI (`train` / `tokenize` / `gen` / `serve`) | planned |
| GUI chat window | planned |

`src/main.cpp` is still a scaffold that prints a banner, so there is no usable CLI yet. The engine is currently reachable only through the test suite.

## Build

Requires [Visual Studio 2022](https://visualstudio.microsoft.com/) with the "Desktop development with C++" workload (MSVC x64). Nothing else.

```bat
build.bat
```

Produces `vsx.exe` and `vsx_tests.exe`. The script finds Visual Studio via `vswhere` and compiles with `/O2 /std:c++17 /arch:AVX2`.

## Tests

```bat
vsx_tests.exe
```

Roughly 111k assertions. Set `VSX_DEEP_GRAD=1` to additionally run the double-precision gradient oracle (slower, ~4176 parameters re-checked in double):

```bat
set VSX_DEEP_GRAD=1
vsx_tests.exe
```

## Architecture

Default config: 256-dim, 6 layers, 8 heads, 512-token context (`src/config.h`).

- **Pre-norm blocks.** Each layer is `x = x + attn(norm(x))` then `x = x + ffn(norm(x))`, with a final RMSNorm before the head.
- **Attention.** Causal multi-head self-attention (not grouped-query), scaled by `1/sqrt(head_dim)`, softmax over positions `0..pos`.
- **RoPE.** Applied per head to the first `hd_/2` frequency pairs of each head's slice, base 10000. The backward pass applies the exact adjoint, also per head.
- **FFN.** SwiGLU: `w2 @ (w1 @ b) * silu(w3 @ b)`, two `D x D` up-projections.
- **Tied embeddings.** `wte` is both the input embedding table and the output projection head; the forward builds a transposed mirror (`wteT_`) for the head.
- **Loss.** Mean cross-entropy over the `T-1` next-token targets. The backward pass scales `dlogits` by `1/(T-1)` to match.
- **Storage.** All activations are retained for training (`A`, `B`, `Q`, `K`, `V`, `O`, `z1`, `z3`, `h`, `z2` per layer).
- **Checkpoints.** FP16 weights with a validated header (`models/vsx.wts`).

## Training

`Dataset::build` slices a token stream into fixed-length sequences and shuffles. `Trainer::run` accumulates gradients over a batch of 8, then applies:

- AdamW (bias-corrected, decoupled weight decay)
- Peak LR reached after a 10% linear warmup, then cosine decay to zero
- Global gradient-norm clipping at 1.0, applied before the optimizer step
- Checkpoint every `ckpt_every` steps

A 150-step run on a patterned corpus takes the loss from 3.31 to 0.036.

## Gradient correctness

The backward pass was wrong in three separate ways when first written, and the original test suite reported 0 failures throughout. All three are fixed:

1. **Four transposed input gradients.** `dh`, `db`, `dO`, and `da` were computed as `w^T @ x` instead of `w @ x`. Weight gradients were correct, but every input gradient was wrong, which cascaded through all layers. This produced errors up to 1478x.
2. **RoPE applied to one head only.** `rope_row` transforms just the first `head_dim` elements of a row, so heads 1..H-1 were never rotated in the forward. In the backward, `rope_row_back` left those elements at their value-initialized zero, silently wiping the Q/K gradient for three of four heads. Fixed in the forward, the backward, and the generation path.
3. **FFN norm backward read the wrong activation.** `forward_seq` adds the FFN output into `Xa[l+1]` *after* the norm runs, so the norm consumed `Xa[l+1] - z2[l]`. The backward reconstructed its statistics from the post-residual value instead.

The reason the suite stayed green is that `logits_` is float32. Perturbing one weight by `h = 1e-3` changes the true loss by ~1e-8, well under the rounding of a float holding ~3.4. **Finite differences on this model have a noise floor of roughly 2e-4**, so the test as originally written — 10 sampled parameters at 25% tolerance — was reading rounding noise.

Two independent checks now guard this:

- **Float32 sweep** (every build): central differences over all 4176 parameters. Passes only if each agrees within 10% relative plus a 5e-4 absolute allowance. Catches the transposition class; verified by reverting a fix and confirming failure.
- **Double oracle** (`VSX_DEEP_GRAD=1`): an independent double-precision reference forward, with differences at `h = 1e-6`. Went from 504 of 600 parameters failing to 0 of 1064 as the fixes landed.

**Known limit:** defects confined to the attention Q/K projection gradients cannot be caught by either method. Those gradients are ~1e-5 while the float32 forward's own error on them is ~1.6e-5, so signal and noise are the same size. Verifying them would require the forward itself to run in double. The FFN-residual class is likewise real but numerically small (~1% on the affected norm weights).

## Project layout

```
src/
  config.h       dimensions, paths, utf8 console setup
  tensor.h       flat row-major tensor + scalar matmul oracle
  gemm.h         AVX2 8x8 cache-blocked GEMM kernel + scalar fallback
  tokenizer.h    byte-level BPE
  tokenizer.cpp
  model.h        transformer, generation, checkpoint I/O
  model.cpp      forward, backward, gen_token
  trainer.h      Dataset + AdamW trainer
  trainer.cpp
  main.cpp       scaffold
tests/
  run_tests.cpp  test suite
  main.cpp       test runner
  test_util.hpp  CHECK / CHECK_NEAR harness
  oracle.hpp     double-precision gradient oracle (VSX_DEEP_GRAD=1)
build.bat        MSVC build script (auto-detects VS via vswhere)
.github/workflows/
  build.yml      CI: build + tests on push/PR to main
  release.yml    build + GitHub Release with generated notes on v* tags
```

## CI / Releases

Pushing to `main` runs a build and the test suite on GitHub Actions (windows-latest, MSVC).

To cut a release with auto-generated notes:

```bash
git tag v0.1.0
git push origin v0.1.0
```

Or run the `release` workflow manually from the Actions tab with a version number. It builds, tests, and attaches `vsx.exe` / `vsx_tests.exe` to a GitHub Release.

## License

[MIT](LICENSE) (c) 2026 VECTORIUSX
