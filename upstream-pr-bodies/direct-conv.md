<!-- claude-projects-attribution: {"github_login":"czoli1976"} -->
_Requested by **Ckristian** · [project thread](https://claude.ai/code/project/chan_01SRn4BQzCan5w9jUDosbR6v?thread=cmsg_01SRn4BQzCan5w9jUDosbR6v8jXgSmxoR4H7U6cWC1eC1L)_

Single-threaded f32 convolutions headed for lazy im2col pay the panel gather on every run. That gather dominates the small-channel stem and early layers of convolutional detectors. This adds a direct AVX2/FMA kernel that accumulates in the same FMA order as the packed matmul, so outputs are bit-identical.

## What changes
- `linalg/src/x86_64/direct_conv.rs`: `DirectConv`. It reads a zero-padded copy of the input, split into stride phases, and computes 6 output channels × 16 points per tile with one FMA chain from zero over (ci, ky, kx), then adds the bias.
  - Test: `matches_fma_chain_bit_for_bit`, covering stride 1/2, asymmetric pads, ±0, inf and NaN, with and without bias.
- `core/src/ops/cnn/conv/direct_avx2.rs`: the `DirectConvAvx2` op and `try_wire`, hooked into Conv codegen in the lazy-im2col branch.
  - Taken only for: single-thread executor, AVX2+FMA, f32, group 1, OIHW constant weights and bias, NCHW batch 1 or CHW, 2D kernels of ≥2 taps, dilation 1, and stride 1 (or stride 2 with up to `TRACT_DIRECT_CONV_STRIDED_MAX_CHANNELS` = 64 input channels).
- Opt-out knob `TRACT_DISABLE_DIRECT_CONV` (default `false`).
- The new unsafe is in the linalg kernel; the core op calls it after checking the ISA.

## Existing behaviour
Dispatch only: matching single-thread convs on AVX2 machines switch from lazy im2col to the direct kernel, with identical bytes. Multi-threaded executors and all other targets are unchanged.

## Validation
- Rebased on `main` at ed9d081: both knobs are `prepare` knobs, and the guard now uses `Conv::quantized` and also requires `out_dt` and `compute_dt` to be f32.
- The numbers below were measured on the same change at 542a7be (fork), before the rebase; fresh numbers on ed9d081, including MNN and NCNN, will follow in a comment.
- `cargo fmt --all` and `cargo clippy` are clean for the touched files; the remaining clippy warnings are pre-existing on `main`.
- Targeted unit tests pass.
- Byte-identical outputs to stock on all 30 cases.
- Detectors: **+6.1%** vs `main`.
- Recognizers: neutral. Run 1: −1.2%. 8-round re-run: +1.4% median, −0.3% mean.

**Benchmark setup.** Single-thread FP32 on an Intel Xeon (Sapphire Rapids) VM with the ISA capped to AVX2+FMA, pinned to one core. The bench covers 30 PP-OCRv6 cases: Tiny/Small/Medium detectors at 320 and 576, and recognizers at 128/320/1024, strip and page inputs. Each lane is interleaved with this branch's base (`main`) and with stock tract (A/A). Gains are the median paired per-block gain vs stock, minus `main`'s own gain (`main` ≈ stock: +0.4% det, −0.1% rec). The host has 1–17% CPU steal and A/A spreads of 2–15% per case, so single cases are noisy; treat the aggregate as indicative to about ±2%.

## Backends
x86_64 CPU only.

This is one of seven independent PRs, all against `main`, splitting x86 single-thread FP32 work on PP-OCRv6. Together, the six exact ones are about ×1.2–1.4 on detectors and ×1.02–1.12 on recognizers vs stock on this host.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01YJ48jttT4uuQiQoUAGJhBu

🍍
