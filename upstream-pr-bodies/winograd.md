<!-- claude-projects-attribution: {"github_login":"czoli1976"} -->
_Requested by **Ckristian** · [project thread](https://claude.ai/code/project/chan_01SRn4BQzCan5w9jUDosbR6v?thread=cmsg_01SRn4BQzCan5w9jUDosbR6v8jXgSmxoR4H7U6cWC1eC1L)_

tract has no Winograd path for f32 convolutions on x86. This adds one behind an opt-in knob (`TRACT_ENABLE_WINOGRAD`, default off), because it changes rounding. Per the precision rules, that is acceptable only when the user asks for it.

## What changes
- `linalg/src/x86_64/winograd.rs`: F(9−r, r) over 8×8 tiles for square kernels r = 2..7, with AVX2+FMA transforms and tests against a direct reference.
- `core/src/ops/cnn/conv/winograd.rs`: the op and `try_wire`, hooked into Conv codegen after the BF16 branch.
  - Taken only when the knob is set, plus: single-thread executor, AVX2+FMA, f32, group 1, OIHW constant weights and bias, NCHW batch 1 or CHW, stride and dilation 1, same padding, and channel counts that are multiples of 8 and ≥16.

## Existing behaviour
None by default (knob off). With the knob on, matching convs are not byte-identical to the default path. They agree within f32 rounding, and the cross-engine tolerance check passes.

## Validation
- Rebased on `main` at ed9d081: `TRACT_ENABLE_WINOGRAD` is a `prepare` knob, and the guard now uses `Conv::quantized` and also requires `out_dt` and `compute_dt` to be f32.
- The numbers below were measured on the same change at 542a7be (fork), before the rebase; fresh numbers on ed9d081, including MNN and NCNN, will follow in a comment.
- `cargo fmt --all` and `cargo clippy` are clean for the touched files; the remaining clippy warnings are pre-existing on `main`.
- Targeted unit tests pass.
- Default path untouched: knob off is the same code as `main`.
- With `TRACT_ENABLE_WINOGRAD=1`: detectors **+10.0%** vs `main` (largest on Medium detectors), recognizers +2.9%.
- Linalg Winograd tests pass.

**Benchmark setup.** Single-thread FP32 on an Intel Xeon (Sapphire Rapids) VM with the ISA capped to AVX2+FMA, pinned to one core. The bench covers 30 PP-OCRv6 cases: Tiny/Small/Medium detectors at 320 and 576, and recognizers at 128/320/1024, strip and page inputs. Each lane is interleaved with this branch's base (`main`) and with stock tract (A/A). Gains are the median paired per-block gain vs stock, minus `main`'s own gain (`main` ≈ stock: +0.4% det, −0.1% rec). The host has 1–17% CPU steal and A/A spreads of 2–15% per case, so single cases are noisy; treat the aggregate as indicative to about ±2%.

## Backends
x86_64 CPU only.

This is one of seven independent PRs, all against `main`, splitting x86 single-thread FP32 work on PP-OCRv6. Together, the six exact ones are about ×1.2–1.4 on detectors and ×1.02–1.12 on recognizers vs stock on this host.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01YJ48jttT4uuQiQoUAGJhBu

🍍
