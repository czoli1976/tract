<!-- claude-projects-attribution: {"github_login":"czoli1976"} -->
_Requested by **Ckristian** · [project thread](https://claude.ai/code/project/chan_01SRn4BQzCan5w9jUDosbR6v?thread=cmsg_01SRn4BQzCan5w9jUDosbR6v8jXgSmxoR4H7U6cWC1eC1L)_

The fma 16x6 and 8x8 f32 matmul kernels store (and add_unicast) their C tile one lane at a time through the strided path, even when C rows are contiguous, which is the common case for convolutions. This adds a vector fast path when the row stride is one f32.

## What changes
- `fma_mmm_f32_16x6.S.j2` and `fma_mmm_f32_8x8.S.j2`: `store` and `add_unicast` check `row stride == 4` and use full-width `vmovups`/`vaddps` per column. Otherwise they fall through to the existing strided code.

## Existing behaviour
None for results: same values, same order (stores and adds per element are unchanged).

## Validation
- Rebased on `main` at ed9d081 with no changes.
- The numbers below were measured on the same change at 542a7be (fork), before the rebase; fresh numbers on ed9d081, including MNN and NCNN, will follow in a comment.
- `cargo fmt --all` and `cargo clippy` are clean for the touched files; the remaining clippy warnings are pre-existing on `main`.
- Targeted unit tests pass.
- Byte-identical outputs to stock on all 30 cases.
- `cargo test -p tract-linalg x86_64`: 2830 tests pass.
- Detectors: **+4.2%** vs `main`. Recognizers: neutral (+0.1%).

**Benchmark setup.** Single-thread FP32 on an Intel Xeon (Sapphire Rapids) VM with the ISA capped to AVX2+FMA, pinned to one core. The bench covers 30 PP-OCRv6 cases: Tiny/Small/Medium detectors at 320 and 576, and recognizers at 128/320/1024, strip and page inputs. Each lane is interleaved with this branch's base (`main`) and with stock tract (A/A). Gains are the median paired per-block gain vs stock, minus `main`'s own gain (`main` ≈ stock: +0.4% det, −0.1% rec). The host has 1–17% CPU steal and A/A spreads of 2–15% per case, so single cases are noisy; treat the aggregate as indicative to about ±2%.

## Backends
x86_64 CPU (fma kernels) only.

This is one of seven independent PRs, all against `main`, splitting x86 single-thread FP32 work on PP-OCRv6. Together, the six exact ones are about ×1.2–1.4 on detectors and ×1.02–1.12 on recognizers vs stock on this host.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01YJ48jttT4uuQiQoUAGJhBu

🍍
