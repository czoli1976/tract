<!-- claude-projects-attribution: {"github_login":"czoli1976"} -->
_Requested by **Ckristian** · [project thread](https://claude.ai/code/project/chan_01SRn4BQzCan5w9jUDosbR6v?thread=cmsg_01SRn4BQzCan5w9jUDosbR6v8jXgSmxoR4H7U6cWC1eC1L)_

The 2x2 stride-1 f32 maxpool runs its AVX intrinsics in a function not compiled with AVX enabled, so they don't inline. Its border pass also tests every output point of interior rows only to skip it. This moves the AVX row into a `#[target_feature(enable = "avx")]` function and makes interior rows iterate their border columns only.

## What changes
- `maxpool_2x2_s1_row_avx`: the existing 8-wide loop, now in a target-feature function. It is called only after `is_x86_feature_detected!("avx")`, as before.
- Border walk: `(0..x0).chain(x1..ow)` for interior rows, guarded by `x1 > x0`.
- No new unsafe operations: the existing intrinsic block moved into its own function.

## Existing behaviour
None for results (max is order-independent and the same comparisons are made).

## Validation
- Rebased on `main` at ed9d081 with no changes.
- The numbers below were measured on the same change at 542a7be (fork), before the rebase; fresh numbers on ed9d081, including MNN and NCNN, will follow in a comment.
- `cargo fmt --all` and `cargo clippy` are clean for the touched files; the remaining clippy warnings are pre-existing on `main`.
- Targeted unit tests pass.
- Byte-identical outputs to stock on all 30 cases.
- Detectors: **+2.0%** vs `main` (small, close to noise; the op is a small share of runtime). Recognizers: neutral.

**Benchmark setup.** Single-thread FP32 on an Intel Xeon (Sapphire Rapids) VM with the ISA capped to AVX2+FMA, pinned to one core. The bench covers 30 PP-OCRv6 cases: Tiny/Small/Medium detectors at 320 and 576, and recognizers at 128/320/1024, strip and page inputs. Each lane is interleaved with this branch's base (`main`) and with stock tract (A/A). Gains are the median paired per-block gain vs stock, minus `main`'s own gain (`main` ≈ stock: +0.4% det, −0.1% rec). The host has 1–17% CPU steal and A/A spreads of 2–15% per case, so single cases are noisy; treat the aggregate as indicative to about ±2%.

## Backends
CPU only; the AVX path is x86_64.

This is one of seven independent PRs, all against `main`, splitting x86 single-thread FP32 work on PP-OCRv6. Together, the six exact ones are about ×1.2–1.4 on detectors and ×1.02–1.12 on recognizers vs stock on this host.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01YJ48jttT4uuQiQoUAGJhBu

🍍
