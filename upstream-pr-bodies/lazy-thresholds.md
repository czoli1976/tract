<!-- claude-projects-attribution: {"github_login":"czoli1976"} -->
_Requested by **Ckristian** · [project thread](https://claude.ai/code/project/chan_01SRn4BQzCan5w9jUDosbR6v?thread=cmsg_01SRn4BQzCan5w9jUDosbR6v8jXgSmxoR4H7U6cWC1eC1L)_

Convolutions with 2 to 5 taps materialise the whole eager im2col matrix. On x86_64, matmuls pack their A operand up front until it fills a core's L2 share. Both thresholds are too high on this class of CPU, and both choices produce the same packed values for the same kernel, so lowering them is exact.

## What changes
- `DEFAULT_LAZY_IM2COL_MIN_KERNEL`: 6 → 2 on x86_64; other targets keep 6. It is still overridable with `TRACT_LAZY_IM2COL_MIN_KERNEL`.
- `default_lazy_pack_min_bytes()` on x86_64: one eighth of the per-core L2 share instead of the whole share. Other targets are unchanged, and it is still overridable with `TRACT_LAZY_PACK_MIN_BYTES`.

## Existing behaviour
Behaviour change in dispatch defaults:
- On x86_64, 2–5-tap convolutions now use lazy im2col.
- On x86_64, mid-sized A operands now pack lazily.

The values are the same either way. Other targets are unchanged, since the thresholds were only measured on x86_64.

## Validation
- Rebased on `main` at ed9d081.
- The numbers below were measured on the same change at 542a7be (fork), before the rebase; fresh numbers on ed9d081, including MNN and NCNN, will follow in a comment.
- `cargo fmt --all` and `cargo clippy` are clean for the touched files; the remaining clippy warnings are pre-existing on `main`.
- Targeted unit tests pass.
- Byte-identical outputs to stock on all 30 cases.
- Detectors **+3.0%**, recognizers **+2.9%** vs `main`.

**Benchmark setup.** Single-thread FP32 on an Intel Xeon (Sapphire Rapids) VM with the ISA capped to AVX2+FMA, pinned to one core. The bench covers 30 PP-OCRv6 cases: Tiny/Small/Medium detectors at 320 and 576, and recognizers at 128/320/1024, strip and page inputs. Each lane is interleaved with this branch's base (`main`) and with stock tract (A/A). Gains are the median paired per-block gain vs stock, minus `main`'s own gain (`main` ≈ stock: +0.4% det, −0.1% rec). The host has 1–17% CPU steal and A/A spreads of 2–15% per case, so single cases are noisy; treat the aggregate as indicative to about ±2%.

## Backends
x86_64 CPU only. Other CPU targets and GPU backends are unaffected.

This is one of seven independent PRs, all against `main`, splitting x86 single-thread FP32 work on PP-OCRv6. Together, the six exact ones are about ×1.2–1.4 on detectors and ×1.02–1.12 on recognizers vs stock on this host.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01YJ48jttT4uuQiQoUAGJhBu

🍍
