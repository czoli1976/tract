<!-- claude-projects-attribution: {"github_login":"czoli1976"} -->
_Requested by **Ckristian** · [project thread](https://claude.ai/code/project/chan_01SRn4BQzCan5w9jUDosbR6v?thread=cmsg_01SRn4BQzCan5w9jUDosbR6v8jXgSmxoR4H7U6cWC1eC1L)_

The f32 depthwise convolution walks every plane zone by zone through the generic path. On x86 with AVX, this adds a whole-plane kernel for contiguous NCHW planes with unit dilation and stride 1 or 2. It keeps the generic per-point sum order, so outputs stay byte-identical.

## What changes
- `linalg/src/x86_64/depthwise.rs`: `DepthwisePlane` geometry plus `depthwise_plane_f32`, with tests against a scalar reference.
- `core/src/ops/cnn/conv/depth_wise.rs`: f32 evaluation takes the plane kernel when `x86_plane_geometry` accepts the shapes and strides. Otherwise it uses the existing path.
- Opt-out knob `TRACT_DISABLE_DEPTHWISE_PLANE` (default `false`).

## Existing behaviour
Dispatch only: matching f32 depthwise convs on x86 with AVX switch to the new kernel, with identical bytes. Everything else is unchanged.

## Validation
- Rebased on `main` at ed9d081; `TRACT_DISABLE_DEPTHWISE_PLANE` is declared `global`, since it is read at eval.
- The numbers below were measured on the same change at 542a7be (fork), before the rebase; fresh numbers on ed9d081, including MNN and NCNN, will follow in a comment.
- `cargo fmt --all` and `cargo clippy` are clean for the touched files; the remaining clippy warnings are pre-existing on `main`.
- Targeted unit tests pass.
- Byte-identical outputs to stock on all 30 cases.
- New linalg depthwise tests pass.
- Detectors **+3.6%**, recognizers **+2.3%** vs `main`.

**Benchmark setup.** Single-thread FP32 on an Intel Xeon (Sapphire Rapids) VM with the ISA capped to AVX2+FMA, pinned to one core. The bench covers 30 PP-OCRv6 cases: Tiny/Small/Medium detectors at 320 and 576, and recognizers at 128/320/1024, strip and page inputs. Each lane is interleaved with this branch's base (`main`) and with stock tract (A/A). Gains are the median paired per-block gain vs stock, minus `main`'s own gain (`main` ≈ stock: +0.4% det, −0.1% rec). The host has 1–17% CPU steal and A/A spreads of 2–15% per case, so single cases are noisy; treat the aggregate as indicative to about ±2%.

## Backends
x86_64 CPU only. Other CPU architectures keep the generic path; no GPU backend involved.

This is one of seven independent PRs, all against `main`, splitting x86 single-thread FP32 work on PP-OCRv6. Together, the six exact ones are about ×1.2–1.4 on detectors and ×1.02–1.12 on recognizers vs stock on this host.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01YJ48jttT4uuQiQoUAGJhBu

🍍
