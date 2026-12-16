<!-- claude-projects-attribution: {"github_login":"czoli1976"} -->
_Requested by **Ckristian** · [project thread](https://claude.ai/code/project/chan_01SRn4BQzCan5w9jUDosbR6v?thread=cmsg_01SRn4BQzCan5w9jUDosbR6v8jXgSmxoR4H7U6cWC1eC1L)_

Large activation buffers are allocated fresh on every run, so each run pays page faults on memory the allocator has just returned to the system. This adds an opt-in, bounded cache of freed large blobs, keyed by layout, that later allocations of the same layout draw from. It is off by default.

## What changes
- When `TRACT_BLOB_CACHE_BYTES` is set (default `0`: off, nothing kept, as on `main`), dropped `Blob`s of 256 KiB or more go into a process-wide FIFO cache capped at that many bytes.
- `Blob::for_layout` reuses a cached block of the exact same layout before calling `alloc`.
- Blobs under 256 KiB are untouched.

## Existing behaviour
None by default. With the knob set, up to that many bytes of freed buffers stay resident after their tensors drop. Values are unchanged (the buffers are uninitialised either way).

## Validation
- Rebased on `main` at ed9d081; `declare_knob!` now names the knob's reach, so `TRACT_BLOB_CACHE_BYTES` is declared `global` (read at allocation).
- The numbers below were measured on the same change at 542a7be (fork), before the rebase; fresh numbers on ed9d081, including MNN and NCNN, will follow in a comment.
- `cargo fmt --all` and `cargo clippy` are clean for the touched files; the remaining clippy warnings are pre-existing on `main`.
- Targeted unit tests pass.
- Byte-identical outputs to stock on all 30 cases.
- With the cache enabled at 256 MiB: detectors **+7.5%** vs `main` (geomean of per-case medians: +9.4%).
- Recognizers: neutral to slightly negative. Run 1: −2.5% median. 8-round re-run: +0.2% median, −2.1% mean. Recognizer activations are smaller, so the cache rarely hits, and the lock and lookup are not free. Worth a look before merging if recognizer latency matters most.

**Benchmark setup.** Single-thread FP32 on an Intel Xeon (Sapphire Rapids) VM with the ISA capped to AVX2+FMA, pinned to one core. The bench covers 30 PP-OCRv6 cases: Tiny/Small/Medium detectors at 320 and 576, and recognizers at 128/320/1024, strip and page inputs. Each lane is interleaved with this branch's base (`main`) and with stock tract (A/A). Gains are the median paired per-block gain vs stock, minus `main`'s own gain (`main` ≈ stock: +0.4% det, −0.1% rec). The host has 1–17% CPU steal and A/A spreads of 2–15% per case, so single cases are noisy; treat the aggregate as indicative to about ±2%.

## Backends
CPU only, all architectures (`tract-data`). No GPU backend involved.

This is one of seven independent PRs, all against `main`, splitting x86 single-thread FP32 work on PP-OCRv6. Together, the six exact ones are about ×1.2–1.4 on detectors and ×1.02–1.12 on recognizers vs stock on this host.

🤖 Generated with [Claude Code](https://claude.com/claude-code)

https://claude.ai/code/session_01YJ48jttT4uuQiQoUAGJhBu

🍍
