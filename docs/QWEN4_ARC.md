# Qwen4-35B-A3B on this Arc B570

The initial route is text inference with Unsloth `UD-Q4_K_XL`. It uses upstream
Strata's `q4_lite` geometry in the Linux `engine/sycl` build. The separate
`engine/src/q4lite/sycl/port` program is for `.strata` weights. The Qwen4 server,
chat template and engine are based on Niko1221/Strata v0.2.29 commit
`3f72fa282604d2405e00a73c928c5076bc0c0df0` (MIT; no XeStrata source). The
Flash-Next engine, server config and model are independent. The unmodified tag
failed to compile this SYCL shape: the SYCL override of `qsa_decode_attn.hpp`
does not expose `kWindowMaxT` to the shared `kv_stream.hpp`. The committed
build patch adds the direct `window_limits.hpp` include. It changes no math or
window limit; keep this result distinct from a vanilla upstream build.

The two original GGUF shards go under
`~/.local/share/strata-sycl/models/qwen4-35b-a3b/UD-Q4_K_XL`. They are from
`unsloth/Qwen4-35B-A3B-GGUF` at `252c8a4e6592fd0e6e9a603f0230eb55eddcbe5c`.
The second is the PLE table and must remain in place. Preparation creates a
40-layer trunk with upstream's byte-preserving row splits and no embedded
MTP layer. The pack retains the native expert types and uses the upstream
BF16 compatibility conversion for designated dense tensors. Allow disk space
for both source shards plus a trunk and a pack.

Once the two shards are in place, run `tools/sycl/qwen4_arc.sh build` and
`tools/sycl/qwen4_arc.sh prepare` once, then launch with
`tools/sycl/qwen4_arc.sh serve`. The
launcher uses an isolated upstream worktree and external build directory and
shares the Flash-Next measurement lock. Native diagnostics go to stderr.
The launcher does not run upstream's stale-engine cleanup across installs.
The smoke plan uses one B570, 2,048 context slots, 512-row prefill chunks,
1,024 MiB VRAM reserve, and one text request with thinking enabled to the local
OpenAI API at port 18084. MTP and DFlash2 are disabled. Run the repository's
`tools/sycl/qwen4_arc_smoke.py` under a bounded timeout and log size, with
`STRATA_TRACE=1` for startup and request-stage diagnostics. Check the Qwen4
shape, placement, output, process shutdown and Xe logs. Port Qwen4 DFlash2
separately: the Flash-Next drafter and its target tap are incompatible.
No throughput, 32K, 262144-token capacity, picture, or drafter qualification
follows from this smoke test.

## Initial results (2026-12-08 JST)

- AOT `bmg-g21` build with the committed header patch, compiler oneAPI 2026.2,
  kernel `7.0.0-38-generic`, Level Zero GPU `26.35.39758.17`. Native SHA-256:
  `7b1a656f571a96b414f10039c7256d81cc92025195a6f3e5447bff3468b430d9`.
  The three upstream Qwen4 dialect, render and kind suites passed all 64 host
  tests. The build recipe and header patch are in `96469a39b`.
- Verified both pinned source shards. Upstream preparation produced a
  40-layer trunk with 1,021 tensors and 320 byte-exact row splits. The dense
  pack is 809,652,736 bytes; expert payloads are read from the native GGUF
  layout, and the IQ4_NL PLE table is read separately from shard 2.
- First smoke, fork revision `15fca839b6a3209918efb72fc94839991be00cfc`:
  `/health` reported the Qwen4 family and the full configured 2,048 tokens.
  One greedy request on the native B570 process read 39 tokens (zero cached),
  generated 15 (12 reasoning), returned `42` with `finish_reason=stop`, and
  shut down normally. DRM fdinfo showed 8,287,668 KiB of resident VRAM during
  loading. The Arc handle closed and no Xe hang, fault, reset or devcoredump
  appeared in the kernel log during the run. The first run's upstream server
  discarded native stderr.
- The diagnostic smoke at `5bc8c6f93ee139626d646da5bc8a7dc135ec50db`
  regenerated preparation output with identical hashes and used the same
  executable, request, and startup arguments. It reproduced the same token
  counts, reasoning, final answer and normal shutdown with no new Xe fault.
  The trace confirmed the B570, 2,462 cached expert pairs in 4.79 GiB VRAM,
  19.92 GiB host expert arena, and 1,173 MiB reported VRAM free at readiness.
  With this startup policy CPU workers compute nonresident experts in decode.
  The short prompt used verify windows, not the dedicated chunk path.
  The only bandwidth samples are startup probes: 6.1 GB/s host to device
  and 11,844 PLE direct-I/O rows/s (about 49 MB/s at 4 KiB per read).
  These figures do not establish a long-input bottleneck or throughput.
- Retain the current build and model artifacts for this distinct Qwen4 route.
  The Flash-Next build is still used for its existing route. Review Qwen4
  build and prepared-artifact retention when a replacement has passed the
  same gates. Next model checks: numerical/task fixtures and repeated 32K+
  and agent-session runs, then physical 262144-token fill and RESTORE.
  Before the first chunk-path run, audit upstream's own copy queue and its
  dependencies: the Flash-Next same-queue environment switch is not read by
  this source path. Compare PLE `direct` and `mmap` under bounded loads before
  selecting a long-input I/O policy. Check launch-time VRAM admission again
  when raising the context. The pinned launcher currently exposes 2,048.
