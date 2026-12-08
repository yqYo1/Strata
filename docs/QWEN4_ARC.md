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

Use `tools/sycl/qwen4_arc.sh build`, `tools/sycl/qwen4_arc.sh prepare`, then
`tools/sycl/qwen4_arc.sh serve`. Build and prepare are one-time steps. The
launcher uses an isolated upstream worktree and external build directory and
shares the Flash-Next measurement lock. Native diagnostics go to stderr.
The launcher does not run upstream's stale-engine cleanup across installs.
The smoke plan uses one B570,
2,048 context slots, 512-row prefill chunks, 1,024 MiB VRAM reserve, text with
thinking enabled, no MTP or DFlash2, and
one request to the local OpenAI API at port 18084. Validate the Qwen4 shape,
model placement, output, process shutdown and Xe logs. Port Qwen4 DFlash2
separately: the Flash-Next drafter and its target tap are incompatible.
No throughput, 32K, 262144-token capacity, picture, or drafter qualification
follows from the first smoke test.
