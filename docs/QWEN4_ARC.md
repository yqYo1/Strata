# Qwen4-35B-A3B on this Arc B570

The routes are text inference with Unsloth `UD-Q4_K_XL` (default) and nokeepai
Unbound `Q4_K_M`. They use upstream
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
`tools/sycl/qwen4_arc.sh serve`. The launcher uses an isolated upstream worktree and external build directory and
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

## Unbound, MTP and Engram

Unbound uses the two files in [nokeepai's Q4_K_M directory](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/cba214e66a68eb0388dd6573ff7f88d23b64d479/Q4_K_M)
at revision `cba214e66a68eb0388dd6573ff7f88d23b64d479`. Place them in
`~/.local/share/strata-sycl/models/qwen4-35b-a3b/Unbound-Q4_K_M`.
Its 14,080,315,584-byte shard 2 is the bundled Q5_0 Engram table; the Unsloth
route continues to read its own IQ4_NL shard 2. The API model ID for Unbound
is `qwen4-35b-a3b-unbound-q4_k_m`.

The original mixed gate/up types were refused by the native packer. In layers
0–9 and 39 the engine needs a shared format for those two projections.
Preparation converts only the 21 affected Q4_K/Q6_K projections to Q8_0,
checks every weight against its original GGUF dequantization (relative L2
at most 1% for each tensor), and leaves the already-Q8_0 projection and all
down tensors unchanged. The supplied GGUF, Engram and MTP files are not
modified. Task quality is a separate check from the conversion error.

```sh
tools/sycl/qwen4_arc.sh prepare --model unbound --mtp
tools/sycl/qwen4_arc.sh serve --model unbound --mtp --engram ram
```

Omit `--model unbound` to select Unsloth. Omit `--mtp` to run without
speculative decoding. Preparing with `--mtp` uses the embedded layer of
the selected GGUF and stores a separate, verified draft runtime. It uses
the native routed expert types, the model's own head and a three-token
verification window. Neither model needs a separate draft download.

Use `--engram ram` to map, prefault and lock the table in RAM. The launcher
checks available memory and the memlock limit before startup; check for
`PLE table locked in RAM` in native stderr to confirm the kernel granted the
lock. The default `--engram ssd` reads rows from the original shard on disk.
`--context 65536` allows the long benchmark and changes session allocation.

Verify short text separately for plain SSD, MTP SSD, and MTP RAM on Unbound,
plus the Unsloth RAM/MTP route and its existing default. Require a normal
answer with thinking, actual MTP selection, actual RAM lock, and clean
shutdown with no fresh Xe fault. For long inputs first validate a 512-row
chunk path under parameter validation, with the dedicated copy queue disabled
(`STRATA_COPY_ENGINE=0`); stop if a route faults, errors or stalls.
Long-run comparison: serialize Unbound SSD/plain, RAM/plain and RAM/MTP at
65,536 context, 512-row chunks, same int8 KV and matched warmup requests
per process. Use the maintained `bench.sh` long-generation suite with the
same fixed workload ID, thinking, two samples per workload, and zero cached
prompt tokens. Classify draft behavior from accepted/offered counts; require
32K actual new input and >=1,024 generated tokens for throughput comparisons.
Report each sample and median separately for prefill, client TTFT and decode.
Record a short or incomplete result as a diagnostic, with no long-run claim.
Run the agent-session workload separately on the stable configuration when
the long runs have succeeded.

`tools/sycl/qwen4_arc_bench.py` checks the committed benchmark inputs,
launches and closes its own server, verifies the selected placement and
drafter, and calls `bench.sh`. Invoke it with the dedicated state output
directory (new for each arm) and the matching `--engram` and `--mtp` options.
The order is plain SSD, plain RAM, then RAM with MTP. Separate workloads and
repetitions have different request bodies; match body hashes across arms.
Disable stored prompt and conversation state for the long comparison. Keep
normal cache settings for the separate agent run.

The first chunk diagnostic read 1,436 fresh tokens, emitted 160 thinking
tokens, and closed normally with no Xe fault, but failed the answer-body
gate (input gave two instructions and the output cap was exhausted). It
was not a speed sample. The revised diagnostic gives a single question
and up to 512 tokens including a 128-token thinking budget.

### Unbound and option checks (2026-12-08 JST)

The Unbound trunk and dense pack hashes are
`2bef11355d7e900ccb6cbaaf43bdd5c292a14ebbd6261a7cda252af0e83bd6cd` and
`63240607176a3a75d1553fd8d65c3c7064570caa0dd2f579010626a0659560e5`.
The 21 converted tensors measured 0.5395–0.5799% relative L2 error.
The MTP pack preserves the embedded Q4_0 experts (452,984,832 bytes).
The fork used the unchanged B570 native executable recorded below.
All the checks below emitted thinking and final `42`, exited normally,
and left no new Xe hang, reset or fault. No speed ranking follows from them.

| Model | Engram | MTP | Context | New input | Output | Accepted/offered |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Unsloth | SSD | off | 2048 | 39 | 15 | 0/0 |
| Unsloth | RAM | on | 2048 | 39 | 19 | 12/14 |
| Unbound | SSD | off | 2048 | 39 | 19 | 0/0 |
| Unbound | SSD | on | 2048 | 39 | 15 | 10/10 |
| Unbound | RAM | on | 2048 | 39 | 15 | 10/10 |
| Unbound | RAM | on | 65536 | 1424 | 6 | 3/4 |

Unbound's RAM check locked 13,750,312 KiB in the worker. At 2048 context the
MTP load reported 540 MiB of VRAM; the expert cache shrank from 2,251 slots
(4.45 GiB) to 1,986 (3.92 GiB). At 65,536 the RAM/MTP check reported a
620 MiB MTP load and 953 MiB free when ready. The latter ran the dedicated
prefill in three chunks and then generated normally. The timed long-input
comparison uses fork source `954430c2485839a1b4c08a8d7d77c768d2aacc07`.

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

## Temporary artifacts

Retire `models/qwen4-35b-a3b/UD-Q4_K_XL/strata-v0229-first-smoke` under
`~/.local/share/strata-sycl` (24,945,049,467 apparent bytes; receipt SHA-256
`72d6f0c6ae0b3156f67ae89fa4c52051438406e630a234f83aeeb30f803aeccb`).
Its preparation recipe matches the original smoke commit; the regenerated
`strata-v0229` has identical payload hashes and is the only live input path.
Keep both original GGUF shards, the regenerated preparation and the current
executable with its build receipt. After recording the outcomes above, retire
these temporary logs under `~/.local/state/strata-sycl/qwen4-arc-v0229`:

| File | SHA-256 |
| --- | --- |
| `build-unmodified.log` | `9261442132602451859a7f738b6227b94b5c7b38ff6cccae3d6d9e3d00cbb5fd` |
| `build.log` | `be636a1271f90b565ef23ff0dd227fc603edbe1e8609de255e83f30aa0d7893a` |
| `host-tests.log` | `6f8affb34823247e58dfe593e3ca7d2a2908e113b11d1bbf296716b5593efac9` |
| `prepare.log`, `prepare-traced.log` | `92829888b1687d7ae8b3e893364be480a7bf52e8199e7e76e4b4643b95f5a3cf` |
| `smoke.log` | `fcb8f131c10409475d72ac9d80957a33dda9276c0f0f50b39cee3388b48ea9a0` |
| `smoke-traced.log` | `33896d4528b74b9fc4cf11d69d589570209a8652e40eef7ef078e13a6f61f9dc` |
| `smoke.started` | `2d5f455fb3248306e19075c228eadf53d3290ff0d9f5c1a5566e70f408522ac4` |
| `smoke-traced.started` | `c44b75decdff9f792f6cc6ad2cfb307b8fd005b9c2008e4b449710268071f496` |

The run start times were 18:34:55 and 18:39:39 JST; the results and pinned
inputs above are sufficient for the next check. No raw trace reader depends on
these files.
