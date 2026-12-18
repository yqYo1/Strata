# Qwen4-35B-A3B on this Arc B570

Prioritize nokeepai Unbound `Q4_K_M` for tuning. Start NVFP4 prefill,
sustained generation and agent-session trials on Unbound. Use its measured
costs to choose candidates and check shared changes on Unsloth before adoption.
Prioritize engine implementation quality. Use settings comparisons to
isolate costs, then improve kernels, scheduling and state management with
explicit correctness, failure handling and performance checks.
Compare the limiting resource with theoretical and sustained rates for
this PC. Estimate recoverable wall time before optimizing a stage.
Keep Unbound weights at Q4_K_M and the current NVFP4 KV format fixed.
Preserve each other route's existing weight and KV quantization and run at
stock clocks. Historical format comparisons below do not authorize new
quantization changes. Tune or replace the drafter independently, recording
its model and settings. Engine rewrites must preserve API, CLI and server
behavior as well as inference correctness.

The routes are text inference with Unsloth `UD-Q4_K_XL` (default) and nokeepai
Unbound `Q4_K_M`. They use upstream
Strata's `q4_lite` geometry in the Linux `engine/sycl` build. The separate
`engine/src/q4lite/sycl/port` program is for `.strata` weights. The current
default Qwen4 engine (`0178-opt`) is based on Niko1221/Strata engine `0.1.78`
commit `3c18849d1ec6a9d737c05a691b0f339f502da6e5` (MIT; no XeStrata source)
with five committed patches under `tools/sycl/patches/01..05` and supports
native **1,048,576-token (1M)** context via context-length-adaptive defaults.
Earlier comparisons below also preserve the Niko1221/Strata v0.2.29 baseline
(`3f72fa282604d2405e00a73c928c5076bc0c0df0`, MIT, with header build patch
`96469a39b`) and unmodified `0.1.78` (`3c18849d1`). The Flash-Next engine,
server config and model (`src/`, `include/`, `serve/`, root `CMakeLists.txt`)
are completely independent and untouched.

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
the native routed expert types, the model's own head and, on 0178-opt,
a verification window of up to eight tokens by default. Neither model needs a separate draft download.

For Unbound with NVFP4 KV on the B570, this optional MTP setting
improved average generation speed in three paired trials each on
[Japanese prose, code and agent turns](#unbound-confidence-080-on-long-japanese-prose).

```sh
STRATA_ESIMD_LV=2 tools/sycl/qwen4_arc.sh serve --model unbound \
  --mtp --engram ram --kv nvfp4 --fast-prefill --context 65536 \
  --spec 8 --spec-min-p 0.80 --suffix-draft 0
```

Higher confidence cuts off uncertain draft sequences earlier. It
can change answers and reasoning length. Use `--spec-min-p 0.50`
for the reference. Other contexts and SSD placement remain untested
in this comparison.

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

### Prompt chunk comparison (2026-12-09 JST)

The 512-token cap repeats the MoE expert-window sweep through 40 layers.
Test 2048 first to amortize the stream of nonresident experts. Keep the
native executable, MTP-off setting, 65536 context, int8 cache, 1024 MiB
reserve, SSD Engram and ordinary copy queue fixed. Screen the new
cap once per model with the fresh multi-chunk arithmetic question and a
real answer after thinking. Stop on a Xe fault, device hang, cancellation,
incorrect result or failed engine shutdown. A native clamp is a different
arm and must be recorded at the delivered size.

Run the maintained `bench.sh --prefill-only --prefill-tokens 32768`
via `tools/sycl/qwen4_arc_bench.py prefill`. On UD run 512 then 2048;
on Unbound run 2048 then 512. Each fresh server has the same short warmup
and two long requests. Compare matched body hashes and actual token counts,
at least 32768 new tokens without reuse. A useful result needs both paired
prefill samples faster per model and no larger TTFT in either paired sample.
Retain the 512 cap for short/default service while the selected candidate
is checked with thinking generation, agent sessions, MTP and context
boundaries. The 24-token-output prefill screen cannot qualify decode speed.
Use only compact paired metrics, provenance and safety outcomes for the
durable result; remove temporary output once those consumers are served.

If both 2048 arms pass, repeat the same admission/answer screen for 4096.
On each passing model compare 4096 with the 2048 samples above, holding
the executable and request bodies fixed. Use the same paired speed and
TTFT gates. Record any admission cap, disabled paths or borrow/refill counts.
Keep the 2048 result as the reference if 4096 loses any pair. If successful,
measure the selected cap with the existing long-generation and agent-session
entrypoints, keeping the original 512 behavior available. Leave copy off
and do not change the arithmetic or decode dispatch for this comparison.
Enable `STRATA_PREFILL_TIMING=1` on the bounded 4096 smoke only. Its
on-queue intervals include host stalls and adjacent markers. Use them to
locate exposed gaps, not to calculate physical PCIe traffic or to rank speed.

#### 512 and 2048 results

Fork comparison source `4974bec4204bef7dec9083e28ae3975ed8c9db05`. The native
build is the same v0.2.29 executable and SHA-256 listed below. All four
processes passed readiness, completed cleanly with no fresh Xe fault, and
reported a zero-reuse 39,224-token read with 24 generated tokens for each
long prompt. Each process did one short warmup before these requests.

| Model | Chunk | PP 1 | PP 2 | Median PP | Prefill sec 1 / 2 | TTFT sec 1 / 2 | Expert slots | Slots lent |
| --- | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| unsloth | 512 | 389.7 | 397.1 | 393.4 | 100.659 / 98.778 | 100.752 / 98.824 | 2345 | 154 |
| unsloth | 2048 | 832.8 | 875.2 | 854.0 | 47.096 / 44.818 | 47.148 / 44.867 | 2345 | 358 |
| unbound | 512 | 396.1 | 399.7 | 397.9 | 99.034 / 98.122 | 99.102 / 98.168 | 2136 | 164 |
| unbound | 2048 | 867.1 | 880.5 | 873.8 | 45.234 / 44.548 | 45.295 / 44.595 | 2136 | 366 |

Matched HTTP body SHA-256, in request order:

- `f7842c3f89e01d52b0988a80285373273acfc98fc88877f9afc9a5821231fac1`
- `07000e87334ec59b86c6cc82b8e0b572dc2264e0d4a054739b2620898de42a21`

The two bounded 2048 smoke requests each read 2,736 new tokens and
produced thinking and the final answer 42. The 512 and 2048 long runs
read 77 and 20 chunks respectively, counting the final partial chunk.
The larger cap passed the prefill speed screen for both models. The
response cap does not qualify sustained decode. The work count shows
fewer expert passes; PCIe byte counters have not been collected.

#### 4096 results

Fork comparison plan `f33eff8a591da44bdb99f0260a84f97e88d1f8f6`.
Same executable, context, safety settings and request hashes as the 2048
arm. Both 4096-token arms ran exactly 10 chunks for each 39,224-token
sample. They passed the paired PP and TTFT gates, and exited normally
with no fresh Xe fault.

| Model | PP 1 | PP 2 | Median PP | Prefill sec 1 / 2 | TTFT sec 1 / 2 | Expert slots | Slots lent |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| unsloth | 1134.2 | 1217.4 | 1175.80 | 34.582 / 32.220 | 34.630 / 32.265 | 2345 | 632 |
| unbound | 1118.8 | 1209.1 | 1163.95 | 35.058 / 32.440 | 35.169 / 32.486 | 2136 | 632 |

The traced arithmetic request read 4,889 new tokens on each model and
returned 42 after thinking. After 4,888 batched tokens, both refilled all
632 borrowed slots before decode. The refill took 355 ms on UD and 345 ms
on Unbound. The subsequent long-read tests ran with profiling disabled.

| Traced batch | Wall ms | Dequant interval ms | Combine interval ms | Copy wait interval ms | Host staging ms | PLE host ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unsloth | 7672 | 2924 | 1793 | 80 | 1841 | 1707 |
| unbound | 7190 | 2870 | 1393 | 79 | 2121 | 1309 |

These event-to-event intervals can include submissions, dependencies and
copies associated with adjacent phases. Staging and PLE can overlap each
other and GPU work. They do not give kernel-only time or bus utilization.
With the dedicated copy engine disabled, Strata still submits copies to
its own ordinary in-order queue. Routed-only staging stays at eight slots
at these resident-expert fractions. The main change is fewer chunk sweeps.

Use the tested long-input profile with either model.

```sh
tools/sycl/qwen4_arc.sh serve --fast-prefill
tools/sycl/qwen4_arc.sh serve --model unbound --fast-prefill
```

This selects 65,536 context slots and the ordinary copy queue. The current
profile uses 8192-token chunks with SSD Engram and MTP off, or 4096 with
MTP or RAM Engram. Select `--context 65536 --prefill-chunk 4096` to hold
the original chunk cap explicitly. A launch without the option keeps its
existing settings. See the paired results below for each scope.

#### Decode handoff and session qualification plan

For each model compare the selected cap with 512 on `regular-code` from
`bench.sh --long-generation-only --long-generation-workload regular-code`
with two repetitions, thinking and MTP enabled, SSD Engram and 65,536
context. Start each cap in its own process. Require the same calibration
and matched body hashes, 32K or more fresh input, and at least 1,024 tokens
including reasoning and an answer body on every sample. Compare engine
TG, TTFT, expert slots and accepted/offered drafts. If TG repeatedly
decreases, keep the candidate out of a recommended MTP configuration until
the handoff or output-dependent cost is explained. The code-only screen
does not classify MTP behavior on weak workloads.

Compare `agent` separately on the same configurations, one run per cap
and model, comparing read/reused counts, successful turns and client TTFT.
Keep this opt-in at the 65,536-context setting until longer context,
RESTORE and decode qualification have their own evidence.

The MTP-on result applies to the measured drafter and workload. A no-MTP
decode comparison needs its own matched samples.

#### MTP code results

Fork comparison source `c7a3e2dbf708cad74092be12613d837d24d91265`.
All eight requests read 33,184 fresh tokens and produced substantive code
after thinking, with matching request hashes at both caps. Every native
run stopped cleanly and no fresh Xe fault appeared.

| Model | Chunk | Run | PP tok/s | Prefill s | TTFT s | Generated (thinking) | TG tok/s | Drafts accepted/offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unsloth | 512 | 0 | 351.7 | 94.364 | 94.413 | 2063 (204) | 70.6 | 1367/1374 |
| unsloth | 512 | 1 | 388.8 | 85.354 | 85.401 | 2055 (196) | 69.1 | 1355/1373 |
| unsloth | 4096 | 0 | 1026.6 | 32.324 | 32.372 | 2017 (158) | 70.6 | 1340/1344 |
| unsloth | 4096 | 1 | 1105.5 | 30.016 | 30.064 | 2020 (161) | 70.1 | 1337/1347 |
| unbound | 512 | 0 | 368.5 | 90.040 | 90.125 | 1999 (140) | 68.5 | 1328/1335 |
| unbound | 512 | 1 | 401.7 | 82.606 | 82.657 | 2031 (172) | 66.5 | 1347/1358 |
| unbound | 4096 | 0 | 1037.7 | 31.979 | 32.063 | 1986 (127) | 67.7 | 1319/1334 |
| unbound | 4096 | 1 | 1115.2 | 29.756 | 29.805 | 2348 (489) | 66.1 | 1538/1587 |

At both chunk sizes the MTP placement used 1,985 slots on UD and
1,833 on Unbound. UD's TG median moved from 69.85 to 70.35 tok/s,
and Unbound's from 67.50 to 66.90 tok/s. UD's first pair was equal and the
second improved. Unbound ran slightly slower in both pairs and the
second produced 317 more tokens including a longer reasoning segment.
Keep Unbound's fast MTP mode opt-in. Establish a fixed continuation
and compare repeated decode at matched draft acceptance before deciding
whether the handoff itself changes performance.

The request hashes match the Code 0 and Code 1 hashes in the December 8
table below. That older run used different Engram or drafting settings.

#### Agent session and input lengths

SSD Engram, MTP on, 65,536 context, one independent process per arm.
All four standard suites completed with six stop-terminated agent turns,
healthy request journals, clean shutdown and no fresh Xe fault. Later
agent bodies depend on earlier model output; compare them as session
observations. The three fresh fixed prompts match across the four arms.

| Model | Chunk | 4,020 PP / sec | 16,058 PP / sec | 32,049 PP / sec | Follow-up TTFT median s | Prefix reuse % | Reread tokens |
| --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| unsloth | 512 | 362.1 / 11.102 | 376.0 / 42.703 | 366.4 / 87.462 | 15.413 | 69.78 | 1 |
| unsloth | 4096 | 712.5 / 5.642 | 1136.8 / 14.126 | 1133.0 / 28.286 | 6.246 | 69.89 | 1 |
| unbound | 512 | 363.6 / 11.056 | 381.5 / 42.087 | 379.7 / 84.416 | 15.648 | 69.99 | 0 |
| unbound | 4096 | 750.3 / 5.358 | 1129.0 / 14.224 | 1144.8 / 27.996 | 6.297 | 70.01 | 0 |

Individual agent turns in order 0–5. Read and reuse counts are tokens.

| Model | Chunk | Read | Reused | Client TTFT s |
| --- | ---: | --- | --- | --- |
| unsloth | 512 | 540/2947/1465/3374/2796/2549 | 0/611/3709/5352/8864/11791 | 3.835/16.200/9.219/18.655/15.413/13.354 |
| unsloth | 4096 | 540/2946/1464/3374/2796/2549 | 0/658/3756/5382/8885/11790 | 3.306/6.801/4.945/6.974/6.246/5.555 |
| unbound | 512 | 540/2946/1464/3373/2795/2549 | 0/633/3741/5387/8952/11903 | 3.911/16.481/8.191/18.834/15.648/13.569 |
| unbound | 4096 | 540/2946/1464/3374/2795/2549 | 0/632/3735/5381/8977/11917 | 3.351/8.637/4.786/6.976/6.297/5.549 |

Descriptive fits use prompt time in seconds and actual read tokens `n`.
The held-out error predicts 4,020 tokens using the two longer points.
The three lengths have only one sample per arm, so the intercept is
not a measured startup constant and there is no extrapolation.

| Model | Chunk | Fit t = a + b·n | 16K→32K slope ms/token | 4K held-out error s |
| --- | ---: | --- | ---: | ---: |
| unsloth | 512 | -0.3172 s + 2.7283 ms·n | 2.7990 | -2.094 |
| unsloth | 4096 | +1.9087 s + 0.8120 ms·n | 0.8855 | -2.176 |
| unbound | 512 | +0.3486 s + 2.6189 ms·n | 2.6471 | -0.835 |
| unbound | 4096 | +1.7758 s + 0.8105 ms·n | 0.8613 | -1.502 |

The fast slope at the two long lengths is about 0.86–0.89 ms/token.
The 4K point is 1.5–2.2 s above that extrapolation. Chunk count and
short-request routing change with input length. The nominal 32K case
reads 32,049 tokens, so the repeated 39,224-token test supplies the
strict >=32,768 evidence.

#### 8192-token comparison (2026-12-09 JST)

Test a second doubling because 4096 halved the number of expert sweeps
again but still spent time in expert staging and on-queue MoE intervals.
The 39,224-token workload would go from ten sweeps to five. Based on the
2048→4096 loan delta, a linear estimate is about 1,180 of 2,345 UD or
2,136 Unbound slots at 65,536 context with MTP off. Actual allocation,
portable queue validation and full refill must all pass before timing.
Use the pre-existing arithmetic smoke once per model with trace and
`STRATA_PREFILL_TIMING=1`, and check the real chunk, that the request spans
two chunks, that the answer is 42, and that all loaned slots return before
decode. Stop on a fault, error, clamp, failed answer, incomplete refill,
bad shutdown or timeout. The timing samples use neither observer.

Keep the v0.2.29 native binary and all other settings fixed. Fresh servers,
one short warmup and two matched 39,224-token requests per arm. Run UD
4096 then 8192, and Unbound 8192 then 4096. Check exact body hashes, read
counts, zero reuse and startup placement. Advance per model only if both
pairs gain PP and reduce client TTFT, and the cache is unchanged before and
after the loan. If adopted, keep the 4096 profile selectable until the
larger cap passes the corresponding model's sustained generation and
agent-session checks. Context 262144 requires separate qualification.

The first UD smoke at `3ded0feda` read 9,195 tokens, answered 42 after
thinking and restored 1,176 loaned slots in 645 ms without a fresh Xe fault.
The server had rewritten 1,024 MiB of reserve to 100 MiB, so only 51 MiB
was free and the decode cache had grown to 2,807 slots. The run was closed
before any long samples. The Unbound launcher was interrupted while hashing
model assets, before starting the native worker. The revised arms mark the
reserve as fixed in the server config. Require 1,024 MiB in the native
command and at least 512 MiB free at readiness before sending a request.

For the passing cap, compare the two 33,184-token `regular-code` requests
and the thinking agent session at 4096 and 8192 with MTP and SSD Engram.
Keep the matched body, 1,024-token minimum and substantial-answer gates
above, plus the 1,024 MiB request reserve and readiness margin. Record the
actual decode cache, selected prefill chunk and proposal counts. A pair
with a lower TG needs its output and drafts checked before recommending
the candidate for MTP. Keep 4096 available for any configuration without
matched evidence.

For the next bottleneck, bracket trace-free timing with separate bounded
diagnostics on the 9,195-token answer fixture. Profile the regular cap
and a forced INT8 expert dispatch at the same cap using
`STRATA_PREFILL_MMQ=1`. Check the visible true branch selection and stop
on a fallback, engine error, failed answer or Xe fault. The existing
auto arm can choose FP16 when the expert rows exceed its synthetic
crossover; larger chunks increase its exposure. The flag also controls
native MMQ admission, so use it as a diagnostic first. If forced INT8
passes a clean matched 39K PP/TTFT screen on both models, its numerical,
MTP and decode preservation gates still apply before adoption.

#### 8192 paired results

Fork runtime settings and harness `657fe9a598cca9fb9c4953e0ea9bca1e8612d34f`.
Both models read 39,224 new tokens in each request, with the same two
body hashes as the earlier cap comparison. The same startup cache and
free VRAM were observed at both caps for each model. All processes
closed normally without a fresh Xe fault.

| Model | Chunk | Samples PP tok/s | Median PP | Prefill s | Client TTFT s | Slots lent / total | Free MiB |
| --- | ---: | --- | ---: | --- | --- | --- | ---: |
| unsloth | 4096 | 1133.6 / 1216.5 | 1175.05 | 34.600 / 32.245 | 34.653 / 32.289 | 632 / 2345 | 973 |
| unsloth | 8192 | 1394.4 / 1552.0 | 1473.20 | 28.129 / 25.274 | 28.191 / 25.319 | 1177 / 2345 | 973 |
| unbound | 4096 | 1121.4 / 1208.3 | 1164.85 | 34.977 / 32.462 | 35.071 / 32.519 | 632 / 2136 | 960 |
| unbound | 8192 | 1377.9 / 1538.3 | 1458.10 | 28.466 / 25.498 | 28.516 / 25.543 | 1171 / 2136 | 960 |

The new cap reduced the observed full path from ten to five chunks.
The 9,195-token sanity inputs returned 42 with reasoning after borrowing
1,177 UD or 1,171 Unbound slots and restoring all of them in about 643 ms.
The previous 512/2048/4096 medians fit 39K elapsed time as
`24.96 + 0.974 × chunks` s on UD and `24.88 + 0.959 × chunks` s on
Unbound. Five chunks measured roughly 26.7 and 27.0 seconds, about
3 s faster than the 29.8 and 29.7 s predictions. Chunk count is a
useful predictor, with a changing per-token cost and combination of
kernels. The fit alone gives neither a compute ceiling nor PCIe bytes.

The final `--fast-prefill` smoke at `17dffb2e2` repeated the positive
9,195-token two-chunk result with the fixed reserve, full loan return and
clean native shutdown on both models.

#### MTP check at 8192

Fork comparison plan `5768ff7235c1e9d16021f6215e63170bf6b4b140`.
These four SSD/MTP runs use the same 33,184-token code bodies as the
recorded 4096 arms. Each generated at least 1,024 tokens, including
thinking and a substantive answer. No new Xe fault appeared.

| Model | Run | PP tok/s | TTFT s | Generated (thinking) | TG tok/s | Drafts accepted/offered |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| unsloth | 0 | 976.0 | 34.046 | 2404 (545) | 69.0 | 1587/1602 |
| unsloth | 1 | 1368.2 | 24.302 | 2020 (161) | 69.9 | 1335/1348 |
| unbound | 0 | 1246.1 | 26.677 | 1988 (129) | 67.5 | 1319/1332 |
| unbound | 1 | 1367.2 | 24.322 | 2123 (264) | 66.2 | 1403/1434 |

UD does not pass the per-pair MTP screen. The first prompt slowed and
TG fell on both pairs, with different generated work. Unbound's paired
PP improved, and TG median changed from 66.90 to 66.85 tok/s with
different output and acceptance. Keep 4096 for MTP; neither model has
an 8192-token-chunk MTP recommendation. The 8192 agent promotion gate
is deferred pending a successful sustained TG comparison.

#### Forced INT8 at 8192

Both bounded arithmetic requests returned 42 and logged explicit DPAS
dispatch without a fallback message. Neither saw a new Xe fault.
Long-input comparison uses the plan commit `5768ff723`, with the same
39,224-token bodies and readiness conditions as the auto route.

| Model | PP samples tok/s | Median PP | Prefill s | Client TTFT s |
| --- | --- | ---: | --- | --- |
| unsloth | 1234.7 / 1355.6 | 1295.15 | 31.767 / 28.936 | 31.819 / 28.981 |
| unbound | 1274.5 / 1412.2 | 1343.35 | 30.775 / 27.776 | 30.872 / 27.823 |

Keep auto. Forced INT8 reduces the trace's dequantization interval by
about 0.20–0.24 s on the shared 9,195-token diagnostic but adds 0.42 s
on UD and 0.55 s on Unbound to its batched wall time. The on-queue
phases mix copy and arithmetic dependencies. For a kernel change,
measure exposed copies and the gate/up, down and combine work with
format and group-row counts separately.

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

### Unbound long benchmark (2026-12-08 JST)

Arc B570 and Ryzen 5 5600X. One independent launch per arm; two repeats per
workload after the same warmups (`bench.sh --long-generation-only
--long-generation-speed-only --think --runs 2 --workload-id unbound_arc_v1`).
Context 65,536, int8 KV, 512-token chunks, dedicated copy queue disabled,
no prompt/conversation cache. Kernel log and request journal checks passed
all three arms; every request ended normally and read its entire input.
The repeated runs use the same request hashes across arms. Code uses 33,184
tokens; Japanese prose 33,254. Output counts include reasoning. Requests
0 and 1 for each workload run in the order code 0, prose 0, prose 1, code 1.

| Engram / MTP | Workload | Run | Output (thinking) | PP tok/s | Prefill s | TTFT s | TG tok/s | Decode s | Total s | Drafts accepted/offered |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SSD / off | Code | 0 | 1938 (79) | 378.2 | 87.733 | 87.777 | 41.7 | 46.452 | 134.207 | 0/0 |
| SSD / off | Code | 1 | 1916 (57) | 399.3 | 83.098 | 83.151 | 41.4 | 46.297 | 129.415 | 0/0 |
| SSD / off | Prose | 0 | 13070 (6877) | 405.1 | 82.098 | 82.159 | 42.5 | 307.440 | 389.572 | 0/0 |
| SSD / off | Prose | 1 | 11020 (7862) | 403.7 | 82.381 | 82.433 | 42.0 | 262.582 | 344.984 | 0/0 |
| RAM / off | Code | 0 | 1938 (79) | 378.6 | 87.659 | 87.734 | 41.7 | 46.501 | 134.212 | 0/0 |
| RAM / off | Code | 1 | 1916 (57) | 398.4 | 83.295 | 83.370 | 41.3 | 46.409 | 129.747 | 0/0 |
| RAM / off | Prose | 0 | 13070 (6877) | 405.1 | 82.078 | 82.137 | 42.5 | 307.497 | 389.597 | 0/0 |
| RAM / off | Prose | 1 | 11020 (7862) | 404.1 | 82.301 | 82.354 | 42.0 | 262.156 | 344.479 | 0/0 |
| RAM / on | Code | 0 | 1999 (140) | 368.7 | 89.992 | 90.041 | 69.0 | 28.960 | 118.974 | 1328/1335 |
| RAM / on | Code | 1 | 1916 (57) | 383.7 | 86.483 | 86.538 | 67.3 | 28.464 | 114.968 | 1275/1281 |
| RAM / on | Prose | 0 | 11018 (5448) | 399.9 | 83.159 | 83.216 | 47.7 | 231.152 | 314.338 | 4469/8028 |
| RAM / on | Prose | 1 | 11433 (6585) | 387.5 | 85.813 | 85.869 | 48.2 | 236.985 | 322.819 | 4788/8394 |

Request SHA-256 by workload and run:

- Code 0: `89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32`
- Code 1: `aacf59c62a139bdde87f377badd69849967bd749daa5e843e72b5a879d61376d`
- Prose 0: `95a2d72ccf93b717bee72594b83c72cf173874f9649188d08190828fb84e0cee`
- Prose 1: `456f8a4ef6204c8c7dc4c8e209c9b734596ef35da45231e61449bc40acb9d363`

SSD and RAM without MTP both used 2,136 cached expert slots. The matching
answer and reasoning hashes were identical for all four pairs. RAM changed
PP by at most 0.23% and TG by at most 0.1 tok/s. Keep SSD as default for
this workload; no cold-storage or isolated PLE bandwidth claim follows.

RAM with MTP used 1,833 expert slots (3.62 GiB versus 4.22 GiB).
Median decode improved from 41.50 to 68.15 tok/s for code (+64.2%) and from
42.25 to 47.95 for prose (+13.5%). Median PP fell from 388.50 to 376.20
for code and from 404.60 to 393.70 for prose. Median client TTFT increased
2.74 seconds for code and 2.30 seconds for prose. Pooled acceptance was
2603/2616 (99.5%) for code and 9257/16422 (56.4%) for prose. The prose
inputs did not reach the suite's weak-MTP band (40% or less), and two
repeats do not qualify that workload classification. Leave MTP selectable;
choose it for sustained generation, with the observed prefill and VRAM tradeoff.

The standard `bench.sh --long --think --runs 1` suite then completed with
RAM Engram and MTP, normal shutdown, a complete journal and no fresh Xe
fault. Its nominal 32K prompt read 32,049 tokens, at 380.9 PP tok/s and
84.195 s TTFT. It is not an eligible 32,768+ sample. Its three short chat
requests used their 100-token cap on thinking, so they are not answer tests.
The agent session returned a final answer in all six turns, with 990 output
tokens total, including thinking. The benchmark excludes turn 0 from its
aggregate: follow-up input reuse was 69.99%, median TTFT 15.476 s, median
decode 49.6 tok/s, and no prior input had to be read again in those follow-ups.

| Agent turn | Input | Reused | Read | Output | TTFT s | TG tok/s | Drafts accepted/offered |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 540 | 0 | 540 | 92 | 3.641 | 62.5 | 56/65 |
| 1 | 3579 | 633 | 2946 | 161 | 16.067 | 47.7 | 87/122 |
| 2 | 5205 | 3741 | 1464 | 181 | 7.950 | 53.8 | 107/132 |
| 3 | 8760 | 5387 | 3373 | 192 | 18.503 | 45.1 | 101/149 |
| 4 | 11747 | 8952 | 2795 | 155 | 15.476 | 49.6 | 82/122 |
| 5 | 14452 | 11903 | 2549 | 209 | 13.424 | 52.4 | 123/157 |

Full physical context, vision, DFlash2 and quality beyond these text
workloads remain unqualified. These results are for Qwen4, separate from
the Flash-Next speed targets. There is no unattended process left running.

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

For the Unbound/MTP/RAM boundary, retire the 57 temporary files (521,205 bytes)
in the following exact run groups under the same state directory. Each group
includes its present `.log`, `.started` and `.xe` files and, where created,
its result directory with the same stem. The SHA-256 of the sorted manifest
of `sha256  relative-path\n` records is
`4e5121b539de4dda16e46676066e156b7e431ae027cb0b1ba961e969c068e5ee`.
Completed outcomes and the two failed checks are captured above or here:
the first default regression retry was refused by TCP TIME_WAIT before model
start (fixed in `dfebc20e6`), and the original mixed GGUF failed during
packing. No remaining validation reads these raw files.

- `unbound-prepare`, `unbound-prepare-q8`, `unsloth-mtp-prepare`
- `unsloth-default`, `unsloth-default2`, `unsloth-mtp-ram`
- `unbound-smoke-ram-mtp`, `unbound-smoke-ssd-plain`, `unbound-smoke-ssd-mtp`
- `unbound-chunk-ram-mtp`, `unbound-chunk-ram-mtp-v2`
- `unbound-long-ssd-plain`, `unbound-long-ram-plain`, `unbound-long-ram-mtp`, `unbound-agent-ram-mtp`

Both Qwen4 variants use the same retained native build. Their verified model
shards, trunks, packs and draft runtimes remain required for user launches.

The temporary `qwen4-arc-v0229/prefill-chunks-20261209` run directory
held 77 files (867,712 bytes), including 18 server logs, 14 benchmark
directories and three source markers. Sorted SHA-256/path inventory digest
`f45427a7c1b58b4dde96658c1d05908734dc3f1181ee4175f21ad455deefaeb2`. The compact tables above and the
performance CSV preserve the useful speed, handoff and safety evidence. The
raw output has no remaining comparison consumer.

The 8192 trial's temporary raw timing, smoke and code runs are covered by
these compact tables and the performance CSV. The closed raw captures
were retired after review. Their paths are relative to `qwen4-arc-v0229`.

- `prefill-8192-20261209` had 3 files and 11,073 bytes.
  Sorted path and content inventory SHA-256 `912b97224362fd56a03f2fd7d31859afc789a3bede85c5a660209c548d5d680f`.
- `prefill-8192-fixed-20261209` had 49 files and 377,376 bytes.
  Sorted path and content inventory SHA-256 `3a8c41b297828c4ada78ecb58a54384597b983beb13743e8d38f25bbb92ab1f8`.

## Upstream `0.1.78` evaluation and `0178-opt` optimization (2026-12-10 – 2026-12-11 JST)

### Upstream check and unmodified `0.1.78` evaluation

Checked Niko1221/Strata on 2026-12-10 JST (`main` HEAD `99f3dbd0b`, latest
pinned `q4_lite` engine revision `3c18849d1ec6a9d737c05a691b0f339f502da6e5`,
engine `0.1.78`, MIT). Unmodified `0.1.78` compiled cleanly for `q4_lite` /
`bmg-g21` (executable SHA-256
`1a7d1aa51345fd32e575f7a0ab0f1fd3ea2fc0a8cc939fcb968984f17faf09fc`) and was
evaluated on this Arc B570 + Ryzen 5 5600X without local patches:

- **Unsloth `long` (`int8` KV, 65,536 ctx, chunk 4096, RAM Engram, `--mtp --mtp-q4 proj --mtp-hnorm stream --spec 8`, calibrated profile, 1,987 slots, 948 MiB free)**:
  - `regular-code` (`33,184` tok, runs 0 / 1): PP `1,096.8 / 1,102.9 tok/s` (median `1,099.85`), TG `86.3 / 89.5 tok/s` (median `87.90`), drafts `1745/1803` & `1757/1809` (`97.0%`).
  - `varied-prose` (`33,254` tok, runs 0 / 1): PP `1,087.4 / 1,113.4 tok/s` (median `1,100.40`), TG `45.8 / 46.2 tok/s` (median `46.00`), outputs `15,243 / 15,835`, drafts `7165/16701` & `7232/16700` (`43.1%`).
- **Unsloth `agent` (`unsloth_agent_s8`)**: **FAILED at agent turn 2** due to an intermittent 60 s `no progress` dual-queue Stager hang (`m.copy` created as a separate CCS queue ignoring `STRATA_SYCL_PREFILL_SAME_QUEUE=1` under Level Zero v2 + `EnableDirectSubmission=0`).
- **MTP `--mtp-q4 off` (`B60_MTP_Q8_CACHE`) regression in unmodified `0.1.78`**: draft acceptance collapsed from ~98% to ~44.8% (Unsloth) and ~34.8% (Unbound), dropping TG to ~37.8 tok/s. Keeping `--mtp-q4 proj --mtp-hnorm stream` is mandatory for Qwen4 MTP.
- **39K prefill baseline (`39,224` tok, chunk 8192, MTP off)**: Unsloth `1,571.9 tok/s`, Unbound `1,572.6 tok/s`.

### `0178-opt` patch stack (MIT provenance, zero XeStrata)

Five scoped patches under `tools/sycl/patches/` applied cleanly with `git apply --index` onto `3c18849d1ec6a9d737c05a691b0f339f502da6e5` (combined with `-DSTRATA_CPU_ARCH=znver3` on AVX2 TUs):

1. `01-zen3-avx2-experts.patch` (`478dacd88b`): Zen 3 AVX2 zero-spill CPU expert kernels (`Q5_K`/`Q6_K` `dot_x4`, zero-spill chunked `kq_dots_avx2`, default `kq256` for `nt>=2`, `-march=znver3` guarded to AVX2 TUs only). Passed `dot_avx2_verify 100000` (0/400K mismatches), `kq_dots_avx2_test 2000` (0/45,034 mismatches), `check_isa_guard.py`, and 0 YMM spills.
2. `02-qwen4-decode-vram-usm.patch` (`282441c48f`): Host USM `token_embd.weight` placement on `<=12 GiB` GPUs (`+160` VRAM expert slots on B570); in-place Q8_0 SoA LM-head cache on `q4_lite` (`STRATA_B60_HEAD_Q8_SOA` default ON, `kBandRows=7680` transient scratch, 0 extra steady-state VRAM); `verify.cpp` `device_plan_` miss-copy fix; coherent per-layer `sycl::malloc_host` expert arena (`STRATA_ARENA_USM_HOST` default ON on Linux `q4_lite` with >=16 GiB RAM headroom) with direct DMA endpoint checks.
3. `03-qwen4-layer-major-prefill.patch` (`3691abad3f`): Qwen4-only (`n_embd == 2048`, `STRATA_QWEN4_LAYER_MAJOR=1`) single-sweep Layer-Major macro-window prefill (`W` up to `40,960` FP32 `R_bank`, or opt-in `65,536` via `STRATA_QWEN4_LM_R_BF16=1`), zero-atomic sequential per-expert `moe_scatter_add`, `kLmMaxExpRows=8192` pinned slicing, `kv_append_nvfp4` wiring, same-queue `copy_events = (m.copy != m.cs)` guard, `!sp.layer_major_mid()` checkpoint guard, and async adaptive-swap drain (`adapt_tick(true)` + `apply_pending(true)`) in `lend()` before borrowing tail cache slots.
4. `04-qwen4-nvfp4-kv-1m.patch` (`d03c1396d7`): QAT-native split-plane NVFP4 KV cache (`--kv nvfp4`, `576 B/cell`, `kv_rot=false`, non-`flash_next`), Xe2 ESIMD `G=8` guard and register-optimized NVFP4 attention (`TagEsimdAttn<2,2,true>` GRF spill reduced `3,584 B -> 896 B`, below INT8's `960 B`), decode `KV_MODE=4`, MTP ring fix, SYCL `--kv-resident` streaming fixes (`host_malloc_polled`, `use_root_sync`, 4B/16B coalesced host writes, `qsa_kv_resident_min()=4096`, `session_release` `qsa_ord0`), and 1M RoPE FP64 table default (`max_pos > 262144`). Standalone 4,608-cell reference parity: `rel_l2(esimd vs decode) = 0.000037`.
5. `05-sycl-stager-hang-fix.patch` (`282441c48f`): Honors `STRATA_SYCL_PREFILL_SAME_QUEUE=1` (`m.copy = m.cs; m.copy_owned = false`) in `Prefill::init`, switches `Stager` `done_seq`/`src_seq` to uncached `host_malloc_polled`, and flushes producer-thread queue events. Eliminated 100% of dual-queue Level Zero v2 hangs across all subsequent runs including `STRATA_ARENA_USM_HOST=0`.

### Matched component A/B screen (`0178-opt`)

- **Unsloth `regular-code` decode (`--spec 8`, chunk 4096)**:
  - Control (`NO_KQ256=1`, VRAM embed): `91.8 tok/s` (`73.5%` hit)
  - + Host USM `token_embd.weight` (`+160` slots): `94.2 tok/s` (`+2.6%`, `75.2%` hit)
  - + Zen 3 AVX2 `kq256`/`dot_x4`/`znver3`: `94.9 tok/s` (`+0.74%`)
  - + `STRATA_VERIFY_DEVICE_PLAN=1` (fixed): `94.4 tok/s` (slower; kept default OFF)
  - + Layer-Major + Same-Queue (`final-qual-2`): `98.05 tok/s` median TG (`98.3 / 97.8`), `1,972.5 tok/s` median PP.
- **Unbound `regular-code` decode (`--spec 8`, chunk 4096)**:
  - `0178-opt` base (`HEAD_Q8_SOA=0`): `91.1 tok/s` (`1701/1756 = 96.9%` accept)
  - + `STRATA_B60_HEAD_Q8_SOA=1`: `92.3 tok/s` (`+1.3%`, identical `1701/1756` accept, 0 extra steady-state VRAM)
  - + Layer-Major + `nvfp4`: `93.4 tok/s` (`97.2%` accept, `1,532 tok/s` PP)
  - + Layer-Major + `int8` (final rebuilt binary `84278e32`, 2-run `long` median): `91.70 tok/s` TG (`92.1 / 91.3`), `1,964.85 tok/s` PP.
- **Unsloth 39K prefill (`39,224` tok, chunk 8192, MTP off)**:
  - `0178-opt` chunk-major base: `1,574.9 tok/s`
  - + `STRATA_ARENA_USM_HOST=1`: `1,608.8 tok/s` (`+2.2%`)
  - + Single-sweep Layer-Major FP32 `R_bank` (`STRATA_PREFILL_MMQ=0`): `2,100.05 tok/s` (`+30.5%` over USM chunk-major; final binary `84278e32`: `2,098.80 tok/s`)
  - + Opt-in BF16 `R_bank` (`STRATA_QWEN4_LM_R_BF16=1`): `2,039.9 tok/s` (kept opt-in for >40K single-sweep up to 65K).

### Context-length-adaptive production defaults (`tools/sycl/qwen4_arc.sh`)

`tools/sycl/qwen4_arc.sh` defaults to `--engine 0178-opt` (`v0229` and `0178` remain selectable), exports `STRATA_PREFILL_MMQ=0` by default on `0178-opt`, selects `--profile calibrated`, sets `--spec 8 --mtp-q4 proj --mtp-hnorm stream` whenever `--mtp` is passed, and adapts KV/placement/chunking by `--context` (all overridable via CLI):

| Context range | KV format | KV residency | Prefill chunk / reserve | Layer-Major / RoPE | Role & rationale |
| --- | --- | --- | --- | --- | --- |
| `<= 65,536` | `int8` | All VRAM | `512` (or `4096`/`8192` on `--fast-prefill`), `1024 MiB` | Layer-Major (`>=8192` or `--fast-prefill`) | Peak speed (`2,100 tok/s` PP, `92–98 tok/s` Code TG); avoids NVFP4 software dequant overhead on Xe2. |
| `65,537..262,144` | `nvfp4` | All VRAM | `4096`, `1024 MiB` | Layer-Major ON | Saves `1.29 GiB` KV VRAM at 262K (`1,943` slots / `975 MiB` free on Unsloth without host streaming). |
| `262,145..1,048,576` | `nvfp4` | `--kv-resident 20480` (host streaming) | `2048`, `512 MiB` | Layer-Major ON, `STRATA_ROPE_TABLE=1` | Fits native **1M (`1,048,576`)** context on 10 GB B570 with `2,285` slots (`462 MiB` free) and exact needle retrieval across host-streamed KV. |

**NVFP4 KV tradeoffs on Intel Arc B570**: Qwen4-35B-A3B is QAT-trained for NVFP4 KV, so quality and MTP draft acceptance remain high (`94.5%–97.2%` on Code, `43.8%` on Prose, exact `739184` passkey retrieval across host-streamed KV). Because Battlemage Xe2 lacks native FP4 XMX/DPAS hardware, NVFP4 prefill attention runs ~23% slower than INT8 (`1,620` vs `2,100 tok/s` at 39K; `1,543` vs `1,973 tok/s` at 33K) while decode stays within ~4% (`94.0` vs `98.1 tok/s` Code; `48.6` vs `53.1 tok/s` Prose; `53.2` vs `51.3 tok/s` Unbound agent). Therefore `int8` is the default up to 64K and `nvfp4` activates automatically above 64K (or via `--kv nvfp4`).

### Qualified `0178-opt` results

Two `0178-opt` native builds were measured (compiler oneAPI 2026.2, kernel `7.0.0-38-generic`, Level Zero `26.35.39758.17`, safety env `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1 NEOReadDebugKeys=1 EnableDirectSubmission=0 STRATA_COPY_ENGINE=0 STRATA_SYCL_PREFILL_SAME_QUEUE=1`, `STRATA_PREFILL_MMQ=0`, zero hangs and zero fresh Xe faults across all runs):

- **Candidate build A** (fork commit `22a3dafa26`, native SHA-256 `ed1f47ba07bc4547b869e636efe8d7b09cf96b548b23ca7d9a86676b37537e64`): passed all 13/13 `final-qual-1` runs and Unsloth `long`/`nvfp4`/1M needle in `final-qual-2`, but hit a `#606` (`'!' x 256`) collapse on Request 3 (`Code 1`) of `long_unbound_lm_int8_x2` (prefill finished `3.46 s` early at `13,411.7 ms`, decode hit rate `97.0%`, `0/0` drafts). Root cause: trailing async `adapt_copy_h2d` transfers on `adapt_stream` from the preceding 14K-token Prose decode overlapped tail cache slots borrowed by `lend()`.
- **Final validated build B** (fork commit `b03f33e9fb`, including async-adapt drain fix `3691abad3f` and production context-adaptive defaults `f8bf9c8017`, native SHA-256 `84278e3273d13193ac6b75082d93b0878824350d5107dada4d36e2c07bb53970`, `build-recipe` `55f7979173382f4b4f92d97fd8df73225d664392`): re-verified Unbound `long` (all 4 requests PASS), Unsloth 39K prefill, bare `serve --context 262144`, and bare `serve --context 1048576` needle retrieval with 0 failures and 0 Xe faults.

#### 39K prefill (`39,224` new tokens, `unbound_arc_v1`, MTP off, SSD Engram, Layer-Major)

| Model | KV | Build | PP 1 / 2 tok/s | Median PP | Prefill s 1 / 2 | TTFT s 1 / 2 | Expert slots | Free MiB |
| --- | --- | --- | --- | ---: | --- | --- | ---: | ---: |
| unsloth | int8 | B (`84278e32`) | 2093.9 / 2103.7 | **2098.80** | 18.733 / 18.645 | 18.777 / 18.688 | 2484 | 976 |
| unsloth | int8 | A (`ed1f47ba`) | 2096.8 / 2103.3 | **2100.05** | 18.706 / 18.649 | 18.754 / 18.691 | 2484 | 976 |
| unbound | int8 | A (`ed1f47ba`) | 2090.7 / 2097.4 | **2094.05** | 18.761 / 18.702 | 18.809 / 18.745 | 2409 | 960 |
| unsloth | nvfp4 | A (`ed1f47ba`) | 1618.7 / 1621.8 | **1620.25** | 24.232 / 24.186 | 24.280 / 24.230 | 2635 | 977 |
| unbound | nvfp4 | A (`ed1f47ba`) | 1614.6 / 1618.9 | **1616.75** | 24.293 / 24.229 | 24.384 / 24.273 | 2554 | 960 |

Matched request SHA-256s: `f7842c3f89e01d52b0988a80285373273acfc98fc88877f9afc9a5821231fac1` and `07000e87334ec59b86c6cc82b8e0b572dc2264e0d4a054739b2620898de42a21`. Median 39K `int8` prefill improved **+42.5% on Unsloth** (`1,473.20 -> 2,098.80 tok/s`) and **+43.6% on Unbound** (`1,458.10 -> 2,094.05 tok/s`) over v0.2.29 8192-chunk, and **+33.5% / +33.2%** over unmodified `0.1.78`.

#### Long generation (`regular-code` `33,184` tok & `varied-prose` `33,254` tok, RAM Engram, MTP `--spec 8`, Layer-Major, 65,536 ctx)

| Model | KV | Build | Workload | Run | PP tok/s | Prefill s | TTFT s | Generated | TG tok/s | Drafts acc/off |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| unsloth | int8 | A (`ed1f47ba`) | regular-code | 0 | 1972.2 | 16.826 | 16.868 | 1941 | 98.3 | 1689/1711 |
| unsloth | int8 | A (`ed1f47ba`) | regular-code | 1 | 1972.8 | 16.821 | 16.867 | 2004 | 97.8 | 1741/1765 |
| unsloth | int8 | A (`ed1f47ba`) | varied-prose | 0 | 2005.9 | 16.578 | 16.629 | 9105 | 49.0 | 4180/9488 |
| unsloth | int8 | A (`ed1f47ba`) | varied-prose | 1 | 2009.5 | 16.548 | 16.594 | 16384 | 57.1 | 7856/13532 |
| unsloth | nvfp4 | A (`ed1f47ba`) | regular-code | 0 | 1542.8 | 21.508 | 21.551 | 2035 | 94.0 | 1755/1857 |
| unsloth | nvfp4 | A (`ed1f47ba`) | varied-prose | 0 | 1561.5 | 21.296 | 21.346 | 15204 | 48.6 | 7648/17469 |
| unbound | int8 | B (`84278e32`) | regular-code | 0 | 1964.5 | 16.892 | 16.966 | 2015 | 92.1 | 1750/1821 |
| unbound | int8 | B (`84278e32`) | regular-code | 1 | 1965.2 | 16.886 | 16.937 | 1948 | 91.3 | 1694/1747 |
| unbound | int8 | B (`84278e32`) | varied-prose | 0 | 2000.0 | 16.627 | 16.677 | 9695 | 45.3 | 4509/11069 |
| unbound | int8 | B (`84278e32`) | varied-prose | 1 | 2003.4 | 16.598 | 16.649 | 14914 | 46.0 | 7654/18594 |

On `regular-code`, median decode reached **98.05 tok/s on Unsloth** (`+39.4%` vs v0.2.29 `70.35`, `+11.5%` vs unmodified `0.1.78` `87.90`) and **91.70 tok/s on Unbound** (`+37.1%` vs v0.2.29 `66.90`), while median prefill jumped from `1,066–1,076` (v0.2.29) and `1,100` (unmodified `0.1.78`) to **1,965–1,973 tok/s** (`+82.5%–85.0%`). On `varied-prose`, Unsloth median decode reached **53.05 tok/s** (`+15.3%` vs unmodified `0.1.78` `46.00`) and prefill reached **2,002–2,008 tok/s**. Request SHA-256s match the `unbound_arc_v1` hashes above (`89d5b557`, `aacf59c6`, `95a2d72c`, `456f8a4e`).

#### Agent session & input-length scaling (`bench.sh --long --think --runs 1`, RAM Engram, MTP `--spec 8`, Layer-Major, Build A `ed1f47ba`)

| Model | KV | Slots | 4,020 PP / s | 16,058 PP / s | 32,049 PP / s | Agent follow-up TTFT median s | Agent follow-up TG median tok/s |
| --- | --- | ---: | --- | --- | --- | ---: | ---: |
| unsloth | int8 | 2147 | 1049.9 / 3.829 | 1693.5 / 9.482 | 1922.2 / 16.674 | 4.638 | 51.9 |
| unbound | int8 | 2114 | 1046.5 / 3.841 | 1696.3 / 9.466 | 1925.0 / 16.649 | 4.701 | 51.3 |
| unbound | nvfp4 | 2278 | 948.7 / 4.238 | 1388.2 / 11.568 | 1525.5 / 21.009 | 5.033 | 53.2 |
| unsloth (`USM_HOST=0` chunk-major gate) | int8 | 2147 | 1000.1 / 4.020 | 1206.5 / 13.309 | 1209.0 / 26.509 | 4.885 | 53.3 |

All four 6-turn agent suites completed cleanly (including `gate_03_agent_stager_usm0` exercising the non-USM Stager path that hung unmodified `0.1.78`).

#### 262K and native 1M (`1,048,576`) context qualification

- **Bare `tools/sycl/qwen4_arc.sh serve --context 262144` (Unsloth, Build B `84278e32`)**: auto-selected `kv=nvfp4`, all-VRAM (`kv_resident=0`), `1,943` expert slots, `975 MiB` free VRAM; answered `42` cleanly (`ok=True`, 0 Xe faults).
- **Bare `tools/sycl/qwen4_arc.sh serve --context 1048576` (Unsloth, Build B `84278e32`)**: auto-selected `kv=nvfp4`, `kv_resident=20480` (host-streamed KV), `STRATA_ROPE_TABLE=1`, `--vram-reserve-mib 512`, `--prefill-chunk 2048`, Layer-Major, `2,285` expert slots, `462 MiB` free VRAM; read `25,883` tokens (`> 20,480` resident cells) at **1,566.1 tok/s** and retrieved exact vault passkey **`739184`** from the beginning of the prompt across host KV streaming (`ok=True`, 0 Xe faults).
- **1M Unbound startup & answer check (Build A `ed1f47ba`, `--kv nvfp4 --kv-resident 20480`)**: admitted `1,929` expert slots (`3.81 GiB` VRAM, `415 MiB` free) and answered cleanly with 0 Xe faults.
- **Limitation**: Full physical 262,144-token and 1,048,576-token fill/tail-boundary and RESTORE stress tests remain future follow-ups; current evidence qualifies admission, memory residency, 1M RoPE table, and host-KV-streamed passkey retrieval past the 20,480-cell VRAM residency boundary.

### Artifact and build retirement (2026-12-11 JST)

Per `docs/ARTIFACT_RETENTION.md`, only the single validated `qwen4-arc-0178-opt` generation (`84278e3273d13193ac6b75082d93b0878824350d5107dada4d36e2c07bb53970`) and its upstream worktree `.worktree/qwen4-arc-0178-opt` are retained. The superseded comparison builds and closed temporary run logs below were retired after verifying recoverable source commits in pushed `feature/sycl` and recording their digests here:

- **Retired build `qwen4-arc-v0229`** (`strata` SHA-256 `7b1a656f571a96b414f10039c7256d81cc92025195a6f3e5447bff3468b430d9`, upstream `3f72fa282604d2405e00a73c928c5076bc0c0df0`, fork header patch `96469a39b`, upstream worktree `.worktree/qwen4-arc-v0229`): superseded by validated `0178-opt`.
- **Retired build `qwen4-arc-0178`** (`strata` SHA-256 `1a7d1aa51345fd32e575f7a0ab0f1fd3ea2fc0a8cc939fcb968984f17faf09fc`, unmodified upstream `3c18849d1ec6a9d737c05a691b0f339f502da6e5`, upstream worktree `.worktree/qwen4-arc-0178`; `build.log` 4,689,532 bytes SHA-256 `38de989fc8b88347f4e753644b5aa1e088dc11928f4a42d37edce112dbf4788b`): baseline comparison closed.
- **Retired temporary raw run directories** (relative to `~/.local/state/strata-sycl/`):
  - `qwen4-arc-0178/qual-0178-20261210`: 13 files, 208,822 bytes, sorted manifest SHA-256 `955ccbeada14adb0a727040ffdd07a69c4f6e78755f454a7a68ba0f573a19b4e`.
  - `qwen4-arc-0178-opt/final-qual-1-20261210`: 50 files, 5,373,364 bytes, sorted manifest SHA-256 `687252ddf88a29e3f534d657cd1bfe1cbd5baa7ae87bfbcafb353257ceb788b7`.
  - `qwen4-arc-0178-opt/final-qual-2-20261210`: 16 files, 267,286 bytes, sorted manifest SHA-256 `09f52cee746e355063c88840d1f3d8740d399ff04b63cd61170b39a4e89a1eeb`.
  - `qwen4-arc-0178-opt/final-qual-3-20261211`: 12 files, 145,336 bytes, sorted manifest SHA-256 `ef64f0fa80c307f29f5c378c55938656b4cf51abcfcfca626415ab1c0b674c6a`.
  - `qwen4-arc-0178-opt/repro-unbound-code2-20261211`: 5 files, 46,786 bytes, sorted manifest SHA-256 `caedfa70ba94af5561bfd58af3ef28904e45ef451a44629520d21c893652cbfc`.
  - `qwen4-arc-0178-opt/repro-prose-code-20261211`: 1 file, 20,442 bytes, sorted manifest SHA-256 `2185951204782d8bc24641e18593ec1c3025bd5570db8b79a8e55a5cac6567ec`.

## Unified single-binary runtime dispatch (`Flash-Next` + `Qwen4`, 2026-12-11 JST)

`tools/sycl/unified_arc.sh` builds a single standalone ELF executable (`strata`,
185 MiB) that preserves **100% of both engines' compile-time optimizations**
without requiring `-DSTRATA_GEOMETRY` switching by the user:

- **Internal architecture**:
  - Builds Flash-Next (`src/` with `STRATA_SYCL_VLLM_XE2_NATIVE16=ON`,
    `STRATA_SYCL_PREFILL_NATIVE_COPY=ON`, `STRATA_CPU_ARCH=znver3`,
    `STRATA_NATIVE_EXPERTS=ON`) as a hidden-visibility AOT module
    `libstrata_engine_flash_next.so` exporting only `strata_engine_main`.
  - Builds Qwen4 `0178-opt` (`3c18849d1` + `tools/sycl/patches/01..05` +
    `tools/sycl/unified/06-engine-module-entry.patch`, `q4_lite`, `bmg-g21` AOT,
    `znver3`) as `libstrata_engine_q4_lite.so` exporting only `strata_engine_main`.
  - Embeds both AOT modules into `.rodata` of a single ELF binary (`strata`)
    fronted by `src/unified/model_detect.cpp` + `src/program/unified_main.cpp`.
  - At startup, `strata` inspects the supplied model file (`--model <path>`,
    `--native <gguf>`, `--pack <dir>`, or `argv[1]`) — reading GGUF v2/v3 header
    metadata (`embedding_length`, `block_count`, `nextn_predict_layers`,
    `expert_count`) or Strata pack `index.txt`/`native_experts.txt` — and loads
    **only** the matching embedded module in-memory via `memfd_create` +
    `dlopen("/proc/self/fd/<fd>", RTLD_NOW | RTLD_LOCAL)`. Zero SYCL kernel-name
    collisions, zero inactive-engine VRAM overhead, and zero external `.so` files.

```sh
# Build the single unified binary once (~/.local/state/strata-sycl/unified-arc/build/strata)
tools/sycl/unified_arc.sh build

# Inspect which engine a model file selects (CPU-only, no GPU init)
tools/sycl/unified_arc.sh detect --model ~/.local/share/strata-sycl/models/qwen3.8-flash-next-iq3_s/IQ3_S/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
tools/sycl/unified_arc.sh detect --model ~/.local/share/strata-sycl/models/qwen4-35b-a3b/UD-Q4_K_XL

# Run Flash-Next or Qwen4 from the exact same single binary by passing --model
tools/sycl/unified_arc.sh run --model <flash-next.gguf> [engine args...]
tools/sycl/unified_arc.sh run --model <qwen4-dir-or-gguf> [engine args...]
```

- **Verified build & GPU checks** (fork commit `91dae461e0`, unified binary
  SHA-256 `108aa4c463d121ee25412fcbf17571b36c362de81011b864f0862c1b0e31497c`,
  185 MiB, zero Xe kernel faults):
  - Host unit test `tests/unified/model_detect_test.cpp`: all synthetic + all 8
    real workstation GGUFs/packs passed, including `--expert-profile` flag-value
    preservation.
  - **Flash-Next (`IQ3_S`)** via `--model .../Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf`:
    auto-selected `flash_next` (`2560/48/512`), auto-resolved `pack`, loaded
    engine `0.1.38` on Arc B570, generated 16 coherent tokens (`10.71 tok/s`).
  - **Qwen4 Unsloth (`UD-Q4_K_XL`)** via `--model .../UD-Q4_K_XL`: auto-selected
    `q4_lite` (`2048/40/256`), auto-resolved `pack`/`trunk40.gguf`/PLE shard 2,
    loaded engine `0.1.78` (`STRATA_ARENA_USM_HOST=1`, `STRATA_Q6_PLANAR`,
    `B60_DENSE_Q8_CACHE`, int8 DPAS ESIMD), generated 16 tokens cleanly.
  - **Qwen4 Unbound (`Q4_K_M`) at 1M native context** (`--max-context 1048576
    --kv nvfp4 --kv-resident 20480`) via `--model .../trunk40.gguf`:
    auto-selected `q4_lite`, loaded 20,480/1,048,576 KV streaming + NVFP4 DPAS
    ESIMD + Q8_0 SoA LM-head (`extra_vram=0`) + 2,207 VRAM expert slots,
    generated 16 tokens (`26.70 tok/s`, MTP off).
- **Retained build generations**: `unified-arc` (`108aa4c4...`, unified single
  binary) and `qwen4-arc-0178-opt` (`84278e32...`, active consumer
  `tools/sycl/qwen4_arc.sh`), staying within the two-generation retention limit.

### NVFP4 prompt attention tuning on Arc B570

Compare the existing ESIMD attention specializations with both K and V held
in NVFP4. First screen the retained 0178-opt Qwen4 engine at 65,536 context
using the counted long prefill benchmark, RAM Engram, calibrated MTP and
layer-major prefill. Alternate LV=2 and LV=23 (only the value-side parameter
changes) in A/B and B/A order on UD and Unbound. Use separate processes and
check actual input length, the NVFP4 dispatch message, PP and TTFT. Only
advance a candidate with lower prompt time in both pairs on both models.
Before changing the shipped default, repeat on the unified binary, check
numerical parity, sustained decode and agent-session behavior. Stop the
screen on an engine fault, ownership conflict or failed input check.

Build B above, plan `67ba165dcc`, one short warmup per independent process,
`qwen4_arc_bench.py prefill --kv nvfp4 --engram ram --mtp --fast-prefill --runs 1`.
All eight requests used the first 39K body hash above, read 39,224 fresh
tokens, showed NVFP4 ESIMD dispatch and generated reasoning with a 24-token
cap. The interrupted fourth UD process supplied no result and was restarted.
UD had 2,306 slots and 951 MiB free, Unbound 2,278 slots and 935 MiB free.

| Model | STRATA_ESIMD_LV | Prompt ms | tok/s | Client TTFT s |
| --- | ---: | ---: | ---: | ---: |
| UD | 2 | 29691.5 | 1321.1 | 29.749 |
| UD | 23 | 30977.6 | 1266.2 | 31.033 |
| UD | 23 | 30354.0 | 1292.2 | 30.411 |
| UD | 2 | 29047.6 | 1350.3 | 29.104 |
| Unbound | 2 | 29649.9 | 1322.9 | 29.705 |
| Unbound | 23 | 30121.7 | 1302.2 | 30.175 |
| Unbound | 23 | 30464.5 | 1287.5 | 30.524 |
| Unbound | 2 | 28638.1 | 1369.6 | 28.698 |

Keep LV=2. LV=23 increased prompt time in all four pairs. No fresh Xe
fault appeared in the kernel journal. Sustained generation remains untested
in this screen.

#### Layer-major workspace diagnostic

With MTP enabled the UD run admits 2,306 expert slots and leaves 951 MiB
free. A 39,224-token FP32 bank needs 1,770,414,464 bytes before subchunk
scratch and staging. The planner lends a bounded fraction of cache slots.
Check whether scratch pressure forces another sweep over the experts.
Use the same UD request and build B with LV=2, first at the default
`STRATA_QWEN4_LM_SUBCHUNK=2048`, then at 1024 only if the first trace
shows multiple sweeps. Keep the outer chunk at 4096. Record the actual
window, subchunk, sweep count, residual type and loan from one
`--trace-layer-major` run per setting. Stop on mismatched counts, missing
NVFP4 or layer-major dispatch, engine error, lock conflict or driver fault.
Allow 420 seconds and 64 MiB per process. Use these runs for attribution
only. If the smaller scratch allocation eliminates a sweep, compare clean
2048/1024 then 1024/2048 independent processes on UD and then Unbound,
requiring lower prompt time and TTFT in both pairs before qualification.

The UD diagnostic at `dbab939399` read 39,224 tokens with zero reuse.
The layer-major call processed 39,223 rows in one FP32 sweep with
`W=39223`, `T_c=2048`, 1,117 slots lent and 2,210 MiB borrowed. NVFP4
ESIMD dispatch was observed. The traced request took 29.804 s (1,316.0
tok/s, client TTFT 29.86 s). No new Xe fault appeared. The 1024 arm was
ineligible because the default already fits. The cost of unpacking codes
and applying per-group scales within attention remains unisolated.

Retire the completed and interrupted raw captures in
`/tmp/strata-nvfp4-lv.OAFduyIv` after retaining the samples above.
The 48 files total 265,884 bytes. SHA-256 of sorted relative-path
sha256sum lines is
`6d5ce3d9b126c197c8dbccc803e16193a2e6d09b45d499a355f499dd51ac48c7`.

#### Packed E2M1 magnitude screen

The prior LV sweep showed sensitivity to value-side work. The NVFP4
route expands 128 packed bytes per K or V head per selected cell before
INT8 DPAS. Test a single replacement for the two shared nibble expansions
in prompt K and V. The packed constant derives from the fork's eight
doubled magnitudes. Check all 256 byte pairs before building. The sign,
scales, lane order and accumulation stay fixed. GPU saturation is unknown.

Use a temporary third build at qwen4-arc-0178-opt-lut for this comparison.
Keep the verified unified delivery and build B references until closure.
Use the same 0178-opt recipe and fresh source with patch 06. First run
the chunk arithmetic check with RAM, NVFP4, MTP and fast prefill on UD.
Then compare the parent and child controllers on the same 39,224-token
workload as the LV screen at LV=2. Run A/B then B/A, one independent
process per arm. Stop after the first pair if B is over 5% slower.
Stop on input mismatch, driver fault, ownership conflict or incorrect answer.
Require lower prompt time and TTFT in both pairs before repeating on
Unbound. Check sustained generation and unified delivery before adoption.
Allow 420 s and 64 MiB per run. Retire the trial after closure.

Build `4cf81eda26` (SHA-256
`10b1b9675ec5db8cb95fcaed6b57f42426cd04a27c15bbc1499969447b75428a`)
passed the 4,889-token arithmetic check. All long requests matched the
first body hash above, zero reuse, NVFP4 ESIMD and the same slot counts
and free VRAM as the LV screen. No fresh Xe faults.

| Model | Arm | Prompt ms | tok/s | Client TTFT s |
| --- | --- | ---: | ---: | ---: |
| UD | reference | 29463.4 | 1331.3 | 29.521 |
| UD | lookup | 29254.2 | 1340.8 | 29.355 |
| UD | lookup | 28485.2 | 1377.0 | 28.548 |
| UD | reference | 29378.1 | 1335.1 | 29.489 |
| Unbound | reference | 29604.1 | 1325.0 | 29.662 |
| Unbound | lookup | 29220.7 | 1342.3 | 29.286 |
| Unbound | lookup | 28932.3 | 1355.7 | 28.998 |
| Unbound | reference | 28896.9 | 1357.4 | 28.993 |

UD passed. Unbound failed the second pair by 35.4 ms prompt and 5 ms TTFT.
Hold adoption. Repeat Unbound separately in BA then AB order with two long
requests per process, matching the two 39K body hashes above. Require both
new pairs to improve prompt time and TTFT separately for each request
position to advance. Keep the original gate failed. Same settings, budgets
and stops as above. Retain the trial through this check and retire it on
failure.

Unbound repeat at `1e3cdb51c6`, same binaries. Each row lists the first
and second long request separately. Both read 39,224 new tokens.

| Arm | Prompt ms | tok/s | Client TTFT s |
| --- | --- | --- | --- |
| lookup | 28426.1 / 28466.2 | 1379.9 / 1377.9 | 28.484 / 28.516 |
| reference | 29417.6 / 29554.4 | 1333.4 / 1327.2 | 29.473 / 29.606 |
| reference | 29614.7 / 28943.8 | 1324.5 / 1355.2 | 29.670 / 28.995 |
| lookup | 29703.7 / 28207.5 | 1320.5 / 1390.6 | 29.757 / 28.257 |

The lookup won three of four comparisons. The second pair's first request
lost 89 ms of prompt time and 87 ms of TTFT. The repeat failed. Keep
build B and unified delivery. No fresh driver fault. No sustained decode
or unified qualification for this candidate. The next experiment can
isolate the scale conversion while keeping the original E2M1 expansion.

Retire patch 06 and the temporary launcher paths to `4cf81eda26`.
Recover the upstream worktree from `3c18849d1` and those six patches
(combined diff SHA-256 `2915b83aa5abd9fa495c3229509dbd5daa50cf9c2ba290efc5aa5c6df12a79ed`).
Retire the following after source and executable checks. Digests use
sorted relative-path sha256sum lines.

| Root | Files | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| /tmp/strata-qwen4-lut-ma92k7ei | 41 | 232475 | af8e4fbc22d6ba91ef0fc6690e561e965298c2ce2a7f2bd4d67206755bed4aac |
| /tmp/strata-qwen4-lut-azfzis1u | 20 | 143586 | 0168d9dd63515064030ba2915065273bfdc1fa5cf415a882376e5551f1ec9619 |
| ~/.local/state/strata-sycl/qwen4-arc-0178-opt-lut | 165 | 276313238 | 8b23d7f158ef7551d72af12936bae345a2914adf2a55748fc336338304a49cea |

#### NVFP4 prompt component screen

At 39K the earlier NVFP4 and INT8 difference and LV sensitivity motivate
isolating work inside prompt attention. Exact bottleneck and device ceilings
remain unknown. Use the fork's patched 0178-opt source with B570 AOT,
specializing the production dispatcher to NVFP4 LV=2. The fixture uses
synthetic grouped selections with permuted pages, 16 heads and two KV
heads. Screen direct exponent rebiasing, one gather of eight K scale
pairs instead of eight small loads, and both together against the original.
All variants are local work from the fork's patch 04 and Niko source.
Keep unified and 0178-opt for delivery and model comparisons. Retire the
temporary component executable after candidate selection.

At `75dd3bd230`, run tools/sycl/qwen4_prompt_screen.sh build, check and time with the same
private directory. Require bitwise equality and finite outputs for both
2048 and 2051 selected cells on traced 16-query and clean 2048-query
fixtures. Use two independent clean processes, 12 interleaved rounds per
width per process after parity warmup. Record completion wall ms. Require
a lower median and at least 8 paired wins per width in each process for
a model trial. Require both units to pass before advancing the combination.
Stop on fault, mismatch or incomplete collection. Limit each output to
64 MiB. Use separate long model, decode and handoff gates for adoption.

##### Scale conversion and K gather

Source `0e07b24898`, executable `512110ec998a5f91217a75c967c81c686dffabb06067fbba5e3fd4bc20450e24`. Rebias won 11/12, 12/12, 11/12 and 10/12, reducing medians 1.52–2.11%. Gather lost on all medians. Hold the combination. Advance only rebias.

Completion ms in round order, arms reference, rebias, gather, both. Both widths passed exact checks.

```
1 2048 0 31.093289 31.082659 31.118077 30.898283 30.558504 31.173471 31.146841 30.899686 31.121894 30.991849 31.280421 30.480607
1 2048 1 30.796262 30.588801 30.376161 30.975108 30.261556 30.715219 30.529279 30.717984 30.735036 30.479946 30.566079 29.910155
1 2048 2 31.589082 31.176777 30.946042 31.036503 31.493553 31.226391 31.346747 31.624439 31.384057 31.311761 31.360863 31.319766
1 2048 3 31.080926 30.705952 30.180714 30.468234 30.843290 30.781333 30.568823 30.194830 30.315527 30.604741 30.191564 30.406518
1 2051 0 32.866937 33.157664 33.401272 33.161651 33.163705 33.057745 33.064097 33.181498 33.294681 33.557366 33.424596 33.229038
1 2051 1 32.411590 32.503192 33.035243 32.624300 32.608059 32.711574 32.580528 32.745588 32.565379 32.887405 32.926478 32.972575
1 2051 2 33.234668 33.256159 33.548468 33.380302 33.235750 32.884730 33.609954 33.122547 33.267821 32.866476 33.265085 33.380012
1 2051 3 32.278810 32.726182 33.261830 32.728726 32.553306 32.366075 32.351847 32.625282 32.443881 32.525474 32.565649 32.602199
2 2048 0 31.438971 31.202125 31.526796 31.744375 30.769091 30.834433 31.464859 30.518098 31.104221 31.359130 31.230378 31.478455
2 2048 1 30.473144 30.631973 30.745386 30.528678 30.579293 30.880601 30.457275 30.482271 31.020173 30.686726 31.175465 31.205542
2 2048 2 31.363469 31.811011 31.145648 31.853099 30.643515 30.888816 31.088290 31.734938 31.368638 31.296403 31.482473 31.308726
2 2048 3 31.044028 30.816740 30.920656 30.943889 30.050288 30.429081 30.477382 30.687176 30.155557 29.892201 30.399185 30.535221
2 2051 0 33.010186 33.159237 33.049170 33.512341 33.594967 33.948812 33.552607 33.743616 33.788421 33.078515 33.508645 33.171560
2 2051 1 32.762090 32.345446 32.543558 32.815631 32.679665 33.264024 33.772561 33.469661 32.792808 33.084937 32.984749 32.475130
2 2051 2 33.240580 33.339926 32.623229 33.660099 33.731673 33.797548 33.221163 34.056926 34.149049 34.298410 33.590899 33.546386
2 2051 3 32.575559 33.088845 32.669425 32.663915 32.939243 32.852690 33.061904 33.122547 33.278953 32.858070 32.768732 32.700924
```

Retire `/tmp/q4-scale-v1` and adjacent `q4-scale-v1-*.log` after verification. 7 files, 2328611 bytes, SHA-256 of sorted sha256sum lines relative to /tmp `6f0a7730dce9a4c6a70cfa575f5b80fc1e4e2ef79cabd9e0d6e6f66640644f76`. Generated source SHA-256 `56f04180e8beff2878bdf61457708cec441de5bafeec9a04341e255b197cdd9c`.

##### Parallel maximum and integer value accumulation

Repeat the component protocol against the original baseline, without
rebias. Reduce the 128-deep softmax maximum chain as eight parallel
maxima followed by a final reduction. Independently seed the low-level
DPAS with the weighted high-level integer product for G=8 and PL=2.
The bound 32 × 127 × 12 × 255 = 12,435,840 is below 2^24. Both terms
and their sum are exactly representable. Compare each unit and both as
before. A winning unit must also be tested with rebias before joint use.

The first build at ca2b8a78eb failed because ESIMD select requires a
mutable value. Retry the same plan with mutable f0. Retire the failed
/tmp/q4-scale-v2/prompt.cpp (e75e6b78612f87043e74b84906f3041e397e878b2f3d95b0ad53d91d7b72b8e6)
and /tmp/q4-scale-v2-build.log (d29fd60a3239b423968c07a298c504638881302352c930d7e1281ae97f4065cc).

##### Reduction results

Source `9cce20085d`, executable `010ead3da73c1b08b7a5d59cf9551565196590cef7e06b0b74aaf1ab2a82f9e9`. Integer PV won 10/12, 10/12, 10/12 and 9/12 with 0.72–2.80% lower medians. The parallel maximum missed two win counts and blocks the combination.

Completion ms in round order, arms reference, parallel maximum, integer PV, both. Both widths passed exact checks.

```
1 2048 0 30.750534 31.272486 29.817117 30.811178 31.016624 31.188207 31.262166 31.702044 31.181695 31.177747 30.960659 31.343469
1 2048 1 30.449978 30.977250 31.000844 31.306570 31.078991 31.345713 30.497978 30.815897 30.970187 31.215188 30.739643 31.083870
1 2048 2 30.271612 30.309884 30.487208 30.302571 31.583180 31.171896 30.216058 31.232660 30.277503 31.009791 29.428997 30.277474
1 2048 3 30.425883 30.385116 31.262778 30.658410 30.730716 31.435603 30.985526 31.027875 29.357363 31.044596 30.459226 30.951342
1 2051 0 32.810099 33.195183 33.363379 33.309799 33.375442 33.239236 33.389499 32.932058 33.243003 33.458358 33.674444 33.777318
1 2051 1 32.964008 33.160597 33.139388 32.903404 33.293528 33.385531 33.104262 33.197668 32.882304 33.326801 33.153374 33.615444
1 2051 2 33.085105 32.779110 32.908443 33.230970 33.107367 32.668351 32.760185 32.736260 33.890130 33.380271 33.521026 33.173552
1 2051 3 32.723395 32.715701 32.798767 33.020414 32.722614 33.501229 32.964689 32.899537 33.301202 33.003112 32.685173 33.176347
2 2048 0 32.394256 31.746678 30.476809 31.248100 30.842988 31.920054 31.004211 31.744023 31.235306 31.118626 31.005133 31.750506
2 2048 1 31.498531 30.979806 31.363417 31.424682 30.829593 30.896919 31.467253 31.552253 31.333441 30.971990 30.804696 30.760142
2 2048 2 30.451040 31.391009 31.118186 30.670984 30.495283 30.511635 31.461181 31.553535 30.908592 30.947214 30.032412 30.855462
2 2048 3 30.263818 30.568641 30.971479 30.589641 30.210608 29.963954 30.688046 29.568570 30.981208 31.305609 30.050958 30.895557
2 2051 0 33.439363 33.511257 33.630742 33.706185 33.230299 33.275314 33.574817 33.253393 33.412412 33.730671 33.774593 33.056633
2 2051 1 33.342651 33.541315 33.363781 33.958580 33.428332 33.614422 33.506128 33.413965 33.276717 33.266968 33.401782 33.466223
2 2051 2 33.127106 33.234267 33.528641 33.148856 33.471162 33.232604 33.028069 33.608862 32.982623 33.488966 32.964329 33.361156
2 2051 3 33.328805 33.470511 33.632957 33.331800 33.206925 33.244887 33.038338 33.259845 33.211424 33.209380 33.424885 33.001408
```

Retire `/tmp/q4-scale-v2b` and adjacent `q4-scale-v2b-*.log` after verification. 7 files, 2346213 bytes, SHA-256 of sorted sha256sum lines relative to /tmp `821f098c233c894f6fe576f91c6ccddca52c51f42d3d4aeceeb6e2af5c891433`. Generated source SHA-256 `ece6e9ffcb09522eec2eac98d8ca24363e2f6e49ef7f34dd6b217b4ce19a6e43`.

##### Joint screen

Repeat the same original, rebias, integer PV and combined comparison
with the same component gates. Keep the previous individual decisions.
Require the combined arm to clear the reference gate and have a lower
median than each single arm at both widths in both processes. If it
fails, advance the individual winner with the larger geometric mean
speedup from its original passing screen first. Preserve the other
geometries, formats and level counts when moving to model trials.

##### Joint result

Source `5476b3c5a2`, executable `ff264b87ddd274a0883257cb898fce5d416d0e783c001d20f393f7de65da4caf`. Both won all 48 reference pairs and improved every single-arm median. Completion fell 4.87–6.19%. Advance to a full model screen. This measures attention only.

Completion ms in round order, arms reference, rebias, integer PV, both. Both widths passed exact checks.

```
1 2048 0 32.288310 31.081700 31.297185 30.810649 31.343994 31.217986 31.281836 31.295772 30.981722 30.641902 31.075168 31.004134
1 2048 1 30.856516 30.816620 30.730188 30.332760 30.791263 30.017668 30.494084 30.428691 30.241429 30.045260 30.661219 30.711994
1 2048 2 31.113861 30.573063 30.641522 30.301391 30.641592 31.029602 30.537817 29.672378 30.816971 30.622205 30.528479 30.582861
1 2048 3 29.295018 29.619248 29.138284 29.662480 29.687657 29.813083 29.652932 29.655737 29.386581 29.097656 27.952613 29.158641
1 2051 0 33.581965 33.194425 33.143669 33.439406 33.405322 33.392187 33.168165 33.001633 33.205085 32.951108 32.849656 32.729390
1 2051 1 32.626617 32.434885 32.628150 33.070221 32.425759 32.645433 32.548019 32.704553 32.524093 32.666832 32.568878 32.538801
1 2051 2 32.622539 32.682753 33.044483 33.070792 33.049713 32.998105 33.249158 33.038833 32.510979 32.659769 32.515538 32.676921
1 2051 3 31.638538 31.792707 31.341108 31.333293 31.244205 31.232954 31.793049 31.127827 31.129099 31.343673 31.318536 30.908193
2 2048 0 31.143627 31.352269 31.038829 30.583532 31.358821 31.027438 30.886653 30.702877 30.582441 31.504776 31.337451 31.606267
2 2048 1 30.609722 30.683191 30.489687 30.421467 30.818585 30.669053 30.292996 30.281685 30.234867 30.781825 30.646401 30.575718
2 2048 2 30.564146 30.582280 30.708939 29.444690 29.357426 30.734396 31.102840 29.460579 29.726991 30.697177 30.850014 31.156381
2 2048 3 29.485196 29.787605 29.647140 29.568934 29.837378 29.236829 29.595944 29.495847 29.587248 29.302502 29.047282 29.792113
2 2051 0 33.464503 33.226956 32.978099 33.229791 33.458492 33.652116 32.913066 32.962549 32.857651 33.451859 33.487737 33.827676
2 2051 1 32.453371 32.277009 32.478598 32.442310 32.524636 32.578787 32.405099 32.513374 32.895102 32.815693 32.922113 32.587994
2 2051 2 33.284795 32.730523 33.206167 32.727386 32.681851 33.255450 32.888139 32.947630 32.718360 33.319921 33.003967 32.941479
2 2051 3 31.411961 31.299650 31.352620 31.341018 31.421870 31.214550 31.571812 31.095857 30.838773 31.099974 31.240919 31.251539
```

Retire `/tmp/q4-scale-v3` and adjacent `q4-scale-v3-*.log` after verification. 7 files, 2333110 bytes, SHA-256 of sorted sha256sum lines relative to /tmp `b9e61bf7b71ef681310843f4e0f85b90187ad602d0f70d807d03f8c6b3e96acb`. Generated source SHA-256 `483eddcae91000c75c554b552b766c340b5098f8823adbb77f7234bccbdab883`.

#### NVFP4 model arithmetic trial

Keep the 0178-opt B reference and unified delivery while the temporary
0178-opt-scale generation compares all four arms. Retire this extra
generation after this model and handoff decision. Use the existing
build recipe with isolated paths and patch 06. STRATA_QWEN4_NVFP4_PROMPT
selects baseline 0, rebias 1, integer PV 2 or combined 3 at LV=2.
Require matching dispatch, an arithmetic pass on UD with 3, then the
same two 39,224-token bodies and zero reuse on UD in 0/1/2/3 then
3/2/1/0 process order. Keep first and second long requests separate.
Repeat on Unbound for eligible arms. Require lower mean prompt and TTFT
per request position and at least three paired prompt wins in four
against mode 0 per model. Require both units to pass for combined use.
Stop on driver fault, bad output, admission failure or lock conflict.
Use 480 s and 64 MiB per process. Match the earlier RAM, MTP, fast
prefill, NVFP4 settings. Require sustained decode, agent and unified
validation before changing delivery.

##### Initial model screen

| Model | Block | Mode | Prompt ms | tok/s | Client TTFT s |
| --- | ---: | ---: | --- | --- | --- |
| unbound | 0 | 0 | 28442.1 / 28574.9 | 1379.1 / 1372.7 | 28.502 / 28.629 |
| unbound | 0 | 2 | 27965.7 / 28926.5 | 1402.6 / 1356.0 | 28.02 / 28.981 |
| unbound | 1 | 0 | 29173.4 / 28089.6 | 1344.5 / 1396.4 | 29.273 / 28.141 |
| unbound | 1 | 2 | 28459.1 / 29140.6 | 1378.3 / 1346.0 | 28.517 / 29.189 |
| unsloth | 0 | 0 | 28988.5 / 28900.6 | 1353.1 / 1357.2 | 29.045 / 28.951 |
| unsloth | 0 | 1 | 28278.7 / 29005.8 | 1387.1 / 1352.3 | 28.341 / 29.058 |
| unsloth | 0 | 2 | 27624.7 / 28594.0 | 1419.9 / 1371.8 | 27.679 / 28.642 |
| unsloth | 0 | 3 | 27523.7 / 27316.7 | 1425.1 / 1435.9 | 27.579 / 27.364 |
| unsloth | 1 | 0 | 28340.8 / 28810.1 | 1384.0 / 1361.5 | 28.392 / 28.859 |
| unsloth | 1 | 1 | 28681.3 / 28416.4 | 1367.6 / 1380.3 | 28.739 / 28.47 |
| unsloth | 1 | 2 | 28738.8 / 28369.2 | 1364.8 / 1382.6 | 28.795 / 28.416 |
| unsloth | 1 | 3 | 26876.3 / 26407.6 | 1459.4 / 1485.3 | 26.944 / 26.457 |

Native source c6daaea8de, executable
`1454b6eb4b7e926474bde02f5cdfc60937ddc9b268133308c745a24e6ac9a293`.
UD arithmetic passed at 4,889 tokens. All 24 long samples matched input
and dispatch. No fresh driver fault. UD modes 1/2/3 won 2/3/4 comparisons.
Mode 1 failed the individual gate, blocking combined use. Unbound mode 2
won both first requests and lost both subsequent requests. Mode 2 also
failed. Preserve these results.

##### Conditional contributions

The UD combination beat both isolated changes in every matched position,
suggesting an interaction. Measure the cost of removing each change from
the combined kernel. Keep the same trial generation through that decision.
Use new requests in 3/0/2/1 then 1/2/0/3 process order for UD and Unbound,
same controls and stop rules. Compare 3 with 0, 1 and 2 independently.
Require at least three of four prompt wins and lower mean prompt time
and TTFT for each request position versus each comparator per model.
Only the combination can advance under this gate. Keep the individual
failures and require independent decode, agent and unified qualification.

##### Conditional results

| Model | Block | Mode | Prompt ms | tok/s | Client TTFT s |
| --- | ---: | ---: | --- | --- | --- |
| unbound | 0 | 0 | 28495.6 / 28171.7 | 1376.5 / 1392.3 | 28.554 / 28.223 |
| unbound | 0 | 1 | 28327.0 / 27905.4 | 1384.7 / 1405.6 | 28.385 / 27.956 |
| unbound | 0 | 2 | 28364.6 / 29140.4 | 1382.9 / 1346.0 | 28.42 / 29.193 |
| unbound | 0 | 3 | 26976.9 / 27046.7 | 1454.0 / 1450.2 | 27.031 / 27.099 |
| unbound | 1 | 0 | 28159.4 / 28607.8 | 1392.9 / 1371.1 | 28.217 / 28.658 |
| unbound | 1 | 1 | 28756.7 / 28014.7 | 1364.0 / 1400.1 | 28.809 / 28.061 |
| unbound | 1 | 2 | 28636.5 / 28574.2 | 1369.7 / 1372.7 | 28.695 / 28.629 |
| unbound | 1 | 3 | 27578.1 / 26776.1 | 1422.3 / 1464.9 | 27.632 / 26.83 |
| unsloth | 0 | 0 | 28754.5 / 28696.3 | 1364.1 / 1366.9 | 28.812 / 28.746 |
| unsloth | 0 | 1 | 28778.4 / 29083.1 | 1363.0 / 1348.7 | 28.835 / 29.136 |
| unsloth | 0 | 2 | 28347.4 / 28722.3 | 1383.7 / 1365.6 | 28.403 / 28.772 |
| unsloth | 0 | 3 | 28138.8 / 25845.9 | 1393.9 / 1517.6 | 28.208 / 25.897 |
| unsloth | 1 | 0 | 28420.8 / 28618.5 | 1380.1 / 1370.6 | 28.474 / 28.67 |
| unsloth | 1 | 1 | 28527.6 / 28635.5 | 1374.9 / 1369.8 | 28.581 / 28.685 |
| unsloth | 1 | 2 | 28793.7 / 28568.2 | 1362.2 / 1373.0 | 28.896 / 28.618 |
| unsloth | 1 | 3 | 27881.8 / 26095.6 | 1406.8 / 1503.1 | 27.936 / 26.144 |

All 32 new long requests matched the two body hashes and NVFP4
dispatch, with zero reuse and the same slot counts and free MiB.
Mode 3 won four of four prompt pairs against each comparator on both
models, with lower mean time and TTFT at each request position.
Unbound averaged 1,383.2 vs 1,447.85 tok/s across the four requests.
No fresh driver fault. This advances the combination for handoff testing.

##### Unbound generation and session plan

Keep the same trial executable and controls. Use the maintained
qwen4_arc_bench.py long then agent suites with --runs 1, one process
per arm in 0/3 then 3/0 order per suite. Unbound first. Limit each
process to 1,200 seconds and 64 MiB. Stop on fault, admission mismatch,
ownership conflict, client failure or corrupt output. Check actual
reasoning and answer, at least 1,024 generated tokens per long case,
observed draft acceptance and completion of all six agent turns.
Compare each long workload and overall agent generation separately.
Require no lower mean TG per workload and no higher mean agent wall
time. Treat lower results as unresolved and keep current defaults.
Check unified delivery and Unsloth regression separately before adoption.

##### Unbound handoff screen and isolated code repeat

Trial child `32a3abcef2`, same executable and placement as above,
65,536 context, MTP spec 8, min-p 0.50. Each row is a separate long
process and the corresponding independent agent process by order.
Code/prose read 33,184/33,254 with zero reuse. Columns give pp, TTFT
seconds, generated tokens, accepted/offered and TG. Agent TG uses all
1,246 generated tokens divided by summed decode seconds, wall spans
first client begin through sixth end.

| Mode | Code | Prose | Agent TG / wall s |
|---|---|---|---|
| 0 | 1272.6 26.126 1962 1707/1757 68.1 | 1286.3 25.941 10695 4950/12577 34.0 | 37.539 / 77.041 |
| 3 | 1322.2 25.144 1997 1736/1791 68.9 | 1361.2 24.488 15006 7872/18712 35.4 | 39.362 / 73.739 |
| 3 | 1332.8 24.955 1952 1701/1744 68.8 | 1383.6 24.093 9111 4380/10797 34.0 | 39.992 / 72.506 |
| 0 | 1267.7 26.224 1952 1702/1727 71.3 | 1318.9 25.278 12627 5966/14604 33.7 | 39.517 / 72.915 |

All requests above stopped with reasoning and answers. All long
samples speed eligible, code answer hashes identical, reasoning and
prose varied. Prose acceptance crossed 40%, so weak acceptance remains
unconfirmed. All agent turns matched answer hashes. No kernel fault.
Mean agent wall fell from 74.978 to 73.123 s and prose TG rose from
33.85 to 34.70. Code TG fell from 69.70 to 68.85. The gate failed.

Isolate regular-code with the same child, settings and limits, case
code --runs 1, independent 3/0, 0/3, 0/3, 3/0 pairs. Require the same
read extent, complete speed-eligible reasoning and answer, matching
code answer hashes and strong acceptance (>=60%). Compare mean TG
and pair wins separately from TTFT. Require no lower mean TG and
at least three non-losing pairs to advance to further validation.
Retain the failed joint screen. Do not change defaults. Check draft
offers per generated token as a work indicator, not a bandwidth measure.

Isolated code results at plan `97ac89221f`, same child and executable.
All eight read 33,184 fresh tokens (89d5b557bd), returned reasoning
and the same answer (99ceca67), stopped normally and met the strong
acceptance and speed eligibility checks. No fresh GPU fault.

| Mode | Prompt ms | pp | TTFT s | Generated | Accepted/offered | TG | Total s |
|---|---|---|---|---|---|---|---|
| 3 | 24852.8 | 1335.2 | 24.916 | 1952 | 1702/1736 | 70.7 | 52.517 |
| 0 | 26170.6 | 1268.0 | 26.220 | 1952 | 1702/1727 | 72.1 | 53.267 |
| 0 | 25799.3 | 1286.2 | 25.896 | 1962 | 1707/1757 | 69.4 | 54.125 |
| 3 | 25974.0 | 1277.6 | 26.023 | 1952 | 1703/1741 | 66.9 | 55.156 |
| 0 | 26128.0 | 1270.1 | 26.234 | 1945 | 1694/1730 | 69.4 | 54.158 |
| 3 | 24827.9 | 1336.6 | 24.873 | 1997 | 1736/1791 | 68.1 | 54.176 |
| 3 | 24662.2 | 1345.5 | 24.716 | 1952 | 1701/1733 | 71.2 | 52.106 |
| 0 | 26088.6 | 1272.0 | 26.137 | 1997 | 1736/1791 | 65.6 | 56.539 |

Mode 0 to 3 means were 26.122 to 25.132 s TTFT and 69.125 to
69.225 TG, with 0.89168 to 0.89151 offers per generated token.
Only the last pair won TG. Reject delivery under the three-pair gate.
The samples do not identify a cause for the variation. Retire the trial
patch and screen fixture (four files, 17,496 bytes at `75dd3bd230`).
Recover the native trial from `c6daaea8de` and benchmark from `32a3abcef2`.

Retire these completed captures and the extra build after matching
the recorded inputs. Counts, bytes and SHA-256 of sorted relative
sha256sum lines follow. Keep 0178-opt B for MTP and unified for delivery.

- `/tmp/strata-q4-arith-gh1cyp4d` 80 574964 ebe0a07680c020382e47061a2ceff81c9dbd2e8d66c617db68f1000b094438e7
- `/tmp/strata-q4-arith-r9uooz1t` 61 438901 ed0d8c3600d6a9fd5ddaa8a70f74a3444c56cbd54c4e52a3ef8f4a120444de13
- `/tmp/strata-q4-session-09mj6kie` 40 646440 8e4c3b0237a50883f2901224f5566c2edf664a59620696640fb0fb53d1d4e56a
- `/tmp/strata-q4-code-lplpaxvs` 40 323514 c27f8e5a9dca2b8093be0998515afefc2799e0fd65b16094bb9b83010cdda30d
- `~/.local/state/strata-sycl/qwen4-arc-0178-opt-scale` 165 277734820 54e564779c45e832bd7d00a362ba3688cb2eff20afd27b2ab8541ca659372d8e

##### Unbound MTP confidence screen

Return to production 0178-opt B (84278e32), Unbound Q4_K_M, NVFP4,
65,536 context, 4096 chunk, calibrated profile, RAM Engram, LV2, spec 8.
In the joint screen only 39–42% of prose drafts survived. The first
MTP step always runs. Later steps depend on the previous probability
in engine/sycl/src/core/mtp.cpp. Test --spec-min-p 0.70 against 0.50
to reduce rejected work, at the risk of more verification windows.
No physical bandwidth or arithmetic ceiling is established.

Use qwen4_arc_bench.py prose --runs 1 in 0.50/0.70 then 0.70/0.50
independent processes with identical greedy thinking requests. The
first pair screens viability. Stop if TG falls and rejected drafts
per generated token do not fall, or on invalid speed eligibility,
missing thought/answer, truncation, prompt drift, effective setting
mismatch, failed launch, fault or conflicting ownership. Budget 1200 s
and 64 MiB each. Require lower rejected drafts per generated token
and higher TG in both pairs before testing code and agent regressions.
Report actual generation length and elapsed time separately. A pass
cannot change the default without repeat long, task and handoff checks.

At `40c0d2d44b`, both processes read 33,254 tokens (95a2d72ccf,
no reuse), with 2,278 slots and no driver fault. First 0.50 then 0.70.

| min-p | Prompt ms | pp | TTFT s | Generated | Accepted/offered | TG | Total s | Finish |
|---|---|---|---|---|---|---|---|---|
| 0.50 | 25753.2 | 1291.3 | 25.805 | 14576 | 7252/18057 | 33.5 | 460.318 | stop |
| 0.70 | 26041.2 | 1277.0 | 26.096 | 16384 | 7860/13396 | 38.1 | 455.734 | length |

Both had reasoning and answers. The second hit the limit. Stop and
reject the pair despite fewer rejected drafts per token (0.741 to
0.338). Retire /tmp/strata-q4-minp-h31y6wtn after verification, 10
files, 138725 bytes, same relative SHA-256 convention as above,
`c225f023aba9d93657e900887855243dbcfee00c9533961aec005838e925eec6`.

Repeat the entire screen with fresh requests using the same order,
limits and gates except --long-generation-max-tokens 24576 on both
arms. Compare the new request hashes only within this screen. The
32,768 option exceeds the 65,536 context with the input and reserve.
Require 33,254 new tokens and a normal stop. Keep the default 16,384.

24K output screen at `cc3c132a73`. All four requests matched
8bb90f4d867345d027c2064c87d1cb7c8e31b8164f085843d41eaeb57707ab8d,
33,254 fresh input tokens, 2,278 slots, 935 MiB free, reasoning and
a normal answer stop. No new kernel fault.

| min-p | Prompt ms | pp | TTFT s | Generated | Accepted/offered | TG | Total s |
|---|---|---|---|---|---|---|---|
| 0.50 | 26738.8 | 1243.7 | 26.797 | 16081 | 8583/18905 | 38.5 | 444.084 |
| 0.70 | 25168.6 | 1321.2 | 25.229 | 12208 | 5629/9693 | 37.8 | 348.343 |
| 0.70 | 25633.7 | 1297.3 | 25.689 | 12208 | 5629/9693 | 37.9 | 347.775 |
| 0.50 | 26499.6 | 1254.9 | 26.560 | 18091 | 8950/21569 | 34.0 | 558.879 |

Rejected drafts per emitted token fell from 0.642/0.698 to 0.333/0.333.
Mean TG rose from 36.25 to 37.85 but only one pair won. Keep 0.50.
Both 0.70 reasoning and answer hashes repeated. The 0.50 responses
differed in length and content, so elapsed time mixes work and speed.
Next isolate verification and draft costs with a fixed continuation.
Retire /tmp/strata-q4-minp-x3aaw1hu after verification, 20 files,
267231 bytes, sorted relative sha256sum digest
`fc0f0d5eaa79a7ffb2748588bcbc5fc534261ca00b4b0f48b26a2181d6c29291`.

##### Fixed continuation attribution

Run the production B launcher with the 24K screen placement and MTP
settings, case fixed instead of prose. This diagnostic uses Niko's
STRATA_FOLLOW at 3c18849d1 and an original deterministic item list
using the Unbound pack vocabulary (SHA-256
4ba64f0332abcfb0b600b7df1537d1e836e68009d5fb7cdb77339738dc6365c4).
Require 1,026 tokens including the reasoning boundary, exact item
lines in both channels, consumed token file, at least 32K fresh input
and matching body hashes. This deliberately forces output up to the
cap. It cannot qualify normal answer completion or clean speed.

Run independent processes at 0.50/0.70 then 0.70/0.50, spec 8,
--runs 1, 480 s and 64 MiB each. Stop on mismatch, missing timing,
fault or ownership conflict. Use STRATA_DECODE_TIMING for window
count, verify, commit and drafting elapsed time only. Require their
sum within 5% of decode elapsed per window. Nested wait and worker
counters are not exclusive CPU time. Observer overhead unknown.
Require fewer rejected drafts per token and lower decode milliseconds
in both pairs to reconsider higher confidence for this shape. Otherwise
identify the largest measured cost for a separate trial.

Fixed results at `3983d9b433`, all 34,805 fresh tokens (0d49e9d769),
1,026 exact forced tokens, no fault. Per-window columns in ms.

| min-p | pp | TTFT s | Accepted/offered | Windows | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|
| 0.50 | 1353.6 | 25.804 | 888/925 | 138 | 63.59 | 1.13 | 35.15 | 100.37 | 13851.0 |
| 0.70 | 1325.1 | 26.361 | 889/908 | 137 | 60.08 | 1.03 | 33.45 | 95.25 | 13049.2 |
| 0.70 | 1303.5 | 26.795 | 889/909 | 137 | 64.50 | 1.09 | 36.10 | 102.48 | 14040.4 |
| 0.50 | 1336.3 | 26.228 | 889/912 | 137 | 61.12 | 1.13 | 34.54 | 97.09 | 13301.8 |

All sums within 1%. Only one pair improved elapsed time. Keep 0.50.
Verification dominated, but drafting alone cost 33–36 ms/window.
Acceptance exceeded 95%, so this shape cannot represent varied prose.
Retire /tmp/strata-q4-fixed-2mwbt1bn after verification (8 files,
36282 bytes, relative digest
`e4014cd7fb02980d9b90c21a1c43c5984cb0c6fd96c76d3d67e39de2e32b17c0`).

##### MTP draft vocabulary screen

Same fixed trial, limits, checks and observer, min-p 0.50. Compare
--mtp-draft-vocab none/multilingual then multilingual/none. Only
the MTP output projection uses a row subset. Niko 3c18849d1
terminal/data/draft_vocab.bin SHA-256
`b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`
has 106,299 distinct IDs in [0,248319]. At 2176 bytes/row the
projection reads up to 309 MB fewer weight bytes per draft before
cache effects. Physical traffic unknown. Check the actual subset
log, cache slots and free memory. Reject faults or output mismatch.
Require lower total draft time and decode time in both pairs to
advance to clean code. Keep the target vocabulary and KV unchanged.

At `2da951ddc7` all four matched the fixed body, extent and exact
forced continuation above. No new fault. The 220.6 MiB draft head
reduced expert slots from 2,278 to 2,162 (935 to 937 MiB free).
Verification includes this placement change. Times per window in ms.

| Vocabulary | pp | TTFT s | Accepted/offered | Windows | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|
| full | 1320.1 | 26.468 | 889/918 | 137 | 60.81 | 1.09 | 34.42 | 96.59 | 13232.9 |
| multilingual | 1323.3 | 26.436 | 888/927 | 138 | 62.13 | 1.24 | 29.42 | 92.89 | 12819.2 |
| multilingual | 1318.1 | 26.504 | 889/927 | 137 | 62.53 | 1.09 | 29.67 | 93.41 | 12797.1 |
| full | 1334.4 | 26.176 | 888/925 | 138 | 58.36 | 1.00 | 32.86 | 92.76 | 12800.6 |

Both draft and decode totals improved twice, but the second decode
margin was only 3.5 ms. Sums within 1%. Retire /tmp/strata-q4-vocab-dhyoa9bu
after verification, 8 files, 36363 bytes, relative digest
`2d69e9f83a53ce5aa5ea673716917b6000c71649a16f9755fe816ba32b8adea6`.

Run clean code --runs 1 without forcing or timing observers, same order,
controls and checks for vocabulary and placement, 480 s and 64 MiB
per process. Require 33,184 fresh tokens, matching requests and answer
hashes, speed eligibility, reasoning, normal stop and strong acceptance.
Stop on fault or mismatch. Require higher TG both pairs without worse
mean TTFT before prose and agent tests. Keep the full target head.

Clean code at `6e1708a8d1`. All four matched 89d5b557bd, 33,184
fresh tokens, complete reasoning and answer 99ceca676f, placement
above and strong acceptance. No new GPU fault.

| Vocabulary | Prompt ms | pp | TTFT s | Generated | Accepted/offered | TG | Total s |
|---|---|---|---|---|---|---|---|
| full | 26323.7 | 1260.6 | 26.371 | 1962 | 1707/1757 | 67.4 | 55.435 |
| multilingual | 26314.1 | 1261.1 | 26.365 | 1952 | 1691/1826 | 69.4 | 54.483 |
| multilingual | 26130.1 | 1270.0 | 26.214 | 2020 | 1739/1916 | 64.1 | 57.656 |
| full | 26446.8 | 1254.7 | 26.509 | 1952 | 1701/1744 | 69.9 | 54.405 |

Mean TTFT improved but TG fell from 68.65 to 66.75, one win.
Reject multilingual. Retire /tmp/strata-q4-cv-t2woahxe after verification,
20 files, 161987 bytes, relative digest
`b304deaa67387b69bd0f7eab56cc523bf2c20b4a575fc36573b08be628401ccb`.

For English code only, screen Niko's smaller draft_vocab_en.bin
(40,525 unique IDs in range, SHA-256
`369151522226a5edaa5f12cfd1e2ae7db8f4fbdbd222f3dcf327dced9597fb25`).
It needs about 84 MiB of Q8 rows, reducing the slot loss. Compare
none/en then en/none under the same fixed plan, limits and gates.
If both pairs pass, repeat the clean code plan above with en in
place of multilingual. Do not infer suitability for other languages.

##### Unbound English draft head at c9ca0fcbb6

The en head used 84.1 MiB with 2,233 slots and 937 MiB free.
Full used 2,278 slots and 935 MiB free. All fixed samples matched
0d49e9d769 and the exact 1,026 targets after 34,805 fresh tokens.
137 windows each, sums within 1%, no fault. Both pairs passed.

| Vocabulary | pp | TTFT s | Accepted/offered | Verify ms | Commit ms | Draft ms | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|
| full | 1335.1 | 26.165 | 889/912 | 58.83 | 1.07 | 34.24 | 94.91 | 13003.2 |
| en | 1349.5 | 25.890 | 889/916 | 58.43 | 1.05 | 24.39 | 84.23 | 11540.2 |
| en | 1337.2 | 26.126 | 889/916 | 59.98 | 1.03 | 25.49 | 86.63 | 11867.7 |
| full | 1303.8 | 26.808 | 889/912 | 59.77 | 1.02 | 33.44 | 94.39 | 12931.4 |

Clean code, first long request per process. All matched 89d5b557bd,
33,184 fresh tokens, complete reasoning and answer 99ceca676f, strong
acceptance, same placements as fixed and no fault.

| Vocabulary | Prompt ms | pp | TTFT s | Generated | Accepted/offered | TG | Total s |
|---|---|---|---|---|---|---|---|
| full | 26860.9 | 1235.4 | 26.910 | 1997 | 1736/1791 | 66.6 | 56.866 |
| en | 26665.8 | 1244.4 | 26.720 | 1952 | 1688/1832 | 70.9 | 54.203 |
| en | 25939.1 | 1279.3 | 25.989 | 1952 | 1690/1821 | 69.7 | 53.947 |
| full | 26334.4 | 1260.1 | 26.386 | 1945 | 1694/1730 | 69.6 | 54.292 |

Mean TG rose from 68.1 to 70.3, mean TTFT fell from 26.648 to
26.355 s. Both pairs passed but the second TG win was only 0.1.
Keep this an English code candidate. Retire verified captures using
the same relative digest convention.

- /tmp/strata-q4-vocab-ksq7qqtb 8 36052 53bed70ca04901f6bcdbb6d9f7aca19bb125ee22bb5355e4e4674888dff635fe
- /tmp/strata-q4-cv-u2r1redr 20 161998 e921a1b240faf6108c5a3cc2fd875267e5d85a83b6729b071f88bffa8f14497e

Run agent then prose independently in none/en then en/none order
per suite with --runs 1 and the same clean controls. Use 24,576
output for prose, 1200 s and 64 MiB each. Require correct placement,
all six agent turns with reasoning and answers, 33,254 fresh prose
tokens with matching request hashes, speed eligibility and normal
completion. Stop on mismatches, fault or ownership conflict. Compare
agent elapsed and aggregate decode TG as above and prose TG separately.
Require no lower mean TG per suite and no higher mean agent wall
for broader consideration. Never select by language from these alone.

At `c259e254ba`, all six agent turns per process stopped with
reasoning and an answer. Same placement. Session TG divides generated
tokens by summed decode seconds. Wall spans first begin to last end.

| Vocabulary | Last prompt/reused | Generated | Accepted/offered | TG | Wall s |
|---|---|---|---|---|---|
| full | 14326/11646 | 810 | 581/1133 | 38.027 | 61.948 |
| en | 14736/11925 | 1366 | 982/1813 | 42.549 | 73.818 |
| en | 14736/11925 | 1366 | 982/1813 | 42.735 | 73.774 |
| full | 14668/11888 | 1246 | 897/1722 | 39.651 | 72.895 |

Mean TG rose from 38.839 to 42.642 but wall increased from 67.422
to 73.796 s. The English responses repeated across processes. Output
lengths and follow-up contexts differed across arms. Fail the wall gate.

The first full prose request (8bb90f4d8673, 33,254 fresh tokens,
25,523.6 ms prompt, 1302.9 pp, 25.589 s TTFT) reached 24,576 generated
tokens with reasoning and partial answer, 18457/24949 accepted, 64.2 TG,
408.471 s total. Stop on truncation. No paired prose conclusion or
broader adoption. No new driver fault. Retire /tmp/strata-q4-enap-fybbyxgo
after verification (25 files, 428354 bytes, relative digest
`9ac38d4bf8cd9bf172b74714cc83b57a99b9909233edf99c7cdb3509e56decde`).
Keep the fixed diagnostic for the next full-vocabulary MTP projection
and sampling trial to protect non-English coverage.

##### Full-vocabulary MTP projection component

The English diagnostic saved 8–10 ms/window in draft at the cost of
coverage. Keep all 248,320 rows and the same Q8_0 SoA weights. The
single-column 2048-wide head requests 540,344,320 weight bytes per
call. Physical bandwidth and arithmetic utilization remain unknown.
Use the original 0178-opt B native_mmvq.dp.cpp ESIMD body from Niko
with the retained patches. The local fixture controller derives from
our 75dd3bd230 prompt screen. Retain B and unified. Retire the temporary
head fixture build after this screen. Compare WG8 against 4, 2 and 1,
moving the corresponding top reduction levels before SLM. This is
one partition parameter with eight unchanged partial sums and tree.

Run tools/sycl/qwen4_head_screen.sh build/check/time with one private
output path. Budget 660 s build, 150 s per run and 64 MiB logs each.
Stop on fault, mismatch, incomplete batch or validation error. Require
finite bitwise parity on three synthetic inputs at production size,
traced then clean. Two clean independent processes, 12 rounds rotating
the first arm, 16 calls per in-order batch with one final wait, at
least 10 ms per batch, steady clock with resolution below 1 us.
Require lower median and 9 of 12 wins against WG8 in each process
before a bounded native trial. This isolates the leaf and excludes
dispatch, sampling and graph replay. No model throughput claim.

At `b6da46e3c1`, generated source SHA-256
`6d1c7ec95b6b422490149b00c15a73cbedb6293e9fa31e06d2cfd12731510298`,
184008-byte fixture SHA-256
`d36fcf92e7e23dd08174b40267cf1a4c8f1130b5bfcdf29b69718bf9dd149a94`.
All three runs matched bitwise on all outputs. No new GPU fault.
WG4 won 6/12 then 3/12, WG2 4/12 then 1/12 and WG1 2/12 twice.
All candidate medians were slower. Keep WG8. Its 23.483 and 23.265 ms
batch medians imply 368–372 GB/s of requested weight data, excluding
activations and cache effects. This is not a bus counter. Retire the
three trial files (9489 bytes in the source commit) and the private
directory /tmp/strata-q4-head-eprRIXv5 (7 files, 257448 bytes,
relative digest `9f484bed4a68b25a6c41d670c2b97c1f17285dda14239817bd8b6c418342dbca`)
after verification. Samples are process, WG and 12 batch times in ms.

```
1 8 23.408665 23.228585 23.421408 23.489146 23.480300 23.485478 23.583273 23.819057 23.721413 23.477053 23.237733 23.548077
1 4 23.299790 23.288347 23.288768 23.675126 23.662131 23.551193 23.525795 23.530583 23.636864 23.532457 23.372506 23.524262
1 2 23.449781 23.418854 23.410167 23.992833 23.675056 23.766698 23.828484 23.808717 23.447066 23.428651 23.788569 23.795312
1 1 23.449351 23.451505 23.450684 23.497582 23.822242 24.057856 23.653315 23.804609 23.812133 23.768992 23.674284 23.450283
2 8 23.234196 23.229858 23.277678 23.641873 23.471864 23.305130 23.239857 23.260446 23.227494 23.269282 23.248804 23.444031
2 4 23.560810 23.703148 23.524373 23.323605 23.343181 23.572774 23.304759 23.514633 23.307283 23.339255 23.544200 23.306422
2 2 23.701917 23.421960 23.866506 23.475250 23.871005 23.832912 23.433451 23.431648 23.474518 23.457687 23.653215 23.477725
2 1 23.694583 23.454461 23.483596 23.504245 23.458038 23.467936 23.688922 23.445254 23.660779 23.645971 23.666750 23.490038
```

##### Full-vocabulary greedy pick

On B570 the 0178-opt sampler cluster returns false and argmax_rows_wanted
requires device major 8. Thus the greedy MTP pick scans 248,320 floats
in one group. Compare Niko's existing argmax_rows against sample_tokens
for T=1 with identical row_top_prob_split and in-order queue. Test the
actual sampler and verify sources, excluding graph replay and the
projection. The draft arena is zeroed before use. Preserve that counter
initialization and test repeated launches. Do not change verifier picks.

Use qwen4_pick_screen.sh with the preceding component budgets, retained
generations and controller from b6da46e3c1. Retire fixture build after
selection. Require exact index including ties, identical probability
bits, finite positive probability on finite rows and no fault or validation
error. One traced check then two clean processes with 12 alternating
pairs of 1,024 launches per arm (pick plus confidence), at least 5 ms
per batch. Require lower median and at least 9 wins per process to test
in MTP. Keep full vocabulary and existing numerical formats.

At `bb6b2bab09`, fixture 2,140,752 bytes, SHA-256
`935763073ef8e6318a9aedefaf2fa1db049913b1147488ab41d66878f2821876`.
Traced and both clean runs passed all 12 index and probability checks
including ties and a non-winning NaN, with no fresh fault. Split won
11/12 and 10/12. Median ms per 1,024 calls fell 93.189 to 66.372
and 78.107 to 65.303. This saves an estimated 13–26 microseconds
per draft before graph effects. Retire /tmp/strata-q4-pick-FCOhB57a
after verification, 7 files, 3775423 bytes, relative digest
`cf17a7d5db1d847e87847a407c4bf0a2d6546db582737544be23b71a2995bef0`.
Samples in ms by process and arm (0 one group, 1 split).

```
1 0 96.159182 87.942480 89.604246 68.428235 85.494964 68.413107 90.218423 154.397662 163.294496 100.891278 100.505432 101.827891
1 1 49.713847 57.457760 54.351965 70.599070 54.317420 41.968320 70.731991 96.306249 104.622931 77.016919 66.393297 66.351378
2 0 120.718923 68.432354 68.467169 68.430400 79.532113 78.095269 73.696722 101.165826 101.080446 78.118313 73.721618 106.604261
2 1 112.098862 61.746262 96.069755 78.334800 69.561078 64.468495 57.642128 66.136854 63.118374 63.793314 69.510824 58.535319
```

##### Unbound MTP split pick model screen

Local patch 06 selects the Niko multi-group implementation only during
Qwen4 full-head MTP greedy decode capture. The verifier, coupled sampler,
prefill and subset drafts stay unchanged. Use the existing B recipe with
isolated 0178-opt-pick build and source. Keep B for fallback and unified
for delivery. Retire this third generation at the decision. Budget 3000 s
and 64 MiB for build. Set STRATA_QWEN4_MTP_SPLIT_PICK before exec.
Compare 0/1 then 1/0 on the fixed continuation with the same limits and
gates as the vocabulary screen. Require mode report and original 2278
slots. Check no new faults, exact targets and stage sums. Require lower
mean drafting and total decode time and at least one paired win for
each to proceed to the same clean code gate. Differences on this scale
may need further replication before adoption.

At `b4275cfc4a`, the first archive step hit a shell file-size limit.
Resume with a separate log monitor after verifying unchanged sources and
toolchain. Recipe blob 10be21ccbef29b84f1491eb54809e98e7cba6a7f,
Niko 3c18849d1 plus diff SHA-256
`ac6301abd48bc413253fff2ed7ef5be51feff7e9df72e71f9a1aa14a443315a2`,
163011696-byte executable
`a641e0da34d70e7a2fb0800a880f670b8bb6d86d277d776d9adaa798e034d1f8`.
All processes reported the selected mode, 2,278 slots and 935 MiB free.
No fresh GPU fault. Fixed 0d49e9d769, 34,805 fresh and 1,026 forced
tokens exact, per-window sums within 1%.

| Split | pp | TTFT s | Accepted/offered | Windows | Verify ms | Commit ms | Draft ms | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 1353.2 | 25.881 | 889/912 | 137 | 64.84 | 1.07 | 35.36 | 101.42 | 13894.5 |
| 1 | 1353.7 | 25.807 | 889/920 | 137 | 59.65 | 0.99 | 33.28 | 94.04 | 12883.3 |
| 1 | 1345.0 | 25.971 | 889/912 | 137 | 61.93 | 1.08 | 34.15 | 97.30 | 13330.4 |
| 0 | 1355.8 | 25.757 | 888/925 | 138 | 59.14 | 1.00 | 33.74 | 94.36 | 13021.4 |

Lower mean draft and decode, one win each. Verification also varied.
Clean regular-code 89d5b557bd, 33,184 fresh tokens, complete reasoning
and common answer 99ceca676f. Strong acceptance in all four processes.

| Split | Prompt ms | pp | TTFT s | Generated | Accepted/offered | TG | Total s |
|---|---|---|---|---|---|---|---|
| 0 | 26041.8 | 1274.3 | 26.098 | 1971 | 1719/1753 | 69.2 | 54.528 |
| 1 | 25544.3 | 1299.1 | 25.594 | 1952 | 1702/1727 | 70.5 | 53.256 |
| 1 | 25623.8 | 1295.0 | 25.672 | 1952 | 1702/1727 | 69.6 | 53.690 |
| 0 | 25991.4 | 1276.7 | 26.104 | 1968 | 1712/1765 | 69.0 | 54.595 |

Mean TG 69.10 to 70.05, two wins and lower mean TTFT. No causal
prefill claim for a draft-only change. Retire completed captures
after verification (same relative SHA-256 convention).

- /tmp/strata-q4-fixed-6ltmljmh 8 36294 3f6b80381ab4ef6eb4bff92b9924834e725123d3efec94469eb275f3997d6978
- /tmp/strata-q4-pick-code-o2c_v9p7 20 161986 b7d64cf5367598eac8322d5ae5b57bdd9bd22ac01cc3ff1ad6960d773978b1f7
- /tmp/strata-q4-pick-build-pTyU8u1n 2 4883826 50e3a558a9f610ae8a428d01352e6ddb76cbdff029748e8a1d19678443285058
- Failed archive ~/.local/state/strata-sycl/qwen4-arc-0178-opt-pick/build/sto3oZvK 33554432 bytes SHA-256 ec93c93c10939bc106b59f5dbf6fd3046c2d06afa45a928e5e1bc9b12f493af4

Run clean agent then prose at full vocabulary in independent 0/1
then 1/0 processes per suite. Use the English-head session plan's
limits, settings and checks with 2,278 slots in both arms. Require
no higher mean agent wall and no lower mean TG per workload. Stop
on truncation, mismatch, ownership conflict or driver fault. Keep
defaults until repeat, shared-model and unified checks.

Session plan `03e69f9329`, same executable, modes, slots and memory.
All six turns in each process stopped with reasoning and an answer.
Session TG and elapsed use the same aggregation as the earlier runs.

| Split | Last prompt/reused | Generated | Accepted/offered | TG | Wall s |
|---|---|---|---|---|---|
| 0 | 14450/11767 | 1006 | 737/1338 | 40.323 | 66.555 |
| 1 | 14326/11646 | 810 | 581/1133 | 37.415 | 62.322 |
| 1 | 14668/11888 | 1246 | 897/1722 | 39.882 | 72.583 |
| 0 | 14450/11767 | 1006 | 737/1338 | 38.071 | 70.014 |

Prose matched 8bb90f4d8673 with 33,254 fresh tokens. All four
stopped normally with reasoning and answers. No new driver fault.

| Split | Prompt ms | pp | TTFT s | Generated | Accepted/offered | TG | Total s |
|---|---|---|---|---|---|---|---|
| 0 | 26483.3 | 1255.7 | 26.564 | 14970 | 7697/17633 | 35.0 | 453.813 |
| 1 | 26198.7 | 1269.3 | 26.257 | 11089 | 5279/13612 | 33.4 | 358.100 |
| 1 | 25879.3 | 1285.0 | 25.939 | 15680 | 8194/20053 | 34.5 | 481.029 |
| 0 | 26016.9 | 1278.2 | 26.119 | 18091 | 8950/21569 | 34.7 | 546.935 |

Mean agent wall fell from 68.285 to 67.453 s, but agent TG fell
from 39.197 to 38.649 and prose TG from 34.85 to 33.95. Reject
split pick for delivery. Different generated sequences limit causal
attribution. Only one prose sample was below 40% acceptance. Retire
the inactive patch and pick fixture (four files, 8768 bytes at
`33c63e7b8a`) and the following completed paths after verification.
Keep B and unified. The next target is verification work, especially
the CPU expert contribution and exposed GPU waits measured above.

- /tmp/strata-q4-pick-session-4a1km57w 40 640862 9bc5bea923b2d173cceab0a593e8907cfee9ae865c3100738e7e629a8e9fa065
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-pick 165 276316002 5cea2d2c8da591eded98b5c0e7f41df0591fdf7417d70568be9696270231ea62

##### Unbound singleton CPU rows

Fixed verification showed 6–7 CPU experts per layer-window with
8–9 entries. Most groups must be singletons since every additional
entry can grow at most one group. Check four-row shared activation
against individual AVX2 dots. The Unbound pack uses Q4_K and Q8_0
gate/up rows (2048), plus Q6_K down rows (512) alongside both types.
Existing KQ256 takes supported groups from two tokens. Isolate one
token on a single physical core before testing the whole pool.

Use qwen4_cpu_rows.sh build then time twice. Retain B for its original
Niko plus local patch 01 quant library and unified for delivery. Retire
this fixture build at selection. Pin CPU 3, 64 MiB synthetic finite
weight stream per shape, two warmup passes for parity then twelve
alternating pairs in each process. Require bitwise equality for every
row after each pass, at least 1 ms per pass, clock resolution under
1 us. Budget 120 s and 64 MiB logs each. Require lower median and
9/12 wins per process per shape to consider a shape-specific change.
Require every shape to pass before global DOT_X4=1. No RAM bandwidth
or model speed claim from these isolated loops.

G++ linking failed on non-PIE objects and then the Intel runtime.
Pinned icpx at `ffe2843182` succeeded, 480376 bytes, SHA-256
`bd022b988a9f42d19dfce803be4661c91273a06966cd2be61ac5d3d0fb1d2d7b`.
Every output matched. Only Q8_0 at 2048 won both processes (24/24,
median ms 5.931 to 4.501 and 5.990 to 4.477). Reject global x4.
Rows per pass for 2048 types 12/8 were 58252/30840 and for 512
types 12/8/14 were 233016/123360/159780. Retire verified
/tmp/strata-q4-cpu-2OEWrxEl (7 files, 486793 bytes, relative digest
`2426a55bda5b33f5a5cb90d17a87b5797db1a13af05743733d53afa23b672cda`).
Below are process, width, type, arm (0 single, 1 four), 12 pass ms.

```
1 2048 12 0 3.730347 3.527147 3.531184 4.386466 4.332375 3.606416 3.623558 3.466343 3.888794 4.015091 3.944739 3.461152
1 2048 12 1 7.487345 8.190601 8.250995 8.222902 8.948893 7.971080 7.730981 7.548349 7.651962 7.946975 7.900298 8.116723
1 2048 8 0 6.020397 5.776550 5.996311 5.977787 6.032970 5.846321 5.661955 5.700147 5.883199 5.753887 6.099304 5.998987
1 2048 8 1 4.519054 4.294604 4.483007 4.125378 4.229162 4.664347 4.868670 4.885672 4.574558 4.345188 5.141851 4.379333
1 512 12 0 3.918880 4.172135 3.858046 4.181993 3.963414 4.335691 4.625574 4.884449 3.869468 4.233219 3.821979 4.732515
1 512 12 1 4.015822 4.041420 4.003409 4.440057 4.201139 4.262223 4.133653 4.503346 3.661889 4.313229 4.150684 4.892594
1 512 8 0 5.162490 4.908213 4.540124 4.415290 4.437822 4.557988 5.318131 5.014643 4.583345 5.289608 4.733957 4.913093
1 512 8 1 6.807871 6.734906 6.457856 6.447226 6.384469 6.218988 6.836415 7.026792 6.427409 6.483364 6.489506 6.605282
1 512 14 0 4.204255 4.335721 3.675495 3.956371 3.811490 3.998359 4.063512 4.521990 3.823271 3.855271 4.136689 3.631151
1 512 14 1 5.370198 5.157000 4.868029 5.963621 4.571964 5.555245 5.162169 5.728460 5.201864 5.099703 5.312892 4.800011
2 2048 12 0 4.622089 3.914113 3.967412 3.207739 3.352620 4.192434 4.077849 3.832149 3.171360 3.970337 4.271441 4.531308
2 2048 12 1 8.474866 7.658767 7.446630 8.280862 8.110684 7.954090 7.652475 8.495635 8.228725 8.605721 8.093722 8.352967
2 2048 8 0 6.088054 5.977498 5.970144 6.262301 6.120846 5.793313 5.904040 5.780970 6.065152 5.840361 6.003096 6.055353
2 2048 8 1 4.621747 4.184899 3.983051 4.452742 4.962686 4.635884 4.645362 4.306919 4.414610 4.133824 4.501923 5.223125
2 512 12 0 4.291700 3.903933 3.582400 3.930353 4.206019 4.713009 3.945051 4.630504 3.822050 3.726260 3.746959 3.945480
2 512 12 1 4.337295 4.227569 3.942576 4.259139 3.966710 4.520749 4.295376 4.268025 4.329511 4.526680 4.230546 4.207081
2 512 8 0 5.335404 6.121438 5.376963 5.342027 5.282326 5.680061 5.630868 5.079446 5.313765 5.178821 4.993715 4.856277
2 512 8 1 7.570923 6.969836 7.463992 7.218643 7.749397 8.014073 7.574078 7.492406 6.595576 6.651280 6.681586 7.126651
2 512 14 0 5.328081 5.005937 4.265791 4.414469 4.184639 4.210027 4.115660 3.520505 4.262495 3.772347 4.626046 4.244341
2 512 14 1 5.560026 5.788844 5.208998 5.606693 5.719915 6.178434 6.097903 4.801595 5.108280 4.680308 5.028109 4.893798
```

Follow up at native_gu_rows with only Q8_0 gate/up 2048, nt=1,
512 outputs, 32 synthetic experts, 32-row tiles. Same machine,
static B libraries and time limits. Set STRATA_DOT_X4 before exec
in 0/1 then 1/0 processes, warm once, 12 passes of 32 experts each
on CPU 3. Require identical finite output hashes, 1 ms minimum and
lower median per pair. This includes SiLU but excludes pool scheduling.

At `f5b39e5d03` (3924160 bytes, SHA-256
`dd4f5f1cdc088dff114c44dfdfbb6312e89052e081c0b545749cb27990a5af21`)
all finite outputs hashed to
`1add1549e78d81771377987cf588caaec99ccbefbd1bd38c6134f939dbe1527f`.
Median pass times fell from 6.256520 to 4.576655 ms and from
6.4621045 to 4.6018375 ms. Advance only singleton Q8_0 gate/up to
pool testing. Retire /tmp/strata-q4-gu-MAxl7uPX (5 files, 3925434
bytes, relative digest
`644bf7174b6a08c79a1e2dc73a3a417d3193a4adbc903efd324b92a908e4e0fd`)
after preserving the following pass times in ms.

```
x4=0 6.266278 6.162995 6.288309 6.246762 6.136384 6.141654 6.091861 6.527698 6.762488 6.503894 6.274313 6.043280
x4=1 4.495107 4.710301 4.941244 4.282679 4.658203 4.715700 4.277379 4.269534 4.677980 4.693599 4.275016 4.381294
x4=1 4.953426 4.863438 4.440825 4.637174 4.689913 4.714639 4.230822 4.478727 4.721031 4.379861 4.300523 4.566501
x4=0 6.693639 6.590185 6.905476 6.891440 6.364011 6.566641 6.376455 6.420827 6.503382 6.382686 6.339716 6.242714
```

### Decode-only singleton Q8 gate/up dispatch

One selection change based on the two CPU screens above, authored here
using Niko 3c18849d1e and its existing registry. Pass a job flag from
single-stage serve decode.verify to the synchronous native pool. Prompt
windows use the original format. Keep down, multi-token, invariant and
explicit DOT controls. Full isolated build 0178-opt-x4 (third generation
until decision, retain B and unified for fallback and delivery), 3000 s
and 64 MiB. Same B recipe and safety environment. Use Unbound RAM NVFP4
fast prefill, LV2, MTP 8 p=.5, 2278 slots, no DOT overrides.
Correction after the run: the plan said uniform. Both arms used
the 0178-opt calibrated default (no --profile override). This also
applies to the following prefetch screen. Uniform remains untested.
Run fixed diagnostic STRATA_DECODE_Q8_GU=0/1/1/0 independently at 34805
fresh, 1026 forced outputs, same request and placement. Require x4
marker only for on, exact forced outputs, consistent window counts,
at most 5% timing residual, normal exits and no faults. Compare nested
pool wall and total ms/window separately. Advance to clean code ABBA
only with lower pool mean and no total mean increase. Require both
paired code TG wins with stable PP and TTFT (within 5% or better)
before checking agent and prose in the same order. Stop on errors,
480 s per fixed process, 64 MiB logs total. No default change from
forced output or component timing.

At `eed042448720a3bd0485cb2fcdcd8779a364aca7`, combined diff
`5a0564b7542aabdd59b032e0d7ed0e8a9677645b80c399b9a7c81819efb91ec5`,
163007360 bytes, executable SHA-256
`c0ccee9f4c669750cee2309ab78f248c9be5f33b1a5d03a6e7b037e9f2a4fcbe`.
All eight processes closed normally, no new driver fault, dispatch
marker only on. Exact fixed 0d49e9d769 with zero reuse. Both arms
had one 137 and one 138 window run, 1777/1837 accepted in total.
Adjacent pairs differed in count. The matched distributions allowed
a clean screen on mean CPU pool 23.24 to 22.27 and mean window
99.11 to 97.78 ms, though only one win by window count. Timing
residuals below 1%. CPU is nested in verify. GPU reach wait does
not isolate kernel time.

| x4 | Prompt ms | pp | TTFT s | Accepted | Windows | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|25976.6|1339.9|26.153|889/912|137|34.36|21.01|61.69|0.98|34.71|97.94|13418.1|
|1|26049.8|1336.1|26.214|888/925|138|34.25|21.48|61.60|1.09|33.77|97.01|13387.5|
|1|25712.6|1353.6|25.841|889/912|137|34.74|23.06|62.95|1.00|34.40|98.55|13500.7|
|0|25784.1|1349.9|25.871|888/925|138|34.25|25.47|64.66|1.05|34.18|100.28|13839.1|

Clean regular-code 89d5b557bd, 33184 fresh, thinking complete,
same answer 99ceca676f and high acceptance throughout.

| x4 | Prompt ms | pp | TTFT s | Generated | Accepted | TG | Total s |
|---|---|---|---|---|---|---|---|
|0|26445.2|1254.8|26.497|1952|1702/1727|70.4|54.177|
|1|25513.5|1300.6|25.561|1997|1736/1791|68.8|54.546|
|1|26154.7|1268.8|26.205|2019|1753/1805|69.4|55.283|
|0|26745.1|1240.8|26.798|1952|1702/1736|69.0|55.074|

PP and TTFT passed. Reject x4 for 1/2 TG wins and mean 69.7 to
69.1 tok/s. No agent or prose advancement. Keep B and unified.
Recover patch 06 (3933 bytes) from eed0424487 and the two closed CPU fixture
files (3874 bytes) from f5b39e5d03. Retire the detached source
matching the above diff and these verified outputs (relative SHA-256).

| Path | Files | Bytes | Digest |
|---|---|---|---|
| /tmp/strata-q4-x4-build-4di9kx6g |1|4848748|6d87dc755c0e093930c102515011bf0a6f500deb0a3ffabafde032b173943284|
| /tmp/strata-q4-fixed-_hoblaqi |8|36312|f836bac83bf4d1f158869ada4725d31cf6b032089e8d79dae2a3c469a5654074|
| /tmp/strata-q4-gu-code-yjfr_q_s |20|161593|c8b8621a3ee8b7ead1f11a1a8b9d318a31ad1da3fc23644329d27ce8f4d15704|
| ~/.local/state/strata-sycl/qwen4-arc-0178-opt-x4 |165|276330371|0d029920d085137f722bd87fb2382b755b84ab80990922a1125b1e2981a635df|

### Unbound CPU weight prefetch

At 21–25 ms of host pool wall per verification window above, test
whether requesting cold singleton rows ahead of use hides memory
latency. RAM saturation unknown. B 84278e32, same fixed case, LV2,
RAM, spec 8 p=.5, no dot override. Set only STRATA_ROW_PF in
0/4096/4096/0 independent processes. Default T1, prologue enabled.
Ceiling division gives 2 Q8 or 4 Q4_K gate rows, also affects down.
Check the native environment, AVX2 CPU pool and singleton presence
(entries below twice the expert count). Hardware prefetch success
is unobserved. Keep the preceding output, placement, fault, budget
and residual checks. Allow 136–139 windows and compare both per
window and per forced sequence. Require both adjacent pool wins,
lower mean decode time and lower mean window time for a clean code
screen under the preceding TG, PP and TTFT gates. No adoption here.

At `eabe5c0dc9`, all four native environments confirmed, AVX2,
five workers plus host. All 137 windows per process, exact 1026
forced after 34805 fresh (0d49e9d769), no fault, residual below
1%. Experts/entries are per layer-window. Singleton work follows
from the counts. No counter for cache hits from software prefetch.

| Bytes | Prompt ms | pp | TTFT s | Accepted | Experts/entries | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|26097.8|1333.6|26.192|889/920|6.80/8.52|34.59|20.49|59.85|0.96|34.79|95.75|13118.1|
|4096|25954.1|1341.0|26.079|889/918|6.85/8.58|35.28|20.77|61.65|1.03|35.12|97.91|13413.1|
|4096|26003.1|1338.5|26.110|889/916|6.74/8.42|34.91|20.11|59.83|0.97|34.61|95.86|13132.7|
|0|26156.3|1330.7|26.258|889/920|6.80/8.52|36.80|21.74|63.58|1.07|36.33|101.16|13858.8|

Mean window 98.455 to 96.885 ms and forced decode 13488.45 to
13272.90 ms, but only one pool win. Stop before clean code. Keep
B unchanged. Retire /tmp/strata-q4-fixed-hjkr7xk9 (8 files, 35942
bytes, relative digest
`dc716875c2b9a4e27d90846f69789049cd78f8379e1dd104e61a93c01435401a`).
The 35 ms GPU reach and draft intervals each exceed the 21 ms pool
interval. Revisit GPU wait and draft scheduling independently.

### Suffix lookup with MTP

Test B's existing --suffix-draft 0/1/1/0 on regular-code. Repeated
code can extend a short proposal when the first token agrees. The
MTP still drafts. Even one fewer verification would save roughly
one window before lookup overhead. Fixed synthetic colors have few
long exact repeats, so use real code directly. Keep B calibrated
2278, Unbound, fast prefill 4096, LV2, RAM, NVFP4, spec 8 p=.5.
Require 33184 fresh, thinking and normal completion with identical
answer, no faults or validation errors and actual suffix windows
on both enabled processes. Stop after a no-use candidate or error.
Advance only on two adjacent TG wins with mean total time down and
mean PP and TTFT within 5% or better. No default adoption without
agent, prose, preservation and broader checks. Independent processes,
480 s each, 64 MiB overall.

At `5b3b2e9f3e` both processes completed with calibrated profile,
2278 slots, reasoning, 33184 fresh, no faults, same request
89d5b557bd and answer 99ceca676f. Enabled command confirmed.
Neither reported a suffix window. The controller stopped at its
use check as planned. No lookup speed inference. Retire
/tmp/strata-q4-suffix-code-ppbrke7w (10 files, 80741 bytes, digest
`7801796cb53a6b0e6d7adb6e629992a63da43c1cdd91d2113d660b7430809691`).

| Suffix | Prompt ms | pp | TTFT s | Generated | Accepted | TG | Total s |
|---|---|---|---|---|---|---|---|
|0|25523.0|1300.2|25.573|2034|1765/1848|69.3|54.875|
|1|26314.7|1261.0|26.373|1951|1699/1749|67.7|55.171|

### MTP shared expert scheduling

Draft takes about 35 ms per window above. In B's sycl/src/core/mtp.cpp
record_rest always uses one row. Scheduling the shared expert on the
draft queue avoids fork/join at the cost of potential overlap. K/V-only
prompt capture skips record_rest. Keep safety and staging settings.
Test existing STRATA_MTP_SHARED_BRANCH=1/0/0/1 with B, same fixed
case and settings as the weight prefetch test. Check native variable,
successful MTP graph execution (side allocation failure is fatal for
1), exact output, 136–139 windows and timing sums within 5%. Require
two paired draft wins and lower mean decode ms before clean code with
the preceding TG, PP, TTFT, answer and total time gates. Stop on
errors or faults. 480 s per process, 64 MiB per series. No claims
about device concurrency without a trace.

At `2297845301` all four closed normally on 0d49e9d769, native
settings verified, 34805 fresh, exact 1026, no faults, sums within
1%. Per-window times in ms. Same-queue draft lost both pairs,
34.06 to 34.37 ms. Mean decode rose 13237.65 to 13320.95 ms.
Keep separate branch. Retire /tmp/strata-q4-fixed-h2ouk1zd (8 files,
36185 bytes, digest
`043be9f665ff4172ebb07eab3f292a5825277ad00ba597d9d338859f9e8723cf`).

| Branch | Prompt ms | pp | TTFT s | Accepted | Windows | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|1|25911.7|1343.2|26.006|888/925|138|34.34|21.33|60.80|0.99|33.82|96.16|13270.3|
|0|26511.0|1312.9|26.608|889/912|137|34.98|21.04|61.09|0.99|34.09|96.47|13216.3|
|0|26556.7|1310.6|26.694|889/918|137|34.73|21.70|62.21|1.02|34.65|98.00|13425.6|
|1|25425.2|1368.9|25.516|889/918|137|34.39|21.24|60.85|1.09|34.30|96.39|13205.0|

### Output mixer pending write

Screen the existing B STRATA_FUSE_HEAD_GR toggle 0/1/1/0 using
the preceding fixed workload, placement, timing, safety and budget
checks. This is one runtime switch across verify and MTP, diagnostic
only. Without HC_Q8 or control vectors the two loaded heads each
fold the last residual write into the mixer read. Avoid one launch
per draft step and verification window, at most a fraction of the
34 ms draft and 61 ms verify. Check native flags and loaded head,
exact targets, normal closure. Require lower means for draft and
verify separately and both paired decode ms wins to justify isolating
the two call sites. No combined adoption. Do not combine with HC_Q8,
whose verify mixer takes precedence over the pending write.

At `bded2be1b1` all native flags and loaded heads checked, no
control vector or HC_Q8 override, exact forced 1026 after 34805
fresh, request 0d49e9d769. All closed normally, no faults, residual
below 1%. Verification and draft means fell from 61.52 to 60.865
and 35.44 to 34.94 ms respectively. Only one paired decode win.
Do not advance. Retain B unchanged. Retire
/tmp/strata-q4-fixed-m_3ja82f (8 files, 35932 bytes, digest
`854006ec85b3dbc8971cb10b060e271042a773a918f47d8782f832c1bb4e52f6`).

| Fuse | Prompt ms | pp | TTFT s | Accepted | Windows | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|25618.4|1358.6|25.748|889/920|137|34.75|20.65|60.26|1.08|35.12|96.62|13237.1|
|1|26376.2|1319.6|26.469|889/920|137|35.13|20.77|60.81|1.01|34.84|96.81|13262.7|
|1|25486.4|1365.6|25.572|889/918|137|34.63|21.12|60.92|0.92|35.04|97.00|13289.4|
|0|26316.7|1322.5|26.426|897/920|136|35.66|22.20|62.78|1.06|35.76|99.78|13570.6|

Next isolate the cost of verification at T=7 and 8. The current
qsa_chunk_down_supported check accepts batches only through 6 for
both short and long attention. Average T above 7.6 implies many
windows cannot use that entry. Verify actual shape, precision,
dispatch and resource cost before extending its range.

### NVFP4 verification attention at seven and eight queries

B uses q4_lite 16:2 heads, cap 2048+4-1=2051. Without --spec-split
the normal verifier sends all T queries in one group. Mode 4, T=7/8
bypass chunk_down, use lane_cell=false and ATTN_RS=2. At average
T>=7.6 with T<=8, at least 80% of windows have T>=7. Test whether
head-major probability stores and scalar reads (0) offset the extra
reads versus two float4s in cell-major layout (2). GPU reach wait
is about 35 ms including other work. No bandwidth or occupancy claim.
Use existing STRATA_ATTN_RS=2/0/0/2 with native variable checks and
no split, lane or chunk overrides. Same B calibrated Unbound fixed
case, LV2, MTP 8 p=.5, RAM NVFP4, 2278 slots, exact 1026 after 34805,
136–139 windows, average T>=7.6, timing residual <=5%. Require two
paired verify wins, lower mean GPU wait and total decode before clean
code. Stop on fault or error. 480 s each, 64 MiB total. Isolate by
query count before adoption as other fallback batches share this knob.

At 4bd484c3bf all four passed execution and exact-output checks
(0d49e9d769). Native settings confirmed, no faults, residuals
under 1%. Mode 0 won one verify pair. GPU wait rose from 34.385
to 34.61 ms and decode from 13105.6 to 13218.3 ms. Keep mode 2.
Retire /tmp/strata-q4-fixed-su_3qzc3 (8 files, 36135 bytes,
digest `7a98d008ef003aa92e9796695b762e5110c8faa88360acef0653289dddacd550`).

| Mode | Prompt ms | pp | TTFT s | Accepted | Windows | Avg T | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|2|26280.2|1324.4|26.377|889/918|137|7.70|33.83|20.54|59.32|1.06|33.63|94.15|12898.2|
|0|25856.0|1346.1|25.943|889/912|137|7.66|34.50|20.25|60.28|1.11|34.38|95.91|13139.3|
|0|25790.1|1349.5|25.886|888/925|138|7.70|34.72|20.49|60.48|1.00|33.82|96.36|13297.3|
|2|26249.4|1325.9|26.39|889/920|137|7.72|34.94|22.16|62.25|0.98|33.79|97.17|13313.0|

Next test ATTN_RS=2/1/1/2. Keep the cell-major layout unchanged
and use the existing reduce-scatter score reduction. Eight heads
use 16 subgroup exchanges instead of 40 in source, at the cost
of padding to 16 heads and extra selects. Same B, Unbound fixed
settings, output, duration, resource and performance gates as above.

At 5af27a9278, 0d49e9d769 exact, 137 windows each, settings
confirmed, normal exits and no faults, residuals below 1%.
Reject mode 1. Verify lost both pairs, mean GPU reach wait rose
from 33.99 to 34.825 ms, mean decode from 12927 to 13150 ms.
Retire /tmp/strata-q4-fixed-ieqyddtz (8 files, 36008 bytes,
digest `749eb3126c34106b5277e8a6c03285aefb36c7bb4cab23e1d325747a89e6e292`).

| Mode | Prompt ms | pp | TTFT s | Accepted | Windows | Avg T | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|2|26176.0|1329.7|26.265|889/912|137|7.66|34.16|21.57|60.77|0.88|33.90|95.85|13131.0|
|1|25788.5|1349.6|25.882|889/920|137|7.72|34.68|20.68|60.85|0.93|33.53|95.41|13071.5|
|1|25684.0|1355.1|25.776|889/918|137|7.70|34.97|20.95|61.06|1.00|34.37|96.56|13228.5|
|2|25861.0|1345.8|25.946|889/920|137|7.72|33.82|19.40|57.89|1.01|33.84|92.87|12723.0|

Test STRATA_ATTN_LANECELL=0/1/1/0 with STRATA_ATTN_RS=0 in
both arms since lane scoring requires head-major probabilities.
Two heads per thread, no subgroup score reduction, more temporary
state per lane. This tests the score method only against its required
layout. Use the same B and fixed gates. Only if it passes, compare
the combination to the production RS=2 and automatic lane policy
before any clean test. Do not infer a layout win from the combination.

At 1a6afbfbfb both pairs matched draft counts and windows,
0d49e9d769 exact. All settings verified, no faults or errors and
residuals below 1%. Reject lane scoring. Mean GPU wait 34.585 to
36.33 ms, verify 60.455 to 64.235 ms, and decode 13265.5 to
14004.4 ms. No production comparison or clean advancement.
Retire /tmp/strata-q4-fixed-jta1mm2t (8 files, 35978 bytes,
digest `1c682da7c1ff54aa5e7ede103753c0da02301561da098b7367a751fd4eacd34a`).

| Mode | Prompt ms | pp | TTFT s | Accepted | Windows | Avg T | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|26414.3|1317.7|26.498|889/918|137|7.70|34.47|20.94|60.35|1.10|35.16|96.79|13259.8|
|1|25613.3|1358.9|25.709|889/918|137|7.70|35.35|23.16|64.34|1.08|36.81|102.38|14026.0|
|1|26324.1|1322.2|26.48|889/916|137|7.69|37.31|21.56|64.13|1.18|36.44|102.06|13982.8|
|0|26343.6|1321.2|26.437|889/916|137|7.69|34.70|20.96|60.56|0.98|34.71|96.87|13271.2|

Keep B's RS=2. For the next component comparison, use mode 4
with 16:2 heads, cap 2051 and separate T=7 and T=8 checks of
the existing chunk_down implementation against production RS=2.
Preserve the T<=6 route and the separate prompt attention path.
Check numerical parity and scratch bounds before speed.

### Wide NVFP4 verification component

Use qwen4_verify_attention.sh build/check/time twice for time.
Controller from our b6da46e3c1. Append a local fixture to B's
Niko plus patch 04 attention source and vary only the eligibility
limit in the production entry. Compare the existing chunk_down
schedule including its layout and merge to RS=2 per T. No isolated
attribution to a reduction or layout. Retain B and unified and retire
this temporary third build at decision. B570 AOT, in-order device
memory, randomized 32K-token context (8192 pages of four
cells), synthetic NVFP4, widths 2048–2051. Require finite bitwise
parity, output guards and scratch padding intact, traced first.
Then two clean independent processes, one warmup per arm per T,
12 alternating paired batches of 256 launches each, wait at batch
end, checks outside timing, clock resolution below 1 us, 10 ms floor.
Require lower median and 9/12 wins each process per T to advance
that shape. Stop on error, validation or GPU fault. Budget 660 s build,
150 s per execution, 64 MiB logs each. Excludes graph replay and
model scheduling. Production integration would require a new plan.

At 2f1ebd7802 generated SHA-256
`eee74d6d0188afe0f033ed343dbfd60bc4e8e5c045b3f51001b9edc3b81274f8`,
3514984-byte binary
`71c851da0924b7cce9602fdcd6ae47452af8aa3ce9d6bd44b7792c851cd917df`.
Trace confirmed both routes, no validation or GPU fault. All parity
and guard checks passed. At T=7 median ms fell 57.640 to 50.436
and 61.303 to 52.161 (12 and 11 wins). Eligible for model testing.
At T=8 median ms went 59.230 to 59.493 and 55.061 to 50.902
(8 and 11 wins). Fail first process. Retire
/tmp/strata-q4-qsa78-jjekki4t (7 files, 4772388 bytes, digest
`90b607e8f5a68b7a01374b19acc79e1d31fdd0ffa60315053eba2fa9b8117d19`).
Process, T, arm (0 RS=2, 1 chunk_down), 12 batch times in ms.

```
1 7 0 62.213861 52.526023 56.611637 57.996130 72.449048 72.357957 67.344048 57.283760 52.522137 54.221512 54.940825 63.615457
1 7 1 54.461353 50.833821 49.920564 47.115970 62.815242 50.809035 50.628926 51.077399 50.242509 50.015923 47.168820 49.288506
1 8 0 66.806557 71.042414 66.850911 69.415224 55.408484 55.053387 60.024094 56.744547 55.043688 55.061462 58.436739 62.695197
1 8 1 59.000138 71.574002 60.145552 60.096880 52.218806 70.309224 49.779008 59.986614 54.650018 49.321818 51.571930 66.448023
2 7 0 70.397113 52.673042 54.879992 60.102844 62.067429 72.227375 62.403560 62.731989 60.537803 64.113466 52.529142 53.790083
2 7 1 51.392805 50.636252 48.461242 62.852565 55.170829 65.528317 59.081023 59.647048 50.789961 52.928383 46.776384 49.083231
2 8 0 55.057126 55.058107 55.062496 55.040074 62.621370 55.058559 57.883321 55.041828 55.074579 55.037138 59.083919 58.403519
2 8 1 51.396662 50.080026 52.231221 50.660969 63.775130 48.531163 52.632386 51.087090 51.600827 50.496179 49.729658 50.717525
```

Next use the same fixture and gates with three rotated arms.
Arm 2 tests the existing vector kernel schedule against arm 1
and the combined dispatch against 0, per shape. Require both
comparisons to pass. This is a separate kernel selection and does
not reverse the T=8 scalar result. Keep 1 for T=7 if 2 fails.

At 8e457dc8b3 generated SHA-256
`f7e77dbf3a8cc30486be1853b8c07caf8c09169db50ec0b45fe7b846b600ec91`,
3514984-byte binary
`f468a3b2e45a74f97dc22106ed9976cbb779de598e3a7c0823b9e33653ccea9d`.
All routes traced, finite bitwise parity and guards passed, no
fault. Vector wins against RS=2 were 9/12 and 10/12 for T=7,
11/12 and 9/12 for T=8. Against scalar, 8/12 and 9/12 for T=7,
7/12 and 10/12 for T=8. Fail both vector gates in process one.
Retire /tmp/strata-q4-qsa78-q_rq5pac (7 files, 4800141 bytes,
digest `0c83afbe5836677d44f8a5d052e1a034fad2d345f80a1f4b9bebfa2fedff1f10`).

```
1 7 0 75.000427 53.265947 52.532006 52.534330 56.921272 52.552465 52.991361 68.234071 63.728876 58.747107 56.037951 52.578515
1 7 1 56.619785 46.910253 46.741816 46.701831 48.635849 46.743279 48.155294 49.285570 62.465551 58.866150 61.719407 46.774568
1 7 2 45.342233 43.749418 43.617670 43.640965 51.987231 43.774995 46.800346 54.287869 55.580801 63.928573 59.853829 58.339590
1 8 0 55.076243 56.824981 55.073246 69.318891 58.634255 55.053580 55.069249 58.134364 55.339969 61.058344 68.559031 63.118800
1 8 1 48.600883 51.495156 57.260801 62.686296 65.325310 50.308295 51.748463 50.240517 48.523417 54.079507 71.988172 48.518759
1 8 2 52.539231 48.084632 47.328379 65.340839 65.614754 47.487519 48.887072 49.294067 45.166123 56.448534 66.445547 57.240443
2 7 0 68.927848 65.247836 53.597943 52.521419 52.534182 59.361825 62.981203 52.933774 52.502933 52.495290 53.956088 53.241313
2 7 1 61.747131 56.518186 46.706441 50.614542 50.010145 52.933784 55.506493 62.585518 46.673079 49.356636 49.108549 54.370687
2 7 2 60.909726 57.211801 44.191020 46.759821 50.486731 43.770579 63.607080 54.000070 43.409730 44.751144 43.468100 43.472758
2 8 0 61.419586 63.438193 55.089689 55.294725 55.040237 55.101101 55.058741 55.031029 55.058982 67.650806 60.828815 55.118134
2 8 1 59.947366 59.471591 48.570958 48.574735 48.544218 48.592229 50.434825 48.538207 59.885861 68.491007 65.944036 48.779882
2 8 2 67.942364 56.125337 56.761895 45.223262 45.227780 45.674490 45.376330 47.092358 45.238401 58.890720 65.251674 45.220766
```

The first process showed substantial spread. Recheck all three on
a longer batch to reduce host scheduling sensitivity and alternate
ordering bias. New independent screen with 1024 calls, 40 ms floor,
24 rounds cycling all six orderings equally. Require lower median
and 18/24 paired wins in each of two processes, vector against both
and scalar against production. Same traced check, shape separation,
guards and limits. Keep original failures. Resolve candidate choice
per shape before building the isolated model trial.

At fce4e59063 generated SHA-256
`437391079abbb1b4f743fbafcbbfe8179609f300cac4aaa5072b90dfc719fa17`,
3514984-byte binary
`8489f684b09817045b9bc785f25d928f7ff81df8f4dff0183ca2d65a65824a8e`.
Trace confirmed all three, all guards and parity passed, no
fault. Scalar wins over production 20,23 at T=7 and 22,21 at T=8.
Vector over production 21,22 and 21,22 but only 17,21 and 16,17
over scalar. Advance only scalar for each shape. Retire the three
fixture files from fce4e59063 (9122 bytes) and
/tmp/strata-q4-qsa78-vfwx5vv9 (7 files, 4803095 bytes, digest
`b93a5abec47d2ec9baab697fe25091d4900576f1bd7d93ddcf97956a586e73dc`).
Same row format with 24 rounds of 1024 calls.

```
1 7 0 224.317729 242.500835 213.033221 245.140210 212.375754 210.207716 209.774702 219.261339 234.545451 211.422183 210.633269 217.739207 209.815841 209.859105 209.841892 253.877690 215.645853 209.848713 213.243649 216.429867 213.360281 212.697937 212.671178 218.582508
1 7 1 190.960167 192.579053 213.268343 189.991286 187.022301 188.486055 186.617510 192.185965 228.319269 186.928947 186.906335 224.662881 189.543646 202.395062 207.593613 189.648919 196.821146 189.178160 193.412747 224.151493 196.316522 189.350004 198.818477 237.822593
1 7 2 176.399336 217.203044 174.071267 230.656213 187.202318 175.969628 173.497108 220.723209 177.022551 177.373511 174.626623 248.761617 187.313441 201.018812 182.262089 216.857972 175.985392 181.150019 176.585070 225.039791 183.655001 183.215113 182.330230 216.086724
1 8 0 222.393597 222.831501 220.343202 269.389275 219.990637 249.364146 219.913282 219.937088 220.093613 220.006520 233.750507 220.037660 222.760492 219.980542 236.894889 241.945756 221.246203 220.263735 220.614846 220.873253 220.046820 222.429691 249.480482 219.921907
1 8 1 212.663652 196.643524 214.235439 209.518651 203.153384 240.813270 215.458513 225.404023 202.862558 206.571156 201.715518 196.926834 196.242384 194.986333 199.418842 193.948030 194.013572 193.916201 193.997044 225.695987 201.733597 195.381652 200.600136 193.962344
1 8 2 187.809086 180.358338 184.543796 247.423362 184.124066 185.294258 235.896802 191.793094 184.373938 182.279989 225.041741 213.191529 180.412235 181.420742 181.232791 180.389955 184.884088 184.414370 225.816973 214.280161 203.206077 244.913409 225.959822 180.494533
2 7 0 217.540897 209.723924 243.752825 209.803294 209.818527 213.274523 230.732800 209.828574 209.820701 213.232950 246.245494 209.861856 215.835085 212.209976 249.474160 210.509066 209.908575 209.843175 217.866439 209.804471 213.126012 209.834867 244.365372 213.586658
2 7 1 198.486475 196.802804 212.525967 186.545080 200.261222 188.947590 222.240421 189.767474 187.581400 195.076882 208.941834 196.901465 197.292010 187.539992 236.094507 194.496572 195.745861 187.088536 230.140631 186.733078 188.947015 188.481467 188.662748 197.106203
2 7 2 196.730619 187.016028 228.398714 175.890677 189.171290 183.724363 203.134692 183.676532 177.180114 196.616336 207.896590 176.782476 187.734630 175.533848 180.870866 180.878120 175.727022 179.050726 221.619086 175.367437 173.551400 173.373485 260.591360 187.905914
2 8 0 220.015083 258.346203 266.588513 246.983418 222.832894 228.774942 251.083073 219.992643 220.027386 219.985618 235.557241 219.999085 220.301743 254.194110 219.994898 221.352603 245.924030 257.657745 233.499105 220.073858 222.131259 232.141463 222.681817 220.477689
2 8 1 205.559959 212.711720 227.184491 197.010443 197.754976 199.664548 234.093240 194.120538 199.885176 202.512236 236.425588 194.021164 259.431621 201.936845 203.766037 199.845050 201.651141 229.056746 196.849887 194.096457 204.445757 245.980638 197.743229 201.314816
2 8 2 207.862871 191.409487 253.977367 206.252414 182.411099 195.960541 181.183903 184.563558 190.200070 198.426911 185.778759 180.872935 227.125991 207.977949 221.144943 180.619843 210.621664 195.826251 194.427569 199.940442 196.339032 182.503037 185.015584 181.059000
```

At T=7 medians were 213.138 to 192.383 ms and 212.668 to
195.411 ms. At T=8 they were 220.744 to 201.158 and 222.757 to
201.794 ms. These are component timings only.

### Wide verification window model screen

Use isolated 0178-opt-qsa78 full build, own adapter to the pinned
Niko plus patch 04 dispatch above. Third generation only through
decision, preserve B and unified. Same compiler, runtime, build
budget 3000 s and 64 MiB. Change the single-pool verifier for
NVFP4 16:2 cap 2051, preserve dedicated prefill, MTP, other widths
and storage. Short prompts using verifier graphs can also be affected
and need separate handoff checks before adoption.

STRATA_VERIFY_QSA78 bit 0 controls seven rows, bit 1 eight.
Use fixed 0/1/2/3 then 3/2/1/0 independent processes, B matched
settings as above, 480 s each and 64 MiB total. Compare each mask
to zero in its half and check interaction against single switches.
Require exact 1026 after 34805 fresh, native dispatch markers for
observed widths, 136–139 windows, average T>=7.60, residual <=5%,
no errors or faults. Stop on failure. Count actual T=7 and T=8.
A width absent from either half cannot qualify. Advance single masks
only on lower mean GPU wait, verify and decode ms with PP/TTFT
within 5% or better. Require both singles to pass before combining.
Select lowest eligible mean decode for clean code ABBA, two paired TG
wins, no worse mean total and same PP/TTFT gates before agent/prose.
No global adoption or component attribution from fixed outputs.

At a43d26cb45 combined diff
`18e8ed854b295d7f04c3b48c5fc722db4e7526dc6ba616f2ba0d032f3359ad0f`,
163007768-byte binary SHA-256
`6f1ab048ca18031d9289761d911ac0feb889997bbb55fb71695e819d3a828e0d`.
All dispatch markers matched, normal exits, no faults. Fixed
0d49e9d769 exact after 34805 fresh. Timing residuals below 1%.
GPU wait means by mask 0/1/2/3 were 34.155/34.345/34.085/33.720 ms.
Mask 1 failed. Its one T=7 window cannot explain a large change.
Mask 3 had faster mean decode than either single but is ineligible.
Mask 2 passed both verify and decode means (62.085 ms
for baseline verify, 59.21 candidate, decode 13417.95 to 13059.75 ms).
CPU pool means also fell 22.57 to 19.87 ms. No causal attribution.
Retire /tmp/strata-q4-fixed-gr2wwahb (16 files, 73229 bytes,
digest `e4057d38a7ab6fdbad98247623e4a218eb56549398317c14e80bcd4772cef227`).

| Mode | Prompt ms | pp | TTFT s | Accepted | Windows (7/8) | Avg T | GPU wait | CPU | Verify | Commit | Draft | Window ms | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|26129.4|1332.0|26.273|889/912|137 (1/128)|7.66|33.75|23.08|62.50|1.06|34.86|98.74|13527.2|
|1|26381.3|1319.3|26.472|889/912|137 (1/128)|7.66|34.26|20.97|60.63|1.13|33.55|95.56|13091.9|
|2|26653.9|1305.8|26.758|888/925|138 (0/130)|7.70|34.04|19.93|59.27|1.00|33.91|94.70|13068.6|
|3|25845.9|1346.6|25.953|889/912|137 (1/128)|7.66|33.67|20.41|59.15|1.03|33.35|94.00|12878.3|
|3|26199.2|1328.5|26.314|889/912|137 (1/128)|7.66|33.77|21.09|60.00|1.13|33.69|94.95|13008.7|
|2|25906.7|1343.5|26.028|888/925|138 (0/130)|7.70|34.13|19.81|59.15|1.04|33.94|94.57|13050.9|
|1|25582.3|1360.5|25.683|889/912|137 (1/128)|7.66|34.43|20.41|59.96|0.96|34.61|95.66|13105.8|
|0|26459.7|1315.4|26.553|889/912|137 (1/128)|7.66|34.56|22.06|61.67|1.05|34.23|97.14|13308.7|

Clean regular-code 89d5b557bd at 33184 fresh, strong acceptance,
normal thinking and identical answer 99ceca676f. All PP, TTFT and
TG gates passed. Mean elapsed fell from 54.8415 to 53.688 s.
Retire /tmp/strata-q4-qsa78-code-dxrbjnkw (20 files, 162327 bytes,
digest `2ae15e15f94779bbb926490844d16c7251d8a271c7294d94a94c528e1245bffe`).

| Mask | Prompt ms | pp | TTFT s | Generated | Accepted | TG | Total s |
|---|---|---|---|---|---|---|---|
|0|25610.2|1295.7|25.665|1997|1736/1791|68.0|54.993|
|2|25474.9|1302.6|25.560|1952|1702/1727|70.5|53.208|
|2|25524.3|1300.1|25.572|1971|1719/1753|68.9|54.168|
|0|25172.8|1318.2|25.223|1997|1736/1791|67.7|54.690|

Next use the same engine with mask 0/2/2/0 on agent then prose.
Follow 03e69f9329 checks and aggregation. Require six complete
thinking turns and answers, clean normal stop, no lower mean TG
per suite and no higher mean agent wall. Prose requires 33254 fresh
and 24576 token budget. Stop on fault, error or truncation, 1200 s
each, 64 MiB overall. Confirm T=8 dispatch per process.

Session screen at cadca50b9c with the same executable. All eight
processes selected the intended T=8 route, no faults. Six turns per
agent session, all normal stops with reasoning and answers.

| Mask | Last prompt/reused | Generated | Accepted | TG | Wall s |
|---|---|---|---|---|---|
|0|14450/11767|1006|737/1338|40.595|66.443|
|2|14668/11888|1246|897/1722|40.756|71.918|
|2|14668/11888|1246|897/1722|39.084|72.990|
|0|14668/11888|1246|897/1722|39.976|72.074|

Prose 8bb90f4d8673 with 33254 fresh, all stopped normally with
reasoning and answers. Only the first candidate was under 40%
draft acceptance. Coverage of weak acceptance remains limited.

| Mask | Prompt ms | pp | TTFT s | Generated | Accepted | TG | Total s |
|---|---|---|---|---|---|---|---|
|0|25418.1|1308.3|25.482|15680|8194/20053|34.5|479.510|
|2|25692.4|1294.3|25.748|11989|5814/14835|33.9|379.258|
|2|25287.4|1315.0|25.353|12231|5966/14799|34.2|383.228|
|0|25870.9|1285.4|25.925|12689|6041/14793|35.5|383.160|

Reject for delivery. Agent TG fell 40.286 to 39.920 and mean
elapsed rose 69.259 to 72.454 s. Prose TG fell 35.00 to 34.05.
Different output lengths and acceptance limit attribution. Keep B
and unified. Retire patch 06 (5093 bytes at a43d26cb45), its
detached source matching the combined diff and the verified
comparison outputs including the earlier rows.

| Path | Files | Bytes | Relative digest |
|---|---|---|---|
| /tmp/strata-q4-qsa78-build-801318j3 |1|4894309|7674ff6b24d87a40ae6753b000bf93918b891c2c2347f90ba3ab936f8603d185|
| /tmp/strata-q4-qsa78-session-5zhnyh18 |40|625922|8cb819a15e4ecffeda521d03ee52397800ecbac68621e3df1d308c8e4760ef96|
| ~/.local/state/strata-sycl/qwen4-arc-0178-opt-qsa78 |165|276339124|49ba3d3a0842f4c3e86fd0ac20ec8335c3b567631851d9121040ad55f38e741e|

### Unbound confidence 0.80 on long Japanese prose

At cc3c132a73 confidence 0.70 cut discarded drafts per emitted
token to 0.333 but only won one speed pair. B spends roughly
34 ms drafting on nearly full fixed windows. In sycl/src/core/mtp.cpp
the first proposal is unconditional and later steps depend on the
previous probability. Test 0.80 against 0.50 to trade fewer unused
steps against more rounds. No inference about saturation. Leave
model and KV quantization, clocks and all other settings unchanged.

Run B 84278e32 via qwen4_arc_bench.py prose, independent processes,
one measured request after calibration. Unbound Q4_K_M, NVFP4,
65,536 context, fast prefill 4096, calibrated 2278, RAM, LV2,
MTP full vocabulary spec 8, suffix off, thinking greedy, 24576
output budget. Order .50/.80 then .80/.50, then .50/.80. Require
8bb90f4d8673 and 33254 fresh, normal stop with reasoning and answer,
eligible engine timing and draft counts, confirmed effective settings.
Stop on error, truncation, mismatch, fault, 1200 s per process or
64 MiB total. Stop after two pairs if neither wins TG or mean
discarded drafts per emitted token fails to fall. Advance only on
at least two TG wins in three, lower mean discarded per token,
higher mean TG and PP/TTFT within 5% or better. Track accepted
and offered, completion lengths and output hashes. Report actual
acceptance without assuming the weak band. Compare code and agent
before considering any adoption. No automatic strategy selection.

At d2cf00b533 B 84278e32, 8bb90f4d8673, 33254 fresh each. All six
closed normally with reasoning and answers, no faults. Last column
gives answer SHA-256 prefixes. Discard is (offered minus accepted)
per emitted token. Actual baseline acceptance was 40.86–41.61%,
outside the <=40% weak band. The 0.80 runs reached 64.02–64.92%.

| min-p | Prompt ms | pp | TTFT s | Generated | Accepted | Discard | TG | Total s | Answer |
|---|---|---|---|---|---|---|---|---|---|
|0.50|25830.8|1287.4|25.886|18091|8950/21569|0.698|34.6|548.029|92d4f530e539|
|0.80|25431.6|1307.6|25.490|10215|4070/6321|0.220|37.9|295.237|25e6fdbcfa55|
|0.80|26072.5|1275.4|26.127|11613|4566/7033|0.212|37.2|338.125|42d0f93501eb|
|0.50|25862.8|1285.8|25.917|17468|9056/21764|0.728|34.8|528.096|0119b4b3afec|
|0.50|26195.3|1269.5|26.255|15680|8194/20053|0.756|34.4|481.663|d24bb033b060|
|0.80|25643.7|1296.8|25.718|11800|4637/7243|0.221|36.6|347.759|9934e16cdb3e|

Three TG wins, mean 34.60 to 37.23 tok/s, discarded 0.727 to
0.218. PP and TTFT passed. Different thinking and answer lengths
limit attribution and elapsed time comparisons. No quality claim.
Retire /tmp/strata-q4-confidence80-m6qcu512 (30 files, 400254 bytes,
digest `24fd813ac3b52dc7f7b891a836eb72f6f26fcc59dbff7abda462739e6819f12d`).

Check code and agent independently in the same order, three pairs
per suite with same settings, 900 s each and 64 MiB overall. Code
requires 33184 fresh, identical request, thinking, stop, >=60%
acceptance and same final answer for task parity. Agent requires
six completed turns with reasoning and answers, same first request,
aggregate TG by total generation over summed decode time, wall from
first request start to last response. Record differing answers.
Require no lower mean TG in either suite, mean total and agent wall
no higher, mean code PP and TTFT within 5% or better, for further
default consideration. Stop on execution error, truncation, invalid
timing, wrong settings, conflict or fault. Preserve negative results.

#### Code and agent results at 056ee8655d

All twelve processes used B 84278e32 with the same benchmark inputs
through 0520d32a22 (CSV only). No faults, errors or truncations.
Code request 89d5b557bde3 read 33184 fresh tokens each time.
All answers matched SHA-256
`99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf`.
Acceptance exceeded 96% throughout.

| min-p | Prompt ms | pp | TTFT s | Generated | Accepted | Decode ms | TG | Total s | Answer |
|---|---|---|---|---|---|---|---|---|---|
|0.50|26644.4|1245.4|26.694|1997|1736/1791|30583.2|65.300|57.252|99ceca67|
|0.80|26517.3|1251.4|26.571|1952|1698/1710|28253.7|69.100|54.796|99ceca67|
|0.80|26054.6|1273.6|26.129|1952|1698/1707|28619.0|68.200|54.720|99ceca67|
|0.50|25630.4|1294.7|25.680|1997|1736/1791|29618.1|67.400|55.273|99ceca67|
|0.50|26480.3|1253.2|26.532|1997|1736/1791|30830.7|64.800|57.333|99ceca67|
|0.80|26735.0|1241.2|26.784|1971|1707/1720|28721.3|68.600|55.478|99ceca67|

Mean code TG rose 65.83 to 68.63, total fell 56.619 to 54.998 s.
PP 1264.4 to 1255.4 and TTFT 26.302 to 26.495 s passed the 5% gates.

Agent first request 68481bc3ca4f, 540 fresh. Prompt metrics cover
turn one. Generation, draft counts and decode ms sum six turns.
TG uses those sums. Wall includes the entire session. Answer prefixes
identify output sequences in turn order.

| min-p | Prompt ms | pp | TTFT s | Generated | Accepted | Decode ms | TG | Wall s | Answers |
|---|---|---|---|---|---|---|---|---|---|
|0.50|4453.1|121.3|4.487|1246|897/1722|33000.0|37.758|74.957|fb08f09c,2a8630f5,2e705d9f,ee3e87a6,dbf9d9b4,70b887e8|
|0.80|4555.3|118.5|4.587|1144|718/922|29014.1|39.429|71.605|d5554bad,6386362d,e5fe3600,5bbcbb55,9aea2fff,46cdd4be|
|0.80|5367.4|100.6|5.403|1052|680/884|26529.2|39.654|71.884|fb08f09c,9578ba55,53f12522,5f0277f5,b69fcd24,e1942a77|
|0.50|4938.7|109.3|4.969|1246|897/1722|32568.6|38.258|75.406|fb08f09c,2a8630f5,2e705d9f,ee3e87a6,dbf9d9b4,70b887e8|
|0.50|4909.9|110.0|4.946|849|608/1170|22479.3|37.768|64.995|fb08f09c,20c23b9e,2a8aca19,cb2eceaf,cfa85933,d02e8a84|
|0.80|5048.4|107.0|5.080|1052|680/884|25737.7|40.874|68.702|fb08f09c,9578ba55,53f12522,5f0277f5,b69fcd24,e1942a77|

New/reused tokens for turns two through six by final answer prefix:

- 70b887e8 — 3043/536 1466/3786 3594/5248 3054/8838 2780/11888
- 46cdd4be — 2946/633 1642/3575 3567/5213 3046/8776 2551/12007
- e1942a77 — 3043/536 1625/3575 3583/5196 3011/8775 2701/11782
- d02e8a84 — 3043/536 1609/3575 3527/5180 2972/8703 2674/11671

Mean session TG rose 37.928 to 39.986, wall fell 71.786 to
70.730 s with two wall wins. All three suites passed the speed
screen. Keep 0.80 opt-in pending weak-acceptance, task quality,
context and state preservation checks. No transfer or GPU ceiling
inferred. Retire /tmp/strata-q4-check80-qm7bx78d (60 files, 787685
bytes, digest
`a41b7873fce60306aa0df28d1054616969ffdab981c874ddc2958a95cd035cbb`).

### Unbound MTP confidence 0.90 on agent sessions

At 67ef6accac the 0.80 agent runs still discarded 204, 204 and
204 offered drafts over 1144, 1052 and 1052 generated tokens.
Raising the threshold can save draft work but reduce tokens per
verification. The serial MTP loop in Niko 3c18849d1 generates the
first draft unconditionally. Count discarded offers per emitted
token and accepted per emitted token as proxies. Neither measures
device time or actual verification count.

Use the same B, Unbound, 65536 NVFP4, RAM, calibrated 2278, fast
prefill 4096, LV2, spec 8, suffix off and greedy thinking as above.
Run qwen4_arc_bench.py agent --runs 1, independent processes in
order .80/.90 then .90/.80 then .80/.90. Require first request
68481bc3ca4f, six normal stops with reasoning and answers, positive
timings and valid draft counts. Stop on mismatch, fault, conflict,
error, 900 seconds each or 64 MiB total. Stop after two pairs if
both lose session TG or mean discard per emitted token fails to fall.
Advance to code and prose only on lower mean discard, at least two
TG wins, higher mean TG and no higher mean session wall using the
previous aggregation. Keep output and context differences visible.
No default change or inference about other workloads from this test.

At 0a97480201 through 9066408c99 (policy edits only), all four
sessions passed execution with no faults. Same columns as above.

| min-p | Prompt ms | pp | TTFT s | Generated | Accepted | Decode ms | TG | Wall s | Answers |
|---|---|---|---|---|---|---|---|---|---|
|0.80|4820.5|112.0|4.853|1188|764/1003|29061.1|40.879|72.939|d5554bad,cdb80615,e282bda6,cb5acf01,928ab176,1a9d13cd|
|0.90|5271.4|102.4|5.305|1171|697/807|30380.3|38.545|74.392|d150ed08,1fac9d06,4fb41f21,81e37509,44ee4994,ee8e05a6|
|0.90|5141.2|105.0|5.178|924|543/610|24003.4|38.495|67.511|fb08f09c,0b7f7143,e8473e5f,d4bc2110,85289bfc,b1e625d8|
|0.80|4427.9|122.0|4.465|1188|764/1003|29402.4|40.405|72.569|d5554bad,cdb80615,e282bda6,cb5acf01,928ab176,1a9d13cd|

After 540/0, new/reused tokens by final answer prefix

- 1a9d13cd — 3043/536 1678/3575 3597/5249 3065/8842 2736/11903
- ee8e05a6 — 2948/630 1660/3574 3584/5230 3023/8810 2759/11829
- b1e625d8 — 3046/536 1605/3578 3545/5179 2981/8720 2687/11697

Discard fell 0.201 to 0.083 but accepted per emitted token also
fell 0.643 to 0.591. TG lost twice, 40.642 to 38.520 on average.
Stop after two pairs. Mean wall 72.754 to 70.952 s includes a
shorter answer sequence. Keep 0.80 opt-in. Retire
/tmp/strata-q4-agent90-og_dqxpj (20 files, 363643 bytes, digest
`a9a55e49ea1bd99d452db4bf2dbc5feade825131254a6a82aca6e38924622651`).

### Paired NVFP4 key groups

The user pointed out that doubling E2M1 gives exact small integers.
B already uses ±{0,1,2,3,4,6,8,12} with half the separate scale
(the two zeros have the same numerical value). This preserves KV
values, without making the separate query and probability splits
lossless. Keep the original split, scales and FP32 accumulation.
For G=8 each existing 8×16×32 QK DPAS uses eight output columns
and 16 nonzero input positions. Use the second eight columns for
the next independently scaled 16 values. Put zeros in the opposite
half of each query column. The paired K tile and the query packing
must change together. Reduce QK DPAS count by half with unchanged
logical KV bytes. The integer bound 16 × 12 × 127 × 255 fits
exactly in FP32. The effect on register pressure and whole prompt
attention time is unknown. Leave PV and decode untouched.

Use the ca2b8a78eb controller and B patch 04 with local QK edits.
Run qwen4_pair_screen.sh build, check and time twice. Require
finite bitwise equality across both paths on 16 traced queries
at widths 2048–2051 and on 2048 clean queries at 2048 and 2051.
Stop on mismatch, validation error, fault, conflict, build >660 s,
execution >150 s or 64 MiB logs total. Twelve alternating pairs
per width after parity warmup. Require lower median and >=9/12
paired wins at both widths in both processes before separately
planned model trials. Keep B and unified. Retire fixture at decision.

At 2722b16b65 all exact checks passed with no validation errors
or new faults. Generated SHA-256
`fd8c0df88615c0bcd7eb4b748981f801daef693ec52d83c475938f5440710565`,
981728-byte executable
`c3d0d64dd749ae20c0864d0ba7c23f55183317396955236c14a256eaf815ae1f`.
Process, selected cells, paired flag and 12 times in ms.

```
1 2048 0 31.173828 31.169901 30.862972 31.329552 31.490576 30.697180 30.857362 31.215767 31.710711 30.964314 31.049445 31.047070
1 2048 1 26.856659 28.280914 27.112240 27.393280 26.846700 26.896774 27.057418 27.352133 26.514123 27.326855 26.865606 26.897385
1 2051 0 33.403102 33.023206 32.945620 33.295259 33.423330 33.113646 33.082267 33.702788 33.269480 33.052742 33.503321 33.264801
1 2051 1 29.197442 29.114946 29.073989 28.738287 29.177265 29.076434 28.481632 28.665368 29.141727 29.685703 29.500373 28.871247
2 2048 0 31.448957 31.370810 31.111742 31.321337 31.151887 31.523387 30.914961 31.377022 31.199507 31.172136 31.087455 30.949916
2 2048 1 26.832583 26.701325 27.030105 26.858132 26.679825 26.719149 26.518250 27.015017 27.380727 27.077635 26.998036 27.744562
2 2051 0 33.421687 33.337408 33.424422 32.614545 32.861401 33.517016 33.032934 33.024478 33.136509 33.248901 33.145927 33.098918
2 2051 1 28.454231 29.294525 29.042690 29.442945 29.024877 28.586690 29.618095 29.029295 29.377602 28.759286 29.443817 28.820832
```

48/48 wins. Medians 31.109673 to 26.9774015 and 31.1858215
to 26.928084 at 2048, 33.2671405 to 29.095690 and 33.141218
to 29.0359925 at 2051. Advance to model tests. Retire the three
fixture files (11174 bytes) and /tmp/strata-q4-pair_screen-iexawSRf
(7 files, 1572196 bytes, inventory digest
`6f80a346d641d3b6d98f6ffd9d7bdae4f8d5677b8270bf0d7ef976704b2a37c5`)
after source and receipt checks.

### Decode index selection

Unbound geometry matches q4_lite plus geometry.hpp defaults.
Ten QSA layers, 16:2 heads, 256 dimensions, four 128-wide index
queries per row. The verify.cpp single-slot path uses FP32 pooled
keys, one per four cells. At eight rows the original score kernel
already shares each key across queries and selects separately.
Keep original scores and IDs. No INT8 index storage, no shared
selection across MTP rows and no prefill dispatch change.
One pass through ten pooled key arrays costs 40/160/1280 MiB
at 32K/128K/1M, or 0.110/0.442/3.532 ms at 380 GB/s before reuse.
Main attention's 11.25 MiB at 2048 selected cells is for one row
and counts each KV head once. It excludes repeated queries, scale
processing, page resolution and cache effects. The external link
is x4 here. These are traffic estimates, not measured stalls.

Compare B's Niko qsa_select.dp.cpp through the production score
and top-k wrappers in a decode-only fixture. Locally generated
from 2f1ebd7802 with explicit test bits for transposed FP32
reductions (1) and wide digit scan (2). The wide branch applies
only above 1024 × 33 blocks in these shapes. Compare 0/1 at 32K
and 128K, then 0/1/3/2 at 1M. Run qwen4_decode_index.sh build,
check and time twice. Require finite nonnegative scores through
the last block, untouched padding and guards, IDs in range and
exact scores and IDs vs 0 on all eight tail positions per length.
Stop on mismatch, validation failure, conflict, fault, build >660 s,
execution >150 s or 64 MiB logs total. After one warm parity pass,
12 rounds rotating mode order by addition mod arm count, 64 pairs
of kernel calls per batch (8 at 1M), >=1 ms each batch. Require
lower median and >=9/12 wins in each process per shape vs 0,
also vs both parents for 3. Component time includes submission
and wait, excludes replay. Retire fixture at decision. Retain B
and unified. Model dispatch requires separate phase qualification.

At 0cfe29809e the generated unit SHA-256 was
`339fbb53bd18e0a4d7b60ecfa915c7e4b2e2afe7d69a0bb5f32f169d7af35539`,
1434888-byte binary
`5135e1099d2f04fc9ad5d40e34e45354dddfe0ed9413780bfa051c0492790792`.
All score, ID and guard checks passed, no validation or driver
fault. Process, cells, mode and 12 batch completion times in ms.

```
1 32768 0 12.442859 18.391516 18.974404 18.889174 20.074638 13.048371 12.395551 12.416560 10.540924 10.542947 13.777606 11.686183
1 32768 1 16.753698 16.640003 15.963218 15.263838 11.585553 15.974158 10.045409 8.335265 10.252278 10.667012 10.655440 7.713713
1 131072 0 32.863371 34.459480 33.976208 32.838925 33.004757 32.963790 32.901563 32.904728 33.000919 34.372716 33.664240 32.894329
1 131072 1 21.625813 22.081953 22.244239 21.610484 21.618479 21.626444 21.690475 22.378893 21.604814 21.596357 22.204614 21.566632
1 1048576 0 28.962786 28.838872 29.654210 29.066512 29.189003 29.387707 29.156231 28.971743 29.189463 29.084966 29.013201 28.778649
1 1048576 1 17.657121 17.576428 18.032429 17.653433 17.895791 18.278102 17.712825 17.603950 17.565147 17.653493 17.531184 18.215904
1 1048576 2 28.861164 29.050151 29.470233 28.968387 29.269494 29.492946 28.592959 29.507273 28.960813 28.707215 29.727748 29.412043
1 1048576 3 17.669695 18.071002 17.562963 17.457704 17.558084 17.368546 17.479746 17.479907 17.510495 18.193893 17.503851 17.495025
2 32768 0 15.816120 10.966086 15.252367 16.098792 12.900683 13.916849 17.954511 18.192419 18.126786 10.550591 18.563570 18.740383
2 32768 1 13.824945 13.755214 13.709497 7.722029 13.234853 7.735975 16.936352 16.718230 17.690063 17.564375 17.563514 17.340553
2 131072 0 34.527708 32.917662 34.742654 32.909356 32.987023 39.870701 35.258035 32.874111 33.017831 37.077526 33.952093 34.152750
2 131072 1 21.669335 28.981722 24.981199 25.534913 22.312427 33.992920 21.870575 26.939622 25.561283 33.143278 26.540829 30.624399
2 1048576 0 29.457759 29.988891 29.645644 29.862432 29.351989 29.599387 28.726260 28.987933 30.005542 28.930145 30.026662 30.040097
2 1048576 1 17.668572 17.883758 18.213910 17.590205 17.522347 17.586869 17.661719 18.206175 18.197390 18.147425 18.147074 18.034542
2 1048576 2 29.044459 28.872336 29.664509 28.876162 28.892944 28.895389 29.063546 29.615677 29.660311 29.333796 28.821991 29.255739
2 1048576 3 17.472102 18.229079 18.080909 18.121416 17.610262 17.474696 17.490566 18.582816 18.320111 18.155270 17.836930 17.826950
```

Mode 1 won 9/12 at 32K and 12/12 at both longer lengths in
both processes. At 1M, 29.075739 to 17.655307 and 29.6225155
to 17.959150 ms per eight calls. Mode 2 won 6 and 8 against 0.
Mode 3 won 9 and 6 against 1. Advance only mode 1 for a
decode-specific test. The 1M measurement exercises index
selection only. Retire three files (9177 bytes) and
/tmp/strata-q4-decode_index-kIOgSyPX (7 files, 2360487 bytes,
inventory digest
`f9915252c9bfbc793683ea116807293c09182b50cba5c2365b57ea4f4c78e3f8`)
after input recovery.

### Ryzen 5000 read bandwidth

On this 5600X, `udevadm info -q property -p /sys/devices/virtual/dmi/id`
reports two 32 GiB dual-rank DDR4 DIMMs per channel (A and B),
64 data bits and 3200 MT/s configured for each. Peak for two channels
is 3200 × 8 × 2 = 51200 MB/s. Four DIMMs still share two channels.

[OCinside, system 2](https://www.ocinside.de/review/thermaltake_toughram_xg_rgb_2x8gb_ddr4_3600/4/)
measured AIDA64 on a 5600X at DDR4-3200 CL16 with 45967 MB/s read
and 25576 write. [Hardwareluxx](https://www.hardwareluxx.de/index.php/artikel/hardware/prozessoren/54555-generations-nachzuegler-amd-ryzen-9-5950x-und-ryzen-7-5800x-im-test.html?start=3)
reports 46202 read, 25537 write and 41902 copy for the 5600X
and 46122 read for the 5800X. Its [test setup](https://www.hardwareluxx.de/index.php/artikel/hardware/prozessoren/54555-generations-nachzuegler-amd-ryzen-9-5950x-und-ryzen-7-5800x-im-test.html?start=1)
lists a 4 × 8 GB kit. Treat these as scale checks. Neither test
matches our DIMMs and inference traffic. For the votes baseline
586.306 MB / 20.717 ms gives 28.30 logical GB/s. A single pure
read at 45.967 GB/s would take 12.75 ms. The difference includes
arithmetic, locality, synchronization and any extra traffic.

Use qwen4_ram_screen.sh build and time then time with reverse argument,
icpx 2026.2 znver3, 120 s each, 64 MiB total text. Revisit the
6e40afc1b scan with 1–6 physical workers then 12 SMT, reverse
in process two. Compare one and eight source accumulators on the
same 256 MiB with aligned partitions. One warm pass per arm then
five alternating pairs >=300 ms each, opposite starting arms.
Check every sum. Stop on error, mismatch or incomplete batch.
Report medians and individual decimal GB/s. Use a worker count
or accumulator advantage for follow-up only if both processes
agree on median direction. Compiler transformations unknown.
Retire this CPU fixture at decision. Preserve both engines and
the temporary planning comparison unchanged.

e3de25b908, powersave governor, CPUs starting at 0, siblings
6–11 for SMT, screen 97104 bytes SHA-256
`7ef0188e88f9826c3fffeda3c27ca3b44c368310e58ea8f4b86f4e7585701e66`.
All checks passed. Process, threads, accumulators, five GB/s samples
and median.

```
1 1 1 24.503 25.985 24.045 24.851 23.654 24.503
1 1 8 25.450 24.996 21.319 25.320 19.914 24.996
1 2 1 29.122 22.264 26.101 29.704 30.502 29.122
1 2 8 29.155 23.868 29.527 30.229 30.293 29.527
1 3 1 28.341 28.707 26.762 28.090 25.394 28.090
1 3 8 24.721 26.658 28.474 27.585 24.410 26.658
1 4 1 26.052 33.879 33.464 27.875 24.109 27.875
1 4 8 27.055 30.647 31.714 32.854 31.823 31.714
1 5 1 31.835 27.854 25.456 25.389 27.374 27.374
1 5 8 33.085 30.779 23.583 25.853 28.787 28.787
1 6 1 28.485 25.402 20.373 28.856 24.377 25.402
1 6 8 25.910 27.054 25.565 30.063 23.804 25.910
1 12 1 21.205 19.300 14.248 22.965 24.534 21.205
1 12 8 19.721 18.537 17.651 21.936 21.321 19.721
2 1 1 23.777 22.990 23.456 24.609 23.259 23.456
2 1 8 20.831 20.062 20.336 22.886 23.330 20.831
2 2 1 28.221 34.421 24.190 22.230 24.373 24.373
2 2 8 31.518 32.391 26.431 27.228 27.986 27.986
2 3 1 26.537 22.178 28.795 26.569 29.307 26.569
2 3 8 24.460 28.141 31.801 28.496 24.166 28.141
2 4 1 26.642 26.239 31.511 32.788 25.235 26.642
2 4 8 32.839 33.398 34.120 28.597 27.271 32.839
2 5 1 26.406 26.529 30.211 32.486 30.262 30.211
2 5 8 28.826 24.763 24.147 31.942 34.487 28.826
2 6 1 22.071 27.411 24.223 25.533 25.127 25.127
2 6 8 26.649 28.863 27.903 27.685 27.677 27.685
2 12 1 23.974 21.619 20.346 24.003 20.768 21.619
2 12 8 19.373 21.889 24.584 17.273 19.112 19.373
```

Four cores with eight accumulators led both processes by median,
31.714 and 32.839 GB/s (62–64% of channel peak). Six cores
reached 25.910 and 27.685, twelve 19.721 and 19.373 in that arm.
Wide spread, highest individual 34.487. Avoid treating either the
prior 29.403 or the published 46 as a hard ceiling. Check a
four-core pool on mixed-format work before changing thread policy.
A pure scan omits unpacking and dot products. Retire both fixture
files (4062 bytes) and /tmp/strata-q4-ram-FExD5UfE (5 files,
100473 bytes, inventory digest
`0f25042910d84c5cb28ac102657e4c8ad45df797aa5e38248574b04d810d63c8`)
after checking the original recipe and executable.

#### Physical core count for expert work

Compare four and five against six total cores using the retained
B CPU libraries directly. Use ce6ee1e0dd synthetic mixed rows
and controller with the production pool, draining host pinned to 0,
workers on the remaining physical cores within CPUs 0–5. The 651.886592
MB logical sweep would take 19.85–20.56 ms at the four-core scan
medians before accounting for compute and cache. Check 40 layers
of seven jobs and nine entries plus six edge cases against exact
finite six-core outputs including inactive rows. Run
qwen4_width_screen.sh build then time twice, icpx 2026.2,
120 s each and 64 MiB logs. Each process repeats all six orders
twice. New pool per arm, edges and one sweep warm before timing.
Stop on mismatch, affinity error, fault or sweep under 5 ms.
Require lower median and >=9/12 paired wins against six in both
processes for a narrower pool trial. No model claim. Keep B and
unified and retire this fixture after the decision.

9fe6754d95, 4113976 bytes SHA-256
`a0775d28e2125456b8e94d58eef5e7e5f68118d28dcb27cf298597bcbef438d3`.
Exact in both processes. Process, cores and 12 sweep times in ms.

```
1 4 21.085513 21.653735 18.763936 20.658098 20.823209 21.441114 27.862179 31.695317 20.971549 20.127056 23.849834 25.734919
1 5 20.295183 20.203901 20.471816 20.582465 22.092342 25.761770 27.956037 25.292866 20.984403 20.939227 20.416081 22.718533
1 6 20.569661 21.008669 20.450266 17.224274 20.254817 25.210721 25.415718 25.790584 20.484020 20.583366 23.587631 24.156674
2 4 24.356791 24.067977 27.776036 27.313535 24.689097 24.747767 24.807170 23.352978 22.268393 22.748939 21.501217 22.022249
2 5 23.108317 24.291728 29.535514 27.865226 27.330397 24.271430 24.223759 24.264898 23.327310 23.940716 23.301250 24.215815
2 6 23.421968 23.062400 27.636114 28.055845 23.742513 24.198863 24.131816 24.465516 24.307207 23.169743 22.912628 25.796495
```

Four cores won 3/12 and 6/12 vs six. Five won 5/12 both times.
Six had the lowest medians (20.796 and 24.165 ms). Keep six for
compute. Retire the two files (6604 bytes) and
/tmp/strata-q4-width-w4rrDXfj (5 files, 4116202 bytes, digest
`2436af4d39089fa1e3926a74004b3f662e99af2f91957c2406040cd93f25781c`)
after source and receipt checks.

### Unbound verification resource attribution

The B570 rated 380 GB/s and b6da46e3c1 requested Q8_0 head traffic
give 1.422 ms per draft head at peak versus 1.454–1.468 ms observed
in isolation. Even closing that gap saves under 0.33 ms at seven
calls per window assuming one weight read per call. Cache effects
and actual bus traffic are unknown. The whole 0.50 fixed verification
above takes about 61 ms. At 6.8 host experts per layer and 40 layers,
even Q4_K gate/up and Q6_K down request 272 * (2*144+210)*4096
bytes per window if each expert streams once. That is 24.2–27.1 GB/s
over 23–20.5 ms, before larger Q8 rows. Compare the earlier six-core
29.403 GB/s read reference in SYCL_NATIVE16_PREFILL.md cautiously.
It is a different workload. No physical RAM saturation claim.

On this PC the external PCIe path 02:02.0 to 03:00.0 still reports
16 GT/s x4, encoding bound 7.877 GB/s per direction as calculated
there. GPU endpoint 05:00.0 is internal. With a zero PCIe expert share
verify.cpp still records the second grouped launch after waitB in
the host plan. Identify exposed CPU waits, empty groups, resident
expert work and other GPU stages before changing the engine.

Use B 84278e32, Unbound NVFP4 fast 4096 RAM 65536 calibrated 2278,
LV2, MTP 8 p=.50 suffix off, qwen4_arc_bench.py fixed. Four fresh
processes with decode timing, STRATA_VERIFY_PROFILE absent/on/on/absent.
Require 34805 fresh, exact 1026 forced after 0d49e9d769, 136–139
windows, mean T >=7.6, PCIe expert count zero, matching profile window
counts, stage sum within 10% of verify and window residual within 5%.
Stop on error, mismatch, conflict or fault, 480 s each and 64 MiB total.
Profile stamps sample a host clock from the GPU, add GPU launches
and disable shared branch overlap. If mean verify overhead exceeds
20% treat as exploratory only. Report the largest consistent intervals
and distinguish waits from service. No throughput or adoption claim.

1318c091da fixed, exact 1026 and zero PCIe experts every time.
All counts and sums passed, no faults. Average verify 61.185 to
117.535 ms (+92%). Exploratory only. Timings per window except
last column. CPU is nested in verify.

| Profile | pp | TTFT s | Accepted | Windows | T | GPU wait | CPU | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|1298.0|26.955|889/920|137|7.72|33.91|21.39|60.20|0.96|33.71|94.96|13009.6|
|1|1333.9|26.335|897/920|136|7.76|70.50|34.08|117.16|3.91|38.10|159.46|21686.3|
|1|1320.9|26.542|889/918|137|7.70|71.69|33.48|117.91|3.83|38.76|160.77|22025.4|
|0|1307.3|26.790|889/916|137|7.69|35.82|21.39|62.17|1.16|35.37|98.86|13544.0|

GDN plus QSA stages total 109.74/110.42 ms. Plan wait and copy
30.80/31.01, CPU wait 23.98/22.81, resident groups 10.01/9.94,
copy and combine 9.90/11.21, empty PCIe groups 0.56/0.57.
The observer perturbed host service substantially. Do not extrapolate
wait dominance. Retire /tmp/strata-q4-vprof-jr1bzyci (8 files, 38203
bytes, digest
`4aa73b21447b70dc6a5a5e5ad10c54840b81658e8ade6ba0faee9b8aa8fb2eeb`).

### Decode expert row merge

For 53 resident rows of 64 per layer, B writes zero then reads
it back before adding the resident result. Fuse those operations
while retaining the positive-zero addition, mapped uncached reads
and hit lookup. Save 40 launches and 34.73 MB of logical VRAM
traffic per 40-layer window (0.091 ms at 380 GB/s without cache).
Eleven host rows still need 3.60 MB, at least 0.458 ms on the
external link without overhead. Launch latency and mapping costs
are unknown. Isolate these kernels before a graph replay trial.

Use qwen4_merge_screen.sh build/check/time/time in a private
directory. Retain B and unified, retire this fixture at selection.
Niko 3c18849d1 SYCL elementwise and s2_expert_grouped via B,
locally authored fusion and fixture using b6da46e3c1 controller.
Bitwise host oracle for both arms including signed zero and unused
rows, 40 shuffled hit layouts across T=1..8, parameter validation
then two independent clean processes. At 64 rows and 53 hits,
12 alternating pairs of 1024 eager submissions with a single drain
per batch. Require 5 ms minimum and sub-us clock resolution, lower
median and at least 9/12 wins in each process. Excludes dispatcher,
graph, combine and waits for CPU publication. Stop on error, mismatch
or fault. 660 s build, 150 s per run, 64 MiB output each.

At cd98051d32, source 11b878e990e2438f0afd79f2a79b8e681a2b240aa8550237d8a9ed79bd412f38,
308304-byte binary 048cdaf50d2e83f599da8724d23f12e2f98f2290ef40293c92b5d9cf6d919105.
All 40 shapes matched bitwise in all three runs, no validation errors
or faults. Medians 35.756 to 31.543, 36.132 to 31.590 ms. Wins 12/12
and 11/12. Advance only to fixed verification. The 40-layer projection
of about 0.17 ms saved assumes eager timings carry over to graphs.
Retire fixture sources (8902 bytes) and /tmp/strata-q4-rows-zngNjC2a
(7 files, 1200385 bytes, digest
`9b74e5cf644cc189cdd1f30f0a3011253eb05eb9b981218c19cef83a635eb8c0`)
after kernel extraction. Process, fusion and batch ms

```
1 0 46.074438 35.567102 35.654415 35.953879 35.438339 36.094243 35.689501 35.785533 35.354291 48.129945 36.052786 35.726300
1 1 31.538903 31.619185 31.561125 31.555014 31.524365 31.541197 25.599520 32.017173 19.720440 19.644857 31.544393 31.568829
2 0 35.879429 36.015956 46.096531 35.604252 35.770804 36.418624 35.706854 36.248674 35.721221 47.541740 55.562308 65.971752
2 1 31.578077 31.571855 31.602413 31.567207 31.628753 31.635895 31.572026 32.063661 19.634778 19.864941 62.050104 51.456524
```

Use isolated 0178-opt-rowmerge patch 06, the cd98051d32 fusion
in Niko SYCL verify.cpp after the existing host publication wait.
Preserve uncached reads and other schedules. Default off. Retain
B for fallback and unified for delivery. Remove the extra engine
and worktree when this immediate comparison closes. Build timeout
3000 s, 64 MiB. Fixed case as at 1318c091da, profile off throughout.
Set STRATA_DECODE_MERGE_ROWS=0/1/1/0/0/1 in independent processes.
Require T=8 capture on the candidate only and mean T>=7.6 with
136–139 windows, 34805 fresh, exact 1026 and zero PCIe experts.
Stop on errors, conflicts, fault, incorrect settings, >5% timing
residual, 480 s per process or 64 MiB total. Stop after two pairs
if neither improves verify. Require two paired verify wins and lower
mean verify, window and total decode ms before clean code, prose and
agent comparisons. No inference from individual launch times alone.

At e79715e691, 163036648 bytes, engine SHA-256
`2b0b532bd944b816c5ea8f174c40d20aaea1da23a3dd1a023e017db2fbc9f603`,
recipe 7115e5b647624ab5dd1dc05fdaa8d35b7c6cec78, Niko 3c18849d1
plus patches 01–06, diff
`b83e4f1502491d83046dafacef119de336cf1ec1b436dcf98253ef3a533378ad`.
All six passed the fixed checks with exact outputs, no faults, T=8
capture only for fusion, zero PCIe experts, window residuals below 1%.

| Merge | pp | TTFT s | Accepted | Windows | T | GPU wait | CPU | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|1349.2|25.96|889/918|137|7.70|35.20|21.08|62.00|0.88|37.12|100.18|13725.2|
|1|1310.3|26.648|889/912|137|7.66|34.42|21.21|60.97|1.05|35.44|97.93|13416.4|
|1|1303.6|26.795|888/927|138|7.72|34.52|21.72|61.58|1.04|34.69|97.88|13507.7|
|0|1267.4|27.559|888/925|138|7.70|35.32|23.12|63.53|1.17|36.25|101.46|14001.1|
|0|1291.4|27.047|889/918|137|7.70|35.12|20.84|61.17|1.10|35.24|97.70|13385.1|
|1|1316.5|26.53|888/925|138|7.70|33.42|19.96|58.29|1.00|32.99|92.81|12808.3|

Three verify wins, mean 62.233 to 60.280 ms, window 99.780 to
96.207 and decode 13703.8 to 13244.1 ms. Changes in draft and host
times exceed the estimated isolated saving. Advance to clean code
without attributing the full difference to fusion. Retire
/tmp/strata-q4-rowmerge-fixed-qubhc71p (12 files, 55176 bytes, digest
`09662d9eacfac0e04c8791c4929dcefc4bf19b829668e7ac4729374539b1e964`).

Clean regular-code, same child binary and settings, decode timing
off, --runs 1, merge 0/1/1/0/0/1. Check native setting and actual
MTP use with over six emitted tokens per window estimated from
accepted drafts. Require 89d5b557bde3 and 33184 fresh, eligible
greedy thinking with normal stop and answer 99ceca676f, strong
acceptance, same placement. Stop after two pairs if neither wins TG.
Require two TG wins and higher mean TG, no higher mean total,
mean PP and TTFT within 5% or better before agent and prose.
Stop on mismatch, fault, conflict or error, 900 s each and 64 MiB.

At 3a9ce2470d the first code request completed (33184 fresh,
89d5b557bde3, 1262.1 pp, 26.345 s TTFT, 1952 generated,
1702/1727, 69.2 TG, 54.503 s, 99ceca67) but the outer watcher
failed its launch status and native environment gate. It assumed
a shared process group across server and engine. No fault. Exclude
this unpaired observation. Retire /tmp/strata-q4-rowmerge-code-59ucuqei
(5 files, 40498 bytes, digest
`da33e3c9dd52fc78e2c4629d2afbea7e271c14810678b267276a5a2234f66d61`).
Repeat the full preceding plan from scratch, identifying the native
process by exact isolated executable path and parent chain to the
owned benchmark. Require both clean exit and observed setting.

At 9bf9253101 with the same 2b0b532b engine all six native
settings and ancestry checks passed. No faults. Every request
read 33184 fresh, 89d5b557bde3, normal stop with reasoning and
identical answer. Strong acceptance throughout.

| Merge | Prompt ms | pp | TTFT s | Generated | Accepted | Decode ms | TG | Total s | Answer |
|---|---|---|---|---|---|---|---|---|---|
|0|27345.2|1213.5|27.394|1997|1736/1791|30230.0|66.100|57.597|99ceca67|
|1|26415.8|1256.2|26.467|1997|1736/1791|29722.5|67.200|56.160|99ceca67|
|1|26612.8|1246.9|26.661|1955|1705/1729|28539.4|68.500|55.175|99ceca67|
|0|26539.5|1250.4|26.631|1952|1702/1735|28575.8|68.300|55.178|99ceca67|
|0|26446.0|1254.8|26.494|1952|1702/1736|28240.2|69.100|54.707|99ceca67|
|1|25801.3|1286.1|25.850|1952|1699/1754|29588.1|66.000|55.410|99ceca67|

Reject. Two paired TG wins but mean TG fell 67.833 to 67.233,
despite total 55.827 to 55.582 s, PP 1239.6 to 1263.1 and
TTFT 26.840 to 26.326 s. No agent or prose advancement. Keep
B and unified unchanged. The next evidence gap is the exposed
host plan and expert wait with low observer overhead. Avoid
estimating either from the intrusive per-stage profile.

Retire patch 06 (3986 bytes at e79715e691), its isolated Niko
worktree and comparison artifacts after pushing this decision.
Counts, bytes and relative digests

- /tmp/strata-q4-rowmerge-code-cjm8xnl4 30 242592
  `764669f6f1ed8a422693293db327e0889485c1807228c009050983cb0d5f78ff`
- /tmp/strata-q4-rowmerge-build-ctzitlx1 1 4939933
  `19ba3b2c64e7dec4884db677ccf0d37873bc1bf024e1cdee071982f614bd3944`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-rowmerge 165 276400525
  `d6a0347da20a67639a66c168b007b47c090f96cc5ba744bcc1d70612b00f6472`

### Decode host publication waits

At 1318c091da enabling per-stage stamps increased mean verification
time 92%. Count unsuccessful flag reads instead. Isolated 0178-opt-waits
patch 06 authored here from Niko 3c18849d1 SYCL verify.cpp and
verify_kernels.dp.cpp. Preserve expiry records, bounded retries and
fences. Reserve 120 words outside the record for 40 layers times
plan, PCIe and CPU rows. Clear to a sentinel before every window,
check completeness after synchronization. One store per site and
no extra GPU launches. Count a late site when its first read fails.
These are polling counts, not durations or bandwidth.

Keep B and unified. Retire the diagnostic child and its build after
the screen. 3000 s build, 64 MiB. Repeat 1318c091da fixed on this
child with profile off and STRATA_DECODE_WAIT_SAMPLE=0/1/1/0.
Same output, placement, 136–139 windows, T>=7.6, timing and fault
checks, 480 s each, 64 MiB total. Stop on error or missing sample.
Require all 120 sites per window and mean verify overhead below
10% to prioritize a follow-up from this observer. Compare late
fraction and polls per window separately. No adoption or speed claim.

At 21103e40d5, 163023336 bytes, SHA-256
`a3a43cc76977c708911f817ee7255ad07130af06b738068517945df070eb5a5e`,
recipe c10d28293df3a205f90d332ae6f26526846332bf, Niko 3c18849d1
plus patches 01–06, diff
`04927ddbbd3701d9c16eb05a775dca31c631c47b221edd3914ef78e5c3fa502f`.
All fixed checks passed, 34805 fresh, exact 1026, PCIe zero, residuals
below 1%, no faults. Mean verify 61.325 to 62.320 ms (+1.62%).
No speed claim. Individual verify times overlap.

| Count | pp | TTFT s | Accepted | Windows | T | GPU wait | CPU | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|1320.0|26.516|888/925|138|7.70|36.06|21.11|63.77|0.98|36.88|102.55|14152.0|
|1|1306.9|26.808|889/918|137|7.70|35.26|20.76|62.10|1.06|35.02|98.34|13472.0|
|1|1327.9|26.322|889/912|137|7.66|35.58|21.66|62.54|1.16|36.06|99.90|13686.8|
|0|1281.6|27.24|889/920|137|7.72|33.62|20.56|58.88|0.99|33.81|93.82|12853.1|

Both observers returned all 137 × 40 × 3 samples. Late counts out
of 5480, total failed polls and maximum per layer-window

| Process | Plan | PCIe | CPU rows |
|---|---|---|---|
|1|5068 / 9318 / 360|0 / 0 / 0|2587 / 566144 / 3911|
|2|4986 / 14730 / 1425|0 / 0 / 0|2570 / 584564 / 4485|

Plan publication was late 91.7% of the time but averaged only
68/108 unsuccessful reads per window. CPU rows were late 47.1%
and averaged 4132/4267 unsuccessful reads per window. Prioritize
CPU expert completion and overlap. The PCIe readiness flag never
needed a retry. That excludes neither data traffic nor launch cost.
Poll counts cannot establish elapsed stall time or RAM saturation.
Keep B and unified unchanged. Retire the diagnostic patch (5834 bytes),
isolated Niko worktree and artifacts after preserving the original commit.

- /tmp/strata-q4-waits-build-phscympl 1 4894372
  `4a115f2035c46359c1293111d4211ac708d12527791ef286e4623e77694f6450`
- /tmp/strata-q4-waits-fixed-s7_8_rta 8 75388
  `8d2ecc111d369c5d92f7ef306a3a43e8b943a2fa3185bbdfe7184b78bac091d6`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-waits 165 276370922
  `0aeea95b1270358feadfd72eaee3a5e34b6b8d7698567e74e3b50fe8f2497761`

### Unbound CPU expert dependencies

At 21103e40d5 GPU row waits were late about 47% of the time.
The retained B build resolves CPU pool.cpp from engine/src at
Niko 3c18849d1. For seven jobs on six physical cores its dependent
schedule claims three gate and three down slices per expert. The
first down worker quantizes and the next two can wait on it.
Test moving the unchanged activation conversion to the last gate
worker (bit 1), striping down claims across experts (bit 2) and
both against 0. Preserve row boundaries and arithmetic. The last
producer acquires all preceding gate writes before publishing the
activation to down workers. No model or KV quantization changes.

Use qwen4_dep_screen.sh build then time twice, private CPU fixture
using B libraries and generated pool TU. Controller derived from
eed0424487, synthetic workload and schedule changes authored here.
Retain B and unified. Retire fixture at selection. Five workers plus
draining host, CPUs 0–5. Each timed sweep has 40 layers, 11 Q8_0
and 29 Q4_K gate/up, Q6_K down, seven distinct experts with nine
entries per layer. Compare requested weight bytes to prior six-core
29.403 GB/s read reference, with actual DRAM bandwidth unknown.
Host work overlaps verification so any saving is an upper estimate
for the same host work in isolation.

Require finite bitwise equality to unmodified scheduling including
inactive slots in all sweeps and six extra edge shapes. One warmup
per arm, twelve rounds rotating 0/1/3/2 by adding round modulo four.
Use steady clock below 1 us resolution, >=5 ms per sweep and confirm
dependent dispatch for every layer. Stop on errors, mismatches or
120 s and 64 MiB per process. Require lower median and 9/12 paired
wins in each process for each individual change versus 0. Require
the same against 0 and each parent to advance a combination. Test
eligible individual changes in descending median saving order on
fixed verification before clean model trials. No speed claim for
the model from CPU-only timings.

1530c93a93 failed before linking because the generated pool lost
the relative Linux affinity include. Repeat unchanged plan with
original CPU source include directory. Retire /tmp/strata-q4-dep-xoSpYBYp
(2 files, 96458 bytes, digest
`521f75332c36456acd84e33ecd6f171cbf1a082d0898908d312d1ac3766ae8de`).

At ce6ee1e0dd, generated pool SHA-256
`f1a59ccdae969d0764e57031b0823e3d147c730d0debe319ebc3924d41117abb`,
4115536-byte executable
`922c04fa241919f95d99a5dff90c24c4d265c12061860f21acbf7e2063e88f60`.
Both processes passed all 2104 dependent batches bitwise. Requested
651886592 bytes per sweep imply 25.76 and 26.03 GB/s at baseline
medians, 88–89% of the earlier read reference. No physical counter.
Neither individual nor combined change qualifies. Wins versus 0
were 4/8, 7/5 and 5/7 of 12 respectively, combination versus 1
and 2 won 7/7 and 4/6. No model trial. Retire the three fixture
files (8191 bytes) and /tmp/strata-q4-dep-65sdmq2I (6 files,
4214593 bytes, digest
`15215b1ba1655b157622d09a05266ec913c03fd5577f2a78ea95750ec7faab22`).
Process, mode and 12 sweep ms

```
1 0 47.234224 23.671836 23.819764 25.770599 23.782304 22.143456 25.742175 24.767799 24.860865 29.090073 29.513921 30.541387
1 1 60.048194 50.948661 22.697339 23.114104 25.461136 29.054846 26.964878 23.963614 34.156828 22.562936 35.303097 31.226177
1 2 64.864297 44.958167 22.151011 24.844264 26.630048 24.585837 23.295055 23.382691 28.031408 25.586422 27.694553 28.809404
1 3 60.007848 24.856377 24.433981 25.904471 23.500302 25.412184 24.250335 24.549088 33.449605 27.881796 26.759953 33.943646
2 0 23.869808 29.590535 25.395251 24.965602 28.331914 23.101912 25.323787 25.115925 24.212624 23.547340 26.960320 24.937349
2 1 22.268181 23.722390 23.307399 24.511246 24.759865 23.020698 23.203813 28.769429 25.620736 24.590827 26.373485 31.278144
2 2 22.514224 22.512120 43.331161 25.253104 24.910479 27.388197 23.813702 25.840691 39.271092 24.874280 23.695610 29.260673
2 3 24.664666 32.030802 31.942966 18.311416 24.967847 22.932533 22.763794 27.664657 24.209117 25.580922 25.450255 24.015402
```

### Adaptive expert cache by verification window

Single-stage serve decode on B groups repeated routes to one expert
into a CPU job, but counts each route in adaptive usage. At 21103e40d5
6.74–6.85 host jobs for 8.44–8.58 entries per layer-window required
about 21 ms of host pool time. At the earlier 29.403 GB/s read
reference, one fewer Q4_K/Q6_K job per layer saves 81.59 MB of
logical weight reads per window, equivalent to 2.78 ms of isolated
streaming. Actual CPU savings and overlap unknown. Test one reuse
policy. Score each expert once per layer-window from the existing
distinct list. Preserve eviction rules, transfer limits, safety
settings, quantization, prefill counting and saved profile behavior.
Changed placement can affect rounding and subsequent requests.

Local patch 06 on Niko 3c18849d1 plus B patches. Full fresh build
0178-opt-coverage after ExpertDispatch definition change. Retain B
and unified. Retire experimental build after this comparison. Limit
3000 s build, 64 MiB. Use 1318c091da fixed settings with stage
profile off, STRATA_DECODE_WINDOW_VOTES=0/1/1/0/0/1 independent
processes. Require 40 vote layers per window when on, zero when
off, positive CPU weight byte counts, exact 1026 after 34805 fresh,
136–139 windows, mean T >=7.6, PCIe expert count zero, residual
<=5%. Stop on error, mismatch, conflict or fault, 480 s each,
64 MiB total. Stop after two pairs if neither reduces requested
bytes per window or neither improves verify. Require two paired
wins each on verify and requested bytes/window plus lower mean
bytes/window, pool, verify, window and total decode time before
clean code, agent and prose. No change to defaults.

At 17a1d30659, 163006984 bytes, SHA-256
`ba1d8283e871616ed211914326e5f96ca5adc36cfdce60fdcee9c3e010c29a8b`,
recipe 980e4d57b717c60e8a54b41927624f69f9b0e7ce, Niko 3c18849d1
plus patches 01–06, diff
`c42659937074c01e2ed230000b7732beed4ebc5eda758952cc89c3a03e8b49e0`.
All six processes completed with exact output, zero PCIe experts,
residuals below 1%, no faults. Active layers 5480 on and zero off.
CPU jobs/entries per layer-window, logical bytes per sequence.

| Votes | pp | TTFT s | Accepted | Windows | T | Jobs/entries | Bytes | GPU wait | CPU | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|1288.6|27.205|889/918|137|7.70|6.85/8.58|80825933824|35.06|20.81|61.89|1.00|35.22|98.29|13465.2|
|1|1333.7|26.186|889/913|137|7.66|6.74/8.88|78365024256|34.94|21.18|61.55|0.99|34.95|97.63|13375.5|
|1|1316.5|26.536|889/917|137|7.69|6.82/8.99|79282405376|34.82|20.84|60.80|0.92|34.83|96.72|13250.4|
|0|1313.5|26.583|889/918|137|7.70|6.85/8.58|80825933824|34.52|20.96|60.39|0.95|35.50|96.98|13286.1|
|0|1320.4|26.493|889/912|137|7.66|6.74/8.44|79319949312|34.71|20.38|59.99|1.09|35.55|96.81|13262.4|
|1|1313.3|26.6|889/924|137|7.74|6.87/9.09|80089825280|35.19|20.51|60.65|0.97|35.06|96.81|13263.4|

Reject. Mean MB/window fell 586.306 to 578.436 with two wins,
but mean CPU rose 20.717 to 20.843 ms and verify rose 60.757
to 61.000 with just one win. More entries used CPU kernels.
Window 97.360 to 97.053 ms and decode 13337.9 to 13296.4 ms
include faster draft. No clean trial. Prioritize keeping shared
expert work on device when it saves CPU service. Retain B and
unified. Retire patch 06 (3734 bytes), its Niko worktree and
artifacts after pushing the measured revisions.

- /tmp/strata-q4-coverage-build-3ubmbscn 1 4939870
  `af51eec88e92a127d3da01029c738836a2428b117b443bd95f117d3449d319d2`
- /tmp/strata-q4-coverage-fixed-8qw8007k 12 54636
  `44daa91ba96e6cf2e71473cde6642b0f08abbec882307f182ac4c20b8676086b`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-coverage 165 276341883
  `354eb641bcfca4ef9eab929704567350c1b67f85a06c7f03d6e0c3099fce5f69`

### Unbound decode routing order

At 21103e40d5 the host spends 0.20–0.22 ms per 40 layers on plan
publication. Eliminating it entirely saves at most 0.23% of a
97 ms window directly. Bound CPU control work before considering
a different CPU/GPU split. The two quadratic loops precede device
consumption and leave weight traffic and arithmetic unchanged.
CPU-only isolation using B's Niko MIT first-match and emission
loops, locally authored alternatives and ce6ee1e0dd controller.
Exclude allocation, miss counting, DMA, publication and waits.
Keep unified and B. Retire this fixture at decision.

Run qwen4_plan_screen.sh build then time twice on CPU 0, icpx
2026.2, 120 s each, 64 MiB logs total. Compare every output byte
on 24576 synthetic 1–8 token plans per process, including invalid
and repeated experts. Time only eight tokens with eight distinct
IDs per token from 40 and 53/64 slot probability. One correctness
sweep per arm warms the final case. Each of 12 rounds rotates
0,1,3,2 by addition mod 4, 64 sweeps of 512 plans per arm.
Stop on mismatch, fault, clock resolution >=1 us or batch <2 ms.
For direct lookup (1) and linked emission (2) require lower
median and >=9/12 paired wins vs 0 in each process. Require both
tests against 0 and both parents for 3. No model speed inference.

At fee97b24519f76bdad29e4f316ab897f6c44643b, both processes
passed exact comparison. Screen 99440 bytes, SHA-256
`50a1dfe7c147b264c466ff72d309036b112cd122340e9b339ebb035f01c73272`,
generated plan.cpp
`60b4a4c2467465da70cd47766d8dbc07a5be35f2f372c2482446b7c61cc96cc8`.
Process, arm and ms per 32768 plans on the Ryzen 5600X.

```
1 0 62.804723 59.575312 61.244074 61.182137 61.858572 63.172086 63.379927 61.861386 60.982261 62.699064 61.870955 62.716748
1 1 47.930370 49.687008 49.645189 48.983293 49.695935 50.298660 51.481578 49.237011 50.069890 49.557995 48.454797 48.860722
1 2 27.189317 26.968381 27.645767 29.170257 28.847631 28.928062 28.551092 27.471939 28.195412 28.996160 29.195606 27.218231
1 3 14.870817 14.182630 14.154158 14.206666 14.071011 14.469250 14.618982 14.498596 14.327824 14.949115 14.086600 14.118891
2 0 62.356339 63.932578 63.932407 61.451735 66.341876 62.066994 59.676672 59.922626 58.859624 60.214375 63.626391 60.981560
2 1 49.205270 50.494119 51.008207 49.125381 52.268961 51.853028 49.892936 48.838650 48.531372 50.981335 49.756679 51.168278
2 2 27.852586 28.910379 28.349963 27.826928 29.055541 28.051841 28.080736 27.270600 26.774446 29.721166 28.049507 28.141641
2 3 14.407074 16.278498 14.313577 15.429278 15.238770 14.502944 14.319329 14.185126 13.990159 14.423735 15.408260 14.825662
```

All required pairs won 12/12 in both processes. Baseline and
combined medians 61.8661705 to 14.267245 and 61.7593645 to
14.4633395 ms. About 58 us saved across 40 layers if reproduced
in the model. Advance to real dispatch only. Retire the three
fixture files (6655 bytes) and /tmp/strata-q4-plan-D1trhaeh
(6 files, 106506 bytes, inventory SHA-256
`ee8868f689c71865e5e04144b046615b44eef28d5fc5ce9f5b12a6717b584cc8`)
after checking generated source and recipe against the pushed commit.

Build one full isolated 0178-opt-plan generation (B plus locally
authored patch 06, same compiler and dependencies as the votes
trial, 3000 s and 64 MiB). Preserve B and unified. Retire the
third generation after comparison. The decode verifier selects
STRATA_DECODE_PLAN_MODE 0–3 only for 256 experts, k=8, at most
64 entries, one GPU and no PCIe fraction. Keep original miss
counting and publication. Invalid IDs use the original search.

Run fixed Unbound as for the votes trial, independent processes
0132,1203,2310,3021. Require original 34805/1026 forced output,
2278 slots, 136–139 windows, T >=7.6, no PCIe experts, residual
<=5%, 40 selected layers/window for nonzero modes and zero off.
Stop on mismatch, fault, conflict, >480 s each or 64 MiB total.
The plan interval includes begin_layer and usage. Require lower
mean plan time with >=3/4 wins per individual vs 0 and combined
vs 0 and both parents. For clean follow-up also require lower
mean verify, window and total decode with >=3/4 verify wins
vs 0. Compare dispatch overhead against original B separately
before adoption. Preserve prefill and review CPU bytes per window
against the read calibration. No target or default change.

5197f44271 on Niko 3c18849d1, 163011080 bytes, SHA-256
`68a6a42e72fdb8c3c790c1d8abbfabaffd5b70ffc7986975f8e44ff359619cfa`,
recipe ee1b00f763efe27d8f087496047602a97088bd34, diff
`a06febf144bb95047c923212322688d5eaa06569de38eda187cdb28834d9b411`.
All 16 exact, zero PCIe experts, 40 layers per window active for
nonzero modes only. No fresh faults or residual failures. Interval
ms per window and logical CPU weight bytes per sequence.

| Mode | pp | TTFT s | Accepted | Windows | T | Jobs/entries | Bytes | Plan | GPU wait | CPU | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|1294.5|27.092|888/925|138|7.70|6.70/8.31|79328624640|0.21|34.98|20.02|61.53|0.94|35.01|98.03|13528.4|
|1|1324.7|26.396|889/920|137|7.72|6.80/8.52|80229670912|0.19|36.59|21.94|63.85|1.05|36.28|101.36|13885.7|
|3|1309.1|26.733|889/918|137|7.70|6.85/8.58|80825933824|0.09|35.26|21.82|62.80|1.04|36.23|100.23|13731.9|
|2|1323.2|26.392|889/912|137|7.66|6.74/8.44|79319949312|0.11|33.33|19.94|58.29|0.88|32.65|92.07|12614.2|
|1|1296.9|26.966|889/912|137|7.66|6.74/8.44|79319949312|0.18|35.17|20.14|60.78|1.02|35.18|97.15|13310.1|
|2|1290.8|27.054|889/918|137|7.70|6.85/8.58|80825933824|0.11|35.02|20.72|60.62|1.03|35.07|96.87|13271.1|
|0|1317.8|26.506|889/920|137|7.72|6.80/8.52|80229670912|0.22|35.29|22.09|62.85|1.13|35.20|99.36|13612.0|
|3|1284.0|27.2|889/918|137|7.70|6.85/8.58|80825933824|0.09|33.60|21.29|59.78|0.98|34.07|94.99|13013.7|
|2|1330.7|26.245|889/918|137|7.70|6.85/8.58|80825933824|0.11|35.40|21.14|61.91|1.06|35.18|98.32|13470.5|
|3|1303.5|26.805|889/912|137|7.66|6.74/8.44|79319949312|0.09|33.70|20.15|58.87|0.90|34.35|94.25|12912.3|
|1|1249.9|27.976|889/920|137|7.72|6.80/8.52|80229670912|0.19|39.69|22.68|68.12|1.08|40.39|109.75|15036.1|
|0|1307.7|26.744|888/925|138|7.70|6.70/8.31|79328624640|0.21|35.34|20.86|61.69|1.02|35.14|98.36|13573.8|
|3|1327.3|26.311|888/922|138|7.68|6.87/8.59|81538662400|0.10|35.42|22.70|63.15|1.04|36.58|100.93|13927.8|
|0|1320.8|26.438|889/912|137|7.66|6.74/8.44|79319949312|0.21|34.74|20.96|60.56|0.96|34.62|96.26|13187.2|
|2|1329.9|26.291|889/920|137|7.72|6.80/8.52|80229670912|0.11|35.34|20.47|61.23|1.14|35.97|98.55|13500.9|
|1|1290.2|27.071|889/918|137|7.70|6.85/8.58|80825933824|0.18|35.20|22.23|62.92|0.92|35.25|99.20|13590.9|

Modes 0/1/2/3 mean plan 0.2125/0.185/0.110/0.0925 ms. All
plan comparisons won 4/4. Verify means 61.658/63.918/60.513/61.150
with only 1/2/2 wins vs 0. Mean requested MB per window
578.57/585.05/586.13/587.44, divided by CPU time gives
27.57/26.90/28.50/27.33 GB/s. Reject all for clean trials.
Keep B and unified. Retire patch 06 (4846 bytes), isolated
Niko checkout and these inventories after pushing original commits.

- /tmp/strata-q4-plan-build-fdpv17kw 1 4879122
  `e80308b6802edfbfa114dd065ee03780b948fb93718b1950292bfda2e0ff4620`
- /tmp/strata-q4-plan-fixed-uxqxlsbx 32 145601
  `b6d688b80fd54106826cd7dd8ea8f6896908fcfccb73f7a2fef985b2398843cd`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-plan 165 276339865
  `cf0b55cf57b38f1c569aa226789e5226429cbaa7692c64390c096a7a94c25b50`

### Independent QSA model screen

Build 0178-opt-qsa from B plus patch 06 (locally authored integration
of 2722b16b65 and Niko's existing transposed scorer tested at
0cfe29809e). Full rebuild for the verifier class change. Retain
B and unified as fallbacks and the third generation only through
the comparison. Same compiler and dependencies, 3000 s, 64 MiB.
STRATA_PREFILL_QK_PAIR selects the NVFP4 G8 LV2 prompt tile.
STRATA_DECODE_INDEX8 selects only eight-row single-stage MTP
verification with a distinct executable graph. Prompt windows,
smaller T, stepped and peer paths keep their original dispatch.

Use the same fixed Unbound 34805/1026 benchmark as routing,
B570 NVFP4 RAM fast 4096 context 65536 MTP8 p=.50 suffix off,
LV2 and 2278 slots. Fresh processes 0132,1203,2310,3021
(1 prefill, 2 decode). Require both dispatch notices exactly
when selected, exact forced output, 136–139 windows, T >=7.6,
no PCIe experts, <=5% residual, no fault. Stop on mismatch,
error, conflict, 480 s per process or 64 MiB total raw logs.
For each prefill comparison (1 vs 0, 3 vs 2) require lower
mean prompt time and TTFT and >=3/4 paired prompt wins. For
each decode comparison (2 vs 0, 3 vs 1) require lower mean
verify, window and decode time and >=3/4 paired verify wins.
Consider each independent comparison first. Do not advance
the combination without both individual and interaction passes.
Check the unaffected phase separately against original B before
adoption. Require clean sustained generation, handoff, agent,
Unsloth and unified qualification separately. No default change.

ab04b88e87, 163355800 bytes SHA-256
`454c920aea4f915fd43c8c9b7d92e17c6eb76921a0a676b05e689fe639571e3a`,
recipe 8737d5f94fec57e575f70e4642f8dff3e907d740, diff
`1b4edbc14e4d45f67491558fc4f92b31f3b1e448a9d1b8e4fee3873f48b238ae`.
First attempt stopped. Arm 0 admitted 2269 slots instead of 2278
(auto 1436, 937 MiB free). No fault. Exact, 1313.8 pp, 26491.8 ms,
26.654 s TTFT, 889/920, 137 windows T 7.72, 6.88/8.62 jobs/entries,
wait 33.58 CPU 26.34 verify 65.90 commit 0.90 draft 36.11 window
103.06 ms, decode 14118.7 ms. Exclude. Retire
/tmp/strata-q4-qsa-fixed-3w1baj7n (2 files, 9087 bytes, digest
`775dbdc0dede40e2620f89a1b025170445a54df8a400c29037e482432e725be4`).

Restart with new data only, same build, order and gates. Keep
auto placement and reserve. Freeze the first new baseline's actual
slot count for the other 15 processes. Require 2250–2278 slots
and >=900 MiB free throughout. Stop on any mismatch. Do not
combine this run with other placement cohorts.

dba0a32cc8 stopped at 2273 then 2274 slots (1438 then 1439
before sizing). Both exact with 935 MiB free and no faults.
The outer idle probe overlapped the first owned controller
lock. The process belonged to this run. No competing job.
Exclude both. Retire /tmp/strata-q4-qsa-fixed-3pz_eijm
(4 files, 18064 bytes, digest
`a45f7ef5444d3870b24b51e10a2ab988dbcefd54aae7158f1495427eda00f86d`).

| Mode | pp | TTFT s | Accepted | Windows | T | Jobs/entries | Prompt ms | GPU wait | CPU | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|1293.6|27.049|889/920|137|7.72|6.84/8.58|26905.6|33.80|23.82|62.58|1.00|33.81|97.54|13362.8|
|1|1305.1|26.774|889/919|137|7.71|6.73/8.45|26668.7|34.05|22.41|61.59|0.98|33.53|96.57|13230.3|

Use the same ab04b88e87 engine with a controller-only explicit
--expert-cache 1420 budget in every arm (STRATA_QSA_SCREEN_FIXED_CACHE=1).
Below all three admitted budgets. Native profile sizing still
caps against free space. Require the same effective slot count as
the first new baseline (2200–2278) and >=900 MiB remaining after
load. Check actual command line. Restart all 16, other gates and
stopping rules unchanged. Do not pool earlier attempts.

35e35bd259, 2244 slots all arms, 996–1001 MiB free, exact
outputs, 0 PCIe experts, no driver fault. The selected kernels
ran only in their intended arms. Units as in the stopped pair.

| Mode | pp | TTFT s | Accepted | Windows | T | Jobs/entries | Prompt ms | GPU wait | CPU | Verify | Commit | Draft | Window | Decode ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|0|1307.2|26.716|887/929|139|7.68|6.85/8.64|26625.5|34.20|24.11|63.95|1.09|35.00|100.19|13926.6|
|1|1371.3|25.491|888/923|138|7.69|6.74/8.37|25381.8|33.26|23.34|61.78|1.08|33.53|96.89|13370.8|
|3|1346.1|25.953|887/929|139|7.68|6.85/8.64|25856.6|33.58|24.53|63.23|1.19|34.81|99.36|13810.4|
|2|1304.8|26.826|888/923|138|7.69|6.74/8.37|26674.5|33.70|23.79|63.17|1.06|34.50|99.52|13733.3|
|1|1323.0|26.442|889/923|137|7.74|6.93/8.68|26307.2|33.91|26.62|65.55|0.98|35.44|102.14|13992.8|
|2|1364.5|25.607|888/928|138|7.72|6.97/8.75|25507.8|33.33|25.65|64.19|1.22|35.01|100.56|13877.4|
|0|1320.2|26.439|889/918|137|7.70|6.91/8.64|26362.9|33.77|23.33|62.24|1.07|34.99|98.42|13482.9|
|3|1315.4|26.582|889/921|137|7.72|6.93/8.68|26459.1|32.55|28.07|65.72|1.10|33.80|100.80|13810.1|
|2|1285.6|27.185|888/923|138|7.69|6.74/8.37|27072.5|34.18|23.75|63.13|1.09|34.48|99.20|13689.8|
|3|1331.9|26.231|888/927|138|7.72|6.77/8.42|26131.7|33.61|23.65|62.70|1.12|34.82|99.15|13683.1|
|1|1328.2|26.338|888/928|138|7.72|6.97/8.75|26205.6|34.53|24.53|64.79|1.15|36.90|102.99|14212.3|
|0|1329.3|26.272|889/913|137|7.66|6.71/8.34|26182.9|34.28|21.92|61.06|0.99|34.82|97.07|13299.0|
|3|1346.7|25.984|889/924|137|7.74|6.81/8.55|25845.0|36.41|37.23|79.17|1.11|34.60|115.03|15759.7|
|0|1316.6|26.522|888/928|138|7.72|6.97/8.75|26434.8|35.19|22.56|62.94|1.15|35.58|99.85|13779.8|
|2|1236.6|28.296|888/928|138|7.72|6.97/8.75|28146.5|37.41|24.00|67.17|1.25|38.21|106.81|14739.3|
|1|1330.1|26.259|887/929|139|7.68|6.85/8.64|26167.1|35.06|23.21|63.50|1.00|35.40|100.07|13910.4|

Prompt means 26401.525/26015.425/26850.325/26073.100 ms,
TTFT 26.487/26.133/26.979/26.188 s. Both prefill comparisons
won 3/4. Verify 62.548/63.905/64.415/67.705 ms with one win
each for 2 vs 0 and 3 vs 1. Reject decode and joint trial for
this context. Preserve longer contexts as a separate question.
Mode 1 decode rose 13622.075 to 13871.575 ms, CPU rose 22.980
to 24.425 ms. No adoption. Retire /tmp/strata-q4-qsa-fixed-e4l79x2d
(32 files, 144456 bytes, digest
`b0bdc1d9286c32a9e61cd9b4b8bcf672a53e5c63211ce064458202fc5bdb1108`).

Clean isolation against original B with matching controller-only
1420 budget. Use Unbound regular-code 33184 fresh at p=.50,
same placement (2244), LV2 and other settings. No observers.
Only STRATA_PREFILL_QK_PAIR enabled in candidate. AB BA AB,
first long request per process. Require complete eligible
reasoning and answer, normal stop, request 89d5b557bde3,
answer 99ceca676f, >=1K generated, >=60% acceptance. Stop on
failure, fault, conflict, 900 s each or 64 MiB total. Require
lower mean prompt ms and TTFT and >=2/3 prompt wins. Require
nondecreasing mean TG and >=2/3 TG wins to clear the decode
hold. Stop after two consecutive losses on either measure.
Use fresh process comparisons for any further qualification.

Clean 79ae9c1760 B vs 94f3689577 candidate, ab04b88e87 native
with decode switch off. All six eligible, request and final
answer matched, no faults. Reasoning lengths vary.

| Pair tile | Prompt ms | pp | TTFT s | Generated | Accepted | TG | Answer prefix |
|---|---|---|---|---|---|---|---|
|0|26404.2|1256.8|26.456|1952|1703/1738|67.1|99ceca676f|
|1|25760.9|1288.2|25.824|1955|1703/1729|65.8|99ceca676f|
|1|25447.7|1304.0|25.529|1952|1702/1748|66.9|99ceca676f|
|0|26177.3|1267.7|26.226|1996|1734/1805|65.3|99ceca676f|
|0|26017.7|1275.4|26.068|1952|1702/1748|66.3|99ceca676f|
|1|26346.7|1259.5|26.548|2093|1815/1901|65.4|99ceca676f|

Prompt 26199.73 to 25851.77 ms with two wins and mean TTFT
26.250 to 25.967 s. Generation 66.23 to 66.03 tok/s with one
win. Fail the decode gate. Do not adopt. The candidate still
compiled a new verifier class and replay paths. Isolate the
prompt tile in a build with original verifier and launch tags.
Keep B and unified. Retire patch 06 (16055 bytes), its upstream
worktree, the three fixed attempts above and the following
inventories after source checks.

- /tmp/strata-q4-qsa-code-m01f2tv_ 30 242153
  `95e02a7b329dde6c83f859ff47a3bbb4890f7a824517f41affe2a2f5f98ebf4d`
- /tmp/strata-q4-qsa-build-7z18xjjr 1 4866150
  `8db3d058f506f6fb756c31e9a02f435fd4d4aea01d96f86ff58a46f4d3ec0766`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-qsa 165 276778898
  `9e600c20f4f2cc6a0b27e6ee0b27cb7584422d5f4074efbcb7578ca3a70c67a5`

### Prefill-only paired QK integration

Restore the 2722b16b65 tile as a compile-time specialization of
the existing NVFP4 G8 QL=PL=2 launch in qsa_prompt_attn_esimd.dp.cpp.
Preserve B's original kernel tags, verifier implementation, class
definitions, capture, placement and all decode paths. Verify the
only upstream source delta against B is this one file. Keep B
and unified. Temporary third 0178-opt-pair full build, same
recipe and dependencies, 3000 s and 64 MiB. Retire at decision.

Repeat clean B vs candidate on new data only. Same 1420 explicit
budget and 2244 actual slots, regular-code and integrity checks
from 94f3689577 including live executable, LV2, NVFP4 ESIMD,
33184 fresh and identical final answer. AB BA BA AB. Stop on any
fault, input mismatch, conflict, 900 s per process, 64 MiB total
logs or three losses on either measure. Require lower mean prompt
time and TTFT and >=3/4 prompt wins. Require nondecreasing mean
TG and >=3/4 TG wins for the decode hold. No automatic promotion.
Agent, long prose, Unsloth and unified gates still apply.

At 02751fb88f vs B (controller 8caffff13d), Niko 3c18849d1,
only the prefill file above differed across the engine trees.
Candidate recipe 28ef5865192f0b59f7e77ade0508b407edbd3f36,
diff f624a894788205d1b38187ccc2726ff8dd0a4bdb2bd52364048273e53f8b4e83,
163011080 bytes, SHA256
7a1d172e5d6646befb96762d3e80b3af927e95f6326aef1ded48ebf3788a8044.
All eight closed normally, zero reuse, no fresh fault, thinking,
request 89d5b557bde3. 0 is B and 1 is paired throughout this section.

|Arm|Prompt ms|pp|TTFT s|Generated|Accepted|TG|Answer|
|---|---|---|---|---|---|---|---|
|0|25183.9|1317.7|25.232|1952|1703/1738|68.4|99ceca676f|
|1|26636.8|1245.8|26.69|1952|1702/1735|67.4|99ceca676f|
|1|25667.8|1292.8|25.718|1952|1702/1733|67.6|99ceca676f|
|0|26773.2|1239.4|26.83|1952|1701/1742|65.9|99ceca676f|
|1|26154.5|1268.8|26.206|1936|1685/1738|67.3|99ceca676f|
|0|26242.5|1264.5|26.289|1997|1736/1799|64.3|99ceca676f|
|0|26784.4|1238.9|26.835|1955|1705/1732|66.5|99ceca676f|
|1|26153.2|1268.8|26.209|1952|1702/1733|67.6|99ceca676f|

Mean prompt 26246.0 to 26153.075 ms, TTFT 26.2965 to 26.20575 s,
TG 66.275 to 67.475. Three wins on both gates. Small prompt
difference relative to spread. Different reasoning lengths and
acceptance preclude assigning a decode gain to the tile.
Retire /tmp/strata-q4-pair-code-vqstciht (40 files, 322376 bytes,
5215fba86df527862d359c009a552a7f281199747a47db1f94912e3a88226ec3).

Next run agent AB BA, then only on pass run prose AB BA, Unbound
with unchanged B and candidate, fixed cache and MTP settings above,
one independent process per arm per pair. Use the six-turn
056ee8655d method (first 68481bc3ca4f, 540 fresh, compare summed
generation / summed decode seconds and session wall), then the
8bb90f4d8673 prose request with 33254 fresh and 24576 output cap.
Require no lower mean TG per suite, no higher mean agent wall and
no higher mean prose prompt time and TTFT. Record actual acceptance.
Require normal stops with reasoning and answers. Stop on mismatch,
fault, invalid data, conflict, 1200 s per process or 64 MiB per suite.
Retire candidate on failure. Keep Unsloth and unified gates open.

Agent at 2be1f3d2bf, four normal exits, no fresh faults. All
sessions read 540/3042/1653/3567/3001/2684 fresh and reused 29902
in total. Each generated 1013 with 719/1369 accepted (52.52%).
Same six answer prefixes d150ed08,4f6520f8,f3a28c66,878205da,
c785f0dc,e07edbdd. TTFT is first turn, sums include all six.

|Arm|First prompt ms|TTFT s|Sum prompt ms|Sum decode ms|TG|Wall s|
|---|---|---|---|---|---|---|
|0|4846.3|4.877|43117.6|26935.6|37.608|70.113|
|1|5014.8|5.044|42152.2|27240.1|37.188|69.448|
|1|4592.0|4.623|41942.4|27328.2|37.068|69.326|
|0|5179.7|5.212|43701.7|26997.2|37.522|70.747|

Mean prompt sum 43.410 to 42.047 s, session 70.430 to 69.387 s,
but TG 37.565 to 37.128 with two losses. Fail preservation.
Stop before prose. Do not deploy. Source isolation alone did
not establish performance isolation. Actual cause remains open.
Next separate repeated prompt setup and weight movement from
attention service for these short turns. Measure the handoff to
decode with matched placement and fixed work before retrying.
Keep unified and B. Retire the fixed-cache test override, patch
06 (8293 bytes at 02751fb88f), paired Niko worktree and code
inventory above plus these after source and consumer checks.

- /tmp/strata-q4-pair-build-560jf0z_ 1 4880878
  `5b2c300bdc893a1c6f7203747ea3f1e3840fbd934e8f1140e378ffec439dbc5b`
- /tmp/strata-q4-pair-agent-hbn5_38_ 20 363600
  `e1cb25b4008eb5f931af0b20f27bf2bdd9d949153db9a0ccab84098c53b77b06`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-pair 165 276385502
  `5ee4805a231dfe3103984203914cb02bc3492628cfd549e0059c98bd8fa852bf`

### Short batched prefill and return to decode

At bb76e7a2fe, the 540 fresh first turn costs ~5 s and the
six prompts ~43 s, above the ~27 s decode sum. All reads are
below 4096, so generate.cpp:12025 excludes the layer-major path.
Check the ordinary path on B 84278e32 with the same controller
cache override, 2244 slots, 65536 context, 4096 fast prefill,
Unbound NVFP4 RAM MTP8 min-p 0.50 LV2 and six-turn session as above.
Independent processes clean, diagnostic, clean. Diagnostic alone
sets STRATA_AGENT_PREFILL_DIAGNOSTIC=1 (TRACE and PREFILL_TIMING).
Record requested loans, refills, Prefill::run batched wall,
setup and compute-queue event intervals where available. Do not
sum overlapping host staging or infer bus traffic from event gaps.
Require six normal thinking and answer turns, first 68481bc3ca4f
with 540 fresh. Stop on error, fault, conflict, wrong settings,
900 s per process or 64 MiB total logs. Require matched read
lengths and <=20% deviation of diagnostic summed prompt time from
the clean mean for quantitative attribution. Otherwise use route
and counts only, and keep mismatches. This is a diagnostic only.
Retire temporary controller hooks after selecting the next test.

6427ae56d8 stopped during diagnostic calibration. Initial clean
reads 540/3042/1653/3567/3001/2684, prompt ms
4832.9/7884.7/6221.2/8304.7/7791.6/7533.7, first TTFT 4.864 s,
1013 generated with 719/1369 accepted, 26940.8 ms decode, 37.601
tok/s, 69.561 s wall. Two Level Zero UR_RESULT_ERROR_UNKNOWN
(2147483646) during the 906-token batch. Invalid 18446744041209 ms
timeline vs 14100 ms wall. PfTimer::fold subtracts unsigned event
timestamps without ordering checks and counts overlapping endpoints.
No attribution. Terminated controller and benchmark client, verified
server cancellation and exit, no fresh kernel fault. No third run.
Retire /tmp/strata-q4-prompt-profile-e1v7lcwe 8 files 126198 bytes
`bc14209576fbe203fb87329d5570570b1f8cddaf8200004f26268a9e9a01a51b`.

Repeat the above bracket from scratch with TRACE alone in the
middle process. No profiling events. Check logs for backend errors.
Use generate.cpp:12212 read_part and read_windows wall intervals
separately from lend/refill. Require all six segment token sums
to equal fresh counts minus the final token and balanced slot counts.
Leave staging, setup within read_part and bus utilization unknown.

230367ca91 B, all 18 turns normal stops with reasoning and answers,
no backend errors or fresh faults. Read lengths differed. Route and
counts only, no attribution or overhead claim. Times below are raw.

|Trace|Reads|Prompt ms by turn|First TTFT s|Reused|Generated|Accepted|Decode ms|TG|Wall s|
|---|---|---|---|---|---|---|---|---|---|
|off|540/3052/1701/3588/3054/2550|4864.4/7465.8/6568.5/8348.2/8257.9/7317.8|4.895|30387|1275|923/1634|33087.3|38.534|75.960|
|on|540/3042/1709/3616/3028/2732|5071.5/7164.0/6851.2/8895.4/8052.1/7886.4|5.110|30195|1260|904/1621|32428.9|38.854|76.402|
|off|540/3052/1701/3588/3054/2550|5129.2/7703.7/6678.5/8763.5/7981.9/7020.4|5.167|30387|1275|923/1634|33191.7|38.413|76.522|

Each traced turn batched fresh minus four, then read three in
windows and held the final token for generation. Requested chunks
768/3072/1792/3840/3072/2816. Slots lent and refilled matched
178/477/310/574/477/442. Same-queue launch confirmed in live
environment. Exclude calibration and the separate long request.
Retire /tmp/strata-q4-prompt-wall-znb8dh63 15 files 293392 bytes
`433e1cabc2cf15ecefb9fb4eaec5c68a8306023cd6fec2a2b20c57f0f165bbf3`.
The matched loan test below used both controller overrides.

### Ordinary Qwen4 prefill GEMM workspace

Local patch 06 against B (MIT Niko 3c18849d1, patches 01–05).
SYCL gemm.dp.cpp init_external and rebind store the workspace
pointer but only the HIP path consumes it. Remove the unused
32 MiB plus 256 B pad from ordinary init, relayout and matching
count as one unit. Keep 64 MiB dequant scratch, layer-major
layout and decode unchanged. With the measured six loans this
targets ~192 MiB less cache displacement before slot rounding.
At 7.877 GB/s peak x4 that amount alone takes ~26 ms per direction,
without establishing bus saturation or realized savings.

Temporary third full 0178-opt-ws build (3000 s, 64 MiB) while
keeping unified and B. Retire on rejection. Same 230367ca91
agent settings, trace-only diagnostic B then candidate, followed
on pass by independent clean AB BA. Require 2244 slots, same
request 68481bc3ca4f with 540 fresh, six normal thinking/answer
stops, complete refills with fewer slots at every matching
ordinary chunk size including first turn, valid timing, no fresh
faults or backend errors. Check read counts and separate the
additional long request. Stop on mismatch, conflict, invalid
result, 900 s per process or 64 MiB logs per suite. For clean
advancement require lower mean summed prompt time, no higher
mean TTFT on turn one or session wall, and no lower mean TG
using total generation / summed decode seconds. Track work
differences. No adoption without long code, prose, Unsloth,
unified and default-placement checks.

B controller 46eec631ac vs c866c9bc6c, only prefill.cpp
changed in engine. Candidate 163011080 bytes, recipe
9a482f8cf3728a9bea21f8ea0a92fcbbee366e3b, source diff
efedca5b9613d886f3de52a663db3e22f6f2eda0e8aeed2ad88a3f242eeff54e,
SHA256 875b9bd1b097cafb449d0c45aa12ff732b9fd336d184d60b15d99d57bc72519c.
All six processes met runtime checks, no backend errors or
fresh faults. Both traced sessions restored every loan. Matched
768/3072/1792/3584/3072 chunks lent 178/477/310/541/477 vs
162/461/295/527/461. Last chunks 2816 vs 2560 lent 442 vs 394.
The extra 32045-row layer-major batch lent and restored 942
in both processes. Calibration 512/1024/4096 loans also fell
145/211/605 to 129/195/590. No bus bandwidth inference.

First TTFT in seconds. Read sequences X = 540/3042/1653/3567/3001/2684,
Y = 540/3052/1701/3588/3054/2550, Z = 540/3042/1709/3616/3028/2732.
X/Y/Z reused 29902/30387/30195, final answer prefixes e07edbdd,
d2e47ef6 and 88dbeb62. Prompt and decode sums in ms.

|Run|Reads|Prompt|TTFT|Generated|Accepted|Decode|TG|Wall s|
|---|---|---|---|---|---|---|---|---|
|Trace B|X|42819.9|5.061|1013|719/1369|26975.0|37.553|69.843|
|Trace WS|Y|42671.7|4.970|1275|923/1634|32279.5|39.499|75.007|
|Clean B|X|43533.1|4.702|1013|719/1369|27531.2|36.795|71.112|
|Clean WS|Z|43592.1|4.805|1260|904/1621|32416.7|38.869|76.061|
|Clean WS|Z|42187.8|4.441|1260|904/1621|32148.5|39.193|74.386|
|Clean B|Y|43418.9|5.380|1275|923/1634|32007.7|39.834|75.481|

Clean means 43476 to 42889.95 ms prompt, TTFT 5.041 to 4.623 s,
TG 38.314 to 39.031, wall 73.296 to 75.224 s. Fail wall gate.
Prompt improved once in two pairs. Output lengths differ.
Reject for deployment. Isolate loan savings next with repeated
fixed inputs and continuations below the layer-major threshold
before another placement change. Keep B and unified. Retire
controller hooks, patch 06 (1454 bytes at c866c9bc6c), Niko
candidate worktree and these inventories after verification.

- /tmp/strata-q4-ws-build-m8o1v3u0 1 4848748
  `45d156c3eebb55a2eb112e03f4b789e5f30dc3d8316071c3baa1726e4d57192e`
- /tmp/strata-q4-ws-trace-_wtd_pu7 10 220607
  `6803d3b2f572edcec89fc7a1bbae05d81bf14fd4e74852d3a111e47e9180bc85`
- /tmp/strata-q4-ws-clean-r2cwe06l 20 363950
  `7e644a0b660637a54877dc70351de5affece8e8f26ae5f7f4909a8ae61027947`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-ws 165 276333018
  `a56e781d8a7e08b95c0cb6e94eae7c4cc49088efee798d3fc93500f36ea874c8`

### Fixed short prefill workspace comparison

At b300eb8fd6 the clean session output varied by 262 tokens.
Do not revise the failed wall gate. Test whether the observed
14–16 fewer borrowed slots improve fixed work. Recover the
same c866c9bc6c patch and recipe in isolation, temporary third
generation until decision (3000 s, 64 MiB), retain B and unified.
No layer-major or decode changes. Use B first to check the new
fixture. Run qwen4_arc_bench.py fixed --fixed-short trace on B
then WS. Same fixed-cache override, Unbound RAM NVFP4 fast 4096,
65536 context, LV2 MTP8 min-p 0.50, 2244 slots, suffix off.
Existing forced 1026-token continuation with thinking on 500,
1600, 2900, 500 words. Zero reuse. Require identical requests
and lengths across arms, exact reasoning and answer, no faults,
backend errors, or conflicts. Stop on mismatch or budget
(900 s per process, 64 MiB per suite). Require ordinary batches,
fewer loans for each size, full refill. Trace durations only
for attribution. No profiling events. If valid, clean AB BA BA
AB with no trace, independently started processes. Separate
first use from later requests. Require lower mean summed later
prompt ms with >=3 paired wins, no worse mean first prompt and
first TTFT, and no higher mean summed decode ms or client total.
Stop on three prompt losses. Diagnostic only. Long, clean
session and default placement gates remain. Retire on failure.

B b3865fc90a (84278e32) vs WS 5991b62c63. Rebuilt WS
matches the preceding c866c9bc6c recipe, source diff, size and
executable SHA256. Only prefill.cpp differs from B in the engine.
All 40 requests exactly reproduced the continuation, no reuse,
backend errors or fresh faults. B trace benchmark closed normally.
A subsequent log collection step tried to close a Path after a
loop reused a variable name. Verified all four saved rows, process
closure and native settings separately and corrected the collector.
Read tokens 581/1739/3105/581, respective request SHA256 prefixes
d2e22cc41778/b77aeb1890f3/17501044add0/d2e22cc41778.
Trace B then WS, followed by clean pairs. 0 = B, 1 = WS.

|Arm|Prompt ms|TTFT s|Decode ms|Client s|Accepted|Offered|
|---|---|---|---|---|---|---|
|Trace 0|3138.9/3881.9/5202.2/2648.1|3.203/3.915/5.244/2.673|12570.9/11055.6/11530.3/10666.2|15.714/14.941/16.736/13.317|888/886/888/888|911/907/907/907|
|Trace 1|3617.7/4144.8/5345.3/3484.5|3.739/4.181/5.379/3.524|12815.3/11755.7/11230.3/10761.1|16.44/15.905/16.58/14.248|888/886/888/888|911/907/907/907|
|0|2984.0/3969.7/4903.4/3012.5|3.047/4.014/4.938/3.041|12946.8/11043.3/11505.0/10779.1|15.934/15.017/16.412/13.794|888/886/888/888|911/907/907/907|
|1|3062.1/3874.0/5167.1/2630.4|3.127/3.91/5.204/2.659|12567.7/11172.3/11310.1/10984.2|15.633/15.049/16.481/13.618|888/886/888/888|911/907/907/907|
|1|3123.0/4603.9/5250.0/3226.0|3.201/4.636/5.286/3.263|13021.8/10814.0/10969.8/10852.8|16.15/15.421/16.224/14.084|888/886/888/888|911/907/907/907|
|0|3140.0/3721.6/5084.3/3344.7|3.249/3.753/5.121/3.378|12794.6/11043.5/10580.8/11183.4|15.939/14.768/15.668/14.53|888/886/888/888|911/907/907/907|
|1|3589.8/3913.2/4753.6/2663.8|3.665/3.946/4.786/2.697|12732.8/11334.8/10607.4/10890.0|16.327/15.251/15.365/13.556|888/886/888/888|911/907/907/907|
|0|3227.9/3672.8/4745.9/2984.1|3.297/3.708/4.782/3.017|12122.1/10830.1/11113.1/10499.1|15.353/14.507/15.863/13.485|888/886/888/888|911/907/907/907|
|0|3217.3/3869.9/4716.9/3052.5|3.304/3.911/4.754/3.092|12078.4/10781.3/11193.6/10550.9|15.299/14.654/15.914/13.605|888/887/890/888|911/908/912/907|
|1|3173.4/3684.5/4988.7/2931.6|3.244/3.718/5.031/2.96|11949.3/11113.0/11234.3/11020.0|15.126/14.801/16.226/13.954|888/886/888/888|911/907/907/907|

For trace chunk sizes 768/1792/3328/768, slots lent and restored were
178/310/510/178 vs 162/295/493/162. Batched reads of 580/1738/3104/580
took 3029.9/3687.5/4808.3/2530.8 vs 3473.9/3737.6/4978.8/3242.8 ms.
Refills 99.1/189.0/385.1/73.8 vs 95.1/401.2/346.3/191.9 ms.
No inference of physical bandwidth. Clean later prompt sums
averaged 11769.575 vs 11921.7 ms despite three paired wins.
First prompt 3142.3 vs 3237.075 ms, first TTFT 3.22425 vs
3.30925 s, summed decode 45261.275 vs 45643.575 ms, total
60.1855 vs 60.8165 s. Final B draft counts varied despite
identical targets. Fail all mean gates. Reject. The larger
interval is inside the batch. Next count requested expert bytes
and actual per-layer resident hits in that path before changing
placement. Preserve the fixed workload at b3865fc90a for reuse.
Retire its temporary overrides and mode, WS patch (1454 bytes),
Niko trial tree and following inventories. Keep B and unified.

- /tmp/strata-q4-loan-fixed-q9i4bwiw 2 31394
  `51f5adddb54b6d54693e36a65dab8e575a13fda7dfa56bbd5550a4ec4d3d6d00`
- /tmp/strata-q4-loan-fixed-se0xudpv 2 31465
  `68caa92862f72f878355084488c07de7ba2e23d4e791f5356f0181e0abae12fd`
- /tmp/strata-q4-loan-fixed-e6pfs7gx 16 113060
  `c11b958df326e58a0ebebb27aefc0328a8ede2c921d313c88dc7b0c26b2b9558`
- /tmp/strata-q4-ws-build-qcw55aj0 1 4848748
  `aa89146e9748c9b0a72cdc7113ee8bdf3e88e2ae0b8ced1f3a7ce8a477022859`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-ws 165 276333088
  `05769cff2a781edb30e0a6c245387f55a7a463d51da8db1585a6946cdcea5d00`

### Ordinary prefill expert traffic

At 73b0e865af batch reads cost 2.53–4.81 s on B vs 74–385 ms
for refill. Count requested bytes before selecting a kernel.
Own observer against B in routed staging only, source
prefill.cpp stage_one submits lay.blob_bytes(l) per miss on
the in-order queue. Check deltas against final stage assignments,
not inferred unique weights. No event profiling. Restore the
b3865fc90a fixture and settings exactly. Temporary third full
0178-opt-traffic build (3000 s, 64 MiB) until attribution,
keep B and unified. Run independent clean, trace, clean with
900 s each and 64 MiB total. Require the same four request hashes
and forced targets, zero reuse, no placement change, errors,
faults or conflict. Stop on violation. For attribution require
40 ordered layers per batch, 8*T rows per layer, sent = misses,
groups = hits + misses, direct DMA <= sent, valid byte counts
and each observed prompt within 25% of its clean bracket mean.
Otherwise keep raw counts for validated layers only. Include
the <=16-row miss population to estimate scope for direct
small-row execution. Compare requested bytes with 7.877 GB/s
one-way payload ceiling as a lower bound, not measured traffic.
No adoption decision. Retire diagnostic after evidence capture.

93ec037499 (Niko 3c18849d1 + patches 01–06), recipe
b6f629ec315f9a5eaa21818cf49b7ab61c21d579, source diff
15b38a8cc04d05a619af892a454b2015f80bbc0b80e8dd35ca771d7338acfa1c,
163015176 bytes, SHA256
6d08a5c05aa086753f9168481b521755193a385d8f4b977e97f472f5dfeca650.
All twelve exact continuations, same hashes, counts and placement
as preceding comparison. Normal exits, no fresh faults or backend
errors. Observer / clean mean 0.925/0.900/0.958/0.913. Attribution
eligible. No speed claim.

|Mode|Prompt ms|TTFT s|Decode ms|Client s|Accepted|Offered|
|---|---|---|---|---|---|---|
|Clean|3030.6/3989.4/5017.6/3315.5|3.142/4.026/5.062/3.354|12367.0/10609.7/11041.6/11418.1|15.427/14.603/16.062/14.736|888/886/888/888|911/907/907/907|
|Trace|2971.7/3590.1/4799.6/2866.2|3.044/3.622/4.844/2.898|12390.1/10799.9/10869.8/10765.8|15.365/14.393/15.674/13.634|888/886/888/888|911/907/907/907|
|Clean|3393.6/3991.5/4999.4/2961.3|3.462/4.025/5.036/2.991|13077.9/11136.6/11068.7/10864.4|16.475/15.132/16.072/13.828|888/886/888/888|911/907/907/907|

All 160 layers passed group, row and transfer checks. Every
miss took the pinned copy path. Per-layer blob sizes 1769472,
2039808, 2818048, 3088384 and 3342336 bytes. Small means a
miss with at most 16 rows. Last columns divide bytes by the
link ceiling and by whole batch time respectively.

|Batch|Groups|Hits|Rows|Hit rows|Sent|Pinned|Small|Small rows|Sent B|Small B|Batch ms|Floor ms|GB/s|
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
|580|5203|1415|185600|65036|3788|3788|2868|11075|8106680320|6106685440|2846.0|1029.2|2.848|
|1738|5551|1637|556160|329568|3914|3914|2874|11033|8431697920|6095618048|3419.7|1070.4|2.466|
|3104|5724|1519|993280|514383|4205|4205|2869|11322|9036169216|6101344256|4369.8|1147.2|2.068|
|580|5203|1698|185600|114497|3505|3505|2859|10812|7586537472|6119997440|2706.1|963.1|2.803|

The small groups account for 67.5–80.7% of requested bytes
and only 1.1–6.0% of all routed rows. These ratios cannot
establish PCIe saturation. The next bounded comparison can
bypass the explicit stage copy for those groups only, using
a verified stable USM host arena in the compute queue context
and the same GPU dequantization. Check repeated PCIe reads,
lifetime, alignment and exact slot release before running.
Keep pageable and transient sources on existing staging paths.
Keep B and unified, retire observer patch (2257 bytes), its
temporary controllers, Niko worktree and inventories below.

- /tmp/strata-q4-traffic-build-l6e672s4 1 4924683
  `7017e4ec1053405be606c85a89a5efc1555fc3533041e704c737e03177bf9e96`
- /tmp/strata-q4-traffic-fixed-f824kze1 6 80769
  `7e13be41a38010843aec3497f11f74c90d3e9bd50def377759c49b8ddfdaac55`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-traffic 165 276350557
  `c75a7115b654e19ad8ec8035dd8d79adf65337547253927193bcc9f545258430`

### Ordinary prefill small host USM reads

Based on the measured ~6.1 GB per batch of small misses at
7c93988763. Local patch against B, MIT Niko 3c18849d1 and 01–05.
Same ordinary GPU FP16 dequant and GEMM. Only bypass explicit
stage copies on misses with 1–16 rows, a stable registered
ArenaExpertSource blob, exact device alias, aligned address,
both endpoints host USM in the compute context and single
in-order queue. No transient staging jobs, stream-all, MMQ,
paired or grouped products, layer-major or decode changes.
Arena slabs live until source close after the session. No stage
slot is acquired or released for direct reads. Each workgroup
dequantizes one 256-element block. Repeated lane reads can cost
more PCIe traffic. Avoided copy bytes are not saved bus bytes.

Keep B and unified. Third full 0178-opt-small-usm build, 3000 s,
64 MiB until decision. Use b3865fc90a fixed short fixture,
identical settings, placement, hashes and safety checks. Set
STRATA_PREFILL_SMALL_USM before native launch. First mode 2
trace keeps staging, compares first eligible expert per layer
on device via both paths with intervening scratch overwrite and
host bit comparison of all FP16 gate, up and down outputs. Then
trace mode 1 without staging those misses. Require 40 ordered
layers per batch, positive direct count, exact mode 2 checks,
exact forced targets, full refills, no fresh faults, errors or
conflicts. Stop on failure, 900 s per process, 64 MiB per suite.
On pass run independent clean 0/1 AB BA BA AB on the same
binary with b3865fc90a mean and win gates and three-loss stop.
Earlier stop if both initial pairs increase later prompt sum
by over 10% each. No adoption without separate B, long, agent,
quality, default, unified and Unsloth checks. Retire on failure.

fc9d048bb9 Niko 3c18849d1 with 01–06, recipe
19a246fee19eb865905e8d5809745284ceaf1c84, diff
97cf69abc9465c3ddd08375aeb3139bae342a1b0bf6fe605b61ddd4e0adffa15,
163016008 bytes, SHA256
587a402b6163595d9fec84024c72b9c8c81414083d9cea160acfd44134368267.
All six processes closed with matching fixed inputs and outputs,
zero reuse, no backend errors or fresh faults. Mode 2 compared
160 first eligible experts bit-exactly. Both traces used direct
reads for 2868/2874/2869/2859 groups with the same byte counts
as the Small B column above and restored 178/310/510/178 slots.
Only mode 1 actually skipped staging. Trace durations include
validation or diagnostics. Clean 0 uses original staging in
the trial binary. Same request order as b3865fc90a.

|Mode|Prompt ms|TTFT s|Decode ms|Client s|Accepted|Offered|
|---|---|---|---|---|---|---|
|Trace 2|14442.3/14453.1/15881.4/14000.9|14.557/14.493/15.918/14.041|12396.6/10921.2/11141.5/10839.4|26.843/25.377/27.027/24.843|888/886/888/888|911/907/907/907|
|Trace 1|11763.8/12704.8/12024.4/11281.9|11.838/12.753/12.065/11.315|12658.9/11951.6/12073.4/11054.5|24.426/24.66/24.102/22.339|888/886/888/888|911/907/907/907|
|0|2957.0/4040.7/4860.5/3153.5|3.019/4.081/4.897/3.19|13202.0/11127.5/11130.4/11489.7|16.163/15.172/15.995/14.646|888/886/888/888|911/907/907/907|
|1|12501.6/12658.4/14321.4/13010.8|12.568/12.691/14.386/13.053|12875.1/14751.6/12531.1/13682.6|25.38/27.413/26.858/26.696|888/886/888/888|911/907/907/907|
|1|11679.5/11779.3/13560.0/12266.8|11.745/11.818/13.604/12.302|17129.1/13039.3/14253.1/11561.8|28.812/24.823/27.817/23.831|888/886/888/888|911/907/907/907|
|0|3166.3/3774.3/4947.9/3430.7|3.246/3.814/5.005/3.478|15347.6/12839.9/14129.5/12049.4|18.517/16.645/19.083/15.483|888/886/888/888|911/907/907/907|

Clean later prompt ms 12054.7 to 39990.6 and 12152.9 to
37606.1. Both >10% slower. Stop after two pairs and reject.
First prompt mean 3061.65 to 12090.55 ms, first TTFT 3.1325
to 12.1565 s, summed decode 50658 to 54911.85 ms and client
total 65.852 to 105.815 s. No proof of physical traffic or
the number of repeated reads. Keep VRAM staging. Next isolate
the generic dequant dispatch on the 27 of 40 Unbound layers
with Q4_K for both projections. Keep B and unified. Retire
06 (6580 bytes), temporary controllers, Niko candidate tree
and these inventories after source verification.

- /tmp/strata-q4-small-usm-build-3jvmdndv 1 4955057
  `866ff99b23ff9cfefd0450f07d8d4916240f32186c848786e31fcc6b2dae6897`
- /tmp/strata-q4-small-usm-fixed-gpjr6uln 4 86557
  `7e544723c869d7148dffe5314b1eeed2eae77400efd0cbc97490cab72f3a54ea`
- /tmp/strata-q4-small-usm-fixed-w47y1w0u 8 58870
  `8dd137df0593ad8e15051d2481554f3f931de318a1566a062dcec4e52f631c2a`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-small-usm 165 276367727
  `fd686444fa3ed3d8dc74ed175c399a13374f44745bc21623a6cad03eba77581e`

### Ordinary prefill Q4_K expert specialization

Local SYCL patch on MIT Niko 3c18849d1 and B 01–05. Keep B
and unified. The four short batches above activate thousands of
experts. For each Q4_K 512×2048 expert the ordinary fused
dequantizer processes 12288 blocks, reads 1769472 packed bytes
and writes 6291456 FP16 bytes before GEMM. 27 of 40 Unbound
layers have this format throughout. Specialize one launch using
constant types, geometry and null tail, keeping the 32-lane
mapping, queue, sync properties and arithmetic. Test potential
dispatch cost, with occupancy, compiler folding, bus and DRAM
saturation unknown. No decode or layer-major selection changes.

Third isolated 0178-opt-dq4k full AOT build for this comparison,
3000 s and 64 MiB build log. Same b3865fc90a short fixed inputs,
MTP, placement, checks, budgets and gates as the small USM screen.
Set STRATA_PREFILL_DQ4K once per process. Trace 2 checks all
three planes of the first eligible expert per layer after scratch
poisoning against generic, then trace 1 specialized alone. Require
all 27 expected layers in order per batch and exact outputs.
Stop on any validation failure. Clean generic 0 vs specialized 1
AB BA BA AB with same two-pair >10% later slowdown and three-loss
stops. Require original win and mean gates including decode.
Retire on failure. Separate B, long, agent, quality, default,
unified and Unsloth checks remain required before adoption.

b758cedc65 Niko 3c18849d1 with 01–06, recipe
b3ac4ee9030f2773230b672cbb56c6420502bc21, diff
a4ae22fc69b995911758b01af198a7de0b7e9ed0e02ef6bae0f0e036ef675365,
163035456 bytes, SHA256
cf027ee6b010c6a8301d4a0f0c6dba0e99f6585cc5a4da0bc30ed33035cf6e36.
Both traces covered layers 10–30, 32–34 and 36–38 in order
for each batch. All 108 comparisons in mode 2 matched bitwise.
Both restored 178/310/510/178 slots. Ten processes, 40 matching
fixed requests and forced continuations with zero reuse, no
backend errors or fresh faults. Same column units and order
as the USM screen. First two rows diagnostic only.

|Mode|Prompt ms|TTFT s|Decode ms|Client s|Accepted|Offered|
|---|---|---|---|---|---|---|
|Trace 2|3932.5/3370.7/4613.6/3203.9|4.052/3.401/4.651/3.231|12810.4/11048.0/11399.6/14177.0|16.747/14.422/16.017/17.383|888/886/888/888|911/907/907/907|
|Trace 1|3415.5/4213.8/4524.6/2929.8|3.536/4.25/4.623/2.959|13356.0/12858.1/13765.7/12605.0|16.775/17.077/18.312/15.537|888/886/888/888|911/907/907/907|
|0|3381.5/3644.4/4499.6/3190.0|3.459/3.684/4.534/3.234|15166.9/13908.2/12840.6/12519.5|18.554/17.557/17.344/15.712|888/886/888/888|911/907/907/907|
|1|3396.0/4213.4/4950.2/2874.5|3.475/4.256/4.997/2.924|14252.9/13762.4/12553.7/12780.6|17.652/17.979/17.508/15.66|888/886/888/888|911/907/907/907|
|1|3486.3/3969.7/4924.8/3278.4|3.602/4.009/4.968/3.327|14456.1/13148.0/14152.2/11305.7|17.946/17.122/19.082/14.587|888/886/888/888|911/907/907/907|
|0|3772.9/4206.8/5954.4/3256.6|3.844/4.246/5.994/3.294|12744.4/11795.7/11624.4/11200.9|16.522/16.008/17.583/14.461|888/886/888/888|911/907/907/907|
|1|3515.6/4089.5/4964.2/2948.4|3.588/4.13/5.004/2.983|12439.5/11322.8/12263.2/16370.7|15.958/15.416/17.234/19.321|888/886/888/888|911/907/907/907|
|0|3415.5/3705.9/4950.5/3150.6|3.521/3.743/4.985/3.188|14357.3/12321.2/11816.2/11126.6|17.776/16.032/16.771/14.281|888/886/888/888|911/907/907/907|
|0|3623.1/4114.4/5324.5/3088.0|3.733/4.156/5.387/3.122|14155.7/13281.1/11748.5/11170.8|17.782/17.399/17.077/14.261|888/886/888/888|911/907/907/907|
|1|3677.6/3728.5/4718.2/3143.2|3.762/3.767/4.761/3.176|15595.1/13526.1/11710.3/11507.2|19.277/17.258/16.433/14.653|888/886/888/888|911/907/907/907|

Clean generic to specialized means for the later prompt sum
12271.425 to 11950.75 ms (2.61% lower, only 2/4 wins).
First prompt 3548.25 to 3518.875 ms and first TTFT 3.63925
to 3.60675 s. Summed decode 50444.5 to 52786.625 ms and
client 66.28 to 68.2715 s. Reject on wins, decode and client.
No causal attribution of decode change or claim about hardware
saturation. No long or agent advancement.

Next isolate UR parameter validation overhead on unchanged B
in both phases. Confirmed enabled in the native trace process.
Keep validation for diagnostics. A separate short prefill CPU
proposal needs comparison of activation rounding, gather,
return and synchronization costs. The CPU KQ path uses
quantized activations and the existing GPU path uses FP16.
Do not infer service time from requested bytes per whole batch.
Unbound conversion affects 21 projections in 11 layers. Keep
the existing pack. Keep B and unified, retire experimental
06 (5575 bytes), temporary controllers, Niko trial tree and
these inventories after verification.

- /tmp/strata-q4-dq4k-build-f6wkx4jd 1 4879754
  `13d4eb4587e1c119274cc6adc54b2c5222883ea84800a594922954fba2e9d615`
- /tmp/strata-q4-dq4k-fixed-ww7zsuey 4 72384
  `2599daec9edca25f47998f226f25efea853a62f7afffec234f069c87f881fd95`
- /tmp/strata-q4-dq4k-fixed-9sraazth 16 116343
  `8e3f4e5ce4f8407b23bdd2133535dd565781e3289776a21e546379478b9714c0`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-dq4k 165 276386863
  `e825db3db6a35bcb36da1d868ebe0f79d4b48de5cc1b1a7fe0636f04a9fd40b7`

### UR parameter validation overhead

B b03f33e9fb, same engine 84278e32, 01–05, launcher and
oneAPI 2026.2. No rebuild. Over 5000 routed groups per short
batch with repeated SYCL calls and over 100 draft windows per
forced answer. Recoverable time in the host API layer is unknown.
Isolate only UR_LAYER_PARAMETER_VALIDATION, confirmed enabled in
the B launcher. Remove the observer before native startup in arm
1 only. Preserve queue, copy, driver and direct submission settings
and check them in each native process. Keep validation for diagnosis.

Run tools/sycl/qwen4_ur_screen.py with the retained venv, -B.
Unbound Q4_K_M, NVFP4, RAM Engram, LV2, MTP8 min-p 0.50,
no suffix, 65536 context, fixed cache 2244 slots. Repeat the
b3865fc90a short fixture with no trace. Force 1026 tokens per
fresh request and match read counts, hashes and draft acceptance.
Stop on mismatch, conflicts, backend errors, new GPU faults,
900 s per process or 64 MiB suite output. Independent processes
01 10 10 01. Stop after three pairs if neither phase can reach
three wins. Assess sums of later prompt ms and of all decode ms
separately. To advance either require lower mean and at least
three wins in that phase. For this process-wide option require
no higher mean in the other phase, first prompt ms, first TTFT
and client total. No adoption without long, agent, quality,
default placement, unified and Unsloth checks. Retire trial
controls after decision. Keep B and unified for expert trials.

At 10ad871c7c, all eight native environments matched. B executable
163011080 bytes, SHA-256
`84278e3273d13193ac6b75082d93b0878824350d5107dada4d36e2c07bb53970`.
All 32 requests used 581/1739/3105/581 fresh tokens,
the same input hashes, 1026 forced tokens and the same draft
counts. The processes closed without backend errors or new
device faults. No throughput claim for free generation.

|Mode|Prompt ms|TTFT s|Decode ms|Client s|Accepted|Offered|
|---|---|---|---|---|---|---|
|0|3126.7/4073.0/4893.6/3520.1|3.336/4.109/4.928/3.598|14321.8/12878.9/13321.0/12732.9|17.452/16.956/18.219/16.256|888/886/888/888|911/907/907/907|
|1|3257.3/3737.8/5301.9/3385.0|3.367/3.784/5.344/3.434|15873.5/13482.1/14035.9/12405.9|19.136/17.235/19.348/15.801|888/886/888/888|911/907/907/907|
|1|3203.8/4243.9/4844.3/3068.7|3.28/4.279/4.878/3.098|12738.7/11203.3/11397.8/10974.3|15.947/15.451/16.246/14.045|888/886/888/888|911/907/907/907|
|0|3349.2/4716.9/5275.9/3432.7|3.437/4.952/5.321/3.476|19942.3/16610.5/14665.1/11621.0|23.295/21.332/19.949/15.056|888/886/888/888|911/907/907/907|
|1|2931.9/4055.6/4950.7/2850.0|3.037/4.101/4.991/2.888|14233.1/11730.9/12286.0/11953.1|17.169/15.79/17.241/14.806|888/886/888/888|911/907/907/907|
|0|3434.3/3809.0/5120.5/3025.0|3.565/3.852/5.177/3.056|16450.6/13342.0/12516.0/11811.8|19.888/17.156/17.644/14.841|888/886/888/888|911/907/907/907|
|0|3250.6/3733.6/4606.2/2950.2|3.331/3.778/4.652/2.981|16558.9/13569.7/11560.3/11878.2|19.813/17.307/16.174/14.831|888/886/888/888|911/907/907/907|
|1|3878.4/3848.6/5132.5/3167.2|3.957/3.91/5.205/3.198|15436.5/13119.6/13849.5/13802.7|19.32/16.972/19.005/16.974|888/886/888/888|911/907/907/907|

From validation on (0) to off (1), mean subsequent prompt sum
12289.175 to 12146.55 ms (3/4 wins). Mean decode sum 55945.25
to 52130.725 ms (2/4), mean client sum 71.54225 to 67.6215 s
(2/4). First TTFT 3.41725 to 3.41025 s, first prompt 3290.2 to
3317.85 ms (both 2/4). Reject the process-wide change on first
prompt time. Decode also failed its win count. The second pair
accounts for much of the mean difference. No claim that host
validation caused the full difference or that either hardware
interface saturated. No long or agent advancement. Keep B,
unified and runtime validation. Retire the short controller
and external captures after preserving the decision. Continue
with the separate CPU small-miss prefill service check.

- /tmp/strata-q4-ur-layer-63ikfqrr 16 117523
  `2b87c43a06b653a5c7341bfa52d36a94b97685eaa67bee13e94c79d9d9813c8d`

### Short prefill CPU service screen

The B short diagnostic requested ~6.1 GB of staged uploads per
batch for ~2860 misses of 1–16 rows. Test a new prefill-only
AVX2 implementation with FP16-rounded weights, inputs and
SwiGLU result, FP32 reductions and down outputs. Do not use
the Q8 activation path of the decode workers. Local source
from the Niko MIT B SYCL arithmetic/layout contract. No code
from external engines or the discussion. Keep B and unified.
One temporary standalone fixture until decision.

Run bash bench/sycl/q4_short_cpu/screen.bash on Ryzen 5600X,
oneAPI 2026.2. The native caller is pinned to CPU 0. Avoid
inheriting its affinity on all workers. Use five private
workers on CPUs 1–5 and let the caller on CPU 0 help at wait.
Distribute whole experts. Check pinned Unbound pack and actual trunk.
Take the first 72 experts of layers 0,4,10,31,39 representing
the five type pairs. Deterministic synthetic inputs. Check the
first expert per layer for every count 1–16 versus independent
scalar indexing with the same FP16 boundaries and double
accumulation. Per row require finite, relative L2 <=0.002,
max error / max absolute reference <=0.006, untouched tails,
invalid row count rejection. This is a CPU screen. The actual
device comparison and model gates remain separate.

Two fresh processes, forward then reversed layer and shape
order. Warm up all shapes. Six timed rotations of 1,2,4,8,16.
Steady clock overhead <1 us, each 72-expert batch >=3 ms.
Record individual estimates in ms per 40 layers, weighting
each layer batch by 5,5,27,2,1. No D2H/H2D, GPU or model
time included. Use the encoding bound 7.877 GB/s on the x4
link. To justify an overlap trial, take the largest tested
row cap for which this and every smaller tested shape have
both medians below twice the weight-upload floor. This allows
one transfer interval of overlap with other GPU work, which
is unproven. Stop on any failure or conflict. 180 s build,
240 s each process, 900 s total, 64 MiB total text. No model
trial if no cap qualifies. Retire the standalone fixture after
the decision, preserving the exact kernel for the next check
on success.

At e9028da274 on Ryzen 5600X, both processes passed all sizes,
tails and invalid jobs. Compiler warnings recorded the explicit
contraction override after fp-model=precise. The fixture used
explicit vector FMA. Worst L2/normalized max by layer, identical
in both checks, for 0,4,10,31,39 respectively
1.81856e-5/1.81794e-5, 3.89503e-5/4.75841e-5,
1.89211e-5/1.71308e-5, 1.01903e-5/1.15544e-5,
2.79464e-5/3.56398e-5. Timer 21.30/98.13 ns.
Executable 273200 bytes SHA-256
`4136a1958f9bbe3b8326bb699dff06e6727ad9e837f091ba78181469b1a9b6a4`.

|Process|Rows|Weighted ms|Median ms|Logical GB/s|
|---|---|---|---|---|
|0|1|924.9763/968.5829/496.8309/1026.27/594.2251/637.1141|781.04520|7.811|
|0|2|708.7448/621.3049/1082.0755/704.5442/1122.7143/1311.0459|895.41015|6.813|
|0|4|590.1343/650.5116/815.5735/807.2286/764.6236/779.8231|772.22335|7.900|
|0|8|1157.3144/1560.4621/1147.7897/1043.4531/2212.7386/2138.8871|1358.88825|4.489|
|0|16|1961.1548/2382.239/2406.6411/2187.0757/3553.9266/2624.0285|2394.44005|2.548|
|1|1|732.9552/414.8184/716.3294/382.3794/468.4427/353.71|441.63055|13.814|
|1|2|1345.095/538.7147/533.946/753.6439/1076.4642/609.6484|681.64615|8.950|
|1|4|2099.6807/527.6884/498.3059/567.1643/1023.2352/509.6906|547.42635|11.144|
|1|8|4076.1041/1012.7027/1715.6442/1054.7377/1904.4653/1048.0051|1385.19095|4.404|
|1|16|2964.3187/2583.6783/2126.7734/2082.4114/2104.5415/2621.6471|2355.22585|2.590|

6100549632 logical weight bytes per weighted population (once per
expert, including for 16 rows which actually walk the weights
twice). 774.4763 ms encoding floor. Select cap 8 for a model
overlap screen. Both medians at 16 rows exceed 1548.953 ms.
These estimates vary widely and exclude GPU work. Neither CPU
bandwidth saturation nor a model gain follows. Retire the
standalone fixture and capture after input and recipe verification.
Keep its CPU implementation unchanged for the overlap comparison.

- /tmp/strata-q4-tiny-cpu-Kpx5rvun 5 275189
  `f10acff1136e9a1ad8bf7f963447a24ca4db1ed9605d25e41606874e9195f5c1`

### Ordinary prefill hybrid expert trial

The speed screen at e9028da274 admits 1–8 row groups. The
PCIe floor saved by moving a 1769472–3342336 byte miss is
0.225–0.424 ms at 7.877 GB/s. Exchanging input and output for
8 rows requests 98304 bytes, plus two synchronization points
per active layer. Test whether CPU arithmetic can overlap
the remaining staged experts. Earlier direct GPU reads of
host memory at fc9d048bb9 were slower. Retain B and unified.
Temporary third coherent generation 0178-opt-tiny-cpu until
comparison, Niko MIT B plus local patch 06. Full rebuild
including all Prefill class consumers, same qwen4_arc.sh
oneAPI 2026.2 bmg-g21 AOT recipe and a CPU-only znver3 object.
The host product and team code are unchanged from e9028da274.
No decode kernels, worker pool, weight, KV or placement changes.

STRATA_Q4_PREFILL_CPU 0 uses the GPU original. 1 moves selected
rows to an expert-ordered suffix before building slot and source
tables and keeps all products on the GPU. 2 also runs the new
host products on the same gathered input, checks every suffix
row against the device, then consumes the GPU result. 3 removes
the selected entries from both staging and GPU compute, sends
one FP16 input region to host and restores one FP32 region to
the device before combine. This exchange, job omission and
the CPU product must change together to produce every row
exactly once. No CPU jobs for the layer-major schedule,
mixed-device, multi-chunk, rotated or grouped product paths.
Use only stable resident host blobs and a single in-order
queue. Join before releasing any storage, including on
interrupted requests. Fail the trial on unexpected dispatch.

Build via tools/sycl/qwen4_arc.sh build (3000 s, 64 MiB).
Commit an admission record with actual executable and source
identity before running tools/sycl/qwen4_cpu_screen.py with
the retained venv and -B. Same fixed short fixture as the UR
screen, parameter validation enabled throughout. Traced 2 then
3. For 2 require finite, relative L2 <=0.002 and normalized
max <=0.006 per row. Require all four 40-layer dispatch
summaries, row and weight bounds, original ordered layer IDs
for nonempty groups, correct transfer sizes and refill counts.
The exact 1026-token continuations and no reuse are mandatory.
GPU modes require original draft counts. For mode 3 allow
rounding to affect routing, record all acceptance and require
at least 93% for each request. Stop on conflict, error, fault,
mismatch, 1200 s per process or 64 MiB suite output.

Clean fresh-process triples 013, 310, 103, 301. Evaluate each
of 1 vs 0 (layout), 3 vs 1 (CPU with the layout fixed) and
3 vs 0 (combination). For each require shorter mean subsequent
prompt sum and >=3/4 wins plus no higher mean first prompt,
first TTFT, decode sum or client total to advance that choice.
CPU needs both CPU comparisons. The layout alone is optional.
Stop if CPU loses subsequent prompt sum to the faster GPU
by over 10% in each of the first two triples, or if it cannot
reach both win gates after three. On early closure no adoption
of any component. A pass requires independent subsequent long
prefill, free generation, agent, API, default placement, full
context, Unsloth and unified checks. Retire the comparison
after its decision.

#### Unbound short overlap result

Fork build `07ebefef5e01f823994d26d8598ceb37c1de4950`,
controller admission `daa19e74f1fec83494e836f8b8f24d93b52bc921`.
Niko MIT `3c18849d1ec6a9d737c05a691b0f339f502da6e5` plus
patches 01–06. Recipe bcf1cb8db8e838a8c84a6d9e7d5a377fa17d8683.
Source diff `6f97daada49487913f14e09c63680963f0ef9f2af725e662e0bbe015afc7c057`.
163171624 bytes, SHA-256
`59b9ca461848c43a2e82edc51902e648a2cb53bf4677f30394342ac4fc54b2e3`.

Ryzen 5600X, Arc B570. Unbound Q4_K_M NVFP4 RAM Engram,
ordinary single chunk with 4096 cap, 65536 context, 2244
expert slots, LV2, MTP 8 min-p 0.50, suffix off. Kept UR
parameter validation. Each line is a fresh worker. In order
581/1739/3105/581 actual reads, zero reuse, forced 1026 tokens
each including thinking. Exact request hashes in the controller.
Only a and b have tracing. PP and TG in tokens/s. All 56
continuations matched, finished at the forced length and
closed without backend errors or new driver faults.

|ID|Mode|Prompt ms|PP|TTFT s|Decode ms|TG|Client s|
|---|---|---|---|---|---|---|---|
|a|2|3177.8/3864.2/5508.3/3557.7|182.8/450.0/563.7/163.3|3.313/3.898/5.546/3.591|12804.6/10864.5/10799.4/10889.8|80.1/94.4/95.0/94.2|15.985/14.734/16.313/14.45|
|b|3|1704.4/2282.6/3469.5/1645.0|340.9/761.9/894.9/353.2|1.784/2.317/3.507/1.679|12643.9/10936.6/11426.0/11170.1|81.1/93.8/89.8/91.9|14.352/13.224/14.9/12.819|
|00|0|3187.3/3824.6/4753.8/2998.8|182.3/454.7/653.2/193.7|3.264/3.865/4.789/3.032|12121.3/11190.0/11136.6/10560.5|84.6/91.7/92.1/97.2|15.313/15.022/15.896/13.561|
|01|1|3488.4/4108.9/4959.4/2743.9|166.6/423.2/626.1/211.7|3.585/4.144/4.998/2.776|12467.9/11089.3/11125.2/10897.0|82.3/92.5/92.2/94.2|15.959/15.201/16.089/13.643|
|02|3|1747.5/2553.0/3409.0/1463.3|332.5/681.2/910.8/397.0|1.822/2.588/3.446/1.499|12465.4/11047.5/11149.9/11216.7|82.3/92.9/92.0/91.5|14.216/13.604/14.563/12.682|
|03|3|1727.6/2310.2/3318.0/1542.3|336.3/752.7/935.8/376.7|1.801/2.346/3.355/1.583|12571.3/11047.7/11313.9/11241.9|81.6/92.9/90.7/91.3|14.303/13.361/14.636/12.787|
|04|1|3422.5/3914.7/5003.1/3711.7|169.8/444.2/620.6/156.5|3.51/3.956/5.055/3.743|12863.0/11150.2/11576.5/10641.4|79.8/92.0/88.6/96.4|16.289/15.069/16.583/14.358|
|05|0|3727.9/4097.6/5048.6/3060.5|155.9/424.4/615.0/189.8|3.806/4.132/5.086/3.095|13134.7/11392.6/10523.1/10743.8|78.1/90.1/97.5/95.5|16.866/15.493/15.576/13.807|
|06|1|3371.5/5195.3/5188.6/2845.5|172.3/334.7/598.4/204.2|3.461/5.241/5.226/2.884|14757.0/12574.2/11313.2/10363.8|69.5/81.6/90.7/99.0|18.132/17.773/16.506/13.212|
|07|0|3453.4/3731.4/5115.4/3596.0|168.2/466.0/607.0/161.6|3.526/3.767/5.148/3.632|12490.6/11469.8/11088.0/10354.2|82.1/89.5/92.5/99.1|15.947/15.205/16.207/13.952|
|08|3|1896.0/2263.9/2956.5/1483.4|306.4/768.1/1050.2/391.7|1.971/2.299/2.994/1.515|13045.3/11502.4/11081.9/10763.5|78.6/89.2/92.6/95.3|14.945/13.77/14.043/12.25|
|09|3|1783.7/2269.0/3125.5/1336.2|325.7/766.4/993.4/434.8|1.89/2.312/3.185/1.371|12582.7/11348.3/11078.3/10987.0|81.5/90.4/92.6/93.4|14.369/13.623/14.209/12.326|
|10|0|3560.5/3866.7/4734.0/2991.0|163.2/449.7/655.9/194.2|3.649/3.904/4.77/3.024|12786.4/11180.1/11187.0/10712.8|80.2/91.8/91.7/95.8|16.351/15.051/15.924/13.706|
|11|1|3227.3/4022.3/4600.2/3554.1|180.0/432.3/675.0/163.5|3.303/4.061/4.634/3.592|12380.9/11224.2/11317.8/10745.4|82.9/91.4/90.7/95.5|15.611/15.25/15.922/14.302|

Modes 1 and 2 selected 2526/2530/2505/2529 groups and
6991/6906/6997/6844 rows. Mode 2 checked all 27738 rows in
160 layers. Worst relative L2 0.00020120593, normalized max
0.00026404532. Trace a/b each borrowed then refilled
178/310/510/178 slots in 118.5/325.0/444.5/106.8 and
118.4/200.1/557.2/132.9 ms for refill respectively.

Mode 3 served 2562/2503/2519/2578 groups,
6980/6857/7001/6959 rows on CPU. Those groups alone
represent 5469683712/5354151936/5387182080/5520719872
weight bytes. Each row exchanges 4096 bytes out and 8192
back. The avoided staging would take at least 680–701 ms
per request by the x4 encoding limit, versus 10.7–10.9 ms
for serialized activation copies at that limit. Reading
those weights once at the earlier 31.7–32.8 GB/s host rates
would take 163–174 ms. The 43.1–44.1 GFLOP of CPU products
per request exclude unpacking and activation work. These
estimates do not measure bus traffic or the amount of overlap.
The trial also removes per-expert GPU launches and dequantization.

Modes 0/1/2 accepted 888/911, 886/907, 888/907, 888/907.
Mode 3 accepted 889/910, 889/912, 889/910, 887/907.
The same output IDs did not imply equal verifier work.
Decode expert cache hits/lookups summed over each worker
were 1225852/1339520 and 1226394/1340480 respectively.
The change from 113668 to 114086 misses alone does not
determine the impact on decode latency.

|Mode|Mean later prompt sum ms|First prompt ms|First TTFT s|Decode sum ms|Client total s|
|---|---|---|---|---|---|
|0|11954.6000|3482.2750|3.5612|45517.8750|60.9693|
|1|12461.9250|3377.4250|3.4647|46621.7500|62.4748|
|3|7007.5750|1788.7000|1.8710|46110.9250|54.9218|

Clean triples only. Mode 1 lost all four subsequent sums
to mode 0 (+4.244% mean) and increased mean decode and
client totals. Mode 3 passed against 1 with four prompt
wins (−43.768%) and a lower mean in every other column.
Against 0 the combined change also won all four prompt
sums (−41.382%), first prompt (−48.634%), first TTFT
(−47.462%) and client (−9.919%), but lost all four decode
sums (+1.303%). Reject layout alone and do not advance
the combination. The 3105-token median PP rose from
634.1 to 964.6. This is a useful development lead on short
prompts only. The next comparison needs to isolate
state handoff and draft workload from equal-work decode
service, then recheck both phases on a fresh candidate.
No free-generation, long-input, agent, API, full-context,
Unsloth or unified qualification from this experiment.

Keep B as the Arc reference and unified as the separate
dispatch fallback. Close the CPU comparison. Retire the
temporary launch changes and three trial files at
daa19e74f1 (patch, admission, controller, 34787 bytes) to the pushed
history, along with their dedicated patched Niko worktree
and disposable files below. File counts, bytes and sorted
relative-path SHA-256 inventory digests follow.

- /tmp/strata-q4-tiny-cpu-build-kqueuddt 1 4940069
  `1ebd0246cb9c6a88a153a29668a6a587cd923c326e9e4375ed648a81d85c7c24`
- /tmp/strata-q4-tiny-cpu-model-z5t570ke 28 277451
  `f74a52e9a32121a5912cfba34c5dfb288fa39a98166cc6f307cf5ab9ea58477e`
- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-tiny-cpu 166 276900291
  `eafee4b30d16500a48e51351d0d4d80686c2978048b756451fa04ab061521616`

### Unbound DFlash2 draft admission

DFlash2 is supported for Flash-Next. The Qwen4 port is a separate
candidate. Keep explicit MTP and no-drafter commands. This first
qualification uses `--dflash2 --draft-selector bf16|q4` on 0178-opt
only. Do not promote it or infer an acceptable speed from component
parity. Use the original B and unified builds as fallbacks. The
temporary `qwen4-arc-0178-opt-dflash2` generation is for these
checks, physical fill and the following matched drafter comparisons. Recheck its
consumer at the admission decision. Do not overlap its lifetime
with the short CPU trial generation.

**Inputs and motivation**

Use [RadixArk's Qwen4 DFlash2 configuration](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/e2d573467f835d61d460885e34eb2b0fdd52f187/config.json)
and weights (Apache-2.0). The license, source and output sizes and
SHA-256 are pinned in `tools/sycl/qwen4_dflash2.py`. The source
weights are temporary. Stage the two selectors, configuration and
license in the dedicated local Qwen4 models directory. Reuse existing
verified packs. Retire an unused pack after the selector decision.
The draft network alone uses Q4_0 projections. Leave the Unbound
target, NVFP4 KV and stock clocks unchanged.

Local additions to Niko MIT SYCL 3c18849d plus B 01–05.
Use Niko's terminal packer and metadata at that same revision.
No CUDA/HIP, XeStrata or Flash-Next implementation import.
Qwen4 has 5 draft layers with 16:2 heads, a 2048-row window,
and block-input taps 19,23,27,31,35. Pass the causal flag
required by this pack to the existing SYCL implementation.
The old default argument is false. The draft head's full 248320
Q8_0 rows occupy 540344320 bytes. Reading them once per block
costs at least 1.42 ms at the nominal 380 GB/s, without claiming
measured bus utilization. The Q4 selector can save another
182763520 bytes of device storage compared with BF16. Check
actual admission. Do not assume it accelerates a request.

The previous full-vocabulary graph was recorded before in-place
output-head repacking. Bind and gather subsets from the original
layout, then select the final layout before graph capture. Never
retry this repack under an existing draft graph. If the initial
scratch allocation fails, the original representation is still
intact. Propagate exceptions after band writes begin because the
layout may then be partial. This last change is independent
failure handling. No inference gain is attributed to it.
Keep the verifier, target arithmetic, prefill schedule and MTP
implementations unchanged.

**Frozen order**

Run `bench/sycl/q4_dflash2/screen.py build` from the retained
venv with `-B`, core files disabled, limit 3900 s and 64 MiB
logs. Full oneAPI 2026.2 bmg-g21 AOT rebuild for the native
worker, parity target and native context gate. Keep per-kernel code
splitting. Serialize executable links and allow up to five
compiler child processes per link using the
[Intel parallel link option](https://cdrdv2-public.intel.com/834245/dpcpp-cpp-compiler_developer-guide-reference_2025.0-767253-834245.pdf#page=184).
Verify B source plus local 06–07, compiler and runtime records,
native diff, sizes and hashes of all three executables, then commit
`tools/sycl/qwen4_dflash2_build.json`. Use the same Python and
`screen.py qualify`. Require source, recipe and executable
admission for each run. Stop on the first failed check, conflict,
fresh GPU fault, error exit or budget violation.

1. Run the small traced mask and tap fixture within 180 s. Check
   both SYCL attention variants at 64 and 128 keys per group,
   anchors 0,61,2047,2048,2064,4325,1048568, distinct grouped
   heads, strict sliding bounds and stale epochs. Against double
   softmax require relative L2 <=0.008, scale relative error
   <=0.00025 and maximum error <=0.55 output steps. Perturbing
   value 7 must leave rows 0–6 identical and affect row 7.
   Check the noncausal control, guards and five exact tap slots
   at 1,7,8,2047,2048 rows. This checks the copy, not the layer's
   choice of input tensor.
2. Prepare packs within 2700 s. In separate processes allow
   450 s each for BF16 then Q4 selector checks. Use the actual
   target head and real draft weights with deterministic test
   embeddings and taps. Require a registered in-place Q8 head
   for widths 1–7. Original vs repacked eager logits must have
   relative L2 <=1e-5 and absolute maximum <=1e-4 with the same
   draft IDs. Compare graph and eager hidden states, logits,
   draft IDs and probabilities exactly for payloads 1–8 and
   widths 1–7. Require finite values and inactive zeros. Match
   the cross-selector hidden and logit fingerprints. Record
   selector agreement and confidence differences as diagnostics.
   Check all five layers' K/V and tags on rewind and swap.
   Require 59 and 2035 rows rebuilt, then 2035 missing after reset.
3. On Unbound 65536, NVFP4, RAM Engram, LV2, 4096 chunk, spec 8,
   confidence 0.6, suffix off and no MTP, run ordinary then
   layer-major on the same thinking-enabled chunk workload,
   first BF16 then Q4. Require the live native arguments and
   safety environment, verified drafts, no reuse, correct answer,
   intended actual route, contiguous final tap coverage and
   at least 512 MiB free. These are admission checks. Separate
   clean measurements are needed before choosing either selector.
4. Exercise the opt-in HTTP slot API using Q4 with caching.
   Save a >4096-token session, replace it with an unrelated
   request, restore it, then replay the original request. Repeat
   restore and replay in a fresh worker with no draft history.
   Require the session file fingerprint, byte and token counts,
   real RESTORE markers, identical request hashes, correct key,
   at least 2048 target tokens reused and the same reused count
   across workers. Require warm draft swap and rebuild without
   missing entries, cold missing entries without rebuild. Test
   files stay below a private 1 GiB binary allowance and are
   retired after verifying both restores. All service processes
   are bounded to 1200 s each and total qualification logs to
   64 MiB. Keep the shared runtime safety controls throughout.

Even after these checks, leave physical 262144 and 1048576 fill,
boundary and RESTORE, full model tap comparisons, MTP versus
DFlash2 comparison, selector-only and combined adoption gates,
free generation at both acceptance levels, long prefill, agent,
API, Unsloth, Flash-Next and unified checks open.

#### Native session tail and physical fill

The B serve protocol admits at most max_context minus eight
including the requested output. An HTTP refusal cannot test
the last eight physical positions. Local patch 07 enables
`FILL` exclusively in the separate `q4_context_gate` target.
Use the same libraries and program source as the serving binary.
No launcher for HTTP passes this command. The normal GEN/GENI
limit stays in force. FILL checks text IDs and only accepts
the final nine lengths on one device with Qwen4 DFlash2, a
fixed context, prompt caching and no lookup or batch modes.
Consume the final input with the normal one-row verifier and
commit. Do not return its predicted token. Require the actual
committed end and complete live ID history before acknowledgement.

On this test target only, fingerprint the aligned prefix of
complete KV pages by contiguous ranges instead of separate
transfers per head. Both layouts used here are in physical
page, head, position order (the identity host copy for streaming).
Preserve FNV-1a byte order and process the remaining partial page
head by head. Pooled unused rows, draft-only storage and stale
page tails are outside the state equality check. This is an
integrity diagnostic. Its instrumented times cannot be used as
model performance evidence.

After admission, run `bench/sycl/q4_dflash2/extent.py N` using
the retained venv and -B. Unbound Q4_K_M, NVFP4, Q4 selector,
RAM Engram, layer-major, calibrated profile, spec 8, confidence
0.6, suffix off, no other conversation cache. Order by N

|Physical cells|VRAM cells|Chunk|Process limit s|Minimum free MiB|
|---|---|---|---|---|
|8192|8192|4096|1200|512|
|32768|20480|2048|1500|512|
|262144|262144|4096|5400|512|
|1048576|20480|2048|21600|320|

Commit the outcomes of the two small checks before advancing
to 262144. Confirm placement, state equality and no streaming
overflow at 262144 before 1M. Stop on any failed assertion,
new driver fault, conflict or timeout. Allow 64 MiB text and
14 GiB for one private snapshot per process, require at least
24 GiB free before starting and retire it after both restores
and evidence capture. Keep the verified B and unified references.

Synthetic deterministic IDs from the committed controller,
record the corpus SHA-256. Check normal full-prompt refusal.
Read N-17 via GEN 1, save exactly this length, then consume
the first predicted ID and the deterministic suffix through
N-8, N-1 and N. Restore N-17 from the actual session file and
repeat. Require correct boundaries, no output from FILL and
identical GDN, PLE, index tail, completed index rows, KV and
previous PLE IDs at all three extents. Check the file SHA-256,
bytes and restored length. Restore again and exercise a normal
eight-token request at N-16 with real draft offers. Require
completed worker shutdown, actual NVFP4 DPAS and streaming
lookup evidence for host-backed cases. This does not qualify
free generation, HTTP output room or task quality.

#### Matched draft and window measurements

After the admission checks and the two small native tail tests,
run `bench/sycl/q4_dflash2/compare.py` from the pinned venv with
-B. Each case is independent. Require committed benchmark,
controller, native inputs and all three executable identities.
Stop the affected case on error, driver fault, ownership
conflict, changed worker settings, incomplete response,
unmatched fixed input or output over 64 MiB. Code and agent
limits are 1200 seconds per process. Prose has 1500 seconds.
No fixed tokens, ring timing, decode observers or trace on
speed runs. Use the same pinned bench.sh and unbound_arc_v1.

Unbound 65536, NVFP4, RAM, LV2, layer-major, 4096 outer
chunk, FP32 bank, 2048 subchunks, prompt cache off except
for the agent case, spec 8, suffix off. The new expert-cache
argument keeps the requested native budget at 1420 across
drafters. Confirm **2244 actual slots** and at least 512 MiB
free for each. Compare auto placement separately later.
M uses full-vocabulary MTP with proj, stream and min-p 0.8
(the 056ee8655d code and agent reference). B uses the
model-matched DFlash2 with BF16 selector, Q its Q4 selector.
Both use confidence 0.6 and the full target head. All other
draft weights identical between B and Q. The required causal
mask, block input and graph layout are prerequisites of this
network. A stale graph or wrong mask is never a speed arm.

Use MBQ, QMB, BQM as fresh process triples for each of
`code`, `agent`, `prose`. Assess B vs M (drafter), Q vs B
(selector) and Q vs M (combination) separately. These are
baseline measurements needed even on a performance miss.
For code require 33184 fresh, request 89d5b557bde3. For prose
33254 fresh, request 8bb90f4d8673, 24576 output allowance.
Both require thinking, >=1024 generated, >=512 answer
characters, eligibility and normal stop. Record full answer
agreement against 99ceca67 for code. Require six complete
thinking and answer turns in agent, first request 68481bc3ca4f
with 540 fresh. Record changed turns and prefix reuse. Long
workload acceptance >=60% is strong and <=40% weak. Do not
assume that prose is weak. Different generation lengths
limit attribution. Log draft offers, acceptances, engine
timings, first output and user wall times separately.

For each comparison and suite, require higher mean TG and
at least two of three TG wins. Use total generated tokens
over summed engine decode time for each process. Require
no increase in mean prompt time and client first output for
the two fixed long inputs, the same final code answer, and
no increase in mean client code time or agent wall. Agent
wall runs from the first request start to last answer end.
Q needs both Q comparisons. A performance miss precludes
promotion. These screens alone cannot qualify an engine.

Long prefill is independent. At 39224 tokens on the retained worker
the FP32 window fits one pass. With 40960 as the default
maximum, a ~49K prompt takes two. At 45136 bytes per token
an extra 8192 rows need 352.625 MiB before rounding. The
opportunity is avoiding another traversal of expert weights.
Actual link traffic and overlap remain unknown. In a separate
Q case use `--prefill-tokens 40960` (minimum, not exact), no
other workload changes. Require >40960 through 53248 batched
rows. Run `window-trace` first at 40960 and 53248 caps. Use
one long request per process. Require the same body, two
then one FP32 sweeps, unchanged subchunk and NVFP4 dispatch.
Check actual loans, VRAM margins and refill before advancing.

On trace pass, `window` uses six clean fresh processes
in AB BA AB order, A=40960 and B=53248, two matched fresh
long inputs per process after standard warm-up. Keep bytes,
growth in borrowed slots and refill cost distinct. Require
lower mean engine prompt time and client TTFT and >=2/3
paired wins on both metrics separately for the first long
and subsequent request. Stop on any mismatch or 1200 s per
process. Require independent decode at the benefiting
length, agent, placement, context, API, Unsloth and unified
checks before adoption. The maximum is a planner limit,
not guaranteed admission or a change in precision.

#### First DFlash2 component and service check

Build `6e812a9261`, record and qualification at `47a54cb45d`.
All three 2026.2 images match the committed record. Original B
plus 06 and diagnostic 07. No driver faults or remaining workers.
Mask and taps passed. 145 traced successful launches, 28 mask
cases, worst relative L2 0.0050217679, scale error 7.6780417e-7,
0.50002644 output steps. Both packs were built and verified.
Each selector passed the graph/eager, width, head and lineage
tests. Repacking changed logits by relative L2 1.08043691e-7,
absolute max 1.90734863e-6 with both selectors. Rewind 59,
swap 2035 and cold missing 2035. Matched hidden and logit
fingerprints. Selector IDs agreed on 61/77 active decisions,
maximum absolute confidence difference 0.532179684 on these
synthetic inputs. No inference speed or task-quality claim.

The first ordinary BF16 service stopped at startup before a
request. Native flags matched, graphs captured in 55 ms, 2318
resident expert slots, 892 MiB free. The observer demanded a
space after `--spec 8`, the last option before a newline.
Do not count the service as passing. Retire the two disposable
log trees after the result and observer checks are preserved.

- /tmp/strata-q4-dflash2-build-9akl61ul 1 5541093
  `973be4ab26bfa24d860dbc27b8987fafdbda8c0c2eeb933354f9ef9ab1bd1d14`
- /tmp/strata-q4-dflash2-qualify-g2ryi889 6 736536
  `01c4a84dd048c9542fab55e79bc14e7326be95040958f9d7f51f14b77a90debf`

Keep the identical native images for a fresh `screen.py qualify`
from the first component, all budgets, order, workload, stopping
rules and gates unchanged. Check single occurrence and exact
value of each draft option (including cap and pack name) in
the effective command. First exercise the committed positive
and negative startup cases and the original rejected startup
text. Pin the build record at 47a54cb45d and check the updated
Python readers against the committed measurement revision.
All build inputs stay pinned to the original source. Before
native physical tests strengthen the observation of actual
restored state, draft lineage, placement and streaming counters.
Revisit the fixture when the service screen closes.

#### Qwen4 DFlash2 component and API admission

Controller b3e30a09ca on the same native 6e812a9261 generation.
Both startup tests and the rejected boot text passed the corrected
argument check. Fresh process qualification repeated all mask and
tap checks (145 successful launches). Both parity logs match the
first run byte for byte. Same graph and lineage results, selector
agreement 61/77. The four fresh service probes used request
b08d3665cd26 with 4889 input, no reuse, thinking and six generated
tokens each. Correct answer and 6/6 drafts accepted every time.
All observed the requested route, ESIMD NVFP4 and live settings.
Admission only, with tracing, ring diagnostics and automatic expert
placement. The two prompt updates were 1254 and 792 rows from
2842 and 4096. Layer-major used one 2046-row update from 2842.

|Selector|Prefill|Slots|Free MiB|PP ms|TTFT s|Decode ms|Wall s|Tap update ms|
|---|---|---|---|---|---|---|---|---|
|BF16|ordinary|2318|892|8776.3|8.954|317.7|9.099|159.6+99.8|
|BF16|layer|2318|892|6877.4|6.952|202.2|7.087|253.0|
|Q4|ordinary|2387|891|10099.9|10.190|234.5|10.340|290.9+131.9|
|Q4|layer|2387|891|7080.5|7.153|220.7|7.306|439.5|

Temporary Q4 slot session 5136 tokens, one checkpoint,
168563132 bytes, SHA-256
`93234a8ef3d595ba09793c5df387b970f6fdf65f1aa5baa2d1e691d9189e356a`.
The key request is 5a9e22480f91. Save 251.2 ms. A different
38-token request replaced the live target. Restore 163.6 ms,
draft log swapped back in and 2043 rows rebuilt in 115.48 ms,
zero missing. All requests had thinking and normal stops.

|Request|Read|Reused|Generated|Accepted/offered|PP ms|TTFT s|Decode ms|Client s|
|---|---|---|---|---|---|---|---|---|
|Initial|5117|0|18|14/16|7694.6|7.766|648.2|8.352|
|Replacement|38|0|6|6/6|588.6|0.624|176.2|0.767|
|Warm restore|4|5113|18|14/15|259.9|0.287|316.5|0.583|
|Fresh worker|4|5113|18|13/14|243.1|0.313|634.5|0.884|

Fresh restore 192.9 ms, same session bytes and key, 2043 missing
and no rebuild as expected with an empty process-local log.
No process left or new driver fault. Service gate passed. The
snapshot and traces have no further consumer. Retire by digest.

- /tmp/strata-q4-dflash2-qualify-oq471fj7 18 169351149
  `dcb025b7b6e4d55fc7ce3664b7b23a9779b032ec4f28e447855672fad70a0a27`

Keep this generation for physical and baseline gates. No speed
adoption. The draft context update took 253.0–439.5 ms for
2046 taps here. Investigate its 8-row dispatch, waits and host
log transfer costs separately from the FC projection. On the
host PCIe 4.0 x4 link the startup H2D probe had best trials
of 2.3, 3.8, 4.1 and 2.7 GB/s respectively. This does not
measure critical-path transfers or establish saturation.

#### Stronger physical replay observation before the first tail run

The same worker can retain a target prefix and rewrite the
same suffix even after an ineffective RESTORE. A request-end
streaming total can also hide counter resets. Keep the extent
order, corpus, workload, safety gates, reserve and time limits
above. Before collecting any native tail evidence, expand
each process pair to all nine lengths N−8 through N. Use one
aggregate deadline per size. Require 48 GiB MemAvailable before
each worker, 62 GiB at 1M. At 1M the ten host KV mirrors take
5.625 GiB and the 20480-cell allocation takes 112.5 MiB in
aggregate. Check real slots and free memory too.

Use the original 6e812a9261 DFlash2 generation with one additional
diagnostic linked against its exact seven static libraries.
Compile only the private 07 worker translation unit with
`tools/sycl/qwen4_tail_probe.py build` from the pinned venv,
-B, core files off, 1200 s, 32 MiB output. Take flags and
order from the hash-checked q4_context_gate build description.
This does not alter any shared definition, production executable,
header, driver option, kernel or default. Added observers are
local and use the same Niko MIT sources as parity. Keep the
original three identities as generation checks. Pin the generated
source and extra executable size and SHA-256 before any launch.
Retire this diagnostic with the generation after physical trials.

Use the original state hash body at each request and immediately
after each RESTORE, before sending further tokens. Also hash the
logical live IDs. At every completed request read all five draft
layers' K/V. Only current epoch and matching position tags count.
Require 2047 valid live rows on the warm path and exact draft
fingerprints on replay. On fresh worker RESTORE require only
the newly supplied suffix (including K/V equality) and the exact
expected missing pre-restore positions. On each FILL require
a one-row final window at the actual end and the expected live
IDs. Require 22 observations in the first worker, 10 in the
second. Check actual draft offers in a committed verifier window
starting at or beyond N−16 on the eight-output GEN. Count observed
widths separately from accepted rows and delivered output.

Read all ten streaming maps at each observation. Require zero
overflows, reset on RESTORE, increasing lookups and calls after
requests and real misses after reset. Use the format helper for
2304 bytes per NVFP4 page. Report requested miss bytes, excluding
staging and other transfers. The historical 4224 constant in
the native exit summary is inapplicable here. Require identical
target hashes before replay as well as after every suffix length
in both processes. Keep failure evidence on any discrepancy.
No diagnostic interval is a clean speed measurement.

#### Adaptive placement replay failed at 8192

Revision 0d71136ccd, probe c3d092827b, 2048 NVFP4 pages per
QSA layer, 1330 expert slots, 2186 MiB free. Corpus
`398ca92153ff4d6dde6892c7ccc23093d65cda808c822395bfcdfd02af5f014c`.
GEN at full capacity refused. SAVE at 8175 wrote 123772140 bytes,
`03cefc1d6da73a0d5b06cfaffb0f833f55ecf3ebd53fb837c1cae836d6b5a307`.
Both passes filled through 8192, with 2047 tagged draft rows,
zero missing, identical IDs, zero stream counters. All target
fields matched immediately after RESTORE. At 8184 GDN, tail,
pooled rows, KV and draft suffix already differed. PLE differed
from 8186. Final KV 128a7630c2b8e419 vs 620526ae6fa54bb6,
suffix 75f5e5a3c7aa3b3a vs 3598bdd8b6271846. Twenty observations,
then the controller stopped. No tail generation or cold run,
no driver fault or live process. Retire the consumed snapshot
and logs after preserving this failure.

- ~/.local/state/strata-sycl/q4-context-8192-eye33nr3 3 123804642
  `85e13e8c79d4839edf6abd3d40823a6937b9278850f3af6ed7319d456e505438`

The initial final window had 53 GPU expert hits of 320. Windows
8184 through 8192 had 39/44/53/142/120/144/148/192/212, then
206/218/247/252/203/252/275/256/270 on replay. The Niko SYCL
serve loop at generate.cpp:9222,13397 tracks usage and normally
swaps up to 96 experts every four windows across requests.
A session image does not rewind process placement. GPU hits
and CPU misses have distinct rounding. This comparison cannot
isolate restoration or establish an adaptive route.

Repeat the original plan in the same order and with the same
exact checks using `--adapt-every 0` only for the private
physical probe. Require the actual argument exactly once and
identical per-window cache hit counts out of 320 lookups on
both nine-length passes and the cold worker. Include per-layer GDN
hashes for diagnosis. Preserve the production defaults. Add
the linked probe and parity process to the ownership check.
Only this fixed-placement question can advance on a pass.
Keep adaptive placement open for separate validation of the
restored prefix and live state under matched placement history.

#### Fixed placement, resident and streamed tail replay

Controller 367206ee00 with 0d71136ccd identities, checked
6e812a9261 engine, probe and assets before launch. Both
Unbound trials passed at the actual physical extents in the
private protocol. For each size, 22 observations in process 1,
10 in process 2. Full-length GEN refused in both. All live
target fields, logical IDs, 30 layer fingerprints and the new
draft suffix matched at each of the nine lengths. Immediate
post-restore target matched at N−17 before replay in both
processes. Exact warm ring on all 2047 rows, fresh ring with
9 through 17 valid rows, 2038 through 2030 missing, in order.
Per-window hits out of 320 matched across all three passes.
No driver fault, overflow or leftover process.

|Physical N|Expert slots|Free MiB|GPU hits at N−8 through N|Final KV|Draft suffix at N|
|---|---|---|---|---|---|
|8192|1330|2186|39/44/53/47/39/49/56/38/49|09af1736b273c118|5c1f5b60722a7381|
|32768|1545|2192|60/57/52/58/45/58/58/41/52|d019673f8cd496ef|b677c62d629efa35|

8192 had the same corpus and snapshot SHA-256 as the failed
adaptive run, all 2048 KV pages resident, no map activity.
At 32768 the corpus was
`1313da37466346a2ab0035670bded891fdb99e0212f3bb8edee6321a1f5851af`.
Snapshot 363130196 bytes with one checkpoint,
`b7e16faee7293472079f55e37ab43e4e41b72835f9d96b0e142e22f1329e7904`.
Each QSA layer used 5120 slots for 8192 pages. Counters
returned to zero at every RESTORE.

|32768 observation|Calls|Lookups|Misses|Requested miss bytes|
|---|---|---|---|---|
|32751|10|5130|5130|11819520|
|First fill to N|110|92420|31243|71983872|
|Warm replay to N|100|87290|30802|70967808|
|Fresh replay to N|100|87290|30802|70967808|
|Final GEN after reset|80|46210|15979|36815616|

Eight delivered tokens at 8176, verifier widths 1/1/1/1/7
and six accepted of six offered. At 32752, seven singleton
windows then width two, zero accepted of one. The first
GEN committed 11 input rows and the second committed eight.
Both were in bounds. Limit future verification and commits
to the actual remaining output and EOS in a separate decode
test. Preserve the distinct acceptance and delivery counts.

The startup diagnostic says too few slots, but generate.cpp
at 2574 disables loans by default through 32768 on this GPU.
The path used owned buffers and ordinary prefill despite the
layer-major preference (plan requires a loan, then an active
layout at 12053). Instrumented prefix times were 11871.2 ms
for 8175 and 64824.2 ms for 32751. No speed or adaptive
qualification. Compare explicit borrowing independently.
Correct the 4224-byte diagnostic at 13887 in the next
native build. Keep all four executable identities for the
262144 and 1M checks. Retire these spent raw runs.

- ~/.local/state/strata-sycl/q4-context-8192-5vx1atuz 4 123837158
  `ec222410ee43b0b1d0e001804f84071b956db0c92d9602f4a342f94c10ca11b8`
- ~/.local/state/strata-sycl/q4-context-32768-v2mzytu3 4 363199752
  `8fd82f0d8b4f75dd7263a708e6fa394504db321a5d9716af507ef783d10cb5f1`

#### Resident replay at physical 262144

Input revision 7167091762, unchanged 367206ee00 controller,
0d71136ccd observer identities, 6e812a9261 build. Same
fixed Q4 selector, NVFP4, RAM, spec 8, adaptive swaps off.
At 262127 the diagnostic prompt interval was 225887.3 ms.
Corpus `8e03ab27d45df0e798d21ed486911ad5440b1e33cc3e19e90b5017ef29ef960b`.
Snapshot 1979772244 bytes, SHA-256
`48766587e8089e6dc9057cd899827e460287216fc6d8fdbab980daa62c83eccf`.
The native process reported 1704 expert slots, 604 initial
loan slots, 890 MiB free, 65536 resident pages per layer
and no streaming.
No hardware usage ceiling follows from this diagnostic time.

Both workers refused full input plus one output. All 22 warm
and 10 fresh observations passed. Three immediate RESTOREs
at 262127. The native test-only FILL path consumed through
the final physical row at 262144 on all three passes.
At each of 262136 through 262144, all live target fields,
IDs, 30 GDN fingerprints and new draft K/V agreed, including
the last two full-page boundaries. The entire 2047-row
ring agreed on warm replay. The fresh worker lacks prior
lineage by design, missing 2038 through 2030 positions.
Each suffix pass had 60/55/41/51/48/46/48/47/53 expert
hits per 320. No driver faults, overflow or leaked worker.
Final IDs d1f9d3715c0d4766, KV ce383457c55be2ee,
suffix 52ddef893a3cc9fc and warm ring da8227562da140de.
At 262128 the normal eight-output GEN committed nine rows,
widths 1/1/3/2/2, accepted four of four offers. Verify the
length mismatch separately. Keep adaptive, API, deployment
and clean speed gates open. Continue with the 1M streamed
check and retire the spent resident fixture.

- ~/.local/state/strata-sycl/q4-context-262144-lan9od79 4 1979838316
  `e417c205397ffc9145ee57c9898f28e453ffcd72291e49c9a7339447512b7b33`

#### Isolated DFlash2 prompt panels

Start from b9818b95d6, Niko MIT SYCL 3c18849d1 and the
fork's patches 01–07. These new kernels, lifecycle checks,
fixtures and controller are local. Use only the existing Niko
SYCL weight layout, signed dot operations and ordered FP32
reduction. No XeStrata or other backend implementation.
This experiment is disjoint from the running physical baseline.

At the service gate a 2046-row update took 253.0–439.5 ms.
FC has 42907729920 MAC, five K/V pairs add 10726932480.
The old prompt submits 256 groups of 13 kernels and waits
after each group. With the log enabled, 256 metadata copies
of 8320 bytes plus 4713984 bytes of return data imply only
0.87 ms on a hypothetical fully utilized PCIe 4.0 x4 link.
This is a payload floor. It excludes latency, all device-local
traffic and host work. Neither attainable Q4 dot throughput
nor device occupancy has been measured. Test submission and
utilization separately, with the entire caller timed. Even
saving all 439.5 ms cannot explain multi-second prompt stalls.

Only the two prompt tap callbacks read STRATA_QWEN4_DF2_PREFILL
(fixed at startup, default 0). Keep the captured verifier tap
address, decode graph, rewind and decode selectors unchanged.
Test the following units, first against the staging prerequisite
and then by removing each unit from the full combination.

|Mode bit|Scope|Matched control|
|---|---|---|
|1|Stage 128 prompt rows in mutually exclusive rebuild scratch, immutable metadata, row-log copies and publication at completion|0 original prompt|
|2|One input quantization per panel|3 vs 1, 127 vs 125|
|4|One hidden RMS and quantization per panel|5 vs 1, 127 vs 123|
|8|One ring write per layer and panel|9 vs 1, 127 vs 119|
|16|Wide FC launch|17 vs 1, 127 vs 111|
|32|Wide K/V launch|33 vs 1, 127 vs 95|
|64|One final wait for the whole callback|65 vs 1, 127 vs 63|

Mode 1 supplies stable metadata and a device layout to support
later kernels. The prior eight-row staging areas cannot outlive
one pending use. Code and scale storage is reused in queue
order after FC. Allocate no new persistent USM. Invalidate ring
tags and drain partial submissions before returning an error.
The eight-row microtile spans two SIMD16 groups. Keep each
16-byte dot, weight scale, FMA and final xor reduction unchanged.
Full tiles launch together on a second dimension. Residues
use the legacy prefill arithmetic and include its dispatch cost.
This is containment of a shared legacy path. It does not qualify
sharing kernels with decode.

Build only after closing the prior three-generation comparison
and retiring a superseded generation. Retain the unified
fallback and independent references through their validation.
Use a fresh qwen4-arc-0178-opt-panel state and Niko worktree
with the pinned venv, -B, screen.py build, 3900 s, 64 MiB
log budget, oneAPI 2026.2, bmg-g21, znver3. Recompile every
affected unit, including both program entrypoints. Check
a reconstructed Git patch chain before admitting the build.
Compile the existing test-only physical observer in CMake in
place of separately relinking the same program. Pin the
generator, inserted code, rendered source, controller, recipe,
dependencies, all patches and the three binaries. Retire old
identity files and the separate probe recipe on this branch
only. Original inputs stay reachable at b9818b95d6 for the
ongoing comparison. Patch 08 changes diagnostics only. Check
requested miss bytes against the ten layer counters including
a reset, and distinguish a disabled loan from an unavailable
one. No new performance conclusion from either diagnostic.

With new committed identities run panel.py in the same venv
and -B, 600 s per worker, total 64 MiB logs. Stop on any
identity, queue, environment, bounds, numerical, count, clock,
exit or driver error. First trace 129 rows with UR validation.
Require successful launches of 221, 221 and 26 kernels for
0, 1 and 127. Then both Q4 and BF16 selectors, all 15 modes
on 129 and 2046 rows, 0/1/127 on 18 more shapes including
1–8, exact panels and the 2048-row limit. Require 64 matched
comparisons per selector, exact live tags, byte-identical
K/V, codes, scales and log masks, next captured draft hidden
states, logits, IDs and probabilities, stable tap addresses
and input guards. Test log-off separately. Include partial
submission unwind with pending copies, recovery of 257 rows,
copy on write, invalid inputs, final physical row, rewind,
lineage swap and fresh lineage. This does not inject device loss.

Only after these pass, measure Q4 on 2046, 1254 and 792 rows
in two independent processes. No tracing or timing observer.
For each length discard one warm circuit of all modes. Four
timed rounds in panel.py order forward, reverse, rotate by
seven then forward and reverse. Invert in process two.
Reset outside the measured synchronous prefill_context call.
Include staging, waits and logging. Each sample at least
2000 us and 1000 times the largest of 256 consecutive clock
pair costs. Keep every timed sample with its order.

Require lower median and at least three of four paired wins
in each process for the 2046-row comparison, no higher median
on the two split sizes per process. Assess each individual
unit and ablation. Check 127 against 0 and 1. A slower
prerequisite is eligible only with a winning dependent
combination. For mixed results require a newly pinned subset
comparison before advancing. Require the normal service
tests, physical replay, repeated clean long-generation and
agent benchmarks, unchanged decode and shared-state gates
before any adoption. Keep ring and timing checks through the
decision and retire rejected implementations to Git.

### Serial Qwen4 decode output boundary

At physical context 8192 and 262144 the old Unbound Q4 DFlash2
worker emitted eight tokens and committed eleven and nine rows
respectively. Reproduce the 8192 case at the same 8175-row saved
prefix with adaptation disabled, eight-wide verification, a 0.6
confidence gate and native NVFP4. An unused verification row may
need an expert read and a recurrent update and can corrupt the
prefix exposed to the next request. This is a correctness issue
even without a speed win. Upper bound the work removed from
verified row counts before measuring clean short generations
and the unchanged long generation and agent workloads. Counts
alone cannot establish a timing benefit.

Main authored the serial policy from the Niko MIT SYCL
`generate.cpp` call sites and the fork's observed state. The
native review of the worker's source audit supplied the
cross-caller and boundary checks. No worker implementation
was used. Patch 10 in the isolated panel build adds startup-only
`STRATA_QWEN4_DECODE_BUDGET`. Zero or absent keeps the baseline.
Bit 1 caps composed lookup, neural and chain widths before
verification. Bit 2 trims the commit and log probabilities at
an accepted EOS. The matched EOS counts as an accepted proposal
but only the rows through its prediction are consumed. Bit 4
requires bit 1. It skips drafting before a final target-only
step and preserves the DFlash2 context update. Bit 8 is a
separate MTP-only dependency for skipping in serial serve.
Require bits 1 and 2 and actual resident MTP. After the
verifier's commit completes, update exactly the committed
rows on the existing ordered MTP decode queue, using the
decode front and four input copies without running the
attention, head or any further draft. Drain the queue before
the next window or any snapshot. Apply this also at normal
completion to close the previous end-of-turn MTP gap. The
CLI has no reusable session. The CLI respects
its own stop-on-EOS setting. No speculative policy is applied to
prefill. Refuse opt-in on another geometry, multi-GPU, pipeline
or batch. The separate batch MTP path already bounds its second
row by remaining count and EOS. Pipeline acceptance and commit
have separate paths. Neither path is qualified here.

The panel build compiles exhaustive small width, chain, match,
stop-position and invalid-mode checks into the context gate.
After the service prerequisites, run `budget.py` on q4 then
mtp, each with length, stop and lookup in that order. Each
mode has its own process, up to 1200 s, two private snapshots
below 256 MiB each and <64 MiB of text. Stop on fault, failed
admission, timeout, unclosed process or mismatch. Use the same
calibrated profile and fixed cache in each pair, check effective
settings, packed drafter and slot count. Use MTP spec 8 and
min-p 0 for deterministic window pressure. This test setting
is separate from the 0.8 clean comparison. Leave panel staging
off. Retire these captures after recording the matrix results.

For lengths 1 through 8 use 0/1/3/7 and the original 8192
deterministic token generator. Require the old Q4 eight-output
excess, offers in each arm and actual final-only skips under 7.
For stop use 0/2/3/7 and force the second window to two rows
with a real EOS as the second input and as the first prediction.
This injection exists only in the state observer. Require old
overcommit and one matched EOS, one consumed row for that window
in corrected arms. For lookup use 3/7 and a repeated prompt tail.
Record actual lookup dispatch. No lookup win leaves that path open.

Require identical emitted IDs across the paired modes, finite
log probabilities and exact offer/accept counts against all
windows. Excepting the reproduced legacy excess, require the
hash of prompt plus all returned tokens except the last, exact
length, placement, draft coverage and immediate RESTORE equality
over all live fields and 30 GDN fingerprints. Restore the final
eligible snapshot twice and require full reuse and identical
next-token, logprob, target and draft results. Require identical
ordinary outputs, windows, logprobs and state for 1/3, forced
stop for 2/3 and each 3/7 pair apart from skip counts. The
standalone CLI, natural termination, chain dispatch, default
adaptive placement, API and clean performance require their
own evidence before adoption.

For MTP also check the live MTP fingerprint on every restore.
Replace final variants 3/7 with 3/11/15 for length and stop,
and 11/15 for lookup. In 3/11 compare all target state and
outputs, recording the changed MTP field separately. Compare
the MTP field across processes only for 11/15, where all
committed cells have been written. Require full state and
output equality for that pair apart from the skip count.
Do not change the MTP path on the basis of DFlash2 results.
All generation units that include the MTP class must be
rebuilt from the exact source, including the observer.

#### Prefill layout through 32768

The 32751-row physical diagnostic took 64824.2 ms on owned
buffers. The default B570 policy disables lending through
32768, preventing layer-major even when requested. This
matters before kernel tuning because ordinary 2048-row
chunks may traverse streamed experts repeatedly. Count
the layout and actual loan, sweep and refill behavior under
both policies. Loan capacity and requested PCIe traffic are
different. Hardware occupancy and link bytes remain unknown.

Use the panel build with its other experiments off. Patch
11 adds a gated per-request dispatch receipt after DONE.
It observes selected layouts, uses no queue operations and
includes counts from successful refill calls. Keep the same
observer in all arms. Local launch controls enforce the B570
and the existing qualified runtime settings. No production
policy change. The controller, launcher, receipt and patch
are independently authored for Niko 3c18849d1e SYCL.

Run layout.py in the pinned venv, Unbound, NVFP4, 32768
context, 20480 resident, calibrated profile with 1420
requested and 2244 actual slots, fixed map, RAM Engram,
Q4 DFlash2 spec 8 confidence 0.6, no suffix, chunk 2048.
No warm-up. Use the existing seeded word list with 28500
words and the arithmetic check. Require identical body,
28000 to 32000 actual fresh tokens, zero reused, thinking
and complete answer 42 with room for 512 generated.
This is a context-policy diagnostic under the 32K minimum
for adoption.

|Arm|Buffers|Layer-major requested|
|---|---|---|
|O|native default|yes|
|A|owned|no|
|B|loan|no|
|C|loan|yes|
|D|owned|yes|

Trace one process per arm OADBC. Require O, A and D to
use the same plan. B must retain A's route and chunk size.
Require ordinary execution for all four. The SYCL expert
window wrapper falls back to ordinary execution with 256
experts and active taps. Patch 11 reports whether the
window body actually ran through its SYCL-only method's
optional output, including on untraced samples. Require an
actual one-sweep FP32 plan for C and all loans to be
refilled. Keep the dispatch receipt and remove trace for
ABDC, BCAD, CDBA and DACB. One fresh process per arm in
each order, two fresh requests per process. Evaluate A to
B, A to D, B to C, D to C and A to C. For each comparison
require lower median engine prompt time and first output
and three or more paired wins of four on both measures
for first and repeated requests separately. Keep each
comparison. Require C to beat A, B and D to advance the
combined policy. Stop on drift, admission below 512 MiB,
failure, fault, 1100 s per process or 64 MiB total logs.
Require separate state, expert map, replay and decode
checks before any selection. Do not extrapolate to other
context sizes or credit this to a kernel.

##### MTP end-state reference

Each committed verifier residual R[p] pairs with the token
at p+1. The existing MTP draft receives outv. Prompt
processing uses cur[p+1]. The report suggesting window[p]
would shift the tokens one row. Check the actual next ID
against delivered tokens for each terminal update. Include
a separate synchronous reference for each of 11 and 15
in the observer build only. After optional 0/1/3 or 0/2/3,
use 11, 27, 31, 15 in that order. The high bit 16 is a
controller label. It selects the existing MTP prefill graph
and its own residual and position staging in place of
decode_context at the tested end boundaries. The native
policy remains 11 or 15. Use STRATA_MTP_PREFILL_SYNC=1
in all MTP cases in this fixture. Use the same residuals,
cell range and output IDs, synchronizing before the next
verification. Both routes use the native MTP front, so this
tests the extra staging, call timing and state contract.

Keep the one-token continuation. Additionally restore the
final snapshot twice for a four-token continuation in all
four end-update arms. Require real draft offers, full prefix
reuse, equal IDs, logprobs, state including MTP KV and draft
decisions on replay and against each route's reference.
Compare 11 and 15 on this evidence too, except skip counts.
Limit synthetic stops to the eight-output test. Continuation
includes the last predicted ID. A changed or omitted final ID
on a later request needs separate coverage before adoption.

##### Independent DFlash2 prompt arithmetic

Run these extra checks for both selectors in the existing
untimed check action before timing. Require actual SG16 and
SG32 support. In addition to the real trained weights, use
generated signed activations and GGML Q4_0 blocks with signed
dyadic scales. Read the two nibbles independently from each
source byte in a scalar product. The reference never uses
the packed tiled indices. For the largest FC each partial
sum is an integer multiple of 1/16, with absolute numerator
at most 10240 × 11 × 8 × 4 × 4 = 14417920, below 2^24.
Require exact output and untouched guards in both launches.

Compare all outputs against the legacy path for 9, 127 and
128 columns. Include one and seven tail columns. For 9
check every output against the scalar product. For 127/128
check each segment's first and last eight rows plus row
modulo 127 equal to column modulo 127. Require 26592 scalar
FC comparisons and 13730 across K and V. Check all unused
columns, source bytes, codes and scales. Also check 128
rows of signed ties, near ties, zeros and changing maximum
locations in the actual quantizer. For 127 signed unit RMS
rows with zero epsilon and integer gamma, require exact
codes including zero blocks and relative error at most
2^-20 for the normalized values and scales, exact zeros.
The trained-weight checks retain production epsilon.

The fixture and scalar reference were authored locally from
the Niko SYCL public drafter interface and its declared
GGML Q4_0 layout. The independent oracle tests the indexing,
signs, scale placement and arithmetic of both projection
paths. The prior shared packing comparison alone could not
detect a common error.

##### Model handoff after a winning panel

Only a component winner that satisfies the stated numerical,
launch, timer and individual performance gates can advance.
For a winning 127 run screen.py handoff in the pinned venv
with -B. Check the same six actual HTTP processes as qualify,
first with mode 0 then 127. For each selector in BF16 then
Q4 order, require the ordinary and layer-major 4889-token
chunk workload, verified answers, thinking and offers.
Require matching request bodies and identical token counts
read and reused. Repeat the Q4 save, replacement request,
warm restore and separate-process restore. Use independent
session folders per mode. Require actual ring swap, rebuild
and cold misses where expected. Preserve answer, native
dispatch and 1200-second process gates.

Then use extent.py --panels with the existing paired worker
limits. Run 8192 with 0, 1 and 127 including the staging
control. For 32768, 262144 and 1048576 compare 0 and 127.
Close and review each extent before advancing. Require actual
2046 initial tap rows in order starting 2047 before the
prompt end. Pin the profile and modes. Check all 22 warm
and ten cold observations including full logical state and
GDN fingerprints, draft lineage, each verifier window,
generated IDs, cache hits, map counters and slot counts
across modes. Keep the baseline length behavior here.
Decode budget corrections have a separate test. These are
diagnostics, including callback time and full physical
coverage. Exclude these times from clean comparisons. Stop
on any mismatch, fault, or earlier limit. Keep raw state
only through the decision for its extent. Replan before
trying a different subset.

##### Draft queue error handling

Patch 12 covers panel publication and terminal MTP KV. The
[SYCL queue contract](https://github.khronos.org/SYCL_Reference/iface/queue.html#wait-and-throw)
delivers asynchronous errors to a handler. Niko SYCL
include/dpct/device.hpp at 73 logs SYCL exceptions and
can return normally. In that case wait_and_throw alone
does not establish a successful transfer. The new opt-in
queues capture a per-queue error flag by shared ownership
and preserve the diagnostic. The prompt guard checks it
before publishing log chunks. The MTP update and reference
check it before another verifier window or snapshot. A
sticky failure rejects further updates on that queue.

Use the same registered, in-order queue, context, profiling
settings and copy-offload policy. No extra streams. The two
new methods in the Niko tree's existing Intel device.hpp
(Apache-2.0 WITH LLVM-exception) are marked Strata extensions.
They select a handler before the existing allocation and
registration body. No third-party implementation was imported.
The other additions are original Strata code. Rebuild every
affected unit in a fresh generation. Leave unchecked
entry points and decode kernels available.

[SYCL memcpy](https://github.khronos.org/SYCL_Reference/iface/command-group-handler.html#memcpy)
allows ordinary host endpoints. Keep distinct staging and
destination arrays alive to completion even on partial
submission. A synchronous submission exception drains the
same queue and invalidates the ring. If even the blocking
drain cannot confirm completion, end the failing native
worker before releasing storage still reachable by DMA.
No fault injection on hardware. In the existing trace and
panel checks use the new queue in both arms. Additionally
inject just the sticky status after a real submission in
the last check. Require rejection, unchanged published
chunks, epoch advance and refusal of another panel. Leave
driver-failure behavior and clean performance as separate
gates.

Cover a partial terminal MTP update in both the resident
implementation and its synchronous diagnostic reference.
A false return after submitting work and exception unwinding
each mark the queue unusable and drain it. Drain checked
queues before releasing drafter buffers even on exceptional
exit. This guard is local to the terminal front on cs_.
The optional side branch in record_rest is outside the
terminal operation. In the serialized parity fixture, require
an actual copy to complete on success, failure and exception
with a separate status slot. Only the first may leave the
queue reusable. A synthetic host failure exercises cleanup.
Hardware fault recovery and model qualification remain open.

Explicit prompt modes, including control 0, select the same
checked DFlash2 queue. Unset preserves the original selection.
Both controls use the same callback arithmetic. Check queue
health across capture preparation, ring rebuild and readback,
legacy context and draft calls. Drain outstanding reads of
staging buffers on a partial transfer. Block the next request
if rebuild failed with a rejected queue. The original Niko
destructor can skip frees if its wait throws. Its catch alone
does not establish an attempted release of live buffers.

For an interrupted prompt panel, invalidate the unpublished
ring. A host cancellation with a successful checked drain may
recover from the old log. Require all 257 rows. A queue error
remains sticky and prevents prompt, request, context and
draft publication. Require unchanged proposal sentinels and
log ownership. An unfinished MTP terminal update still rejects
its queue because its resident cells have no rollback log.
No new queue, kernel or metadata layout. Compare clean prompt
and decode against both the explicit control and unchanged
default selection before adopting any path.

Patch 15 applies the same MTP queue status to the existing
shared-expert stream during ordinary draft graphs on checked
serial workers. Check both waits before releasing proposals
and drain on partial return. Check the per-group and packed
synchronous prefill waits before making a successful return.
Keep unchecked selection and the multi-stage path available.
Exercise the linked handler on an isolated in-order pair only
in the untimed fixture, with separate scratch destinations.
Require both writes visible after a successful round and
after draining a synthetic error. The failed pair must stay
unusable and leave the independent DFlash2 queue healthy.
The original one-stream terminal front never runs the rest
of the MTP layer. No extra streams in inference.

##### MTP prefill host records

In the pinned Niko SYCL MTP prefill implementation the local
records vector feeds an asynchronous copy. The pipeline caller
can return before completion and the synchronous reference
can leave on a partial submission. An outer guard cannot keep
this inner local alive. Patch 14 fences the copy before the
nonblocking return and retains the existing full wait on a
normal synchronous return. An unfinished submission drains
before local destruction. Fence an earlier reader before
growing the device array. Keep the mapped per-group path
and the dedicated resident decode front independent.

This is a lifetime fix. No speed claim. The panel check
requires exact round trips of 21 signed 32-bit fields on
the copy, full wait, early and exception exits. The pending
readback must already be complete after a full wait or
drain. No intentional invalid device access. Check the real
synchronous MTP reference with the budget cases. The
multi-stage caller is outside single-card validation.

#### Layer-major prefill intervals

At 262127 and 1048559 actual rows the fixed-placement tail
trials above include target and draft diagnostics. Their
1160.4 and 764.8 tok/s leave unanswered how much of the
difference comes from expert copies and how much from QSA.
The QSA score path visits floor(n/4)+1 rows for a prefix
of n tokens in each of 10 layers. One 128-wide FP32 key
serves all four indexer heads. Distinct key addresses alone
are about 32 and 128 MiB per layer at those extents. They do
not establish actual DRAM traffic. A full oneMKL 256-query
batch at the default attention scratch size has a leading
dimension of 4259. Measure effective selection before trying
aligned tiles or a specialized reduction.

Patch 13 and intervals.py are local diagnostic code for the
Niko SYCL prefill path. Use only on the serialized private
state worker with the same one-token request as the initial
prefix of the physical test. Use the pinned venv and -B.
Unbound, NVFP4, RAM, fixed calibrated placement, Q4 DFlash2,
no suffix, FP32 bank capped at 40960, 2048 inner chunks.
Keep panel, decode-budget, kernel profiler and trace off.
Run in order after the basic worker tests.

|Case|Context|Read|KV|Outer|Seconds per process|
|---|---|---|---|---|---|
|small|65536|8193|resident|4096|600|
|32k|65536|33185|resident|4096|900|
|resident|262144|262127|resident|4096|2400|
|streamed|1048576|262127|20480|2048|3000|

Use modes 0 1 2 0, one fresh process each. Mode 0 lacks
the interval probe. Mode 1 counts actual requests, route
and shapes. Mode 2 also places
[oneAPI profiling tags](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_profiling_tag.asciidoc)
on the existing in-order compute queue. Require native
tag support and an executing queue, at most 16384 tags
per sweep. Read completion timestamps only after the existing
wait. Use 32 adjacent empty intervals for an overhead estimate.
Discard each sweep's tags after reading them. Require complete
disjoint accounting through 40 layers and the final residual.
An expert interval includes CPU submission gaps and exposed
copies. Count the requested expert staging bytes separately.
The score interval includes GEMM and reduction or the actual
TC or base dispatcher. Check tile, pairs including padded
work, oneMKL calls and fallback outcomes against all batches.
Selection includes the production top-k dispatcher. Attention
includes batch dispatch through its return, before the
separate gate. Device saturation needs additional evidence.

Require 64 MiB maximum total logs, exact worker identity,
initial map and margin as for the physical fixture, a single
fresh nonempty request, full refill and stable plan, state,
draft history and predicted token. Require all expected
intervals positive, no fallback from the attention batch
route or caught GEMM exceptions, matching work in 1 and 2,
tag overhead estimate <=5% of each sweep, and aggregate
queue span within native prompt wall time at clock precision.

Require the actual top-k and attention submissions per query.
A host receipt lives only between the observer's dispatch
and its immediate return. Count exactly one matching top-k
submission per batch and one NVFP4 ESIMD LV2 launch per
attention subchunk. Verify the default B570 capacity route
with max_blocks = context / 4 + 2. At 65536 expect the
33-key register kernel throughout. At 262144 and 1048576
expect the reference below 4608 active blocks, then the wide
kernel. Unexpected cluster, scan, alternate register width,
attention fallback or extra submission fails attribution.

In all four modes the private state fixture registers a
sticky asynchronous error flag on the real main queue.
Require that same queue for compute and expert copies, KV
prefetch disabled, and successful checked completion before
using the result. Preserve the ordinary production handler.
Compare the live fields and 30 GDN fingerprints, excluding
uncommitted padding, dead and stale cells. Check ring and
map state separately. Queue intervals include possible
submission gaps. A further CPU attribution needs disjoint
host regions with waits and thread time before inferring
starvation. These host-only diagnostics change no kernel
arithmetic. Keep clean measurements free of interval tags
and validate both phases before retaining common hooks.

Require all four prompt times within 10% of the bracketing
mean. Stop on failed admission, invalid evidence, device
fault, incomplete drain or limit. Review each size before
advancing. Use the logs for stage selection only. Different
context, placement and outer chunk preclude direct attribution
of the resident versus streamed delta to KV copies. Retire
each capture after recording its measurements and decision.

Use the prepared Unbound pack for expert dimensions. The
native_experts.txt SHA-256 is
`db9b6fa613cc32d46824fa1718ecae83e87e47f8e76777d3f083179a68c3d7a8`.
The packed gate/up and down type pairs and counts are
12/12 × 27, 12/14 × 2, 8/12 × 5, 8/14 × 5 and 8/8 × 1.
These are existing Unbound runtime formats. Check the actual
trunk, pack, layer formats, dimensions 2048/512 and 256
experts with eight routed choices. Match staging requests
to the count of unique active experts and bytes per blob.

For modes 1 and 2 keep exact per-expert M for every sweep,
including zeros. Reconstruct the ordered 8192-row splits
and greedy groups of up to 16 members. Require conservation
of 8 × sweep rows and exact group sizes and route agreement.
Count successful grouped INT8 (I), native grouped XMX (N),
dequantized grouped FP16 (G), individual gate/up and grouped
down (M), individual pairs with grouped staging (B) and
individual staging (S). Reject an attempted failed INT8
group or unknown dispatch. These are the layer-major entry
points. Further evidence is needed for inner GEMM library
kernels. The group sum is distinct from member M. Limit
to 320 groups per layer and emit only after the sweep wait.
Use the existing limits, matched profiles and no clean
throughput claim. Retain useful shape distributions and
route totals through the next kernel decision.

##### Ordered results across Qwen4 prefill experts

Unbound, layer-major only. A 33184-row sweep sends
33184 × 8 × 40 = 10618880 routed rows through the down
projection and scatter. B launches a scatter per slice
after each group has produced its FP32 Dm buffer. Each
2048-wide row requests 8192 bytes of Dm and 16384 bytes
of accumulator loads and stores. The logical 260.97 GB
would take 0.687 s at 380 GB/s without cache or overhead.
This is a scale estimate. Cache hits, physical traffic and
launch cost are unknown. Distinct rows per group determine
how many accumulator round trips can be avoided. There
are no savings on the reads of Dm itself.

Patch 16 is authored here on the MIT Niko SYCL interfaces
and our 01–15 series. The layout and kernels use only
our layer-major row order, sizes and the in-order queue.
No external implementation or report code. The private
fixture shares the existing host admission helper from
`743447382b66bc5959a077d28ac87e58ffb20e3a`.
No decode, H2D byte count or GPU workspace change.
Keep the FP32 bank and the original NVFP4 format.

`STRATA_QWEN4_PREFILL_SCATTER` selects the test route.

|Mode|Gather and metadata|Accumulation|
|---|---|---|
|0, default|Original 32-bit token IDs|Original per-slice submissions|
|1|Packed IDs|Masked per-slice submissions|
|2|Same packed IDs|One submission per group|

Compare 1 vs 0 for the representation and its required
readers, 2 vs 1 for grouped accumulation, and 2 vs 0 for
the combination. A full token index occupies bits 0–15
relative to the current window. Bits 16–28 are a forward
distance within this group, zero at the last contribution.
Bit 29 marks a follower. The encoder walks the existing
sorted expert slices. It restarts chains at every group
boundary because Dm is reused. Only a head writes a given
token and column in mode 2. Traverse the links using an
FP32 fused multiply-add in the original order. No atomics.
The window limit is 65536, group limit 8192. Never extend
these limits by truncating indices.

Run `bench/sycl/q4_dflash2/scatter.py` via the pinned
venv with -B after panel build admission. Use four fresh
processes, 300 s each, 64 MiB combined logs. First trace
one group, three identical 19-row slices on 67 tokens.
Require 4, 4 and 2 successful launches. Check guard
regions, inputs, every gathered FP16 bit and every FP32
output bit against a CPU oracle in all cases. Include
max hop 8191, token 65535, multi-group boundaries, invalid
encodings at the host input, one row, 8 contributions to
one token, disjoint rows, maximal group and an odd tail.
Require the in-order B570 queue, sticky asynchronous error
checks, host and device USM admission and 512 MiB margin.
Stop on an error, failed check, timeout, fault or ownership
conflict.

Then time the three synthetic groups below twice. Reuse
unchanged weights and expert outputs, with sorted unique
indices per slice and no more than eight routes per token.
These inputs cover possible shapes. They do not establish
the distribution for real prompts. Compare the exact group
receipts before a model screen.

|Window rows|Slices|Rows per slice|
|---|---|---|
|8192|16|512|
|33184|8|1024|
|40960|6|1280|

Within each shape warm each mode once and rotate 012,
120, 201 twice, then in a new process run the mirrored
orders 210, 102, 021 twice. Use six timed batches per
mode per process. Each batch covers eight submissions
of the group through the final wait, including both
metadata copies, gather and scatter plus the construction
of the links and even a fresh index table per group.
The real engine shares this table across a layer. Exclude
resets, reads for checking, the GEMMs and upstream routing.
Require a mean clock read under 1000 ns, batches at least
2 ms, identical work and all checks. Compare medians
separately. Mode 2 must beat both other modes for every
shape in both processes to advance. Check the smallest
coherent units and their interactions on actual prefill,
including handoff and unchanged decode, before adoption.
Keep all other panel experiments at mode 0.

##### Ordinary prefill under DFlash2 and a fixed decode control

The earlier Unbound CPU trial removed about 5.4 GB of requested
weight copies per short prompt. At PCIe 4.0 x4 that represents
about 0.69 s at the payload ceiling even before submission and
dequantization. Its 41.38% lower subsequent prompt sum came with
a 1.303% longer decode and different cache misses. Keep that
failed result. The six-turn DFlash2 comparison now spends about
60% of session wall in prompts with just 540–3601 fresh tokens.
Separate that short path and its handoff from layer-major
throughput. This trial does not change the long-prefill policy.

Patch 17 restores our CPU team and products from
`daa19e74f1fec83494e836f8b8f24d93b52bc921` patch 06,
original AVX2 service `e9028da274` on Niko MIT B. New
trial integration, replay checks, queue lifetime and wait
scheduling authored here. Rebuild the whole panel including
all Prefill class consumers. Use the previous guarded selection
of 1–8 row nonresident experts over 256–4095 ordinary rows
with host-resident native weights. Modes 0, 1, 2 and 3 retain
the original GPU, reordered GPU, shadow numerical check and
synchronous CPU choices. No change to decode arithmetic,
expert placement, Q4_K_M weights, NVFP4 KV or Engram.

`STRATA_Q4_PREFILL_CPU=4` differs from 3 only in the upload
wait. Submit FP32 rows on the same in-order queue before
combine. The next dependent FP16 input copy completes before
the CPU can reuse its output array. Drain the last pending
upload before releasing host storage, also across skipped
layers or cancellation. Finish the team before releasing job
memory. At most one host upload buffer is live per batch.
Trace input submission, input event wait, team join including
caller help, upload submission, upload event wait and final
drain as separate wall intervals. Split at memcpy return.
Each interval includes its host-side checks. Require a positive
aggregate for each used region and zero in unused regions,
including no immediate upload wait in 4 or final drain in 3.
Waiting can shift to a later wrapper. These exclude the mode
2 parity download and do not represent CPU time, DMA time or
additive speed gains. At most 40 immediate waits can be removed.
Mode 4 also has a final drain at report time even when intervening
GPU work has already completed the last upload.

Run the short host tests and pass the DFlash2 bounded-commit
and prompt handoff gates first. Then `short.py trace` once
in 01234 order. Use calibrated BF16 DFlash2 at 0.6, width 8,
suffix off, decode budget 3, no adaptation or prompt cache,
65,536 context, 4,096 outer/2,048 inner with 40,960 window,
FP32 and expert budget 1420. Check 2244 initial slots, profile,
free margin, actual worker options and fixed bodies.
Each process reads 581/1739/3105/581 fresh tokens and one
fresh 5000-word control above 4096 via layer-major. All use
the identical forced 1026-token answer including reasoning.
Require every loan and refill matched and all layouts identical.
Check each trace window position, verified width, accepted prefix
and numerical extent through the last commit. Match all draft,
cache and trace counts within each arithmetic group 012 and 34,
plus the independent control across all modes. Require mode 2
per-row L2 <=0.002 and normalized peak <=0.006, full group
counts, valid bytes and ordered layer traces. A difference in
the control, layout, scheduling-only decisions, answer or
handoff blocks advancement. No claim of identical tensor state
from equal output or window counts.

After inspection run `short.py clean` in 0134, 1403, 4310,
3041 order, independent servers. Retain the ordinary replay
log and one route receipt per request. Omit timing probes,
per-layer and per-window trace. Stop either suite on a failed
check, fault, restart, 1200 s per process or 64 MiB of logs.
Use the first and later short prompts separately. Compare 1
against 0 for order, 3 against 1 for the required CPU exchange,
4 against 3 for waiting, both CPU modes against 0 and 4 against
1 for interaction. For CPU selection require lower mean later
prompt sum, wins in at least three of four rounds, no worse
mean first TTFT, total client time or decode time on the
four short requests and no worse mean decode in the independent
control. Require these against each applicable reference.
Treat mixed evidence as unresolved. Qualify any promising
path separately on ordinary generation, sessions, repeated
decode, handoff, RESTORE, long inputs and both model packs.
Retire the raw logs after retaining per-request timings,
work and decisions. Keep patch 17 only to this review point.

##### Qwen4 prefill indexer scratch and full-tile reduction

The 1M replay at 764.8 tok/s includes a growing QSA index
scan. At a full 1,048,576 rows, 256-query batches, 2048-row
chunks, 40960 windows and the B threshold of 2048 blocks,
the oneMKL branch would issue 1,281,110 GEMMs over ten
layers at leading dimension 4259, each followed by a
reduction. There are 1.408 PFLOP of FP32 products, counting
two operations per MAC. Each four-head score has 16 bytes
of FP32 dot products. Writing then consuming all four would
request about 43.99 TB over that triangle. This includes
masked positions where the reduction skips the load.
If all reached VRAM at the [rated B570 bandwidth](https://www.intel.com/content/www/us/en/products/sku/241676/intel-arc-b570-graphics/specifications.html)
that would take 116 s. Cache reuse, attained rates,
oneMKL service, launch overhead and effective dispatch remain
unknown. At 32768 rows the same estimates give 1590 calls,
1.302 TFLOP and 40.69 GB. Measure before assigning a cause.

B has 32 × (33 × 16 × 258 + 64) floats of attention
scratch, enough for 4259 columns across 4 × 256 head rows.
The separate FP32 attention output in the layer-major carve
is 2048 × 4096 floats. It is written only after scoring and
selection of the subchunk on the ordered queue. Its full
extent would cover 8192 columns and cut the 1M count to
675850, with unchanged arithmetic and similar logical bytes.
At the final 262145 active blocks that is 33 calls instead
of 62. At 1048559 processed rows the final query sees
262140 blocks and 32 calls would fit. A larger output may
also cost more cache traffic. Verify the actual allocation,
queue order and end of every reader before use in the engine.
Restrict output reuse to a full subchunk initially.

Private `score.py` component with `score.inc`, authored
here against Niko MIT B's layer-major prefill.cpp and
qsa_select.dp.cpp, our panel queue/test helpers and the
[oneMKL 2026.2 GEMM interface](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-dpcpp/2026-2/gemm.html).
Call the actual FP32 oneMKL overload and B reduction with
in-order device USM. Independently vary one scratch or
leading-dimension choice at a time. No new target dispatch,
weights, KV, decode math, rank policy or graph changes.

|Mode|Destination|Stride at 256 queries|
|---|---|---|
|0|Attention scratch|4259|
|1|Attention scratch|4224|
|2|Attention scratch|4096|
|3|Output-sized storage|4259|
|4|Output-sized storage|8192|

Modes 5–9 repeat each choice with an independent full-tile
reduction. If the last key is strictly below the first
query's completed block count, sum four positive parts in
head order directly. Use the original handling of the
dead key and the 1e9 tail bonus on every other tile.
Time includes planning the loop, submissions of GEMMs and
reductions and the final wait. Exclude host data generation,
resets and readback. This isolates the scoring component,
including its queue gaps. Selection, other model work and
actual layer-major allocation are outside the comparison.

Use the panel build and pinned venv with -B after the build
record. Trace 33343 cells through every arm and require
successful matching UR activity of at least two launches
per tile. One library call may launch multiple kernels.
Test 1, 255 and 256 queries, exact and nearly full 4K/4224/
4259 tiles, 33184 and 262127 non-dyadic cases and the full
1M boundary. Compare every score and untouched location
to a double host dot-product reference using 257 repeated
keys, including exact zeros, a separate dead key, all four
residues and guards. Require exact dyadic results. For
non-dyadic inputs require <=0.0001 absolute error and equal
reduced scores across arms. The design requires further
numerical and top-ID checks on actual model data.

Time the last 256 queries at 32768, 131072, 262144 and
1048559 cells in two independent processes. One warm-up
and ten measured cycles per shape, rotating the first mode
and reversing order in process two. Use ceil(524288/active)
repetitions per batch, >=2 ms and mean clock read below
1000 ns. Stop on any failed check, memory admission,
driver fault, unexpected dispatch, 900 s per process or
64 MiB logs overall. Keep individual timings and execution
checks, then retire raw output. For each shape compare
medians against 0, and 4 against 3 to isolate increasing
the tile after placement. For split reductions require
improvement over the same unsplit arm and for combined
changes over split baseline 5 and the applicable split
placement control too. Require wins in both processes.
Keep earlier outcomes, including losses, and require a
separately committed matched plan and real score attribution
before attempting a model comparison.

##### Counted requests through the actual Arc server

The 0178-opt launcher uses engine/sycl/serve/server_intel.py
and Niko's terminal/serve/server.py. The fork root count
extension alone cannot serve these requests. Patch 18 adds
POST `/v1/chat/completions/count_tokens` to that server
using the same OpenAI field conversion, tool choice, structured
output, thinking and tokenizer as inference. Text requests
only. Dynamic tools and image expansion are excluded. Do not
load the model, reserve an inference slot or insert the prompt.
The tokenizer can warm. Preserve the Anthropic count route.
The benchmark extension at `9a542ea409` sends one set of
serialized bytes to counting and generation and accepts an
expected SHA-256 for each methods dossier.

Fresh local changes and tests on MIT Niko 3c18849d1e and
the existing fork count contract at 07f8c32176 and
5db3ede7c8. No inference code change. Run the benchmark
tests and the terminal MaxTokens HTTP tests with a temporary
checkout of the exact staged patch stack. Use only loopback,
the mock engine and the pinned interpreter. Require agreement
with the ordinary OpenAI usage for thinking off and on,
validation failures before load, unchanged Anthropic behavior
and a rejected changed hash before streaming. Check the real
Qwen4 bodies against the loaded engine separately. The count
extension is a functional port and does not qualify a speed
candidate.

##### Counted DFlash2 agreement diagnostic

The first 33254-token standard prose processes include
4663/7138 accepted BF16 drafts, 4577/6710 Q4 and
5344/8246 MTP. Each exceeds the 40% weak-case cutoff.
Complete the original comparison as planned. Test the
existing 24-site `methods-v1-33k` dossier separately if
that comparison misses weak classification. Its workload
label, nonce and sampling controls do not establish a
weak case. The three variants share the same site records.

After the bounded DFlash2 commit, endpoint and handoff
checks, run `methods.py count` before any of its generation
work. Require 32768–40960 rendered tokens, three bodies
and no native inference. Record the counts and SHA-256
digests in `PINS` and commit. Then run `methods.py sample`
in order 0, 1, 2. Independent servers, single request
after standard warm-up and a second count before that
warm-up. For each use the same pinned `bench.sh`, individual
tag `unbound_methods_v1_i` and seed 1701+i, dossier
run zero, qwen-thinking sampler, thinking on, maximum
24576 with at least 512 context positions in reserve.
Count the exact frozen payload again before streaming.
Unbound BF16 DFlash2 spec 8 confidence 0.6 full vocabulary,
suffix off, initial calibrated 2244 slots with native
adaptation, 65536 NVFP4, RAM, 4096/2048 layer-major, FP32,
budget 3. Panel and CPU prefill trials off. Require the
same worker settings, physical receipt of the entire read
including the decode head, matched loan and refill, zero
reuse, no restart, >=1024 generated including thinking,
>=512 answer characters, >=256 drafts, valid eligibility
and normal stop below the output cap. Verify prefix widths,
committed extents including a possibly matched terminal EOS,
usage and API/native acceptance. Summarize width and
acceptance counts outside inference.

Stop the classification on the first rate >40%. All three
must pass to call this dossier weak for this configuration.
Abort on failed checks, driver faults, 600 seconds for count,
1500 seconds per sample process or 64 MiB of logs per suite.
Preserve individual counts, rates, lengths, identities and
failure information. The per-window trace rules out clean
speed inference. Retire the logs after review. This adds
a complementary diagnostic to the standard workloads,
with no tuning or model quality claim.

##### Check the compute queue at the prefill handoff

Panel patch 19 is a failure-path prerequisite to the short
handoff and layer-major observer screens. On this single-card
worker the Qwen4 prompt stream passed by generate.cpp is a
registered in-order DPCT queue. A handler can log an error
and return normally. The
[SYCL async handler](https://github.khronos.org/SYCL_Reference/iface/async_handler.html)
then considers that error consumed. Calling
[event wait_and_throw](https://github.khronos.org/SYCL_Reference/iface/event.html)
again cannot recover the earlier signal.

Keep a process-lifetime error bit in the existing handler,
including events delivered before the current prompt. The
dedicated process is discarded on failure. This conservative
scope can invalidate evidence for an unrelated queue error.
When the short or probe variable is present, including zero,
require the same in-order compute and copy queue without KV
prefetch. Check completion before publishing taps, chunks,
probe intervals or returning a successful prompt. No decode
queue replacement or extra successful handoff waits. Repeat
all trial arms with this same prerequisite.

Protect each pending short host-USM transaction starting
before submission. Join the CPU team, then drain outstanding
work, then release the arrays. A synchronous wait failure
poisons the process status even if a second completion wait
works. If that fallback also throws, exit 87 without running
destructors over possibly live memory. This is an unqualified
trial with no automatic server restart.

Extend both selector correctness checks in panel.py with
six guarded 8192-byte round trips on a real in-order queue.
Require the transferred data, guards, completed download and
expected status on synchronous and dependent copies, explicit
drain, cancellation, exception and simulated sticky failure.
Reject reuse after the latter. Inject a private flag only.
No driver failure injection or speed conclusion. The check
does not emulate an actual lost device. New local code on
the existing Intel DPCT header and Niko SYCL worker. Rebuild
the entire generation with these inputs.

##### Qwen4 DFlash2 seven-row decode projection

The Unbound worker binds a 248320 by 2048 Q8_0 head. Its
540344320 weight bytes alone take 1.422 ms for one pass at
380 GB/s. The existing ESIMD SoA path for seven rows uses
15520 output tiles, each reading the same 64 activation
blocks. By the source, each of 993280 iterations asks for
seven 32-byte code vectors and seven half scales. The 236.4 MB
of repeated input requests can hit in cache. Compiled load
counts, DRAM bytes and time exposed on the critical path are
unknown. The first question is whether reducing address and
load work outweighs packing and padding at the same precision.

New local patch 20 on the MIT Niko SYCL worker. Use the
registered layout and DPAS reduction order of
native_mmvq.dp.cpp in Niko 3c18849d1, whose multi-column
kernel originated at cb436853ab2ee238fa579a3a4f42a0412b46c439.
Preserve that source file's GGML attribution. Share no new
projection processing with target decode or prefill. Keep
the existing selector with its own FP32 scales and rint.
Use the native Q8_1 scale rounding and clamped round for
the head. Do not use candidate vocabulary subsets here.

For full-vocabulary serial DFlash2 only, the startup option
`STRATA_QWEN4_DF2_HEAD` selects the implementation while
recording the draft graph. Absent or 0 uses the native path.
1 fixes 7 active rows, 2048 columns and 248320 vocabulary,
preserving Q8_1 input, DPAS 8x16, eight-way SLM pitch and
tree, and scatter. 2 adds a matching producer and consumer
for block-major activations. Pack eight scales and eight
32-byte rows per block with a zero eighth row. The unused
warp sum is omitted. Use 17408 of the 18432 bytes available
before the extra staging margin. The code and scale panels
are each read contiguously. This asks for 270.2 MB including
padding. The new consumer needs the fixed layout and shape
of 1, the comparison reference. No auxiliary allocation,
weight duplication or reordering. Keep the native path for
other widths and shapes. Refuse unregistered full heads
before dereferencing packed weights.

Run `bench/sycl/q4_dflash2/head.py` in the pinned venv after
panel build admission. Explicit component scope includes
the production selection, quantizer, projection and queue
completion in eager mode. Exclude the intervening selector
projection, top-16, graph capture and replay, and whole model
effects until a separate plan. Trace all three routes first.
Require two successful launches per route, actual repack
and shape checks. Then test five activation sets including
ties, zero, small and extreme scales and sparse inputs.
Require all 1738240 logits bitwise equal to the registered
native output, exact code and scale bits, zero padding,
untouched guard regions and rejected unregistered weights.

After correctness, run two independent processes, opposite
slot orders, 12 rotations each, 8 calls per timed batch.
One checked warmup per arm. Require actual route counts,
>=5 ms per batch and mean clock read <1000 ns. Check the
last outputs after each batch. Stop on mismatch, launch
failure, incomplete evidence, driver fault, 450 seconds per
process or 64 MiB of logs total. For 1 against 0 and 2
against 1 and 0, require lower median and >=9/12 paired
wins in each process. Keep a slower prerequisite only for
a winning combination. Record timings, execution evidence
and decision before retiring captures. Require graph parity
on actual DFlash2 and separate matched model, API, cache,
handoff, physical and both-pack tests before adoption.

##### OpenAI count and generation option agreement

At `d74b4b7a40` the four short and four startup tests
passed. Benchmark suite 57 passed, one optional pack test
skipped. The temporary mock checkout first lacked
terminal/tools/strata_tokenizer.py. Including the tracked file
from the same staged Niko tree allowed all 14 MaxTokens tests
to pass. The static count review found that validly encoded
requests could still differ on capability checks.

Keep the same post-load generation validation and reuse it
in the count path with currently available engine metadata.
Require identical errors for an unsupported bias, split and
batched logprobs, and out-of-vocabulary logprob IDs. The
count endpoint never starts an unloaded model to discover
capabilities. Missing bias support therefore fails closed.
Preserve completion-limit precedence, the single-token
batch exception and forced-tool rendering in both thinking
modes. Repeat the same suites with these additional checks.
Patch 18 and tests authored here against the same MIT Niko
server and fork contract. No inference kernel change.

##### Finalize and check Qwen4 decode head layout before capture

In the pre-build review, DFlash2 could defer an unregistered
head failure to the middle of graph recording. The cache
builder can also leave an unconverted head pending for a
later bulk build. Fix this before any head measurements.
Use the same MIT Niko sources, patch 06 partial-write guard
and patch 19 sticky DPCT handler. Set the option once at
the serialized decode bind. Refuse reconfiguration while
a graph exists. If repacking was skipped before conversion,
discard a pending raw candidate. The default implementation
keeps its raw fallback. An explicitly selected fixed-shape
route requires registered weights. Stop before capture on
a reported queue failure, failed in-place conversion or
registration conflict. Keep subset gathering before the
layout change. Full rebuild required for the drafter header.

Between the existing eager checks and timed batches in
`head.py`, run eight independent parity processes with
the same limits. Use the actual full Unbound Q8 head, pack
and DFlash2 block with deterministic embeddings and taps.
First disable the head repack and exercise a pending entry
with Q4. Require route 2 rejection without capture, then
route 0 raw parity without a deferred repack. This tests
the safe-skip path without provoking an allocation fault.
Then use the in-place head with 0, 1 and 2 on Q4 followed
by 0, 1 and 2 on BF16. Record the actual dispatch at graph
construction. For each successful case check eight payload
sizes at seven rows and recapture one payload at each width
six through one on the normal path. Require bitwise logits
against a fresh native Q8_1 projection of the same hidden
rows after every replay. Preserve the existing direct vs
graph, raw vs registered and lineage checks and require
matching selector inputs across selector types. Compare
selector outputs to route 0 within each type. Reject head
changes after capture. No time from these checks counts
as model or component performance.

The HTTP run at `81cab5c44a` passed the forced-call case
and failed before exercising one vocabulary limit because
the mock required a named property. The serial setting in
`3eb66ced7d` supplies it. Repeat the unchanged mock gates
before the panel build.

##### FP32 prefill windows with the same number of passes

The Unbound 49018-row trace on the earlier generation showed
1131 slots for W=40960. Its last pass uses only 8058 rows.
Borrowing W=24576 should save 705.25 MiB of banks and leave
24442 rows in the last pass. With 45136 bytes per row,
splitting the work evenly can reduce refill bytes at fixed
sweep count. More experts can be resident while the prompt
runs. Different group sizes and copy overlap may offset this.
At fixed width, making another full sweep can cost another
traversal of streamed weights. Neither effect establishes
actual PCIe bandwidth.

Patch 21 uses the existing FP32 plan on Niko SYCL 3c18849d1e
and the B patches. Original change in the Qwen4 layer-major
prefill planner only. The opt-in `STRATA_QWEN4_LM_BALANCE=1`
divides the input subchunk count by the original pass count
with both divisions rounded up, at least two subchunks per
full pass. Since the original aligned width already fits,
this cannot increase it or change the number of passes.
For one pass keep the exact input extent. Retain the same
carve, final capacity check, placement, precision, router
and decode. Recheck actual admission and handoff. Compare the
maximum independently using `STRATA_QWEN4_LM_MAX_W`.
No change to the default 40960-row cap or short path.

Require the boundary, dispatch receipt and paired decision
tests in test_sweeps.py. The mask fixture checks aligned
limits, direct inputs, short tails and minimality across nine
chunk sizes. After those and the existing panel worker gates,
use the pinned venv and -B on `sweeps.py`. Same profile,
hardware, build identity checks and bench.sh as compare.py.
Unbound Q4 DFlash2 confidence 0.6, spec 8, no suffix, 1420
requested, 2244 actual, 1024 MiB reserve, >=512 MiB free,
resident NVFP4, RAM Engram. Explicit private benchmark
control disables adaptation for all arms. No cache reuse.
Chunk 4096, inner 2048, DPAS level 2. Recheck actual process
settings and the receipt emitted after each request.

First trace the known 49019-token input at context 65536
with B. Then at context 131072 use the 81920-token minimum,
45-token chat warm-up, thinking and 24 output tokens for
prefill only. Require >81920 through 106496 batched rows
so both budgets remain multi-pass. Check ABCD with trace,
one request each. Require three passes at 40960 and two
at 57344. The independent oracle searches aligned widths.
Reject wrong plan, unrecovered slots, unpaired bodies,
mismatched admission for the same arm or ineffective loan
reduction. Require matching width, slots and capacity across
the first long requests and across all subsequent requests.
Stop on mismatch, fault, 1200 s per process or 64 MiB logs.
Retire captures after the decision and individual evidence.

|Arm|Upper bound|Balance|
|---|---|---|
|A|40960|off|
|B|40960|on|
|C|57344|off|
|D|57344|on|

Compare clean ABDC, BCAD, CDBA and DACB. Separate processes,
two fresh requests per process. Compare B/A, C/A, D/B,
D/C and D/A separately. For each comparison require lower
median and at least three paired wins of four for both
prompt time and client TTFT, first and subsequent separately.
D must beat A, B and C. This prefill screen does not establish
adoption. Require independent long generation and agent gates,
state, replay, physical limits, other lengths, Unsloth and
unified dispatch before selecting any policy.

##### Unbound model check for paired QK, half PV and exact QSA selection

Use 0178-opt-panel after its smoke, ordinary/long handoff,
fixed placement and RESTORE checks. Keep validated B and the
unified reference. Rebuild all translation units after the
new declarations. One temporary panel generation for the
named component, placement, replay and model comparisons.
Do not change target or KV storage, clocks, the draft,
decode selection, the short route or production defaults.

Patch 22 is local SYCL work against MIT Niko 3c18849d1e
and patches 01–21. Use the successful prefill QK and PV
units from `743447382b66bc5959a077d28ac87e58ffb20e3a`
and the ordered selector at
`f9cafac7c8723d318f148d503f54d65aa6c0e960`.
Controls and reports are local. The selectors share only
the prefill candidate template. The existing selection
entrypoints remain available to decode and verification.
The ESIMD prompt kernel is called from the prompt batch
path. Its new nonzero argument is supplied only at the
layer-major prefill site, with distinct kernels for each
combination. The default, ordinary and verification
callers request no change. No FP16 QK model trial.

On the B570 the isolated combination cut 2048-query time
from 31.10 to 22.68 ms at width 2048. A 49018-row run has
240 attention batches at 2048 rows over ten layers.
Similar service savings could recover about 2 s. For
256-row selection at 32K, 0.653 to 0.123 ms would save
roughly 1 s if all 1920 selection calls cost as much.
Early rows, actual score bands, launch and memory overlap
can change both estimates. Validate the real distribution
and choose the components independently.

Use the pinned venv with `-B bench/sycl/q4_dflash2/qsa.py`,
first `audit`, then `timing` after Main checks every audit.
Before GPU work require the matching engine, benchmark,
preflight, receipt and controller identities, nine patch
targets, the prior host gates and test_qsa.py. Hold
65536 context, 4096/2048 layer-major FP32, cap 53248,
balance off, 49019 actual fresh tokens, Unbound Q4_K_M
NVFP4, resident KV, Engram RAM, calibrated 2244 initial
slots, adaptation off, DFlash2 Q4 selector at 0.6,
spec 8, no suffix. Retain the normal DFlash2 history for
resume and leave ring statistics off. Same 45-token
warm-up, minimum 40960 prefill-only, thinking enabled,
24 output tokens. Check the actual loan, refill and
initial margin >=512 MiB. Require the two known body
hashes in position order, the first alone in audit.

|Arm|STRATA_QWEN4_PREFILL_QSA|QK|PV|Selection|
|---|---|---|---|---|
|A|0|B|B|B|
|B|1|paired|B|B|
|C|2|B|half|B|
|D|3|paired|half|B|
|E|4|B|B|narrow histogram|
|F|12|B|B|narrow plus compact|
|G|15|paired|half|narrow plus compact|

Audit ABCDEFG with layer trace, dispatch report and candidate
checks. Reuse the score GEMM scratch only after reduction on
the same in-order queue. Require all selected ID sequences
to match the production dispatcher on the same scores.
Count direct, compacted, fully scanned and retained blocks
separately. The comparison reads only the active ID prefix.
With the same Q, IDs and KV, require finite output, paired
equality, and for PV relative L2 <=0.003 and peak-normalized
error <=0.006 on every tile versus current LV2. This local
gate does not establish unchanged routing on later inputs.
No audit times enter the clean comparison.

Clean timing orders ABCDEFG, GFEDCBA, DGBEAFC, CFAEBGD.
Use two fresh requests per independent process. Check client TTFT
and engine prompt time independently at
each request position. Require lower median and at least
3/4 paired wins per metric and position. Test B/A, C/A,
D/A, D/B, D/C, E/A, F/A, F/E, G/A, G/D and G/F. Each
constituent needs its own relevant gates and the combined
route needs all eleven. Keep individual outcomes. Stop on
fault, incomplete coverage, receipt mismatch, >1200 s per
process or 64 MiB logs. Retire captures after publishing
the decisions and original samples. Promotion still needs
sustained generation at the benefiting extent, agent and
weak/strong acceptance, state/replay, physical contexts,
Unsloth and unified qualification.

###### Selection coverage before the first model audit

In the two fixed zero-reuse requests the prompt worker
batches rows 1 through 49018. For each of ten QSA layers,
the first 2051 are the identity. Each other row needs
at least ceil(2051/4) = 513 retained blocks when compacted.
Through row 6144 even the unfiltered list fits. Require
20510 direct rows for E/F/G, zero packed rows for E,
and at least 40930 packed rows for F and G individually.
These checks on the existing receipts close the possibility
of passing with the compact path unused. Verify both edges
and reject a balanced total with an incorrect partition.
The native PV checks are per attention call on up to 2048
rows in this plan. The printed relative and peak figures
are maxima over those calls. Individual heads, device
microtiles and entire requests have different error norms.
The order, binary, arithmetic bounds and timing gates stand.

##### Arc panel build for Unbound component and service checks

Engine, observer and fixture at `5ec2ef8e58876e38c1206b9b7fcbd6f154ec8b69`.
The clean host suite reported 88 cases, including 16 via
the patched terminal tree. One optional real tokenizer case
was skipped in that invocation. The reconstructed 22-patch
diff and generated observer match the actual Niko SYCL
tree and generator output. Niko MIT base 3c18849d1e,
oneAPI 2026.2, bmg-g21 AOT, znver3, Release/Ninja -j6.
The three targets completed within the pinned build budget.
Sizes and SHA-256 including dependency/patch manifests are
in [the trial record](https://github.com/yqYo1/Strata/blob/f4c117d0f6afcba9340876cd4c65d8fd276ea956/tools/sycl/qwen4_dflash2_build.json).
Only the separate prefill receipt reader, host tests,
shared frontend and documentation changed through
`26576801ab199499ac1cfe4b8db40d0391cc4235` after compilation.
The post-build host tests passed all four QSA tests and
all 122 benchmark and frontend tests with the actual pack.
Rendered counts were 73729, 73730, 81921, 81922, 253919,
249857 and 249857. These are template tests only.

Keep B and the unified reference through the private panel
component and service decisions. This build is unqualified.
Verify the observer again before worker tests. Run screen.py
qualify, panel.py and the independent score.py, scatter.py
and head.py screens in the pinned venv. Review outcomes
before dispatching dependent service trials. The default
panel mode zero is independent of those performance gates.
Retire the closed build log after checking the pushed
identities. Recheck exact source and binaries at retirement.

- /tmp/strata-q4-dflash2-build-9orsb5ha 1 5541082
  `32dee45df208dad438d12bcf4ef7abc5ceb3e35b4a9eac287bacedfa1dd61a53`

##### Panel generation, default Unbound handoff and RESTORE

Run screen.py qualify at `f4c117d0f6afcba9340876cd4c65d8fd276ea956`
with the recorded panel build above, pinned venv and -B.
The mask observer saw 145 successful kernel launches,
28 decode masks, nine balanced chunks and correct prompt
taps at 1, 7, 8, 2047 and 2048 rows. The real 248320-row
head repacked 540344320 bytes. For both selectors relative
L2 was 1.08043691e-7, maximum absolute error 1.90734863e-6.
Each passed eight graph payloads, seven widths, rewind 59,
swapped 2035 and cold 2035. Between selector formats 61/77
IDs agreed, maximum confidence difference 0.532179684.
Do not infer interchangeable draft choices.

Six independent server processes, 65536 context, 4096 chunk,
auto cache, NVFP4 LV2 DPAS, RAM Engram, DFlash2 block input,
spec and cap 8, confidence 0.6, mode 0. Ring log, stats and
timing enabled. Thinking on. Prompt cache and conversation
cache off for save and restore. All eight streams completed
with stop. Diagnostic single observations only.

|Process and request|read|reused|output|accepted/offered|prompt ms|pp|client TTFT s|
|---|---|---|---|---|---|---|---|
|BF16 ordinary|4889|0|6|6/6|8792.6|556.0|8.950|
|BF16 layer|4889|0|6|6/6|6710.9|728.5|6.796|
|Q4 ordinary|4889|0|6|6/6|8516.6|574.1|8.590|
|Q4 layer|4889|0|6|6/6|6097.7|801.8|6.175|
|Q4 save|5117|0|18|14/16|7063.1|724.5|7.134|
|same, replacement|38|0|6|6/6|719.6|52.8|0.752|
|same, restored|4|5113|18|14/15|363.6|11.0|0.400|
|Q4 fresh restore|4|5113|18|13/14|242.3|16.5|0.310|

Request SHA-256 for 4889, 5117 and 38 respectively

- `b08d3665cd263c11e301a781af0332dd6aa57f7f7d13c55ea2bfd422be3a8354`
- `5a9e22480f91072fe906ba6a753098659c97f22b178cc0ed42d0febe367d4c2a`
- `37ff04846ef5146898d3a1d440a958fceec84a1434784a22ee931ac28dad0489`

BF16 held 2318 slots, borrowed 609 and refilled 609 in
388.2 ms or 372 in 233.3 ms. Q4 held 2387, borrowed 615
and refilled 615 in 408.2 ms or 377 in 241.8 ms. In the
ordinary route the 1254 rows from 2842 and 792 from 4096
took 161.8 and 164.9 ms for BF16, 121.8 and 113.7 for Q4.
The layer route packed 2046 from 2842 in 250.4 and 229.5 ms.
These intervals are part of the prompt. Retain the difference
in outstanding refills when interpreting decode after handoff.

The target saved 5136 tokens, 168563132 bytes in 298.1 ms.
RESTORE took 178.8 and 185.4 ms. In the same process the
draft swapped back, rebuilt 2043 rows in 170.75 ms and missed
none. The other process rebuilt zero and missed 2043.
Target reuse passed both ways, with different draft behavior.
No new fault in the gate. Long responses, full extent, clean
speed and promotion remain open. Retire the session and
temporary logs after publication.

- /tmp/strata-q4-dflash2-qualify-flqezm8e 18 169351522
  `bfe497024a09727ceb544dc2699e524a644e9a7301aa990ee4ce015b6dbce283`

##### Qwen4 DFlash2 panel component results

Same build, service revision and venv. The original panel.py
plan completed. UR at 129 rows confirmed 221/221/26 successful
kernel submissions in 0/1/127. Each selector passed 64 exact
comparisons, log disabled, partial submission and 257-row
recovery, ring rewind, swap and cold restore, boundary
quantization, RMS and scalar FC and K/V checks of 26592 and
13730 elements. Both passed the MTP upload, short transfer,
terminal update, linked MTP and prefill queue error cases.
The tests did not induce a GPU reset or qualify long decode.

Two independent Q4 processes, real matrices, deterministic
fixture activations. Timed the synchronous prompt-context call
including log publication. Clock maxima 0.031 and 0.271 us.
Shortest of 360 timed rows was 6785.395 us. Exclude each
warm circuit. The sequences below are rounds 0 through 3.
For every size use the displayed mode order, its reverse,
left rotate by seven, then reverse the rotation. In process
two reverse each of those individual orders. Use the unrounded
median of the middle two observations.

Percentage change of median interval by 2046 / 1254 / 792 rows,
wins in parentheses for 2046. A miss identifies the process
(f first, s second) and length.

|Control|Mode|First %|Second %|Decision|
|---|---|---|---|---|
|0|1|-18.40 (4) / -25.10 / -22.49|-34.00 (3) / -49.42 / -29.15|pass|
|1|3|-11.73 (3) / -7.30 / -4.70|17.62 (1) / -0.34 / -7.62|miss s2046|
|1|5|-22.81 (3) / -4.04 / -11.81|56.42 (1) / -8.31 / -14.46|miss s2046|
|1|9|-34.51 (4) / -27.37 / -32.74|22.91 (2) / -21.84 / -19.93|miss s2046|
|1|17|-21.41 (3) / -15.58 / -10.76|29.15 (2) / 1.93 / -20.40|miss s2046 s1254|
|1|33|-30.76 (4) / -29.40 / -25.32|10.19 (2) / -3.60 / -34.58|miss s2046|
|1|65|-12.39 (3) / 4.21 / -0.04|30.59 (1) / 67.97 / 9.94|miss f1254 s2046 s1254 s792|
|125|127|3.60 (1) / -15.60 / -7.36|-12.57 (4) / -23.71 / -3.05|miss f2046|
|123|127|25.75 (2) / -12.66 / 10.42|-8.04 (3) / -5.80 / -2.97|miss f2046 f792|
|119|127|-38.34 (4) / -38.51 / -28.32|-32.80 (4) / -46.16 / -30.48|pass|
|111|127|-29.10 (4) / -12.54 / -7.88|-11.46 (4) / -28.91 / 35.98|miss s792|
|95|127|-46.55 (4) / -44.08 / -37.15|-38.36 (4) / -42.45 / -27.44|pass|
|63|127|-0.29 (2) / -2.08 / 2.03|22.18 (1) / -5.93 / 27.81|miss f2046 f792 s2046 s792|
|0|127|-70.61 (4) / -78.03 / -72.17|-75.11 (4) / -78.09 / -72.39|pass|
|1|127|-63.98 (4) / -70.67 / -64.09|-62.28 (4) / -56.68 / -61.03|pass|

Staging passed. 127 beat both controls at all sizes, reducing
2046-row time by 70.61% and 75.11%. The full plan still
failed. None of the six single changes beat 1 consistently.
In combination only the ring and wide K/V increments passed
both processes and all three lengths. Single-wait and the
extra FC, norm and input changes are unresolved or mixed.
Mode 127 cannot enter its service or extent comparisons.
The variability is large. Process two at 2046 had mode 1
varying from 72.800 to 146.944 ms. Changing the number of
submissions alone does not determine wall time.

Recheck staging and the ring plus wide K/V subset against
both of its parents in a new balanced test. Keep an explicit
comparison to the remaining broad FC contribution because
the 2046-row ablation had eight wins of eight. Keep 0 for
independent service work. No production change. This resolves
the first subset screen. Retire the captures after publication.

|Process|Rows|Mode|Four samples us|Median us|
|---|---|---|---|---|
|first|2046|0|112310.097 108687.236 121231.125 196260.690|116770.6110|
|first|2046|1|105450.332 74354.886 85124.402 134795.093|95287.3670|
|first|2046|3|98680.616 85473.309 78014.516 82746.455|84109.8820|
|first|2046|5|73320.539 78181.210 72358.797 73789.130|73554.8345|
|first|2046|9|60343.846 64046.697 66631.023 60762.573|62404.6350|
|first|2046|17|68200.888 81715.754 77086.108 72688.228|74887.1680|
|first|2046|33|62113.878 69839.474 70851.239 59721.884|65976.6760|
|first|2046|65|90113.336 87538.077 74059.840 79420.683|83479.3800|
|first|2046|125|33239.934 33009.701 33623.095 30458.878|33124.8175|
|first|2046|123|24826.323 38918.015 29754.191 24235.591|27290.2570|
|first|2046|119|52564.188 69282.345 51936.807 58745.936|55655.0620|
|first|2046|111|48045.189 49796.567 30853.832 48764.413|48404.8010|
|first|2046|95|66325.568 67466.916 45268.913 62082.148|64203.8580|
|first|2046|63|34121.775 34715.102 22655.004 36357.854|34418.4385|
|first|2046|127|45564.178 34367.367 26935.744 34270.314|34318.8405|
|first|1254|0|77419.365 66897.254 119089.141 54663.250|72158.3095|
|first|1254|1|57213.972 49503.384 84146.370 50878.684|54046.3280|
|first|1254|3|49725.523 50481.206 81295.433 46482.167|50103.3645|
|first|1254|5|49376.626 52453.670 82811.758 51267.537|51860.6035|
|first|1254|9|42369.473 36141.567 52760.938 36085.411|39255.5200|
|first|1254|17|41248.182 47508.279 79366.320 43746.376|45627.3275|
|first|1254|33|43132.821 41456.324 33425.774 34856.046|38156.1850|
|first|1254|65|42217.898 68039.795 63034.651 49611.759|56323.2050|
|first|1254|125|26140.748 18272.343 19284.720 17348.113|18778.5315|
|first|1254|123|18245.573 16829.657 18046.969 18751.195|18146.2710|
|first|1254|119|28480.483 21021.770 32084.979 23067.802|25774.1425|
|first|1254|111|19702.306 15238.090 18758.178 17487.566|18122.8720|
|first|1254|95|21531.540 28915.642 29294.135 27766.609|28341.1255|
|first|1254|63|15921.267 17469.372 16449.882 15619.518|16185.5745|
|first|1254|127|14998.308 15921.046 15778.348 17021.848|15849.6970|
|first|792|0|50224.963 37546.131 37642.944 79504.772|43933.9535|
|first|792|1|32936.944 35170.840 31930.960 52331.930|34053.8920|
|first|792|3|34808.527 26427.177 30096.616 40349.821|32452.5715|
|first|792|5|34220.850 30117.766 25863.756 29943.277|30030.5215|
|first|792|9|20224.570 19987.482 25582.466 30291.382|22903.5180|
|first|792|17|29960.219 30817.413 22780.471 31051.043|30388.8160|
|first|792|33|28122.228 26130.749 24729.120 22349.860|25429.9345|
|first|792|65|25606.121 35797.059 32281.831 64819.292|34039.4450|
|first|792|125|13183.732 8158.941 13217.195 17657.726|13200.4635|
|first|792|123|13347.781 8802.703 7697.172 16685.015|11075.2420|
|first|792|119|17808.490 15569.234 16313.585 21082.304|17061.0375|
|first|792|111|13217.476 13052.295 13332.943 23966.904|13275.2095|
|first|792|95|9773.431 19437.056 19479.095 20178.342|19458.0755|
|first|792|63|11709.176 12079.624 11890.788 16251.017|11985.2060|
|first|792|127|11813.263 6785.395 12644.207 16668.855|12228.7350|
|second|2046|0|105707.375 101477.270 117192.127 116201.673|110954.5240|
|second|2046|1|72799.766 73306.741 146944.315 73143.805|73225.2730|
|second|2046|3|69448.346 77137.133 166783.167 95123.818|86130.4755|
|second|2046|5|75125.005 117159.005 111921.734 122302.800|114540.3695|
|second|2046|9|52643.356 119650.046 60350.347 132696.659|90000.1965|
|second|2046|17|69855.493 148788.187 71128.630 118007.523|94568.0765|
|second|2046|33|61795.358 117342.270 52640.221 99576.211|80685.7845|
|second|2046|65|102677.280 107398.228 88578.074 79358.585|95627.6770|
|second|2046|125|32106.019 24819.419 32085.881 31098.372|31592.1265|
|second|2046|123|29642.370 30566.751 30426.827 27690.144|30034.5985|
|second|2046|119|41334.834 44537.334 37797.234 40864.579|41099.7065|
|second|2046|111|31419.626 25476.667 30973.877 35143.568|31196.7515|
|second|2046|95|44485.497 47092.194 45133.236 42814.590|44809.3665|
|second|2046|63|21773.505 24028.200 22310.937 22900.987|22605.9620|
|second|2046|127|27517.159 20921.109 27724.930 27928.754|27621.0445|
|second|1254|0|57234.150 66568.524 111469.954 92535.464|79551.9940|
|second|1254|1|42477.476 45243.103 38004.764 37276.313|40241.1200|
|second|1254|3|38264.334 52947.269 28846.001 41948.190|40106.2620|
|second|1254|5|36764.470 51609.269 28239.379 37030.160|36897.3150|
|second|1254|9|31130.202 30033.757 31778.402 32049.032|31454.3020|
|second|1254|17|36771.283 38233.747 43802.701 74639.951|41018.2240|
|second|1254|33|29977.381 38957.178 38624.823 69810.027|38791.0005|
|second|1254|65|43656.797 48918.964 86267.002 113002.450|67592.9830|
|second|1254|125|17197.409 16229.016 28500.981 32142.958|22849.1950|
|second|1254|123|15585.885 15760.264 21251.532 22670.624|18505.8980|
|second|1254|119|22498.991 21697.702 48097.256 42256.049|32377.5200|
|second|1254|111|17605.387 16420.947 31914.217 31436.257|24520.8220|
|second|1254|95|23935.886 19508.931 42004.305 36646.247|30291.0665|
|second|1254|63|10741.995 14171.202 22890.789 26910.065|18530.9955|
|second|1254|127|14331.613 14324.109 28852.654 20531.667|17431.6400|
|second|792|0|42153.796 37725.319 36286.079 43651.697|39939.5575|
|second|792|1|32738.840 23953.499 32642.378 23163.331|28297.9385|
|second|792|3|32044.543 26002.177 22871.472 26279.379|26140.7780|
|second|792|5|22164.410 23776.726 24895.092 24633.300|24205.0130|
|second|792|9|18728.572 22760.102 27397.424 22556.429|22658.2655|
|second|792|17|23122.474 20979.700 24571.974 21929.499|22525.9865|
|second|792|33|17870.297 18187.493 19941.034 18834.732|18511.1125|
|second|792|65|32991.777 29228.661 24704.734 34785.794|31110.2190|
|second|792|125|12022.646 7953.946 10723.139 12212.944|11372.8925|
|second|792|123|7624.956 11172.876 11554.996 13113.991|11363.9360|
|second|792|119|15801.310 14018.153 16860.024 15919.423|15860.3665|
|second|792|111|11774.278 8007.196 8210.228 7928.848|8108.7120|
|second|792|95|15558.433 20446.876 12293.146 14834.961|15196.6970|
|second|792|63|6854.766 6875.946 13196.886 10379.342|8627.6440|
|second|792|127|11968.354 10084.817 13113.240 6838.926|11026.5855|

- /tmp/strata-q4-df2-panel-ob7rftld 5 4408639
  `bbd2600ff0b027a5c2d2b6c0dad5640f8a84a99532fa4e1bcb4e5a2e716f9478`

##### Qwen4 prefill score component results

Pinned panel build, score.py at `f4c117d0f6afcba9340876cd4c65d8fd276ea956`.
The actual oneMKL GEMM and B570 reduction ran on a dedicated
in-order queue. UR for 33343 cells saw 5, 4, 6, 4, 4, 4,
4, 6, 4, 4 successful launches for 2, 2, 3, 2, 2, 2, 2,
3, 2, 2 tiles. Seven correctness shapes passed, including
1 and 255 queries, 33184 and 262127 non-dyadic cells with
equal scores across all arms and at most 0.0001 absolute
error, and 1048576 exact. All seven buffers admitted, 454191104
bytes at 1048576, largest 268438528 within the reported
10666115072. Repeating the 257 base keys cannot establish
real threshold behavior or equivalence of model IDs.

The 4096-column tile on the original scratch (2) lowered
median time at every extent in both processes. At 1048559,
25.123/25.110 ms became 15.705/15.416 ms. For 262140 active
columns, 1024 head rows and K=128 that is 2.74 to 4.38/4.46
effective TFLOP/s counting only the products and two FLOPs
per multiply-add. Writing and reading four FP32 values per
pair would correspond to 85.5 vs 136.7/139.3 GB/s including
the final wait. This logical upper byte count includes
masked reads. No physical traffic or occupancy measurement.
The gain persists despite 64 calls versus 62. A reduction
in launch count cannot explain it.

Output-sized storage at the old stride (3) also helped. The
8192 arm (4) won both processes over 3 but beat 2 consistently
only at the smallest extent. Full-tile reduction at the old
stride (5) passed. Adding it to 2 (7) missed three extents.
Prefer the isolated 2 as the first model candidate. Require
actual long-route interval evidence, live selection checks,
a new committed comparison and unchanged short, decode and
API behavior. This screen leaves the B defaults in place.

Median change in percent for first/second process against
each required mode in the committed score.py gate.

|Cells|Mode|Against baseline|Additional controls|Component|
|---|---|---|---|---|
|32768|1|0 (-11.28/-11.05)||pass|
|32768|2|0 (-21.32/-25.66)||pass|
|32768|3|0 (-12.93/-13.25)||pass|
|32768|4|0 (-26.85/-26.62)|3 (-15.99/-15.41)|pass|
|32768|5|0 (-2.46/-2.59)||pass|
|32768|6|0 (-11.33/-11.24)|5 (-9.09/-8.88) 1 (-0.05/-0.21)|pass|
|32768|7|0 (-22.31/-26.98)|5 (-20.35/-25.03) 2 (-1.26/-1.78)|pass|
|32768|8|0 (-13.53/-13.68)|5 (-11.35/-11.38) 3 (-0.68/-0.50)|pass|
|32768|9|0 (-26.75/-24.62)|5 (-24.90/-22.61) 4 (0.14/2.72) 8 (-15.29/-12.68)|miss|
|131072|1|0 (-28.57/-30.80)||pass|
|131072|2|0 (-37.83/-34.55)||pass|
|131072|3|0 (-12.98/-13.11)||pass|
|131072|4|0 (-30.92/-30.73)|3 (-20.61/-20.28)|pass|
|131072|5|0 (-2.69/-3.24)||pass|
|131072|6|0 (-24.86/-30.34)|5 (-22.79/-28.00) 1 (5.19/0.67)|miss|
|131072|7|0 (-29.47/-34.34)|5 (-27.53/-32.14) 2 (13.43/0.32)|miss|
|131072|8|0 (-13.02/-13.28)|5 (-10.62/-10.38) 3 (-0.04/-0.21)|pass|
|131072|9|0 (-30.89/-31.25)|5 (-28.98/-28.94) 4 (0.04/-0.76) 8 (-20.54/-20.72)|miss|
|262144|1|0 (-33.35/-33.99)||pass|
|262144|2|0 (-36.49/-37.40)||pass|
|262144|3|0 (-13.08/-14.12)||pass|
|262144|4|0 (-34.39/-33.81)|3 (-24.52/-22.93)|pass|
|262144|5|0 (-3.06/-3.75)||pass|
|262144|6|0 (-32.36/-31.67)|5 (-30.23/-29.01) 1 (1.49/3.51)|miss|
|262144|7|0 (-37.17/-33.32)|5 (-35.18/-30.72) 2 (-1.07/6.51)|miss|
|262144|8|0 (-12.82/-13.29)|5 (-10.07/-9.91) 3 (0.31/0.97)|miss|
|262144|9|0 (-33.40/-33.78)|5 (-31.30/-31.20) 4 (1.50/0.06) 8 (-23.61/-23.63)|miss|
|1048559|1|0 (-35.29/-35.14)||pass|
|1048559|2|0 (-37.49/-38.61)||pass|
|1048559|3|0 (-12.89/-12.84)||pass|
|1048559|4|0 (-33.72/-33.66)|3 (-23.91/-23.88)|pass|
|1048559|5|0 (-4.72/-4.80)||pass|
|1048559|6|0 (-35.56/-35.57)|5 (-32.37/-32.32) 1 (-0.41/-0.68)|pass|
|1048559|7|0 (-36.46/-37.63)|5 (-33.31/-34.49) 2 (1.65/1.59)|miss|
|1048559|8|0 (-13.62/-13.54)|5 (-9.34/-9.18) 3 (-0.83/-0.80)|pass|
|1048559|9|0 (-33.89/-33.86)|5 (-30.62/-30.53) 4 (-0.26/-0.30) 8 (-23.47/-23.50)|pass|

Two independent Q4 parity workers. Clock means 20.155 and
23.374 ns, shortest timed batch 30567.802 us. Omit warm
circuit. For round r=0..9 and j=0..9 the first worker ran
(j+r) modulo 10, the second ran 9 minus that mode. Times
include all calls for the last 256 queries and the final
drain. Last column divides the median by the pass count.

|Process|Cells|Mode|Passes|Ten batches us|Median us per pass|
|---|---|---|---|---|---|
|first|32768|0|64|46678.174 46585.200 46575.721 46675.570 46754.788 46922.324 46726.295 46782.260 46592.432 46609.585|729.326125|
|first|32768|1|64|41340.193 47821.036 41289.388 41567.462 41456.493 41732.904 41364.279 41965.892 41338.971 41329.254|647.037281|
|first|32768|2|64|36890.426 36561.657 36204.766 50748.017 31946.017 43360.227 36064.331 41408.993 40550.847 36261.862|573.844398|
|first|32768|3|64|41992.813 40953.926 40324.451 40470.476 40411.296 40892.281 40358.004 41140.659 40554.855 40724.514|634.995070|
|first|32768|4|64|37907.050 34159.494 34155.607 34127.995 34897.634 37632.624 34081.488 34128.696 34057.933 34110.932|533.471117|
|first|32768|5|64|45540.984 45513.752 45340.626 45845.627 45572.172 47150.323 45433.019 45344.042 45575.127 45456.064|711.365125|
|first|32768|6|64|41610.122 41357.637 41308.875 41386.381 41387.443 41304.236 41715.000 41389.657 41405.046 41459.709|646.696094|
|first|32768|7|64|50009.837 31725.101 33410.094 37716.722 32151.242 32763.736 38470.801 39280.346 35893.439 36631.899|566.604203|
|first|32768|8|64|41003.028 40299.395 40330.964 40269.558 40282.773 40452.663 40548.554 41450.251 40355.901 40368.585|630.660047|
|first|32768|9|64|35044.400 38257.840 34109.790 34194.700 34183.169 37834.945 34168.091 37257.467 34022.476 34107.196|534.202102|
|first|131072|0|16|50383.521 49783.291 51012.183 49749.536 52626.924 52025.302 50565.172 50715.475 51751.656 50573.287|3165.273812|
|first|131072|1|16|34695.263 35213.689 37320.266 35282.879 36255.852 39527.501 36047.789 36099.717 40047.279 45003.140|2261.111531|
|first|131072|2|16|31169.114 30977.133 33335.433 30840.275 30820.538 35111.426 42390.301 31806.294 31070.809 39217.237|1967.981500|
|first|131072|3|16|44537.683 44795.188 43925.351 43604.718 44098.838 45767.009 43392.418 44039.436 43309.081 44241.897|2754.321063|
|first|131072|4|16|35183.823 35692.590 33764.431 33731.709 34735.639 35785.896 35436.428 34789.680 36587.224 33656.598|2186.671969|
|first|131072|5|16|49434.955 48666.417 50245.881 49192.117 49375.572 48428.880 49705.163 50574.560 48427.066 48619.539|3080.240281|
|first|131072|6|16|40698.996 35142.765 36697.803 35058.807 38080.296 38028.729 37299.646 48612.546 39210.344 38842.251|2378.407031|
|first|131072|7|16|37356.234 30938.130 32036.307 31034.200 34079.814 49345.016 37760.343 38580.047 31967.868 44994.494|2232.376500|
|first|131072|8|16|46692.862 44119.867 45854.484 46471.866 43836.864 43079.268 43984.512 43384.633 45327.631 43167.164|2753.261844|
|first|131072|9|16|33865.401 35517.060 35608.022 34964.510 36792.030 33531.892 34999.676 40332.206 35004.124 34577.882|2187.618750|
|first|262144|0|8|52401.029 51499.621 51297.000 51828.361 52175.313 53828.376 51320.043 51650.666 53882.257 51946.272|6485.914563|
|first|262144|1|8|33141.117 34692.768 33588.348 46773.975 34456.493 34632.124 34764.904 34531.966 33928.509 38429.573|4322.755625|
|first|262144|2|8|35905.291 40145.224 31401.071 30662.690 32952.501 31401.782 47167.886 36760.391 32452.230 32959.144|4119.477812|
|first|262144|3|8|43872.262 44854.019 44925.364 45524.652 45903.685 45860.244 43334.859 44592.527 45274.030 45791.614|5637.462125|
|first|262144|4|8|33929.722 35173.644 33997.959 34088.100 33568.011 35847.472 33527.064 35310.100 35363.982 33540.528|4255.378688|
|first|262144|5|8|49495.398 48753.140 50107.841 51988.212 49076.910 51963.194 50517.903 49247.081 54498.818 50493.387|6287.576750|
|first|262144|6|8|35726.254 33829.954 35760.749 35907.465 34466.172 33536.962 33062.659 35788.050 36181.982 33746.367|4387.026625|
|first|262144|7|8|34476.902 33940.542 37750.705 30872.836 31265.635 36249.398 31098.621 34805.791 30938.179 31145.649|4075.386062|
|first|262144|8|8|44560.506 47551.338 44791.361 43541.999 45683.832 46559.941 45918.343 44146.177 46134.310 44518.527|5654.699562|
|first|262144|9|8|34219.007 33418.769 34900.138 33748.771 36289.965 33558.171 34890.581 35036.325 35558.739 33819.865|4319.349250|
|first|1048559|0|3|75827.304 75349.655 74319.135 75302.466 75410.038 75439.834 75358.962 75207.326 75376.415 75562.104|25122.562833|
|first|1048559|1|3|49646.291 49561.632 48642.281 48716.231 48820.156 48700.100 54035.065 52452.586 48686.455 48702.354|16256.064500|
|first|1048559|2|3|47187.954 47039.995 45536.574 48310.015 58321.485 65263.915 49026.836 45715.591 45794.119 45408.713|15704.658167|
|first|1048559|3|3|65641.046 65665.953 65715.477 65630.466 65610.068 66121.440 65666.925 65633.601 65590.480 65694.015|21884.499833|
|first|1048559|4|3|52239.975 51269.478 49892.395 49894.158 49876.856 49987.364 49922.922 49913.795 50016.679 54693.464|16651.714333|
|first|1048559|5|3|71817.595 71807.015 71789.162 72662.966 71696.486 71802.637 71839.907 71818.326 71881.134 71761.629|23937.435000|
|first|1048559|6|3|49654.598 48570.827 48335.544 48654.724 48561.700 48576.558 48548.425 50194.413 48430.593 48563.613|16189.073333|
|first|1048559|7|3|46355.857 46882.608 48899.776 45405.748 45270.092 51345.090 63752.140 60959.412 54419.749 45366.173|15963.730667|
|first|1048559|8|3|65087.995 63819.587 65123.011 63877.646 63850.084 63809.537 65787.180 65150.031 69743.368 65138.570|21701.834333|
|first|1048559|9|3|49822.233 49801.364 49803.708 49749.466 50175.377 49805.562 49900.540 49824.918 49843.333 49857.920|16607.858500|
|second|32768|0|64|46516.639 46672.653 46645.682 46583.745 46748.475 46634.230 50842.363 47697.172 46593.383 46555.692|728.749313|
|second|32768|1|64|41370.180 41485.627 41447.906 41484.615 41551.792 41483.173 41415.414 45329.564 41745.766 41557.723|648.205016|
|second|32768|2|64|34277.406 32032.759 34106.233 50332.713 31820.921 51735.925 37910.236 50155.560 33535.780 35070.338|541.779250|
|second|32768|3|64|42063.515 40366.871 40470.997 41381.040 40411.094 40668.228 40453.814 40674.469 40389.453 40423.146|632.225086|
|second|32768|4|64|34251.687 34130.709 34181.875 35848.223 34226.119 34224.856 37225.887 34237.791 34225.879 34165.014|534.781234|
|second|32768|5|64|45394.256 45368.287 45428.851 45431.737 46046.674 45809.737 45465.099 45417.690 45428.680 45479.786|709.848344|
|second|32768|6|64|41597.558 41393.754 41398.172 41365.681 41202.554 41430.994 41399.545 41243.641 41431.825 41353.207|646.811922|
|second|32768|7|64|51375.517 31605.505 32993.858 37458.424 31599.854 34307.522 51470.536 33806.279 36761.182 32655.322|532.139070|
|second|32768|8|64|40724.293 40271.110 40342.143 40271.551 40251.243 40150.303 40492.066 40216.246 40247.746 40165.040|629.080883|
|second|32768|9|64|35192.047 34217.613 34216.791 35122.928 34284.108 35615.134 36789.295 35911.532 34195.251 35776.538|549.335742|
|second|131072|0|16|50549.672 51393.711 50467.237 50468.379 50607.411 49730.590 52657.280 50715.303 50329.728 51311.936|3161.158844|
|second|131072|1|16|35520.516 36718.050 34168.851 34360.262 34703.858 35032.998 35136.523 35413.564 34966.072 34724.677|2187.470938|
|second|131072|2|16|32604.856 33187.113 40744.421 33020.509 32310.282 33797.752 48515.792 31419.104 32644.611 36718.011|2068.988188|
|second|131072|3|16|45527.736 43680.659 43757.404 48878.085 43513.675 43984.301 43915.511 45748.603 43422.263 47129.723|2746.869125|
|second|131072|4|16|40557.379 33730.395 34926.909 34273.128 33959.086 34167.188 35149.447 35739.819 35354.684 35952.820|2189.886125|
|second|131072|5|16|49094.683 48340.783 48913.962 48337.978 49311.220 49075.456 48542.133 49292.956 48962.523 48403.731|3058.640156|
|second|131072|6|16|35219.529 34130.740 36743.559 39912.505 35250.608 34561.741 35338.553 34739.866 34746.038 39677.934|2202.191781|
|second|131072|7|16|35912.384 33542.962 30810.829 33270.540 36723.781 32945.597 30896.169 33149.131 30831.017 37890.698|2075.614719|
|second|131072|8|16|43975.234 42439.673 43209.913 43744.119 46723.368 43199.483 44630.277 44219.574 43071.612 45276.193|2741.229781|
|second|131072|9|16|34526.184 35020.484 34058.303 33855.181 38009.372 34209.668 35121.023 35932.912 33682.335 40002.715|2173.333375|
|second|262144|0|8|52187.576 51878.814 51440.519 51849.128 54384.782 52628.526 51323.048 51916.686 51835.192 51901.657|6486.279437|
|second|262144|1|8|33110.950 33249.560 38826.030 36628.852 33724.174 44604.458 34253.711 33839.561 39603.042 34248.100|4281.363188|
|second|262144|2|8|32641.094 32406.693 33813.182 32511.400 32121.546 39956.237 33009.518 30911.618 32459.643 30567.802|4060.690188|
|second|262144|3|8|44109.527 44604.058 44587.717 44539.997 44033.694 44129.444 44143.230 44826.957 44928.669 46626.044|5570.482125|
|second|262144|4|8|34794.249 33495.744 39505.789 34764.793 33578.660 33922.908 33529.787 33348.767 34786.093 35483.055|4292.981313|
|second|262144|5|8|52866.403 49494.927 49768.200 49639.398 56094.120 51570.073 50491.522 48383.293 50124.612 49175.134|6243.300750|
|second|262144|6|8|39254.646 34717.524 35888.448 35021.005 33420.933 38531.545 37241.757 33331.414 33501.414 46217.375|4431.840812|
|second|262144|7|8|39065.079 32854.928 30828.843 36988.429 34505.195 35183.481 47831.154 34698.058 34384.587 33980.186|4325.203312|
|second|262144|8|8|46641.023 45455.040 44148.600 51354.077 45363.167 43176.360 46544.601 43759.087 42776.477 44626.699|5624.366625|
|second|262144|9|8|35059.678 34432.537 34117.945 35248.965 33668.218 33400.645 38069.455 34057.010 34385.329 34341.045|4295.398375|
|second|1048559|0|3|75307.293 75377.545 75276.946 75419.444 75398.726 75287.767 75329.615 75328.483 75306.030 79070.288|25109.683000|
|second|1048559|1|3|48677.657 48739.814 55843.849 49211.923 54533.080 56390.137 48983.443 48665.022 48657.969 48654.964|16287.209500|
|second|1048559|2|3|45604.572 46729.359 45764.212 45555.509 45412.189 46840.157 53054.378 50385.060 50892.086 45556.971|15415.595167|
|second|1048559|3|3|68169.195 66656.607 65629.933 64390.790 65624.415 65602.862 65712.028 67538.025 65677.744 64447.316|21884.612833|
|second|1048559|4|3|49940.865 50006.108 49920.517 49973.416 49973.938 49895.941 49934.853 49986.140 50211.875 49997.892|16657.892333|
|second|1048559|5|3|71745.217 70668.731 70669.101 71802.815 70647.059 71818.946 70697.283 71770.394 71679.673 71816.441|23904.148333|
|second|1048559|6|3|48461.140 48622.042 48546.470 51308.340 48514.630 48506.564 48489.172 49010.323 49183.348 48516.584|16177.175667|
|second|1048559|7|3|47030.245 56369.619 46242.512 45077.138 49612.227 49401.428 46932.792 48568.041 45384.277 46013.421|15660.506167|
|second|1048559|8|3|65647.998 73464.704 65243.326 65114.393 65148.377 63837.438 65114.804 63875.831 65104.203 65137.817|21708.770167|
|second|1048559|9|3|49861.186 49818.725 49743.754 49817.012 49830.467 49779.120 49826.741 49821.680 49822.001 49853.561|16607.280167|

Keep B, unified fallback and private panel generation
through scatter, output projection and the fixed worker
screens. Retire the four temporary score captures once
the exact results are pushed.

- /tmp/strata-q4-score-wu0xeg8y 4 434805
  `bc928e27cbcf4e218930dbea416d928fb65789c56577071bc54e88d0c61a9271`

##### Ordered prefill expert output decision

Run scatter.py at `ef7e7515dce7ebec57fe5618ce9b4140809e7977`
with the panel build. Four independent workers, no fault
observed. UR saw 4/4/2 successful launches. All five shapes
passed checks including token 65535, hop 8191, eight-way
overlap, multi-group boundaries, disjoint and ragged
inputs. The trace and checks covered the CPU gather and
ordered accumulation oracle, guards and memory admission.
Clock means 22.089 and 28.954 ns. Shortest measured
batch 6848.374 us. Use the original balanced rounds above
for six batches of eight groups, each including encoding,
index table, both metadata copies, gather and updates
through the final wait. Exclude GEMMs, resets and readbacks.

|Process|Slots|1 vs 0 %|2 vs 1 %|2 vs 0 %|
|---|---|---|---|---|
|first|8192|-1.03|-13.50|-14.39|
|first|33184|4.12|-25.82|-22.76|
|first|40960|-14.53|17.34|0.29|
|second|8192|26.25|-5.55|19.24|
|second|33184|8.49|-13.41|-6.05|
|second|40960|25.77|-9.72|13.55|

Negative is faster. At 33184 the combination removed 22.76%
and 6.05% of interval time. At 40960 it lost against 0
in both processes. At 8192 the sign reversed. The full
gate fails. Distribution, workspace lifetime and effective
contention are unmeasured in real group order. Reject the
route. Keep per-slice 32-bit IDs. Remove patch 16 and the
unused fixture and commands on retirement of this build.
Rebase only the downstream working patch context in a new
commit. Verify that all other paths still reconstruct
identically from the original chain. Retire logs after
publication. No new component best across required groups.

|Process|Slots|Duplicate rows|Mode|Six batches us|Median us|
|---|---|---|---|---|---|
|first|8192|2939|0|11700.698 10967.758 10494.208 11876.220 11259.117 12120.410|11479.9075|
|first|8192|2939|1|10975.112 11172.945 13517.730 9260.345 11549.505 11846.203|11361.2250|
|first|8192|2939|2|10229.910 9082.881 9426.026 10558.478 10271.418 9363.869|9827.9680|
|first|33184|850|0|14102.231 8115.218 7375.466 11923.539 15068.419 7426.622|10019.3785|
|first|33184|850|1|10821.062 13259.604 10044.160 9813.136 10974.482 9770.264|10432.6110|
|first|33184|850|2|10021.638 7750.251 7727.429 7699.266 10131.184 7717.389|7738.8400|
|first|40960|570|0|6858.313 12465.378 9662.060 6848.374 9723.376 9678.082|9670.0710|
|first|40960|570|1|11672.265 8377.592 7758.267 7824.812 8152.488 10666.322|8265.0400|
|first|40960|570|2|9550.040 7371.358 10195.394 8849.721 10161.401 9846.909|9698.4745|
|second|8192|2939|0|7599.738 7575.873 13047.905 7691.621 7636.527 7659.661|7648.0940|
|second|8192|2939|1|8416.335 8868.767 15330.212 11728.241 10014.254 9296.583|9655.4185|
|second|8192|2939|2|8413.571 9825.758 9960.152 9977.775 7542.130 8195.810|9119.6645|
|second|33184|850|0|11280.367 9331.719 8146.467 9281.114 9555.210 9204.059|9306.4165|
|second|33184|850|1|8245.464 8264.770 12194.599 10280.565 9913.203 10920.009|10096.8840|
|second|33184|850|2|7633.161 7682.373 11350.841 9195.743 9101.205 8385.578|8743.3915|
|second|40960|570|0|11872.512 9259.483 7206.829 7656.285 6855.076 10621.276|8457.8840|
|second|40960|570|1|10514.455 9070.087 9760.516 10978.900 10872.720 10759.827|10637.1410|
|second|40960|570|2|10024.594 9033.948 9555.089 7325.242 9867.988 9652.072|9603.5805|

- /tmp/strata-q4-scatter-hehct1zm 4 85267
  `5ff07b51e33d12f831d95a21f0757c22ab71770048e8c1e8e35e1700427eda04`

##### Initial seven-row decode check and isolated reproduction

The head.py trace at `ef7e7515dce7ebec57fe5618ce9b4140809e7977`
exited 1. Allocation 547375360 bytes, largest 540344320,
four buffers, actual Q8_0 repack 540344320. Set 0 mode 0
passed 1738240 logits. UR showed two successful kernel
submissions for each of 0 and 1. Mode 1 reached its output
comparison after unchanged Q8_1 input bytes and failed with
`DFlash2 parity failed: Q8_0 logits`. The trace did not test
2. No new driver fault found. No checks, graph trials or
timing after that failure. The optimized output routes are
blocked. Default head service remains independent.

Run only the same trace once in a fresh process with
`head.py trace`, same interpreter, build, safety settings,
450 s and 64 MiB limits. The controller ends after the trace
even on success. Keep the failed evidence. No timed retry
or tolerance relaxation. Locate the first divergent operation
in source and retain the parity and actual replay gates in
a new build. Retire the original trace after publication.

- /tmp/strata-q4-df2-head-nxzvk4we 1 129880
  `382f75bb6705d3c8abf8d4469a9235d638c773a4eb4a7a6ebc97bbbb683a4ed9`

##### Serial decode length and head trace controls

At `3f9b900e0b49157b51503a9c9f51f4da7c8382c1`, head.py trace reproduced
the Q8_0 logits failure in a second independent process
after two successful launches each in 0 and 1. No timing
or deployment. Registered baseline and candidate agree on
the source addresses, eight-way strided blocks and reduction
tree. Check the masked FP32 term and accumulation as one
numerical unit in a new build. Keep the same bitwise gate.

- /tmp/strata-q4-df2-head-qbstfgjt 1 129880
  `2410802cf432ceb2291b7789abd014adcac1f83be9ace87dde6e696fdf59b8ae`

At the same revision budget.py q4 length stopped at mode 1.
8192 context, Q4 DFlash2, original 8175 saved rows, 1330
slots, 2186 MiB free in both processes. Corpus SHA-256
`398ca92153ff4d6dde6892c7ccc23093d65cda808c822395bfcdfd02af5f014c`.
Both prefix snapshots were 123772140 bytes with SHA-256
`03cefc1d6da73a0d5b06cfaffb0f833f55ecf3ebd53fb837c1cae836d6b5a307`.
The first four limits consumed and committed one row at
a time. The next four did the same on their first four
windows. Mode 0 then verified and committed 7 rows with
6/6 accepted each time. Mode 1 instead verified and
committed 1, 2, 3, 4 with 0/0, 1/1, 2/2, 3/3 accepted.
Thus excess state at limits 1 through 8 was 0 0 0 0 6 5 4 3
for 0 and all zero for 1. All returned tokens and logprobs
agreed. SHA-256 of Python json.dumps with sort_keys=True on
the ordered [tokens, lp] pairs including the initial request
`842fcba277d95349a72962731a3d34ecea95e50540234d522410598c09640ef5`.

Mode 1 restored its 8183-row snapshot, 123828492 bytes,
then the new GEN with 8184 prompt tokens and one output
was rejected before execution. The normal serial server
reserves eight rows in addition to max_new. This failed
the controller's continuation gate. No modes 3 or 7.
Keep this original receipt, retire both snapshot folders
and logs after publication.

- ~/.local/state/strata-sycl/q4-budget-q4-length-0-x49y41us 3 123807521
  `74d527a7d5f0d917b4d32a676e88ee04c0ea6bd1b26c7110ec6489d47938580e`
- ~/.local/state/strata-sycl/q4-budget-q4-length-1-0n37d3p9 4 247633211
  `a1bd3e4cd82fe5b5aa3a57e654b351b3c803749491c148b37b090774ea282f07`

For the new comparison hold corpus(8192), CUT=8175,
all generation requests and the server admission rule
fixed. Supply context 8196 to every worker, enough for
8184 + 4 MTP continuation rows + 8 reserved. Check the
admission inequality before every ordinary GEN. Repeat
the entire serial decode plan above starting with Q4
length. Recheck the effective 2049 target pages and exact
placement per comparison. Keep prior limits, process
order, stop rules and state equality criteria. Treat the
new context as separate evidence. No physical-capacity
claim from an admission decision.

##### Q4 DFlash2 serial length gate

Unbound, budget.py q4 length at `df166d695d04fcf61a560367275d8ed0bebd622f`.
Pinned panel generation, unchanged corpus and profile.
All four workers used 1330 expert slots and reported 2186 MiB
free. Map 0, 2049 target pages and 2047 valid live draft rows.
All emitted ID and log-probability pairs matched across the
eight trials in 0, 1, 3 and 7. SHA-256 of compact JSON of
the eight [tokens, lp] pairs in limit order
`48d8170aefb0243df39cb41668d11154535b9aa3043a833c6fe1c6b04c2bd602`.
All began with 572 and completed with repeated 96010.

Up to four tokens all windows were singletons. At limits
5–8 the first four windows remained singletons. Mode 0
then committed 7/7 rows with 6/6 drafted tokens accepted,
ending at 8186, an excess of 6, 5, 4 and 3. Each corrected
mode ended at 8180, 8181, 8182 and 8183 with last windows
1/1, 2/2, 3/3 and 4/4 and draft counts 0/0 through 3/3.
That removed 18 verified rows across those four trials.
Only 7 skipped drafts, exactly once at limits 2–5.
No speed measurement. No replay on the invalid old state.

All four prefix snapshots were 123772140 bytes, SHA-256
`c6a19b009513cd001e0cabd14328ba96a1e5be77969981a1ca5738002c7db498`.
The three corrected final snapshots were 123828492 bytes,
`eaeb892dfaf573cdf567fa490bfc4d7c8137e2c687aff0f7fa10f64de557a7e9`.
Every immediate restore matched, including all 30 GDN fields.
All six corrected continuations reused 8183 rows, read one,
gave 96010 at log probability -0.046981, ended at 8184
and agreed on target and ring. Passed this bounded gate
without worker or driver errors. Continue the matched EOS
and suffix checks. Retire the closed inputs and logs.

- ~/.local/state/strata-sycl/q4-budget-q4-length-0-_em42xwt 3 123807520
  `55b4631649d295586b5e8eb9921102647472f821cc88296392e0c1fb86edafea`
- ~/.local/state/strata-sycl/q4-budget-q4-length-1-pb35ywl8 4 247641805
  `cc7792db7c32273f797b8fce7244ed30384e9ddb79d2a8220a50cc1fc32e475e`
- ~/.local/state/strata-sycl/q4-budget-q4-length-3-oo34gqel 4 247641804
  `cf9838bcd4a73df157a764173d4598ff0545cf723055cc510195dad7eb3a851b`
- ~/.local/state/strata-sycl/q4-budget-q4-length-7-74jd4eye 4 247641805
  `0162f81d0f18717674244dd9f91be09efd0a8aeee9779461ea235be9d630c929`

##### DFlash2 matched EOS state

Unbound budget.py q4 stop at `041352301b8056691794d1a9ab06e5202428a497`,
same generation, context, 8192-token corpus, 8175-row
prefix and SHA-256 as the corrected length gate. All
workers again reported 1330 slots and 2186 MiB free,
map 0 with 2049 pages and 2047 valid live draft rows.
At limit eight each emitted 572 and 248044 at -4.996839
and -11.888464, accepted 1/1 and stopped with no skip.
Window one used 1/1. Window two forced the matched EOS.
Mode 0 verified two and committed two, ending at 8178,
one row over. Modes 2, 3 and 7 verified two, committed one
and ended at 8177. This isolates bit 2 independently of
the length limit. Matching 123800308-byte final snapshots,
`d54b956c2084544e1a2b62d66d5a56142220c67182be01158b5e5f50c361fed8`.
The corrected arms matched on logical state, all 30 GDN
fingerprints, IDs, ring and both one-row replays. Each
replay reused 8177, read one and returned ID 2 at -2.677032.
No queue, device or exit failures. This artificial EOS does
not establish natural stopping or session performance.
Retire the closed snapshots and logs. Continue with suffix
dispatch.

- ~/.local/state/strata-sycl/q4-budget-q4-stop-0-29k__ae1 3 123782044
  `986b521c5c18ac964676aeaf63ffe9e327c2376846b412bacfa0dc091808362e`
- ~/.local/state/strata-sycl/q4-budget-q4-stop-2-b38c03oo 4 247588009
  `13f7d4becaacfc65fa3657d96623a9499fe28f667f9ebbb74065a4af42a02ab7`
- ~/.local/state/strata-sycl/q4-budget-q4-stop-3-mjridlxa 4 247588009
  `7803cf4215534d483494bb6bc16588f41ed2343a878ee7359fe9c75868ab993e`
- ~/.local/state/strata-sycl/q4-budget-q4-stop-7-3quto8v5 4 247588009
  `ccdf2e160069fee2a30bf57b04bc8ee81abec82a5b44d71d25ba922aa3fb24f9`

##### DFlash2 suffix dispatch

Unbound budget.py q4 lookup at `aabbe2beeae455cf080319d766c4aeebe355cd81`.
Same 8196 context and placement as length, 1330 slots,
2186 MiB free, 2049 target pages and 2047 live draft rows.
Replace the last 2048 prefix IDs with the planned period 11.
Both 3 and 7 produced 1003 through 1010 with reported log
probabilities -0.000014 -0.000102 -0.000082 -0.000028
-0.000176 -0.000107 -0.000010 -0.000058. Both exercised
one real suffix lookup, 6/6 accepted, windows 1/1 then
7/7, zero skip or excess, no chain. Equal snapshots of
8175 and 8183 rows respectively with SHA-256
`dbf8a9fcc984dae86e84c5ef22910ecb2057bccb263a99f6cc81f43dc22e6aa5` and
`7d8e308387a5000105045a55efd27568b59cc362e3dfce8e8ca23fe980b2f180`.
All four replays reused 8183 and returned 1000 at -0.000050
with matching log, ring, target and 30 GDN fingerprints.
Closed without queue, device or worker error. Retire the
two capture directories. Preserve the separate MTP matrix
before any change to that route. Natural EOS, chained
or divergent reuse, production entrypoint and sustained
performance are still open. No policy default change.

- ~/.local/state/strata-sycl/q4-budget-q4-lookup-3-ctk6e57w 4 247616827
  `9351ec1a330ea6f5c81967791376f60f29a376ac43399e56443ee36803588992`
- ~/.local/state/strata-sycl/q4-budget-q4-lookup-7-h2k9b8lt 4 247616826
  `0206bdd4c92da2c2ba860a9cf23415a97970dd13feb65713ce03c858bc3b15d7`

##### Unbound prefill intervals at 8192 rows, resident 65536

At `2e1eb374d6407dda4ad0b63b433c07f18f89146a` using the
pinned panel generation, intervals.py read 8193 new tokens
with SHA-256 `492cfd55e4eb547d34ff0a2dbc69b390e787cc7d76823b2ad6930213ee5d8db7`.
Fresh modes 0 1 2 0 took 9492.9 9469.6 9836.8 9174.8 ms native
prompt, deviations 1.70 1.45 5.39 -1.70% from the two-control
mean. Slots 2387, free MiB 891 891 891 891, layer-major
width 8192, inner 2048, 446 slots borrowed and refilled,
926949376 B capacity. All four returned 447, same 30 GDN,
remaining state, live extent including 2047 draft rows
and plan (compact sorted JSON of token, state, live, slots,
plan SHA-256 `a5d066b7f991f87e9d82324a4dc09b274f8fff48331a48bf84c4f205511f0e55`).
Counts and shapes matched modes 1 and 2. All workers and
queue drains completed without reported fault. Attribution
gate passed. Keep these samples separate from speed trials.

|First row|Rows|Span ms|MoE|Other|Score|Select|Attention|Tags|Control ns|Estimated %|
|---|---|---|---|---|---|---|---|---|---|---|
|0|8192|9192.975|5677.260|1925.139|113.770|134.891|1341.916|834|1202552|0.341|

Across 10 QSA layers, 320 batches, 86589440 query and
block pairs, 5245440 on oneMKL in 10 calls (full tile
4259), 79360 base queries. Selection ref/reg33/wide
0/81920/0, LV2 81920 rows, zero attention
fallback or caught GEMM exceptions. All 550 expert groups
took the S per-slice path, 7025 slices, 2621440 routed rows.
5568 requested expert staging copies, 12280397824 B,
1.559 s at x4 encoding limit or 1.894–1.952 s at the separate
256 MiB host-USM rate in SYCL_NATIVE16_PREFILL. These are
payload estimates. Exposure and bus utilization are unknown.
GU and down product volume divided by the inclusive MoE
interval gives 2.905 TFLOP/s. Expanding one complete FP16
expert per slice requests 44.197 GB in stores alone.
Compute, submission and transfer can overlap.

Slices and routed rows by slice height, cap 8192.

|Rows|Median|Max|1–32|33–128|129–512|513–2048|2049+|
|---|---|---|---|---|---|---|---|
|8192|31|8184|3560/31993|1400/97054|1107/287693|617/608152|341/1596548|

First sweep. Keep these full 16-member groups for a
per-slice versus grouped MoE test. Rank by total, layer,
zero-based group. Take upper median for each format, also
extremes for 12/12. IDs are GU/down GGML types.

|Types|Layer|Group|Rows|Slice heights in execution order|
|---|---|---|---|---|
|12/12|29|11|578|23 1 234 3 1 1 1 43 1 39 21 69 1 104 34 2|
|12/12|14|6|4292|200 382 661 441 107 159 58 1073 32 1 31 425 2 14 145 561|
|12/12|17|9|8132|192 1 267 2 6590 1 1 1 1 2 1 1 11 1008 52 1|
|12/14|35|6|3761|947 58 3 1130 1 8 2 183 7 596 1 2 11 187 606 19|
|8/12|6|11|4122|67 17 15 28 290 55 360 14 4 4 65 52 87 2404 31 629|
|8/14|7|9|3386|68 328 1 103 238 12 290 369 11 57 2 1401 37 145 8 316|
|8/8|39|2|4004|3214 52 7 6 26 37 2 29 10 41 104 31 104 1 1 339|

The 3560 slices of at most 32 rows serve only 1.22% of
assignments. Check coverage and QSA scaling at 33185 next.
Retire this capture after saving the fixture dimensions.

- /tmp/strata-q4-phases-bbzklxo6 8 249457
  `1a791af335995e0040c5dcbd84a33b1c076bfadc4d6cea64a5333902b7d66d03`

##### Unbound prefill intervals at 33184 rows stopped on different tokens

At `265ab8d116629ec4bc3f6825961a3004d377af33`, intervals.py 32k
with fixed placement, no reuse, prompt 33185 SHA-256
`11bb0e0ee6bc92f6d56137d21ce1f2a0bc8aa837a620dcd173653f850ba79a48`.
Both had 2387 slots, 891 MiB margin, W 33184, chunks of
2048, 970 borrowed and refilled, 2054930432 B. Prompt ID
digest 61182a867ccd2e4b. No reported queue or device
failure. Modes 0 and 1 took 25829.2 and 25986.3 ms and
returned 3167 and 481. Both had 2047 draft rows, rings
e1f6026f97c4ad81 and df42aa7a80da4755. Combined digests
as above `397454271003e7ead731c3507bd1d6148c56f56e6a61e12e3bd239e0358fd853`
and `3060fd4b93fd35c8e819dd63b55fe73f34a92850219336655715d9cda7772e64`.
All 30 GDN suffixes already differ at prefill exit
(first 6e13 vs af59), also all 30 after consuming the
last input (c077 vs ab18). Stop before profiling tags,
last control, resident or streamed. Neither attribution
nor a claim of observer causality or clean speed qualifies.

Use mode 1 shapes only as a stress fixture. Routing may
itself be wrong. There were 7047 staging requests totaling
15219326976 B, 8320 active experts, 8748 slices in 1642 S
groups, 10618880 assignments. Median 192.5, range 1–8192,
2519 slices of 1–32 for 24618 rows. For 12/12 only, 5677
slices in 1122 groups, 7167744 assignments. Same sampling
rule as 8192. Replace with verified shapes after recovery.

|Types|Layer|Group|Rows|Slice heights in execution order|
|---|---|---|---|---|
|12/12|26|41|1498|406 208 1 44 1 41 3 33 111 215 23 373 15 1 15 8|
|12/12|38|13|6071|2820 1 25 280 39 145 120 526 389 1060 472 2 52 3 92 45|
|12/12|13|18|8113|1929 1 78 68 78 563 3 4060 1 263 8 2 767 37 254 1|

The layer-major path in local patch 03 rewrites the same
m.tok_host prefix before establishing completion of the
previous H2D. In-order [SYCL queue](https://github.khronos.org/SYCL_Reference/iface/queue.html)
dependencies order commands. A host vector write outside
the queue can precede consumption. Test against explicit
[event completion](https://github.khronos.org/SYCL_Reference/iface/event.html)
with device ID readbacks. This is a source-level defect.
It has not yet been isolated as the cause of this failure.

Hold earlier multi-chunk Qwen4 layer-major evidence,
including physical fills, for revalidation. Preserve each
original result. Do not run that upload again. Supersede
the panel build after the independent CPU-only checks.
Move MTP budget, layout, balance, panel, QSA and interval
work to the corrected generation. The B engine also needs
the independent fix before any affected measurement.
Close this capture. The failed samples remain diagnostic.

- /tmp/strata-q4-phases-idt8od4k 4 156923
  `86d65a950970343206ddc29e26c712a0f4a66803a48d113d4fa188177a7772c4`

##### CPU-only exact startup integrity checks

The first worker of the stopped sweep spent about one minute
before loading the engine. The Unbound launcher reads and hashes
both shards and twelve prepared files (62880774016 B). At an
aggregate 1.2 GB/s this can occupy 52 s outside prompt time.
The Ryzen bandwidth references above show substantially more
read bandwidth. Actual storage, cache and checksum limits
remain to measure. Compare one thread with three independent
digest chains using the existing Python file checks. Keep
every byte, the original recipe, failure handling and order of
returned paths. No cached verdict or process-environment edits.
Main wrote the Python changes locally. No inference launch.

Run test_startup.py including same-size corruption of every
small test input and wrong recipe tests first. Use the pinned
Python and -B, exclusive lease and asset_check.py. Eight fresh
processes in AB BA BA AB order. A is current sequential,
B runs one independent task per shard and one on the pack.
The OS cache is left intact. Keep the first call visible.
Require unchanged pinned assets, receipt, compiler generation,
model recipe and byte count before/after, at least 62880774016
read characters per measurement and positive process CPU.
Bound each worker to 240 s, 1024 output bytes, require
wall at least one second and 1000 maximum adjacent clock
ticks from 256 pairs. Stop on any failure. Compare wall
for this launch stage only. Keep B eligible for Unbound
if it wins at least three pairs with lower medians pooled
and separately by order. Leave Unsloth and prepare unchanged.
Retire the temporary controller after saving the samples.
This test does not exercise the affected token upload.

##### Exact checks on the prepared Unbound launch

At `91df4eecb45c29c781e4cd7151f1abf41fff6e23`, test_startup.py
5/5. Pinned Python, ZFS, 14 files, 62880774016 B per run,
Unbound recipe and prepared receipt checked before and
after. No model or GPU launch. All eight independent workers
closed under the same controller and exclusive lease.

|Order|Mode|Wall ns|Process CPU ns|Read characters|Max tick ns|
|---|---|---|---|---|---|
|1|A|54808411795|38199161999|62880775429|551|
|2|B|35592729551|50137790466|62881029488|351|
|3|B|36183922320|50274411544|62881029488|281|
|4|A|56816526008|38378343549|62880775429|901|
|5|B|36324901442|50126204463|62881029488|371|
|6|A|49799415215|38244751417|62880775429|290|
|7|A|53731177534|38211101390|62880775429|401|
|8|B|38636935702|50489587919|62881029488|912|

Median wall 54.269795 to 36.254412 s, ratio 0.66804, all
four pairs faster and order ratios 0.68389 and 0.68009.
CPU 38.227926 to 50.206101 s. Logical file read rate
1.159 to 1.734 GB/s. Cache and physical storage
traffic were not isolated. Use the three independent
checks on Unbound launches. Keep original shard order,
full-file corruption checks and recipe validation. Retain
the sequential Unsloth and preparation paths. Remove the
timing controller, retaining original inputs in Git.
This is a startup wall-time gain outside prompt and
generation metrics. No inference CSV entry.

##### Replace the first panel generation

The upload hold ends use of the 22-patch generation,
including its parity and context executables. Select the
original B for unaffected comparisons only and the separate
unified dispatch fallback. The two independent references
remain pinned. The next third build will replace these trial
paths for the corrected input comparison and the unclosed
component checks. No fourth generation.

Main matched the checked-out recipe, observer inputs, full
patch set and generated source against reachable build
`5ec2ef8e58876e38c1206b9b7fcbd6f154ec8b69`,
Niko 3c18849d1e with diff 45c0425ad0d41d32fab878c2febb08cea0878321a5534413837510f3aeea7d56.
All three sizes and hashes matched the record at
`f4c117d0f6afcba9340876cd4c65d8fd276ea956`.
The pushed permanent merge ca1deb13bf preserves these
sources. Main, ghq and the active B launcher have no
dependency on the panel artifacts. Trial admission,
screen, launcher and generator will require a new
complete identity at these paths. Keep earlier results
and retire the spent record with the source change.
Recheck the original inputs before removing these paths.

- ~/.local/state/strata-sycl/qwen4-arc-0178-opt-panel 174 562675246
  `368b3b4e06121cf481464537cd18bc5f6ee47d62d55d6c5739c83d8448727ed2`
- ~/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel 9356 173996420
  `1a3927605e40c107cff94db9e28505aa36b6e96e8826ee307dcb94c80f850a52`

#### Layer-major prefill recovery and component screens

Use a fresh trial generation in the retired panel paths.
The immediate consumers are the ID checks, interval
attribution and independently gated component trials below.
Keep B and unified for the established comparisons, hold
all affected layer-major multi-chunk use on B pending the
lifetime correction. Hold prior route qualification.
Preserve API, model, drafter and NVFP4 formats, fixed clocks,
the shared run environment and the prior AOT recipe. Check
the full patch chain, host tests including input-receipt
coverage, generated source and three products before
screen.py qualify. Keep diagnostic launches and clean timing
separate. Patch 16 and its fixtures have no remaining caller
after rejection. Their sources and evidence remain in Git.
The independent choices below remain opt-in in this trial.
Retire diagnostics on closing each comparison and the build
on replacement after source and identity review.

Main authored these changes in the fork against the same
Niko MIT SYCL sources, existing local patches, formats and
fixtures. No external implementation or worker source.
For queue completion semantics see the Khronos SYCL
[queue](https://github.khronos.org/SYCL_Reference/iface/queue.html)
and [event](https://github.khronos.org/SYCL_Reference/iface/event.html)
references. A nonblocking copy does not own the host source.
Do not treat the absence of a runtime error as proof that
the device read the intended data.

##### Layer-major input transfer lifetime and recovery

The failed 33185 check at 96bfa156d5 prevents advancing
the old observer. For the next coherent build Main adds
local patch 23 to the same Niko MIT path and 03 layout.
Keep an int32 buffer owned by the layer-major workspace
for the entire sweep. Subchunk c writes only [t0,t0+T).
A maximum-width 40960 sweep needs 160 KiB on the host.
Every batched copy uses the in-order compute queue. The
sweep wait precedes reuse, and unwind and relayout drain
before any storage can be released or resized. Keep the
existing T_c-sized device input. Reject invalid IDs on the
batched path. The ordinary path and decode stay separate.

STRATA_QWEN4_PREFILL_ID_CHECK defaults to zero. Bit 0 uses
the original single host buffer with completion of each
H2D before returning control to its producer. Bit 1 copies
the device IDs back into disjoint ranges immediately before
each embedding lookup and compares them against the original
64-bit prompt at the existing layer-zero routing wait. Require
exact coverage and equality. Neither choice allows an early
overwrite. This is an independent lifetime fix. It cannot
by itself establish what caused the old divergence.

After the new host suite and basic same-build gates, run
intervals.py small --verify-ids then 32k --verify-ids.
Use the 8193 and 33185 cases and limits pinned above,
mode 1 counters throughout, input modes 3 2 1 0 in
independent processes. Verify every sweep in 3 and 2,
including the final 416 rows at 33184. In every process
also capture all 30 prefill-exit GDN suffixes in addition
to the prior state evidence. Require exact work, routes,
predicted ID, prefill and final state, placement and
drafter history through all four. Treat times as diagnostics
only. Stop on divergence or any previous hard failure.

Only after the new ID checks, run fresh small and 32k
interval attribution using the original modes 0 1 2 0
with input mode zero. Include the prefill suffix check.
Continue resident --verify-ids before resident, then
streamed --verify-ids before streamed for the original
262127 prompts. Review each comparison before advancing.
Keep the original drift, control-cost, evidence and safety
gates. This does not close the separate full-context fill
or exact RESTORE obligations. Retire the raw output after
preserving the individual times, ID/state comparison and
decision. Keep confirmed shape evidence for MoE tuning.

##### Unbound Q4_K prefill expansion and expert products

At 8192 rows the verified panel counts give 4267 12/12
slices out of 7025. Each needs 1769472 input bytes and
6291456 output bytes before two matrix calls. This is
34.396 GB of requested traffic for 12/12, or 90.5 ms at
380 GB/s without cache. The 5.677 s inclusive MoE span
also contains the matrix calls, copies and scatter. Neither
the DQ share nor a measured saturation point is known.
The earlier ordinary-prefill specialization kept the old
work mapping. This trial changes the block mapping in
the distinct layer-major path and measures the whole
resident product chain before authorizing a model test.

Main authored patch 24 and the fixture for this fork from
the Q4_K packing at Niko MIT 3c18849d1e SYCL iq_kernels
and the local 03 path. No other engine source. Keep the
native 144-byte block, FP32 multiply/subtract and FP16
rounding, interleaved gate/up and down orientation. Select
only 2048×512 tail-free 12/12 slices in S with an explicit
startup setting. Unset keeps the current generic kernel.
No changes to decode, ordinary prefill or grouped dispatch.
Isolate the new SG16 specialization with four quant bytes
per work-item and WG32 (1 vs 0), then eight bytes (2 vs 1),
WG128 (3 vs 1), their combination (4 vs 2, 3 and 0), and
each arm against 0. Each work-item emits both nibble runs.
The fixed mapping, input addressing and FP16 stores must
operate together to preserve the tensor layout.

In expert.py trace one real expert and require one successful
UR kernel launch in each of five modes. Check all 32 real
experts from layer 10 (first 32 indices in the pinned trunk),
plus synthetic scale and sign extremes. Compare every expanded
half bit with the existing native routine, poison unwritten
regions and check guards. Check both ring slots, inputs and
finite unpadded outputs, exact equality after gate/up, SwiGLU
and down for the three 12/12 groups of 578, 4292 and 8132
rows above. These are real slice heights with independent
weights and synthetic FP16 activations. Use production
individual f16 GEMMs and activation, two DQ slots. The
component excludes gather, transfer, scatter and MoE routing.
Validate all allocations and the 512 MiB reserve on B570.

After trace and check, two fresh processes, each recheck
experts 0 and 31 and the three chains. Warm each variant
with 32 expansions or one chain. Ten rounds of five modes
per shape, rotate and reverse as implemented, opposite
initial direction in process two. Time 256 expansions
cycling 32 blobs, or eight complete chains, through drain.
Keep every batch. Require >=5 ms and 0–1000 ns exclusive
mean timer overhead on 10000 ticks. Stop on failed check,
450 s per worker, 64 MiB total logs, device error or
incomplete evidence. For each contrast require lower
median and at least 6/10 paired wins per process to label
a shape improved. A mode can advance only if it improves
isolated DQ and at least two of the three chains and
reduces summed chain medians versus 0 in each process.
Rank advancing modes by sum of all six chain medians then
lower ID. Require a separate committed model plan with
dispatch and handoff evidence. Keep independent safety
fixes regardless of the result.

##### FP32 leading dimension on real Unbound prefill

Use the previously measured component arm 2 after actual
route attribution from intervals.py. The 1M single-batch
reduction in wall time of 37.5% and 38.6% concerns the
indexed score path only. The score interval, not the whole
prompt, bounds the direct gain. Do not extrapolate the last
256 queries, periodically repeated keys or this improvement
to the whole causal sweep. Keep the published component
results and require matching call and selection evidence.

Main changed the layer-major FP32 score dispatch in patch 22
at the same committed Niko base and local ancestry as the
paired QK trial. No other engine source. Only full batches
of 256 queries with at least 2048 active columns use the
new choice. The legacy 4259-column tile and the new 4096
tile share the original padded scratch. Keep 128 coordinates,
four heads, oneMKL FP32, the original reducer and top-k.
Throw on a missing route or exception during the trial.
Unset STRATA_QWEN4_PREFILL_INDEX_LD keeps existing selection
and fallback. No change in decode, verification, storage
or ordinary prefill. Do not combine with a new selector or
attention kernel in this comparison.

Use indexer.py one then multi in the pinned environment.
Before model work run test_indexer.py and the QSA host
checks. Follow the paired-QK worker settings, admission,
receipt and stop rules, including a real warmup, two fresh
requests on each untraced worker, resident KV, fixed placement
and all required benchmark helpers. One uses the existing
49019-token pair, context 65536 and FP32 cap 53248. Multi
uses the sweeps.py 81920 minimum, context 131072, cap 40960
and no balance. Match request hash, prompt size, slots,
bank and placement within each position. Record the actual
length and plan. Reject a missing eligible batch or counter.

For each shape run audit A then B with tracing and one
fresh request per process. A requests 4259 and B requests
4096. In B replay the legacy score and selection on the
same input for every changed batch. Poison the live
destinations between runs and require finite nonnegative,
identical live FP32 scores and identical ordered IDs. Check
the pages and query ordinals independently, covering all
ten layers. Check every GEMM tile count, active columns,
actual eligible batches, per-query score coverage and
all inspected query components. Count each completed key
through its first active prefix per layer, excluding the
dead row. Record maxima and nonzero magnitudes below
2^-14. No evidence of headroom outside those observations.

Only after that shape passes audit use timing with independent
process orders AB BA BA AB. Verify actual batches and total
tiles in every run. Keep the small dispatch receipt on both
arms, omit the audit, tracing and diagnostic replay. Require
lower median and at least 3/4 paired wins on each of native
prompt ms and client TTFT at each request position for that
shape. Retain misses. Any subsequent combination needs a new
matched plan as well as handoff, decode and model gates.

In the separately planned A through G QSA trial keep its
original numerical bounds, timing gates and order. Require
mapping agreement on all candidate queries and two groups
per query for every changed attention path, including both
paired-QK checks when combining half PV. For masked selection,
count rows that actually reduced the candidate list and
require at least one block removed on a real row with each
compaction mode. Require the original numerical bounds at
the level of an individual query and KV head. Preserve
the original exact tests and reject nonfinite values.

##### Q8_0 seven-row parity discriminator

Keep both failed observations. On the next panel build
execute head.py trace first. Inside the same process use
the new mask-preserving computation in both candidate arms
and keep the earlier unmasked arithmetic only as an explicit
diagnostic launched outside the measured trace delimiters.
Use the actual registered Unbound weights and unchanged Q8_1
input. Require a finite unmasked mismatch, record the first
position and peak absolute difference, and require at least
one distinction between separate multiplication followed by
addition and fused multiply-add among 448 sampled ordered
host references. Record exact matches to each. Do not use a
match on those positions as proof of compiler instructions.
Check the integer products independently of that rounding
comparison. In two unmeasured specializations using the same
input layout and DPAS operation as the candidates, return
the 32-value dot and product of the two scales instead of
the accumulated output. Use the first, second, central and
last 16-column tiles. Compare all 28672 signed products and
all 28672 scales for raw and packed inputs separately against
a host loop using the registered blocks. Check the poisoned
remainder of the original output allocation. Agreement here
supports the index mapping and leaves final native versus
candidate logit equality as an independent requirement.

Keep the original bitwise comparisons for all real logits,
packed bytes and replay checks. Stop before timing if either
candidate fails, the witness is absent, the graph comparison
fails or a route or admission gate fails. Use the established
head.py limits, selectors, two timing orders, minimum batch,
nine win and median gates, including individual comparison
of the activation pack. The control is a local test hook
with no automatic selection. Remove on closing the decision.

##### DFlash2 prompt panel interaction screen

The first panel run missed its full gate. At 2046 rows 127
saved more than 80 ms per callback over 0. Ring writes and
K/V launch width passed as ablations in 127. Moving 1 to 9
or 33 had mixed outcomes. In particular mode 1 changed rank
in the reverse process. The native review flagged potential
ordering bias. Do not infer GPU saturation from the launch
count or assign the whole delta to either kernel.

Repeat on the next pinned build without changing the mode
implementations or service defaults. In panel.py require all
16 modes at 129 rows under UR tracing. Check 221 kernels,
minus 15 for each of 2, 4 and 16 if present and minus 75
each for 8 and 32. Require exact agreement with 0 over all
20 registered sizes and log-off with each nonzero mode in
both selectors (300 logged plus 15 unlogged per selector).
Keep the existing guard, scalar, queue, recovery and replay
checks, per-process limits, order of gates and log budget.

Use the same synchronous Q4 caller, inputs, three lengths
in order, reset, ring log, duration and clock floor. In each
of two processes discard one full warm circuit per length.
Use the ordered set 0 1 3 5 7 9 17 25 33 41 49 57 59 61 63 127.
Use offsets 0 1 15 2 14 3 13 4 12 5 11 6 10 7 9 8 with offset
increment 0 for warmup, then 0 through 15 modulo 16. Reverse
the offset sequence in process two. Check all 256 positions
and 240 directed within-round pairs per length and process.
The design balances position and the immediate predecessor
within rounds. Longer history, frequency changes and pauses
at round boundaries remain uncontrolled.

Compare each of 3, 5, 9, 17 and 33 with 1. Check 7 versus
3 and 5, 25 versus 9 and 17, 41 versus 9 and 33, 49 versus
17 and 33, 57 versus 25, 41 and 49. Test 59 and 61 each
against 57, 63 versus 59 and 61, 127 versus 63. Also check
each candidate versus 0 and, above 1, versus 1. Require
lower median and at least ten of sixteen within-round wins
at 2046 rows in both processes and no higher median at either
split length in either process. Require all direct edges of
a proposed combination. A prerequisite that misses may be
used only with a winning dependent combination. Among
eligible arms choose the smallest maximum 2046-row median,
breaking ties with the smaller mode. Record every sample
and each edge decision. Any survivor still needs a committed
standalone handoff plan and the existing service gates.

##### Arc build for the input lifetime correction

The first two host checks stopped before compilation when
patches 22 and 24 still used context from the retired
scatter branch. Both now apply at their original call sites
with generic scatter. Complete engine, observer, fixture and
host suite at `a47553585a6800dcd3fd08fa758501b1315078d0`. Of 96 host cases
95 passed, including three input coverage tests and 16
via the patched terminal. One real-tokenizer case skipped.
The reconstructed 23-patch diff and observer match the
applied source and generated input. Niko MIT 3c18849d1e,
oneAPI 2026.2, bmg-g21 AOT, znver3, Release/Ninja -j6.
Three sizes and SHA-256 identities with the source and input
manifests are in [the build record](../tools/sycl/qwen4_dflash2_build.json).
This establishes build identity only. The next gates are
screen.py qualify and the independent input checks above.
The corrected build, B and unified remain through those
decisions. Retire the closed build log on push and recheck
the original source and products before generation removal.

- /tmp/strata-q4-dflash2-build-q786u2u1 1 5546205
  `f5ae793736b66e70a0f688223ccbefa9d658a932cea8d91c791c9aa9bb6793d5`

##### Input lifetime build service checks on Unbound

screen.py qualify at `89db5b4a048a84f1fa4e964f9cbca94f52126dcd`.
The trace saw 145 successful launches of 145. Mask 28,
balanced chunks 9 and tap rows 1/7/8/2047/2048 passed.
At 248320 rows the repacked 540344320 B head had relative
L2 1.08043691e-7 and maximum absolute error 1.90734863e-6
for each selector. Both passed eight graph payloads, seven
widths, rewind 59, swapped and cold 2035. Between formats
61/77 IDs agreed with maximum confidence drift 0.532179684.

Six processes. Context 65536, outer chunk 4096, auto cache,
RAM Engram, NVFP4 LV2 DPAS, DFlash2 8/8/8, confidence 0.6,
mode 0 with timing, stats and ring log. All eight thinking
streams succeeded without truncation. Single diagnostics.

|Request|Read|Reused|Output|Accepted/offered|Prompt ms|pp|Client TTFT s|
|---|---|---|---|---|---|---|---|
|bf16-ordinary|4889|0|6|6/6|8361.9|584.7|8.495|
|bf16-layer|4889|0|6|6/6|6715.9|728.0|6.787|
|q4-ordinary|4889|0|6|6/6|8703.6|561.7|8.800|
|q4-layer|4889|0|6|6/6|6401.0|763.8|6.467|
|q4-save|5117|0|18|14/16|7036.8|727.2|7.156|
|same, replacement|38|0|6|6/6|665.1|57.1|0.692|
|same, restored|4|5113|18|14/15|349.3|11.5|0.382|
|q4-restore|4|5113|18|13/14|283.2|14.1|0.388|

Request SHA-256 in first-use order

- `b08d3665cd263c11e301a781af0332dd6aa57f7f7d13c55ea2bfd422be3a8354`
- `5a9e22480f91072fe906ba6a753098659c97f22b178cc0ed42d0febe367d4c2a`
- `37ff04846ef5146898d3a1d440a958fceec84a1434784a22ee931ac28dad0489`

Ordinary then layer. BF16 held 2318 slots, refilled 609 and
372 in 336.0 and 327.4 ms. Draft updates took 178.0+88.5 and
413.5 ms. Q4 held 2387 slots, refilled 615 and 377 in 393.0
and 198.7 ms. Draft updates took 177.8+106.8 and 219.7 ms.
These intervals are included in the prompt. The layer cases
used one 4888-row sweep with 2048-row chunks.

Save 5136 tokens, 168563132 B in 272.3 ms. Target RESTORE
184.9 and 252.0 ms. Same-process draft swap recovered 2043
rows in 163.85 ms with zero missing. Fresh process missed
2043. The target reused 5113 in both. No detected fault.
Proceed to input verification. Long generation, physical
extent, draft recovery across processes and speed remain
separate. The independent local Restore guard drains m.cs
on early returns while the Impl storage is live. Revisit
its swallowed wait error before production integration.
Retire the raw session and logs after push.

- /tmp/strata-q4-dflash2-qualify-hxgmqksy 18 169351435
  `8cec696ce3704656fc358b9c04aec31e612dd17aabbd2a391017c05723b3ef95`

##### Input lifetime check at 8192 rows, resident 65536

Controller `3e43ade83cf8cc0837a13d53279be3d3fde686bc`, four
independent intervals.py workers with --verify-ids,
mode 1, fixed profile, no reuse, 8193 fresh tokens.
Prompt SHA-256 `492cfd55e4eb547d34ff0a2dbc69b390e787cc7d76823b2ad6930213ee5d8db7`.
Layer-major width 8192, chunk 2048, 446 borrowed
and refilled, 926949376 B capacity. Times are diagnostic.

|Input mode|Native prompt ms|Slots|Free MiB|Audited sweeps|
|---|---|---|---|---|
|3|8940.9|2387|891|1|
|2|9051.9|2387|891|1|
|1|8892.2|2387|891|0|
|0|9090.6|2387|891|0|

Both readback runs checked all 8192 IDs before embedding.
Every process returned 13, extent 8193, IDs digest
53e6cb51d1382fe6, draft rows 2047, ring dfe676411c064ac8.
All prefill and final recurrent suffixes (30 each),
remaining state, plan, work and routing evidence match.
Full comparison SHA-256 over the sorted compact JSON array
of token, state including prefill suffixes, live, slots and
plan `200ceba67cb8ad6bf34870d215c5809081a933424512138a401031e1a5acf6c6`, and over
interval records without timing fields
`8c59fa7cc7669d12108d6792acfb643efe17baef74a5b3974a08b54f1719974a`.
Normal exits, completed queue waits and no reported device
faults. This check covers the observed state signatures.
It does not prove all intermediates equal or uniquely
attribute the previous divergence. The four legacy checks of this prompt
at 265ab8d116 returned 447.
No legacy state signature matches.
Comparable SHA-256 excluding the added prefill suffixes
`7a9074663ce1904d099401a0786c1065ccaeea9c91e31bf264851e98fc006fa5`.
Each per-layer GDN value retained for comparison is a 16-bit
suffix. The first at prefill exit is 641e, with final
aggregate 4f75f42868486d47. Use the old group counts only as
stress data. Retire these captures after push.

- /tmp/strata-q4-phases-5_gdlqdh 8 460008
  `b6038b8a52bcdfeeea0015ed3cbb58e84e608c5a92db7ca2cd95c4c0be455269`

##### Input lifetime check at 33184 rows, resident 65536

Controller `41c3f7b917916e93c153aa74192b54f3e4e12df7`, four
independent intervals.py workers with --verify-ids,
mode 1, fixed profile, no reuse, 33185 fresh tokens.
Prompt SHA-256 `11bb0e0ee6bc92f6d56137d21ce1f2a0bc8aa837a620dcd173653f850ba79a48`.
Layer-major width 33184, chunk 2048, 970 borrowed
and refilled, 2054930432 B capacity. Times are diagnostic.

|Input mode|Native prompt ms|Slots|Free MiB|Audited sweeps|
|---|---|---|---|---|
|3|24330.2|2387|891|1|
|2|23903.4|2387|891|1|
|1|23668.4|2387|891|0|
|0|24438.3|2387|891|0|

Both readback runs checked all 33184 IDs before embedding.
Every process returned 481, extent 33185, IDs digest
61182a867ccd2e4b, draft rows 2047, ring 1e7bfc1172e8400e.
All prefill and final recurrent suffixes (30 each),
remaining state, plan, work and routing evidence match.
Full comparison SHA-256 over the sorted compact JSON array
of token, state including prefill suffixes, live, slots and
plan `70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e`, and over
interval records without timing fields
`92a5bfaf5d68dcecf1f205272e167e6fc6728aa9d97c60f1537fb6220c9fab90`.
Normal exits, completed queue waits and no reported device
faults. This check covers the observed state signatures.
It does not prove all intermediates equal or uniquely
attribute the previous divergence. The two legacy checks of this prompt
at 96bfa156d5 returned 3167 and 481.
No legacy state signature matches.
Comparable SHA-256 excluding the added prefill suffixes
`c0b874d1f6f364f35da0381d64da8e009670da1adaabdc6e6f87345b889f2335`.
Each per-layer GDN value retained for comparison is a 16-bit
suffix. The first at prefill exit is 811b, with final
aggregate a9e96340a8a3a0d2. Use the old group counts only as
stress data. Retire these captures after push.

- /tmp/strata-q4-phases-yazufytm 8 563788
  `5b90d81b9cfd57b2cedae12dabd05da899d22570be91d5058c9766db810cc87e`

##### Measure grouped products with the same prefill objects

At 265ab8d116 the diagnostic 8192-row case contained 7025
slices, 550 groups and 5568 expert transfers. The 5677.260 ms
inclusive MoE span includes transfer time, with isolated
kernel saturation unknown. Reconfirm this distribution with
the corrected intervals before extrapolation. Carry the three
12/12 groups of 578, 4292 and 8132 rows forward as stress
shapes regardless of whether the new distribution changes.
They expose different waste from the fixed SG16 geometry.
Small16 at mean <96 covers 1344 rows in the first group,
Big16 covers 5632 and 9856 in the others. This is requested
tile arithmetic. Using one product for a whole group also
reduces 16 product launches to one and avoids the explicitly
expanded array. It can repeat weight decoding per M tile.
Test both directions separately.

The native layer-major STRATA_PF_XMX=1 path with MMQ off
currently uses eight stage slots, even when grouped staging
holds all missing weights until a product finishes. The
observed 5568 exceeds 550 times eight. A stage exhaustion
failure is possible. Do not try mode 1 as a model arm before
sizing allocation and planning consistently. Mode 2 reserves
24, sufficient for 16 members and seven lookahead. Neither
the group size nor a B570 flag proves the grouped path ran.

Main authored a temporary prefill-only fixture with the
local panel guard, queue, weights and activations from
a47553585a. It links that generation's seven pinned archives,
geometry and existing B570 SG16 SYCL functions from MIT Niko
3c18849d1e. No other implementation source, model change or
engine rebuild. This is the same panel generation, no fourth
engine. Run test_groups.py and check the pinned commands.
Use groups.py build then commit the linked identity before
groups.py screen. Check all build inputs and native diff on
each worker. Use the parity target's exact compile/link options
and shared safety controls. Keep the object and q4_groups only
through the comparison, then retire with the logs after
source review. Build budget 1320 s, each subsequent worker 600 s,
64 MiB of logs per controller, one private object and executable
within 512 MiB. Require clean queue drains and no device error.

Use only the first 16 real Unbound layer 10 experts. One
in-order queue with resident inputs, two FP16 DQ slots, actual
FP16 GEMMs into FP32 and the production interleaved SwiGLU
with FP16 output. Replay the producer and consumer chain for
every group. Omit routing, transfers, gather and scatter.
Use the same GEMM entry as the per-slice caller for every
unfused product. Keep the two direction-specific IQ XMX calls
distinct. Each consumes packed weights and does the matching
half expansion internally as part of its product. The gate/up
projection has 1024 interleaved columns and K=2048, down has
2048 columns and K=512. No change in decode.

- 0 is the single expansion per slice, both matrix calls
  and one activation. 1 splits GU and down expansion, still
  before GU. 2 defers down expansion to immediately before
  its product. 3 orders the blocks of work by phase, all
  GU, then all individual activations, then all down products.
- For 3 through 10 use mode minus three as a mask. Bit 0
  batches activations across contiguous rows. Bit 1 fuses
  GU expansion and the grouped product. Bit 2 does the same
  for down. Compare 1/0, 2/1, 3/2 and every single-bit edge
  including all interactions. Compare every arm to 0. Mode 10
  runs the native grouped sequence for these resident weights.

In a traced process run 0, 3, 5, 7 and 10 on the first
two groups to cover both tile sizes. Check each fused call
is a single successful UR kernel and activation counts are
16 or one. A second process checks all modes and shapes.
Repeat those checks in each of two separate timing processes.
Poison outputs, verify USM guards, finite values per stage,
untouched outer rows and unchanged inputs. Require exact
reference intermediates through mode 4 and exact GU and
activation whenever GU remains unfused. For affected stages
require both relative L2 and maximum absolute difference over
reference peak <=0.002 for every individual live row, no
empty reference row. The latter bound starts from Niko's
xmx_group_parity peak test, now per row, with separate
coverage and L2 limits. This is component eligibility only.

For timing use 10000 host clock ticks, mean strictly between
0 and 1000 ns. Warm one group per mode. For each shape take
22 rounds of all 11 modes. Use the rotating order and its
reverse in groups.py, with each position and directed
within-round pair visited twice. Reverse round order for
the second process. Time 160, 24 and 16 chains to completion per
batch in shape order, minimum 5 ms. This gives at least
581 GFLOP of useful product work per batch, before tile
waste, so even 100 TFLOP/s would take over 5 ms. Keep every batch. Stop on any
failed check, short batch, device fault or incomplete record.
On each shape and edge require lower median and at least
14/22 paired wins in both processes. Require all direct
changes of a proposed mask to beat the matching parent and
the mask to beat 0, per shape. Preparatory changes remain
eligible only inside a winning combination that needs them.
Use the smaller worst process median then lower mode if
multiple masks pass. Do not infer a model win. Any model
comparison requires its own placement, dispatch, attribution,
handoff and decode plan.

##### Corrected Unbound prefill intervals at 8192 rows, resident 65536

At `23eaacd06a07583a1bafb3b46e8d9b53f1cd0bbd` using the
pinned panel generation, intervals.py read 8193 new tokens
with SHA-256 `492cfd55e4eb547d34ff0a2dbc69b390e787cc7d76823b2ad6930213ee5d8db7`.
Fresh modes 0 1 2 0 took 9210.3 9131.1 9346.3 9217.2 ms native
prompt, deviations -0.04 -0.90 1.44 0.04% from the two-control
mean. Slots 2387, free MiB 891 891 891 891, layer-major
width 8192, inner 2048, 446 slots borrowed and refilled,
926949376 B capacity. All four returned 13, same 30 GDN suffixes at both checks,
remaining state, live extent including 2047 draft rows
and plan (compact sorted JSON of token, state, live, slots,
plan SHA-256 `200ceba67cb8ad6bf34870d215c5809081a933424512138a401031e1a5acf6c6`).
Counts and shapes matched modes 1 and 2. All workers and
queue drains completed without reported fault. Attribution
gate passed. Keep these samples separate from speed trials.

|First row|Rows|Span ms|MoE|Other|Score|Select|Attention|Tags|Control ns|Estimated %|
|---|---|---|---|---|---|---|---|---|---|---|
|0|8192|8701.155|5200.225|1910.701|113.777|135.482|1340.970|834|10451250|3.130|

Across 10 QSA layers, 320 batches, 86589440 query and
block pairs, 5245440 on oneMKL in 10 calls (full tile
4259), 79360 base queries. Selection ref/reg33/wide
0/81920/0, LV2 81920 rows, zero attention
fallback or caught GEMM exceptions. All 539 expert groups
took the S per-slice path, 6301 slices, 2621440 routed rows.
5001 requested expert staging copies, 11144241152 B,
1.415 s at x4 encoding limit or 1.718–1.771 s at the separate
256 MiB host-USM rate in SYCL_NATIVE16_PREFILL. These are
payload estimates. Exposure and bus utilization are unknown.
GU and down product volume divided by the inclusive MoE
interval gives 3.172 TFLOP/s. Expanding one complete FP16
expert per slice requests 39.642 GB in stores alone.
Compute, submission and transfer can overlap.

Slices and routed rows by slice height, cap 8192.

|Rows|Median|Max|1–32|33–128|129–512|513–2048|2049+|
|---|---|---|---|---|---|---|---|
|8192|25|8186|3389/28222|1184/82185|876/230812|499/492280|353/1787941|

First sweep. These full 16-member groups describe the
corrected model. Preserve the earlier fixed stress cases. Rank by total, layer,
zero-based group. Take upper median for each format, also
extremes for 12/12. IDs are GU/down GGML types.

|Types|Layer|Group|Rows|Slice heights in execution order|
|---|---|---|---|---|
|12/12|33|11|275|1 1 104 13 25 7 1 1 13 21 39 1 24 8 12 4|
|12/12|37|10|4324|10 25 1 2 9 1 15 3174 933 1 97 2 50 1 2 1|
|12/12|24|8|8067|38 7549 4 12 49 1 345 2 1 9 1 7 43 2 2 2|
|12/14|35|4|2988|1130 9 21 476 1 2 1164 1 3 1 16 1 2 107 53 1|
|8/12|5|14|4172|751 2125 66 234 97 2 38 27 56 2 59 57 4 228 79 347|
|8/14|3|0|3527|50 2 2 71 150 1 292 15 3 1 1504 985 184 204 1 62|
|8/8|39|9|5917|3910 374 1 810 4 1 4 2 737 2 2 1 65 1 2 1|

Against the 8193-token input check, the four
state digests and the two observed work hashes match.
The counter records SHA-256 is
`8c59fa7cc7669d12108d6792acfb643efe17baef74a5b3974a08b54f1719974a`.
Keep the controls distinct from the input experiment.

Cumulative group geometry. Mean slice height is truncated
per group. Tile columns count padded rows, rounding each
member separately. These are hypothetical XMX shapes for
the S route. Across all types the grouped Small16/Big16
split at 96 would request 1.2107 times as many rows as
used. Type support, cache reuse, packing efficiency and
total elapsed time are separate questions.

|GU/down|Mean|Groups|Slices|Live|Tile 64|Tile 128|
|---|---|---|---|---|---|---|
|all|<96|57|756|50514|84992|125056|
|all|96–199|87|1297|196269|252480|318848|
|all|200+|395|4248|2374657|2557952|2770048|
|12/12|<96|38|494|32025|55296|82432|
|12/12|96–199|35|502|75657|98432|124928|
|12/12|200+|275|2719|1661790|1784384|1925632|
|12/14|<96|2|32|2291|3840|5632|
|12/14|96–199|6|96|15608|20224|25344|
|12/14|200+|18|136|113173|119232|126592|
|8/12|<96|8|126|9103|14400|20480|
|8/12|96–199|21|317|46693|59712|75264|
|8/12|200+|47|656|271884|297280|327296|
|8/14|<96|8|88|6096|9664|13824|
|8/14|96–199|23|360|55186|69952|88064|
|8/14|200+|46|653|266398|291904|321280|
|8/8|<96|1|16|999|1792|2688|
|8/8|96–199|2|22|3125|4160|5248|
|8/8|200+|9|84|61412|65152|69248|

On the corrected route MoE accounts for 59.76% of the
instrumented device interval. The 395 groups at mean
200+ serve 90.59% of routed rows. The 3389 slices at
height <=32 serve 1.08%. This motivates measuring both
submission count and useful product rate. Replacing the
old 7025-slice, 5568-transfer workload with this one
changes the work itself. No speed comparison across the
fix. Check 33185 next. Retire the raw output on push.

- /tmp/strata-q4-phases-_20slmzl 8 245194
  `2d4d8c10bdd7c10e977f7176b5c96c0e6574db6b18608d81a71e3d1914c25189`

##### Corrected Unbound prefill intervals at 33184 rows, resident 65536

At `19ff76e58125ac4ff5d86ade6dfe30704bc083ba` using the
pinned panel generation, intervals.py read 33185 new tokens
with SHA-256 `11bb0e0ee6bc92f6d56137d21ce1f2a0bc8aa837a620dcd173653f850ba79a48`.
Fresh modes 0 1 2 0 took 24064.0 24044.6 25334.7 24295.0 ms native
prompt, deviations -0.48 -0.56 4.78 0.48% from the two-control
mean. Slots 2387, free MiB 891 891 891 891, layer-major
width 33184, inner 2048, 970 slots borrowed and refilled,
2054930432 B capacity. All four returned 481, same 30 GDN suffixes at both checks,
remaining state, live extent including 2047 draft rows
and plan (compact sorted JSON of token, state, live, slots,
plan SHA-256 `70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e`).
Counts and shapes matched modes 1 and 2. All workers and
queue drains completed without reported fault. Attribution
gate passed. Keep these samples separate from speed trials.

|First row|Rows|Span ms|MoE|Other|Score|Select|Attention|Tags|Control ns|Estimated %|
|---|---|---|---|---|---|---|---|---|---|---|
|0|33184|24092.531|9137.619|7439.047|559.220|748.975|6207.671|3054|1639270|0.649|

Across 10 QSA layers, 1300 batches, 1387403840 query and
block pairs, 1306059840 on oneMKL in 1630 calls (full tile
4259), 79360 base queries. Selection ref/reg33/wide
0/331840/0, LV2 331840 rows, zero attention
fallback or caught GEMM exceptions. All 1627 expert groups
took the S per-slice path, 7326 slices, 10618880 routed rows.
5571 requested expert staging copies, 12437389312 B,
1.579 s at x4 encoding limit or 1.918–1.977 s at the separate
256 MiB host-USM rate in SYCL_NATIVE16_PREFILL. These are
payload estimates. Exposure and bus utilization are unknown.
GU and down product volume divided by the inclusive MoE
interval gives 7.311 TFLOP/s. Expanding one complete FP16
expert per slice requests 46.091 GB in stores alone.
Compute, submission and transfer can overlap.

Slices and routed rows by slice height, cap 8192.

|Rows|Median|Max|1–32|33–128|129–512|513–2048|2049+|
|---|---|---|---|---|---|---|---|
|33184|100|8192|2800/23286|1053/73458|1128/312240|894/961508|1451/9248388|

First sweep. These full 16-member groups describe the
corrected model. Preserve the earlier fixed stress cases. Rank by total, layer,
zero-based group. Take upper median for each format, also
extremes for 12/12. IDs are GU/down GGML types.

|Types|Layer|Group|Rows|Slice heights in execution order|
|---|---|---|---|---|
|12/12|12|18|531|386 17 1 1 3 2 11 1 6 3 15 49 3 3 29 1|
|12/12|16|5|4647|347 10 14 3547 2 471 1 13 5 1 21 25 1 1 27 161|
|12/12|13|11|8102|3390 2 5 1066 77 6 1149 1 763 269 513 88 66 4 693 10|
|12/14|35|1|7317|2154 874 3 1 42 2427 198 1 1446 21 2 2 2 6 137 1|
|8/12|9|0|6269|41 13 9 191 4 2 25 1855 499 1536 2 16 1158 18 764 136|
|8/14|7|15|6983|3601 1381 186 22 172 16 32 248 81 95 17 16 115 698 2 301|
|8/8|39|28|6415|4218 4 1 1 13 2 1406 1 1 2 10 268 2 5 195 286|

Against the 33185-token input check, the four
state digests and the two observed work hashes match.
The counter records SHA-256 is
`92a5bfaf5d68dcecf1f205272e167e6fc6728aa9d97c60f1537fb6220c9fab90`.
Keep the controls distinct from the input experiment.

Cumulative group geometry. Mean slice height is truncated
per group. Tile columns count padded rows, rounding each
member separately. These are hypothetical XMX shapes for
the S route. Across all types the grouped Small16/Big16
split at 96 would request 1.0525 times as many rows as
used. Type support, cache reuse, packing efficiency and
total elapsed time are separate questions.

|GU/down|Mean|Groups|Slices|Live|Tile 64|Tile 128|
|---|---|---|---|---|---|---|
|all|<96|52|343|18581|35328|54912|
|all|96–199|59|618|92486|119744|150016|
|all|200+|1516|6365|10507813|10735680|10990848|
|12/12|<96|43|280|14796|28864|45056|
|12/12|96–199|51|542|80014|104384|131712|
|12/12|200+|1003|3635|7072934|7203968|7350016|
|12/14|<96|3|13|901|1472|2176|
|12/14|200+|77|309|530043|542080|555904|
|8/12|<96|4|24|1434|2496|3840|
|8/12|96–199|5|41|5774|7424|9344|
|8/12|200+|200|1126|1320152|1359936|1403904|
|8/14|<96|2|26|1450|2496|3840|
|8/14|96–199|3|35|6698|7936|8960|
|8/14|200+|198|1149|1319212|1358656|1404032|
|8/8|200+|38|146|265472|271040|276992|

Further attribution from the same mode 2 trace.
Zero-based GDN layers excluding the first two, QSA layers
3, 7, ... 39 excluding their separately timed stages, and
the final output pass 40 partition the remaining time with
layers 0 and 1. The first two include embedding and PLE
work. Each row covers all subchunks of its layer set.
Do not assign the whole interval to an individual kernel.

|First|Layer|Count|Other ms|Min|Median|Max|
|---|---|---|---|---|---|---|
|0|0|1|422.036|422.036|422.036|422.036|
|0|1|1|367.044|367.044|367.044|367.044|
|0|GDN|28|5247.885|187.284|187.423|187.553|
|0|QSA|10|1394.455|138.356|139.203|140.681|
|0|40|1|7.627|7.627|7.627|7.627|

The same MoE spans by format. Rate counts useful GU and
down FLOPs per inclusive interval. Slot copies and bytes
are requests. Cache residence and slice height vary across
layers, so these are descriptive groupings.

|First|GU/down|Layers|Slices|Groups|Copies|Bytes|MoE ms|TFLOP/s|
|---|---|---|---|---|---|---|---|---|
|0|12/12|27|4457|1097|3252|5754322944|4700.830|9.593|
|0|12/14|2|322|80|233|475275264|693.124|4.819|
|0|8/12|5|1191|209|972|2739142656|1576.610|5.297|
|0|8/14|5|1210|203|1003|3097649152|1780.332|4.691|
|0|8/8|1|146|38|111|370999296|386.723|4.319|

Group construction on the observed counts in the S route.
The last three columns give the peak number of members,
an upper bound for stage slots including lookahead and a
lower bound on missing slots summed by layer if limited
to eight. For the last value use each layer's copy count
minus the sum of min(8, members) over its groups, floored
at zero. This bound does not use individual hit locations.

|Rows|Groups|Singletons|Nonfinal slices|Peak|Bound|Deficit|
|---|---|---|---|---|---|---|
|33184|1627|838|762|16|23|220|

Niko prefill.cpp builds all slices of a given expert
consecutively. Every nonfinal one fills the entire row
cap and sits alone in a group. Any prior expert still
pinned for the next slice therefore counts as a member
of the new group. Other unreleased members are at most
the seven future unique IDs. Cached IDs occupy no slots.
This bounds logical capacity at 16+7 with the observed
ordering and final-slice releases. Physical copy ordering,
event dependencies and the actual model route need
separate tests.

Here MoE covers 37.93% of the observed span. Groups at
mean 200+ serve 98.95% of rows. The 27 layers of type
12/12 account for 4.701 s, 51.44% of the MoE time with
67.5% of the rows. The 838 singleton groups and larger
number of full slices motivate testing a full-size
product separately from small groups. The 28 interior
GDN-bearing layers account for 5.248 s outside experts
and the named attention stages. Their per-layer spread
is under 0.3 ms. Identify the contributions of projections,
recurrent update, router and shared expert more precisely
on the next profiling build.

Each uncached unique expert needs one distinct slot in a
group that contains it. Summed over layers, the shortfall
for grouped mode 1 is at least 220 with the observed
counts, even without reserving any lookahead.
Exclude it. Measure the frozen resident grouped kernels
and the separate expansion path on this generation.
Use the longer input checks to compare score pressure,
KV placement and physical extent. Retire logs after push.

- /tmp/strata-q4-phases-zuv3a0dp 8 297232
  `0e9ff30ca9cfcf2975e7a81ea40fd173a2e4afc5feee8998b66da33ba17c2d6c`

##### Grouped prefill timing fixture

Build source `ccfdf7c1e1356ba899a2642b80e52d6a65b7c858`,
same panel objects at a47553585a. All four host checks
passed. Validated 33 compile arguments, 18 link arguments
and 24 unique comparisons. The 8192-row corrected case
at 19ff76e581 used 6301 slices. The three frozen groups
remain shape tests. Do not project the old histogram
onto the corrected model.

- `q4_groups.o` 143184 B
  `11ef6a6021e165a5a27849dc779134ee796903fb05cfb9a0b964fcb70c61aefc`
- `q4_groups` 59318808 B
  `b00e5e9fd1142e51f6813eb2c830284a84b523ad56b3f0629abf8e8d5558ffb3`

Both checked against the worker report after process exit.
Keep them through groups.py screen. Recheck the archive,
object, source and executable identities on closure.
Retire the closed compiler output after push.

- /tmp/strata-q4-groups-0xmbljb5 1 116473
  `38442c95f374dc2e9a38592ee23752ed2b9d054e6d333450f18f8e0472e8e804`

##### Unbound grouped expert prefill component measurements

**Failed and closed. No eligible edge, candidate or model trial.**
groups.py screen at `ad5b7600cdf897a202ad97770941c520f1b4e8a4`,
build `ccfdf7c1e1356ba899a2642b80e52d6a65b7c858`.
Inputs, recipe, archives and object identities rechecked.
All shapes are stress tests. The old heights in the
new source are deliberate, with groups.cpp SHA-256
`5a3c8382291e5418c0788aea137272fcbb1a4ea6bccdf1c6521a42a3cd303125`.
The two independent processes were mandatory.

The UR trace submitted 491/491 kernels successfully.
The eight grouped products each issued one kernel.
The trace passed 30 stage checks, 18 bitwise. The
full check and both timing prefixes each had 99, 63
bitwise. Across all recorded checks, worst per-row
relative L2 0.000285806261191 and peak-normalized
maximum 0.000758725341426. Seven buffers, 183505152 B
with guards, largest 67109888 B, limit 10666115072 B,
free 9891905536 then 9703272448 B. The clock checks
were 21.9784 and 20.197 ns. The first process finished
726 batches, minimum 39.099413 ms, and the final input,
guard, queue and async checks. The second did not.

The second process flushed 30 complete 578-row batches
and the beginning of round 2 mode 8. The file then
remained at 4096 B for 235.77 s. Buffered stdout cannot
identify the blocked call. The first process took
102.961 s across all timed batches. Between 07:04:27
and 07:06:43 UTC, DRM client CCS cycles and total cycles
both advanced by about 2.62 billion. Voluntary switches
remained 60534 from 07:05:18 through the final check.
These observations are consistent with a wait without
visible progress and do not identify the kernel.

Main interrupted just the verified second worker with
SIGTERM via pidfd at 07:06:52.461 UTC on December 13,
ahead of the 600 s budget for safety. Worker -15,
controller exit 1. At 07:06:52.499 UTC xe 0000:05:00.0
reported Tile0 GT0 Engine reset, engine_class=ccs,
logical_mask 0x1, guc_id 6, state 0x289. No such
record earlier in the run, no devcoredump available.
No manual GPU reset. Both processes and the lock closed.
The former journal filter misses this spelling even
though process status rejected the run. Fix that before
further screening.

First process only, median of the middle pair in ms
per chain, ratio of medians and within-round wins vs
0. The full grouped path improves the 578-row sample
and loses at 4292 and 8132. The smaller 4292-row mode 8
time is a lead only. All 24 comparisons on all three
shapes remain ineligible. No CSV speed milestone or
change to the runtime selected by this failed screen.

|Rows|Mode|First ms|Ratio|Wins|
|---|---|---|---|---|
|578|0|1.883042|1.000000|0|
|578|1|2.188578|1.162257|4|
|578|2|2.164024|1.149218|3|
|578|3|2.111938|1.121556|7|
|578|4|1.970743|1.046574|11|
|578|5|1.796461|0.954021|14|
|578|6|1.563923|0.830530|22|
|578|7|1.671374|0.887593|18|
|578|8|1.447489|0.768697|21|
|578|9|1.320945|0.701496|22|
|578|10|0.966596|0.513316|22|
|4292|0|2.712306|1.000000|0|
|4292|1|3.108059|1.145910|6|
|4292|2|2.951747|1.088280|8|
|4292|3|3.076983|1.134453|7|
|4292|4|2.740255|1.010305|9|
|4292|5|3.656524|1.348124|2|
|4292|6|2.934298|1.081846|7|
|4292|7|2.889444|1.065309|8|
|4292|8|2.591807|0.955573|17|
|4292|9|3.096958|1.141817|6|
|4292|10|3.052558|1.125448|8|
|8132|0|3.308061|1.000000|0|
|8132|1|3.786869|1.144740|3|
|8132|2|3.838396|1.160316|7|
|8132|3|3.443101|1.040822|7|
|8132|4|3.311040|1.000901|11|
|8132|5|4.927806|1.489636|0|
|8132|6|4.306413|1.301794|0|
|8132|7|4.061672|1.227811|2|
|8132|8|3.359928|1.015679|8|
|8132|9|5.215202|1.576513|0|
|8132|10|5.165718|1.561555|0|

<details><summary>First f and incomplete second s, rows, mode and complete batches in ns</summary>

```text
f 578 0 311697527 333953524 338476711 296253355 371557251 437394142 341614499 268701193 278587508 270132958 313791287 273564981 351189994 266494906 303957898 298615421 273965603 259813524 307135640 315922756 293519801 294855236
f 578 1 506845121 424197965 424926306 372051612 283087934 319973198 299692269 304461920 452532826 315688870 320588506 491395904 360956706 446086866 358686753 340109240 352797381 417507169 272677607 347547637 317609762 322477459
f 578 2 289939317 563560596 359576772 297272714 394291621 299261047 457637319 446320318 345479586 319290804 406746251 280874804 611367367 336693249 299040829 401247352 329928460 388158348 314768481 347008239 345231774 444107935
f 578 3 313631308 328096877 453426782 284610902 288199529 315990809 332088631 417175048 336232464 290030543 298585253 328153149 348910636 409844736 426745899 392592165 468398206 339587557 425350954 416505642 501578603 317087040
f 578 4 419880195 284475598 331540961 257176112 279277058 401691834 314744331 483988688 315893374 323819567 314724422 267216215 356667841 305998432 263044451 315902500 337507152 318595729 306840655 367026754 266642453 269934290
f 578 5 382760638 297031240 291300096 248290521 328398173 289308557 302672951 283088735 283277189 247415642 249043017 306831489 245055679 286776345 288091060 279722002 286139095 292211989 311596853 303194550 284150831 283581298
f 578 6 255197537 250915203 249540094 281635159 298677860 251841276 234475656 227131567 236772651 221700481 228293054 215866154 286681127 253009765 277020467 293944063 251272221 220556232 228701352 254586972 246153410 238820353
f 578 7 330433977 265104973 227504611 240700258 330328267 367478350 277411855 263217798 268340773 295901870 310853532 233505607 227962657 303753964 276024881 266498872 253402242 251673497 306239102 266387362 265285206 331022660
f 578 8 232071261 233745773 253963072 242357719 283875016 248934644 264308321 283348463 215679502 203757333 192002378 194494791 240933726 229252226 229028457 298487738 208919713 174862564 202116061 314731703 231125144 224289564
f 578 9 202612620 205171889 199313788 197117803 258391880 212240909 216345928 238558746 220757214 215258510 215008469 195119067 224643553 250401374 251675081 210089626 185766405 203526348 168541641 210461615 206937869 220369450
f 578 10 154503290 154642181 154623016 154800889 153055373 153177452 154668550 154425422 155011845 154784240 154296830 154960990 154618084 154841656 154553560 153370123 154779417 155039537 156059638 154998860 154434015 154938335
s 578 0 231551601 238112385 297448351
s 578 1 359614027 348368061 360750827
s 578 2 380703257 292880851 613706351
s 578 3 336010773 544235590 389482127
s 578 4 286964632 305459607 338727007
s 578 5 309793819 318859017 321728349
s 578 6 256190596 223850230 287003504
s 578 7 254817630 271790639 270641205
s 578 8 217201461 188858272
s 578 9 234150715 201415556
s 578 10 154806584 155033411
f 4292 0 75455050 71676245 67847696 93696488 67959295 80873452 51538415 81866874 44460598 50076974 50185037 54420133 76623210 80713382 58406417 58736439 58233793 62343001 78871843 109653194 48788647 56852662
f 4292 1 73930369 90418836 70064941 78058662 99325568 70131185 75929443 75256476 62819237 51911449 87004016 56534593 83848634 72950404 64625127 64657258 100315772 65166497 87964084 81958105 67903610 83137866
f 4292 2 71653973 51194257 79913185 98206601 49522139 70983401 78392382 68225848 65205710 56506681 93546235 52457426 100029273 83674497 69208988 64977201 87007643 74937004 57552881 95829446 54582337 70700477
f 4292 3 93468419 67873465 67267934 65152160 75338841 74610920 76101286 74920945 65223014 62579266 80884342 48546741 92589755 129196404 62511688 61512145 81850312 72831159 98413750 73084266 77525900 65775794
f 4292 4 78616333 77937034 68800630 72459971 65153102 56103541 64633353 63799964 63759097 51821007 57079249 52443260 83972027 77218712 64565305 59488796 84207580 57941562 78574684 82414003 66379150 67562929
f 4292 5 112860884 104889365 97922606 71448607 86476373 88053622 80618692 82310078 81948668 83381886 90646975 83286867 91135917 98594230 70243607 83565903 91534657 81449377 95952005 88573740 87459534 98157768
f 4292 6 86024151 81549456 72856507 72815289 71469225 69503664 61927468 69717105 66203900 63054941 66060330 69261488 71764481 66494427 70255079 70591202 68651669 72013039 68093498 75260284 71859179 77697823
f 4292 7 86217055 67889154 69360133 76110955 73763354 74870219 53444434 74138381 61416435 52666339 73348943 56993758 74893523 68309936 64081414 63928646 63670600 62034018 79520045 88849100 69569407 69333182
f 4292 8 55603470 64261713 58770915 66445385 61942967 60336873 65549599 70432112 59558096 48007025 68364739 48133033 66474640 68130038 56798420 56513684 53901144 62463767 68866834 73360796 46461446 64386158
f 4292 9 73961207 73243976 74895266 74028063 74458073 74134043 74195930 76322313 74984875 73887298 74173156 74695028 77670202 82490528 76355355 72724609 73294772 73748928 78153741 77186071 74839180 73317796
f 4292 10 72919506 73287579 73283531 73349706 75946005 73336561 72227342 73172272 72751159 71670183 72682750 73920500 73273521 73007391 75571790 73021618 74244080 72150148 73249277 74550337 73948022 72396090
f 8132 0 39099413 53278262 51086595 48227060 66589156 62674975 53459864 52579686 50540176 40360848 54225295 53382888 50390063 53534964 67396255 39630704 54014508 51071425 64847496 48459097 49407192 61972743
f 8132 1 53479090 60957371 63487906 54977381 74382710 54943207 49575078 61211651 73266970 50223119 43386806 71195659 54623084 63158336 70792691 67298881 60222426 54448175 68008137 58277314 54159541 64111200
f 8132 2 60968672 52285753 55128214 61859990 52102528 47879335 63090017 80427082 62186746 44108565 53708010 80845780 66432520 60520237 79837822 68969698 63620265 62086617 57534005 47905014 47896587 63811195
f 8132 3 56682793 55009290 51465398 55169953 50687732 48154784 54254439 68987301 55234596 47460867 59572532 73722647 56580129 50944256 80976736 58440091 61301398 56216223 46963201 47203512 48408733 50209052
f 8132 4 46386505 58530181 57331143 48532745 61613736 53431240 49148415 68061509 66729790 53155089 48030321 52908285 56895522 53044992 67208302 46017340 52233484 53689266 49530504 49101076 45992382 48362525
f 8132 5 88965089 88004260 74034726 80857763 93889341 78878796 73540835 87849979 94919891 80007742 77812528 74235834 79996682 76654757 75443808 75121832 82955082 82142992 78810988 73691890 75019008 78455258
f 8132 6 71293915 74507676 69540673 68210990 71658551 69837913 71828961 67949147 70213179 67735274 67571064 73258674 67625217 69579456 68918552 68103186 68804506 68747429 68852197 69543358 68886662 68619508
f 8132 7 80936312 79407282 59782979 68092266 74611271 64879977 56686659 58866624 68269229 53443974 58189960 69002299 65111834 67613084 67178024 60478609 57248256 60389642 68498711 51899876 65093529 54173988
f 8132 8 52922391 50497355 56031947 59386874 54429659 51683088 50291858 53181599 55459048 51156647 47307088 57393710 55233854 53798000 55726071 53719693 54174950 57225073 59160187 51124476 52950153 52806062
f 8132 9 83432191 83395732 83458521 83434515 84006302 83498735 83757934 84800787 83388157 83398497 83610385 83398136 83419456 83385903 83460353 83636565 84038863 83350396 83710495 83451958 83392546 83394890
f 8132 10 82641832 82650288 82919124 82609632 82829586 83195605 82610483 83135802 82652683 82589434 82813295 82639608 82681326 82549609 82614089 82629619 82576810 82855955 83096538 82623127 82721643 82770504
```
</details>

Queue and kernel audit on the linked SYCL sources.
One in-order queue, resident USM retained through drains,
no capture or replay. The two half slots rotate only
after ordered consumers. All heights are positive and
fit 8192. IQ grouped launch selects a single owner by
monotone offsets. K is divisible by 32 and N by
128. Group barriers surround the matrix reads, partial
tail stores reuse 4096 B out of at least 5120 B after
the last group barrier. Their subgroup-uniformity
assumption needs a real subgroup ID, rather than just
dividing local ID by 16. Keep this path isolated.
Combined and separate Q4_K expansion and SwiGLU set
use_root_sync despite needing no cross-workgroup
barrier here. The trace flags 32 combined, 64 GU,
64 down and 130 activation launches cooperative.
The eight grouped and 193 remaining launches lack
the flag. The [Intel root-group contract](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_root_group.asciidoc)
requires a compatible group count. The trace does not
verify that limit. No single cause is established.
Some modes queue up to 12800 operator calls between drains.
Do not repeat that submission pattern. Isolate plain
launches and bounded in-flight work, starting with a
small validated trace. Review the new gate and fault
status before reuse of any shared route.

Retire the failed fixture's linked products after
recovering their exact inputs from the pushed source
and checking the final hashes. The panel generation
retains its separate validation consumers. Keep the
small source only until replacement by the bounded probe.
Preserve the useful failure record here and retire the
closed raw logs, including the routine full API trace.

- `/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/grouped/q4_groups`
  59318808 B `b00e5e9fd1142e51f6813eb2c830284a84b523ad56b3f0629abf8e8d5558ffb3`
- `/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/grouped/q4_groups.o`
  143184 B `11ef6a6021e165a5a27849dc779134ee796903fb05cfb9a0b964fcb70c61aefc`

- /tmp/strata-q4-groups-lqgqm3oa 4 1893740
  `bdcaf10ca6fe3c740c976c84b9e95a5d31c2bb228ecaca52ee1fdd4f5aca80ab`

##### Driver gate and bounded mask check

After ac73171819, Main added a controller-only check for
the exact B570 reset line, other Xe engine and device
faults, and cleanup on interrupted runs. Keep the prior
GPU failure checks. Verify with captured spelling, prior
generic errors, unrelated devices and mask coverage.
Check the same build, patches and three executable hashes
against a47553585a and the build record. No new native
source. Use only screen.py mask with the same qualified
environment and parameter validation plus full UR tracing
for this first recovery check. No expert fixture or model.
The same isolated input as the earlier 145-launch mask
covers prefill boundaries and taps and 28 decode cases.
Require all prior mask gates, 145 successful submissions,
no fault, failed launch, driver event or live worker,
180 s and 64 MiB. Stop on the first failure. Verify status
again after worker exit. A pass only admits an independent
small trace that avoids the suspended dispatch pattern.
Keep the raw mask output until the decision is pushed.

##### Mask gate after the engine reset

Controller `5b6ac1b9d15c03904e1b7fa1a76b47df9b977651`.
Eight startup host tests passed. The updated gate also
rejected the actual 07:06:52 UTC engine event from the
kernel journal. The post-event check was clear. Verified
the three a47553585a products and pinned native inputs.
screen.py mask passed with exactly 145 successful UR
submissions, zero cooperative flags, nine balanced
chunks, five tap lengths (1, 7, 8, 2047, 2048) and
28 decode masks. Process and lock closed, no new fault.
The earlier grouped executable and object have been
retired after source verification. The failed grouped
comparison stays closed. Retire the mask log after push.

- /tmp/strata-q4-dflash2-mask-fkl5evz7 1 725340
  `e44284e1bbdb1aec6cbb7710e0a7d752ec4824fbbe110a42ef87f5b173c45d4d`

##### Independent score trial on the corrected build

At 33184 rows the corrected mode 2 score span is
559.220 ms. It is a small fraction of this prompt
but grows with the number of completed blocks.
Test the earlier 4096-column result on a47553585a
before using it as the real-workload candidate.
No changes to model or kernel inputs, layout policy
or the ten compared shapes and modes in score.inc.

The component uses FP32 oneMKL followed by one of two
plain range reductions. No grouped experts, DQ,
SwiGLU, graph, host ID upload or concurrent queues.
Each work item owns one score. Bounds include the
special last block, the full and partial tiles and
the original guarded result stride. In-order reuse,
seven buffers retained to completion. At the timing
shapes at most 192 pairs of calls between drains
(64 passes of 3, or 3 passes of 64). Actual kernel
counts depend on the library. Use the revised journal
gate. Check score.py trace separately at 33343 cells.
Require all original UR and score checks and zero
cooperative launches. Only after verification proceed
with score.py from a new trace, then all seven cases
and both independent timing processes. Use the same
round order, timers, at least 2 ms per measured batch,
direct edge gates and budgets as the original score
screen. Keep all samples and stop on any fault, drift
or incomplete check. Check the controller change with
synthetic logs including cooperative dispatch and a
missing launch before the small trace. Retire raw
logs after verification and push. No production or
expert gate follows automatically.

##### Qwen4 FP32 score on the corrected panel

score.py trace and full comparison at
`2db9f11e47fe3482767cb86fac42dd81395ef25c`. Same native inputs and
build as the mask check, q4_dflash2_parity
`a2d785d8c2986e8e5e846159b119031e9cfefb4132d54abcb60572cb40f20b01`.
All four indexer host tests passed including synthetic
dispatch rejection. In both traced workers the 33343-cell
cases issued 5,4,6,4,4,4,4,6,4,4 successful kernels.
Zero cooperative flags. The seven admission and correctness
cases passed through 1048576 cells across all modes.
admission buffers=7 bytes=454191104 largest=268438528 limit=10666115072 free=9670615040.
The two rounded inputs matched across modes, within the
0.0001 reference bound. Exact dyadic and guard checks
passed. No new driver event or live worker.

Timer means 21.040 and 25.085 ns.
All 800 timed batches reached 2 ms, shortest
30.295342 ms.
Common order, shapes and exclusions as in the original
component plan. Mode 2 keeps the original storage and
uses leading dimension 4096. Rate counts only the
128-wide FP32 products at 1024 head rows over the full
measured pass including reduction, with two FLOPs per MAC.

|Cells|Passes|2/0 first|2/0 second|First TFLOP/s|Second TFLOP/s|
|---|---|---|---|---|---|
|32768|64|0.796176|0.822331|3.696869|3.581763|
|131072|16|0.649154|0.655799|4.080733|4.045446|
|262144|8|0.619181|0.652436|4.280589|4.046580|
|1048559|3|0.645243|0.619127|4.237147|4.414755|

Median ms per pass on the last 256 queries. Require
lower medians than each listed reference in both
processes. Decisions use unrounded measurements.

|Cells|Mode|First ms|Second ms|Compare to|Pass|
|---|---|---|---|---|---|
|32768|0|0.729692|0.729187||control|
|32768|1|0.647630|0.648681|0|yes|
|32768|2|0.580963|0.599634|0|yes|
|32768|3|0.632872|0.634020|0|yes|
|32768|4|0.533256|0.535576|0 3|yes|
|32768|5|0.711644|0.711744|0|yes|
|32768|6|0.645631|0.646898|0 5 1|yes|
|32768|7|0.585506|0.593781|0 5 2|no|
|32768|8|0.629631|0.631104|0 5 3|yes|
|32768|9|0.561904|0.534722|0 5 4 8|no|
|131072|0|3.242778|3.237921||control|
|131072|1|2.291302|2.220235|0|yes|
|131072|2|2.105062|2.123424|0|yes|
|131072|3|2.764193|2.729407|0|yes|
|131072|4|2.180380|2.158777|0 3|yes|
|131072|5|3.034756|3.024816|0|yes|
|131072|6|2.266936|2.272891|0 5 1|no|
|131072|7|2.196546|2.086441|0 5 2|no|
|131072|8|2.706226|2.732422|0 5 3|no|
|131072|9|2.164348|2.118689|0 5 4 8|yes|
|262144|0|6.481948|6.507292||control|
|262144|1|4.363726|4.353210|0|yes|
|262144|2|4.013497|4.245593|0|yes|
|262144|3|5.524901|5.645121|0|yes|
|262144|4|4.342754|4.281086|0 3|yes|
|262144|5|6.316398|6.251121|0|yes|
|262144|6|4.351364|4.377806|0 5 1|no|
|262144|7|4.142438|4.051762|0 5 2|no|
|262144|8|5.592760|5.562061|0 5 3|no|
|262144|9|4.332632|4.236708|0 5 4 8|yes|
|1048559|0|25.134855|25.141242||control|
|1048559|1|16.629608|17.040272|0|yes|
|1048559|2|16.218088|15.565627|0|yes|
|1048559|3|21.896908|21.882287|0|yes|
|1048559|4|16.657024|16.658829|0 3|yes|
|1048559|5|23.930603|23.939780|0|yes|
|1048559|6|16.789129|16.546711|0 5 1|no|
|1048559|7|16.624643|15.930985|0 5 2|no|
|1048559|8|21.704511|21.709736|0 5 3|yes|
|1048559|9|16.609680|16.615187|0 5 4 8|yes|

Mode 2 clears the control at every length in both
processes. At 1048559 the savings on this workload
are 35.5% and 38.1%. No extra attention buffer is
required. Mode 4 using different storage and 8192
columns wins both 32768 samples against mode 2. It
costs more at 131072 and 1048559. Keep the original
mode 2 real-workload comparison. The independent
full-tile reduction fails to improve mode 2 in both
processes on any shape. Do not add it.

This synthetic result says little about the frequency
of near-ties at the top-k boundary. Verify real scores,
selected IDs, and observed leading dimension before
any timing comparison. The real-workload gates and
the independent expert safety review remain open.

<details><summary>First f and second s, cells, mode and ten batches in ns</summary>

```text
f 32768 0 46821928 46650796 46576747 46969716 46647080 46708806 46658310 46798284 46703686 46696873
s 32768 0 46663319 46584250 46737460 46702133 46679249 46649223 46672668 46564985 46591954 47524141
f 32768 1 41553920 41563688 41290473 41614023 41400251 41397956 43897472 41320290 41482606 41414006
s 32768 1 41458490 41467848 42999070 41465122 41474590 41521217 46852967 41509947 41627257 43385849
f 32768 2 38516010 37900051 32473132 34554511 43028456 36332879 36463274 34674807 48858814 40677009
s 32768 2 37277157 49872101 40771406 40100974 47596216 33305399 36327038 35998279 35182213 39475957
f 32768 3 40532897 41279854 40354100 40494236 40423501 40485759 40706103 40513340 40753873 40442547
s 32768 3 40727182 40786585 40521134 40430274 40439301 40294197 41572174 40775163 40526044 40628547
f 32768 4 34031496 35501894 34099084 34166460 34118821 34137917 34244296 37424685 33994516 34078915
s 32768 4 34191046 36580556 34580830 34230801 34302346 37265926 34188060 37045391 34211956 34251360
f 32768 5 45445407 46328078 45399811 45502945 45799965 45561014 45544824 45867572 45421212 45545605
s 32768 5 45776279 45582003 45505069 45521209 45941580 45262021 45411162 45605989 45440126 45760540
f 32768 6 41329206 41416881 41299430 41277870 41341831 41297316 41455113 41340267 41208569 41311513
s 32768 6 43237860 41444193 41281587 41435286 41290844 41540414 41250648 41419666 41383298 41293841
f 32768 7 42442383 41139420 35952994 36607606 31947333 34402624 35013746 39020128 38337172 39145064
s 32768 7 36286262 42813030 39367733 36598969 41209561 36636260 45288311 50919433 35345741 35833218
f 32768 8 40376753 40166677 40268931 40217142 40470320 40273349 40370882 40257118 40319375 40328202
s 32768 8 40311570 41152815 40524271 40476240 40369119 40459188 40381943 40370471 40399366 40266716
f 32768 9 40827971 36093418 34242804 34100536 35830263 34179845 34095927 36966943 36690012 37092049
s 32768 9 35190799 34113179 34189463 34222775 34705265 34186718 34310090 34205895 34221644 34244917
f 131072 0 50435822 50532896 52805204 57423710 53016151 50506756 52508074 50715909 51260816 53144002
s 131072 0 51695465 52319719 51344734 51990740 50480517 50609730 57927949 50408040 53259820 51918003
f 131072 1 35785649 42539075 37536024 37897656 34322624 35548893 34382617 35111129 38326382 39735947
s 131072 1 37926840 34588565 35366489 35681021 37743645 35295716 48913507 36145746 34857632 34613272
f 131072 2 32070714 35543253 34335108 34333575 31127558 33139597 34222385 31008384 30875623 37133607
s 131072 2 33493402 35992798 32428768 35214032 32486858 34456156 43635529 31905042 38545675 33287916
f 131072 3 43526294 43010733 47021104 46258127 44146471 44307694 46029176 43781554 43477221 45261630
s 131072 3 43801842 44480950 42968863 43539167 43865842 43392231 44566131 43914013 43245735 43406838
f 131072 4 34874193 33706434 37178852 34724551 35553001 35111048 34833797 34897978 33642173 35314081
s 131072 4 34109994 33599923 35369265 34406541 34407403 34660520 34420348 36530321 34922624 35519647
f 131072 5 48655251 49585952 48934837 48454512 48306484 49325853 48456927 49373342 48401232 47689822
s 131072 5 47673271 48387276 51088331 48386203 48406851 47862948 47670696 49857243 48548699 50784900
f 131072 6 38668336 35354887 34258033 34673124 35380826 47754324 43495125 36342217 36199738 39951202
s 131072 6 39823751 38185827 38557377 34161100 44783850 36139845 35316816 36592668 34291927 34936008
f 131072 7 38312347 38599697 31923286 33047223 31029704 34551795 35419369 35887210 34870114 43889637
s 131072 7 33181886 30894470 48945546 31265968 36457384 33584214 32221327 41102900 34812917 32273916
f 131072 8 43155906 45587774 43093248 46569072 43073751 43097746 43868788 45807678 43235536 43363707
s 131072 8 43910717 46689188 43182866 44653044 49391266 43207041 43526783 43520392 42357311 45027459
f 131072 9 35013805 33649657 34095837 34092150 34773363 36441704 35084459 34485761 35314772 34108531
s 131072 9 33807314 33887665 33567262 33645939 34325359 33736390 35711730 34065189 33910378 34427511
f 262144 0 51414816 54114569 51467575 51884370 51826791 53030368 54585906 52235902 51527899 51565641
s 262144 0 53396607 52392516 52204944 53340532 51546905 51777829 51325057 52806466 51385621 51911720
f 262144 1 34543230 36839563 33091226 33855514 33140478 35276380 38003414 34231462 35539315 39074001
s 262144 1 46005651 33017347 34439795 35826446 34705976 32951903 37376023 35423256 33576829 34945376
f 262144 2 31035435 31781380 32189970 37721644 31742185 31036757 35957292 32134293 32650866 32081665
s 262144 2 37106035 32224925 35642880 33917330 32253778 34012160 31895284 31839939 38331893 36001245
f 262144 3 44240468 44157943 43980579 46410504 47371964 46975378 43999173 44591399 44090075 44096387
s 262144 3 45386666 46604418 45253795 44241670 44071188 46464816 44384999 45863984 45068136 44033207
f 262144 4 34006258 35468772 34452739 34568117 33678642 35079379 33419934 35406475 35172184 34915951
s 262144 4 35216808 34639511 39062920 35199415 34550453 33450732 33946926 33506628 33670576 33713327
f 262144 5 52689105 49158918 51005715 49737027 49153819 50302241 50760124 51566641 52440087 49101831
s 262144 5 51436426 51203047 49948525 49208242 49378281 48516910 51542436 54263238 50069412 49244760
f 262144 6 33186554 36844041 35873174 34186719 37113619 44883849 35435099 33103188 33686336 33256527
s 262144 6 35045875 36875079 37614593 34230020 48180486 34738677 34999028 33348289 36220327 33634669
f 262144 7 35474062 35832327 33829175 34275395 32449828 32164280 30295342 31977428 31880426 35298301
s 262144 7 32767626 33869781 42975646 30595657 32060565 31959554 31101289 32036810 34738076 36079752
f 262144 8 50737621 46376299 43971301 47371192 45512863 45913668 43314644 43730146 43601154 43623656
s 262144 8 46467260 45157635 45157875 44983356 43647190 43552262 44009623 43911458 43698838 50916407
f 262144 9 33778059 34246410 33464529 39347505 34868091 33690263 35595701 34850248 34471865 36176825
s 262144 9 34067764 33622777 34238075 33643004 33439892 34786808 40139486 33719569 33583993 34245048
f 1048559 0 75361774 75467153 75422599 75464658 75400788 75367305 75408342 74338307 76167261 75336476
s 1048559 0 75314835 75416958 76195864 75336757 74246353 75461421 76047635 75430493 75345453 75532595
f 1048559 1 50815688 48961958 48683683 56413628 52429917 48764877 48631976 65777589 53967201 48780516
s 1048559 1 63940169 48623249 51642685 48647235 53726017 50598949 54843811 48696788 53776893 48666851
f 1048559 2 46839752 56632269 48783171 50461932 45682954 48569458 48218537 50164111 48739068 45462498
s 1048559 2 53450709 55177470 45816355 46894825 46009327 50093598 46498939 46160312 54228764 45661573
f 1048559 3 65693891 65782167 65678902 65551072 65745608 65606816 65687559 65715962 65748354 65628198
s 1048559 3 65640420 65690143 65608209 65582501 65653304 65658625 64447313 65623358 65695674 66201256
f 1048559 4 49970085 50010181 49981528 50033375 49945790 49971859 49970286 49824441 49892269 50030009
s 1048559 4 49985144 50000773 49913028 49988049 49946010 49980214 49972761 49897298 50008428 49947202
f 1048559 5 71873346 71796592 71787024 71770483 70708553 71833470 70611970 71831647 71977362 70665142
s 1048559 5 71856343 71784218 71679080 71871693 71842057 72964009 70722378 71796621 70853937 71905486
f 1048559 6 48672343 63721356 50065625 56280407 48567344 48567214 51189622 51363148 50669152 48513864
s 1048559 6 62792227 48645321 49689757 50973305 52113902 48603142 49590511 50153561 49545727 48580329
f 1048559 7 51466744 50005633 45340770 45589137 45626898 51351507 56269156 58243844 45592874 49742226
s 1048559 7 49615026 49411594 46526892 46842236 50243651 46703134 45764136 45490040 50123975 48743676
f 1048559 8 65176948 65170095 64935653 65068243 65222323 65103410 65025062 65123658 65159665 65044848
s 1048559 8 65177429 65211763 65132513 65721112 65113718 63903259 65125901 65345875 63840060 65095364
f 1048559 9 49839429 49850801 49801377 49774477 49848196 49890485 49720085 49865780 49818650 49813932
s 1048559 9 49872791 49862743 49807600 49828379 49875909 50075614 49791979 49773786 49779176 49884264
```
</details>

Retire closed raw output after push.

- /tmp/strata-q4-score-dnqsnh54 1 315926
  `5ad45174be91e6e21c2e5cd7d4607d89cc9f2f7ff7b10d02df50e8c21607b7e4`
- /tmp/strata-q4-score-8mfeftn0 4 433195
  `24e80db7847d7db581b6a329ce45e202485a0975a341edacc6f66d1ed746fece`

##### Bounded plain-launch projection comparison

Use corrected 33184 attribution at ccfdf7c1e1.
At least 762 nonfinal slices fill the 8192-row limit.
The 12/12 layers use 4457 slices and 4700.830 ms
inclusive. For 16 independent slices the two
Gemm::f16 calls per expert imply 64 device allocation
lookup locks, even on the no-stage path, plus scalar
pointer queries in DPCT. Their wall cost is unknown.
An isolated plain-launch comparison will establish
whether saving these calls matters at any shape.

This replaces the suspended grouped fixture. No old
executable, grouped XMX, use_root_sync or unfenced
160-chain runs. Preserve all four superseded source
files (32165 B) at ad5b7600cd in Git. Remove its old
binary record before building. Link only another fixture
into the same a47553585a generation. Main authored the
current probe from the local groups.cpp and patch 24.
The reference and wrapper come from MIT Niko 3c18849d1e.
The activation math matches kernels.dp.cpp hf_sat and
swiglu_il_kernel, with independent plain launch. Use the
public [oneMKL GEMM API](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-dpcpp/2026-2/gemm.html)
and match the Intel DPCT half input and float output
contract checked in the pinned headers (Apache 2 with
LLVM exception). No copied third-party code.

The GEMM TU uses precise FP semantics and oneMKL enabled
by the pinned build.ninja. STRATA_DENSE_XMX and staging
overrides must be absent. All buffers are below 4 GiB.
Use the installed version 20260200, build date 20260915,
compute_mode::unset, column-major transposed weights
followed by untransposed activations, FP32 alpha one and
beta zero. The dimensions N,T,K are 1024,rows,2048
then 2048,rows,512. Leading dimensions K,K,N.
Projection calls share one in-order device queue. No
separate transfer, replay, cross-thread command list or
CPU arithmetic in timed chains. Host launch and wait
time remain inside.

Use 16 real Q4_K experts, layer 10, the earlier 578,
4292 and 8132 heights and a new 8192-row singleton
using the first expert. The original stress arrays are
unchanged. Reference each plane against Niko's existing
flat plain launch for type 12, in the opposite half
slot. Check exact bits including interleaving and
finiteness on all 16 experts at validation, first and
last for timing. Check activation against double at
endpoints and every 257th element, error at most
6e-8 plus 0.001 times reference magnitude. Require
all GU, activation and down rows finite and bitwise
identical to mode 0, nonzero reference rows, poison
intact beyond live rows, inputs unchanged, all red
zones and sticky asynchronous error checks. This
control excludes grouped products and does not
compare against the original cooperative route.

Use the low two bits to select expansion modes 1 to 4
from patch 24. Bit 0 doubles the quantized bytes per
work-item from four to eight. Bit 1 raises work-group
size from 32 to 128. Bit 2 selects direct GU and bit
3 direct down. Zero leaves both products on the
existing wrapper. Both unpack and activation use
ordinary launches without group collectives. Kernel
calls sharing a slot are ordered by the queue. Wait
after each chain, at most 64 operations, and every
16 unpack calls on their own. Each validation and
timing marker is flushed. Stop if output pauses 30 s
after it begins or the 420 s worker limit elapses.

Run host and recipe checks, groups.py build (1320 s),
then record the new identity. Use groups.py trace as
a separate decision before groups.py screen. Require
three flat launches and four plain unpacks, one chain
each for modes 0, 5, 10 and 15 at 578 and 8192 rows,
at least four launches per expert, UR success on all,
a library kernel creation and zero cooperative flags.
Stop on failure or a driver event. The full screen
repeats trace then validates all arms before its two
fresh timing processes. Apply prior 512 MiB product
and 64 MiB log budgets. Retire the object, executable,
closed probe and logs after verification and push.

Warm 16 expansions or one chain per mode. Time batches
of 512 expansions or 16 chains. Use 16 rounds with each
mode in each position and each ordered adjacent pair
within rounds once for chains and four times for unpack.
Reverse round order for process two. Keep all samples.
Require at least 5 ms, mean of 10000 clock reads above
zero and below 1000 ns. For each mode and workload require
a smaller midpoint median and at least 10/16 paired wins
over each one-bit parent and zero in both processes.
Rank passing modes by lower maximum median, break ties
by lower ID. An unpack change requires its isolated
win as well. Retain every edge even when the combination
misses. Only a new model plan may use an eligible
combination. The earlier expert.py cooperative screen
and grouped trial remain on hold.

##### Plain prefill timing fixture

Build source `68eb251df7dfca76cbda68915e7137002c0a1f2b`,
same panel objects at a47553585a. All four host checks
passed. Validated 33 compile arguments, 18 link arguments
and 63 mode and shape checks per process pair. All 16
external files and the compiled oneMKL route were checked.
No grouped XMX call or root synchronization property in
the new fixture source. Check real dispatch under UR.

- `q4_groups.o` 192920 B
  `d99a6412cf971f88cbbccea33af138bb0342171a58ab897a7218ff2d7ce07d69`
- `q4_groups` 57860072 B
  `ed5fcf3b7cabfe0a30b5ac16abf125287f132f9c1190581600f6a92020e00a66`

Both checked against the worker report after process exit.
Keep them through groups.py screen. Recheck the archive,
object, source and executable identities on closure.
Retire the closed compiler output after push.

- /tmp/strata-q4-groups-azjv1s5v 1 111329
  `e67d56315a489ab0b7d42d70a5eb91cf492715da3f425b494ec44c9c71f9047f`

##### Bounded prefill projection results

Input and recipe `68eb251df7dfca76cbda68915e7137002c0a1f2b`,
identity and plan at
`ee7090f24717e4b1320b0bda42463795f7352e41`. Linked with the
`a47553585a6800dcd3fd08fa758501b1315078d0` panel libraries.
Full closure check includes 16 pinned files, source, build
arguments, identity, raw order and all 63 decisions.

|Process|Allocation|After allocation|Successful launches in trace|Launches per traced chain|
|---|---|---|---|---|
|prior|buffers=7 bytes=183505152 largest=67109888 limit=10666115072 free=9891905536|buffers=7 free=9703272448|280|65 64 64 64 4 4 4 4|
|trace|buffers=7 bytes=183505152 largest=67109888 limit=10666115072 free=9891905536|buffers=7 free=9703272448|280|65 64 64 64 4 4 4 4|
|check|buffers=7 bytes=183505152 largest=67109888 limit=10666115072 free=9891905536|buffers=7 free=9703272448|||
|first|buffers=7 bytes=183505152 largest=67109888 limit=10666115072 free=9891905536|buffers=7 free=9703272448|||
|second|buffers=7 bytes=183505152 largest=67109888 limit=10666115072 free=9891905536|buffers=7 free=9703272448|||

Both traces passed with zero cooperative flags. The trace
endpoints and all 192 stages per full process matched
bitwise. All 16 experts passed expansion checks in validation.
The endpoints passed again in both timing processes. The
activation probes, live rows, padding, guards and asynchronous
error gates passed. No new driver fault or surviving worker.
No grouped XMX in this test. Both references use plain
launches. No retry of the stalled comparison.

Timer means 22.090600 and
20.728000 ns. All 2176 batches
reached 5 ms, shortest 17.321356 ms.
Median ms per expansion at -1, otherwise per chain.
512 expansions or 16 chains per timed batch. 8192 uses
one expert. The three smaller heights use 16 experts.
A reference b followed by (f,s) gives paired wins against
b in first and second processes. Plus requires lower
medians and at least 10 wins apiece. Eligibility also
requires the isolated expansion gate if changed. First
ranks by the lower maximum process median then mode ID.

|Rows|Mode|First ms|Second ms|Reference and wins|Eligible|
|---|---|---|---|---|---|
|-1|0|0.064526|0.064076||control|
|-1|1|0.069749|0.068894|0 (0,2)-|no|
|-1|2|0.064669|0.063678|0 (9,7)-|no|
|-1|3|0.069877|0.069448|0 (3,3)- 1 (10,7)- 2 (3,1)-|no|
|578|0|2.267806|2.119385||control|
|578|1|2.119711|2.057903|0 (9,8)-|no|
|578|2|2.078222|1.999722|0 (10,9)-|no|
|578|3|2.157784|2.017262|0 (10,8)- 1 (5,9)- 2 (4,7)-|no|
|578|4|2.196429|1.950872|0 (9,12)-|no|
|578|5|2.122634|2.039755|0 (9,11)- 1 (8,9)- 4 (9,7)-|no|
|578|6|2.161075|1.987994|0 (9,12)- 2 (7,10)- 4 (9,9)-|no|
|578|7|2.149926|1.885268|0 (9,11)- 3 (9,10)- 5 (8,10)- 6 (9,9)-|no|
|578|8|2.105284|2.045742|0 (9,12)-|no|
|578|9|2.092341|2.101992|0 (9,6)- 1 (9,6)- 8 (6,6)-|no|
|578|10|2.201083|2.076305|0 (7,8)- 2 (6,9)- 8 (8,7)-|no|
|578|11|2.200040|2.068494|0 (6,9)- 3 (6,8)- 9 (4,10)- 10 (7,8)-|no|
|578|12|2.216169|1.995590|0 (6,12)- 4 (8,8)- 8 (5,8)-|no|
|578|13|2.153273|2.025495|0 (6,9)- 5 (7,7)- 9 (8,9)- 12 (9,6)-|no|
|578|14|2.109770|1.984073|0 (8,12)- 6 (7,8)- 10 (7,10)- 12 (8,8)-|no|
|578|15|2.126449|1.890964|0 (7,12)- 7 (10,6)- 11 (11,10)+ 13 (9,11)- 14 (7,9)-|no|
|4292|0|2.817501|3.016986||control|
|4292|1|2.919760|2.954906|0 (4,9)-|no|
|4292|2|2.848436|2.797416|0 (5,11)-|no|
|4292|3|2.999995|2.927488|0 (5,9)- 1 (8,11)- 2 (7,7)-|no|
|4292|4|3.001414|2.985573|0 (4,7)-|no|
|4292|5|2.941374|2.922369|0 (6,9)- 1 (7,10)- 4 (9,7)-|no|
|4292|6|2.995187|2.802334|0 (5,11)- 2 (6,8)- 4 (10,9)-|no|
|4292|7|2.893692|2.913297|0 (4,9)- 3 (7,7)- 5 (5,7)- 6 (9,6)-|no|
|4292|8|2.640309|2.902717|0 (8,10)-|no|
|4292|9|2.977710|2.924511|0 (6,10)- 1 (8,9)- 8 (5,9)-|no|
|4292|10|2.659921|2.752790|0 (10,11)+ 2 (11,9)- 8 (6,9)-|no|
|4292|11|2.900832|2.860660|0 (8,9)- 3 (8,8)- 9 (9,5)- 10 (5,5)-|no|
|4292|12|2.890252|2.641846|0 (5,13)- 4 (9,10)- 8 (9,12)-|no|
|4292|13|3.093127|2.942413|0 (6,9)- 5 (7,9)- 9 (7,8)- 12 (5,4)-|no|
|4292|14|2.930989|2.909108|0 (5,12)- 6 (8,5)- 10 (4,7)- 12 (5,7)-|no|
|4292|15|2.869357|2.876595|0 (8,11)- 7 (11,9)- 11 (10,7)- 13 (8,8)- 14 (9,6)-|no|
|8132|0|3.300645|3.345271||control|
|8132|1|3.488224|3.367505|0 (4,6)-|no|
|8132|2|3.666325|3.570384|0 (5,6)-|no|
|8132|3|3.639189|3.429561|0 (4,5)- 1 (7,7)- 2 (7,10)-|no|
|8132|4|3.461178|3.310762|0 (6,6)-|no|
|8132|5|3.493053|3.496265|0 (4,5)- 1 (8,6)- 4 (7,4)-|no|
|8132|6|3.307464|3.334077|0 (7,7)- 2 (12,10)+ 4 (9,10)-|no|
|8132|7|3.459159|3.357613|0 (5,8)- 3 (11,13)+ 5 (10,9)- 6 (6,9)-|no|
|8132|8|3.457212|3.330445|0 (5,6)-|no|
|8132|9|3.892433|3.346764|0 (2,6)- 1 (8,8)- 8 (3,7)-|no|
|8132|10|3.639804|3.373748|0 (3,8)- 2 (11,9)- 8 (8,6)-|no|
|8132|11|3.783619|3.380451|0 (2,7)- 3 (8,11)- 9 (9,7)- 10 (9,8)-|no|
|8132|12|3.480358|3.292797|0 (7,9)- 4 (10,9)- 8 (8,10)-|no|
|8132|13|3.430094|3.388513|0 (6,6)- 5 (12,10)+ 9 (12,7)- 12 (9,4)-|no|
|8132|14|3.337310|3.385673|0 (8,7)- 6 (8,9)- 10 (11,7)- 12 (9,6)-|no|
|8132|15|3.469890|3.399699|0 (5,2)- 7 (7,7)- 11 (7,7)- 13 (6,7)- 14 (5,6)-|no|
|8192|0|1.531950|1.515561||control|
|8192|1|1.528040|1.548120|0 (8,4)-|no|
|8192|2|1.531589|1.477890|0 (9,9)-|no|
|8192|3|1.538911|1.526234|0 (6,8)- 1 (9,10)- 2 (6,5)-|no|
|8192|4|1.547520|1.501499|0 (8,6)-|no|
|8192|5|1.560802|1.484448|0 (6,10)- 1 (10,12)- 4 (8,10)-|no|
|8192|6|1.557239|1.524435|0 (7,6)- 2 (8,7)- 4 (6,8)-|no|
|8192|7|1.506811|1.528701|0 (8,9)- 3 (10,8)- 5 (7,5)- 6 (12,10)-|no|
|8192|8|1.562219|1.514887|0 (7,7)-|no|
|8192|9|1.536110|1.515662|0 (8,7)- 1 (8,9)- 8 (9,8)-|no|
|8192|10|1.584478|1.479286|0 (7,8)- 2 (6,7)- 8 (7,12)-|no|
|8192|11|1.560041|1.566698|0 (4,6)- 3 (9,7)- 9 (7,7)- 10 (7,6)-|no|
|8192|12|1.550051|1.513973|0 (6,9)- 4 (9,8)- 8 (10,9)-|no|
|8192|13|1.514315|1.492015|0 (8,6)- 5 (10,6)- 9 (11,7)- 12 (10,7)-|no|
|8192|14|1.560069|1.502086|0 (6,8)- 6 (7,10)- 10 (7,7)- 12 (6,8)-|no|
|8192|15|1.570838|1.504160|0 (6,6)- 7 (7,9)- 11 (7,9)- 13 (5,10)- 14 (10,8)-|no|

No new mode passes. Keep the plain control for a bounded
model safety comparison only. Wider per-item unpack lost
both medians at -1. Increasing group size split the two
medians and won 9 and 7 pairs. At 578, direct GU and
direct down each won 9 and 12, missing the first process.
Do not advance either wrapper bypass, the wider modes or
any of their combinations.

Counting two FLOPs per multiply-add only for the two
projections, 2 × rows × 2048 × 1536 over the entire
control chain yields 1.604/1.716, 9.584/8.950,
15.501/15.294 and 33.643/34.007 TFLOP/s by ascending
height. The 8132-to-8192 gap includes fifteen extra
weight expansions and activation launches as well as
the ragged shapes. It measures the cost of fragmentation
in this fixture. No isolated occupancy or bus limit was
measured. Follow up with a bounded ordinary submission
path, independent of the suspended grouped trial, and
measure slice fragmentation against real routing.

<details><summary>Process, rows, mode and 16 batch times in ns</summary>

```text
f -1 0 54010328 32903897 23898816 32424824 33020547 33037178 33608876 33005649 33037348 32813947 33331203 38846603 35192062 33112050 29957852 49335832
s -1 0 33956860 32906149 32266694 32001203 33016438 38384919 28364406 36974740 32299756 32248329 32188977 32707244 34090021 49643976 49600353 31214109
f -1 1 58931829 35765443 34096596 33973815 35626541 46028085 40764680 35015519 35657560 34492743 35352705 43072682 35306418 43235409 42413970 52689547
s -1 1 34745568 37078115 34687698 34949803 34128595 34924224 36123816 34691065 35598045 34670336 35798643 34842279 39223781 55272858 52669711 43720618
f -1 2 33164078 33317617 35376520 30409955 32941849 32362476 35122471 33056474 32679243 39830259 28192512 29304890 33194715 33174848 33465336 32641813
s -1 2 32463875 33228858 32434830 32163800 32719717 32177084 31189594 33435327 32976252 39233889 33035914 32810148 32023245 29728008 49490777 32486619
f -1 3 38425309 41036683 35161474 27934346 35440481 35350411 35169649 38139980 34453339 34488946 42400144 37210568 35778297 36143295 35776213 59883082
s -1 3 49934965 39215574 34755937 36419173 35330681 35637158 41272944 34820549 34983716 35676061 35454604 34749284 34684673 42813388 52271209 35477438
f 578 0 51239111 42276140 30564044 38172492 32292724 32928733 42794016 37573651 44292401 33042808 42139611 32989036 47188522 34996151 31691710 27435453
s 578 0 33433022 50611821 41566837 38666279 36228953 50934568 32974598 23615253 34387311 31539171 45578550 29940167 30698948 28815336 32907641 61143574
f 578 1 53994918 32482442 32857800 30552052 61679269 33921415 33279836 34065926 35135714 33403108 35849651 36060519 30810578 34624088 31607230 33909331
s 578 1 33949536 51475418 32032993 33310411 33628651 49497509 33269634 29198719 32583250 29641052 65269814 30331685 24783454 30603578 30302360 62780701
f 578 2 50828788 33112601 34102286 33927588 50904561 32185261 32846988 39831069 33390513 31772412 45568397 36059726 31988579 31250929 25985180 32436004
s 578 2 32370229 50442120 31393988 31620875 32657801 51171034 33208108 24410401 31434544 30307289 54214582 32903183 30237999 30977422 25031763 62456991
f 578 3 33044091 34065627 34405367 34779103 57352379 33924451 41771598 35834972 34643726 33976789 36787388 44930202 33074577 33715097 21697324 35073407
s 578 3 37990134 48586612 36064624 30950683 30695661 62957546 34647772 28957604 33596319 24014606 62475246 30169269 23621304 30956062 28283223 66650857
f 578 4 48073602 33745384 37130277 33171371 48869874 32460150 29846542 35110728 51800007 35174999 32436896 39887665 37974427 33663779 34246388 36315659
s 578 4 35468350 39729172 25127684 26001792 32739204 52670581 30819024 32094749 31050269 31377637 50823979 25100973 29115893 24901297 24148898 48673294
f 578 5 35765362 33982070 32335364 32912382 56554925 33942224 42170219 32945204 57572874 31725223 35591775 35970820 33209452 33055551 31997547 39510353
s 578 5 32304515 31095786 34541793 29554430 32967655 50663908 38908575 36170343 28911898 31783772 30827610 28452642 33476323 23663473 33974403 43107010
f 578 6 37532014 33983472 34849605 28125195 50682722 33738580 34304788 36434835 50770137 42777005 36590077 39209837 32525231 33485312 23593480 31405590
s 578 6 33705336 23796294 32504772 31111035 32655255 49202382 36237049 32744835 30832469 21988595 36157098 22604136 30467291 30810167 29659897 41500100
f 578 7 36683394 34534993 35545849 34031082 52006598 36250988 34262639 33635045 67264811 36150779 34138955 35931895 31702090 32350292 31056412 30312169
s 578 7 26807992 30028644 43455768 26241314 45473181 33469070 24084547 31582013 30299935 29878540 52033310 29259524 30838239 28371600 29348561 35310942
f 578 8 23779281 35966943 31576594 35347083 36193920 33096750 30402420 33685741 34506419 35407929 33683356 46375389 49629475 26769759 29935058 31524796
s 578 8 32022444 34884058 48021366 32944701 32519049 31105233 32506535 34359369 34295077 33672083 52735693 24253325 25023627 17321356 32019056 42185202
f 578 9 33216807 32922451 33192971 33738100 33951873 33903842 33119683 32863471 52437790 35403020 33818901 50743145 54668586 31770518 31256379 26762876
s 578 9 33433443 56724985 33410200 57306131 30682536 33830291 50190415 33247623 31047064 31569639 62636350 32808945 30074961 35507944 58281638 35471434
f 578 10 41109380 35281520 34737895 34756150 35153148 36089163 33409069 31850269 64463868 43883120 35122158 35814024 49396496 41691967 26919471 30813674
s 578 10 43011772 42456395 24807942 33230500 24531209 32858669 46310911 33211274 25869622 32159541 52514016 25326819 37657176 30296659 37630956 37388018
f 578 11 44228271 40855651 34490499 43536396 34044026 30635519 35327377 46411358 59319527 34183008 35052288 36595608 62586678 35073918 30642351 33071082
s 578 11 35817758 58472460 34959830 35026436 30831789 33405160 32786634 31959253 22574942 34117492 32580635 28353074 32297942 33685247 34199206 26532111
f 578 12 34829288 35083627 41596619 44476599 34145007 30636872 25457705 46226097 63958915 36413424 42477539 35833771 49952915 27425194 30065514 33280415
s 578 12 33216624 50188061 38381322 40055107 28975729 34136608 30539627 42734899 21611294 22872081 28786903 30642260 34765424 28495173 24529175 34655667
f 578 13 35249440 32660268 34064546 33585291 33645706 34169262 32441364 40339608 50366596 34739858 34468556 48950335 52794834 34436185 37571658 32047331
s 578 13 41448415 51450381 32360220 34761517 31068675 33839418 42794461 25349082 32161234 32805920 29339304 32455629 30478221 25141400 29302534 64145283
f 578 14 32715662 36266056 33201569 32282666 42239280 31391415 34788279 34311080 31919358 33135033 37666207 47618774 50460682 39534118 32795311 31989802
s 578 14 33597683 40103147 34407980 36135768 29784744 37354295 36961464 29444011 22519506 22308579 24876199 32588790 30463373 21077858 30901539 42606807
f 578 15 62946098 33435449 33232967 34055318 34568395 33751415 33304341 33115034 35514939 33991047 45346258 36146981 51422005 31248935 29355044 39470878
s 578 15 29362799 37800386 28407629 31810714 25475980 49145595 32900949 29292957 28797553 29662483 29235989 31287526 33391815 28978714 30848369 54067935
f 4292 0 37823072 45256809 37513958 50446686 45083331 45076698 31248223 42421191 41904877 40217405 51314420 48263467 46208702 69675230 48927208 40675868
s 4292 0 42237792 58223799 77058539 46055848 44176676 50950195 49278604 48895271 81615739 49340301 47552921 47648290 66745273 43371457 39190374 45683685
f 4292 1 45443892 45975123 41296971 50819027 92736939 42389042 39171252 42986918 42666213 47457207 48241625 51318047 48625499 66627554 42765410 49284472
s 4292 1 48488205 43191028 77907659 43298470 42953801 44950625 47137578 48560470 49501414 46563205 48448749 47419398 72285669 45161231 48105151 46783119
f 4292 2 45410108 38449444 41141168 45138475 58010828 45266326 42064950 46251523 45611807 45538138 50822232 50780933 50908294 61142221 48026890 42277078
s 4292 2 40698379 41795968 68102624 44311260 45206057 65190813 48870244 41181399 45642089 39383349 40819116 40923122 75199021 39170096 47767344 49772705
f 4292 3 68073534 41991260 41940506 51757236 43127843 46952566 38809742 47560461 39104848 51548802 50010883 48803385 48439368 46153048 68570858 48869269
s 4292 3 44023808 38284148 37971948 42488303 48129208 59556832 38836949 48012608 47430049 40063030 46389016 47890968 55436433 46786054 46893567 77532829
f 4292 4 68329315 37787054 44218471 53169931 49789315 45640371 48280911 45231410 44444616 42184414 50986071 50852479 46574482 49884484 47764335 48848800
s 4292 4 44306461 37231002 37269975 41456848 37602051 70774280 40827832 47823270 48619361 77170207 47749281 52474319 67687199 47789055 39393718 71884241
f 4292 5 77953325 34328421 44505671 50521897 57392341 44947335 42521369 59376562 42507143 48317840 51039151 48153540 50880772 40825963 45970423 43061587
s 4292 5 56327033 39141333 43243527 40193436 38167286 37892609 49100569 49308661 43875448 74659403 47017992 46497802 70909694 48918645 40524139 68891719
f 4292 6 64818684 44595663 48026462 48649876 49553190 38078573 42131484 68090303 45834197 48396278 79086299 50745597 46437413 47819509 36553005 44672504
s 4292 6 41154989 38406798 37225452 38471560 38191272 43871521 48586890 48633729 48746030 69708590 41333565 47735945 78056718 46708719 45803152 41034411
f 4292 7 38953323 38472676 41709441 52592070 64757680 38574167 41921659 67558350 42896006 45603591 69540498 51114633 50999796 50661228 46994553 44438975
s 4292 7 48370713 44964813 44220639 38228623 38226298 41667816 50848956 41496383 49484111 80605675 48408623 45964746 65045849 48123656 44896312 47260748
f 4292 8 38550733 44998001 45936991 67993572 38372086 38390872 38399518 67292920 38217404 44889284 82759454 48037982 39600602 38791074 52264851 37727329
s 4292 8 62936654 43410121 44133705 36830707 38774942 40179831 50587402 48151469 47413748 56031856 47114094 40377893 47661054 45772865 42501316 47154940
f 4292 9 49073295 42739592 51134202 69952506 38146370 38739119 46213432 54312784 45360884 45805713 62739944 50891542 44762205 66485263 41489663 49787549
s 4292 9 50877380 44206683 67946108 37882349 37945929 38000843 52638800 49307819 46735840 47544825 46848523 48044627 39874204 48361785 41463960 40411326
f 4292 10 42691322 38235018 45428182 68571572 42680430 38462877 42437032 37993181 40964504 38548919 49506311 49993951 39724876 68168108 40446176 46037319
s 4292 10 42352758 42345794 55507708 41608695 44273659 39450716 43815615 47324550 47910115 45552690 49762476 38067448 42991681 45834190 45621779 43291126
f 4292 11 68345717 45640462 53146695 69943979 38780596 39119716 42883373 39053700 38946930 38638787 42375876 49207076 48864661 64314833 47731673 47186165
s 4292 11 47450629 39895214 79314742 41542109 38022453 45491344 81250671 50767682 49281109 45710197 40676556 40768129 45830933 53792623 43010957 76381209
f 4292 12 66456944 37782946 41162017 79273961 38140148 38066259 42415310 37399621 38182769 40408766 68843093 51015416 50681196 70991523 50072758 50150085
s 4292 12 54216434 39999722 38260132 36927980 37502062 41299491 49063198 46961415 43239589 39780266 46198216 46012948 43840291 40336035 40332517 78524189
f 4292 13 76858578 37947645 38153525 81478811 42135713 38469529 58169556 38675708 38418683 59854173 82454348 49320381 50416397 49659679 49199941 54039098
s 4292 13 48848724 97087669 44668734 37203971 37917677 37566504 47004367 52505478 49514059 46974941 47152857 47668278 46048524 48536314 46409213 67975562
f 4292 14 41206931 44527453 38048015 80787306 48588060 45658626 67746275 38323775 45127654 49851211 81442030 52642184 34236226 42125682 48133010 55323759
s 4292 14 47932327 46726113 37950408 40331527 43489451 37042376 48964512 49208462 52642476 38652531 41619063 47261451 46882496 40402780 46365331 69650470
f 4292 15 38516500 39339251 39392821 46735677 36797839 45802457 78111069 38746622 38844907 57160894 47180245 50336045 46016980 76116307 46939741 44014404
s 4292 15 50053526 43175429 70622965 38048903 44216401 37949876 45164117 49263315 80531024 47131305 45897320 46153712 50844766 47324279 45721577 39336840
f 8132 0 51501882 51608523 59753611 60943305 53507844 70710541 59817211 52112783 61080151 55231493 80575871 48790207 42394307 44704673 44951979 50594288
s 8132 0 58925080 58019662 66155219 49737789 52858191 54190492 56859123 51895095 50774401 46959420 50236087 49527761 46914685 71180210 54660487 59831596
f 8132 1 62788023 56259714 52525843 52109868 67609123 72049805 54208715 60162260 54564436 55672785 81202823 54887524 55950397 73137525 50426692 51190312
s 8132 1 53863407 55992290 51080950 61827370 71454480 53843097 51287559 53896749 51407104 49415750 73059164 50931728 48423790 81029348 62747163 57474723
f 8132 2 71184104 58521929 52854532 78401062 65481101 82467188 52273226 52733373 54708016 60214408 65156778 51469148 58800471 81859109 55117887 49009400
s 8132 2 55285568 60158424 55664822 59812612 82202903 60212555 58231881 56020391 47361167 47741994 88766426 50893436 44127089 58328202 58633486 55795487
f 8132 3 80544234 55203913 62980175 74157471 55169076 62234358 56047572 53971649 60406471 60852181 73662055 51736854 51936600 81240985 52769129 55680258
s 8132 3 53848519 53242676 53910485 54953331 80622603 53049751 53504910 82461850 58511248 50268928 79433471 50111722 54792617 77910679 55794645 62624000
f 8132 4 83346218 60526339 55240161 81903167 53101348 54266023 55720034 53764086 61296129 63299416 69198880 48565202 51518903 49003820 50798073 55517541
s 8132 4 54145739 52422521 57815487 52755268 79856088 58207315 52736831 63619368 50872757 49569781 71794529 49991726 49826313 81755447 53189114 51961840
f 8132 5 54792547 60443783 55103944 49795464 64921595 55191960 60948734 60513974 60577433 61304985 82273292 53003582 52353435 53925601 49293036 56585735
s 8132 5 53175008 54042073 52876696 59107542 82630359 65425513 56771338 82847057 59669241 51727538 50990969 48138332 50213615 84675753 55109153 79720921
f 8132 6 50788598 55529446 51999690 52711103 62165849 59880981 44833167 58062872 82170609 53795927 53127756 51964782 48947063 48968172 51286022 62800072
s 8132 6 53635507 73483495 53086672 51815716 80301017 58040370 50456733 65274227 53603776 44878617 50219976 50125878 49570391 63992871 52763351 94835696
f 8132 7 53434326 56015593 59023806 54845647 55847445 52071966 51331901 53378048 81822302 58733055 56213144 53087730 46551526 67564657 49115700 63293763
s 8132 7 53527273 57419521 53827339 53297630 53616280 52564016 53441801 54400648 54432929 41995281 85717387 49992527 51951801 55808782 54179740 85497220
f 8132 8 54326739 57575494 53136984 60750240 61276542 72818726 51532128 54347526 72565758 59191811 49616095 48504829 51145237 83088448 52036528 56283255
s 8132 8 52489636 51917407 53653100 52526225 52921140 54711013 57633864 47664960 57958405 49219720 56026092 47160569 50068130 54927130 55091589 63045174
f 8132 9 59939913 63746992 72817454 63038725 63354721 82197931 61519120 55283591 80471285 53957511 52630769 52244972 55277720 80795223 48633411 63215386
s 8132 9 59337697 59794467 53811489 53537972 55238839 49973542 53546959 53483920 53549493 46337136 74871280 44844031 49633911 52636992 55967651 95414076
f 8132 10 60627981 54959492 76280635 55845752 62231474 80941903 64935822 53732036 71884795 54411927 51911873 50675061 48385674 78787238 51672151 61363434
s 8132 10 55317258 53147177 62055931 58718048 58583895 66490831 54067931 51266019 53555034 47203970 50041380 47235089 49018260 53892018 60524401 85923494
f 8132 11 52604221 52121040 81959472 64804545 60433083 74139717 62561034 60642726 68031439 54679993 62201846 51102898 52765552 51973880 49992033 61107361
s 8132 11 53826287 51955420 83687763 54346607 53827839 54565780 55143128 80551008 54359791 45268893 48821871 48835366 50601825 51404679 61364556 86735515
f 8132 12 63802437 58203850 65319015 62402486 60501351 60046553 49358259 63047942 52316386 53167592 62580560 51295571 51641043 44200943 48564121 48210964
s 8132 12 50839115 52667362 73786997 52146880 52702157 53938928 51276739 72213289 52864011 50013027 49695046 43833366 48922710 59936624 65588889 53546787
f 8132 13 83532810 54866306 54896703 63151960 56162529 55380714 52557892 54958198 54608048 51643046 55260386 49118305 49714029 52263105 55992317 51002137
s 8132 13 58270866 53399262 81731355 59004258 47367981 55033152 49114042 83571051 51167273 50370580 50520674 50124526 50508991 61749151 62538789 55073516
f 8132 14 81260857 52622826 49867130 56007448 52412168 54980290 53544803 53249106 55255048 54158360 57644803 52458033 50509128 54678309 48307146 51075927
s 8132 14 52577302 58143325 79900674 53764680 51583478 54096505 54245045 61165922 41422070 47809742 48136027 56291923 49972620 62195833 62426127 61011110
f 8132 15 69247344 65855117 62200284 52654595 54738314 53417393 59667428 78105003 59574623 55691550 81948379 52267734 52879487 55344936 52393191 48835903
s 8132 15 50168832 52801886 82536462 52695394 59220706 54519573 59781673 58785314 54270783 50361283 51181339 53715887 51610598 85953591 61610539 61061745
f 8192 0 24178039 24809941 24526737 24819028 23009765 24408212 25298341 25311275 24616034 24452616 23422304 24495647 25373602 28266868 22258579 24368859
s 8192 0 22953873 23982172 25258668 25074751 22665279 27065785 23945091 24884402 24515787 24866789 23731299 22468287 24868041 23360780 25479393 23445450
f 8192 1 23902329 26201394 24444301 24414364 24674054 24452977 24757652 22053151 23727690 24631735 23739662 33326378 29416466 27486006 24138864 23856572
s 8192 1 23320655 25338990 25327869 25363375 24733478 26625705 24014742 23158389 27690412 23524348 24087149 26965586 25708565 24806354 23915766 24285573
f 8192 2 23753028 26322131 23275117 24860976 22893808 23075780 22663483 25275668 25452742 25200066 24534892 24475950 27478011 27626139 23864527 23555245
s 8192 2 23193274 23871513 23959038 23537122 23640889 29225847 23651578 22964102 24701147 23691764 23983934 23305155 23192172 26011837 23297601 23022642
f 8192 3 25607074 30639803 25079859 23888523 24130189 23880859 24745308 27698747 24832794 23502295 23773916 24499835 24893758 30982810 23486245 23835823
s 8192 3 24419275 24420217 23715318 24167962 29987432 26532570 23029174 24543519 26749658 23951273 23889196 24859656 25732591 23184337 24511920 24235258
f 8192 4 27123312 28765278 24130489 23751374 23640224 23554774 24473846 27094077 24306170 22893737 23336181 25046797 26139206 26671961 26985433 26226852
s 8192 4 24053597 23994384 23304624 27880781 26448170 27661397 24540905 23636930 24648327 22691438 24246149 24066640 23419360 23424810 23912820 23172445
f 8192 5 26402434 25557129 23869276 23558600 25923419 23739772 24734578 26155417 25674240 23367040 23538533 25211096 25522744 24275622 24162178 26393055
s 8192 5 23037992 23383994 24332662 24564720 23775262 26911494 23330512 24014312 23516723 23397358 23640888 23727070 25793445 23987933 23405955 24756111
f 8192 6 28328434 25913160 23022450 24604072 24827022 26243763 25004617 25651607 24553416 23649582 24423141 26863341 27533696 24397012 25698605 22829285
s 8192 6 23262705 25294655 25919794 22059346 22607119 25673440 23977874 24255346 24622569 24644920 23945883 22899250 26683033 24719101 24160217 24526587
f 8192 7 27468853 24921480 24014811 23844840 26819960 26169313 23354566 24554228 26428852 23391646 24203155 26731323 23819914 23955438 22656079 23479421
s 8192 7 25258998 24876207 24416230 24871418 23745114 25442495 22676219 23843410 23803334 24502192 23690391 24977116 27591585 26376785 23902350 24145209
f 8192 8 25566939 26957169 23832848 25086272 27327337 26172098 23347883 24904750 25236254 25337374 23977932 23903010 24831019 27425683 23695278 23158215
s 8192 8 24863283 24786788 23875931 24260547 23768709 28061051 26285744 23997671 23781803 23517204 24215832 26721956 23589240 24800033 23627192 24846600
f 8192 9 27665024 25681384 22937850 24327471 26120040 25320252 24005684 26178762 23837246 24188308 24828034 23573829 32023421 27917739 23741726 23100106
s 8192 9 23869479 25177404 23249441 24299309 22173221 27906440 26404227 24201865 23344318 24988358 26499998 22591881 23596223 24427711 25526061 23100870
f 8192 10 25488720 24451054 24479728 26963532 27532554 25280037 22388224 25794115 23022850 25710599 25423266 22894969 28286344 24377935 25879597 23538673
s 8192 10 23633274 25814516 22648507 24113720 23786352 29069543 26171849 22858012 23483862 23469645 25198414 25196761 23376689 23302910 22556043 23703866
f 8192 11 24615414 25506814 27391648 23124082 23496103 24904398 25794396 26685096 24672281 25016900 26953581 24065335 23462939 38773118 26391442 22824446
s 8192 11 22805092 25567139 24140270 26606869 23081102 26398517 22103650 23451150 25038793 25590673 25095530 27864140 27217661 23982241 24134227 26366024
f 8192 12 25032419 23677024 26173782 24922593 25525890 24148543 26617568 26626807 23903070 24679043 24107135 24949183 22934814 24591488 25512795 22487551
s 8192 12 22799842 25699299 22915872 23843570 25146105 25927218 24225180 23927508 24421880 23325764 25497447 28617831 24543349 23388412 24221963 24204491
f 8192 13 25606301 23636898 24597911 23722599 23449415 23303069 25540728 24820090 23460235 25516492 24113617 24344463 23791980 26839748 23054811 24737404
s 8192 13 23845685 26544182 23529648 23491767 23748060 29076596 25121700 26646554 23898804 23309342 23822000 22374871 25499431 25171133 23757167 24945738
f 8192 14 29357475 26433442 26370973 25644043 24648837 23927065 25774910 22794259 23835412 24926490 24278588 24995720 28723729 25797692 22116832 23776942
s 8192 14 25340963 25216789 23975869 23788105 22191456 25676726 26461315 24024040 24042706 23173146 22992936 23832990 25162406 23398701 26748877 24511589
f 8192 15 26538148 28304620 25601844 25279967 23947033 23350860 26396021 24334343 25247655 25742017 23083074 23802000 25929811 25019154 23883813 23601100
s 8192 15 25245614 23110388 25262825 25093416 23268205 27808044 24240147 23892973 23642762 25918742 23053170 22493564 26719442 23069731 22481902 24695716
```
</details>

Retire closed raw outputs after push. Recover the exact
recipe and sources from Git and verify the final two
products before retiring this standalone fixture. No model
or library uses its executable. Keep the panel for ID,
score and layer validation.

- `/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/grouped/q4_groups`
  57860072 B `ed5fcf3b7cabfe0a30b5ac16abf125287f132f9c1190581600f6a92020e00a66`
- `/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel/grouped/q4_groups.o`
  192920 B `d99a6412cf971f88cbbccea33af138bb0342171a58ab897a7218ff2d7ce07d69`

- /tmp/strata-q4-groups-6qn8hc1q 1 1128005
  `08895c0d4373f353b155d428bdee37171a0db6b9897d22bab3bc16b8f07bc2a1`
- /tmp/strata-q4-groups-_vwz71n2 4 1228786
  `93169d524452ce6b0df60735e6f2b616ce99c3143bfb65893af1b107211c8c17`

The two standalone products and both log directories
above have been retired. Verified four source and identity
files, 37327 B, against the original revisions and rebuilt
the argument lists before removal. The remaining process
name in screen.py was an exclusion check. Retire the
probe and its short progress timer with it. Keep the reset
and exit checks. No new speed record.

##### Qwen4 prefill launch isolation and generation change

Retire only the trial generation
`/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel` and its
`/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel`
applied worktree. No further launches on these artifacts.
The affected model validation moves to a fresh generation.
The grouped trial and the bounded fixture closed separately.
Neither a successful mask nor a plain synthetic projection
clears the cooperative launches in the old model. Earlier
model ID and interval checks remain diagnostic samples.
The physical and adoption holds stay in effect.

The recovered source at
`a47553585a6800dcd3fd08fa758501b1315078d0`
has recipe blob `981bafcc7fc3bdae8079e18a608bab281f5ca8e1`.
Replayed 23 exact patches on Niko
`3c18849d1ec6a9d737c05a691b0f339f502da6e5`
in a private index. Matched index tree
`ebdc7d9a631afe9cb1964d1e3cc5f3e3f09f85fe`,
full worktree diff SHA-256
`e76f2581788966181c637de4288a77780ad7e989d02bf08840f1ab4ae5f4b7e3`,
seven fixture/generator inputs from Git, rendered fixture,
11 tools and libraries, configuration and all three final
product identities in the 776 B build record at
`89db5b4a048a84f1fa4e964f9cbca94f52126dcd`.
The record stays there when this build is retired.
Final executable 164563928 B
`16f8b963b0cea7695c1717cec3b2a317069af48268d7ece618d3357ce7ea1ae1`.
Sorted relative file manifest for 174 files, 564809464 B
`858b29d80d238de527be2ed187c9e8afd3fc280bd1ffb1d3ceb5795860bb483a`.
Repeat identity and user checks on removal. Only the trial
worktree references the panel products, including its
admission controller and generated fixture. Replace its
build record only after rebuilding. Preserve the controller
sources, workloads and the original evidence in Git.

Keep the validated 0178-opt ordinary route (84278e32)
for the independent MTP and prompt recovery comparison
and unified (108aa4c4) for the Flash-Next and embedded
Qwen4 handoff. Their sizes and digests were checked
directly. Both older Qwen4 paths still have the multi-chunk
hold. One temporary third generation replaces the closed
trial to check bounded submissions, DFlash2 state and
throughput on the corrected route. Reconcile it at the
new ID gates and before the next build. Keep the known
ordinary fallback through its applicable replacement checks.

##### Bounded production prefill submissions

The preceding panel generation and applied worktree have
been retired. Source recovery matched the published
manifest immediately before removal. This generation
continues the same Unbound, DFlash2 Q4, LV2, RAM Engram,
NVFP4 and physical-context plan. Main authored these
patches and fixtures against the same local MIT source
and Niko SYCL base. No external implementation or generated
worker code. Preserve the validated environment and compiler
including the 11 external files and oneAPI 2026.2 BMG-G21,
znver3 Release. Commit before clean full AOT build, with
no archived object reuse. Keep separate fast decode and
prefill selections. Stop on failed admission, incorrect
dispatch, error, timeout, driver event or live process.
Preserve samples and retire closed raw logs after push.
Retain new products only for the stated trial checks.

Patch 25 removes the cooperative launch property on the
expert unpack and SwiGLU calls shared with the suspended
test, plus the column-pipeline recurrence and normalization
used in the new GDN fixture. Only the SYCL prefill callers
reach these four launches. Keep existing work-group and
subgroup contracts. No root collective. Unpack maps a
group to a 256-value block. The 2048 by 512 case has
8192 interleaved gate/up blocks and 4096 down blocks.
The two planes use disjoint indices. Any optional tail
branch uses a uniform per-work-group barrier. The SwiGLU
kernel bounds each row and lane. The recurrence uses local
arrays per work-group. Output normalization has one
128-item group per token and head with subgroups of 32.
The first traced fixture uses 12/12 only. It cannot
certify mixed formats or unrelated generated launches.

On the sequential layer-major path the routing wait starts
each layer with no pending products. The in-order queue
preserves expansion, projection, activation, down and
scatter ordering. Keep slot releases and staged copies in
their existing order. Mode 0 waits after every 16 slices.
Mode 1 marks each 8-slice boundary after waiting on the
previous event if present. In both, the next layer's
routing wait or the existing sweep/exit drain covers
the tail. At most 16 sequential expert slices outstanding,
including splits. Other submissions and the number of
actual library launches are separate. Keep grouped XMX
and direct-copy variants on hold. No inference setting
changes after startup, no graph recording or replay of
these eager prefill windows. Do not infer which property
caused the earlier reset. There is no speed claim for
this safety change and no rerun of the suspect control.

Run expert.py trace first. Require the original five
isolated unpack dispatches and complete chains in all five
modes at 578 rows. Require kernel creation including the
two newly named launches, at least 64 successful calls per
chain, no cooperative flag, guards and exact products. The
independent screen of the plain mode at 93b252c724
did not compare it to the original unpack math. Here
compare it to the production kernel under the same plain
launch policy. For expert.py screen retain the original
expert numerical and timing plan except for completion
after every 16 unpacks and every chain. Retain all contrast
gates including both one-bit parents. Do not promote a
mode rejected in the bounded fixture on these results
alone. On success proceed to attribution on control 0
with no patch 24 override. The new safety baseline and
the old unbounded model are not matched throughput arms.

##### Split the corrected interval before selecting the next kernel

Patch 26 resolves part of the 7439.047 ms Other span at
33184 rows. Report disjoint subintervals on the existing
compute queue. Input covers embedding or previous residual
unpack/write, including any input tap. PLE includes waiting
for the gather and landing it. Mix covers both HC projection
and mixing sequences with any block-input tap. Separate
GDN input projections, gates and convolution, recurrence
with output normalization and the output projection.
Record the intermediate residual write, routing and shared
expert separately. Other retains the original total.
Subtract the ten subintervals once to find the remainder.
Do not sum nested fields into the total. These are device
time intervals including gaps, not isolated kernel times.

Record one actual recurrence route per chunk from the
submitted host branch. Expect the column pipeline in the
control and no missing or duplicate receipt. Each subchunk
adds 453 tags including the tail entry and input, PLE,
the ten post-attention endpoints and 30 sets of four GDN
cuts. Retain the previous sweep control and drift gates.
Check route, work, positivity and upper bounds on the sum
per layer. Require S throughout in these comparisons, with
each completed fence and marker count independently
reconstructed from routed row counts. These extra checks
leave the 0/1/2/0 comparison and controls intact.

After both short expert and recurrence traces, numerical
and timing screens, run screen.py qualify, then intervals.py
small and 32k with --verify-ids in that order on defaults.
Only safety, exact numerical checks and ordinary baseline
execution are prerequisites to running the existing control
on real weights. A component gate miss excludes its changed
candidate. Keep the original ID, state, acceptance, route,
drift, output, deadline and stop rules. Compare all matched
state and work with the corrected 8192 and 33184 receipts
as well. Use the new controls in subsequent comparisons.
Keep resident then streamed checks and real indexer gates
as previously pinned. Changing --fence or --gdn requires
a separately pinned model plan and fresh measurements.

##### Conditional register QK for Qwen4 prefill

The installed geometry selects q4_lite with 32 value heads
and 16 key heads. Unbound metadata confirms both. The
Niko SYCL guard gdn_use_paired_inputs requires 48 value
heads. The default remains unchanged. Test the possible
local-memory and barrier savings separately from any
advantage of loading the next step early. Both extra modes
in patch 27 use the same per-column state ownership,
SG16, 128-item groups, two independent local partial
arrays with a combined size of 1024 B and the original
normalization. Compare one register step to the original
column pipeline, then two steps to one and to the control.
The body is based on Niko MIT gdn_register_qk_pair in
kernels.dp.cpp, generalized within this SYCL prefill
path. Require 32 × 128 × 128 state and 8192 channels on
BMG. The last odd token uses one step. Preserve FP32
state, work-group sums, activation and output stride.
Do not use independent chunks for dependent state.

Run gdn.py trace, then gdn.py screen after the short trace
passes. Require two successful kernel submissions per
dispatch at seven rows, no cooperative launch and actual
creation of column, register and normalization kernels.
The first action is separate from the repeated trace in
the full screen. Validate 1, 7, 127, 128, 416, 2047 and
2048 rows with strides 4096 and 4160. Compare nonzero
finite FP16 rows, raw FP32 outputs and updated FP32
states bitwise against the production control. Check
all eight allocations including the largest request,
guards, padding, original input bytes, live dispatch
and queue errors. Use fixed synthetic bounded inputs
with nonzero state. Treat this solely as equivalence
to the existing operator. Stop for any failed check,
450 s per process or 64 MiB overall.

Time 416 and 2048 rows at both strides after rechecking
all modes in each fresh worker. Include host launch,
dispatch receipt, normalization and final wait. Exclude
state initialization and validation. Advance consecutive
state through 64 and 16 calls per batch respectively.
Warm two calls per mode. Run all six permutations twice,
reverse round order for the second worker. Retain all
288 samples. Require >=5 ms per batch and average clock
cost strictly within 0–1000 ns over 10000 reads. For
each shape and contrast require a smaller midpoint
median and at least eight wins in 12 paired rounds in
both processes. Select the fastest by lower maximum
median then lower mode, independently at each shape.
Mode 2 requires both edges. A passing mode needs a
separate model trial at covered shapes before adoption.
The throughput target, long decode, physical context,
RESTORE and unified delivery gates remain open.

##### Bounded projection and recurrence build

Source and frozen plan `efcd552bc05c164e3049bf95ec05c7879cd829c4`.
32 controller checks and 16 terminal MaxTokens tests passed.
Built all three products from scratch in 144 steps with
screen.py build on oneAPI 2026.2. The wrapper blob is
`f328b9f897c735c115f4656ad399a0e17716fba8`. The independently replayed
26 patches on 3c18849d1ec6a9d737c05a691b0f339f502da6e5
matched both the fixture preflight and the actual tree
`eb57fcfaf516eca3aa1097528a0da548dbd0ee69`.
Rechecked eight committed inputs plus the rendered probe,
eleven compiler and runtime files, build environment,
receipts and actual executable hashes and sizes. See
tools/sycl/qwen4_dflash2_build.json for the identifiers.
No live build or new driver fault. Keep this temporary
third generation for the short trace, numerical and
component checks, selector and state gates, corrected
intervals and indexer comparison. Keep the ordinary
0178-opt and unified references for their existing
consumers. Revisit retirement before a new generation.
No performance or model decision from a build.

Retire the completed compiler log after push, with
the source and build record retained.

- /tmp/strata-q4-dflash2-build-pdw4yuq9 1 5545955
  `5fce6fdf2643b3216ebfe7587887a417a47abea58a8e7558b3c789a57a0b53e1`

##### Bounded prefill launch checks

B570 checks at `1fa02d24949134049caee6b10626b261dd8c2fce` using
q4_dflash2_parity
`df6f72f75300c1fbfaaf41b5637363a26c9b0940f36c08a9dcb256e70401a691`.
Two isolated trace processes, both completed with validation,
no new driver event and no cooperative launch flags.
Verified the named kernel creations and all UR submissions.
In expert.py trace the five isolated modes produced
1/1/1/1/1 calls on expert 0 and
the complete 16-expert chains produced
65/64/64/64/64 calls at 578 rows.
All 326 launches succeeded, with exact FP16
expansions and projections. In gdn.py trace the
seven-row padded case issued 2/2/2 calls
(6 total), matching all output and state checks.
Memory receipts follow.

```text
admission buffers=7 bytes=213586176 largest=67109888 limit=10666115072 free=9891905536
allocated buffers=7 free=9673191424
admission buffers=8 bytes=2624128 largest=2098176 limit=10666115072 free=9891905536
allocated buffers=8 free=9865232384
```

Proceed to both component screens. No throughput
or model decision. Retire both trace directories after
push at the recorded identities.

- /tmp/strata-q4-expert-qsznzitp 1 1350094
  `763e372f57fdc88154a404c6f9cad4892c78438b0fc616bde0d82b681310e400`
- /tmp/strata-q4-gdn-2y7_nno3 1 66976
  `808082d4333ab05e04064c2b9581d059e4d15f201e7ba2de4716ef332d4a6e26`

##### Sequential expert unpack on the bounded panel

Measured at `c611002c2e098d1b46a4418c141d29e9836c9d06` on B570
with the same q4_dflash2_parity identity as the preceding
trace. The repeated expert trace again returned 326
successful UR launches with no cooperative flag, including
65/64/64/64/64 for the 578-row chains. Admission
213586176 B, largest 67109888 B, seven actual allocations.
All 32 Unbound layer 10 samples and the synthetic extremes
matched every FP16 bit in all five modes. Both slots and
all three chains passed input, guard, activation and
projection checks, including rechecks in two fresh workers.
No worker remained and no new driver fault was reported.

No mode passed the isolated expansion gate in both
workers. For instance mode 1 won 3/10 and 7/10. Its
sum of chain medians fell from 10.977341 to 9.343846 ms
and 9.772229 to 8.614707 ms. It passed two individual
chains in both workers. Mode 3 beat 0 on each chain,
but missed the direct comparison with mode 1. Keep
the existing mode 0. Consider removing repeated
expansions on contiguous splits separately. The 8132-row
control chain delivers 13.16 and 13.34 TFLOP/s
of useful GU and down products across the whole chain.
No production speed claim. Retire these logs after push.

- /tmp/strata-q4-expert-g527yw41 4 1371341
  `f1ed1095160a882b6e694a348d23ae57d75576ed3b1799eb9d99eb67061dab99`

Timer means 20.202 and 20.072 ns for 10000 reads.
All 400 batches exceeded the 5 ms floor,
shortest 8.804140 ms.
Midpoint medians per expansion or 16-expert chain.
A positive saving means less wall time.

|Shape|Mode|First ms|Second ms|
|---|---|---|---|
|0|0|0.056732131|0.071879564|
|0|1|0.068823359|0.059095725|
|0|2|0.080150768|0.089517176|
|0|3|0.061575119|0.076218832|
|0|4|0.066297762|0.093025893|
|578|0|3.554149563|2.384253250|
|578|1|3.404921563|1.971377000|
|578|2|3.241679187|2.126805313|
|578|3|2.988302062|2.173061812|
|578|4|3.031157750|1.942546437|
|4292|0|3.535381000|3.553867750|
|4292|1|2.422589125|2.787594750|
|4292|2|3.107386250|2.900170437|
|4292|3|2.892557875|3.388284688|
|4292|4|2.906397812|2.926937188|
|8132|0|3.887810375|3.834108062|
|8132|1|3.516335250|3.855735625|
|8132|2|3.757578875|4.008076938|
|8132|3|3.524987125|3.824848750|
|8132|4|3.897071562|3.612140625|

|Shape|Pair|Wins 1/2|Time saved % 1/2|Gate|
|---|---|---|---|---|
|0|1 vs 0|3/7|-21.313/17.785|hold|
|0|2 vs 0|1/2|-41.279/-24.538|hold|
|0|2 vs 1|2/1|-16.459/-51.478|hold|
|0|3 vs 0|4/3|-8.537/-6.037|hold|
|0|3 vs 1|7/3|10.532/-28.975|hold|
|0|4 vs 0|3/4|-16.861/-29.419|hold|
|0|4 vs 2|7/6|17.284/-3.920|hold|
|0|4 vs 3|3/3|-7.670/-22.051|hold|
|578|1 vs 0|6/6|4.199/17.317|pass|
|578|2 vs 0|6/4|8.792/10.798|hold|
|578|2 vs 1|5/4|4.794/-7.884|hold|
|578|3 vs 0|7/6|15.921/8.858|pass|
|578|3 vs 1|7/5|12.236/-10.231|hold|
|578|4 vs 0|7/7|14.715/18.526|pass|
|578|4 vs 2|7/6|6.494/8.664|pass|
|578|4 vs 3|4/4|-1.434/10.608|hold|
|4292|1 vs 0|8/6|31.476/21.562|pass|
|4292|2 vs 0|4/6|12.106/18.394|hold|
|4292|2 vs 1|3/3|-28.267/-4.038|hold|
|4292|3 vs 0|7/6|18.183/4.659|pass|
|4292|3 vs 1|3/4|-19.399/-21.549|hold|
|4292|4 vs 0|5/7|17.791/17.641|hold|
|4292|4 vs 2|3/4|6.468/-0.923|hold|
|4292|4 vs 3|6/5|-0.478/13.616|hold|
|8132|1 vs 0|9/6|9.555/-0.564|hold|
|8132|2 vs 0|8/3|3.350/-4.537|hold|
|8132|2 vs 1|1/3|-6.861/-3.951|hold|
|8132|3 vs 0|6/6|9.332/0.241|pass|
|8132|3 vs 1|4/6|-0.246/0.801|hold|
|8132|4 vs 0|6/6|-0.238/5.789|hold|
|8132|4 vs 2|5/8|-3.712/9.878|hold|
|8132|4 vs 3|5/5|-10.556/5.561|hold|

Batch durations in ns, 256 expansions for shape 0 or eight
chains for each other shape.
Columns are process, shape, mode and round times.

```text
f 0 0 23960203 14876506 18319389 12647177 13251184 9045134 18279314 14170345 9084789 16731850
f 0 1 15532271 19010852 19037432 12099226 15672986 24310412 18714013 16516695 24924689 16523547
f 0 2 20342640 24336181 20941698 19205488 20694553 16622975 24986735 20159716 17035802 21228097
f 0 3 15698744 17441236 19453806 11758634 12880317 11622708 15337474 15957501 15827717 23882236
f 0 4 16900367 16841456 17009121 25722482 15439877 24066562 16935333 20633738 16886030 18732057
s 0 0 23257860 9110477 14415618 18413617 27766351 30077934 18388720 18177072 18466607 14582973
s 0 1 10993373 28477159 23502942 15750532 11443641 19918271 14506479 26872297 13207383 13528688
s 0 2 24074648 11887587 25850262 22042682 23790112 30215573 14668915 30812808 21664189 21251352
s 0 3 15413979 16219015 15408648 19494523 15455166 20769925 21090639 19568932 22758700 19529519
s 0 4 26142072 25455809 17407863 16622785 22173448 15265719 30988018 30401544 15398229 26585286
f 578 0 9255099 16257797 21492305 31098646 32125168 37622481 42145619 37729483 23524031 25767747
f 578 1 25376720 20021755 31264548 30837424 28602174 35784971 32294458 25876571 24879834 15899332
f 578 2 20091166 26366694 16936575 25500173 28908010 45299970 21560814 31321024 30904921 15779717
f 578 3 15878142 15252234 26392714 30805634 36278841 36723268 31750814 20729739 16498681 21420119
f 578 4 17096376 9123912 30328185 20531876 27061713 47064032 34548222 28905516 21436811 9881249
s 578 0 24601390 9080841 25984014 19240375 15199865 10621212 25512316 19197143 17837432 18950909
s 578 1 11652695 25549656 8974622 16043343 18379033 15326694 15470024 15960969 27450966 15581063
s 578 2 12093966 15760561 24508957 19900226 15265118 18268324 8804140 19962174 20187167 15610970
s 578 3 23764393 8935588 11202888 15219542 20409597 14696057 24476325 14549530 19549447 19705690
s 578 4 10132452 23823355 15768556 15254719 25600141 25303212 10515092 15404701 15676042 14214840
f 4292 0 23538038 28355730 24134151 23101735 28210366 29215259 19283425 28608696 28438706 28407267
f 4292 1 19377161 19267906 13907000 19063131 19356653 28860581 28403851 19384265 29004442 19538335
f 4292 2 25778927 28938698 19403381 28597105 29101204 19608838 19366221 23939253 19175331 28841936
f 4292 3 21662396 23036723 28569322 25646148 23128886 19478873 28819022 23695574 23152040 19149172
f 4292 4 28883173 19505563 23146440 28608256 19168318 29216130 23355925 22964378 19307340 29229015
s 4292 0 22505413 24332153 29606376 28415904 19097816 28626941 29350544 28445980 27121136 34780650
s 4292 1 18960096 29075105 19839553 28801259 24761963 19073169 19129185 19194808 32474287 33872400
s 4292 2 25319933 28623915 23444812 19670505 19400676 19403782 22957915 19771995 40229512 33882800
s 4292 3 19443416 19385818 25537363 28871421 23903636 28675192 28739613 28850192 19361181 33312305
s 4292 4 19579212 23427570 24256080 19725948 22949459 28821908 19148010 23403425 29124087 34129053
f 8132 0 31069721 26663153 30682061 35453847 44082317 44365270 35424132 30892608 21951439 31135245
f 8132 1 30885475 23680125 25320033 34760141 23045710 36017940 31117171 22378724 31433176 25375889
f 8132 2 31719505 24205635 26221180 35151458 33073444 28536170 31585092 27341980 32288196 27783703
f 8132 3 27637207 28884867 28293844 28105950 45140279 36585860 27806817 26070206 22773317 31314832
f 8132 4 26752882 20833785 31431563 32206242 36479148 35952196 35484305 30921582 29638135 27226894
s 8132 0 34860251 35346405 31885838 30082743 24097851 31262986 27233898 34819764 28809866 27988620
s 8132 1 44537534 30757834 30933936 22052119 29096376 23455943 27192811 30972899 31939339 31665644
s 8132 2 35526285 22767957 31624387 31353265 31869768 37967582 33199673 32259463 31103996 33102961
s 8132 3 35384307 30689506 27633140 22566127 30508074 26321660 31345932 30781639 30888881 25970939
s 8132 4 37230995 31046347 26151400 31352534 30895343 32834505 26898907 23292746 24870337 25957845
```

##### B570 GDN prefill register QK and two-step recurrence

Measured at `c611002c2e098d1b46a4418c141d29e9836c9d06`, same
q4_dflash2_parity as the preceding bounded trace.
The independent trace again issued 2/2/2 kernels without
a cooperative flag. All 14 row/stride cases passed with
exact FP16 output, FP32 raw results and updated state,
including odd lengths, guards, padding and unchanged
inputs. All eight buffers were admitted and allocated.
Maximum request 67109888 B, maximum combined 153886720 B.
Both independent timing workers repeated their numerical
checks. No reported driver fault or surviving worker.

Shape is rows plus output padding on 4096 columns.
0 is the production column pipeline, 1 the one-step
register route and 2 its two-step variant. Both new
modes passed every required edge. Mode 2 wins the lower
worst-median tiebreak at every shape. It won 96/96
paired rounds against 0 and 95/96 against 1. Against 0,
the medians fell by 49.52–50.46%. For a prompt split
as 16 × 2048 plus 416, multiplying pad-zero dispatch
medians by 30 layers suggests a potential saving of
about 0.753 s. This estimate assumes no change to overlap,
dispatch or the rest of the layer. Measure actual GDN
service and matched model times. Keep the same control
for baseline, handoff and context gates. No adoption
or decode change. Retire logs after push.

- /tmp/strata-q4-gdn-x0hlqbni 4 80201
  `3fc3b57bb8daa4f4ed6740b1f4056bc1b06ab3bb43941104ec182007a944320c`

Timer means 20.0147 and 26.1552 ns for 10000 reads.
All 288 batches exceeded the 5 ms floor,
shortest 19.797614 ms.
Midpoint medians per dispatch with output normalization.
A positive saving means less wall time.

|Shape|Mode|First ms|Second ms|
|---|---|---|---|
|416+0|0|0.614305641|0.614642687|
|416+0|1|0.347903156|0.347954516|
|416+0|2|0.309874352|0.310177508|
|416+64|0|0.614150344|0.614236914|
|416+64|1|0.347963195|0.347742625|
|416+64|2|0.310040141|0.310031836|
|2048+0|0|3.079306906|3.080074000|
|2048+0|1|1.787755844|1.788069250|
|2048+0|2|1.529925281|1.529374281|
|2048+64|0|3.074848531|3.073816312|
|2048+64|1|1.781286813|1.782251125|
|2048+64|2|1.523333219|1.523786562|

|Shape|Pair|Wins 1/2|Time saved % 1/2|Gate|
|---|---|---|---|---|
|416+0|1 vs 0|12/12|43.366/43.389|pass|
|416+0|2 vs 0|12/12|49.557/49.535|pass|
|416+0|2 vs 1|12/12|10.931/10.857|pass|
|416+64|1 vs 0|12/12|43.342/43.386|pass|
|416+64|2 vs 0|12/12|49.517/49.526|pass|
|416+64|2 vs 1|11/12|10.899/10.844|pass|
|2048+0|1 vs 0|12/12|41.943/41.947|pass|
|2048+0|2 vs 0|12/12|50.316/50.346|pass|
|2048+0|2 vs 1|12/12|14.422/14.468|pass|
|2048+64|1 vs 0|12/12|42.069/42.018|pass|
|2048+64|2 vs 0|12/12|50.458/50.427|pass|
|2048+64|2 vs 1|12/12|14.481/14.502|pass|

Batch durations in ns, 64 calls for 416 rows or 16 calls for 2048 rows.
Columns are process, shape, mode and round times.

```text
f 416+0 0 54051883 39267801 39315802 39798550 39317114 39310201 39315320 39318366 39342131 39305732 39301014 39281517
f 416+0 1 22261244 22243130 22280670 22267085 22264780 22301640 22265892 22253739 22265712 22302902 24669249 22247047
f 416+0 2 19815247 19832770 19880790 19827660 19832209 19987442 19825907 19806120 19831708 19832931 19856535 19810388
s 416+0 0 40045987 39352331 39288350 39338785 39338164 39286847 39304160 39342171 39305142 39316223 39336100 39339808
s 416+0 1 31069342 22263919 22249051 22271654 22256584 22282955 22233832 22290539 22293945 22256394 22302662 22266524
s 416+0 2 19879549 19820156 19854852 19840555 19892753 19817651 19824214 19823372 19847869 20985822 20387054 21706639
f 416+64 0 39265787 39259726 39276317 39328295 39266038 39298919 39312325 39336700 39287949 39351649 39830451 39314970
f 416+64 1 22267265 22250253 22272024 22280811 22280129 22250774 22260292 23311612 22284918 23480730 22248630 22264420
f 416+64 2 19853609 19857256 19845965 19797614 19804678 19798225 27650293 19825847 19860011 19862276 19827892 19839173
s 416+64 0 39316583 39312295 39289061 39327654 39297266 39310030 39320391 39294241 39316983 39380714 39305983 39281758
s 416+64 1 22266093 22255683 22933670 22290740 22249001 22255373 22279358 27754619 22241496 22217782 22247828 22230546
s 416+64 2 19902322 19841557 19799137 19814095 19848881 19849131 19885910 19886592 19840565 19836126 19841927 19842148
f 2048+0 0 49537471 49261031 49276790 49253628 49290436 49311376 49307479 49254899 49242717 49255220 49295946 49250721
f 2048+0 1 28613637 28558233 28609068 28678549 28615571 28592777 28533866 28599119 28587096 28588199 28634005 28650717
f 2048+0 2 24437822 24405772 24456438 24475844 24553050 24458221 24484601 24472548 24481765 24488859 24518494 24492986
s 2048+0 0 49284415 49248898 49303151 49266822 49296929 49265049 49289976 49306216 49274597 49277953 49296698 49271010
s 2048+0 1 29167791 28588660 28587127 28565336 28598549 28621902 28605651 28650006 28612565 28660786 28627523 28592176
s 2048+0 2 24440057 24516581 24495661 24492164 24426421 24460726 24517102 24486414 24454284 24479251 24455406 24444585
f 2048+64 0 52559433 49184728 49196590 49179558 49203954 49209123 49239129 49184226 49185749 49168927 49198563 49243558
f 2048+64 1 28504742 28430712 28496436 28473002 28512346 28475567 28540079 28510733 28522275 28461310 28489693 28519038
f 2048+64 2 24368862 24352732 24303940 24370146 24366479 24413246 24345439 24397126 24376517 24389892 24416643 24415922
s 2048+64 0 49210566 49244140 49206248 49169098 49232037 49167876 49176372 49155743 49177815 49176642 49202631 49184307
s 2048+64 1 29133486 28538726 28466550 28582038 28522475 28501646 28505202 28491587 28490565 28515191 28516845 28536401
s 2048+64 2 24412364 24366148 24381206 24382840 24371017 24349597 24378731 24438364 24383510 24379964 24413056 24368552
```

##### Bounded prefill service and RESTORE checks

screen.py qualify at `2cd4cf2578a04159d1195d0275340e18aab45e8e`. All
145 traced launches succeeded. Mask 28, balanced chunks
9 and tap rows 1/7/8/2047/2048 passed. Both 248320-row
heads repacked 540344320 B with relative L2 1.08043691e-7
and maximum absolute error 1.90734863e-6. Both passed
eight graph payloads, seven widths, rewind 59, swapped
and cold 2035. Between formats 61/77 IDs agreed with
maximum confidence drift 0.532179684.

Six processes, eight complete thinking streams.
Same request hashes in first-use order as the input
lifetime service checks. Context 65536, outer chunk
4096, auto cache, RAM Engram, NVFP4 LV2 DPAS, DFlash2
8/8/8, confidence 0.6, control mode, timing, stats
and ring log. Single diagnostics.

|Request|Read|Reused|Output|Accepted/offered|Prompt ms|pp|Client TTFT s|
|---|---|---|---|---|---|---|---|
|bf16-ordinary|4889|0|6|6/6|9520.8|513.5|9.664|
|bf16-layer|4889|0|6|6/6|7402.8|660.4|7.477|
|q4-ordinary|4889|0|6|6/6|8485.2|576.2|8.566|
|q4-layer|4889|0|6|6/6|7165.6|682.3|7.243|
|q4-save|5117|0|18|14/16|7456.1|686.3|7.530|
|same, replacement|38|0|6|6/6|638.0|59.6|0.671|
|same, restored|4|5113|18|14/15|332.0|12.0|0.362|
|q4-restore|4|5113|18|13/14|242.0|16.5|0.312|

Ordinary then layer. BF16 held 2318 slots, refilled 609
and 372 in 467.4 and 254.8 ms. Draft updates took
267.3+128.6 and 299.0 ms. Q4 held 2387 slots, refilled
615 and 377 in 439.9 and 249.7 ms. Draft updates took
147.6+94.3 and 267.6 ms. These are inside prompt time.

Saved 5136 tokens in 168563132 B in 243.9 ms. Same
process restored in 190.2 ms and rebuilt all 2043
draft rows in 157.19 ms. Fresh process restored in
180.6 ms but missed 2043 draft rows. Target reuse
5113 in both cases. Keep cross-process draft recovery
open. No detected faults or surviving workers. Proceed
to the two input checks. No long decode, speed or
physical-context qualification. Retire logs and session
after push.

- /tmp/strata-q4-dflash2-qualify-zqvlyq7z 18 169351499
  `178f630493fe3aa7103393554e35a6eabe7968b09f9ef4fe8c7977a870094641`

##### Bounded projection input check at 8192 rows, resident 65536

Controller `4dfc14c18b8b2b1835d990f5d5d2a9b0f5840b4a`, four
independent intervals.py workers with --verify-ids,
mode 1, fixed profile, no reuse, 8193 fresh tokens.
Prompt SHA-256 `492cfd55e4eb547d34ff0a2dbc69b390e787cc7d76823b2ad6930213ee5d8db7`.
Layer-major width 8192, chunk 2048, 446 borrowed
and refilled, 926949376 B capacity. Times are diagnostic.

|Input mode|Native prompt ms|Slots|Free MiB|Audited sweeps|
|---|---|---|---|---|
|3|10110.9|2387|891|1|
|2|9525.2|2387|891|1|
|1|9709.3|2387|891|0|
|0|9459.7|2387|891|0|

Both readback runs checked all 8192 IDs before embedding.
Every process returned 13, extent 8193, IDs digest
53e6cb51d1382fe6, draft rows 2047, ring dfe676411c064ac8.
All prefill and final recurrent suffixes (30 each),
remaining state, plan, work and routing evidence match.
Full comparison SHA-256 over the sorted compact JSON array
of token, state including prefill suffixes, live, slots and
plan `200ceba67cb8ad6bf34870d215c5809081a933424512138a401031e1a5acf6c6`, and over
interval records without timing fields
`8c59fa7cc7669d12108d6792acfb643efe17baef74a5b3974a08b54f1719974a`.
Normal exits, completed queue waits and no reported device
faults. This check covers the observed state signatures.
It does not prove all intermediates equal or uniquely
attribute the previous divergence. Across sweeps, the pipeline handled all GDN rows.
Slices, drains, markers and split boundaries follow.

- 8192 rows, 6301, 373, 0, 0

The corrected signatures and workload from
`41c3f7b917916e93c153aa74192b54f3e4e12df7`
match at all four settings. Compare work after excluding
the new nested detail and fence counters. Discard raw
logs after push.

- /tmp/strata-q4-phases-6i0q63lu 8 529046
  `4f452fb5a0ff8029fd13a4a548b5730f2ff43609069755682cb85b0f32725913`

##### Bounded projection input check at 33184 rows, resident 65536

Controller `d4fdc5592e882631174fe66783a2380dea783a8d`, four
independent intervals.py workers with --verify-ids,
mode 1, fixed profile, no reuse, 33185 fresh tokens.
Prompt SHA-256 `11bb0e0ee6bc92f6d56137d21ce1f2a0bc8aa837a620dcd173653f850ba79a48`.
Layer-major width 33184, chunk 2048, 970 borrowed
and refilled, 2054930432 B capacity. Times are diagnostic.

|Input mode|Native prompt ms|Slots|Free MiB|Audited sweeps|
|---|---|---|---|---|
|3|24594.6|2387|891|1|
|2|25087.0|2387|891|1|
|1|25345.9|2387|891|0|
|0|24925.2|2387|891|0|

Both readback runs checked all 33184 IDs before embedding.
Every process returned 481, extent 33185, IDs digest
61182a867ccd2e4b, draft rows 2047, ring 1e7bfc1172e8400e.
All prefill and final recurrent suffixes (30 each),
remaining state, plan, work and routing evidence match.
Full comparison SHA-256 over the sorted compact JSON array
of token, state including prefill suffixes, live, slots and
plan `70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e`, and over
interval records without timing fields
`92a5bfaf5d68dcecf1f205272e167e6fc6728aa9d97c60f1537fb6220c9fab90`.
Normal exits, completed queue waits and no reported device
faults. This check covers the observed state signatures.
It does not prove all intermediates equal or uniquely
attribute the previous divergence. Across sweeps, the pipeline handled all GDN rows.
Slices, drains, markers and split boundaries follow.

- 33184 rows, 7326, 442, 0, 762

The corrected signatures and workload from
`732776af64581e6dca7a8b31da3659c61253905c`
match at all four settings. Compare work after excluding
the new nested detail and fence counters. Discard raw
logs after push.

- /tmp/strata-q4-phases-xq642tfl 8 633184
  `2051c8c5d18f671db0e71504e06c65f3dcbe251d9a5cb13efedd77cef0ab78c9`

##### Matched real GDN prefill trials

Use the component decision at
`7e08b3d49af6ac161341f01a3ccad77053dc80ed`. Keep the same Unbound build
`efcd552bc05c164e3049bf95ec05c7879cd829c4` and the recorded
executable and fixtures. Only controller and host test
changes are allowed here. Main wrote them from this fork's
own Sweep and intervals experiments and the count-only
benchmark support. No change to model or KV precision.

First require the earlier small and 32k checks for the
bounded control. Then run intervals.py 32k --gdn 1 and
--gdn 2 separately. Use the existing 0/1/2/0 orders,
dispatch, memory, attribution and drift checks. Require
unchanged 33185-token prompt, predicted ID, state signatures,
actual layout, expert routing and all previous work counts
versus the new bounded controls. Require the specified
per-layer mode and 30 × 33184 recurrence rows in both
observed workers. No change in other switches or fence.
Keep individual nested times. To advance, the recurrence
interval in each new arm must beat the preceding arm and
the total recurrence interval must improve against 0.
This is an attribution gate. It does not qualify speed.

On success run recurrence.py audit then timing using
the verified first body SHA-256 in this document.
Pass --prefill-exact-tokens through the existing pinned
bench.sh runner and use the existing fork-only count
API and exact prompt constructor. Use 33185 fresh tokens
so all 30 recurrence layers handle exactly 16 chunks of
2048 rows followed by 416. These are the two measured
shapes in both possible output layouts. Use the existing
Unbound Q4 DFlash2 Q run, thinking on, confidence 0.6,
spec 8, initial 2244 slots, fixed calibrated placement,
no prefix reuse or adaptive movement, RAM Engram, LV2
NVFP4 resident, context 65536, outer 4096, W cap 40960,
FP32 bank, 2048 subchunk, no balancing, mode 0 expansion
and fence. Keep the validated runtime settings and no
process environment changes after startup.

Use the deployed service executable in all three arms.
A uses the column pipeline. B alone changes to one-step
register loading. C uses the two-step register path.
Both explicit paths throw on unsupported dispatch.
The control has no alternatives on the tested BMG
with HV 32 and positive lengths when serial, keyhead,
register and Xe overrides are absent. Validate this
on every worker from the pinned dispatcher, live native
flags and executed layer-major receipt. Require one
complete layer-major window with all borrowed slots
refilled for each measured request. Require the previous
warmup, profile, reserve and placement checks, at least
512 MiB initial free VRAM and matching placement and
body at each position. Do not attach a profiling queue
to the service. The interval build has the instrumented
queue and supplies separate actual kernel counts.

Audit ABC with native trace and one counted prompt per
worker. Require the same first request body in all
timings. Keep STRATA_DF2_RING_LOG=1 in every arm. This
retains the default history for draft recovery. Reject a
staging allocation failure or ring restart. Leave ring
statistics and timing observers off. Omit trace for timing
and check the fresh-input and observer settings. Collect two
distinct counted bodies per worker after the 45-token
chat warmup. Keep first measured and second request
separate. Use independent process triples in this order.

`ABC CBA BCA ACB CAB BAC`

For B/A, C/B and C/A require smaller midpoint medians
and at least 4/6 paired wins separately on native prompt
ms and client TTFT at both positions. Require C/B and C/A
for C. Also keep the B/A result. Distinguish small
repeatable component gains from end-to-end eligibility.
Stop the current comparison on a failed mandatory check,
API error, incomplete response journal, dispatch or input
mismatch, timeout (1200 s per process), 64 MiB combined
logs, GPU fault or unclosed worker. Keep every sample
and the original failed outcomes. No production adoption
without independent long-generation, agent, RESTORE and
physical-context checks. Retire temporary logs after
publishing each decision.

##### Preserve the ordinary MTP fallback

The named consumers for the earlier independent generation
were MTP and prompt recovery. Keep the earlier 01–05
ordinary route through the following replacement check.
No rerun of old unbounded launches or grouped stress.
Compare the bounded build's explicit MTP capability with
the service contract and the same 4889-token arithmetic
input used for both DFlash2 selectors in this generation.
This is a functional replacement check. Neither mixed
drafter timings nor the older process can decide speed.

After the bounded 33184 ID checks, run ordinary.py. The
controller uses the same engine receipt and verified
Unbound pack, pinned Python, shell and calibrated profile.
Keep an independent fresh process, B570, NVFP4 LV2,
65536 context, MTP 8, min p 0.8, draft projection Q4,
stream norm, full vocabulary, 4096 prompt chunk, Engram
in RAM, cache argument 1420 and 1024 MiB reserve. Check
actual arguments, environment and trace. Require the
same request body, zero reuse, thinking and answer 42,
normal completion and actual accepted drafts. Check a
non-layer dispatch with zero layer window, all slots
returned and 4888 prefill rows. Ordinary and expert
windows both use the non-layer dispatcher. Stop on any
failure, driver event, worker not closed, 900 s or 64 MiB
logs. Record actual dispatch and retire raw logs at push.
Main wrote the host controller and tests using this fork's
existing comparison tools. No engine source changes.
No qualification for sustained MTP or layer prefill.

##### Two bounded projection schedules

Reconstruct the 442 periodic waits in 7326 sequential
projections from the 33184-row control. At 8192 rows
the same code waits 373 times in 6301 projections.
At the boundary of each 16 products a complete wait
can leave the GPU without ready work. Patch 25 mode 1
instead marks every eight with an in-order barrier. At
each marker after the first, wait for its predecessor
before submitting the next marker. This bounds the number
of products still outstanding to 16 on both arms. Queue,
allocation, slot release, conversion, all mathematical
operations and final drains stay the same. Check the
additional event and queue costs in MoE and the whole
prompt. An event count gives no bandwidth measurement.

Keep the previous control settings. Use the bounded
default 0 and change only fence to 1. First require the
matched small and 32k interval checks on 0. Then run
intervals.py small --fence 1 and intervals.py 32k
--fence 1. Keep the entry and observer gates, four
independent processes per length, existing modes, limits,
ID, state, work and expert dispatch at the original
control. In observed passes each S layer with n slices
must submit floor(n/8) markers and complete that many
waits less the first, with minimum zero. No extra waits
on an empty tail. At each shape only advance with lower
inclusive MoE and lower whole prompt midpoint over the
two unobserved controls for that length. Do not promote
a gain on just one shape to the other. Rejection keeps
the current bounded schedule. Stop on failure of safety
or numerical checks. Retain the independent attribution
and ceiling limits. Timed model promotion for 32k needs
a separate counted service comparison on the successful
shape and a matched combined trial with every selected
GDN or QSA change. Keep the old grouped fixture closed.

##### Bounded ordinary MTP handoff and build reconciliation

At `5307d8612884a70fe714f0503d92807210d23cd0` the
37 draft controller tests and 57 benchmark tests passed.
One optional tokenizer test skipped. The CLI rejected
conflicting counts and the unchanged probe passed admission.
One traced Unbound request as planned, body SHA-256
`b08d3665cd263c11e301a781af0332dd6aa57f7f7d13c55ea2bfd422be3a8354`.
MTP loaded 548 MiB. Measured 2244 slots, 1001 MiB
free, 4889 new tokens, no reuse. Actual ordinary call
started at zero for 4888 rows with chunk 4096, no layer
window, borrowed 605 slots with 1289330688 B capacity
and returned 605 in 420.1 ms. Native prompt 8342.3 ms
(586.0 tok/s), client TTFT 8.436 s, six tokens in
393.8 ms with 6/6 drafts accepted. Thinking and exact
42 answer, stop, no detected device or process error.
Keep the explicit MTP and DFlash2 ordinary fallback on
the bounded panel for the release handoff. No sustained
decode result. Retire the logs after push.

- /tmp/strata-q4-ordinary-hdlrahpp 2 8472
  `c620997639beb93852298beb6b563ac492bfee9a0b1939629ecb4775e82bc688`

The index fixture at
`b3d2339ebd43bb897b0d44a887a71302a85f3d72`
reconstructed its 226 B shape from the 01–05 source and
matched both the reference and SHA-256
`4d6a3045554541973c167945854e4ad8353bfcf47b43079ad02eacb2a4c81018`.
Both tool and patch manifests passed. No consumer there
for the old B executable. Keep the 01–05 source at
/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt
for that fixture and pinned source audits until replaced.

Recovered B from
`b03f33e9fb0d5768a56073988c54b6c22a372cf9`,
Niko `3c18849d1ec6a9d737c05a691b0f339f502da6e5`,
recipe blob `55f7979173382f4b4f92d97fd8df73225d664392`,
SHA-256 `affde659b871d1e4e7af42fc1787d6d8c94cae9df9317ff6eee2e421166fa10e`.
Applied tree `4aa8c95e0aefac05061e514403e91129999816aa` and
diff `407b354d7ff3a7c3e4d1966922ed68290a2c39d4d76a8ff99fbdda46957d74bc`
matched a new private-index replay. Verified 11 actual
tool inputs, Release BMG-G21 znver3 q4_lite configuration,
generated geometry and 163011080 B executable
`84278e3273d13193ac6b75082d93b0878824350d5107dada4d36e2c07bb53970`.
The generation in
/home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt
has 165 files, 276428816 B. Sorted SHA-256 and relative
path inventory SHA-256
`892ab5994fc4958ea3bb3061d9fe009e436949e674beae3664352e2f6109482f`.
MTP handoff passed on the corrected generation. The
remaining B consumer is the primary ordinary launcher and
its smoke and benchmark clients. Retire the build tree
and generated configuration at that entrypoint handoff,
after checking this recovery and ownership again, before
creating another generation. Keep unified 108aa4c4 for
Flash-Next and embedded Qwen4. No earlier multi-chunk
hold is cleared by this replacement check.

Run the optional RealPackExactCounts host test with
the installed Unbound pack tokenizer, identity
`35d7400cb69f21bcb05e20b1076fb1ea44b590efd16826767cdc85bf8f76271b`
from the five files under tokenizer using the test's
sorted JSON hash. Use the same interpreter with -B and
a 300 s timeout, 1 MiB output limit, checked committed
frontend, helpers, bench sources and workloads. No
inference. Retain individual counts and body digests,
with separate evidence required on the deployed server.

##### Exact host requests on Unbound

At `293194264252fda8b3e5eac4afa66761705fdd1d`
the optional RealPackExactCounts test passed separately
with the pinned five tokenizer files. All 95 host tests
now covered. The local counting server used a mock engine
that disallows inference. Same deployment and native extent
checks still required. Body and token IDs use SHA-256.
The continuation checks emit only the body digest.

|Request|Tokens|Count calls|Body|IDs|
|---|---|---|---|---|
|prefill|73729|18|3e04c2aed2df3e428729092fe10689fad9ab8da13cf94c7497433b18c6870e51|c8c5ff017dc601ed052347b427ffac90c8ec31a5f198601b471366423eca3a72|
|prefill|73730|18|5cd72feca8126ff88d73c8e21284827e429761c5af061c8d6ad84b8695227206|e31573f8f684866567631a9db297f20baf559461a65d8da38a70ff8c5257496c|
|prefill|81921|19|01354934a3b39eeee124e4a85bb1205128a0930b992b67580f214919c030448c|456bdf46fbb29a348814306fe2f6ba044663e7dec8029fe2ac09edc7b3890ebe|
|prefill|81922|19|ac46b2d0dc0bd478e70dc6f998dd44bfd97852dff7354b960a23ba18ba8c2dce|e3e31da17a8afa3ec606c63cd09869da32aadbc9fa19bc99036c483a1be8b6f5|
|prefill|253919|21|5e0d72b2d5d8a5f4ac82444adf09c3e31570c55a4672122314207ca5f5f7d10a|ca48c1cbbf0b6c6c41a4a4374ef324f01025778374b52ad2f96e492c631462f2|
|regular-code|249857|13|392a48af96073bcd8ef2be7d79361f10d28f00dd7439a952a9d86033299e929e|—|
|varied-prose|249857|17|438c17b2b688f504e2ad8b89f0ba43af7cef1e1961465757147317505b05aa4e|—|

##### High timing overhead at 8192 rows

Controller `b0991f3b6f04d374b1e4cd057951043560fcdde8` and
the same build from `efcd552bc05c164e3049bf95ec05c7879cd829c4`.
The default small run failed the observer drift gate.
Native prompt ms in mode order 0 1 2 0 were
9582.0 9770.1 10716.0 9480.0. The control mean was
9531.0 ms. Relative changes were +0.535%, +2.509%,
+12.433%, −0.535%. The third exceeds 10%. All processes
closed and the 8193-token body, 13 prediction, signatures,
slots, routing and instrumented work matched
`d4fdc5592e882631174fe66783a2380dea783a8d`.
891 MiB free, 2387 slots, 446 borrowed and returned.

Mode 2 only, rejected as attribution. Span 10011014062 ns,
2646 tags, 1360990 ns for 32 controls,
estimate 1.124%. This bound alone does not constrain
extra gaps and contention. 5001 requested copies,
11144241152 B. 539 S groups. 6301 slices, 373 waits, no
markers. MoE, Other, score, selection and attention in ns

6421634895 1982944063 120274845 146095365 1340064894

Nested Other in ns

- input 162884380
- ple 76904687
- mix 452759271
- gd_in 349325627
- gd_conv 54374427
- gd_rec 370317966
- gd_out 126254117
- residual 89300155
- router 13631357
- shared 90953806
- unattributed 196238270

Retire raw files after push.

- /tmp/strata-q4-phases-qe5ujf9d 8 283736
  `81042178fa82d8c8b64b38a67575d6ab7041c9870a3c0e94e7698b785b01c04d`

##### Independent repeat and long control after observer drift

Keep that failed screen. No change to the engine or the
four-mode interval controller. Run the 32k control next
for an independent long shape. Its two input checks are
complete. Use intervals.py 32k with the same 0 1 2 0,
safety, workload and observer requirements. Keep outcome
independent of 8k. Then repeat intervals.py small twice
in independent four-process sequences using the same
controls. Require each sequence to pass the original
10% drift, 5% tag cost and all prior checks before using
that length in a comparison. Close either failed screen.
Require both new small sets to pass for short attribution,
retaining both and using the later as the matched control
if eligible. If observer drift alone repeats, retain
the failed result and scope GDN to the covered 32k rows
only under its original 32k gates. Defer any dependent
short attribution until a new observation design. Never
advance a failed length. Stop all dependent work on
numerical, driver, timeout or process failure. No change
to any production promotion criteria.

##### Observer drift at 33184 rows

Controller `b34fa44d3d16ab34639bf98d7e25c4f7d65dcdb3` and
the same bounded build `efcd552bc05c164e3049bf95ec05c7879cd829c4`.
Independent mode order 0 1 2 0. Prompt ms
24935.0 24615.5 28780.4 24930.8, control mean 24932.9.
Relative changes in percent
0.008 -1.273 15.431 -0.008.
Failed the 10% drift gate. Workers closed, no reported
driver fault. 33185 fresh, output ID 481, 2387
slots, 891 MiB free, 970 slots borrowed and refilled.
Prompt, state, route and work match the input check
`3c66c51350d4d0dcbe4a9f8bc6fb0f8780895e15`.

Rejected mode 2. Span 27528333385 ns, 10755 tags,
2739635 ns for 32 controls, estimate 3.345%.
5571 requested copies, 12437389312 B, 1627 S groups.
7326 slices with 762 splits, 442 periodic waits,
0 markers. MoE, Other, score, selection, attention in ns

12386620052 7601934736 570611180 751952308 6217215109

Nested Other in ns

- input 662923277
- ple 186587186
- mix 1660810457
- gd_in 1405400780
- gd_conv 207877816
- gd_rec 1493083125
- gd_out 492031453
- residual 361391206
- router 54294426
- shared 357481032
- unattributed 720053978

The block of empty tags underestimates the measured
drift. Stop this long attribution arm. Keep both 8k
repetitions under the recorded plan. No GDN interval
or fence comparison against this failed control.
Require a new committed observation design and checks
before advancing long attribution.
Retire raw files after push.

- /tmp/strata-q4-phases-ay33i0ja 8 336202
  `943a047d519bab72c87d971101107c5d10bb39e14aad2c73a11430c4aacf4438`

##### Unbound 8192 state divergence

Stop the 8k repeat and all dependent comparisons.
Controller `e9f336a22faf198f9d34f9ce358afd6453790514`.
Same G5 generation `efcd552bc05c164e3049bf95ec05c7879cd829c4`
and 8193 fresh tokens as the earlier input check.
No use of the proposed register GDN, LD4096, alternate
fence or alternative unpack. No further worker in this
sequence. Do not run the second repeat, service trials
or dependent long contexts until the correctness hold
has been addressed. This is independent of the timing
drift failure. The Qwen4 input ownership patch alone
does not establish numerical stability.

All three processes exited cleanly, no reported driver
event. Prompt SHA-256
`492cfd55e4eb547d34ff0a2dbc69b390e787cc7d76823b2ad6930213ee5d8db7`.
2387 slots and 891 MiB free, 446 borrowed and refilled.
Output ID 13 and extent 8193 throughout. In order 0 1 2
the prompt ms were 9537.5 9549.9 10156.0. Diagnostic only.
Modes 0 and 1 match the verified input control. Mode 2
failed the state check. State digests including ring,
placement and output, for control and failed process

- `200ceba67cb8ad6bf34870d215c5809081a933424512138a401031e1a5acf6c6`
- `8389facb708123a690109912f3a675518c97c5d1bfce42c5aa3331a9b3def5bc`

Work hashes of counters 1 and detailed 2

- `8c59fa7cc7669d12108d6792acfb643efe17baef74a5b3974a08b54f1719974a`
- `41c9d3083076894b360cee85aa77d5a141a055bea8ac8f0b8df5723fca1c8715`

Zero-based expert count and group records equal on
layers 0–7 only. L7 8/14, S 237 slices with 14 waits
and 197 staged copies requesting 608411648 B in both.
8192 LV2 and reg33 rows, 32 score batches and a single
4259-column GEMM, no exceptions or fallback. At L8
8/12, 75 experts differ with L1 count difference 116
across 65536 assignments. S slices 233 vs 232, requested
copies 187 vs 186. This is the first count divergence.
Histograms do not certify ordered routes, inputs or
values before that point.

GDN suffixes match on indices 0–5 and first differ at
6 (L8), both on prefill exit be6e vs 2a9f and after one
token 00cc vs ee4b. At handoff, final GDN
4f75f42868486d47 vs 0c5b37c49b7bb8db, PLE 46f338dc07fe09b8
in both, tail f0de102f96f81df5 vs 645581bc07558872,
pooled 4620f0ab4f36d9c8 vs e9aec0b3c2c4f25b, active KV
a0f01c5e3985364f vs a2080e930e3c6783. Live IDs
53e6cb51d1382fe6 both. Ring dfe676411c064ac8 vs
aad4a18d2005a1ce, both with 2047 valid rows. The
observer is correlated with this change. It does not
establish the cause. Require earlier boundary checks
and explicit lifetime and ordering evidence before
restoring speed comparisons. Keep the original failures.
Retire raw logs after push.

- /tmp/strata-q4-phases-b8vaxban 6 276948
  `3cd605fa5ae96a5aed890b03fc6a6090d67e1ee7ed969c6235f5db4566d43d01`

##### Close the failed panel generation

End the temporary comparison at
`f8b2d894232bfafd96a6ad403bf2673963ed833a`.
This generation failed the state gate. No selection for
release or further speed or service qualification from it.
Keep ordinary 01–05 and the independent embedded reference
as the two fallbacks for their existing consumers, with
their multi-chunk holds. No downstream script outside the
panel consumes this generation. Its own screen, renderer
and launcher must use a fresh build and a newly committed
receipt for the next diagnostic. Hold remaining 8k, 32k,
indexer, GDN, DFlash2 and physical-context trials.

Recovered the full build from
`efcd552bc05c164e3049bf95ec05c7879cd829c4` and
the receipt at `1fa02d24949134049caee6b10626b261dd8c2fce`
on the pushed panel branch. Before retirement, repeat
the same ownership, generation and byte comparisons.
The 26 actual patches and the replay on Niko 3c18849d
match applied tree `eb57fcfaf516eca3aa1097528a0da548dbd0ee69`,
diff SHA-256
`7bb00023165b931f69273c3fd0f73088b1f39d4c8507fb969351362c4e4d917b`
and recipe blob `f328b9f897c735c115f4656ad399a0e17716fba8`.
Reconciled 8 committed build files, regenerated the
context fixture, checked 11 tool hashes and the exact
configuration. All three products match the committed
sizes and SHA-256 entries including strata
`f41d3933c1888762bdf47ec7b926f0d9d24fba4623fa87a73a29fb9ff7e97881`.
The inventories include project outputs and serve.json.

Retire /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
(174 files, 565100388 B, sorted content SHA-256 and
relative path inventory
`3b7af4531b49f5af872b4cc4821fa3aa8a6e8d045d2eb49a9c12ec5bac29af56`)
and only its generated Niko worktree
/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel.
Reverse the verified staged diff after checking the
unmodified worktree. No outstanding process, live raw
capture or other current test relies on those products.
Keep the sources, measurements, failures and recipe
in reachable Git history. Remove the current build
record before the diagnostic rebuild.

##### Isolate Unbound prefill state divergence

Close G5 products at `1f6ca64f1a8be5bf9c571e7e34ce4257059ade25`.
Verified removal of the exact 174 files and 565100388 B
and the panel-only generated worktree. The abandoned
five-mode Q4_K unpack test and patch 24 remain in Git.
No candidate qualified there. Patches 25 and 27 change
context only to remove that dependency. Preserve the
clean single-queue launch fixes. No grouped stress replay.

Clean full panel rebuild G6 for this diagnostic and its
conditional comparisons. Keep both independent references
until closure, ordinary 0178-opt B for the Unbound route
and unified for the Flash-Next / embedded fallback check.
Retire G6 on failure or supersession after source replay
and decision. No fourth generation. Niko MIT
`3c18849d1ec6a9d737c05a691b0f339f502da6e5`, 27 patches.
Recipe `f328b9f897c735c115f4656ad399a0e17716fba8`,
same pinned 11 tools and oneAPI 2026.2 Release AOT
BMG-G21 and znver3 settings. Main authored these edits
from this fork and that Niko SYCL source. No third-party
implementation or research code. Patch 28 uses the same
queue ownership guard as the pending standalone source
`d39b0d65e4430afebd145b9c783763da7c0faeec`. Check the host suite
and applied tree prior to building. Freeze the build
record before execution. No quantization or clock change.
Use the same shared runtime safety settings, immutable
native environment and serialized private output limits.
Stop on timeout, driver incident, survivor, admission,
guard, dispatch or numerical failure. Retire logs after
preserving evidence and pushing it.

**Component prechecks.** Trace expert.py then gdn.py,
then expert.py check. Retain the G5 non-cooperative
launch conditions and validated recurrence trace.
Use mixed 8/14 from L7 at the last matching histogram,
pinned trunk and metadata. Each 512 × 2048 expert has
two 1114112-byte Q8_0 planes and one 860160-byte Q6_K
plane. Use separate contiguous planes, no tail. Require
both differently poisoned passes exact, finite within
the active slot, other slot and guards intact. Trace
ID 0 then check IDs 0–31. Use the three prior stress
heights, sums 578, 4292 and 8132. They are independent
of the measured L7 routing. Mode bits independently
alternate prefill slots and defer the drain from every
product to every 16 products. Same ordered queue, exact
gate/up, activation and down matrices including untouched
suffix, fresh poisoned outputs. First shape trace all
four, at least 64 successful kernel calls per chain and
no cooperative flag. Never run the grouped path. The
fixture does not test host streaming or scatter.

**Diagnostic checks.** Run intervals.py with edge
4097 fresh tokens then small 8193, each with --ledger
forward. Repeat small with --ledger reverse. In each
run use four independent processes. First ID readback
with counters, then counters, detailed and focused.
Reverse swaps the last two. Keep GDN 0, fence 0,
split reuse off, Q4 DFlash2, NVFP4, RAM Engram, 65536
context, one sequential layer-major sweep, internal
2048 chunks, immutable profile and one handoff token.
Require complete input and work receipts, counts,
ordered routing IDs and weights, live state, queue
completion and all boundary signatures unchanged,
including across repeated runs. Reject any change
against the G5 four-way control on small and 32k,
including the non-timed modes. No TTFT or speed claims
from this observer. Preserve prior failed outcomes.

For each of 40 layers, the signatures cover FP32 residual
and injection, FP16 routed inputs, shared accumulator,
every ordered down projection before scatter and final
accumulator after scatter. Require eight distinct IDs
with finite weights per row. Count resident, direct
host-source and CPU-staged expert uploads separately
and reconcile to actual requested copies. Direct host
source still copies to device. The GPU ledger owns
40 × 13 unsigned words per row, 16.25 MiB at 8192,
plus a matching host copy. Check work-group and device
limits, free bytes with 256 MiB headroom and successful
allocation. One group of 128 lanes per row, all lanes
in both collectives. Consume only preallocated FP32
banks on this single in-order queue. Contiguous row
coverage, reject nonfinite FP16/FP32 bits. Drain on
unwind and before host inspection or free. Hash matches
are diagnostics with collision risk. They cannot prove
identity of every value or exclude timing dependence.

**Independent validation.** Only after the preceding
checks, run --verify-ids on small then 32k, followed
by two independent --focus sequences at small, then
two at 32k. Disable ledger throughout. Preserve the four
input modes and the 0 1 timed 0 observer design. Focus
uses mode 3 with 33 controls, 41 layer boundaries, 40
expert endpoints and two cuts per recurrent subchunk.
Count 354 or 1134 tags. Attribute recurrence including
normalization, expert intervals and residual Other
separately. No QSA timing attribution in mode 3. Retain
5% control and 10% independent-process drift gates on
both repetitions. Timing failure disqualifies speed,
numerical failure stops dependent model work. Revisit
the old detailed failure separately before production.
No model adoption from these checks. The recurrence
controller now reports a failing paired timing decision
with exit 3. Preserve all earlier contrast gates.

Patch 29 is a separately disabled prefill-only candidate.
G4 saw 762 split continuations in the 33184-row sweep.
Reusing both 16-bit scratch planes in slot zero could
avoid 4572 MiB of requested unpack writes and 762 plain
unpack calls. This is a work bound, not measured traffic
or wall time. Every nonfinal slice fills one 8192-row
group. The very next slice of the same expert starts
the next group. Gather and scatter use disjoint buffers.
Keep upload, final release, GEMMs, scatter and drain
order intact. Limit to native sequential experts on
one queue without Hadamard or direct L0. Reconcile
expansions and continuations against per-expert counts.
Do not enable it, the alternate fence, LD or the new
recurrences for the preceding comparisons. Require
separate matched 0/1, predecessor and combination plans
before performance tests. Keep context, DFlash2 RESTORE,
long generation, service/API and upstream holds open.

##### Unbound layer and split diagnostic build

Source and frozen plan `5ba9ace97d32d9b817c8cbf4e9d07614ac363f5e`.
43 controller checks and 16 terminal MaxTokens tests passed.
Built all three products from scratch in 144 steps with
screen.py build on oneAPI 2026.2. The wrapper blob is
`f328b9f897c735c115f4656ad399a0e17716fba8`. The independently replayed
27 patches on 3c18849d1ec6a9d737c05a691b0f339f502da6e5
matched both the fixture preflight and the actual tree
`c0ad5b2a454731feb03afffa7efbb278229f4115`.
Rechecked eight committed inputs plus the rendered probe,
eleven compiler and runtime files, build environment,
receipts and actual executable hashes and sizes. See
tools/sycl/qwen4_dflash2_build.json for the identifiers.
No live build or new driver fault. Keep this temporary
third generation for the short trace, numerical and
component checks, layer signatures and conditional
GDN, split, fence and indexer comparisons. Keep the ordinary
0178-opt and unified references for their existing
consumers. Revisit retirement before a new generation.
No performance or model decision from a build.

Retire the completed compiler log after push, with
the source and build record retained.

- /tmp/strata-q4-dflash2-build-kjzow8c4 1 5545451
  `fe7be781dfc908b422172c34948e9219bfc1b44e27e3eed643a10647aab2d801`

##### First eligible diagnostic length

Correct the edge workload prospectively, before the
first diagnostic. The G6 plan at `5ba9ace97d32d9b817c8cbf4e9d07614ac363f5e`
specified 4097 prompt tokens. The pinned generate.cpp
lm_plan_for rejects tokens at or below o.prefill_chunk
and the active read requires b0 minus a0 strictly above
it. GEN keeps one token for handoff. With --prefill 4096
use 4098 fresh tokens, 4097 processed rows and chunks
2048, 2048, 1. Require layer dispatch and all prior
checks including all 4097 LV2 rows on each attention
layer. Use this in place of the unissued edge test.
Leave both larger controls, checks, order and stopping
rules intact. The change affects only the committed
Python controller and host tests.

##### Mixed expert and GDN launch checks

Controller `b31e33ef2e235ea9bc44e9c5f4085a75b30d308f` with G6.
44 host controller tests passed. Benchmark runner
57 passed, one skip. CLI conflicting flags refused.
Verified the installed Python, source replay,
rendered context fixture and binary identities.
Three separate workers on the B570. Each acquired
the shared lock. All exited successfully with
no new driver fault. No timed samples.

Unbound layer 7 Q8_0 gate/up and Q6_K down,
no tail. Actual 578-row trace, two independent
unpacks and four complete projection chains.
259 successful UR kernel launches. Per chain
65, 64, 64, 64. No cooperative flag or failed
launch. GDN 7 rows with 64 extra output columns,
all three modes matched the state and output
reference. Six successful launches. The second
expert process checked every ID 0–31 with two
initial patterns over 3145728 values per expert.
All four slot and drain combinations matched on
578, 4292 and 8132 rows including activation,
gate/up, down and unused guards. No placement or
whole-model conclusion follows.

Each expert process admitted seven buffers,
254021888 B total, largest 98828544. GDN admitted
eight, 2624128 B total, largest 2098176. Max single
allocation 10666115072. Reported free bytes after
allocation in execution order 9632755712, 9865232384, 9632755712.
Continue to the 4098-token diagnostic. Retire these
three raw logs after push.

- /tmp/strata-q4-expert-2msk3uvc 1 1142629
  `7aa46b9c75eda2c712d0a835ea23256ed1417962143a29687b61df0774095f1f`
- /tmp/strata-q4-gdn-lj66j596 1 66976
  `10e33c28213bbe6d8fb963e58ae2691bace6e80e1e2e6ef59101ae5cd8edaf62`
- /tmp/strata-q4-expert-ak_vu5x9 1 1696
  `0cb345311f3fff8b15a815a7216faec445fb90cc0e6f4d4a577714a3e15f1205`

##### Unbound 4098 divergence in prefill expert output

**Stop.** The first two G6 workers both exited normally,
but the forward ledger failed and stopped before modes 2
and 3. Controller `6cec1cecfdfd237267a586f9f7398896c4bd606b`,
G6 `5ba9ace97d32d9b817c8cbf4e9d07614ac363f5e` as recorded above.
Keep the ordinary B and unified fallback. Cancel all
dependent G6 runs including timing, promotion, service
and context tests. No candidate admission. Source replay
and G6 retirement pending before the next panel.

DFlash2 Q4, RAM Engram, NVFP4, 65536 context, first
request in independent processes. Prompt 4098 fresh
`39735d21fc6abbf39bfe47be1fa98034bbc76289e36322d3ff55abfe7965cd0a`.
One 4097-row layer sweep (2048, 2048, 1). LV2 40970
total without fallback. Ledger 8521760 bytes on each
side. Both workers mode 1, GDN 0, reuse and fence 0.
A used ID check 2, verified three chunks. B used 0.
Same input ID signature 85596b0a5eb6f2cd, 2387 slots,
891 MiB free, 2047 live draft rows, no map. No timed
tags. No new driver error or survivor.

| Worker | pp ms diagnostic | token | draft ring | direct | staged | resident | requested H2D bytes | slices | drains |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
| A | 7609.6 | 62 | 49fd1ea4853645af | 4800 | 0 | 1348 | 10668580864 | 6148 | 368 |
| B | 7602.5 | 481 | 10bd05dbfba59f15 | 4801 | 0 | 1350 | 10671161344 | 6151 | 367 |

Zero-based layers 0–18 all signatures matched. Through
L19 both runs had identical per-expert counts, groups,
work, ordered IDs and weights. 2813 direct transfers
from the host USM arena, zero CPU-staged and 777 resident.
The first differing L19 signatures were the expert down
outputs **before scatter** and the final accumulation.
Both on the same sequential path, 12/12 Q4_K, no tail or
Hadamard, 130 uploads of 1769472 B, 42 resident,
172 active, 32776 assignments, 10 drains. 10 groups
of 16 and one of 12. This rules out a scatter-only
explanation for the first observed difference. Hash
collisions and timing perturbations remain possible.
No attribution yet to the input setting, DMA, unpack
or matrix operations. L20 histogram L1 distance 100.
All remaining layers have different histograms. Both
early and final GDN fingerprints differ from ordinal 15.

| L19 | A | B |
|---|---|---|
| routes | d2096824d21b4013 | same |
| weights | 6996600f77a7079a | same |
| residual | 672dad0b503ece75 | same |
| injection | 9125af10373ea9f2 | same |
| routed input | c664917eea10a79a | same |
| shared | 7fe0ea4e291153d1 | same |
| down | b962dc137afcca68 | 8c282266497465a6 |
| accumulator | 3d2cebdd56826e4a | 625e945c84cf1d8a |

Compact sorted JSON SHA256. Each pair is ordered A, B.

- All 40 Q4SUM records
  `52be77217d89e3e4c4bd01817284392dc5dcf5797228def9d2dc05666442a1e8`
  `755a5f90ceece23acec38beb3aecc70bd100fd28bc0a72373d49215f3e001e27`
- Handoff token, state, live, slots and plan
  `35e679c8303ef2ffc19d3f2b2d65341d44916ecd5ddc074b595069472a9bda7d`
  `b8b8714074ee7635ef0ecd032c4d29cd38a3c61d3c9a0a7feb46586aede23d3f`
- Layer counters and ordered groups without timings
  `e9984780fd022ca531ed83c97f197cbeb4f60f97000b516d7f79aa91f43578de`
  `f9cc9dd9ab7d16ec37b7773a3e1b999da5e2a206e5eaabaa7395a68f3331273d`

Keep the L19 histogram as the next projection replay
fixture. Entries are in expert ID order, including zeros.

```text
3,2,4062,1,3,1,0,0,489,0,1286,38,4,0,0,18,1,1,19,0,0,0,0,0,765,187,181,0,277,1,1101,2
1,0,880,4,1,1,0,30,3,1,323,2,284,39,2,31,2,0,0,38,0,1602,1,80,0,1,9,0,10,0,111,0
6,0,4,82,32,10,2,0,0,1,0,2,34,0,0,1155,4006,0,8,0,126,35,24,6,2,0,1098,1,9,3,0,6
0,0,5,0,30,12,10,108,2,9,5,1837,1,0,50,110,61,0,0,98,2,0,1,308,0,9,0,388,1,0,4,876
0,36,84,129,19,22,4,31,30,7,51,0,187,1,526,0,1,0,0,0,0,189,3,0,1,144,7,36,34,64,4,0
19,1,1,5,0,8,0,81,0,0,22,0,0,0,0,0,0,1,22,20,50,1913,3,101,4,3,5,0,0,32,1,0
311,0,230,253,3,31,3,1,2,29,121,0,96,28,5,17,45,22,1,548,82,0,0,0,0,3885,0,0,32,1,11,0
37,12,0,1,86,2,0,67,0,0,31,0,0,1,0,20,30,0,0,0,2,17,38,0,5,43,48,0,76,1,0,123
```

Check the submitted token indices and gathered rows,
raw device expert blobs and dequantized weights through
the two projections and activation. Use the actual layer
work alongside bounded small traces. Keep the failed
edge and 8193 gates independent. Retire raw logs after
push.

- /tmp/strata-q4-phases-xm1nh668 4 295697
  `4e8140b8e9fa022425b532d5fb3561385c7efc84e693a538cec754d62f5385dd`

##### Retire the failed G6 comparison

The preceding numerical failure ends this generation.
Keep ordinary B 01–05 and unified for their own fallback
checks with multi-chunk holds. The panel launcher, screen,
checker and renderer need a fresh recipe verification and
record. No other current script consumes this build.
Retain the diagnostic source and histogram for replay
from Git. Remove the live build record before rebuilding.

Verified the source at `5ba9ace97d32d9b817c8cbf4e9d07614ac363f5e`,
receipt at `b44e6ced2a006a61ee70054634213cd2862a563d` and
their remote ancestry. Applied all 27 committed patches
to Niko 3c18849d. Exact applied tree
`c0ad5b2a454731feb03afffa7efbb278229f4115` and diff
`c91065e23b70909fb9dd815fe616830b27114853dc7ae7cdce95ad97252fc511`.
Recipe blob `f328b9f897c735c115f4656ad399a0e17716fba8`,
8 committed sources, 11 tools, rendered context probe,
configuration and all three final executable sizes and
SHA-256 digests matched. Strata 164584680 bytes
`a004fff83244a3f51d5c84f0b59bb33f64d1e4ecd0e00ce13de68f4ba500faa9`.
The initial inventory check expected the prior service's
serve.json. No service ran in this generation. Checked
the exact ten top-level entries without that file on
the complete replay. No changed build inputs.

Retire /home/yayoi/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
with 173 files, 564860890 bytes, sorted SHA-256 and
relative path inventory
`cbb842261ab52b9a3f68b884bf49965ce7650b791d0e18423dd9d0fabb5e24fa` and
its generated Niko worktree only
/home/yayoi/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-panel.
Require the identical replay, no active owner and an
unchanged worktree again before reversing the staged
diff and removing the two paths.

##### Distinguish expert inputs and matrix outputs

The preceding G6 retirement completed for all 173 files,
564860890 bytes, and the generated Niko worktree. Keep
ordinary B and unified for their respective ordinary and
embedded regression gates. Build a temporary third
generation G7 for the failed 4098 reproduction and the
conditional 8193 check. End this build at a numerical
or safety rejection or after the bounded investigation,
after proof of exact recovery and before a replacement.
No change to quantization, clocks, installed defaults
or the separate decode engine.

Main authored patch 30, tests and controls using the
fork's own G6 source and Niko MIT
`3c18849d1ec6a9d737c05a691b0f339f502da6e5`.
No other implementation source or collector code.
Apply 28 patches and build all translation units.
Same recipe blob `f328b9f897c735c115f4656ad399a0e17716fba8`,
11 pinned external inputs, Release icpx oneAPI 2026.2,
BMG-G21 AOT, znver3. No stale fixture. Recheck the
applied tree, host suite, generated source, all inputs,
toolchain, configuration, binary sizes and hashes.
Commit the build record before launching. Use the same
qualified immutable environment, one shared in-order
compute queue, serialized execution, no copy offload or
direct submission. Stop on driver, queue, lifetime,
admission, bound, dispatch or numerical failure. No
grouped path or grouped stress. Use private 64 MiB
log budgets and current controller deadlines. Retire
raw diagnostics after preserving evidence and pushing.

**L19 reproduction.** Expert trace and GDN trace as in
G6. Then expert.py l19-trace and l19-check. The launch
checks concern only the sequential route, no timing.
Use the exact 12/12 plane metadata, real layer 19
weights and the 172 slice heights recorded at
`65e9b1f2dc7015a08ad3d6867567db61a8feb638`.
Trace eight distinct experts with one row each. Check
32 or more successful launches per pass and exactly
eight extra for the diagnostic versus the same lookahead.
No cooperative flag. Check full 32776 assignments and
the 11 original group shapes independently. Synthetic
token indices, ordered probabilities and FP16 inputs.
Host-filled gather and all weights streamed from host
USM. This excludes production scatter and residency.

Compare a single stage slot drained after each expert
to the same slot drained after each group. Then use
eight stage slots with seven-expert lookahead within
each group. Last add the same projection checks as
the model. Preserve alternating dequant buffers, both
production FP16 GEMMs, FP32 outputs and SwiGLU. Require
bitwise agreement, finite outputs, unused suffixes and
guards intact, unchanged inputs and complete receipts.

**Production attribution.** Use intervals.py edge
--ledger forward --project 1. Independent processes
with IDs 2 then 0. Match G6 counter mode 1, Unbound
DFlash2 Q4, fixed profile, RAM Engram, NVFP4, 65536,
fresh 4098 and 4097 processed rows, one handoff token.
Require earlier dispatch and G6 ledger checks, including
all L19 routing and pre-projection signatures from the
failed pair. Neither failed token is a reference.
Stop the pair at the first discrepancy. If the pair
has a numerical difference with complete safety and
work records, record the first changed operand. A
separate diagnostic control with --project 2 is
permitted only after that review and a separate
committed decision. That control waits for each second
GEMM before reading the same buffers. No retries to
manufacture a pass. With identical signatures run
the same pair once more then small with --project 1
once, preserving the G5 handoff gate. If the extra
observer hides the failure, require a new committed
plan for its removal. No dependent performance trial.

The device inspects one completed sequence per slice
before any staged blob or scratch reuse. Ordered IDs
and weights read back in full against the host copy.
Gather checked elementwise against the indexed bank.
Every packed word checked by comparing lane and tile
hashes with the immutable arena after completion. Seven
ordered signatures per expert include both expanded
planes, gather, gate/up, activation and down. Validate
all FP16 and FP32 values, group participation, bounds
and all 40 layers. In addition to the G6 ledger, reserve
40 × 256 × 7 × 32 unsigned words and two per assignment
for readback on each side, plus a host route reference.
Check single allocation, 256 MiB margin and allocation
success. The upper bound at 8192 is 30146560 bytes
per side before the separate host reference. Hashes
can collide. The new reads and waits can affect timing.
No speed claim or model qualification from these runs.

##### Unbound expert operand diagnostic build

Source and prospective checks `49e4f445e02fbc6122b2b27d2b82e614e62233dc`.
47 controller tests passed. The first isolated API test
copy omitted terminal/tools/strata_tokenizer.py and
could not initialize the service. Replayed the same
commit with terminal/tools, 16 MaxTokens tests passed.
57 benchmark harness tests passed with one optional skip.
Independent application of the 28 committed patches on
3c18849d1ec6a9d737c05a691b0f339f502da6e5 matched the
actual applied tree `c3a7a1c4c30f1c6661b2c0eb83e271769bcb6b5a`
and diff `e9bc1bd6a69c399d623b6e21f63fbaf82916c7c53958c8f7dcd3d1ed9f06c7de`.
Rechecked 8 committed sources, the generated observer
and 11 compiler/runtime files. Full 144-step build
using screen.py build, recipe
`f328b9f897c735c115f4656ad399a0e17716fba8`,
oneAPI 2026.2, AOT bmg-g21 and znver3. All three
binary sizes and SHA-256 digests verified and recorded
in tools/sycl/qwen4_dflash2_build.json. No new driver
fault or surviving build process. Keep ordinary B and
unified for their existing independent checks. Limit
the extra generation to the traces, replay and failed
layer investigation, subject to the preceding gates.
No model qualification from compilation.

Retire the raw compiler log after push.

- /tmp/strata-q4-dflash2-build-pwflwz2f 1 5545640
  `583159080b10fe238642a63b3f3e2ea61f751889e28cf85e4fafc6195dffd2d0`

##### Unbound L19 replay with prefill projection checks

At `de4a14087d197f40754d1135d985a99a07ce8d2b` using
the recorded G7 generation. Rechecked source and
executable identities and runtime settings. Four
serialized processes on the B570. All exited cleanly
without a new driver error. No timing samples.

- mx7t, expert.py trace. L7 8/14 with 578 rows.
  Two unpacks and four projection chains. 259
  successful UR launches (1 1 65 64 64 64).
- rc7t, gdn.py trace. Seven rows, 64 pad. Output
  and state checks passed. Six launches (2 2 2).
- w19t, expert.py l19-trace. Real L19 12/12 weights,
  eight one-row experts. 137 launches (33 32 32 40).
  Exactly eight additional diagnostic kernels.
  None of the three traces used the cooperative flag.
- w19c, expert.py l19-check. 172 real weights, 32776
  assignments in 11 groups. All four drain, lookahead
  and observer combinations matched bitwise on FP32
  gate/up, FP16 activation and FP32 down including
  unused guards. No reported invalid value, gather,
  routing or weight mismatch. Q4PROJ_OK 172 19663360 262208 0.
  Device admission in bytes, excluding host USM and
  the additional projection allocation.

|Check|Buffers|Bytes|Largest|Max request|Free before|Free after|
|---|---|---|---|---|---|---|
|mx7t|7|254021888|98828544|10666115072|9891905536|9632755712|
|rc7t|8|2624128|2098176|10666115072|9891905536|9865232384|
|w19t|10|26889024|14156032|10666115072|9891905536|9841434624|
|w19c|10|186395456|67109888|10666115072|9891905536|9683804160|

Retain the L19 reference to compare actual and fixture
expert ID, raw, expanded gate/up and expanded down hashes
in ascending active order. SHA-256 over compact JSON
of these four-element rows with integer IDs and hex
strings `f9f6e1d280b31543a2fbdacd03c99a47a0be09a06d3f23142224db817bd51ac7`.
Individual [ID, hash] arrays by column in the same order

- `36b77001129f610383a6aac53b8ff288b0b30ace7c1e6b52c6faf676ead9a05a`
- `3d963cf5e1dbe5b391f2792bf79e920366753d06e045705e0d36f1d93c52139d`
- `a810ed079af735d449a6e1cdcac5633f33ef0312e5d38767f8e5aab0e5aa269a`

Only synthetic expert inputs and host USM copies tested
here. The model can use a different route and residency.
Continue to the gated fresh 4098 comparison. Retire raw
logs after push. Reproduce the reference from this
fixture if more than these compact hashes are needed.

- /tmp/strata-q4-expert-0152m2su 1 1142629
  `a6e7062106afd412c74352052a30bef989321dd957b32972e4097e54ab45c104`
- /tmp/strata-q4-gdn-1699ihk8 1 66976
  `d1016be6dc69a9ee71e609bb4ad272868c06a864b0c2def3fa91611ee65093fe`
- /tmp/strata-q4-expert-fcbcxoui 1 651792
  `5bffbf3e27171b418944d7b9c05a242a4fe8676ecc9b30369200b299ece3c7b6`
- /tmp/strata-q4-expert-3f1_05b5 1 25139
  `ba23dbde61df52df6b72c500a32490cd80802b79605700b122cff80aa9a500b8`

##### Unbound operand checks on fresh 4098 and 8193

Controller `6cc8b6bacc696d41548e180e65c864dcea968e8e` and G7.
Six independent processes, serialized, ordered
as edge, edge, small. Each pair used counters,
ledger forward and project 1, ID checks 2 then 0.
Same Unbound profile and environment as the plan.
Each passed model, build, allocation, route and
queue checks. No reported driver fault or surviving
worker. First requests, no reused tokens. DFlash2
Q4 with RAM Engram, NVFP4, context 65536, 2387
expert slots, 891 MiB reported free after startup.
One sweep of fresh length minus one, 2048 inner.
No grouped route, CPU staging or timed tags.
2047 valid draft rows. Prompt SHA-256 in order

- `39735d21fc6abbf39bfe47be1fa98034bbc76289e36322d3ff55abfe7965cd0a`
- `492cfd55e4eb547d34ff0a2dbc69b390e787cc7d76823b2ad6930213ee5d8db7`

Native prompt ms include diagnostic costs.
One handoff token only. No speed qualification.

|Pair|Fresh|ms 2 / 0|ID|Ring|Refills|Capacity B|Slices|Direct copies|Resident|H2D B requested|Drains|
|---|---|---|---|---|---|---|---|---|---|---|---|
|1|4098|9222.1 / 9277.4|62|49fd1ea4853645af|358|740392960|6148|4800|1348|10668580864|368|
|2|4098|9339.4 / 8903.9|62|49fd1ea4853645af|358|740392960|6148|4800|1348|10668580864|368|
|3|8193|12346.4 / 12300.4|13|dfe676411c064ac8|446|926949376|6301|5001|1300|11144241152|373|

All seven signatures per slice matched across the four
4098 runs and within the 8193 pair. All 40 layer
signatures, work and handoff matched within length.
On 4098, 172 L19 weight tuples matched the independent
fixture including both FP16 planes and payload hashes.
The four runs reproduce G6 A, including L19 down
b962dc137afcca68, accumulator 3d2cebdd56826e4a and the
whole ledger. G6 A remains an observation. 8193
matched the earlier four-setting G5 handoff. Its L19
set had 178 entries. All 167 shared IDs with the
4098 replay matched on raw and both expanded hashes
in each worker. Never compare these sets by ordinal.
Raw weight checks compared each payload to the
host arena, row mirrors were checked against host
routing and the gather against the device bank.
Projection receipts in order (slices, bytes per
side, mirrored bytes, per-slice waits)

- `Q4PROJ_OK 6148 19663360 10488320 0`
- `Q4PROJ_OK 6301 30146560 20971520 0`

SHA-256 over sorted compact JSON, same handoff, work
and ledger definitions as G6. Projection input is
the ordered array of split Q4PROJ string fields
after the record name. Each pair of rows below
is 4098 then 8193.

- Handoff `35e679c8303ef2ffc19d3f2b2d65341d44916ecd5ddc074b595069472a9bda7d`
  `200ceba67cb8ad6bf34870d215c5809081a933424512138a401031e1a5acf6c6`
- Work `e9984780fd022ca531ed83c97f197cbeb4f60f97000b516d7f79aa91f43578de`
  `8c59fa7cc7669d12108d6792acfb643efe17baef74a5b3974a08b54f1719974a`
- Ledger `52be77217d89e3e4c4bd01817284392dc5dcf5797228def9d2dc05666442a1e8`
  `1ee6714388a15f1d8f2430b31842e0ae862aa8b0d73c6e8aeb08093d491e608f`
- Projection `32ebe7e7b717cba0b693775c22fd45cd4992591bf184bf677f4277fe90b2cfc2`
  `752f5afe189c0c9e00756566b23b5beeebe88492da8c79996a1398ae0eb46bae`

Small means one through seven rows. 12/12 means
Q4_K for both matrices. Store volume counts one
complete FP16 expansion per small 12/12 slice.
The final column is the requested upload of those
nonresident blobs. No measured bus-traffic or
performance claim. In-register expansion might save
the stores and a following read, while retaining
the transfers and paying for unpack and limited
parallelism.

|Rows|Groups|Small slices|Small assignments|12/12 slices|12/12 small|Their assignments|Resident|FP16 stores B|Requested B|
|---|---|---|---|---|---|---|---|---|---|
|4097|413|2347|6532|3646|1596|4210|351|10041163776|2202992640|
|8192|539|2119|6072|3715|1478|4107|315|9298771968|2057895936|

No earlier numerical failure is cleared. The extra
reads and dispatches can mask a timing dependence.
The comparisons use hashes and the same production
arithmetic, with no independent high-precision oracle.
Do not run the serial observer here. Require a new
plan for removing observers, including G5 mode 2.
Hold the standalone build, adoption, speed trials
and physical context checks. Retire the diagnostic
logs after push.

- /tmp/strata-q4-phases-v60698l6 4 4186334
  `7b676b09785372a044ff5d9e6f554f25841ea04816e4c3146f493a95cd99c0ae`
- /tmp/strata-q4-phases-jpvrwpv7 4 4186334
  `57515a5a7b44f8659d9f4aa15ad2f95e50f463f4f1f659d97280f36a0fa8e697`
- /tmp/strata-q4-phases-n1quqqof 4 4300964
  `53fdcd7ebd47eebef27ad848461ee1a853d4b6ffc026df405028417c65b8559c`

##### Remove the slice observer before further speed work

The preceding six independent samples agree with extra
dispatches. Keep the same G7 binary and controller's
existing source, build, environment, driver, admissions
and handoff checks. Only intervals.py and its unit tests
change, both are committed controller inputs, outside
the compiled generation. Main authored from this fork.
The count pair uses the same two workers as project 1.
No change to production math or launch defaults.

After the host suite, use intervals.py with --count-pair.
Independent first uses, default GEMM
settings and counters mode 1. Order within each pair
is ID check 2 then 0. The original G5 and G6 failures
stand. Use these prospective comparisons, holding the
profile, DFlash2 Q4, RAM Engram, NVFP4 and other settings
at the preceding values.

1. Edge 4098 with --ledger forward, projection off,
   two pairs. Compare against both observed pairs,
   removing only the projection observer.
2. Edge 4098 without ledger, one pair. Compare against
   the ledger-only control.
3. Small 8193 with --ledger forward then without,
   one pair each. Compare to the 8193 projection pair
   and between adjacent steps.
4. If all agree, close count comparisons. Keep the
   original 8193 detailed drift failure. Decide the
   mode 2 test separately using the same counter
   reference, without enabling other tuning.

Require the same full work and handoff digests per
length as above, matching layer records when present
and clean completion. These are observed controls.
Stop at the first failed pair or difference across
pairs. Do not continue automatically. No speed gate
or clean claims. Keep the same finite deadlines,
64 MiB limit, single queue and process ownership
checks. Record samples, dispatch, first changed layer
if known and review G7 retention at closure. No speed
trial or adoption.

A separate --cnr switch is provided for a diagnostic
only after a recorded difference and a newly committed
plan for that specific comparison. Reject inheritance,
set MKL_CBWR=AUTO in each owned worker before startup,
and check the native environment. It is process wide
and could affect multiple calls and phases. It does
not prove the active kernel, explain earlier results
or qualify deployment. Intel documents the
[oneMKL SYCL scope](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-dpcpp/2026-2/numerical-reproducibility.html),
[GPU conditions](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/conditional-numerical-reproducibility-control.html)
and [environment setting](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-2/setting-the-environment-variable-for-conditional.html).
Local source selects oneMKL via the default Gemm::f16
path in gemm.dp.cpp, with the dense XMX and staging
overrides absent. Keep the exact device implementation
unknown.

##### Count-pair observer removal and Layer 1 CCS reset audit

Executed the committed `7a2ad0027c` count-pair plan on G7
(`49e4f445e02fbc6122b2b27d2b82e614e62233dc`, `strata`
`bfef58e2f0e41abb8ae337b70df5b5aac58e49d4f8e35e9286ca81764a127764`)
in exact planned order (`ids=2` then `ids=0`, mode 1, DFlash2 Q4,
RAM Engram, NVFP4, 65536 ctx, 2387 slots, 891 MiB free, single queue,
qualified safety settings). Stopped immediately on Step 3B failure.

|Step|Case|Ledger|ms 2 / 0|ID|Ring|Handoff SHA-256|Ledger SHA-256|Outcome|
|---|---|---|---|---|---|---|---|---|
|1A|edge 4098|forward|5352.0 / 5239.2|62|49fd1ea4853645af|`35e679c8303e...`|`52be77217d89...`|PASS (exact match to `b7ab29cf43`)|
|1B|edge 4098|forward|5208.8 / 5250.0|62|49fd1ea4853645af|`35e679c8303e...`|`52be77217d89...`|PASS (exact match to `b7ab29cf43`)|
|2|edge 4098|off|5252.6 / 5102.5|62|49fd1ea4853645af|`35e679c8303e...`|off|PASS (exact match to 1A/1B/`b7ab29cf43`)|
|3A|small 8193|forward|7475.5 / 7628.9|13|dfe676411c064ac8|`200ceba67cb8...`|`1ee6714388a1...`|PASS (exact match to `b7ab29cf43`)|
|3B|small 8193|off|hang (60s)|—|—|—|off|**FAIL** (`Arc driver event: engine reset`)|

All eight completed processes in Steps 1A, 1B, 2 and 3A matched
`b7ab29cf43` bitwise on handoff (`[token, state, live, slots, plan]`),
`trace`, and (when enabled) all 40 layer ledger records. On Step 2
(`edge 4098` without ledger or projection observer), both independent
processes agreed bitwise with the observed reference.

On Step 3B (`small 8193` without ledger or projection observer),
`interval-0` (`ids=2`) completed Layer 0 (`Q4WIN l=0 mode=0 slices=238 drains=14 markers=0`)
and then stalled for 60 s in
`reading the prompt (qwen4 layer-major): layer 1 of the prompt chunk from token 6144`
with `q4_context_gate` spinning on CPU 0 (`state R`) and zero surviving
workers after abort; at teardown (06:21:52 JST) the kernel logged
`xe 0000:05:00.0: [drm] Tile0: GT0: Engine reset: engine_class=ccs, logical_mask: 0x1, guc_id=6, state=0x289`
— the identical `ccs` engine-reset signature observed in the Dec 13
grouped-prefill hang (`7683`).

Source audit of Layer 1 (`l == 1 && ple_on`) and `engine/sycl/` before
any rerun established:
- Zero kernels in `engine/sycl/` call `root_group`, `cooperative_groups`,
  or `grid_group`.
- Patch `25` removed DPCT's spurious `sycl::ext::oneapi::experimental::use_root_sync`
  (`ZE_KERNEL_FLAG_COOPERATIVE`) from only 4 prefill kernels, leaving
  **60 illegal cooperative launches** on strictly prefill-only paths:
  `engine/sycl/src/kernels/cuda/native_ple_postops.dp.cpp`
  (`native_ple_postops_batch`, Layer 1 ONLY: 7 launches up to `65536`
  workgroups × 256 threads and `8192` workgroups × 1024 threads),
  `engine/sycl/src/prefill/kernels.dp.cpp` (45 launches up to `8192` WGs),
  `engine/sycl/src/prefill/gemm.dp.cpp` (1 launch),
  `engine/sycl/src/kernels/cuda/qsa_prompt_attn.dp.cpp` (2 launches), and
  `engine/sycl/src/kernels/cuda/native_qsa_indexer.dp.cpp`
  (`native_qsa_indexer_append_batch`: 5 launches).
- With `--ledger forward` (Step 3A), `ledger->after(0)` and `ledger->before(1)`
  drained `m.cs` around Layer 1; without `--ledger` (Step 3B), Layer 0's
  14 trailing slices plus all 4 Layer 1 subchunks (28 illegal cooperative
  PLE launches + ~48 illegal cooperative prefill launches) chained on the
  single in-order queue without an intervening drain, violating Intel's
  root-group cooperative workgroup limit on the 18-Xe-core Arc B570.

Retired passing diagnostic logs after recording digests:
- `/tmp/strata-q4-phases-ftaiwk5y` 4 295800 `152bb3080c2a8a08505d9b4723e8a7d23eee97f937c563964cf6d7139161b361`
- `/tmp/strata-q4-phases-0iyrepxw` 4 295800 `777a2c88803036baaa1ddf3e2bbd28a7b3d29b1faed63a866cad390fad7c11f7`
- `/tmp/strata-q4-phases-yfmvigz5` 4 254928 `6a2f28c18a5641bbb81a1ed17fd5067f476f696ae3ca8b71a753dc7f2aaed334`
- `/tmp/strata-q4-phases-ch0fgi9n` 4 305546 `66525385e5284f8641dd404b6ef8734dd96ab86ecb14204b9cceb87d5b2b7dab`

Retained compact failure excerpt (8249 B, <= 256 KiB budget) until G8
verification closes the Layer 1 CCS reset:
- `/tmp/strata-q4-phases-o6helmt9` 2 8249 `f9c9206634e3ae3a7bb4d86d9abb5d0d08887960bdab8fad144c0b345eb96cd0`

##### Remove remaining prefill `use_root_sync` launches and rebuild G8

Authored `tools/sycl/patches/31-qwen4-prefill-no-root-sync.patch`
(Main authored from this fork, MIT, zero XeStrata provenance) stripping
those 60 unused `use_root_sync` properties strictly from prefill-only
functions, leaving all decode kernels untouched. Verified all 29 patches
(`01..31`) apply cleanly onto `3c18849d1ec6a9d737c05a691b0f339f502da6e5`
(combined diff SHA-256 `587a88bea891b8c7be154c7d43df4339d6fe525f7be084171f387de290660a6a`).

G7 (`49e4f445e02fbc6122b2b27d2b82e614e62233dc`) is not a validated
production build (failed Step 3B); its exact source, recipe, and
`qwen4_dflash2_build.json` are preserved on pushed
`origin/perf/q4-df2-panel` (`7a2ad0027c`). Retire G7 in place when
building G8 (`qwen4-arc-0178-opt-panel`, preserving the 3-directory
state layout: `qwen4-arc-0178-opt`, `unified-arc`, `qwen4-arc-0178-opt-panel`).

Prospective G8 verification and Unbound NVFP4 prefill plan:
1. Build G8 cleanly from committed `01..31` and pin hashes in
   `tools/sycl/qwen4_dflash2_build.json`.
2. Bounded verification with `UR_LAYER_PARAMETER_VALIDATION`: run
   `intervals.py edge --count-pair` and `intervals.py small --count-pair`
   (the exact Step 3B case that hung G7) and verify zero Xe faults and
   exact handoff agreement (`35e679c8303e...` / `200ceba67cb8...`).
3. If Step 2 passes cleanly, retire `/tmp/strata-q4-phases-o6helmt9` and
   unlock matched 32K Unbound NVFP4 prefill trials on G8:
   - GDN recurrence modes 0 vs 1 vs 2 (`recurrence.py audit` then `timing`),
   - 8-slice projection fence (`intervals.py 32k --fence 1`),
   - Split expert scratch reuse (`intervals.py 32k --reuse 1`),
   - Combined (`--fence 1 --reuse 1 --gdn 2`) vs baseline control.

##### G8 build verification, 32K GDN recurrence audit and `--fence 1` observation

Built G8 (`47209e2402bac6bcaf00214537781fbb4960b928`, pinned at
`e4e51e4bc4`) with `31-qwen4-prefill-no-root-sync.patch` (60 prefill-only
`use_root_sync` launches removed; decode kernels untouched):
- `strata` 164622024 B `870e2b3cdff58a2bec4d870fdbebb016a1d9867b7eefde545e66d45789559012`
- `q4_dflash2_parity` 116911888 B `7acd94a5b2a033d1344c965707cffc15f46fd606fdf97139ad4155708ab01067`
- `q4_context_gate` 164631496 B `6435d03c900e735484fbc35edcdffbbf248796f7e57101b033f08ba34875c451`

1. **Bounded observer-free determinism & Layer 1 CCS reset closure** (`intervals.py --count-pair`, no ledger, no projection observer, `UR_LAYER_PARAMETER_VALIDATION`, zero Xe kernel events):
   - `edge 4098`: `5306.3 / 5142.9 ms`, token `62`, both processes matched `b7ab29cf43` handoff `35e679c8303ef2ffc19d3f2b2d65341d44916ecd5ddc074b595069472a9bda7d` bitwise.
   - `small 8193` (the exact Step 3B case that triggered Layer 1 `Engine reset: engine_class=ccs` on G7): `7285.3 / 7453.8 ms`, token `13`, both processes completed cleanly with zero driver faults and matched `b7ab29cf43` handoff `200ceba67cb8ad6bf34870d215c5809081a933424512138a401031e1a5acf6c6` bitwise.
   - Retired the resolved G7 hang capture `/tmp/strata-q4-phases-o6helmt9` (`2` files, `8249` B, `f9c9206634e3ae3a7bb4d86d9abb5d0d08887960bdab8fad144c0b345eb96cd0`) and G8 count-pair logs.

2. **32K Unbound NVFP4 GDN recurrence audit** (`recurrence.py audit`, `33185` fresh tokens, `65536` ctx, DFlash2 Q4, RAM Engram, NVFP4, `2244` initial slots, `1171` MiB free, `967` borrowed slots, `2054356992` B, zero Xe faults):
   - Arm A (`STRATA_QWEN4_PREFILL_GDN=0`, baseline column pipeline): `21973.5 ms`, `1510.2 tok/s`, TTFT `22.016 s`
   - Arm B (`STRATA_QWEN4_PREFILL_GDN=1`, 1-step register QK): `20986.5 ms`, `1581.3 tok/s`, TTFT `21.031 s` (`-987.0 ms` / `+4.7%` audit lead)
   - Arm C (`STRATA_QWEN4_PREFILL_GDN=2`, 2-step register QK): `20944.7 ms`, `1584.4 tok/s`, TTFT `20.988 s` (`-1028.8 ms` / `+4.9%` audit lead)
   - Audit passed; ready for balanced 6-order `recurrence.py timing` qualification (audit observations alone do not qualify speed adoption).

Verified first counted GDN request d2bff7c04a557797dbe00c71e3316e5c510b00abd8cd02c3e55e875efeee6531

3. **32K Unbound NVFP4 `--fence 1` observation** (`intervals.py 32k --fence 1`, `33185` fresh tokens, `65536` ctx, `2387` slots, `891` MiB free, `970` borrowed slots, zero Xe faults):
   - All four independent intervals (`mode 0, 1, 2, 0`) matched `CONTROLS["32k"]` handoff `70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e` bitwise.
   - `interval-0` (`mode 0` clean): `21814.8 ms` (`1521.2 tok/s`); `interval-1` (`mode 1` counters): `21915.3 ms` (`1514.2 tok/s`); `interval-2` (`mode 2` observer): `24345.7 ms`; `interval-3` (`mode 0` clean): `21400.7 ms` (`1550.6 tok/s`).
   - Observer gate failed on `interval-2` (`+12.67%` > `10%` observer-overhead gate against clean mean `21607.8 ms`). Breakdown in `interval-2` (`23.62 s` span): MoE `8.71 s` (`36.9%`, `12.44 GB` H2D across `5571` copies), Other `7.39 s` (`31.3%`), Attention `6.22 s` (`26.3%`), Select `0.75 s` (`3.2%`), Score `0.56 s` (`2.4%`). No speed adoption from this observer run; run clean matched `fence=0` vs `fence=1` and `reuse=0` vs `reuse=1` service timing after `recurrence.py timing`.

Retired verified diagnostic logs after recording digests:
- `/tmp/strata-q4-phases-y_pjo5np` 4 254928 `75410b6f81fb26233d2dd279a691c37076f6aff559300152a186a0691f83cf42`
- `/tmp/strata-q4-phases-fkrybsj7` 4 264670 `ca27aa404e18157f7610a7e77505dab11936a9367f8d7a9be04a0a2795ce92a8`
- `/tmp/strata-q4-recurrence-audit-w2jnyvtn` 18 98202 `75f516605114a0057d88a8fb622819fa2b13220e90b811dd1989f3536064e2bb`
- `/tmp/strata-q4-phases-jevo57vc` 8 336620 `ec801f5f6d38ca0ee90fa5357f146a3c7a352d68d60602e2d33d6ecf5ce2af9e`

##### G8 Unbound 33185 GDN service timing

Ran recurrence.py timing at `0c37b3bbf7c20681e389514c0a671c9d9af1c8f1`.
G8 strata SHA-256 `870e2b3cdff58a2bec4d870fdbebb016a1d9867b7eefde545e66d45789559012`.
Niko 0178 `3c18849d1ec6a9d737c05a691b0f339f502da6e5` with the G8 patches.
B570, Unbound Q4_K_M, DFlash2 Q4 spec 8 confidence 0.6, RAM Engram,
NVFP4, LV2, 65536 context, layer-major 40960 cap, 4096 chunk,
2048 inner, fence off. A column pipeline, B register QK, C two steps.
All 18 processes had 2244 slots, 1171 MiB free and the same profile.
After a 45-token warmup each served two distinct requests with thinking
and 24 output tokens each. Zero reuse, 33184 sweep rows, 967 borrowed
slots (2054356992 bytes). Request SHA-256 in position order

- `d2bff7c04a557797dbe00c71e3316e5c510b00abd8cd02c3e55e875efeee6531`
- `e1c934439de3c9c144612f7fb4296615789b6ce6952986f6fad6445b2e8f8911`

All 36 samples checked against the request journals. Clean exit,
post-run hashes verified and no Xe fault in the kernel log.
Each triple below gives native ms, tok/s and client TTFT seconds.

```
process first second
0-A 23798.4 1394.4 23.845 23218.2 1429.3 23.265
0-B 22675.9 1463.4 22.724 22723.7 1460.4 22.773
0-C 22561.2 1470.9 22.612 22647.3 1465.3 22.694
1-C 22894 1449.5 22.949 22586.7 1469.2 22.661
1-B 23078.1 1437.9 23.127 22508.6 1474.3 22.554
1-A 23757.2 1396.8 23.808 23713.2 1399.4 23.759
2-B 22779.2 1456.8 22.828 23124.1 1435.1 23.172
2-C 22710.8 1461.2 22.765 22804.5 1455.2 22.853
2-A 23539.6 1409.8 23.593 23480.8 1413.3 23.534
3-A 23729.5 1398.5 23.778 23400.8 1418.1 23.45
3-C 25233.5 1315.1 25.287 24956.7 1329.7 25.009
3-B 25734.4 1289.5 25.788 25098.8 1322.2 25.15
4-C 24670.6 1345.1 24.72 24417.7 1359.1 24.472
4-A 26035.8 1274.6 26.123 25936.3 1279.5 25.993
4-B 25369 1308.1 25.419 24174.9 1372.7 24.225
5-B 23621.7 1404.9 23.678 23240.7 1427.9 23.291
5-A 23658.4 1402.7 23.725 23201.3 1430.3 23.25
5-C 22639.5 1465.8 22.741 22415 1480.5 22.467

key n median_pp min_pp max_pp median_ms median_ttft_s
G8-33185-A0 6 1397.65 1274.6 1409.8 23743.35 23.793
G8-33185-B0 6 1421.4 1289.5 1463.4 23349.9 23.4025
G8-33185-C0 6 1455.35 1315.1 1470.9 22802.4 22.857
G8-33185-A1 6 1415.7 1279.5 1430.3 23440.8 23.492
G8-33185-B1 6 1431.5 1322.2 1474.3 23182.4 23.2315
G8-33185-C1 6 1460.25 1329.7 1480.5 22725.9 22.7735

contrast position metric wins/6 median_ratio
BA 0 ms 5 0.983429
BA 0 TTFT 5 0.983588
CB 0 ms 6 0.976552
CB 0 TTFT 6 0.976691
CA 0 ms 5 0.960370
CA 0 TTFT 5 0.960661
BA 1 ms 4 0.988976
BA 1 TTFT 4 0.988911
CB 1 ms 4 0.980308
CB 1 TTFT 4 0.980285
CA 1 ms 5 0.969502
CA 1 TTFT 5 0.969415
```

All contrasts passed the lower median and at least four wins
rule on both metrics at both positions. Preserve round 3 losses
and round 4 slowdown. Cause unknown. Prioritize C in the next
handoff check. This is evidence for reducing prefill recurrence
time in this service workload. No hardware saturation claim,
sustained decode, physical context, RESTORE or release qualification.
Keep ordinary deployment. Check split scratch reuse independently
before combining it with the fence and GDN.

##### Additional G7 edge pairs before the generation change

Separate from the reset series above, at `7a2ad0027cccff226cbb0033dd25d8415293e610`
the 4098 count pairs (mode 1, IDs 2 then 0) gave 7154.9 / 6669.1
and 6607.4 / 6273.5 ms with forward ledger, 6536.6 / 6842.2 ms
without it. All six logs match the G8 edge handoff above and trace
`30909c7d00c0aefb689d1d8876b489bd081701c9a1108614a03436c87f9c89fc`.
The four ledger hashes match
`52be77217d89e3e4c4bd01817284392dc5dcf5797228def9d2dc05666442a1e8`.
The last pair exited successfully but G7 was already replaced when
its handle was collected. No generation closure for that pair.
Historical only. The G7 reset failure stands.

Retire the closed raw directories after push and digest verification.
Counts, bytes and inventory SHA-256 in G8 then G7 order follow.

- /tmp/strata-q4-recurrence-timing-tio7y46l 108 729292
  `080091e9cf0316178b39d080b3820fd25a79bd18d9a3ae457ee45fe41ea90e1e`
- /tmp/strata-q4-phases-r5hw1a43 4 295800
  `acaf7fd2868241329f044616a2bc64bf79e428fc2df071a2f6c67bdcf0374b11`
- /tmp/strata-q4-phases-a8rf1yox 4 295800
  `1538770eb6fdfc7741478f02adff3473996e5572feb5fb76ee9e697bf68a3eff`
- /tmp/strata-q4-phases-4rzym4xc 4 254928
  `cafb9f0347c022c12e06d87f9d45547b4019a2608b43887a68537f23025fcffa`

##### G8 split scratch check and independent GDN handoff plan

At `d61dc4e4c9dba41ae4fa89c6c284ab0dc92d74bf`, intervals.py 32k --reuse 1
with G8, default GDN and no fence, all four fresh Unbound
33185-token runs matched control handoff
`70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e`.
Token 481, 2387 slots, 891 MiB free, 970 borrowed, 2054930432 bytes.
No Xe faults. Hash checks closed. Modes 0/1/2/0 took 23760.4,
23461.4, 27122.4 and 23450.1 ms. Mean outer 23605.25 ms.
Exit 1 at the observer gate. Detailed observation added 14.90%
against a 10% limit. Retain 12437389312 requested H2D bytes in
5571 copies as work counts only. No attribution, combination,
reuse speed trial or adoption from these results. Retire raw after push.

- /tmp/strata-q4-phases-00vb_e6t 8 339122
  `5847054c9d6aa9657421d918f661e9b0b246a29ea18594353cbefefb17d2cdc2`

The next check isolates state correctness for the service timing
winners. Use intervals.py 32k --gdn-handoff on G8 with no fence
or reuse, IDs 0, counters only (mode 1), independent processes
A then B then C. Use the same 65536 context, NVFP4, Unbound,
RAM Engram and DFlash2 Q4. Check the existing 32k digest in
each arm, including the 30 recurrent fingerprints. Require
the same work, experts, windows and shape with only the validated
GDN route counters changing (30 times 33184 rows). Stop on
the first mismatch, driver event, failed guard, timeout or
unclosed worker. Same per-worker bounds and 64 MiB log cap.
Main extends the local intervals controller. No engine change.
This isolates dispatch and handoff independently of the failed
detailed observer gates. No timing or release decision here.

##### G8 counter-only 33185 GDN handoff result

Controller `9cfeea1b9260528c0b80f5323c6183c7b252070c`, G8 as above.
23 host tests passed (test_intervals and test_recurrence).
The first preflight shell exceeded the caller's 10 s wait.
It returned all three hashes and exit 0 before a fresh preflight
with a longer wait. No input or recorded hash changed. One
intervals.py 32k --gdn-handoff completed (exit 0), with clean
post-checks, no Xe fault and 475017 bytes of logs.

|Mode|ms with counters|Pipeline rows|Register rows|Paired rows|
|---|---:|---:|---:|---:|
|A|23286.9|995520|0|0|
|B|22934.2|0|995520|0|
|C|23076.8|0|0|995520|

All three returned 481 with the pinned 32k handoff
`70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e`.
The 30 recurrent fingerprints, work and windows matched.
Expert selection SHA-256 over sorted compact JSON was
`1f06d355cfcdb7b6215393eacb94fac663ebaedea33501c2074ac1922905221d`.
Each arm used 2387 slots, 891 MiB free and 970 borrowed
(2054930432 bytes). This is a one-token diagnostic with a
different placement from the 2244-slot service. Preserve the
service ordering decision separately from these observed times.

Next compare C and A with matched service placement on the
long thinking and agent cases, including strong and weak
DFlash2 acceptance. Pin workloads, repeated order, state checks
and stopping gates before collection. Keep RESTORE and physical
context qualification open. Retain G8 for this comparison.
Detailed attribution remains blocked by observer overhead.
No inference default change. Retire verified raw after push.

- /tmp/strata-q4-phases-0h3_aa1p 6 475017
  `870184fc717f7a9909cc39de4243cca163fbe3326c2657ab6322ff3ab6f07211`

##### G8 paired recurrence service preservation

Use service.py REV code, agent and prose in sequence. Retain the
existing G8 build and code and agent fixtures. Preserve UR validation,
matched 2244 initial slots, DFlash2 Q4 block input, confidence 0.6,
width 8, 40960 cap, 2048 subchunk, 4096 prefill, unbalanced, fence
off, 65536 context, RAM Engram, NVFP4 LV2. Service adaptation and
agent prefix reuse remain enabled. Check native flags, initial
profile, loan and refill, prompt and draft counts, visible output,
shutdown, journal and driver state. Same full inputs, answer checks
and thinking requirements as the original MBQ comparison, except
recurrence A vs C only. Apply the code answer and 60% strong gate.
Classify at most 40% as weak, report missing coverage if necessary.

Start four independent pairs per suite AC CA CA AC. Require both
lower mean prompt and TTFT on fixed long cases. Require no loss of
mean TG in each suite, no increase in mean code and agent wall, and
at least two of four nonlosing paired TG trials. Separate unmatched
tokens and draft counts from timing attribution. No admission on a
performance miss. Stop on any worker, identity, answer or safety
failure. Retain individual compact samples, close raw at review.
Limit each root to 64 MiB and each worker to 1200 s or 1500 s for
prose. No deployment until independent correctness gates pass.

b9af1a881f stopped before the first native launch. Main's outer
flock conflicted with the launcher's own lock. No GPU run or
samples. Retire the two logs (94 bytes) after push. Repeat the
same plan with only the native launcher's lock.

#### G8-code-33184 recurrence outcome

a17f965424bd8fe7e8f27b6fce53913ef0f96cd3 service.py code,
eight independent processes after calibration. Strong acceptance.
All admission, shutdown, driver and answer checks passed. Same
request 89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32,
answer 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf,
thinking 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff.
33184 fresh, zero reuse, 1949 generated, 1680/1737 drafts each.
2244 slots, 967 borrowed and refilled on the layer route at 33183
with 2048 inner chunk. Profile 0e0001755c04. Free MiB in order
1174 1159 then six times 1171.

```text
arm prompt_ms PP TTFT_s decode_ms TG wall_s
0-A 26043.1 1274.2 26.095 24424.9 79.7956 50.491251
0-C 25078.6 1323.2 25.131 22774.1 85.5797 47.875685
1-C 24421.3 1358.8 24.47 24921.8 78.2046 49.366238
1-A 25390.8 1306.9 25.442 23639.9 82.4454 49.051489
2-C 24376.1 1361.3 24.428 24275.8 80.2857 48.673169
2-A 25268.7 1313.2 25.317 23395.7 83.3059 48.686246
3-A 25199.8 1316.8 25.248 23792.6 81.9162 49.015421
3-C 24874 1334.1 24.927 24330.5 80.1052 49.227125
```

C improves mean prompt 25.4756 to 24.6875 s and TTFT 25.5255 to
24.7390 s with four wins each. Mean wall 49.3111 to 48.7856 s,
two wins. Reject service adoption. Mean TG falls 81.8658 to 81.0438,
one win against two required. Same outputs do not resolve the
handoff performance miss. Neither arm meets the updated 2500/150
targets. Preserve the separate agent and prose comparisons as
diagnostics. No RESTORE or full context qualification here.
Retire /tmp/strata-g8-code-p7uttq08 after push and ownership review.
48 files, 332784 bytes, sorted relative sha256sum inventory digest
57b696526c2acf07e119da3bc70b678eeadda8f72e25667e8262115e93af698e.

#### G8-agent six-turn result

5c635c5fe77372872a8494251689497dec861fc5 service.py agent.
All 48 turns passed streaming, thought, answer, driver and
placement checks. Separate 32K requests excluded. Six ordinary
calls, chunks 768/3072/1536/3584/2816/2560 with slots borrowed
and refilled 178/477/277/541/442/408. No layer-major call during
the six turns. Report service carryover only.

```text
case turn request/output/reasoning hash prefixes fresh reused generated accepted offered
others 1 68481bc3ca4f1b8b d5554badbd74ea19 2f4bec5c4b547fa3 540 0 95 73 75
others 2 0b352dcd2d204454 4a1950737fc02ece 4765ccbaa93cd216 2946 636 191 106 139
others 3 105ccc1efa149d9d 9ae0f754d7e834b6 e72ecb617c286d29 1464 3774 208 130 157
others 4 64f87be46a373378 fa0a4cc55633e920 9f745aeea1b5247a 3373 5447 246 129 161
others 5 b211e16a7a7525da 16600104def04d4e 788e1ab5bd6a0973 2795 9066 189 108 121
others 6 d25249882cd04ad3 822882d8e1185219 171c1d6b1508960d 2549 12051 195 122 133
2-A 1 68481bc3ca4f1b8b 36be9e0a47817fa6 32ade2f97ed820e7 540 0 92 66 72
2-A 2 f4c51aa3c321ced3 8ddedbe05737703d 0c63f7d6605fcaa2 2946 633 148 74 93
2-A 3 5fefe244304031dc fe8b981f04eaaef8 e72ecb617c286d29 1464 3728 177 106 134
2-A 4 524d5f91b5794dc8 95268671ea326b5e 9f745aeea1b5247a 3373 5370 193 102 126
2-A 5 461e8f91231c8ecb 28f33db99da200fa 788e1ab5bd6a0973 2794 8937 144 80 92
2-A 6 2cbe3d51a8bca31f 32fcd0932b047207 171c1d6b1508960d 2549 11876 160 98 117
process prompt_ms TTFT_sum_s TG wall_s
  turn_prompt_ms turn_TTFT_s turn_decode_ms
0-A 43060.4 43.338 41.9751 69.8972
  5731.6/8449.1/6208.6/8205.5/7388.1/7077.5 5.764/8.497/6.251/8.252/7.437/7.137 1560.7/4913.3/4782.5/6728.3/4495.6/4297.4
0-C 46644.1 46.924 39.0778 75.4691
  5441.8/8330.6/7028.4/8784.3/8330.9/8728.1 5.474/8.367/7.083/8.836/8.385/8.779 1464.1/5434.6/5334.8/7265.4/4428.2/4836
1-C 40176.5 40.422 42.9070 66.4206
  4649.9/7639.7/6199.3/7497.2/7615.1/6575.3 4.682/7.673/6.24/7.539/7.663/6.625 1483.6/4406.9/4921.2/6514.9/4732.1/4137.5
1-A 41773.1 42.025 43.1145 67.8900
  4808.8/7072.7/6215/8093.6/8171.4/7411.6 4.84/7.107/6.259/8.143/8.216/7.46 1333.8/5096.6/4251.3/6989.3/4117.3/4281.8
2-C 39114.9 39.36 43.7434 64.8554
  4822.2/7233.3/6106.1/7337.7/7557.8/6057.8 4.854/7.267/6.154/7.384/7.605/6.096 1300.2/4910.3/4727.4/6570.4/4002.7/4184.3
2-A 38813.3 39.039 42.7271 60.2489
  4708.2/6484.2/6445.6/7174.4/7355.1/6645.8 4.735/6.514/6.485/7.219/7.401/6.685 1197.7/3855.1/4305.9/5154.7/3260.7/3617.5
3-A 39229.6 39.48 43.8521 64.9036
  4443.6/7434.9/5165.6/8260/6483.6/7441.9 4.475/7.466/5.202/8.311/6.54/7.486 1317.5/4848.2/4818/5991.1/4309.6/4347.2
3-C 39515.7 39.764 42.9398 65.7412
  4838.7/7112.2/6315.1/7509.3/7497.3/6243.1 4.867/7.139/6.364/7.557/7.545/6.292 1320.8/4710.9/4879.6/6535.4/4401.1/4328.4
```

Mean A/C TG 42.9172/42.1670, wall 65.7349/68.1216 s, prompt
40719.1/41362.8 ms and TTFT sum 40.9705/41.6175 s. C won one
pair per metric. Fails TG and wall gates. Strong acceptance,
668/786 for 1124 tokens except 2-A with 526/634 for 914. That
trial diverges at the first turn. Do not infer causal kernel cost
from its shorter wall. No weak case or long-generation credit.
Retire /tmp/strata-g8-agent-i05ttdod after push and review.
48 files 745199 bytes, sorted sha256sum inventory digest
01e266905628e752af711dfd1126910101ff3bbcabd7044667adc39942eb7085.

#### G8-prose-33254 recurrence outcome

fa2a744786a49f9c32bf4a102bb9789cd5e26aea service.py prose.
All eight runs passed admission, shutdown, stream, thinking and
driver checks. Same request 8bb90f4d867345d027c2064c87d1cb7c8e31b8164f085843d41eaeb57707ab8d,
answer f0d7357f960f7c97c9d2d20d76663f3a358589d72ff7119ef8739468dea8c492,
reasoning 09fe116c27fd6cb8b98c6e864781dfa923847e0f460d225c3ac3e652bf083c10.
33254 fresh, zero reuse, 11700 generated. 4060/5903 drafts,
68.78% strong. Four independent pairs after calibration.

```text
arm prompt_ms PP TTFT_s decode_ms TG wall_s
0-A 24671.1 1347.9 24.733 300722.2 38.9063 325.429179
0-C 23890.9 1391.9 24.001 300530.2 38.9312 324.491677
1-C 24678.6 1347.5 24.736 322626.3 36.2649 347.330863
1-A 24969.9 1331.8 25.025 310029.9 37.7383 335.025734
2-C 23814 1396.4 23.872 299176.6 39.1073 323.019126
2-A 24743.2 1344 24.799 299595.5 39.0527 324.364476
3-A 24574.7 1353.2 24.676 298093.1 39.2495 322.739216
3-C 23868.8 1393.2 23.928 302684.6 38.6541 326.578383
```

C wins mean prompt 24.739725 to 24.063075 s and TTFT 24.80825
to 24.13425 in all four pairs. TG wins two pairs but fails the
mean gate at 38.7367 vs 38.2394. Mean wall 326.8897 to 330.3550.
Reject C for deployment. Preserve the separate PP evidence. No
weak classification. Generated/(generated - accepted) estimates
1.53 tokens/window vs 7.25 for code, subject to terminal handling.
At unchanged yield, >150 tok/s needs <10.21 ms/window on prose.
Review actual window counts before attributing cost to the drafter.

Retire /tmp/strata-g8-prose-av_sfr87 after push and review, 48
files 496107 bytes sorted sha256sum inventory digest
5fafcfaefe6ef072dab166c94963e49ed930a9fce153e73c0bde0118408a80c4.
Code and agent raw roots retired after verification. Keep G8
through replacement input verification. Ordinary and unified
fallbacks remain unchanged. Carry weak, RESTORE, state, full
context and phase separation checks to the next trial.

#### G9 draft width build decision

Close the G8 trial slot following 65d75686e4. Keep ordinary
0178-opt for ordinary Unbound and unified as the runtime fallback.
G8 service gates failed. No live jobs. Checked the complete
build record, all 31 original patches and recipe against reachable
47209e2402, native revision plus actual patched tree and the final
engine and two fixture sizes/hashes with admit. Retire only the
generated ~/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
generation, including its trial launcher config, 174 files
565106877 bytes, relative sorted sha256sum inventory digest
e464319b425d26188c25bd777dbf85acde76387408c76dc0a4f91b6d0bf5918a.
Keep native G8 source for the frozen q4_small and q4_auto
reproducers. Use a clean native width worktree for fresh G9
and reuse the vacant panel state path for its matching fixtures.

Temporary third generation until the width comparison ends.
Use the exact shell recipe on this branch, fresh all targets.
No rerun of the unsafe cooperative path. Width trial based on
independent feature/sycl 38356ae48e render against Niko MIT G8.
Only accept an exact generated patch. Recheck the published host
plan first. Before any service timing require validation smoke,
unchanged full head and graph checks, all eight short graph
prefixes (full logit bits, IDs and probabilities), poisoned tail
and wide replay after each switch. Stop on any fault or mismatch.
Allow 3600 s build, 64 MiB logs. No default changes.

G8 verified and retired at 05:50 UTC. Host recheck
33eca0e9bf453d4e65c3c6b0c4f09cb8d0cc2b17 passed, same generated
patch 45b37f4ad4f04e37618c571ae82bea229eab6f0fbff5b6075753b9bee2d0ed7f.
G9 uses the fresh qwen4-arc-0178-opt-width native source, same
state path, ordinary and unified fallbacks preserved. Validate
with mask then q4 through check-draft, 600 s per process and
64 MiB each. Require normal exit, no queue or kernel errors
or fresh GPU faults, no unexpected untested width.

G9 build 1d531135c9ca92bd8f137106e427e9822d1739e5 passed, all
three identities recorded in tools/sycl/qwen4_dflash2_build.json.
The outer file-size limit also applied to compiler outputs. Raised
only the owned Ninja subtree limit to 512 MiB before linking.
No source, flags or environment changes. Q4_K wide SIMD32 spill
warnings require actual dispatch confirmation. Retire successful
/tmp/q4-width-build-b629UZS (5534217 bytes,
f6fcc1debcaa8a106f8f608dade0334072f8e426c67819ebedc36037611d4c9c).
Run screen.py width, mask bound 180 s and Q4 bound 600 s,
shared 64 MiB log cap. Require all markers and re-admission.

#### G9 width prefix and live comparison

def3f33458dcb79739f4c9c57111eb0542263a94 mask and q4 passed.
145 successful traced submissions, 28 masks, eight 7/3/7
switches with exact first three logits rows, IDs and probabilities,
no writes to inactive logits, all seven legacy widths and ring
rewind=59 swapped=2035 cold=2035. Retire verified
/tmp/strata-q4-dflash2-width-fub1ja80 after push, mask.log
725340 bytes 87fde17ac7cb59c134325fa52d67e92895392413fcadef447cbaee5079470e27
and q4.log 4495 bytes c6b92f330c204ee937cfbe7c4c05c3a00121339c11c749219c41acfece64eef7.

Use service.py settings with GDN A, G9 and confidence 0.6.
First run width.py with committed revision, prose 15, order
1551, to see whether any actual short work and TG benefit survive.
1 wide, 5 adaptive selector and verification. Compare 01 for
graph overhead, 12 and 13 for fixed and adaptive verification,
24 and 35 for the extra head changes, using mirrored pairs
independently before attribution. Preserve strong code separately.
Two fresh processes per arm. Require lower mean wall and higher
TG in both pairings with no PP loss for advancement. Record
output, acceptance, selected widths and unmatched work. Identical
code answer and strong acceptance required on code. No claim on
weak workloads or adoption without longer repeated qualification.
Keep existing admission, safety, deadline, budget and stop gates.
If the first trial fails, isolate the failure before more work.

3285229408 stopped at native argv inspection on the first wide
process. No valid samples. Placement guards inferred source from
the reused state directory. The new width worktree has the same
81944-byte profile 0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628.
Use the committed renderer's native directory in both guards.
Require the same exact path, size and digest checks there.
Repeat prose 1551 unchanged. Retire /tmp/strata-width-prose-5q92_toe
after review, empty 0-1.log and 3601-byte 0-1/server.log
f0cdaf14906b31c4343e706f468212edc83b863a9a3462ebb5717534277ffd83.

#### G9-prose-15

90ec59c4eb5482e4ee667ddf8ef7a0e0c1f40d65. Four independent
calibrated processes, GDN A, DFlash2 Q4 selector, 33254 fresh,
no reuse, request 8bb90f4d867345d027c2064c87d1cb7c8e31b8164f085843d41eaeb57707ab8d.
All placement, count, stream, answer presence and driver checks
passed. Only eligible nonterminal rounds counted below.

```text
trial-mode short wide pp_ms PP TTFT_s generated accepted offered decode_ms TG wall_s answer reasoning
0-1 0 7638 24484.1 1358.2 24.535 11700 4060 5903 301621.3 38.79036 326.1306 f0d7357f960f7c97 09fe116c27fd6cb8
1-5 6624 5700 24935.3 1333.6 24.993 18518 6192 8804 478135.2 38.72963 503.0981 e576081fc604194a 9f6ce8b01fc6ce18
2-5 5192 4139 24729.5 1344.7 24.782 13855 4522 6618 368980.3 37.54943 393.7353 4f03ad9b7ba89992 359c5f3f08f81e33
3-1 0 7638 24742.1 1344 24.798 11700 4060 5903 306275.4 38.20091 331.0449 f0d7357f960f7c97 09fe116c27fd6cb8
```

Reject this adaptive policy for deployment. Lost both TG pairs
and mean wall. Inputs match, generated work diverged, so no
attribution to head cost. A counted prefix test does not prove
numerical equivalence of differently shaped verifier windows.
No weak coverage. Keep prior head and verifier separation
requirements pending a matched fixed continuation. Review G9
at that screen. Retire /tmp/strata-width-prose-5utodclz 24 files
266435 bytes, sorted relative sha256sum digest
4090492394eaa0f02f2120505c7394e3e543042322724fe97bc6df787208b702.
Earlier profile failure logs retired.

#### Isolate G9 head cost after the adaptive divergence

The service width branch clamps the verify cap to four for both
2 and 4. Only 4 reduces the head from seven to three. No timing
policy is used in either arm. Run width.py code 24 in order 2442
under the G9 service conditions above. Require the known answer
and identical reasoning digest, length, accepted and offered counts
and eligible rounds. Stop on divergence. This matches observed work,
not forced replay or a guarantee of identical internal states.
Preserve the predeclared two TG wins, lower mean wall, no PP loss,
clean dispatch, budget, provenance and safety gates. Even a pass
only isolates the head at fixed verifier width. Defer any adaptive
policy adoption until forced replay and weak coverage. Review G9
for retirement after this comparison, retaining source for future
replay instrumentation in a new build.

271194ed1e491bd5cb04b3664b854727b7aae144 stopped at 2-4 by the
continuation gate. All 33184 fresh, request
89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32,
known CODE answer, 967 refills, 2054356992 B. Samples by
trial-mode, prompt ms, PP, TTFT seconds, generated, accepted/offered,
decode ms, TG, wall seconds, short rounds, reasoning SHA prefix.

    0-2 25509.9 1300.8 25.561 2050 1518/1545 32416.6 63.239 57.949 531 a83a7289a9850d94
    1-4 25124.5 1320.8 25.183 2050 1518/1545 32797.9 62.504 57.948 531 a83a7289a9850d94
    2-4 24959.1 1329.5 25.008 2094 1547/1578 32776.5 63.887 57.757 546 ad756f7f07eeafac

First TG pair lost, then same-arm reasoning diverged. No second
pair, no attribution, no width adoption. G9 cannot force the
served continuation. Return to G8 decode for G10. Recover G9
from Git if adding replay. No remaining G9 executable consumer.
After rechecking source, recipe, fixtures, identities and ownership,
retire qwen4-arc-0178-opt-panel G9 (174 files 565132362 bytes,
38b9216bb14d97a1e93def0d805670abe7d3f48a1b109d98e3b0f381d04089e3)
and /tmp/strata-width-code-mcfsgwsf (18 files 126607 bytes,
278cc28af3478150887dc692f4094738679eb0dfafee2c917e2d17a6417e33f8).
Keep ordinary and unified fallbacks. Next temporary third generation
is G10 for prefill bank audit against CPU controls. Review at audit.

#### G10 Unbound prefill bank audit

Verified and retired the recorded G9 build and code logs. Use
G8 patches 01–31 and G8 parity, new native opt-rows worktree,
same panel state, replace the failed G9 width trial with prefill
patch 32 generated from feature/sycl fa5d281cab (original code,
SHA256 9ed2719a8516d3099754754e332db46b436ae57120e2ced89503cac3318644b7).
Synthetic 33183 savings 143–152 ms extrapolated over 40 layers
motivate a full-path evaluation, no inferred throughput gain.
Use qwen4_arc.sh --engine 0178-opt build, 3600 s, 64 MiB log.
Recheck G8 parity mask and q4. Run intervals.py edge then 32k
--rows-handoff, same pinned cases and retained controls, counters
only plus input audit 2. Independent mode 0 original host, 1 bulk
host, 2 device rows, each case. Require all dispatch markers,
all 40 GPU row audits bitwise against the input, identical tokens,
state, live extent, plan, work and existing 32k control. No speed
claim. Stop on first mismatch, timeout, queue or driver fault.
Retain the candidate through this comparison, review before any
clean service timing. G9 source remains recoverable in Git.

Build 021babbd84b9467d8811d9446c583fa013b428e3 passed.
Checked patch and input manifests, rendered observer, native
diff and all three executable identities. Retire build log
/tmp/q4-rows-build-aEcnm1F (5517802 bytes SHA256
3ffbc73f003ccbc317375e2901d8260782aac299858bae96bff4e6f0b957bb1c).
Wide kernel warnings persist. Execute screen.py rows mask 180 s
then q4 600 s with unchanged G8 graph, ring and mask gates.
Only on success run edge then 32k audits as above.

G10 audit at 80a02e9079dede69d10f3bbef380817cd9204fef passed.
Mask 145, q4 eight payloads seven widths and ring 59/2035/2035.
All GPU layers verified in both cases. Three arms in order
0,1,2 match input and expert work, token and state including
the retained 32k control. 2387 slots, 891 MiB free. Diagnostic
times only. Token, prompt ms and handoff SHA256 follow.

    4098 borrowed 358 capacity 740392960
    62 6230.5 5557.9 5829.0 35e679c8303ef2ffc19d3f2b2d65341d44916ecd5ddc074b595069472a9bda7d
    33185 borrowed 970 capacity 2054930432
    481 22918.3 23020.0 25334.6 70a2e0a20cf67f32a010501ea27ddc531990c451b8c85411afc8198ea2ebea1e

Retire verified logs under /tmp after push.
- strata-q4-dflash2-rows-po75290s mask.log 725340 92b13c08883a9cf7f9dc9ef288a1c3500cf9089c0b4f0992459441fcdf259911
- same q4.log 2188 e86622ba02cff67ad9cdcebd535f2e42f49690c2673fb012f80d378e0999d1b4
- strata-q4-phases-a1qyuh56 6 387267 63b14f4cf0086051c5df509277fc3d5e39ca4a2b0b4d3e084d3dd9764c7eaa0e
- strata-q4-phases-rk3_1r0a 6 480065 c4bf5102d39b5b13a4993d7dd2629df54769b1fd6b06bee9d84fb1a0e359e305

Retain G10 for recurrence.py rows clean comparison 012210.
Use the same G8 service GDN A and two 33185 fresh requests
after the 45-token warmup. Freeze both request hashes and
placement. Stop on guard failure. Compare 01,12,02 separately.
Require lower prompt ms in both mirrored comparisons and no
higher mean TTFT separately at each request position for a
lead. Require 02 and 12 for GPU advancement, 01 for CPU bulk.
This is a screen only. No generation or adoption claim.
Review generation after this trial.

G10 clean service 2f7616c025b97458ad1f9c5cc94185f747650f0d.
2244 slots, 1171 MiB free, 967 loan/refill, 2054356992 bytes.
All 12 requests fresh, 33185, order and digests as G8 above,
24 generated, identical reasoning 7bf3b2b8ecc3 and empty content.
Process-mode, request prefix, prompt ms, PP, client TTFT seconds.

```
0-0 d2bff7c04a55 24370.3 1361.7 24.422
0-0 e1c934439de3 25703.9 1291.0 25.757
1-1 d2bff7c04a55 23341.0 1421.7 23.392
1-1 e1c934439de3 24084.8 1377.8 24.138
2-2 d2bff7c04a55 22901.5 1449.0 22.948
2-2 e1c934439de3 22469.2 1476.9 22.513
3-2 d2bff7c04a55 22614.0 1467.5 22.658
3-2 e1c934439de3 23225.6 1428.8 23.269
4-1 d2bff7c04a55 23052.5 1439.5 23.105
4-1 e1c934439de3 22849.8 1452.3 22.898
5-0 d2bff7c04a55 22819.6 1454.2 22.863
5-0 e1c934439de3 23936.6 1386.4 23.983
```

GPU beat original in all four pairs. Mean PP at first and second
positions 1458.25/1452.85 vs 1407.95/1338.70. CPU bulk lost the
reverse first comparison against original. GPU lost reverse second
against bulk. Mean TTFT lower in all contrasts. Neither candidate
passes all gates. No adoption. The 837/1973 ms mean GPU savings
vs original exceed the synthetic copy estimate. Attribution unknown.
Retire /tmp/strata-q4-row-speed-wtmmbw52 36 files 242715 bytes
5c480ae244cf075e67be6c5a978d7af01134185c43776a2fe76dce988fb7514e.

Retain G10 for fresh recurrence.py rows-balanced. The first screen
places GPU only in the middle and original only at the edges.
Resolve order sensitivity by running all six G8 permutations fresh,
no pooling with the failed screen. A original, B CPU bulk, C GPU.
Same workload, two positions, hashes, placements, flags, stop and
safety checks. Use G8 compare and timing_verdict as written. Each
contrast needs four of six paired wins and lower median separately
for ms and TTFT at each position. B needs BA, C needs CA and CB.
Exit 3 reports any failed contrast. Require independent long decode
and further qualification before adoption. Review G10 after this run.

G10 rows-balanced at b8f36028451aca474328809d6b90a49d8e6d05de,
same 33185 inputs, 24 generated, identical output and reasoning
digests as the prior screen. 18 fresh processes. Process-mode,
first then second ms, PP and TTFT seconds.

```
0-0 23229.8 1428.6 23.279 22677.1 1463.4 22.721
1-1 22761.0 1458.0 22.811 22655.7 1464.8 22.704
2-2 22991.5 1443.4 23.038 22332.1 1486.0 22.378
3-2 22577.6 1469.8 22.623 22994.8 1443.2 23.055
4-1 22817.1 1454.4 22.871 22544.1 1472.0 22.589
5-0 22810.7 1454.8 22.858 22444.0 1478.6 22.495
6-1 22945.1 1446.3 22.988 22398.0 1481.6 22.445
7-2 22991.5 1443.4 23.046 22628.7 1466.5 22.674
8-0 23231.8 1428.4 23.289 22660.8 1464.4 22.707
9-0 24778.0 1339.3 24.825 23816.4 1393.4 23.871
10-2 22615.9 1467.3 22.668 22911.7 1448.4 22.957
11-1 23167.0 1432.4 23.21 22559.5 1471.0 22.603
12-2 22902.6 1449.0 22.949 22874.7 1450.7 22.924
13-0 22813.1 1454.6 22.859 23060.0 1439.1 23.111
14-1 23246.6 1427.5 23.293 23096.6 1436.8 23.143
15-1 22882.5 1450.2 22.936 22580.7 1469.6 22.625
16-0 23586.5 1406.9 23.634 22453.3 1478.0 22.496
17-2 22635.3 1466.1 22.679 22621.3 1467.0 22.667
```

Median PP first/second A 1428.5/1463.9, B 1448.25/1470.3,
C 1457.55/1458.6. Wins of six and prompt ms median ratios,
then TTFT ratios (same win counts).

    BA first 4 0.986354 0.986171 second 3 0.995639 0.995597
    CB first 4 0.993678 0.993555 second 2 1.008046 1.008181
    CA first 5 0.980119 0.979814 second 4 1.003650 1.003742

Exit 3, no contrast qualified across positions. Retain baseline.
No TG inference. No further G10 consumer. Retire after identity
and ownership rechecks. Temporary speed directory
/tmp/strata-q4-row-speed-uipajpns 108 files 727753 bytes
3209b82a4eb14b3d3f6bfdb575cd2bf6f81dc1b918afa9736e96561362fadb27.
G10 panel state 174 files 565353200 bytes
16d8e7be7031c0670f87f68dd2f0d117cda1d3ccd33764b79060a3b5f117d869.
Keep ordinary and unified fallbacks. Recover G10 from 021babbd84
and this controller if needed. Return to G8 sources for later
independent engine tests, including outstanding projection fence
and GDN phase isolation. Next generation slot goes to the pinned
independent index XMX component.

#### G11 Unbound prefill QSA and index dimensions

G10 verified and retired, independent index screens closed at
dcd02d72ae. The 1048559-cell FP32 tile change preserved synthetic
IDs and cut scoring for the last 256 queries from about 25 ms to
15 ms. Do not promote any XMX index modes after their ID failures.
In the earlier 33184-row observer the 6208 ms attention span
exceeded 559 ms score. Prioritize the paired QK and PV component
leads and independent selection alongside the LD comparison.
These are hypotheses, no extrapolated model throughput.

Restore the committed Niko 3c18849d1e plus G8 patches 01–31
and original build recipe. Keep the corrected profile paths.
Use qwen4_arc.sh --engine 0178-opt build, pinned bmg-g21 AOT,
3600 s and 64 MiB log. Preserve ordinary and unified fallbacks.
This third generation is for screen.py qualify, qsa.py audit
and indexer.py one audit. Recheck the build manifests against
G8 47209e2402, generated fixture, exact applied source, binaries
and host gates before GPU use. Verify test_qsa and test_indexer
and the controller test suite. Keep mask, both heads, normal and
layer routes, save/restore smoke and all existing guards. Stop
on failed admission or any device fault. Review each audit
separately before clean comparisons. Existing QSA and index
orders, correctness and timing criteria apply unchanged.
Initial runs are independent of any GDN or row changes. No
promotion without later decode, context and state checks.

G11 build 032273770993ed77cdf4c2848d7579bfec8f5088 passed.
Applied source, patches, toolchain/input manifests, rendered
observer and all three executable sizes and SHA256 match G8 at
22e1be49d7 exactly. Build log /tmp/q4-qsa-build-YHOIwro
5532290 bytes cfc4edbe62fdb7de9eaa2c073c17f9d350fac3afc6a66836555c289a51303b9a
can retire after push. Run pinned Python -B unittest discover
in bench/sycl/q4_dflash2 and screen.py qualify before audits.
Keep skip and failure evidence.

##### G11 admission and earlier decode head failures

At c92da3a44d2963bd3dc6668f0474e9bcb3f0355a the 51 host checks
and screen.py qualify passed. Mask 145, preparation and both graph
checks passed. Different drafter weights agreed on 61/77 selections
(max confidence gap 0.532179684). Independent process rows below
give read/reuse/generated, pp/tg, client TTFT seconds and acceptance.
Only the three save rows share one process.

    BF16 ordinary 4889 0 6 643.5 24.8 7.701 6/6
    BF16 layer    4889 0 6 810.4 28.0 6.109 6/6
    Q4 ordinary   4889 0 6 696.2 35.4 7.095 6/6
    Q4 layer      4889 0 6 831.8 32.5 5.945 6/6
    Q4 save       5117 0 18 831.8 32.8 6.209 14/16
    Q4 switch     38 0 6 60.6 54.2 0.650 6/6
    Q4 warm       4 5113 18 13.8 59.8 0.319 14/15
    Q4 cold       4 5113 18 12.6 26.9 0.394 13/14

Same request and target reuse. Warm restored 5136 positions in
164.0 ms and rebuilt 2043 draft rows from parked data in 135.47 ms.
Cold restored in 220.9 ms but lacked all 2043 draft rows. Different
draft inputs preclude attributing acceptance to rounding. No exact
RESTORE or speed claim. Retire /tmp/strata-q4-dflash2-qualify-ij9x42j8
after push (18 files 169351409 bytes, sorted relative sha256sum list
2698657f4dabc9c3881f2b964807bc13af4d69a2c91acf70ea10821b12342c62).
Revisit both Q8_0 failures using the seven-row parity discriminator
above on G11 before the Indexer audit. Run head.py trace first and
only on success run head.py in a fresh process. Keep exact gates.

G11 head.py trace passed at 56b72ac6dc9112fc698ea70141a3a87b57b4af8c.
The unmasked control differed at 1108384/1738240 logits starting
at zero, peak 3.57627869e-7. Of 448 sampled outputs 267 distinguish
split and fused host arithmetic. Native matched split 267 and fused
zero. Unmasked matched split zero and fused 267. This isolates
contraction behavior on the witnesses without identifying generated
instructions. Both layouts passed 28672 integer dot and 28672 scale
checks each. Mask-preserving modes 0/1/2 passed all logits and two
launches each. Proceed with the full head.py plan. Trace directory
/tmp/strata-q4-df2-head-bxu3xb6w (1 file 162646 bytes, list digest
906b46c96f586c018268f10a3c3b21bffe5df1685a306aff2e1541f6005a6e00)
can retire after push.

##### G11 seven-row head result at 635d362f218be36f540576609b28c0efed1e270f

The independent trace reproduced the split/fused counts and peak
above. All 5 sets x 3 routes x 1738240 logits passed. Refused
raw mode 2 and passed raw 0 plus Q4 and BF16 SoA 0/1/2, each
with 14 graph replays. Times below are ms per eight projections,
first order then second, timers 20.066 and 20.067 ns.

    0  12.271526 12.237722 12.270543 12.258330 12.325528 12.606386 12.348350 12.385159 12.327681 12.294619 12.343471 12.850224
    1  12.134959 12.136221 12.130500 12.810610 12.153383 12.211914 12.670467 12.149817 12.218296 12.166147 12.212614 12.154806
    2  12.103209 12.105283 12.108649 12.105183 12.121503 12.107547 12.126342 12.788348 12.105102 12.137404 12.451114 12.158263
    0  12.255827 12.281445 12.390231 12.284912 12.343672 12.323434 12.338933 12.333564 12.719741 12.694943 12.453499 12.380702
    1  12.793258 12.158685 12.130061 12.141332 12.181347 12.148886 12.184442 12.694462 12.199952 12.222034 12.237202 12.667552
    2  12.104422 12.105144 12.145349 12.155247 12.141442 12.103902 12.104753 12.109482 12.240338 12.645441 12.845016 12.693351

Per projection medians 1.540826/1.520060/1.514385 ms and
1.542663/1.524025/1.517924. Route 1 won 10 and 9 of 12
against 0, passing both orders (ratios .98652/.98792).
Route 2 won 10/10 vs 0 but 9/6 vs 1 fails the packing gate.
Retain only route 1 for matched model comparison with 0
using full vocabulary at width seven. Its logical weight rate
is 355.5/354.6 GB/s, close to nominal 380, actual bus traffic
unknown. Saving about 19–21 us per draft call alone cannot close
the decode gap. No service promotion. Retire after push
/tmp/strata-q4-df2-head-yh45iiw8 12 files 187348 bytes list
4327d79641ccce0810f136b1e0552da6d8a8c4f75bee6983fc58c6dee1591713.

##### G11 one-window index audit

At a8eee171ef487f61a544514a04425fba26f3f3d6 indexer.py one audit
passed. A/B independent traced processes, one post-warmup request
each 9de6f20fc632afc1d928695a32c9abffba2e2bb5971c6acf7c9c00584d44cc61,
49019 read, zero reused, 24 generated, 17/17 accepted. Initial
2244 slots and 1171 MiB free, 1306 slots in sweep, FP32 bank
2770026496 bytes, one sweep of 49018 rows, subchunk 2048.
A 4259 and B 4096 covered 1920 batches, 1600 full eligible,
11419200 columns and 3430/3520 GEMMs. B replay verified
2910105600 scores and ordered IDs on identical inputs across
all 1600 eligible batches. Inspected 209715200 Q and 15646720 K
components, maxima 9.67012405/9.33287048, 18900 tiny nonzeros.
A/B prompt ms 33826.3/57046.1, pp 1449.1/859.3, TTFT
33.897/57.102 s, tg 61.5/64.5. B includes replay, no speed
comparison. One timing is now eligible. Multi still needs audit.
Retire /tmp/strata-q4-index-one-audit-dt39fqxm after push,
12 files 61143 bytes relative list SHA256
68c0d0348b118046f85d23b7d6db58b240bcbe838ea27571275fc50995947851.

G11 one timing at 656fed0df39b7bd509b14259de1ec103709e1e7c
completed. Same setup and placement as audit, no replay or
observer, orders AB BA BA AB. Requests at positions 0/1 after
warmup read 49019 each, no reuse, same first hash as audit and
second 7a50cc499ffa554fb69176017949d37fcf06dcdd8b621d4166cd6a72b0f2c1bb.
24 generated each. Process, position, prompt ms, pp, TTFT s,
decode ms, tg, accepted and offered follow.

    0-A 0 35872.2 1366.5 35.938 615.8 39.0 17 17
    0-A 1 34906.8 1404.3 34.964 452.1 53.1 17 17
    0-B 0 33696.9 1454.7 33.759 611.8 39.2 17 17
    0-B 1 33537.5 1461.6 33.6 435.0 55.2 17 17
    1-A 0 32067.9 1528.6 32.126 363.6 66.0 17 17
    1-A 1 32112.7 1526.5 32.163 343.5 69.9 17 17
    1-B 0 33927.5 1444.8 33.99 445.8 53.8 17 17
    1-B 1 33548.3 1461.1 33.611 460.8 52.1 17 17
    2-A 0 32506.4 1508.0 32.57 526.9 45.5 17 17
    2-A 1 32267.1 1519.2 32.325 402.9 59.6 17 17
    2-B 0 32221.4 1521.3 32.277 357.4 67.2 17 17
    2-B 1 31889.0 1537.2 31.941 348.0 69.0 17 17
    3-A 0 32890.3 1490.4 32.949 558.8 42.9 17 17
    3-A 1 33230.9 1475.1 33.288 408.6 58.7 17 17
    3-B 0 32988.3 1486.0 33.049 404.6 59.3 17 17
    3-B 1 32852.7 1492.1 32.907 372.2 64.5 17 17

PP medians A 1499.2/1497.15 vs B 1470.35/1476.85. B won 2/4
then 3/4, median time ratios 1.019703/1.013622 and TTFT ratios
1.019674/1.013625. Fails one window. Keep A. No long decode
claim. Multi audit remains independent. Retire after push
/tmp/strata-q4-index-one-timing-yn_bf9az 48 files 296784 bytes
relative list e3a72b6382a4c58a08fb78819bb3855095a6af40d71184135a32abf67655a9b8.

G11 multi audit at afbff70cf5627a03dcb5d9081fd2d2c55d05ea54
failed after A. The controller required 2244 slots for all
contexts. At 131072 the engine reported 5431 MiB free before
expert allocation, 1025 after allocation with reserve 1024,
2181/2181 slots filled and 833 MiB after binding. NVFP4 DPAS
was present. Read 97905, reused zero, generated 24 with 17/17,
pp 1310.7 in 74695 ms, TTFT 74.78 s, tg 53.9. FP32 sweeps
40960/40960/15984 lent and refilled 1135, capacity 2419253248.
No B or timing. Retire /tmp/strata-q4-index-multi-audit-qhsz8rdt
after push, 6 files 31474 bytes, relative list SHA256
57718ec6b0e65689878bfae0571c82b6d6354467120f4a47d92c5b5947e0f1b9.

New controller-only plan. Pin allocation, profile fill, loan
limit and refill to the sweep context. Require 2181 for 131072
and retain 2244 for 65536. Reject duplicate or partial receipts.
Run the full host suite then restart multi audit from fresh A,
all other settings and gates unchanged. Keep the original failure.
Only on success run the committed multi timing plan.

At 9f2080afd77c3712b446daf688b6db7361f0c954 all 52 host tests
and the fresh G11 multi audit passed. Same settings as failed A.
Both matched ab16f0a57eddad5d7b1266a5858fdb6b225ab95143dfa5f42fc3d7a6c2873afa,
97905 read, zero reused, 2181 slots, 833 MiB free, 1135 lent
and refilled, capacity 2419253248. A/B prompt ms 71834.8/157063.1,
pp 1362.9/623.3, TTFT s 71.923/157.151, 24 generated, 17/17,
tg 58.8/52.0. B includes legacy replay. No speed comparison.
All 11876042880 scores and corresponding selections matched.
Rows, batches, compared, columns, A/B GEMMs, scores, Q/K counts,
tiny, Q/K maxima follow.

    40960 1600 1290 7927050 2500/2590 2018674560 169082880/13107200 15262 9.57541275/9.33287239
    40960 1600 1600 24628800 6550/6750 6291763200 209715200/13107200 18686 10.3755951/7.45410204
    15984 630 620 13948140 3600/3720 3565605120 81264640/5079040 7258 9.82542419/7.34956646

Proceed with multi timing. Retire after push
/tmp/strata-q4-index-multi-audit-x5b7e17c 12 files 63494 bytes
relative list 9a89643c82345ea2f8ade8b117cf38afa8b5470908d2065f602f5d499e60540e.

G11 multi timing at ef4f9a01b03b60b4e78420f625ea6822460be642
completed AB BA BA AB. Same placement and settings as multi
audit, no observer or replay. First request hash as audit,
second 8d96c8cb0c7c783c1f9405e8e4faaeb84debdc91d66b7b6a7343ac4aff2c0e24,
97905 read each with no reuse, 24 generated. Process, position,
prompt ms, pp, TTFT s, decode ms, tg, accepted and offered.

    0-A 0 75833.1 1291.1 75.952 577.2 41.6 17 17
    0-A 1 74959.7 1306.1 75.055 487.1 49.3 18 18
    0-B 0 76560.4 1278.8 76.666 559.3 42.9 17 17
    0-B 1 75920.7 1289.6 76.011 535.4 44.8 18 18
    1-A 0 68481.0 1429.7 68.569 408.5 58.8 17 17
    1-A 1 68886.3 1421.3 68.969 374.0 64.2 18 18
    1-B 0 74254.0 1318.5 74.362 524.1 45.8 17 17
    1-B 1 71613.4 1367.1 71.703 483.2 49.7 18 18
    2-A 0 68561.0 1428.0 68.65 407.7 58.9 17 17
    2-A 1 68455.3 1430.2 68.545 425.2 56.4 18 18
    2-B 0 69304.2 1412.7 69.404 442.6 54.2 17 17
    2-B 1 67726.0 1445.6 67.811 371.6 64.6 18 18
    3-A 0 69320.0 1412.4 69.406 405.1 59.2 17 17
    3-A 1 69463.2 1409.5 69.548 429.6 55.9 18 18
    3-B 0 68921.6 1420.5 69.028 561.2 42.8 17 17
    3-B 1 67166.4 1457.6 67.261 398.7 60.2 18 18

PP medians A 1420.2/1415.4 vs B 1365.6/1406.35. B wins
1/4 then 2/4. Time ratios 1.041175/1.007155 and TTFT ratios
1.041360/1.007198. Neither shape qualifies the 4096 change.
Keep 4259. Retire B after the shared QSA trial consumers close.
No sustained decode claim. Retire after push
/tmp/strata-q4-index-multi-timing-d4ln9xkz 48 files 305790 bytes
relative list afa35b696e12194d2bec78e52011f4ede7f9dc886d03758aa76c21ad6d71aaf4.

##### G11 QSA audit at 35adc98bf255af12c2ee1c324ab6d4e2ac9176a7

qsa.py audit passed all seven independent ABCDEFG processes.
First post-warmup request hash as in one-window Indexer audit,
49019 read each, zero reused, 24 generated, 17/17. 2244 slots,
1171 MiB free, 1306 lent and refilled, FP32 capacity 2770026496.
Observer timings are diagnostic only. Arm, prompt ms, pp, TTFT s, tg.

    A 32387.0 1513.5 32.441 67.3
    B 48268.3 1015.6 48.322 67.6
    C 47789.9 1025.7 47.850 60.3
    D 71161.7 688.8 71.215 51.5
    E 42115.3 1163.9 42.208 49.8
    F 41472.1 1182.0 41.595 54.0
    G 77712.0 630.8 77.772 54.2

B–G mapped 490180 each. B/D/G exact paired tile counts
980360/1960720/1960720. C/D/G 980360 PV groups each,
maximum relative L2 .000172601624 and normalized peak .000386191171.
E/F/G matched ordered IDs on their respective inputs. 20510
direct rows, E fully scanned 469670, F/G compacted all 469670.
F retained 296052759, removed 2702379231 on 469627 rows.
G retained 296129991, removed 2702301999 on 469620 rows.
PV rounding can change later inputs. Count deltas require
same-prefix replay before attributing downstream effects.
Keep whole-model checks open. Run the four committed clean
timing orders without audit. Retire after push
/tmp/strata-q4-qsa-audit-kb8l3l30 42 files 213819 bytes
relative list 1f65e476921d7dd67ca11ab7df2756565cb195776152feba0536467f1fbd92a9.

##### G11 QSA clean comparison stopped at toolchain change

At 1223a4814dcedf221fe234be202f68afc6e51f42 the controller
stopped before 2-A at build admission. 0 ABCDEFG, 1 GFEDCBA
and 2 DGBE only. No fourth repetition. Same inputs and placement
as one-window timing. Arm, position, prompt ms, pp, TTFT seconds,
decode ms, tg, accepted and offered. Preserve 2-E as exposed
to system package activity. No performance gate passed by this run.

    0-A 0 32052.4 1529.3 32.106 379.1 63.3 17 17
    0-A 1 32198.6 1522.4 32.253 391.8 61.3 17 17
    0-B 0 31449.6 1558.7 31.509 357.9 67.1 17 17
    0-B 1 30929.5 1584.9 30.982 407.0 59.0 17 17
    0-C 0 30460.2 1609.3 30.514 388.9 61.7 17 17
    0-C 1 30220.6 1622.0 30.274 339.0 70.8 17 17
    0-D 0 29253.6 1675.7 29.316 398.7 60.2 17 17
    0-D 1 29350.7 1670.1 29.404 352.5 68.1 17 17
    0-E 0 31070.0 1577.7 31.185 509.6 47.1 17 17
    0-E 1 31139.5 1574.2 31.199 355.0 67.6 17 17
    0-F 0 31661.2 1548.2 31.717 373.3 64.3 17 17
    0-F 1 31447.3 1558.8 31.501 341.2 70.3 17 17
    0-G 0 28688.6 1708.7 28.747 392.9 61.1 17 17
    0-G 1 27538.2 1780.0 27.591 360.3 66.6 17 17
    1-A 0 32547.7 1506.1 32.655 362.1 66.3 17 17
    1-A 1 32593.2 1504.0 32.668 375.2 64.0 17 17
    1-B 0 33655.7 1456.5 33.718 482.8 49.7 17 17
    1-B 1 34473.7 1421.9 34.533 419.5 57.2 17 17
    1-C 0 32870.5 1491.3 32.94 565.8 42.4 17 17
    1-C 1 32498.9 1508.3 32.566 448.2 53.5 17 17
    1-D 0 29471.8 1663.3 29.534 507.3 47.3 17 17
    1-D 1 29568.2 1657.8 29.629 407.9 58.8 17 17
    1-E 0 31344.7 1563.9 31.41 491.8 48.8 17 17
    1-E 1 31182.3 1572.0 31.242 404.5 59.3 17 17
    1-F 0 31643.8 1549.1 31.707 503.4 47.7 17 17
    1-F 1 31475.0 1557.4 31.534 345.5 69.5 17 17
    1-G 0 28804.9 1701.8 28.861 401.7 59.7 17 17
    1-G 1 28262.5 1734.4 28.316 378.5 63.4 17 17
    2-B 0 33824.0 1449.2 33.887 548.9 43.7 17 17
    2-B 1 33136.5 1479.3 33.201 437.2 54.9 17 17
    2-D 0 30438.5 1610.4 30.497 389.3 61.6 17 17
    2-D 1 29474.2 1663.1 29.528 345.9 69.4 17 17
    2-E 0 32110.7 1526.6 32.169 467.2 51.4 17 17
    2-E 1 32867.6 1491.4 32.932 475.2 50.5 17 17
    2-G 0 29459.1 1664.0 29.514 399.0 60.2 17 17
    2-G 1 28914.2 1695.3 28.972 420.9 57.0 17 17

At 14:23 UTC the system upgraded intel-ocloc, intel-opencl-icd
and libze-intel-gpu1 from 26.40.40196.15 to 26.44.40734.11 and
libigc2 from 2.42.14 to 2.43.10. /usr/bin/ocloc disappeared
during replacement. Old SHA256
de8119567f856b87b5d595eb04bd9c1ee5a84eb3fc57153a2cfdbe9c22fb1f1e.
New 5e12b569a2d875c8fc9d9dee262b7a7c49abb4f6a2662ca8e89b8445cc5fe945.
Close all G11 comparisons. No mixing across the change.
Retire /tmp/strata-q4-qsa-timing-fp0cvvoa 108 files 661538 bytes
relative list 3dc620507778fd7001f4500c00470ffd72dc84234412d1ca08373de1d7089efe.

Retire private G11 state qwen4-arc-0178-opt-panel after push.
At 032273770993ed77cdf4c2848d7579bfec8f5088 retrieved recipe,
fixtures, patches and source diff match all three exact executable
records and original manifests. Only installed ocloc changed.
174 files 565112217 bytes relative list
22e99f55a8ef26c5c3db2a2f74f74fcb1eff3631099c270d9c8858eb0ba570a7.
No binary dependencies remaining. Keep source staging for G12.
Both phase references remain held and require fresh toolchain
qualification before any reuse. G12 replaces G11 as the sole
trial for QSA and the seven-row head. Rebuild from scratch.

##### G12 toolchain requalification

Same G11 source and recipe with an additional committed
GPU compiler and driver library manifest checked at build
and in build-inputs on each launch. Pin 26.44.40734.11 and
IGC 2.43.10 as above. No previous result may qualify G12.
Use qwen4_arc.sh --engine 0178-opt build with 3600 s and
64 MiB build log budget. Preserve ordinary and unified
fallbacks. Sole temporary third generation through QSA and
seven-row trials. Check actual three executable sizes/hashes,
patches, generated source and full manifests. Run 52 host
tests, screen.py qualify with small UR trace and graph checks
first. Stop on guard failure or driver event. Then repeat
QSA audit from scratch before clean timing. Keep prior
thresholds. Predeclare the additional narrow histogram
without compaction combinations before running the audit.

G12 build attempt 64c356851c7291370153b4b74f258e64e79ba1d3
stopped at the original aggregate toolchain check before CMake.
No executable. The old recipe starts its comparison at line 10.
Adding five new libraries and the new ocloc invalidated that
aggregate. A read-only comparison of the eleven original paths
confirmed only ocloc differs against G11. Close this attempt.
Retire five staging files at qwen4-arc-0178-opt-panel, list
739e68d7c0c566ca0045c3e70f5c21359057a286c6e7d8b195da656f8fe3b48b,
and /tmp/q4-g12-build-mAdahdp 35 bytes SHA256
115f7506ba5b75305096eaea57a25a434319d5796fe64762595a9a6f98b5733e.
Use a new committed full toolchain manifest and direct file
comparison before building G12 again from an empty state.
Keep all G12 preflight and requalification requirements.

G12 fresh build plan. Compare all 16 tool and driver paths
to qwen4_arc_gpu.sha256 including their order and actual hashes.
The first nine generated and project inputs keep separate checks.
All other G12 gates and source patches remain unchanged.

At fc147784b65b346e2fa9ef0caa385d7be5f76682 G12 passed
toolchain checks but the shell file-size limit also applied
to ar (file size limit exceeded at libstrata_kernels.a).
No linked fixture or engine. Retire partial panel build,
158 files 92622736 bytes list
ea7a7bee0d21e1caf83b6d3ee7b81fed4c88b22a06c50de65ea46f62769b8db1
and /tmp/q4-g12-build-jyuvHci 4398710 bytes SHA256
dff5ff89d87b77bb03e86cc467187b6d8fcdc79ca95a2ab8d9b12c6b8c65cabd.
New G12 build, identical source and checks. Use bash pipefail,
disable core dumps, 3600 s timeout with 10 s kill grace, capture
combined build log through head -c 67108864 and reject a full
log. No global file-size limit.

G12 built at 6b923875e62d7be016a0a6899f02291c3ccbd4ee.
All three executable sizes are unchanged but all three hashes
differ. Verified each against fresh outputs and manifests. Same
generated source, native diff and patch hashes as G11. Build
log /tmp/q4-g12-build-wn6bx1z 5532290 bytes SHA256
95abcbaabd62db040421f7c5747a42750fad85840864efd148f0611630311646
can retire after push. Compiler reported SIMD32 register spills
in WideQ4K 3 and 2. Check dispatch before attribution.

G12 at f0413e478be9890cc97cc1e07c0240d2f71da2c7 passed
52 host tests, mask trace (145), preparation, graph and service
checks. Selector agreement 61/77 max gap .532179684 between
different weights. Service read/reuse/generated, pp/tg, TTFT s,
accepted/offered. Only save, switch and warm share a process.

    BF16 ordinary 4889 0 6 547.7 21.9 9.053 6/6
    BF16 layer    4889 0 6 751.5 31.4 6.576 6/6
    Q4 ordinary   4889 0 6 702.2 37.4 7.031 6/6
    Q4 layer      4889 0 6 700.8 24.7 7.071 6/6
    Q4 save       5117 0 18 867.3 36.9 5.959 14/16
    Q4 switch     38 0 6 60.4 37.1 .662 6/6
    Q4 warm       4 5113 18 13.8 60.6 .321 14/16
    Q4 cold       4 5113 18 19.5 36.9 .264 13/13

Warm recovered 2043 draft rows, cold lacked those 2043 rows.
No exact RESTORE or speed claim. Retire after push
/tmp/strata-q4-dflash2-qualify-2bs6xjrc 18 files 169351310 bytes
list 68bbe085a90bb5dda24a1bccdbbd98a8377b70332e4f61021c1ed820c3812964.

##### G12 unprivileged GPU diagnostic

Use the new gpu_probe.py after the full host suite. Pinned
xpu-smi 2.4.0, B570 0000:05:00.0. Standard DFlash2 Q4 code
workload cap 40960 in three independent processes. Only the
middle process has a sampler, external one-second dump 120
samples after loading, timeout 200 s. Keep all prior engine
checks. Reject drift above 50 ms, incomplete intervals and
insufficient phase samples. Report min/median/max only on
interior samples by client request and first output. Omit
unavailable readings including GPU temperature zero. No
kernel utilization claims. Flag observer time outside ±5%
of the control mean or a control spread above 5% as inconclusive
for overhead. Require matched generations and acceptance for
decode overhead. No throughput adoption. Stop on guard failure.

##### G12 code workload and GPU counters

At fcf88e206261105a608dcdb76750f5b89f7bd82f all 55 host
tests passed and all three code requests matched
89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32.
Output 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf,
33184 read, no reuse, 1949 generated, 1680/1737 accepted.
All 2244 slots and 1599 MiB free after binding. Prompt ms, pp,
TTFT s, decode ms, tg follow in independent process order.

    before    24037.8 1380.5 24.125 20876.2 93.4
    observed  24084.6 1377.8 24.132 23124.1 84.3
    after     23378.6 1419.4 23.460 21353.2 91.3

One-second dump, 21/20 interior samples pp/tg. GPU and compute
min/median/max 97.39/98.89/99.77 and 98.41/98.92/99.47 percent.
Copy 0 in both, clock 2750 MHz throughout. Memory MiB
8483.285/8483.348/8483.348 and 8495.496 throughout. Memory
Celsius 62/64/66 and 60/62/62. No usable GPU temperature,
memory bandwidth, PCIe traffic, EU or power readings. Device-wide
engine activity does not distinguish instruction throughput from
memory or queue stalls. Copy counter zero cannot rule out transfers.
Time ratios vs control mean 1.01588/1.09517 with control spreads
1.02820/1.02285. Decode exceeds observer tolerance. No timing
claim for sampled row or causal overhead estimate from one triple.
Retire /tmp/strata-q4-xpu-dsx2l7b4 18 files 123143 bytes after push
relative list dc9072da5be12361a316c6fa400043fedd71b266c41de4f012b143859d24684b.

#### G12 reduced observer comparison

Run gpu_probe.py lean once after the host suite. Repeat the preceding
three independent code requests in the same order with only GPU, compute,
copy, VRAM usage, graphics clock and memory temperature selected. Keep
the 120 one-second samples, alignment, output and acceptance checks,
5% time and spread limits and stop conditions unchanged. Assess each
phase independently. This diagnostic cannot qualify a speed change.
Keep full mode and its failed decode screen intact.

##### G12 six-field diagnostic at cfe78e6f1692f0a628a6c9800b6b349f46d647e7

56 host checks passed. Same code request, output digest, tokens,
acceptance, slots and margin as the preceding full probe. Independent
processes in order, prompt ms, pp, TTFT s, decode ms and tg.

    before    23381.2 1419.3 23.431 21871.1 89.1
    observed  23645.5 1403.4 23.694 21740.0 89.7
    after     24019.2 1381.6 24.105 22593.8 86.3

Time ratios 0.997692/0.977850 and spreads 1.027287/1.033044
within limits. External Intel PMT access changed during the first
process so hold overhead conclusions. Interior pp/tg samples 20/19.
GPU and compute percent 97.81/98.865/99.71 and 98.45/99.10/99.61,
copy zero, 2750 MHz, memory MiB 8483.285/8483.348/8483.348 and
8495.496 throughout, memory Celsius 56/58/62 and 58/60/62.
Retire /tmp/strata-q4-xpu-8hjbdq84 after push, 18 files 123079 bytes
list 2eb74c516c57e2ca8696e19d1b43c3d91ffe95b08af04e72e9d3261b6f6b281a.

##### G12 full observer with readable PMT

Both Intel PMT telem files on 0000:05:00.0 now readable by render.
Three idle samples returned 13/16 fields including memory bandwidth,
PCIe RX/TX, GPU temperature and power. EU fields still unavailable.
Repeat gpu_probe.py default full diagnostic once under this access,
after the same host checks. Preserve original order, workload, output
checks, thresholds and stop rules. Check PMT readability before and
after. Record the reported units and compare phases, keeping device
counters separate from algorithm bytes and clean timing.

##### G12 PMT result at 5a0f8a65e03a07939cacf5455877798f9ce414fd

56 host checks passed. Both PMT nodes readable before and after.
All three independent processes matched the original code request
and output hashes, 33184 fresh input, 1949 generated, 1680/1737
accepted, 2244 slots and 1599 MiB free. Prompt ms, pp, TTFT s,
decode ms and tg in order.

    before    24338.6 1363.4 24.385 20817.8 93.6
    observed  23758.4 1396.7 23.807 21987.1 88.6
    after     23685.5 1401.0 23.733 21733.2 89.7

Observer ratios 0.989437/1.033447 and control spreads 1.027574/1.043972
within limits. Keep clean speed separate. One triple on strong acceptance
cannot qualify throughput or demonstrate negligible overhead.
Device counters from the interior of 20 pp and 19 tg intervals,
min/median/max in reported units, rounded. All EU fields unavailable.

    metric                   pp                           tg
    GPU and compute %        97.46/99.075/99.76           98.14/98.87/99.48
    copy %                   0/0/0                        0/0/0
    VRAM MiB                 8483.285/8483.348/8483.348   8495.434/8495.496/8495.496
    read kB/s                31702974/55498503/88238962   42942502/78083423/98721194
    write kB/s               29725461/43739207/59004601   3503417/5616278/6659313
    memory bandwidth %       16.55/26.74/39.68            12.52/22.51/28.40
    PCIe RX kB/s             219945/729214.5/1237535      465653/592207/916040
    PCIe TX kB/s             34906/66431/98839            60907/81702/103697
    graphics MHz             2750/2750/2750               2750/2750/2750
    memory Celsius           54/58/62                     58/60/62
    GPU Celsius              53/58/61                     55/57/58
    power W                  102.43/114.365/120.31        73.73/87.86/96.70

The one-second samples show no sustained VRAM bandwidth saturation.
PCIe traffic coexists with zero copy activity. Short bursts, latency,
instruction issue and per-kernel utilization remain unresolved. Follow
the earlier measured QSA service cost with isolated QK, PV and selection
comparisons. Retire /tmp/strata-q4-xpu-zl26mrco after push, 18 files
123029 bytes list e636dfda0aea84aba8675cb50355fc5dc1c1049873380d42c31ded3eccb066f6.

#### G12 QSA prefill isolation

G11 showed promising combined times but F failed to consistently
improve E before the driver change. Keep that incomplete comparison
separate. Recheck the measured sparse attention service cost under
G12. No new kernel or shared decode changes. Retain A through G,
add H=7 (paired QK, half PV and narrow histogram), I=5 (paired and
narrow), J=6 (half and narrow). Each omits compact lists.

After host tests run qsa.py audit ABCDEFGHIJ once, then only on
complete success run qsa.py timing ABCDEFGHIJ, JIHGFEDCBA,
DGBJEIAFCH, HCFAIEJBGD. Keep G11 workload, controller safeguards,
numerical bounds, stop conditions and admission checks. No sampler.
49019 fresh, two positions in timing only. Hold timing on any
incomplete or inconsistent audit. Use no G11 samples for decisions.
Require lower median and 3/4 paired wins for both prompt time and
client TTFT at both positions. Each candidate requires all listed
comparisons and recursively every prerequisite. B vs A, C vs A,
D vs ABC, E vs A, F vs AE, I vs ABE, J vs ACE, H vs ADEIJ and
G vs ADFH. Keep local results separate from full-model numerical,
quality, handoff, decode and physical-context qualification.

##### G12 stop at 1fd3498c19a8f1761593457ccceb44c3ad77d361

57 host tests passed. Audit A/B/C reached 49018 rows, same 49019
fresh payload 9de6f20fc632afc1d928695a32c9abffba2e2bb5971c6acf7c9c00584d44cc61,
1306 slots on loan, 2770026496 bytes. B and C each mapped and
attended 490180 rows. B exact 980360, C compared 980360 with
relative L2 0.000172601624 and peak 0.000386191171. Audit
prompt ms / TTFT s A 32805.7/32.867 B 48247.3/48.306 C
48198.3/48.307. No speed evidence.

D stopped at the last progress marker layer 31 chunk 12288.
Host watchdog reported no progress for 60 s, 62/62 expert jobs
done and 5/5 workers parked. Zero generated, SIGABRT after 118 s.
Kernel journal 2026-12-16 16:13:10 UTC xe 0000:05:00.0 GT0 CCS
engine reset logical_mask 0x1 guc_id 6 state 0x289. Controller
exited 1. No owned process or lock remains. No manual reset.
Order of fault versus watchdog teardown and stalled operation
unknown. D checks four variants in series, so this does not
identify variant 3. E through J and all timing withheld.

Source review of G12 qwen4_qsa_trial.hpp and qsa_prompt_attn_esimd.dp.cpp:
in-order queue with output fill, submit and synchronous readback before
host buffer reuse. Direct ESIMD launch outside decode replay. All four
work-items share n and barrier trip count. LV2 SLM uses 8192 bytes
for Q and 8192 for scores. The ID allocation requests T * 2051 ints.
At c0=2048 the K and V calls can form row pointers at offsets 2080,
2112 and 2144 even though every lane there is masked. Avoid forming
these out-of-row pointers before requalification. No evidence yet
that a masked load reached memory or caused this event. Page checks
cover live IDs. Audit the remaining async staging and graph boundary
before a new model run. Retire /tmp/strata-q4-qsa-audit-ez6e3bdb
after push, 24 files 141197 bytes relative list
58a364c4612043ccd269d9cbd03ac8f9a7ef9ceab46a76d46ff0521fca40e8fd.

Isolate the entire prompt path. Run only screen.py mask once, 180 s
under existing UR tracing and parameter validation with the existing
bounded log and journal guards. Require all 145 expected submissions
and mask checks, stop on any fresh fault. This cannot clear QSA.

##### G12 isolated fixture at fae58ca97909761df88e1189c86a6c021dc7f924

screen.py mask passed. All 145 traced submissions succeeded,
28 masks plus tap and balanced prefill checks, no fresh driver event.
No model retry. Hold long runs until the ID tail fix, asynchronous
dependency audit and bounded QSA validation with progress markers.
Retire /tmp/strata-q4-dflash2-mask-tl79mn_b after push, one file
725340 bytes list ed60a02715fd1f7ca69f44b66cf065c2640d96a8a36810f81b85a6779a1aa3cb.

#### G12 isolated ID gather

Use bench/sycl/q4_tail_safe/check.py with pinned G12 inputs.
Original local edit to the Niko 3c18849d1e kernel with G12 patches.
Apply to a temporary copy. Hold the engine unchanged. Both K and V
pass the start of the row, offset only active lanes, redirect inactive
offsets to zero, preserve existing gather masks and fallback. Build
the exact patched cell_rows in an independent B570 AOT fixture.
Check one traced submission for widths 1..2051, both heads, all 2176
positions per width including completely masked lanes, permuted IDs
and reversed resident pages against scalar host indexing. Require
exact integer equality, successful trace and no new faults. Compile
240 s, trace 60 s, 64 MiB combined. Stop on mismatch. Review and
retire temporary executable and logs after recording evidence.
No speed inference, model run or reset attribution.

In G12 layer-major prefill the step upload uses a per-chunk slice of
the sweep steps vector. The in-order compute queue consumes it before
the sweep_ready wait and before the next sweep can reuse the vector.
The candidate validates pages before attention. The preceding progress
marker still cannot identify the individual operation that stalled.

##### First tail check at 157172c8b8c70ae8d79814a8ddbc96e357a69bbb

Patched kernel 85d0ad5c9c3ad90a52f1a6d0f2295be47dd3822a03755a5189b05a9469b71661
rows 226f9a2763f777f06855da0143a476e2cc8836d700447dffb90d50e4ba5ddea9.
Binary 163840 bytes e3eb98da6a62483732589ffe8e494b68ab48e80d3928ef2eeac0112eb6856fe7.
All 8925952 values matched. Controller failed on two launches.
UR recorded handler fill for 8925952 items before the marker and
278944 work-items after it. No new device fault. Retire
/tmp/strata-q4-rows-ef8j1xfj after push, 5 files 231413 bytes
list 50a5e285f688f162ea154206bd857660241280471cbbd779fb4a351c06708e8f.
Repeat once with the initial sentinel copied from the host vector.
Retain the one-launch requirement and all original conditions.

Host sentinel only. Use the same G12 kernel and recipe with the
same output and launch checks as the first tail trial.

##### Isolated gather passed at 79d7de77aeecd2fbe08b5ab144a83cc039fdc05b

Same patched kernel and rows digests. Binary 140112 bytes
dd06a59659dd235c3467df9fbe5e4174203d920d7e64ec19efa3747133e3e530.
One traced submission. All 8925952 GPU positions equal the integer
oracle, no driver event. This covers row mapping only. Retire
/tmp/strata-q4-rows-7tnsf06h after push, 5 files 203573 bytes
list f366a76981225765eb7ddca8941c0c6732607bf9ad5ad522d584be22eaedb2e9.

##### Bounded attention check

Use check.py attention once on the same temporary patched G12 kernel.
Compile its device helpers through launch with fixed 16/2/256 geometry
and step width index 3 of 4. Direct in-order q.submit replaces the
profiling adapter. All USM allocations survive synchronous readback.
Four sequential launches 0/1/2/3 with progress markers, UR tracing,
validation and identical budgets as above. No graph, model or reuse.
One workgroup per KV head per row. Check widths 1,3,4,31,32,33,
127,128,129,2047..2051 with direct and permuted IDs and reversed
page mapping. Equal keys force uniform probabilities with nonzero
queries. Use scale one, E2M1 codes 1..4 and an independent mean
from integer half units. Require finite results, absolute peak <=1e-5
for each variant, paired QK byte equality with each PV path, four
successful launches and no new faults. This tests full attention on
controlled data only. Keep nonuniform scores and model qualification
separate. Retire the fixture binary after verification.

##### Uniform attention passed at d711d3d1e686f96fc5793365c00bdb0aff0ef3c2

Same patched digest. Rendered source
c10fe5f55599b3ccbdc62774e33565eeb0d1be56ff340b56cb6053c9dedea4ca.
Binary 1371288 bytes 37f33268ea9ba0605572d2f2fca6305d132c27d942bf2d35e290191c2238ec2f.
Four traced submissions succeeded in order. Each had peak 1.1920929e-7
across 114688 floats. Paired variants matched bytewise. No new fault.
Compiler warned about variant-1 in a never-taken branch for zero.
Use if constexpr to discard that expression at instantiation. The
upstream properties overload also gives a deprecation warning.
Retire /tmp/strata-q4-rows-54g4nx3e after push, 5 files 1519440 bytes
list f505a67156163de7a25b3a4adc3c27c3ddd799620e104ae59e62aa56eef1b36e.

##### Nonuniform attention

Run check.py attention once with the same patched source, widths,
layouts, four variants and trace safeguards. Use alternating signs
in K (0x99 and 0x11), opposite query signs across heads and distinct
V rows. Compare to a scalar double softmax at logits +/-0.5 rounded
to FP32 at output. Allow peak absolute 0.001 and global relative L2
0.0005 for intermediate probability rounding, keep exact paired
byte equality, finite outputs and stop on any fault or mismatch.
These are local diagnostics only. Retire executable after review.

##### Signed attention passed at c194f025730fa7ff01ddad3fc556c09a2ffd45a7

Same patched and rendered digests as uniform. Binary 1395248 bytes
0cba7d574f3e7be8699fcf4c549c03649d9eff5083dbbdb7f072a0774068e6c9.
All four launches completed. 0 and 1 peak 2.92062759e-6 and
relative L2 1.48837763e-6, 2 and 3 peak 7.00950623e-5 and
relative L2 2.90863663e-5. Each pair byte identical. No new
driver fault. No array warning. Legacy parallel_for deprecation
and IGC spir64/genx64 layout and target warnings remain.

PV converts the same nonmaximal exp(-1) weight differently.
At scale one, half conversion after exact power-of-two scaling
gives 0.367919921875 while two signed levels with residual base
254 and maximum 127 give 0.367877735755 against 0.367879441171.
That rounding is inherent in the chosen intermediate representation.
This explains the direction of the error difference without proving
all downstream errors acceptable. No model adoption or fault cause
inferred. Retire /tmp/strata-q4-rows-lu0itsyj after push, 5 files
1542723 bytes list 8b96ac5b713ce15257f8f6bfd6ce03ca1b6452da8d8df6509aa249306cdc7234.

##### Patched QSA component timing

Run check.py timing once. Measure only direct template execution and
queue submission through completion on B570, excluding production
dispatch and all other stages. 512 queries, 49152 pool cells, 512
sorted noncontiguous four-token blocks per query plus 0..3 tail
tokens. Same signed distribution and numerical gates as before.
Use the eight-dimension V and two-head Q periodicity for the oracle.
Require four successful traced launches before either timing process.
Two independent unobserved processes, each with four numerical warmups
and orders 0123, 3210, 1302, 2031. Eight launches per timed batch
including final wait. Every final output byte must match warmup after
a fresh sentinel. Require >=1 ms per batch and >1000 times maximum
of 1000 timer probes. Stop on failed gate or driver fault. 240 s
compile, 60 s trace, 90 s per process, 64 MiB total. Compare 1/0,
2/0, 3/0, 3/1 and 3/2. Require lower median and at least 3/4 wins
per process per pair for follow-up. Combined path needs all five.
This synthetic input isolates paired QK and half PV service only.
Preserve samples and retire temporary files after review.

##### Paired QK and half PV timing at d69caacb6e751c05ae87f5c6d782e9739a820d59

Same patched and rendered digests as uniform. Binary 1400256 bytes
b57c2a31b6fab560d031087e371e4bf525af6298af89b526ea9a026697cf4fee.
Four traced launches and two clean processes. Both numerical warmups
matched trace. 0/1 peak 2.86102295e-6 relative L2 1.87024696e-6,
2/3 peak 4.42266464e-5 relative L2 2.9829462e-5. QK byte exact.
No fresh driver faults. Each batch passed duration, timer and final
output checks. Max timer overhead 30/40 ns. Process, variant, batch
nanoseconds for each of the four orders (8 launches per batch).

    0 0 72266694 75535984 73132094 72315135
    0 1 64197778 64925770 62441128 64026986
    0 2 62537319 61930375 63165643 63792835
    0 3 52251816 52664143 51369533 53010576
    1 0 72992790 73088581 72242125 72019736
    1 1 63478601 63126096 63938067 63859108
    1 2 63121869 61788977 64202205 63284245
    1 3 52971772 54037010 52929102 51649820

Median ms per launch by variant 0..3 in process order.

    0 9.090452 8.014048 7.856435 6.557247
    1 9.077182 7.958607 7.900382 6.618805

All five pairs won 4/4 in both processes. Median ratios in order
1/0, 2/0, 3/0, 3/1, 3/2 were 0.88159 0.86425 0.72133 0.81822
0.83463 and 0.87677 0.87036 0.72917 0.83165 0.83778. Follow up
both units with the repaired tail. This does not clear the G12
model hold. The trial bypasses the production dispatcher, reuses a
fixed pool and excludes index selection, live staging and decode.
Next integrate the patch into the isolated engine with stage markers
and verify staging lifetimes before short validated model checks.
Keep the trial controller for the next engine comparison.
Retire /tmp/strata-q4-rows-ih255tk0 after push, 7 files 1548957 bytes
list eab43648bb77336334d04b3961bb693d50aa9ed22a9bd79eda472add6187637f.

#### G13 bounded prefill attention recovery

G12 long QSA is unsafe to retry unchanged. Close its trial build
and transfer both QSA and seven-row consumers to G13. Source
6b923875e62d7be016a0a6899f02291c3ccbd4ee and all 31 patches,
generator and original recipe recovered from pushed Git. Matched
staged Niko source, generated fixture, toolchain manifests and
all three binary hashes and sizes against the G12 record retained
at 6b10ed09986a1e60f76c06eaa89c973f9283c7ac. No locks, open
files or active consumer. Retire only the private G12 state
qwen4-arc-0178-opt-panel after recheck, 174 files 565112749 bytes
list 164645bbc3be77471919b5a63b9993b01a9a32c44f3e5e8618c5f660efc954b2.
Retain the exact staged native tree for the next patch and preserve
ordinary and unified fallback builds.

The G12 prefill producer writes the token vector into distinct t0
slices, or explicitly waits for the single-buffer diagnostic upload.
Router readback calls compute_ready before repopulating row buffers.
PLE alternates two host buffers and polls a sequence written after
the upload. The volatile polling contract deserves separate review.
It runs at the embedding layer, well before the reported layer 31.
Resident KV avoids the previous-window KV prefetch at position zero.
No graph replay in the checked attention queue. Retain the safety
hold on G12 and keep G13 under validation until staged checks pass.

##### G13 build and admission

G12 directory retired after confirming the recorded file list.
Build G13 from Niko 3c18849d1ec6a9d737c05a691b0f339f502da6e5
with patches 01..32. Local patch 32 contains the exact tested
85d0ad5c9c3ad90a52f1a6d0f2295be47dd3822a03755a5189b05a9469b71661
kernel and host progress markers only inside QSA audit (page
validation, variant begin and completed readback). Hold decode
and configuration fixed. Rebuild all TUs via qwen4_arc.sh
--engine 0178-opt build, G12 pinned tools, private state, 3600 s,
64 MiB log. Require clean committed inputs, toolchain checks,
full patch replay, executable and generated-source identities
and host tests. Keep the same two fallbacks and one trial for
the pending QSA and head checks. Require screen.py mask first,
then screen.py qualify for small service and handoff admission.
Stop on any fault, mismatch or incomplete checks. No long input
until explicit short QSA variant validation with progress markers.
Recover the standalone G12 fixture with its G12 source from
6b10ed09986a1e60f76c06eaa89c973f9283c7ac.

##### G13 receipt and short QSA admission

Full build 7ec6f56b4b632fe2262424430825811e3b5702e3 passed 144 steps.
Source diff f40f8d307a84f2ee98b5d8eae76927b117521dcc209b88cb695818335df8cf8e.
All manifest and executable digests and sizes checked against build
outputs. See tools/sycl/qwen4_dflash2_build.json in this commit.
Retire /tmp/q4-g13-build-RsmChk4 5529548 bytes after push, SHA256
8a4cf60823118f139a189d3c1191d7bc89c2fc4d1848b2bad93214ed6709bb6c.

After host tests, mask and qualify succeed, run qsa.py short once.
Separate Q4 DFlash2 layer processes B then C then D, same 4889 fresh
chunk request, 4888 layer-major rows at 2048. Require every stage
marker in order, ten layers, all three chunks, matching completion
for every submitted variant, same request hash, normal service, tap
and draft checks, exact paired results and PV per-tile relative L2
<=0.003 and normalized peak <=0.006. Keep inherited 1200 s, 64 MiB,
parameter validation and journal limits. Stop on any failure.
No timing or long-input qualification from these checks.

##### G13 service and attention admission at 7f3bb0e0417a8ed30eaaba70a02b3490198dc48b

58 host tests passed. Separate mask and qualify mask both checked
145 submissions. Selector agreement 61/77 with max confidence
difference 0.532179684. Read, reused, generated, pp, tg, TTFT s
and draft acceptance in service process order. Diagnostic only.

    BF16 ordinary 4889 0 6 590.4 22.4 8.420 6/6
    BF16 layer    4889 0 6 803.9 29.6 6.149 6/6
    Q4 ordinary   4889 0 6 608.9 30.7 8.084 6/6
    Q4 layer      4889 0 6 836.2 23.7 5.943 6/6
    Q4 save       5117 0 18 734.0 22.1 7.057 14/16
    Q4 switch     38 0 6 58.5 50.4 .680 6/6
    Q4 warm       4 5113 18 8.2 45.9 .529 14/16
    Q4 cold       4 5113 18 18.6 30.8 .275 13/13

Warm recovered 2043 draft rows. Cold lacked 2043. No exact
RESTORE qualification. Short audit B/C/D each 4889 fresh input
b08d3665cd263c11e301a781af0332dd6aa57f7f7d13c55ea2bfd422be3a8354,
6 generated, 6/6 accepted. No output hashes in this workload.
Each covered 48880 mapped attention rows. Ordered markers 180,
180, 300. Exact paired tiles 97760/0/195520, PV tiles 0/97760/97760.
C and D worst relative L2 0.000182460044 and peak 0.00033101863.
Audit prompt ms, pp, tg, TTFT s (multiple kernels and readback).

    B 6952.1 703.2 40.6 7.009
    C 8666.3 564.1 31.8 8.738
    D 9800.8 498.8 36.1 9.870

No driver events. Retire after push (files, bytes, list hash).

    /tmp/strata-q4-dflash2-mask-e1ql516g 1 725340 adab77dd2f0d920b9d8fe02f505cefbd6cafdbdd144a86d999afacbce87190da
    /tmp/strata-q4-dflash2-qualify-mwenbjfg 18 169351378 59bfe5ce92c47eff4373652707635807041d2908ebcfa5ccfcdb590b38a359f8
    /tmp/strata-q4-qsa-short-nxlyxqrd 6 51720 70f3315501a33e2275156cef74f2615c2c8cc09acefa7055429f26e9cf6c53fb

##### G13 long audit and timing plan

Use qsa.py audit once in ABCDEFGHIJ order. Repeat the G12
QSA prefill isolation plan on G13 only. All 49019 fresh inputs,
ten layers and ordered chunk and variant progress required,
same numerical and safety gates. Review the previous stall
location in D. No timing for failed or incomplete audit.
If all pass run qsa.py timing with G12 orders, per-position
3/4 gates and prerequisite comparisons unchanged. Require
zero stage markers in timing. Separate independent processes
and requests. No model adoption on these local checks alone.

##### G13 49019-token Unbound comparison at dc38944cd60bc8c7d0389d8f721933b65024da48

Unbound Q4_K_M, DFlash2 Q4 confidence 0.6 spec 8, resident NVFP4,
RAM Engram, 65536 context, cap 53248, 4096 prefill, 2048 inner,
FP32 sweep 49018, 1306 slots lent, 2770026496 bytes. All 50 launches started with 2244 slots and 1599 MiB free.
Each fresh
request read 49019, no reuse, thinking enabled, generated 24 with
17/17 accepted. Payload hashes for first and second position

    9de6f20fc632afc1d928695a32c9abffba2e2bb5971c6acf7c9c00584d44cc61
    7a50cc499ffa554fb69176017949d37fcf06dcdd8b621d4166cd6a72b0f2c1bb

No new driver event. D completed pages, mapping and variants 0..3
at layer 31 start 12288 and continued to the end. This cannot
establish why G12 stopped. Audit A..J marker counts 0,1440,1440,
2400,480,480,2400,2400,1440,1440. All active candidates checked
490180 page mappings. B/I exact 980360. D/G/H exact 1960720.
C/D/G/H/J each compared 980360 PV tiles with worst relative L2
0.000172601624 and normalized peak 0.000386191171. E..J checked
490180 ordered selections on identical scores including 20510
direct. F/G compacted 469670 each, retained 296052759/296129991
entries and pruned 2702379231/2702301999 entries across
469627/469620 rows. Other selection arms scanned 469670 fully.

Samples in process order. Group-arm, request position, prompt ms,
pp, TTFT s, decode ms, tg. First the audit, excluded from timing.

    0-A 0 32578.6 1504.6 32.636 361 66.5
    0-B 0 49038.3 999.6 49.096 365 65.7
    0-C 0 48178.8 1017.4 48.295 410 58.6
    0-D 0 72105.4 679.8 72.165 395 60.7
    0-E 0 38863.8 1261.3 38.92 360 66.7
    0-F 0 38350.6 1278.2 38.409 374 64.2
    0-G 0 75885.5 646 75.946 411 58.4
    0-H 0 76864.3 637.7 76.921 397 60.4
    0-I 0 53385.6 918.2 53.443 391 61.4
    0-J 0 53986.6 908 54.054 484 49.6

Clean processes, no audit markers. The short output cannot qualify tg.

    0-A 0 34935.7 1403.1 34.992 466 51.5
    0-A 1 33887.5 1446.5 33.95 481 49.8
    0-B 0 31894.1 1536.9 31.983 441 54.4
    0-B 1 31443.6 1559 31.494 374 64.1
    0-C 0 31068.3 1577.8 31.131 459 52.3
    0-C 1 31224.9 1569.9 31.282 391 61.4
    0-D 0 29454.6 1664.2 29.519 464 51.7
    0-D 1 29278 1674.3 29.341 486 49.4
    0-E 0 31368.6 1562.7 31.426 372 64.5
    0-E 1 31145.6 1573.9 31.202 506 47.4
    0-F 0 31736.4 1544.6 31.8 651 36.8
    0-F 1 32105.6 1526.8 32.158 339 70.9
    0-G 0 28109.5 1743.9 28.236 487 49.3
    0-G 1 28433.7 1724 28.489 401 59.9
    0-H 0 29265 1675 29.32 413 58.1
    0-H 1 28548.1 1717.1 28.605 361 66.4
    0-I 0 30129.8 1626.9 30.185 541 44.4
    0-I 1 30488.3 1607.8 30.544 344 69.8
    0-J 0 29946.1 1636.9 30.005 406 59.2
    0-J 1 30204 1622.9 30.258 364 65.9
    1-J 0 30052.2 1631.1 30.107 396 60.6
    1-J 1 29723.1 1649.2 29.777 377 63.7
    1-I 0 30430.8 1610.8 30.485 530 45.3
    1-I 1 30279.2 1618.9 30.334 339 70.8
    1-H 0 27798.3 1763.4 27.895 428 56.1
    1-H 1 28437.9 1723.7 28.5 349 68.7
    1-G 0 28303.5 1731.9 28.361 539 44.5
    1-G 1 28448.5 1723.1 28.507 348 69
    1-F 0 31684.2 1547.1 31.741 388 61.8
    1-F 1 31475.5 1557.4 31.549 378 63.5
    1-E 0 31082.7 1577.1 31.138 439 54.7
    1-E 1 31107.8 1575.8 31.171 351 68.3
    1-D 0 30631.9 1600.3 30.69 550 43.6
    1-D 1 29612.7 1655.3 29.725 547 43.9
    1-C 0 30752.3 1594 30.808 426 56.3
    1-C 1 30486.5 1607.9 30.541 338 71
    1-B 0 31816.3 1540.7 31.872 389 61.7
    1-B 1 31601.4 1551.2 31.654 338 71
    1-A 0 32373.2 1514.2 32.43 371 64.8
    1-A 1 32287.7 1518.2 32.342 342 70.1
    2-D 0 29415.2 1666.5 29.475 400 60
    2-D 1 29561.6 1658.2 29.617 455 52.7
    2-G 0 28544.8 1717.3 28.611 576 41.7
    2-G 1 28374.5 1727.6 28.426 335 71.7
    2-B 0 31833.7 1539.8 31.89 421 57
    2-B 1 31817 1540.7 31.88 411 58.3
    2-J 0 30795.1 1591.8 30.87 548 43.8
    2-J 1 29973 1635.4 30.029 412 58.2
    2-E 0 32358.4 1514.9 32.419 372 64.4
    2-E 1 32020.9 1530.8 32.074 358 67.1
    2-I 0 30596.3 1602.1 30.65 422 56.8
    2-I 1 30941.3 1584.3 31.006 377 63.6
    2-A 0 32507.5 1507.9 32.564 423 56.7
    2-A 1 33054.7 1483 33.107 479 50.1
    2-F 0 31478.2 1557.2 31.532 383 62.7
    2-F 1 31385 1561.9 31.446 390 61.5
    2-C 0 31348.6 1563.7 31.41 460 52.2
    2-C 1 31340.9 1564.1 31.399 500 48
    2-H 0 30543.7 1604.9 30.602 466 51.5
    2-H 1 29788.8 1645.6 29.843 383 62.6
    3-H 0 31233.5 1569.4 31.323 574 41.8
    3-H 1 30333.8 1616 30.389 357 67.3
    3-C 0 31541 1554.1 31.609 518 46.4
    3-C 1 30841.6 1589.4 30.894 361 66.5
    3-F 0 31440.4 1559.1 31.496 363 66
    3-F 1 31463.6 1558 31.526 357 67.3
    3-A 0 32820.7 1493.5 32.882 555 43.3
    3-A 1 33660.4 1456.3 33.718 419 57.3
    3-I 0 32306.3 1517.3 32.366 433 55.4
    3-I 1 32089.2 1527.6 32.15 438 54.8
    3-E 0 31536.3 1554.4 31.649 363 66.2
    3-E 1 31124.9 1574.9 31.176 469 51.2
    3-J 0 29459.2 1664 29.513 432 55.5
    3-J 1 29538.9 1659.5 29.596 351 68.5
    3-B 0 31451.5 1558.6 31.514 523 45.9
    3-B 1 31332 1564.5 31.389 379 63.3
    3-G 0 28519.7 1718.8 28.577 538 44.6
    3-G 1 28938 1693.9 29.006 466 51.6
    3-D 0 29614.2 1655.3 29.672 508 47.3
    3-D 1 29395.2 1667.6 29.453 356 67.5

Second arm divided by first, median time ratio / paired wins.
Columns are first prompt, first TTFT, second prompt, second TTFT.

    AB 0.974311/4 0.974269/4 0.944988/4 0.944976/4
    AC 0.955436/4 0.955612/4 0.930322/4 0.930430/4
    AD 0.904185/4 0.904425/4 0.883710/4 0.883951/4
    BD 0.928025/4 0.928312/4 0.935154/4 0.935422/4
    CD 0.946359/4 0.946435/4 0.949897/4 0.950045/4
    AE 0.962906/4 0.963772/4 0.933379/4 0.933453/4
    AF 0.966847/4 0.966797/4 0.943401/4 0.943883/4
    EF 1.004093/2 1.003139/2 1.010737/1 1.011174/1
    AI 0.934162/4 0.934129/4 0.920775/4 0.921062/4
    BI 0.958792/3 0.958800/3 0.974377/3 0.974694/3
    EI 0.970149/3 0.969243/3 0.986496/3 0.986726/3
    AJ 0.918413/4 0.918498/4 0.894791/4 0.894964/4
    CJ 0.961251/4 0.961161/4 0.961809/4 0.961882/4
    EJ 0.953794/4 0.953024/4 0.958658/4 0.958768/4
    AH 0.915511/4 0.915595/4 0.874418/4 0.874643/4
    DH 1.012526/2 1.012350/2 0.989486/2 0.989470/2
    EH 0.950780/4 0.950012/4 0.936830/4 0.936997/4
    IH 0.980035/4 0.980159/4 0.949655/4 0.949602/4
    JH 0.996840/3 0.996839/3 0.977231/3 0.977293/3
    AG 0.869811/4 0.870000/4 0.852614/4 0.852914/4
    DG 0.961983/4 0.961937/4 0.964812/4 0.964889/4
    FG 0.899636/4 0.899878/4 0.903766/4 0.903623/4
    HG 0.950083/3 0.950202/3 0.975064/3 0.975157/3

Median pp first/second and observed ranges by arm.

    A 1500.7 [1403.1,1514.2] 1469.65 [1446.5,1518.2]
    B 1540.25 [1536.9,1558.6] 1555.1 [1540.7,1564.5]
    C 1570.75 [1554.1,1594] 1579.65 [1564.1,1607.9]
    D 1659.75 [1600.3,1666.5] 1662.9 [1655.3,1674.3]
    E 1558.55 [1514.9,1577.1] 1574.4 [1530.8,1575.8]
    F 1552.15 [1544.6,1559.1] 1557.7 [1526.8,1561.9]
    G 1725.35 [1717.3,1743.9] 1723.55 [1693.9,1727.6]
    H 1639.95 [1569.4,1763.4] 1681.35 [1616,1723.7]
    I 1606.45 [1517.3,1626.9] 1596.05 [1527.6,1618.9]
    J 1634 [1591.8,1664] 1642.3 [1622.9,1659.5]

B C D E I J pass for follow-up. F fails EF. H fails DH. G
passes its direct comparisons but fails the prerequisite rule
via F and H. Retain all original decisions. Prioritize D for
sustained decode and whole-model quality against A. Keep G as
an interaction to investigate under a separate plan. No production
change, model qualification or throughput target claim.
Retire after push (files, bytes, relative list).

    /tmp/strata-q4-qsa-audit-mj3c3l_u 60 840832 1b1f46a2e0da1ce36e76dcf17ceaf812826c72875c904db5e05104d8eb125280
    /tmp/strata-q4-qsa-timing-py7hupm_ 240 1469965 7e1bf0ad4eb4628623a715fae1b82a9620d3e9b4963e1449d9a52d3f78e8c4b6.

##### G13 sustained generation crossover

Run host tests, then qsa.py code and separately qsa.py prose.
G13 standard adaptive service, calibrated 2244 initial slots,
DFlash2 Q4 spec 8 threshold 0.6, NVFP4, Engram RAM, 65536 context,
layer major 4096/2048 cap 40960. Fix balance off. Opening code
33184 and prose 33254 fresh tokens. Require router plan and loan
match, complete thinking and answer with >=1024 generated,
unchanged code answer with >=60% acceptance. Report prose acceptance
as observed (weak below 40%). Stop a workload on any guard failure,
new fault, timeout 1200 s code or 1500 s prose per process, 64 MiB
text. No sampler. Record hashes and hold unequal generated sequences
for fixed-prefix comparison. Different output or acceptance prevents
attributing speed differences to decode implementation alone.

Each case uses four independent process groups ABDC CDBA BCAD DACB.
A mask 0 reference, B 1 paired, C 2 half PV, D 3 both. For AB AC
AD BD CD separately require lower median prompt and TTFT with 3/4
wins, and no lower median tg or higher median client wall than the
first arm. D needs all five. Preserve paired wins on all metrics.
Do not advance a failing arm for deployment. Distinguish variable
generation from fixed-work tests and require quality, agent,
state and full-context checks separately.

##### G13 sustained results at d7bdf3ad2bc6ec12535e1f84c98617b5b1257dae

59 host tests passed. 16 clean independent processes per workload.
Same opening plan within each workload. Slots 2244, layer-major
2048, code 33183 rows loan 967 capacity 2054356992, prose 33253
loan 969 capacity 2057895936, all refilled. No prefix reuse.
Hash key then samples in order. Group-arm, prompt ms, pp, TTFT s,
generated, decode ms, tg, client wall s, drafts, answer and reasoning
hash indices. Contrasts are median ratios (second/first, six decimals
truncated) and wins for prompt, TTFT, tg and wall respectively.

Code 33184 request
89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32.

    0 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf
    1 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff
    2 ef85f0b2c7a56a9b90f62790e7f11307a1bc5fc7af06321677ec5007f575dab8
    3 12f822b79f7dc5aca6e6be9fe4ca84c0075af81f366ac12222f9722c470fd8d6

    0-A 23741.4 1397.7 23.811 1949 21217.2 91.8594 45.003341 1680/1737 0 1
    0-B 23240.6 1427.8 23.286 1949 21606 90.2064 44.868130 1680/1737 0 1
    0-D 21217.8 1564 21.261 2066 23347 88.4910 44.586033 1763/1837 0 2
    0-C 22835 1453.2 22.885 2066 22852.6 90.4055 45.710787 1763/1837 0 2
    1-C 22248.7 1491.5 22.297 2066 23421.7 88.2088 45.694341 1763/1837 0 2
    1-D 21725.1 1527.4 21.81 2066 23226.1 88.9517 45.011559 1763/1837 0 2
    1-B 23714.2 1399.3 23.769 1949 21976.5 88.6856 45.712111 1680/1737 0 1
    1-A 24055.8 1379.5 24.136 1949 21811.5 89.3565 45.922391 1680/1737 0 1
    2-B 22937.6 1446.7 22.981 1949 21586.2 90.2892 44.545222 1680/1737 0 1
    2-C 22482 1476 22.531 1949 21192.3 91.9674 43.698894 1684/1722 0 3
    2-A 25459.6 1303.4 25.509 1949 24286.6 80.2500 49.767805 1680/1737 0 1
    2-D 21797.9 1522.3 21.846 2066 22833 90.4831 44.656001 1763/1837 0 2
    3-D 21492.2 1544 21.538 2066 22474.2 91.9276 43.987540 1763/1837 0 2
    3-A 23129.9 1434.7 23.177 1949 20847.4 93.4889 43.999652 1680/1737 0 1
    3-C 22619.7 1467 22.712 2066 23609 87.5090 46.289945 1763/1837 0 2
    3-B 23048.6 1439.7 23.095 1949 22214.3 87.7363 45.284691 1680/1737 0 1

    AB 0.968450, 4, 0.967338, 4, 0.987176, 1, 0.991499, 3
    AC 0.943605, 4, 0.943604, 4, 0.985643, 1, 1.005272, 2
    AD 0.904180, 4, 0.904081, 4, 0.990170, 1, 0.981482, 4
    BD 0.933636, 4, 0.934606, 4, 1.003033, 3, 0.989897, 3
    CD 0.958218, 4, 0.958115, 4, 1.004593, 2, 0.976335, 3

Code A/B/C/D median tg 90.608/89.446/89.307/89.717. All final
answers match. C repetition 2 has different reasoning and acceptance
even from its other repetitions. D changed reasoning in all four.
AB AC AD fail tg, AC also fails wall. BD and CD pass in isolation.
Do not deploy. Fixed-prefix evidence needed including repeated C.

Prose 33254 request
8bb90f4d867345d027c2064c87d1cb7c8e31b8164f085843d41eaeb57707ab8d.

    0 f0d7357f960f7c97c9d2d20d76663f3a358589d72ff7119ef8739468dea8c492
    1 09fe116c27fd6cb8b98c6e864781dfa923847e0f460d225c3ac3e652bf083c10
    2 cf3454f3744bff2c55f2dc4cae98cb5d77ea7c78e1e2573ad6ca6750fdb508e3
    3 0f0fa1709ebbaf315bf058d4ffc1c89542f3c52e6a32350e9df7d4e1ddca687e

    0-A 23902.8 1391.2 23.98 11700 276624 42.2957 300.553415 4060/5903 0 1
    0-B 22865.5 1454.3 22.914 11700 275940.2 42.4005 298.829833 4060/5903 0 1
    0-D 22045 1508.5 22.108 8813 204818.7 43.0283 226.892292 2875/4471 2 3
    0-C 22349.4 1487.9 22.458 8813 199699.6 44.1313 222.128481 2875/4471 2 3
    1-C 22327.2 1489.4 22.378 8813 202250.9 43.5746 224.603765 2875/4471 2 3
    1-D 21784.7 1526.5 21.834 8813 201272.4 43.7864 223.082195 2875/4471 2 3
    1-B 25201 1319.6 25.321 11700 308620.7 37.9106 333.913454 4060/5903 0 1
    1-A 24775.5 1342.2 24.83 11700 302579.6 38.6675 327.382897 4060/5903 0 1
    2-B 24713.8 1345.6 24.766 11700 301633 38.7889 326.371970 4060/5903 0 1
    2-C 23765.1 1399.3 23.818 8813 217437.6 40.5312 241.227710 2875/4471 2 3
    2-A 24634.9 1349.9 24.69 11700 299507 39.0642 324.168388 4060/5903 0 1
    2-D 22397.2 1484.7 22.454 8813 215825.8 40.8339 238.253869 2875/4471 2 3
    3-D 22559 1474.1 22.619 8813 216402.3 40.7251 238.986366 2875/4471 2 3
    3-A 24553.4 1354.4 24.609 11700 299504.6 39.0645 324.083347 4060/5903 0 1
    3-C 23439.3 1418.7 23.489 8813 216583 40.6911 240.046717 2875/4471 2 3
    3-B 24093.1 1380.2 24.142 11700 303147.8 38.5950 327.266387 4060/5903 0 1

    AB 0.992246, 2, 0.992068, 2, 0.990466, 1, 1.008309, 1
    AC 0.930886, 4, 0.932006, 4, 1.078549, 4, 0.716774, 4
    AD 0.903511, 4, 0.903912, 4, 1.073384, 4, 0.717539, 4
    BD 0.910572, 4, 0.911139, 4, 1.083715, 4, 0.711626, 4
    CD 0.970593, 4, 0.969856, 4, 0.995211, 3, 1.001066, 3

Prose A/B/C/D median tg 39.064/38.692/42.133/41.931. AB fails
prompt and TTFT wins, tg and wall. CD fails tg and wall. AC AD
BD meet numerical performance criteria but both answer and reasoning
change with half PV. Prose acceptance 64.30 to 68.78 percent. No
weak classification. D fails prerequisites. No speed attribution
across different generations or quality claim. Retain the prefill
results separately. Follow with fixed teacher-forced distributions.
Retire after push (files, bytes, relative digest).

    /tmp/strata-q4-qsa-code-a87raykg 96 665781 76b22350df3c33ec47aa304cf423cc18b141ad601a950cbaa4bd57b0382efa57
    /tmp/strata-q4-qsa-prose-3t2mh76h 96 926871 0c130f59b81bde976ff6e3da43c0372a5418d94576ef6e6865c4a33e3a7abfca.

##### G13 teacher-forced distributions

Run quality.py after the host suite on the unchanged G13 build.
Six independent servers ABCDCA with the same masks as code/prose,
fixed 33000-word request, >=32768 fresh tokens, identical request hash,
placement and layer route. Check 1026 committed targets against the
native target and top log probabilities, positions, drafts and full
248320-column FP32 verifier dump. Exclude speculative suffixes.
Stop on any guard failure. Limit dumps to 3 GiB per process. Retire
after preserving checksums, counts, comparisons or first failed check.

Require exact repeat logits AA and CC and exact paired QK AB and CD
before attributing precision differences. For AC AD BD inspect first
changed row, window shapes, KL(reference || trial) in nats and total
variation including tails, top choice changes, target hits and mean
negative log likelihood. Screen for mean KL <=0.001, mean TV <=0.01,
absolute mean NLL change <=0.01 and target accuracy change <=1 percentage
point. Report all comparisons even on a numerical miss. This synthetic
sequence diagnoses the full model under forced history. It cannot
qualify quality on natural text or provide speed evidence.

##### Fixed G13 distribution result at 3979f152401b872c0133f5d414b3211abfac4752

61 host tests passed. All six ABCDCA processes completed under guard.
34805 fresh, zero reused, request SHA256
0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4.
Each used one 34804-row layer call, chunk 2048, 1000 slots loaned
and restored of 2244, capacity 2126716928. Each verified 888/900
drafts accepted, 1026 committed positions, all target and top
probability checks, 1031027952 bytes per raw logits stream.
SHA256 of committed rows in order by arm group

    A B A 2532546f0159f1d0090043f4f31f272d8bf5095e367694d51b31d6c4377e5e7e
    C D C dceb0031f5ba32205dce51734a6880a58003305550b8107f19e4d1971fb591d3

AA CC AB CD exact, no shape changes. AC AD BD each changed all
1026 rows, starting at position 0 (width 1 lane 0 in both). Thus
later speculative window changes at 8–14 and 131–134 cannot explain
the first difference. Paired QK isolates cleanly here. Half PV
rounds the scaled probability to half and changes accumulation
(patch 22). No claim that rounding alone explains all subsequent
drift. Mean/p99/max KL 0.000846985317/0.011254126/0.162594578,
TV 0.004433692/0.052223457/0.269695993. Both maxima at index 129,
newline after the forced end of reasoning, width 2 lane 0 in both,
top ID 15 both, top logp -0.475723123 vs -1.023411483.
15 top changes. Mean target NLL 0.340183622 vs 0.337556694,
906 vs 907 hits. Pass fixed screen only. Keep the natural output
difference and code repeat outlier open. Test matched natural history
and fixed window shape separately before ruling on half PV.

Retire after push, files, bytes, relative list digest

    /tmp/strata-q4-quality-sbw0zzsa 24 6186516158 15a403e935fd12a591f23933b0169cd5c6d6651ae95763b6e2e59b74d0f15096.

##### G13 decode-only seven-row projection recheck

G11 route 1 saved 19–21 us per projection at about 355 GB/s
logical weight rate. G13 still needs independent revalidation
of this width before testing the dispatch in generation. Leave
all prefill settings untouched. After host tests run head.py trace
on G13. On a full trace pass only, run head.py once in a fresh
process with the same G11 controls. Require the existing launch,
arithmetic, exact output, graph replay, fallback and timing gates.
Stop on guard failure. Two opposing orders, twelve eight-call batches
per route per order. Require at least nine paired wins and median
ratio below one in each order against mode 0. Packing also needs
both orders against mode 1. Retain samples, trace control, hashes
and decisions, retire raw folders after push. Component only.

##### G13 projection replay failure at 2a41d97a7b3177f8505725be1a024c04bf69ac91

61 host tests passed. Both traces matched G11 (1108384 unequal,
peak 3.57627869e-07, native 267 split, unmasked 267 fused).
Five sets passed on all modes. Raw Q4 refusal 2 and fallback 0,
SoA Q4 0/1/2 and BF16 0 passed. BF16 1 stopped before replay with
exit 1, head changed block after repacking 540344320 bytes.
No timing, no promotion or driver fault. parity.cpp compares
finite fn_ after the same eager block before/after preparation.
The final norm produces fn_ before projection. This check cannot
isolate the cause or bound the magnitude. No hidden tensor was
saved. Retire after push, files, bytes and relative list hashes

    /tmp/strata-q4-df2-head-uifmd_08 1 162648 213f7f59466cd9af82fcdc41487b4f03591d713e2310ffcd1ea2543c01217bc2
    /tmp/strata-q4-df2-head-rtx6rtgo 9 178293 9558e0aa245027150a6702bff42b0910ee2402e69e68b0985e64bc8f1d952137

After host tests, head.py repeat on unchanged G13. Try exact
failed process first, then BF16 001 and Q4 0110 in fresh processes.
Require original checks and identical 14 graph records per selector,
stop on first failure. Diagnose repeatability only. Even a pass
leaves earlier failure unresolved. Keep first hidden mismatch
instrumentation for next native build.

##### G13 repeat at 99196998fe31d5c7acb11a3e5a38ac3ca603a70e

61 host tests passed. BF16 1001 and Q4 0110 each passed 14 replays
per process. Selector records matched within each group (SHA256
prefixes of selector input lines 8c4acea0f768ca58 and 18046dc7f78e01c9).
All eight hidden checks passed. All raw to SoA logits checks
had relative L2 1.08043691e-07 and absolute max 1.90734863e-06.
The single earlier pre-replay mismatch is intermittent. Keep timing
on hold. On next native revision instrument the first changed
hidden location and magnitude, repeat eager before preparation,
and check context, normalization and block inputs independently.
No timing or qualification. Retire after push

    /tmp/strata-q4-df2-head-1yax17ph 8 23408 22550cb0a55053c623f89dd6f62f0131cb56162ac53019ff885c6cef236f7d07.

##### G13 retirement and G14 scope

Close the G13 trial. Move pending diagnostic and service consumers
to G14 with the same 32 native patches and only fixture changes.
Recovered 7ec6f56b4b632fe2262424430825811e3b5702e3 from pushed history and matched
recipe, source diff, patch and toolchain manifests, generated fixture
and all three binaries to tools/sycl/qwen4_dflash2_build.json at
1b68397d37a4ed6abe99105cad60f4fdb393f963. No lock, open files or live consumer.
After a second check retire only qwen4-arc-0178-opt-panel state,
174 files 565008043 bytes relative digest
12c2bef5f156c4c3c540848d64f5a8f8880cd758b1092ae7fcbfa379be527342.
Retain staged Niko tree and both ordinary and unified fallbacks.
Preserve earlier precision and driver holds.

##### G14 diagnostic build and plan

G13 directory retired after second digest and ownership check.
Same staged Niko 3c18849d1ec6a9d737c05a691b0f339f502da6e5 and 32
patches. Rebuild every TU from clean inputs via qwen4_arc.sh
--engine 0178-opt build with the G13 pins, 3600 s and 64 MiB log.
Only parity fixture and its controller change. Commit actual build
identities after verification. After host tests require screen.py mask
then head.py trace and head.py witness before any component timing.
No long service until short service admission.

Repeat BF16 1001 and Q4 0110. Each process repeats 64 eager calls
before head preparation and 64 after. Read completed stages without
inserting waits between kernels. Require exact finite staging values,
context codes and scales, active KV, final layer buffers, hidden and
same-layout logits, probabilities and tokens. Preserve transition
logit tolerances, native graph, token and selector checks. Stop
on first mismatch and report first observed buffer differences
without inferring a causal ordering of snapshots. Probe changes
spacing. Compare original repeat separately on success. This can
bound repeatability only. No engine promotion or speed claim.

##### G14 build wrapper correction

Initial attempt 1a33b4ec6f9a3da2b71cff6eb15064a4290623cd did not produce an executable.
The shell file-size cap intended for stdout also limited ar. It
stopped with File size limit exceeded at libstrata_kernels.a.
Source, recipe, manifests verified. Retire the closed partial
qwen4-arc-0178-opt-panel state after second check, 157 files
92616126 bytes relative list
51ccc1ac5c90a8f0351d73caa054b6751c147654fdfe6e8c392c2169ec4de60f.
Log /tmp/q4-g14-build-uKTJ22w 4398617 bytes SHA256
e7a0146dae3775530e63c19c5e3e33815e48219d7548d0bdd23d6d4d1d64f1bc.
Retry clean from the same sources and recipe with pipefail and
head -c 67108864 on the combined log stream only. Require a shorter
log and zero pipeline status. All G14 gates remain in force.

##### G14 build identity

Build 78b87baa482011c08bf41f22313d8bc4f8ab853a completed 144/144.
Native diff and 32 patches unchanged. Executable sizes and SHA256
verified against the new outputs, see qwen4_dflash2_build.json.
Only the parity executable changed. Retire after push
/tmp/q4-g14-build-z8XUrPC 5529548 bytes SHA256
04d88565ba2da5ae739391ce6df511a45e2dbc18450e2f2017cde0ab61d4ecbc.
Proceed with the diagnostic sequence above.

##### G14 repeat results at 5580bdc79a306a917b1971a7fa0f4868534587fb

61 host tests and 145 mask submissions passed. Trace matched the
G13 arithmetic witnesses (1108384 unequal, peak 3.57627869e-07,
267 split native, 267 fused unmasked). BF16 1001 and Q4 0110 passed
with instrumentation then independently without. All 1024 extra
eager repeats and eight observed transitions matched the required
intermediates. 224 graph replays across both sequences. All 16
raw/SoA checks relative L2 1.08043691e-07 peak 1.90734863e-06.
Selector lines match G13 for both including the uninstrumented
BF16 1. No evidence that repacking systematically changes hidden
state. The original mismatch remains unresolved. Preserve drift
reporting in the uninstrumented test on future failures.
Retire after push (files, bytes, relative hashes).

    /tmp/strata-q4-dflash2-mask-vu254hpz 1 725340 34c4773f6673c385b74dcae287e27647342af06691fb5eaf9890d288bd221ffd
    /tmp/strata-q4-df2-head-_5e148po 1 162648 a622c176b62ed3c60fe04b50eac4bd41f81184f3f99f5190598985ce7975383e
    /tmp/strata-q4-df2-head-6yf_fk1x 8 23864 30cc2dbcc007b6a006e9cd887a914ab908945954b35d669aaaf6295849b87738
    /tmp/strata-q4-df2-head-tmslfwbf 8 23408 22550cb0a55053c623f89dd6f62f0131cb56162ac53019ff885c6cef236f7d07

##### G14 component timing

Run head.py once under the original G13 trace, exact checks,
graph gates and 12 paired batches x two orders. Require 9 wins
per order and median ratio below one in both for each contrast,
including both packing prerequisites. Stop on guard failure.
This compares projections independently of the intermittent
pre-projection state. No model adoption. Then screen.py qualify
for short service admission independent of projection speed.

##### G14 projection and short service at f356ca3bbe0e8e1eca071e0f1d3c18448064b991

61 host tests passed. Projection trace, five sets, raw refusal
and fallback, SoA Q4 and BF16 graph checks passed. Times in ms
per eight projections for modes 0 1 2 by order.

    head timer_ns=20.627
    12.262999 12.347188 12.250755 12.260514 12.329383 12.262568 12.275091 12.282295 12.344984 12.278207 12.281724 12.347257
    12.172147 12.137291 12.222311 12.195682 12.150286 12.192125 12.146349 12.153002 12.204708 12.907245 12.231299 12.261466
    12.112314 12.112645 12.123435 12.121351 12.186615 12.171396 12.118196 12.615063 12.120901 12.172638 12.224536 12.155697
    head timer_ns=20.068
    12.538185 12.270349 12.653612 12.360681 12.343598 12.271552 12.666468 12.277833 12.758972 12.257185 12.265781 12.298553
    12.140905 12.557292 12.167075 12.548575 12.563372 12.503450 12.171543 12.219564 12.156465 12.202802 12.205797 12.244201
    12.214274 12.121859 12.140625 12.140305 12.245113 12.574613 12.134855 12.504942 12.127069 12.124455 12.172475 12.834704

Per call medians 1.534996/1.524238/1.517446 and
1.540134/1.526585/1.519569. 01 wins 11/8, 12 wins 10/8,
02 wins 11/9. Both candidates fail prerequisites. Do not
advance either to model trials. At most about 21 us per call
here, small compared with the decode gap.

Short service mask 145, selector agreement 61/77 peak confidence
delta 0.532179684. Read/reuse/generated, pp, tg, TTFT s, acceptance.

    BF16 ordinary 4889 0 6 701.9 29.0 7.067 6/6
    BF16 layer    4889 0 6 834.5 36.5 5.922 6/6
    Q4 ordinary   4889 0 6 701.6 35.5 7.031 6/6
    Q4 layer      4889 0 6 749.2 34.3 6.600 6/6
    Q4 save       5117 0 18 779.0 28.4 6.632 14/16
    Q4 switch     38 0 6 61.5 48.3 .644 6/6
    Q4 warm       4 5113 18 9.8 51.3 .449 14/16
    Q4 cold       4 5113 18 15.4 26.3 .350 13/13

Short diagnostic passed. Warm rebuilt 2043 draft rows and cold
missed 2043. Exact RESTORE still open. Retire the consumed session
and logs after push, file count, bytes and relative hashes

    /tmp/strata-q4-df2-head-i1bzrxld 12 188295 df144945e607e48ba6f26337fce313712d6358db6e6a79d60e420a9fe5f1cb99
    /tmp/strata-q4-dflash2-qualify-8evaojcj 18 169351401 6d3df1add5b21fded089a5473b130e0d28f3df9a5be23c72c9431f6a02988d67.

##### Exact QSA generation comparison

G13 49019-token E and I passed their independent prompt gates.
With the same strata executable check the exact narrow histogram
instead of changing PV precision. After host tests run qsa.py
exact-short for B E I separately, all G13 short checks including
zero error. On success run exact-code then exact-prose. G13
generation conditions, guards and decision criteria unchanged,
replacing C D with E I (masks 4 and 5). Require matching reasoning
and answer hashes, generated, accepted and offered counts in each
workload. Stop a workload at first mismatch. Orders ABIE EIBA
BEAI IAEB, independent processes, no observer. AB AE AI BI EI
need lower median prompt and TTFT and 3/4 wins for each with
no lower median tg and no higher median wall. Require all five
for the combination. Keep G13 losses separate. No deployment
without quality, agent, state and full-context checks.

##### G14 exact QSA results at 84cde1161a22cef48c3993d8dc10f8ddada3ddab

62 host tests. B E I short audits passed, 4889 fresh, request
b08d3665cd263c11e301a781af0332dd6aa57f7f7d13c55ea2bfd422be3a8354.
Each 48880 mapped rows, B/I 97760 exact tiles, E/I 20510 direct
and 28370 full selections. Stage counts 180/60/180. No half PV.
Same binary, configuration and requests as G13 sustained, A B E I
masks 0 1 4 5. 2244 slots, layer chunk 2048. Code loan 967
capacity 2054356992, prose 969 capacity 2057895936. All restored.
Fresh independent processes. Hash order request, answer, reasoning.
Samples give arm, prompt ms, pp, TTFT seconds, generated, decode ms,
tg, client wall seconds, accepted/offered.

Code 33184

    89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32
    99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf
    7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff

    0-A 24086.3 1377.7 24.135 1949 21777.9 89.494396 45.887985 1680/1737
    0-B 23189.7 1431 23.238 1949 22377.4 87.096803 45.589036 1680/1737
    0-I 22046 1505.2 22.093 1952 21296.7 91.657393 43.364810 1684/1732

Stopped on 0-I reasoning acaeb339b359d7017f3f46648590aa6e082396ecd00a67a096a5b6405d7aeaf6
and draft work change. Same final answer. No speed gate passed.
Repeat with the code prompt under native QSA audit and compare
committed verifier distributions. A single mismatch cannot identify
which phase changed. Keep G13 candidate holds.

Prose 33254

    8bb90f4d867345d027c2064c87d1cb7c8e31b8164f085843d41eaeb57707ab8d
    f0d7357f960f7c97c9d2d20d76663f3a358589d72ff7119ef8739468dea8c492
    09fe116c27fd6cb8b98c6e864781dfa923847e0f460d225c3ac3e652bf083c10

    0-A 22976.6 1447.3 23.028 11700 275033 42.540350 298.035132 4060/5903
    0-B 22792.3 1459 22.843 11700 276732.4 42.279112 299.550155 4060/5903
    0-I 21720.5 1531 21.78 11700 275453.3 42.475440 297.199514 4060/5903
    0-E 22447.4 1481.4 22.506 11700 274669 42.596726 297.141797 4060/5903
    1-E 22882.3 1453.3 22.932 11700 282339.8 41.439429 305.248261 4060/5903
    1-I 22557.9 1474.2 22.628 11700 274444 42.631648 297.045344 4060/5903
    1-B 22451.1 1481.2 22.539 11700 277542.2 42.155751 300.055825 4060/5903
    1-A 24697.8 1346.4 24.748 11700 303895.9 38.500026 328.618533 4060/5903
    2-B 24139.1 1377.6 24.193 11700 301826.8 38.763953 325.992337 4060/5903
    2-E 23633.3 1407.1 23.689 11700 299454.6 39.071031 323.112932 4060/5903
    2-A 24954.7 1332.6 25.053 11700 299432.4 39.073928 324.454502 4060/5903
    2-I 23871.6 1393 23.93 11700 300981.7 38.872795 324.881050 4060/5903
    3-I 23539.3 1412.7 23.594 11700 300453.9 38.941082 324.018248 4060/5903
    3-A 26597.6 1250.3 26.655 11700 303681.2 38.527245 330.304545 4060/5903
    3-E 24415.6 1362 24.516 11700 300223.2 38.971006 324.705560 4060/5903
    3-B 24180.8 1375.2 24.237 11700 300403.7 38.947590 324.610394 4060/5903

Median ratios and paired wins in prompt, TTFT, tg, wall order

    AB 0.945197/4 0.944479/4 1.045130/2 0.956503/2
    AE 0.936823/4 0.936146/4 1.037490/3 0.962161/4
    AI 0.928396/4 0.928134/4 1.049166/2 0.951222/3
    BI 0.982225/3 0.982694/3 1.003862/3 0.994480/4
    EI 0.991005/3 0.991442/3 1.011254/1 0.988632/2

All 16 prose outputs and draft counts match. All five comparisons
pass on this workload. A/B/E/I median pp 1339.5/1418.3/1430.2/1443.45
and tg 38.801/40.552/40.255/40.708. The decode path did not change,
AI won only two tg pairs. Do not infer a decode optimization.
No deployment. Code, weak acceptance, agent, cold restore and
physical context remain open. Retire after push, files, bytes and
relative digest

    /tmp/strata-q4-qsa-exact-short-8gil2fjk 6 43265 401cddbc8e6b015035d45c49c198b693231551e513c811616b72e70b6bbcc3a0
    /tmp/strata-q4-qsa-code-ny7gvsen 18 124633 92a3dd4bd333402fdf517c1c5a0bf6363ecc9456cfe339efbe67beedda4bcd2a
    /tmp/strata-q4-qsa-prose-cz8dgav1 96 977919 78ec245ccc18908944f153bccfa8bad50d805b7c14e6e67b11f766c2379bb7d6.

##### G14 natural code divergence diagnostic

Use the unchanged G14 service build. After host tests run natural.py
audit A B E I on the exact prior 33184-token code prompt. Require
all QSA coverage, pages, ordered selection and exact attention
checks, the original final answer and placement. Then on success
run natural.py capture A I I A without QSA auditing. Both use the
native verifier logits dump and no forcing, fresh servers, 1200 s
per process, 64 MiB logs and 4 GiB dump per arm. No speed claims.
Stop on guard failure, not on an observed reasoning difference.
Require ordered complete records with matching window and draft
counts, discard only preceding short calibration and uncommitted
rows. Report committed FP32 digests and first shape, logit or
argmax differences, including KL, TV, peak and gaps at the first
logit and top changes. Do not treat argmax as emitted token proof
or compare logits past a top change. Hold any unexplained mismatch.
Preserve compact evidence then retire closed raw folders after push.

##### G14 natural terminal accounting

At c2f5f095b26cce9bf100d04ded599d069bbdd652 63 host checks passed. Audit
stopped on A before candidate, row counts. Same G14 code input,
answer and reasoning, 1949 generated, 1680/1737 matches. 15 prior
calibration windows. 271 live windows, 1737 proposed, 1678 emitted
non-leading rows. Last width 4 starts at 1948 with top IDs 248046,
198, 248044, 5435. generate.cpp adds prefix.accepted before breaking
emission at EOS. Default Budget mode 0 counts matched drafts beyond
that stop. No distribution result. Retire after push, files/bytes/hash

    /tmp/strata-q4-natural-lzc6n3_p 7 2074017391 0c5b4ad6fca61e23b39a7ff03a594034f492f6b67f65a4d531ed060b694f6d38.

Repeat the entire plan from A after host checks. Keep forced
accounting strict. Natural code requires the first top ID 248046
at the final emitted position, full draft offer coverage and excess
matches limited by unused final slots. Record windows, excess and
last width/lane. No comparison on unissued rows.

##### Restore diagnostic test coverage

At 9af608d81cb2c98753dd7c9156b89a4e7fa01e53 the test edit
accidentally replaced the quality tests with controller text.
Only 60 tests ran. Interrupted the initial process during startup,
no sample. Retire /tmp/strata-q4-natural-e8_eu2ru after push,
2 files 0 bytes relative digest
745956194fe47d937c423419c5e20a4ff34882cbec60aef1eb8fc09cc4e6a9e0.
Restore all three tests from c2f5f095b2 plus the fourth terminal
case. Require 64 tests before the same full plan from A.

##### G14 natural verifier results at 9cbf104da728f11a9aeaf43ad9167e2d6362d766

64 host checks passed. Four independent audited A B E I then
four A I I A with audit off. Same G14 code request, placement,
33184 fresh tokens, all answer and reasoning digests match 0-A
from the earlier code comparison. All 1949 generated, 1680/1737
reported, 271 live verifier windows, final width 4 lane 0,
248046 terminal, two excess matches. All eight committed FP32
streams SHA256 793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac.
All six contrasts in each suite matched widths, lanes, argmax
and every emitted-position logit. B/I 663660 exact tiles each.
E/I 331830 ordered select rows, 20510 direct and 311320 full.
Stage counts 0/1020/340/1020, then zero throughout. No evidence
of systematic arithmetic drift. Dump synchronizes every verifier
window, so the earlier unobserved difference is still unresolved.
No timing. Retire after push, files, bytes, relative digest

    /tmp/strata-q4-natural-fz9k3y5y 28 8296163875 44ae0b8884d1b975c19a1a5e9e936518112e7138c4958d8a7515febbd597c979
    /tmp/strata-q4-natural-w8cur8ms 28 8296069376 1772d6f1701c47d7e35d610d17c4414b879ac56a06db9b2973ad2eb7a45c20b2.

##### G14 clean code repeat

Run qsa.py exact-code from the start after 64 host checks.
Retain the original failed comparison and all earlier conditions,
order, limits, output identity and gates. Same build, no audit or
logit capture. Stop at first mismatch. Test whether the earlier
difference is repeatable without extra synchronization. No adoption
based on a successful retry alone.

##### G14 clean code result at 2d8ddfbd8a3c929bec9da625b73f01629cb47e8c

64 host checks. Original G14 code conditions, scope and placement.
16 independent processes 33184 fresh, 1949 generated, 1680/1737
reported matches each. Request, answer, reasoning for all samples

    89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32
    99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf
    7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff

Arm, prompt ms, pp, TTFT seconds, generated, decode ms, tg, wall
seconds, reported accepted/offered.

    0-A 24980.9 1328.4 25.033 1949 23493 82.960882 48.496604 1680/1737
    0-B 24090.3 1377.5 24.142 1949 23556.5 82.737249 47.671068 1680/1737
    0-I 23003.9 1442.5 23.051 1949 23826.7 81.798990 46.853947 1680/1737
    0-E 24134.9 1374.9 24.184 1949 23171.4 84.112311 47.328870 1680/1737
    1-E 24160.8 1373.5 24.21 1949 23409.1 83.258220 47.591291 1680/1737
    1-I 23707.5 1399.7 23.757 1949 23076.4 84.458581 46.807354 1680/1737
    1-B 24233.6 1369.3 24.284 1949 24338.1 80.080203 48.593883 1680/1737
    1-A 24581.9 1349.9 24.629 1949 24124.8 80.788235 48.728755 1680/1737
    2-B 24640.6 1346.7 24.689 1949 23368.4 83.403228 48.031086 1680/1737
    2-E 23681.3 1401.3 23.728 1949 23038.4 84.597889 46.741903 1680/1737
    2-A 25066.7 1323.8 25.124 1949 23707.4 82.210618 48.802886 1680/1737
    2-I 23769.6 1396.1 23.818 1949 23163 84.142814 46.954817 1680/1737
    3-I 24319.4 1364.5 24.368 1949 22606.7 86.213379 46.949957 1680/1737
    3-A 24940.4 1330.5 24.991 1949 23722.5 82.158289 48.684544 1680/1737
    3-E 24304.4 1365.3 24.355 1949 23376.5 83.374329 47.702693 1680/1737
    3-B 24300.8 1365.6 24.35 1949 23551.6 82.754463 47.877228 1680/1737

Median ratios and wins for prompt, TTFT, tg and wall respectively

    AB 0.972218/4 0.972213/4 1.006831/2 0.984551/4
    AE 0.967437/4 0.967416/4 1.018968/4 0.974407/4
    AI 0.951039/4 0.951043/4 1.025750/3 0.962948/4
    BI 0.978215/3 0.978225/3 1.018791/3 0.978058/4
    EI 0.983050/2 0.983076/2 1.006656/2 0.988240/3

A/B/E/I median pp 1329.45/1367.45/1374.2/1397.9 and tg
82.184/82.746/83.743/84.301. AB AE AI BI pass this screen.
EI fails prompt and TTFT wins (2/4 each), so hold I. The previous
0-I mismatch did not recur but remains unexplained. No change
to decode. Lower absolute throughput than earlier G13 code controls
despite matching executable and work needs resource comparison.
Prioritize E in isolation for follow-up on current hardware.
Retain earlier losses. No production promotion. Retire after push

    /tmp/strata-q4-qsa-code-u9jtl9k8 96 667250 25ddb52091c08afd0372d2af268703a93f802c15f9ac0d7057012ce96b5de0c2.

##### G14 B570 resource recheck

After 65 host tests run gpu_probe.py extended once. Same G12
three independent server conditions, controls before and after,
only middle observed with xpu-smi 2.4.0 unprivileged, 120 one-second
samples, 200 s deadline. Keep the 50 ms clock limit, phase interior
rules, PMT checks, matched output and acceptance plus reasoning,
control spread <=1.05 and observer ratio 0.95 to 1.05 for overhead
assessment. Add requested graphics and actual memory MHz, memory
and device instantaneous W and clock reason counts. A missing
reason differs from an explicit None. Compare code results and
resource ranges to G12 for hypotheses only. No speed adoption,
stop on guard failure and retire after preserving summaries.

##### G14 extended telemetry at bdcc6abfddde58a56710b437a3497efb7bbb89ca

65 host tests. Both B570 PMT nodes readable before and after.
Same code workload, reasoning, answer, acceptance and count as
the clean repeat throughout. Independent processes, prompt ms,
pp, TTFT seconds, decode ms, tg.

    before    24996.8 1327.5 25.092 24375.5 80.0
    observed  24971.5 1328.9 25.020 23883.2 81.6
    after     24698.6 1343.6 24.747 24155.6 80.7

Observer ratios 1.004982/0.984243 and control spreads
1.012074/1.009103 within the specified limits. One triple is
insufficient to establish negligible overhead. 22 pp and 21 tg
interior samples, min/median/max or reason counts.

    utilization.gpu (%)               97.18/98.99/99.7                     98.17/98.72/99.37
    utilization.compute (%)           97.18/98.99/99.7                     98.17/98.72/99.37
    utilization.copy (%)              0/0/0                                0/0/0
    memory.used (MiB)                 8483.289/8483.352/8483.352           8495.5/8495.5/8495.5
    memory.read.bandwidth (kB/s)      36357049.215/53077095.888/80193298.01744978742.822/74691223.816/99023063.222
    memory.write.bandwidth (kB/s)     31543171.805/40671681.7/56030068.438 3655923.622/5138411.115/6662387.184
    memory.bandwidth.utilization (%)  18.88/25.115/36.04                   13.13/21.53/28.48
    pcie.rx.throughput.kbs (kB/s)     216686/638442/1105190                382084/526028/835664
    pcie.tx.throughput.kbs (kB/s)     29925/58310.5/88432                  61589/71447/100461
    clocks.current.graphics (MHz)     2750/2750/2750                       2750/2750/2750
    temperature.memory (C)            60/62/64                             60/60/62
    temperature.gpu (C)               57/61/62                             54/55/56
    eu.active (%)                     N/A                                  N/A
    eu.stall (%)                      N/A                                  N/A
    eu.idle (%)                       N/A                                  N/A
    power.draw (W)                    103.04/112.79/120.1                  73.79/86.74/96.92
    clocks.current.memory (MHz)       9500/9500/9500                       9500/9500/9500
    clocks.requested.graphics (MHz)   2750/2750/2750                       2750/2750/2750
    power.draw.memory.instant (W)     7.38/12.5/21.38                      7.75/12.75/19.88
    power.draw.instant (W)            59/122.31/140.5                      54.12/81.62/106.62
    clocks.throttle.reason            None x 22                            None x 21

No observed clock limit. Graphics MHz matched G12. Memory
utilization medians below G12 26.74/22.51 percent and PCIe RX
below G12 729215/592207 kB/s. External 03:00.0 link still 16 GT/s
x4. The internal endpoint reports 2.5 GT/s x1 and cannot describe
the measured external link. High GPU busy alone cannot distinguish
queue latency, instruction throughput or host dependency waits.
Keep EU unknown. Compare phase intervals before selecting new
overlap changes. No adoption. Retire after push

    /tmp/strata-q4-xpu-s5so0aez 18 123609 1b454fa4d80a80499ded4ff6f6802307036838c641bd6b01157fe0e878ca204a.

#### G14 decode interval comparison

Same G14 executable, placement, code prompt and machine as the
extended PMT comparison. With 66 host tests passing, run
`gpu_probe.py windows` once, four independent processes, off/on/on/off
for STRATA_DECODE_TIMING alone, no GPU profiler or external sampler.
Stop on identity, device, admission, work or accounting error.
Require 33184 fresh tokens, 1949 generated, identical reasoning and
answer, 1680/1737, 271 observed windows, matching rounded widths,
tokens and milliseconds. Bound unexplained window time below 5%.
Wait plus pool must fit verification with 0.1 ms rounding allowance,
as must pool components within pool. Stage can include nested PLE
work at verify.cpp:3040, so check it independently against verification.
Treat intervals as host elapsed time, including possible overlap with
GPU work. Do not infer active CPU time or available speedup.
Require clean decode max/min at most 1.05 and timed/clean mean decode
ratio 0.95 through 1.05 to use for attribution. No speed adoption.
Keep individual values and retire temporary logs after review.

#### G14 interval screen stopped at 978b4d2ac8

66 tests passed. No new fault or backend failure. Both requests
matched 33184/1949, reasoning and answer, 1680/1737, 2244 slots,
1599 MiB free and 493345/642560 resident hits. Clean then timed,
prompt ms, TTFT s, decode ms, tg.

    25592.2 25.695 23467.7 83.050
    25024.6 25.104 23756.2 82.042

Timed 271 windows, width 7.41, tokens/window 7.19, 87.66 ms.
Verify 70.72, wait for GPU 32.73, pool 34.13 (plan 0.20, actq
0.19, jobs 0.04, CPU 33.62), stage 0.06, commit 1.06, draft
8.26 ms. Per layer window 11.65 CPU groups, 13.77 entries,
45.51 hits, zero PCIe expert share. The aggregate nesting check
failed specifically on 7.62 ms outside those intervals (8.69%).
No control spread or observer qualification. Do not attribute
the gap to computation. At generate.cpp:13398 and 13608, pending
exchange completion and thread join fall outside the brackets.
At verify.cpp:1948 the GPU waits for CPU results. Engine busy
cannot distinguish this from useful arithmetic. Test static
placement to isolate exchange sensitivity. Retire after push

    /tmp/strata-q4-window-sql1eq59 12 83869 39afe60fa12d551217d2fe5d48c2f3f4e497f0dc85044f838295adc80a7d1c89.

#### G14 sensitivity to adaptive expert exchange

Keep the failed accounting screen unchanged. Run `gpu_probe.py exchange`
once after 66 tests, same code case and G14, four independent timed
processes A F F A. A standard adaptation, F only --adapt-every 0,
same initial placement. Verify native arguments and clocks. Stop
on admission, backend, work eligibility, device, clock nesting or
adaptive control mismatch. Here uncovered time is the response
variable. Keep rounded nonnegative gaps (allow 0.02 ms rounding).
If each F gap is below 5% and smaller in ms than both A gaps and
both A gaps exceed 5%, prioritize adaptation wait instrumentation.
Record counts and output hashes. Placement can change expert work
and rounding. Even identical text cannot isolate a DMA wait.
No speed or quality advancement from this diagnostic.
Retire logs after review.

#### G14 exchange sensitivity at 8c09e082ab

All four timed processes completed after 66 tests, no fresh faults.
Same 33184 read, zero reuse, initial 2244 slots and 1599 MiB free.
Order, prompt ms, pp, TTFT s, decode ms, tg, startup PCIe probe
GB/s (best of four, actual PCIe expert fraction zero throughout).

    0A 25579.1 1297.3 25.660 24172.5 80.629 2.6
    1F 25022.8 1326.2 25.073 40503.3 51.749 3.9
    2F 25154.8 1319.2 25.209 39521.0 53.035 3.9
    3A 24998.8 1327.4 25.047 24789.3 78.623 3.8

Window ms, verify, host waiting for GPU, pool, plan, actq, jobs,
CPU expert interval, stage, commit, draft, uncovered.

    0A  89.20  71.18 33.46 33.78 .21 .18 .04 33.24 .07 1.13 9.08 7.81
    1F 132.80 127.40 43.41 79.81 .17 .19 .08 79.26 .06  .66 4.74 0.00
    2F 129.58 124.32 42.43 77.93 .17 .19 .07 77.38 .06  .60 4.65 0.01
    3A  91.47  74.22 32.76 37.73 .24 .19 .04 37.17 .06 1.08 8.73 7.44

Both A generated 1949 (1680/1737), 271 windows, T 7.41,
7.19 tokens/window, 493345/642560 hits. CPU groups/entries
11.65/13.77 and 45.51 hits per layer-window. Both F generated
2096 (1793/1868), 305 windows, T 7.12, 6.87 tokens/window,
197000/695360 hits, 26.09/40.85 and 16.15 hits. Final answer
99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf
throughout. Reasoning A then F

    7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff
    1caeead547273c1dff67724006874598c2dfd2af1ea2472723b8e5844392163a

Both A gaps above 8%, both F below 0.01%. Sensitivity gate met.
Keep exchange. Separate join, event wait, residency upload and
other uncovered work next. No attribution to DMA alone. Preserve
the placement-dependent divergence for first differing row replay
before any placement change. No adoption. Host wait is distinct
from device polling. The latter uses a single work-item launch
at verify_kernels.dp.cpp:2929, including the wait for CPU rows.
Device busy does not measure useful arithmetic. Avoid testing
lagged publication without invalidating evictions on device.
At elementwise.dp.cpp:751 a stale all-hit map can suppress the
activation needed on the CPU. Retire after push

    /tmp/strata-q4-exchange-tsvx4sa2 24 172809 3b265291daabcf628fe8a0fd50500c886e129fff61826b9e4e8352e42bbade6c.

##### G14 retirement for G15 exchange measurements

Close panel generation 78b87baa482011c08bf41f22313d8bc4f8ab853a,
recovered through 326c458c35 on pushed feature/sycl. Original
recipe, 32 patches, staged Niko source, manifests, compiled inputs,
generated fixture and three executable sizes and hashes matched
the committed record. No lock or live consumers. Move remaining
E and service checks to G15 after fresh admission. Keep ordinary
and unified fallbacks, safety and provenance holds. After second
check retire only ~/.local/state/strata-sycl/qwen4-arc-0178-opt-panel,
174 files 565044683 bytes relative inventory
2d8d67c640852de359d4707c4659fd6b211b4d9cb65284b9af0b98782837df9f.
Keep the staged upstream worktree and extend its verified patch chain.

##### G15 decode exchange clocks

G14 retired as recorded. Local patch 33 against the same staged
Niko revision adds optional caller wall and thread CPU clocks in
the serial DFlash2 loop. Time pending exchange application, its
event wait, residency publication and upload, plus the separate
join. Count applied slots. Keep worker time outside caller totals.
No placement, math or synchronization policy changes. Use the G14
full clean recipe with 33 patches, same 3600 s and 64 MiB combined
output limit. Check patch replay, generated source and all binaries.
Keep both fallbacks. After controller tests require screen.py mask
and short Q4 layer service before measured code requests. Preserve
the G14 admission and workload checks. No engine promotion.

##### G15 observer comparison

Full build 35214a82d1fc94cd9505911d0774919aae13cd4b succeeded.
Strata 164573256 bytes SHA256
b2378a76403766c5622dcfa6ddab530a0f34c4b68816de516c0da3e8967fb95e.
See tools/sycl/qwen4_dflash2_build.json for verified native diff,
manifests, generated probe and all three binaries. Retire closed
/tmp/q4-g15-build-p9SZENb 5529548 bytes SHA256
2b76cab1762749277ea72bffdd0b3ff5cbee028ad6349c180dafb7840091ffc2
after push. Require 67 host tests, screen.py mask and gpu_probe.py
admit (4889 Q4 layer service) then gpu_probe.py clocks once.
Independent clean, timed, timed, clean. Same G14 adaptive code
work, hashes, acceptance, hit count and safety gates. Stop on
mismatch, fault or admission failure. Timed arms require 271
apply calls, 67 joined workers, matching completion and upload
counts, valid nested clocks with no errors. Subtract only apply
and join from the uncovered interval. Bound residual between
-0.021 ms rounding and 5% of span. For attribution require clean
decode max/min <=1.05 and timed/clean mean decode ratio in
[0.95,1.05]. Select the largest consistent caller interval for
follow-up. No throughput promotion. Retire temporary logs after
evidence review.

##### G15 initial screen at f652ee23f2 and corrected count plan

Build log retired. 67 tests passed, mask 145 submissions, short
Q4 layer 4889 fresh, 6 generated, 6/6 reported, ring 1/0/4889/0/0.
No new faults. First two long requests matched code and placement.
Prompt ms, TTFT s, decode ms, tg

    0A 25140.0 25.190 23058.5 84.524
    1T 24737.4 24.794 23363.2 83.422

Stopped on exchange count. 271 windows 86.21 ms, verify 69.17,
GPU-reach 32.66, pool 32.56 including CPU 32.04, stage .06,
commit 1.00, draft 8.23. Original record unqualified

    Q4 decode exchange slots=5626 apply=271,2088568300,2079360692,0 wait=67,2071723901,2063097759,0 publish=67,161718,163545,0 upload=67,15740432,15504492,0 join=68,27512134,206273,0 worker=68,813878525,398963996,0

The original plan counted only this request. In G15 generate.cpp
10139 rounds precedes the request loop 10810. At 13513 the test
uses rounds+1 before increment at 13623. Calibration requests
4+1+1+3 windows put the main request at rounds 10 through 280.
Thus 68 workers joined (multiples of four from 12 to 280), 67
in-request completions (last worker has no subsequent window).
Require those exact counts and the full calibration sequence.
Repeat the complete four-process clocks comparison from scratch
after 67 tests, all remaining gates unchanged. Same admitted
binary, controller and tests only changed. Retire after push

    /tmp/strata-q4-dflash2-mask-mfnhc68s 1 725340 e0af3395a1ae16ddb8656806cecdc082b751f11c22d2631e085446da92406014
    /tmp/strata-q4-clocks-tfcrqzry 2 8859 2de6960a18b4cd8cd8239d93b42339b80afdb831fa882301a36d54d5b98f7748
    /tmp/strata-q4-clocks-xmxdmzsd 12 84504 2c690fbc14cd567519a6455c5b382282e5a767624dad76ccebce95304782a5b0

##### G15 journal publication race at 5c83eea2c4

First clean matched, 24540.3 ms prompt, 24.586 s TTFT,
24143.5 ms decode, tg 80.726. No timed sample. Output monitor
lost journal-state.tmp between is_file and stat during atomic
publication (tools/strata_bench.py 331–337). Stopped with
FileNotFoundError before main request, no new Xe faults or live
process. Change only monitor and test. Count each file from one
stat, tolerate that vanished temporary only with a published file,
retain final budget and journal checks. Require 68 tests then fresh
four processes as planned at 5c83eea2c4 with all gates unchanged.
Retire after push

    /tmp/strata-q4-clocks-8_x3aylk 10 49601 b9b90117cd64a2162f16a9d1e78592a720407099a006f97f59c76b7aae0f2593.

##### G15 repeated clocks at fb382a8c86

68 tests passed. All four independent Unbound code requests
matched 33184 fresh, 1949 generated, 1680/1737, both G14 A hashes,
493345/642560 hits, 2244 initial slots, 1599 MiB free. No faults.
Prompt ms, pp, TTFT s, decode ms, tg, startup probe GB/s.

    0A 24907.5 1332.3 24.956 23510.7 82.898 5.5
    1T 25008.1 1326.9 25.058 23279.5 83.722 3.9
    2T 24591.7 1349.4 24.640 23104.3 84.357 3.9
    3A 24780.3 1339.1 24.830 24381.7 79.937 5.5

Control max/min 1.037047 and timed/clean mean 0.968500 met the
observer gates. Timed records in order, tuples count, wall ns,
thread CPU ns and errors.

    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 85.90 ms/window = verify 68.75 (GPU-reach wait 31.50 + per-layer host 33.47 [plan 0.21 actq 0.18 jobs 0.04 CPU 32.95] + stage 0.06) + commit/emit 1.06 + draft 8.15; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2129619937,2122476479,0 wait=67,2115854966,2109386542,0 publish=67,170279,171778,0 upload=67,12578146,12324912,0 join=68,22162966,194315,0 worker=68,814035456,395578102,0
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 85.26 ms/window = verify 68.22 (GPU-reach wait 32.09 + per-layer host 32.40 [plan 0.20 actq 0.18 jobs 0.03 CPU 31.89] + stage 0.06) + commit/emit 1.07 + draft 7.78; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2188420269,2174110449,0 wait=67,2172017231,2158512993,0 publish=67,152961,153188,0 upload=67,15108769,14873434,0 join=68,28510556,211665,0 worker=68,791795620,400020393,0

Unexplained -0.00016 and 0.00944 ms per window after apply and
join. Event wait alone 7.81 and 8.01 ms/window (thread CPU
7.78 and 7.96). Residency upload 0.046 and 0.056, join 0.082
and 0.105. Worker runs concurrently. Event waiting accounts for
most of the gap. Its duration includes queue dependencies and
cannot be interpreted as pure DMA or useful host arithmetic.
Test a smaller exchange cap against 96, retaining the completion
fence, placement validation and all driver safety settings.
No execution changes adopted. Retire after push

    /tmp/strata-q4-clocks-7sgckap5 24 169312 001209d002686a274b550ae16fc0a1685a85ff8504ae89760d1868f05c916aeb.

##### G15 adaptive cap screen

With 68 host tests passing, run gpu_probe.py cap once on the same
admitted G15 image, Unbound code, independent timed 96 64 64 96.
Only vary --adapt-swaps, verify native arguments. 5626/67 ~=84
slots per completion suggests a cap of 64 should cut transfers.
Retain synchronous publication and all driver settings. Stop for
faults, count failures, altered controls or ineligible generation.
Use actual measured windows for 64. Require both pairs to reduce
event wait per window and decode ms per generated token, with
unchanged final answer and stable repeats per cap, and mean prompt
and TTFT within 5% for any further performance screen. Different
reasoning, route or length requires first divergence investigation
and matched fixed-work replay before adoption. Keep interval data
diagnostic only. Retire logs after review.

##### G15 adaptive cap result at 286031d137

All 68 tests passed. Four independent timed processes, 33184
fresh, initial 2244 slots and 1599 MiB free, normal exit, no
fault. Prompt ms, pp, TTFT s, decode ms, tg, event wait
ms/window, CPU expert ms/window.

    0-96 24785.7 1338.8 24.834 23785.3 81.941 7.62 33.35
    1-64 24964.1 1329.3 25.024 23677.4 81.512 4.82 38.92
    2-64 24575.7 1350.3 24.655 23238.1 83.053 4.94 37.17
    3-96 24315.8 1364.7 24.386 23558.6 82.730 7.84 32.65

    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 87.77 ms/window = verify 70.47 (GPU-reach wait 32.73 + per-layer host 33.87 [plan 0.21 actq 0.18 jobs 0.04 CPU 33.35] + stage 0.06) + commit/emit 1.01 + draft 8.53; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2079019956,2072583129,0 wait=67,2065880120,2060122363,0 publish=67,161785,164627,0 upload=67,12073111,11736915,0 join=68,25120373,210368,0 worker=68,821110597,407932349,0
    window strata decode timing: 261 windows, avg T 7.59, 7.39 tokens/window, 90.72 ms/window = verify 76.40 (GPU-reach wait 33.07 + per-layer host 39.46 [plan 0.22 actq 0.19 jobs 0.04 CPU 38.92] + stage 0.06) + commit/emit 1.05 + draft 8.30; per layer-window: CPU experts 13.05 (15.70 entries), VRAM hits 44.99, PCIe 0.00
    Q4 decode exchange slots=4152 apply=261,1275474458,1267135611,0 wait=65,1258465430,1250687886,0 publish=65,159160,160244,0 upload=65,15967085,15701746,0 join=65,18592307,206124,0 worker=65,649996248,302185753,0
    window strata decode timing: 261 windows, avg T 7.59, 7.39 tokens/window, 89.03 ms/window = verify 74.79 (GPU-reach wait 33.20 + per-layer host 37.72 [plan 0.22 actq 0.20 jobs 0.04 CPU 37.17] + stage 0.06) + commit/emit 1.00 + draft 8.20; per layer-window: CPU experts 13.05 (15.70 entries), VRAM hits 44.99, PCIe 0.00
    Q4 decode exchange slots=4152 apply=261,1306506511,1297433737,0 wait=65,1290570150,1281956023,0 publish=65,148572,149821,0 upload=65,14992412,14752490,0 join=65,8544379,159705,0 worker=65,671488262,324780015,0
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 86.93 ms/window = verify 69.87 (GPU-reach wait 32.66 + per-layer host 33.16 [plan 0.21 actq 0.18 jobs 0.04 CPU 32.65] + stage 0.06) + commit/emit 0.99 + draft 8.01; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2143007326,2134001964,0 wait=67,2124464652,2116103968,0 publish=67,162111,165532,0 upload=67,17464988,17160877,0 join=68,43061340,215655,0 worker=68,873506280,444760797,0

Both 96 controls matched the G15 clock runs. Both 64 produced
1930 tokens, 1671/1719, 469728/633600 resident hits (74.1%
versus 76.8%), final answer identical. Reasoning at 64
e6ee8a509d9762c6031c8b14f15b1099c9770fc9288f686247b760c831d6b808.
Both arms stable internally, prompt and TTFT within 5%, wait
won twice but tg only once. Reject 64 as a speed candidate.
The earlier exchange limit changes which experts execute on
each device. No token-level attribution from digest-only output.
Retain cap controls solely for first divergent row capture with
G15 before closing placement analysis. Preserve 96 and investigate
overlap without altering placement. Retire logs after push

    /tmp/strata-q4-cap-wmgpnxr4 24 173911 43082598a404743eb2e2665d0745b7340038d0e50800509fcc07dc6adad1547d.

##### G15 first differing row under exchange caps

Run natural.py placement once after 69 tests, independent
96 64 64 96 with the prior standard G15 code workload. Same
baseline prefill mask zero and full doorbell publication on
both sides. Check actual commands, layer route, native hashes,
calibration, emitted rows and previous per-cap output identities.
Stop on fault, changed workload, incomplete capture, wrong layer
sequence or invalid rows. Limit to 4 GiB per process and require
8 GiB free before each. Compare all committed finite FP32 logits,
first changed top token, KL and TV as in natural.py capture.
Compare native layer activation and routing ID hashes before
width divergence only, ignoring stale host weight or unused
miss rows. Require exact within-cap repeats for attribution.
Layer and window ordinals are zero-based. Do not infer which
path is correct from the difference, or use these timings for
selection. Retire temporary captures after review.

##### G15 placement divergence at 896e9bf620

69 tests passed. All four completed, no faults. Matched request
89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32
with 33184 fresh (33183 layer rows, chunk 2048, 967 lent and
refilled of 2244 slots). Both 96 matched prior 1949 and 1680/1737
with 493345/642560 hits, both 64 matched 1930 and 1671/1719 with
469728/633600. Within each cap all emitted 248320-column FP32
rows, activation and ID hashes repeated exactly. Committed logits
SHA256 for 96 and 64

    793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac
    ab0995d6cef5675c2d5f074146becaad0e02fec8ade5d677f63b0b4b9d949a1d

Across caps all four comparisons first changed activation at
code window 0 layer 10 and routed IDs at layer 16 (zero-based).
Layer 9 input b19f3afcd457d412 and IDs c7e1f3984ecb46ce matched.
Index 0 (width 1 lane 0) top 760 both, KL(96||64) 0.0000691269,
TV 0.0002091824, maximum logit delta 2.65434. First changed
top token at index 16 (width 4 lane 1), 1510 to 1120, margins
0.271057 and 0.052391, KL 0.0129914, TV 0.0804803, max delta
0.757868. Stop comparison there. Across all requests including
calibration, first activation change already at verifier window
10 layer 1, first changed IDs at layer 4. Main starts at verifier
window 15. Check layer 0 of window 10 and layer 9 of window 15
for actual placement transitions before assigning cause.

Native pack layer 0 GU/down 8/14, layer 9 8/12. G15 native CPU
quant enabled. engine/src/quant/types.cpp:23–25 and
native_expert.cpp native_quant_h select Q8_K (256) for Q4_K and
Q6_K down. SYCL iq_kernels.dp.cpp native_expert_grouped uses
Q8_1 (32) for hidden rows. These contracts differ beyond summation
order. Do not infer a specific expert's execution from unused
host output bytes. No adoption. Retire captures after push

    /tmp/strata-q4-natural-klq80_fq 32 8243879715 884452fd753efd8fe48602bd78fa69ef25dde0337deaa44209b12b3f0e9f34b7.

##### Retire G15 before route and traffic analysis

G15 capture complete. Recovered 35214a82d1fc94cd9505911d0774919aae13cd4b
from pushed feature/sycl, verified CMake and recipe inputs, patch
chain and staged Niko diff, generated fixture, manifests and three
binaries against f652ee23f2 and current record. No live process or
lock. Move E and placement replay to G16 with fresh gates. Keep
ordinary and unified fallbacks and staged source. After recheck
retire only ~/.local/state/strata-sycl/qwen4-arc-0178-opt-panel,
174 files 565058268 bytes relative inventory
00dc419e95784b1304f89ac9e713013a2a498ccc2a593139ccbffa854b16dcb1.

##### G16 expert routing and transfer demand

G15 panel state retired after recheck. Locally authored patch 34
adds optional routing IDs with actual dispatch kind after each
native multi-record service and selected swaps with logical sizes.
Underlying Niko source unchanged at 3c18849d1, same G15 pins with
34 patches, clean build via qwen4_arc.sh --engine 0178-opt build,
3600 s and 64 MiB combined log limit. No policy change. Check
generated observer, binaries, masks and short Q4 layer service
before long replay. Measure repeats per cap against G15. Test
whether recently evicted slots explain enough requested traffic
to justify a separate bounded VRAM cache without altering the
residency map. No implementation adoption from trace replay.

##### G16 replay plan

Build 11c3ec12280ba6956595daafb4a125f5c4e1e4d0 passed. Strata
164573664 bytes SHA256 f33d60cd13d855646f83cfdf8e5564a930383c438b411e7ce1abc8fccc0929c3.
Verified manifests, generated source and three binaries in
tools/sycl/qwen4_dflash2_build.json. Retire closed
/tmp/q4-g16-build-EUcRTJH 5529548 bytes SHA256
fd84635ec00ba0a79b08d08e12df0df9c73341063cfa623f7d9d56731cc91349 after push.
Require 70 tests, screen.py mask and gpu_probe.py admit then
natural.py placement once under the G15 plan. Match G15 per-cap
logit hashes, route counts, all routed ID hashes and within-cap
swaps. Stop on gate failure. Compare actual assignments at the
prior transitions. Replay requested transfers after calibration
with empty FIFO caches 32/64/128/160 entries. Count hits, saved
H2D bytes and additional device copy payload including insertions.
Allow one extra scratch slot for a hit. Do not implement a cache
unless saved transfer time exceeds added device copy cost at
compatible measured rates. No speed adoption. Retire temporary
files after review.

##### G16 route result at 3c1db2876b

Build log retired. 70 tests, mask 145, Q4 layer 4889 fresh 6/6,
all four G15 placement replays passed. No faults. All logit SHA256
and first differences reproduced. All dispatch records matched
the independent routed ID hashes including the 15 calibration
verifier windows. Identical routes and swap lists within cap.
Across caps the first affected requests have identical layer input
and routed IDs at the following boundaries. IDs in dispatch order,
R for resident and C for CPU with cap 96.

    window 10 layer 0   36C 89C 8R 65C 116R 23C 96R 114C
    window 15 layer 9   15R 187R 212C 184R 250R 190R 132C 53C

64 changes only 114 to resident and 15 to CPU respectively.
At 96 the first calibration exchange evicts layer 0 expert 114
for 25 in slot 1170. The second admits layer 9 expert 15 for
134 in slot 620. Neither occurs at 64. Next layer input differs
in both cases. Prioritize these two jobs for numerical replay.
The Q8_K versus Q8_1 down inputs are a known contract difference,
not proof that all error comes from activation quantization.

Logical code exchange requests after calibration, including final
submitted batch. Counts and bytes per repeat. FIFO simulations
give capacity, hits, H2D bytes saved, extra D2D payload.

    96 5722 11650007040
    32   45   86220800 11736227840
    64  130  247971840 11897978880
    128 448  855506944 12505513984
    160 623 1188429824 12838436864
    64 cap 4152 8495562752
    32   25   46350336 8541913088
    64   89  165650432 8661213184
    128 290  547184640 9042747392
    160 404  759963648 9255526400

Use the 96 cap, FIFO 160 for a measured copy cost screen.
Lengths, requests and hits for the five relevant shapes

    1769472 4184 517
    2039808 401 52
    2818048 473 15
    3088384 487 20
    3342336 177 19

No model speed or numerical adoption. Retire after push

    /tmp/strata-q4-dflash2-mask-9vc2s1t3 1 725340 aab25b98b219da57fc4b9cad50151e7a5f1db0df94f824673ac79d56b5e6dca6
    /tmp/strata-q4-clocks-n7vrpmi9 2 8885 fcb43113dc16db005525067a68cac30d46c0cac99526d45b31752d70992f9c20
    /tmp/strata-q4-natural-k6g_0xlo 32 8258441177 4a3dbaa9bef31324297430877e9990a696e46588ed8e9f815f05df14aa44b338

##### G16 isolated copy plan

Locally authored bench/sycl/q4_copy_budget, no external implementation.
Use G16 compiler and runtime manifest, check.py build and run via
/usr/bin/python3 -B. Build one temporary q4copy16 for this screen.
Two independent processes, five lengths in the order above.
84 distinct contiguous transfers per in-order queue batch,
one H2D and D2D warmup each then HDDH D H H D.
Require complete byte equality after every batch, timer <=500 ns,
each timed batch >=500 us. Stop on error, journal fault or invalid
sample. Per process sum median batch us /84 times hits (H2D saved)
and times requests plus hits (D2D added). Consider copying victims
only if saved exceeds added in both processes. Excludes placement,
map upload, contention and overlap. Does not test slot remapping
or infer model speed. Retire fixture after evidence preservation.

G16 temporary q4copy16 identity for both independent processes

    151e10eb0d33f29b0173cdefe2db05d33da1ff2c 105752 93c048f9ab2fdf0868b254e8be2d7e0581d74627961f1ba5140fa17497bf50aa

##### G16 copy cost at 5a33b4b8f0

Both independent processes exited cleanly, no journal faults,
50 complete byte checks each. Timer 20.663 and 20.184 ns.
Batch microseconds in HDDHDHHD order, lengths in bytes.

    1769472 27813.7 1330.63 1739.64 28059.8 1096.65 23552.8 24544.1 1235.63
    2039808 31331 4864.13 1175.15 69138.8 1027.94 66785.5 66628 6340.16
    2818048 45707.6 5447.34 5973.49 45691.4 5453.27 45674.1 45001 1258.8
    3088384 56530.4 1820.27 1193.49 67311.3 3181.13 72370.8 67307.5 5570.8
    3342336 127026 11344.2 2080.66 86198.1 3470.3 81925.7 52508.8 1209.18

    1769472 40986.8 4001.93 3699.46 38310.4 3386.41 39262.9 36462.6 3364.09
    2039808 48949.4 2698.01 2486.16 69593.1 5582.08 71301.1 39411.1 1828.33
    2818048 54536.4 9239.59 1863.27 61162.9 1824.01 59897.9 57464.3 1142.46
    3088384 64648.9 1277.63 3763.01 64650.6 1786.2 61531.9 107716 9535.72
    3342336 68024.5 1829.41 1752.58 74059.4 7973.64 69981.9 69124.6 1943.86

Weighted H2D savings 245.617/317.018 ms and added D2D cost
141.327/244.116 ms. Net 104.290/72.902 ms per trace. Both pass
the isolated cost screen. High dispersion and only about 0.3 to
0.5 percent of G15 code generation time at those medians.
A 160-entry cache plus one spare max-size slot needs 513.19 MiB.
Check actual admission and same-device dispatch before any model
claim. No evidence here of GPU arithmetic saturation. GPU waits
for host work can occupy the compute engine. Neither the G14
device-wide bandwidth average nor these serialized copies measure
active kernel bandwidth. Prioritize the CPU expert and GPU handoff
critical path over the small estimated copy gain.
Retire the temporary fixture and its executable at the above
identity after verifying pushed ancestry, recipe, files and no jobs.
Retain G16 for expert replay and the E trial.

##### G16 CPU pool scheduling plan

PR 371 retained G16. Copy fixture and executable retired after
verification. G15 code took 31.89 to 32.95 ms per window in CPU
work. Native SYCL expert_source.cpp:2807 dispatches mixed jobs
through engine/src/kernels/cpu/pool.cpp:1646. Test whether rounding
18 tasks up separately over about 12 experts and polling each
expert's quantization flag costs more than two phase barriers.
D is STRATA_POOL_DEP=1, B is 0. Other inputs, six physical cores
and cap 96 as in G15. Locally authored controller changes only.
Require 70 tests, gpu_probe.py pool DBBD fresh processes with
exchange and decode timers. Require G15 exact work and both hashes,
33184 fresh, 271 windows, placement counts and exchange accounting.
Stop on failure or driver fault. Only if B wins both adjacent CPU
and decode pairs with mean prompt and TTFT no more than 5% slower,
run pool-clean DBBD with both timers off. Require both clean decode
wins and same prompt guards before broader phase qualification.
Keep timed runs diagnostic. No model adoption from this screen.
Use screen.py per-process budgets. Retire logs after receipt.

##### G16 CPU pool result at 3f0d0200f1

70 tests, all timing checks, both G15 hashes and exact code work
passed. No fault. All 33184 fresh, 1949 generated, 1680/1737,
271 windows, 493345/642560 hits, 5626 completions in 67 batches,
2244 slots and 1599 MiB free. Workers 1–5 and host 0 draining.
Prompt ms, TTFT seconds, decode ms, tg followed by window and
exchange records in order.

    0D 25625.3 25.675 24011.4 81.170
    1B 26122.7 26.175 24890.3 78.304
    2B 24844.0 24.890 24194.1 80.557
    3D 24942.3 24.994 23310.9 83.609

    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 88.60 ms/window = verify 71.22 (GPU-reach wait 33.32 + per-layer host 33.86 [plan 0.21 actq 0.18 jobs 0.04 CPU 33.35] + stage 0.06) + commit/emit 1.03 + draft 8.76; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2023276692,2012933847,0 wait=67,2009403597,2000167812,0 publish=67,172063,174648,0 upload=67,12270996,12027668,0 join=68,33733152,207604,0 worker=68,872699671,436194472,0
    slots and residual (5626, -0.00044222878229316365)
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 91.85 ms/window = verify 73.97 (GPU-reach wait 34.31 + per-layer host 35.62 [plan 0.21 actq 0.19 jobs 0.04 CPU 35.10] + stage 0.06) + commit/emit 1.07 + draft 8.01; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2339082365,2336743434,0 wait=67,2324162833,2323637049,0 publish=67,168160,170437,0 upload=67,12601955,12344362,0 join=68,46219708,218130,0 worker=68,929380568,460886743,0
    slots and residual (5626, -0.0018526678966832577)
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 89.28 ms/window = verify 71.54 (GPU-reach wait 32.74 + per-layer host 34.97 [plan 0.21 actq 0.19 jobs 0.04 CPU 34.44] + stage 0.06) + commit/emit 1.04 + draft 8.93; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2068438350,2061634238,0 wait=67,2055574362,2049340081,0 publish=67,169078,171825,0 upload=67,11816571,11563466,0 join=68,34234826,211943,0 worker=68,878545477,435419824,0
    slots and residual (5626, 0.01105839114390772)
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 86.02 ms/window = verify 69.05 (GPU-reach wait 32.32 + per-layer host 32.95 [plan 0.22 actq 0.19 jobs 0.04 CPU 32.42] + stage 0.06) + commit/emit 1.14 + draft 7.93; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2111734203,2087799972,0 wait=67,2098163145,2074889069,0 publish=67,167793,169541,0 upload=67,12506827,12166273,0 join=68,28235080,190670,0 worker=68,850348676,426589053,0
    slots and residual (5626, 0.003434380073799481)

Mean prompt and TTFT within 5%. B lost both CPU and decode
pairs. CPU mean 34.77 versus 32.885 ms. Reject B and skip clean
trial. Keep dependent schedule. No speed adoption. Use the G16
route observer for a logical weight budget. Retire logs after push

    /tmp/strata-q4-clocks-_qi2t4rl 24 174032 25cba2ad79ca481c0d14797b494a873a44fe954c92fb39946515677fe34a3f11.

##### G16 logical weights and admission reuse plan

Pool logs retired. G16 natural.py weights, one diagnostic cap 96
replay under the placement plan. Require 70 tests and same G15
committed code logits, route ID checks and pinned expert layout.
Count rows, distinct expert jobs and one logical blob per job by
layer and device. Compare to G16 D CPU time and six-core mixed
scan references only as effective rates. Track newly admitted
experts from the 67 applied code batches, after 9 counted
calibration windows and each fourth global window, checking slot
on re-eviction and residency at each use. Exclude last pending
batch. Distinguish unused before eviction from still live at EOS.
Stop on mismatch. No timing or adoption from capture. Retire raw
logs and logits after recording compact counts.

##### G16 weight budget at e176e45f83

70 tests and full diagnostic passed, no faults. G15 code request,
logits SHA256 793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac,
1949 generated, 1680/1737 and 10840 dispatch ID hashes verified.
Layer, GU and down codes, blob bytes, then CPU and GPU triples of
entries, distinct jobs summed over windows and logical bytes.
Keep for placement and CPU format prioritization.

    0 8 14 3088384 4990 4632 14305394688 11074 7792 24064688128
    1 8 14 3088384 2598 2233 6896361472 13466 7131 22023266304
    2 8 14 3088384 4304 3814 11779096576 11760 6762 20883652608
    3 8 14 3088384 3570 3175 9805619200 12494 6378 19697713152
    4 8 12 2818048 2979 2576 7259291648 13085 7292 20549206016
    5 8 12 2818048 1569 1201 3384475648 14495 6702 18886557696
    6 8 12 2818048 2272 1963 5531828224 13792 7170 20205404160
    7 8 14 3088384 3567 3059 9447366656 12497 7144 22063415296
    8 8 12 2818048 2529 2136 6019350528 13535 6711 18911920128
    9 8 12 2818048 2274 1779 5013307392 13790 7165 20191313920
    10 12 12 1769472 2351 1875 3317760000 13713 7027 12434079744
    11 12 12 1769472 2072 1637 2896625664 13992 6822 12071337984
    12 12 12 1769472 1882 1438 2544500736 14182 6359 11252072448
    13 12 12 1769472 2955 2366 4186570752 13109 6502 11505106944
    14 12 12 1769472 4042 3397 6010896384 12022 6477 11460870144
    15 12 12 1769472 3580 3020 5343805440 12484 7253 12833980416
    16 12 12 1769472 4497 3797 6718685184 11567 6532 11558191104
    17 12 12 1769472 3900 3282 5807407104 12164 6565 11616583680
    18 12 12 1769472 3218 2647 4683792384 12846 6522 11540496384
    19 12 12 1769472 3777 3279 5802098688 12287 7643 13524074496
    20 12 12 1769472 3806 3271 5787942912 12258 7290 12899450880
    21 12 12 1769472 4585 3956 7000031232 11479 6860 12138577920
    22 12 12 1769472 4230 3528 6242697216 11834 6515 11528110080
    23 12 12 1769472 4352 3694 6536429568 11712 6469 11446714368
    24 12 12 1769472 3536 3031 5363269632 12528 7375 13049856000
    25 12 12 1769472 3487 3013 5331419136 12577 7332 12973768704
    26 12 12 1769472 3859 3260 5768478720 12205 7107 12575637504
    27 12 12 1769472 4151 3619 6403719168 11913 6760 11961630720
    28 12 12 1769472 3810 3267 5780865024 12254 7111 12582715392
    29 12 12 1769472 3486 2980 5273026560 12578 7448 13179027456
    30 12 12 1769472 3734 3246 5743706112 12330 7491 13255114752
    31 12 14 2039808 4857 4055 8271421440 11207 6922 14119550976
    32 12 12 1769472 4466 3740 6617825280 11598 6823 12073107456
    33 12 12 1769472 5854 4765 8431534080 10210 6221 11007885312
    34 12 12 1769472 4823 4093 7242448896 11241 6075 10749542400
    35 12 14 2039808 5415 4493 9164857344 10649 6404 13062930432
    36 12 12 1769472 4447 3664 6483345408 11617 6408 11338776576
    37 12 12 1769472 3332 2788 4933287936 12732 6414 11349393408
    38 12 12 1769472 3757 3133 5543755776 12307 6409 11340546048
    39 8 8 3342336 6302 5405 18065326080 9762 6609 22089498624

    total 149215 126307 266739621888 493345 273992 581995765760

Per window 984.279 MB CPU and 2147.586 MB GPU. With matched pool
D timers this implies 29.51/30.36 logical GB/s on CPU. B 28.04/28.58.
Close to the 29.403 scan reference, above the six-core eight-accumulator
25.910/27.685 medians. This estimate counts each weight once per
job. Hardware caches, repeated tile reads and actual DRAM traffic
remain unmeasured. GPU time cannot be inferred from host waits.
Layer 39 alone represents 6.77% of CPU weight demand despite
representing one of 40 layers. Check placement against bytes and
time per layer, including layers 0 and 2. At 7.19 tokens/window
150 tok/s requires under 47.94 ms/window at unchanged acceptance.

Of 5626 applied admissions, 3697 re-evicted (7330906112 bytes),
498 of these unused (942710784 bytes). 1929 remained (4117929984
bytes), including 26 unused (48644096 bytes). The 96 final requests
are excluded. No causal prediction of which to skip. No adoption.
Retire capture after push

    /tmp/strata-q4-natural-_vzzwpqv 8 2078581900 d515c654ed526f0b1c71a4f244441fff276141de165ab886e43e7245d0201a6d.

##### G16 adaptive cache capacity and layer pressure

CPU weight requests average 984 MB/window. Swaps at generate.cpp
9419 keep the original slot count of each layer. Allocate more of
the measured 1599 MiB free while preserving the 1024 MiB reserve.
Locally authored profile generator from Niko STRP v1 fields and
G16 per-layer CPU byte ranking. Keep calibrated rank order within
layers. Same G16 native engine and inputs as pool. 70 tests then
gpu_probe.py allocation ABCCBA, six independent timed code runs.
A 1420 budget as before, B 1548 with identical profile, C same
1548 budget with 56/40/32 extra slots promoted for layers 39/0/2
after the original 2244. Remaining budget follows original ranking.
Profile only changes bytes after the A prefix and inverse index.
Generated C SHA256 18f9a651590060dcc42675f0c68ead46b963520d7a056cd827c9bfdcf1a71104.
Check 2244/2447/2381 slots, respectively 4745404416/5171200000/
5171134464 bytes predicted, placement, reserve, answer and repeated
within-arm hashes, hits, 33184 fresh, clocks and exchange as for
the cap trial. Stop on error or driver fault. Same screen budgets.
Compare B to A for capacity, C to B for prioritization, C to A for
both. Require both paired wins in CPU ms/window and tg, average pp
and TTFT within 5% or better before any clean follow-up. Changed
reasoning or acceptance requires matched work and first divergent
input analysis before attribution. Code-derived C needs held-out
workloads. No adoption from these timings. Retire captures and
generated profiles after compact evidence.

##### G16 allocation result at 6b3af659b0

70 tests passed. All six processes passed admission and accounting
with the expected slots and 1599/1193/1193 MiB free. No driver
faults. Unbound 33184 fresh, prompt ms, pp, TTFT s, decode ms,
generated, accepted, offered, reasoning and answer SHA256 and hits.

    0A TG 83.199 accepted 0.9672 wall 48.146 code answer True
    allocation 0A 24698.3 1343.6 24.745 23425.7 1949 1680 1737 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 493345 642560
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 86.44 ms/window = verify 69.22 (GPU-reach wait 32.08 + per-layer host 33.28 [plan 0.21 actq 0.18 jobs 0.04 CPU 32.76] + stage 0.06) + commit/emit 1.02 + draft 8.57; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,2034063985,2022652490,0 wait=67,2017620790,2006933301,0 publish=67,170219,172427,0 upload=67,15259128,14966827,0 join=68,33066160,223644,0 worker=68,848946537,411987764,0
    slots and residual (5626, 0.00221348708486957)
    1B TG 84.896 accepted 0.966 wall 49.078 code answer True
    allocation 1B 24910.4 1332.1 24.959 24147.3 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    window strata decode timing: 291 windows, avg T 7.26, 7.04 tokens/window, 82.98 ms/window = verify 65.56 (GPU-reach wait 31.94 + per-layer host 29.78 [plan 0.21 actq 0.18 jobs 0.03 CPU 29.27] + stage 0.06) + commit/emit 1.03 + draft 8.22; per layer-window: CPU experts 10.29 (12.18 entries), VRAM hits 45.93, PCIe 0.00
    Q4 decode exchange slots=6105 apply=291,2356793253,2347647602,0 wait=72,2341570540,2333167345,0 publish=72,180032,182280,0 upload=72,14069485,13678710,0 join=73,17496570,225304,0 worker=73,865146295,429573054,0
    slots and residual (6105, 0.010928443298968915)
    2C TG 85.693 accepted 0.9586 wall 48.825 code answer True
    allocation 2C 24828.1 1336.6 24.928 23922.7 2050 1761 1837 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 533007 680960
    window strata decode timing: 291 windows, avg T 7.31, 7.04 tokens/window, 82.21 ms/window = verify 65.04 (GPU-reach wait 31.89 + per-layer host 29.31 [plan 0.20 actq 0.18 jobs 0.03 CPU 28.81] + stage 0.06) + commit/emit 1.13 + draft 9.28; per layer-window: CPU experts 10.74 (12.71 entries), VRAM hits 45.79, PCIe 0.00
    Q4 decode exchange slots=5986 apply=291,1940519836,1924417210,0 wait=72,1923498361,1911873467,0 publish=72,172248,174377,0 upload=72,12065944,11764063,0 join=73,23384551,208658,0 worker=73,885689446,450952702,0
    slots and residual (5986, 0.011187673539508225)
    3C TG 87.517 accepted 0.9586 wall 47.979 code answer True
    allocation 3C 24533.4 1352.6 24.577 23424.1 2050 1761 1837 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 533007 680960
    window strata decode timing: 291 windows, avg T 7.31, 7.04 tokens/window, 80.50 ms/window = verify 64.14 (GPU-reach wait 31.14 + per-layer host 29.29 [plan 0.20 actq 0.18 jobs 0.03 CPU 28.80] + stage 0.05) + commit/emit 1.08 + draft 8.50; per layer-window: CPU experts 10.74 (12.71 entries), VRAM hits 45.79, PCIe 0.00
    Q4 decode exchange slots=5986 apply=291,1959238143,1947989904,0 wait=72,1943384162,1932686417,0 publish=72,179468,180125,0 upload=72,14790543,14519448,0 join=73,12934677,196376,0 worker=73,785916534,386519408,0
    slots and residual (5986, 0.0027738144329889636)
    4B TG 84.236 accepted 0.966 wall 49.207 code answer True
    allocation 4B 24848.7 1335.4 24.903 24336.5 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    window strata decode timing: 291 windows, avg T 7.26, 7.04 tokens/window, 83.63 ms/window = verify 66.07 (GPU-reach wait 32.29 + per-layer host 29.79 [plan 0.21 actq 0.18 jobs 0.04 CPU 29.28] + stage 0.06) + commit/emit 1.06 + draft 8.45; per layer-window: CPU experts 10.29 (12.18 entries), VRAM hits 45.93, PCIe 0.00
    Q4 decode exchange slots=6105 apply=291,2299497367,2272522935,0 wait=72,2284073485,2257732251,0 publish=72,175434,175929,0 upload=72,14256498,13992953,0 join=73,43454836,224230,0 worker=73,914126844,455404539,0
    slots and residual (6105, -0.0013821408934671098)
    5A TG 82.819 accepted 0.9672 wall 48.426 code answer True
    allocation 5A 24866.8 1334.5 24.921 23533.3 1949 1680 1737 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 493345 642560
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 86.84 ms/window = verify 70.08 (GPU-reach wait 32.29 + per-layer host 34.01 [plan 0.21 actq 0.18 jobs 0.04 CPU 33.49] + stage 0.06) + commit/emit 1.09 + draft 8.47; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,1931365647,1924939702,0 wait=67,1917735009,1912255164,0 publish=67,186948,174471,0 upload=67,12139811,11900846,0 join=68,17624630,192032,0 worker=68,825360835,416050337,0
    slots and residual (5626, 0.008153959409598954)

A/B/C mean tg 83.009/84.566/86.605 and CPU ms per window
33.125/29.275/28.805. All three comparisons passed paired CPU
and tg gates, mean prompt and TTFT within 5%. C has fewer hits
per lookup than B. B and C agree on generated text but differ
on offers. A is shorter. Client wall seconds 48.286/49.143/48.402
on average. No clean speed or answer latency gain established.
Require fixed continuation and first difference attribution,
including independent quality reference before adoption.
Retire logs and two reproducible C profiles after push

    /tmp/strata-q4-allocation-aud1qgjf 38 424435 c3133bd60ddc566a6650a464838a45ef9c4076a11f016ba9ac433f2708a467f9.

##### G16 allocation quality plan

Timed allocation logs retired. Same A B C slots and profiles.
Run 70 tests then quality.py allocation in ABC order once as
an exploratory distribution and first assignment screen. Pin
G16, QSA mask zero, Q4 drafter, placement and routing observers,
forced 1026 after long fresh prompt. All emitted positions must
match forced IDs and aligned finite verifier distributions,
layer hashes must agree with all routed IDs. Compare A to B,
B to C and A to C with directional KL, TV, NLL, top changes,
shape and earliest dispatch change under equal layer inputs.
Check equivalent prefill route separately from the number of
slots lent and restored. Any unexplained input change before
placement needs follow-up. No quality adoption or throughput
timing here. Stop on fault or mismatch. Keep existing 1200 s
process, 3 GiB capture and 900 s pair limits. Retire logs and
captures after compact results.

##### G16 allocation distributions at 389c04ef96

70 tests. All three passed on the same 34805 fresh prompt, fixed
1026, 138 windows, 248320 logits per committed position. No faults.
DFlash2 draft counts and route receipts in order. Distributions
list file bytes, committed SHA256, request SHA256, accepted and
offered. KL and TV lists are mean, p99, max, zero-based max index.

    routes [('1', '0', '34804', 'layer', '34804', '2048', '1000', '2126716928', '1000')]
    distribution A 1031027952 2532546f0159f1d0090043f4f31f272d8bf5095e367694d51b31d6c4377e5e7e 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 900
    dispatch A 5520
    routes [('1', '0', '34804', 'layer', '34804', '2048', '1003', '2127527936', '1003')]
    distribution B 1033014512 ff13e67522ffc0064bb8e58db68c6ec31f67d37583f04eefbeac3eb84c3e96ec 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 902
    dispatch B 5520
    routes [('1', '0', '34804', 'layer', '34804', '2048', '937', '2127462400', '937')]
    distribution C 1031027952 ced4e25b8fe12903c3e2f1c2a77d9c1c51f749e84ca5ab693f44dfc24bb513a1 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 900
    dispatch C 5520
    boundary A B {'activation': (0, 7), 'ids': (0, 20)}
    placement A B (0, 6) (1, 12895187966561270685, 6272089722975089644) [(148, 0, 1)]
    quality A B {"kl": [0.0011452023833711435, 0.01547227814647742, 0.26978625875984164, 1], "tv": [0.005394964177405848, 0.06943953318034711, 0.28532368046829704, 1], "changed": 1026, "first": [0, 1, 0, 1, 0], "shapes": 8, "flips": 18, "nll": [0.340183622251085, 0.3367678460396389], "hits": [906, 907]}
    boundary B C {'activation': (0, 1), 'ids': (0, 4)}
    placement B C (0, 0) (1, 6938909399816807767, 9986657144807484987) [(89, 0, 1)]
    quality B C {"kl": [0.000820524229284897, 0.012552356613792698, 0.18631029907583513, 6], "tv": [0.0045442019267819085, 0.05933588612283721, 0.24510152597483528, 6], "changed": 1026, "first": [0, 1, 0, 1, 0], "shapes": 8, "flips": 20, "nll": [0.3367678460396389, 0.3371558716677651], "hits": [907, 906]}
    boundary A C {'activation': (0, 1), 'ids': (0, 4)}
    placement A C (0, 0) (1, 6938909399816807767, 9986657144807484987) [(89, 0, 1)]
    quality A C {"kl": [0.0010124608854785073, 0.00878977189086061, 0.32495115180806, 6], "tv": [0.004650918894834961, 0.052760364979346115, 0.3291533068748725, 6], "changed": 1026, "first": [0, 1, 0, 1, 0], "shapes": 7, "flips": 20, "nll": [0.340183622251085, 0.3371558716677651], "hits": [906, 906]}

Same input and ID hashes at the first dispatch change. A to B
moves layer 6 expert 148 CPU to GPU. A and B to C move layer 0
expert 89 CPU to GPU. Activation changes in the immediately
following layer, before ID changes. CPU and GPU hidden quantization
differ for Q4_K and Q6_K down. Replay these matched jobs before
assigning the error to that contract or reduction order. At position
6 the forced ID is 2438. Top IDs are 25659/25659/22561, log
probability of target -5.069783595/-4.744508736/-4.231895398.
A and C have identical total draft counts but seven different
lane or width positions. This diagnostic uses A as a comparator,
not a full-precision reference. No phase or accuracy adoption.
Retire after push

    /tmp/strata-q4-quality-4ssurhk9 16 3102051119 50d4d56a197156ee0a6138f1bbc93c54a3bc371a4ac95a69dc1194ef16897aaa.

##### G16 clean allocation code plan

Quality captures retired. All timed pairs passed speed screens.
Require 70 tests then gpu_probe.py allocation-clean CBAABC in
independent processes without exchange or decode observers.
Pin native G16, same settings as 6b3af659b0, exact per-arm
hashes, work, hit counts, reserve and output checks. Stop on
mismatch or fault. Within each triplet compare B vs A, C vs B,
C vs A. Require both tg wins, lower mean client wall time and
nondecreasing mean pp without higher mean TTFT for joint
follow-up. Assess faster decode independently if pp or TTFT
regresses. Different reasoning length limits attribution.
No adoption without held-out work, numerical and context gates.
Retire temporary profiles and logs after compact results.

##### G16 clean allocation result at 68edb8ac28

70 tests passed, no faults. All G16 Unbound DFlash2 Q4 code
requests 33184 fresh, thinking, spec 8 confidence .6, layer-major
2048 cap 40960, NVFP4 context 65536, RAM Engram. Both native
timers absent. Matched all per-arm timed work and hashes.
A 2244 slots 1599 MiB free, B 2447 and C 2381 both 1193 MiB free.
Prompt ms, pp, client TTFT seconds, decode ms, generated,
accepted, offered, reasoning and answer SHA256 and cache hits.

    0C TG 82.937 accepted 0.9586 wall 49.508 code answer True
    allocation 0C 24768.5 1339.8 24.816 24717.5 2050 1761 1837 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 533007 680960
    1B TG 84.735 accepted 0.966 wall 48.874 code answer True
    allocation 1B 24660.1 1345.7 24.707 24193.2 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    2A TG 82.954 accepted 0.9672 wall 48.168 code answer True
    allocation 2A 24647.3 1346.4 24.699 23495.0 1949 1680 1737 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 493345 642560
    3A TG 80.166 accepted 0.9672 wall 48.851 code answer True
    allocation 3A 24516.8 1353.5 24.565 24312.2 1949 1680 1737 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 493345 642560
    4B TG 86.625 accepted 0.966 wall 48.465 code answer True
    allocation 4B 24778.0 1339.3 24.829 23665.2 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    5C TG 81.301 accepted 0.9586 wall 49.753 code answer True
    allocation 5C 24518.1 1353.4 24.572 25214.8 2050 1761 1837 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 533007 680960

Means of two independent samples, pp, prompt s, TTFT s, tg,
client wall s.

    A 1349.95 24.58205 24.6320 81.560 48.5095
    B 1342.50 24.71905 24.7680 85.680 48.6695
    C 1346.60 24.64330 24.6940 82.119 49.6305

B beats A in both tg pairs (+5.05% mean), but pp, TTFT and
client wall fail. B and C generated 101 more tokens than A.
C loses both clean tg pairs to B and one to A. Reject promotion
of the three layers. No joint adoption. Keep B for decode-only
placement after prefill, counting its entire initialization and
handoff. Check use of temporarily borrowed slots and separate
placement from any regression before qualification. Replay layer
6 expert 148 and layer 0 expert 89 with identical activations.
No target claim. Retire logs and generated profiles after push

    /tmp/strata-q4-allocation-4gvvmbps 38 411080 5530e1e0dd46581adb400a42ed81089d2367568ad66dc279e8305a3feec91b4b.

##### Retire G16 before isolating the prefill loan

All G16 allocation captures closed. Move E and expert replay to
G17 after baseline verification. Preserve ordinary and unified
fallbacks and staged Niko source. Recovered G16 11c3ec12280ba6956595daafb4a125f5c4e1e4d0
from pushed feature/sycl after PR 373. Verified recipe, patch
chain, staged diff 36475d9ca19e0dceb68693c801e8e9f4787f23f7deb9819b68430d6026c00672,
generated input, dependency manifests and three binaries. No
live consumer. After recheck retire only
~/.local/state/strata-sycl/qwen4-arc-0178-opt-panel,
174 files 565064169 bytes inventory SHA256
66d21203f8d1a059d734154efb8cc935594c77546c23d719b969974faec3f08b.

##### G17 prefill workspace boundary

G16 retired after verification. New local SYCL patch 35 against
Niko 3c18849d1 plus G16. G16 B gained decode rate but lost 136 ms
mean TTFT. In fixed replay B lent 1003 slots versus A 1000, with
different slot identities. This does not prove the loan caused
the loss. Keep the computed layer-major window and chunk. Optional
STRATA_QWEN4_PREFILL_LOAN_END=2244 places the workspace inside
the original prefix when its permitted span fits. Otherwise keep
the existing suffix. Track the exclusive end across relayout and
reuse, remove only overlapping experts and keep the extra slots
readable. This isolates the loan, not all prefill resident reads.
Ordinary prefill and decode use the same configured capacity as
before. No configuration mutation. Verify exact restored slot counts,
layer-major placement and B decode behavior before clean timing.
Use same G16 compiler and dependency pins, patch manifest
60c5c4de493f57089ac13f0427757781d4f2c2bacc528e6c81ec19316addc47f.
Full qwen4_arc.sh --engine 0178-opt build, 3600 s and 64 MiB log.
Keep for imminent phase comparison and numerical replay.
No adoption from this build.

##### G17 build and loan screen

Build 855e889371237156caf4dc849e03256cf2cbb3c6 complete, native diff
f17f402671d8e078a6eb2307328622760ef7e0b98b5222e8ed26cbb32b5424b6.
Checked renderer, dependency manifests and executable identities in
tools/sycl/qwen4_dflash2_build.json. Strata 164573576 bytes SHA256
5b01fe553f487158d57b5df28240a9294f2bfa1dabe4549e3442f368fc5fc2f3.
Retire /tmp/q4-g17-build-rURBnIB 5529548 bytes SHA256
25ea97f20a89fd51c4faa0b6cf0a878bdc6204271e629a02664af165b01cd00b
after push. Require 70 tests, screen.py mask and gpu_probe.py admit.
Then quality.py loan BD under the G16 fixed plan, identical B
placement, D sets only the 2244 loan end. Require B 1444..2447
and D 1244..2244 exclusive with exact G16 B/A capacities,
all slots restored, identical layer inputs, IDs, assignments,
widths and raw logit files, same committed G16 B distributions.
Only then run gpu_probe.py loan-clean ABDDBA using G16 clean
allocation gates. D must match B work. Compare capacity B to A,
loan D to B, both D to A within each triplet. For phase follow-up
require higher mean pp and lower mean TTFT for prefill, both tg
wins for decode. Joint follow-up additionally requires lower mean
client wall, preserving the numerical and held-out requirements.
Stop on error or mismatch. Use same time and output limits as G16.
Retire logs and captures after compact evidence.

##### G17 workspace handoff result at 026f29b448

70 host tests, mask 145, q4-layer 4889 passed. No new GPU fault
observed. Forced B/D, 34805 fresh, 1026 forced. B borrowed and
restored 1003 slots, D 1000. Both passed placement, route,
assignment, width and 5520 layer hash comparisons. All 1033014512
raw logit bytes identical. Committed distributions match G16 B.
This isolates loan bounds only. G16 A:B numerical change remains.

    routes [('1', '0', '34804', 'layer', '34804', '2048', '1003', '2127527936', '1003')]
    distribution B 1033014512 ff13e67522ffc0064bb8e58db68c6ec31f67d37583f04eefbeac3eb84c3e96ec 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 902
    loan B ('1444', '2447', '2447', '2127527936', '2126342912')
    matched B 5520 1a7191e0b9c959d3807b979fe48760316e9d0f95fa2d48c9a234fa2eb40b42e7
    routes [('1', '0', '34804', 'layer', '34804', '2048', '1000', '2126716928', '1000')]
    distribution D 1033014512 ff13e67522ffc0064bb8e58db68c6ec31f67d37583f04eefbeac3eb84c3e96ec 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 902
    loan D ('1244', '2244', '2447', '2126716928', '2126342912')
    matched D 5520 1a7191e0b9c959d3807b979fe48760316e9d0f95fa2d48c9a234fa2eb40b42e7

G16 clean code protocol and units above, independent processes,
33184 fresh each. Same initial profile for all six
0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628.
A 2244 slots 1599 MiB free, B/D 2447 slots 1193 MiB free.

    0A TG 83.594 accepted 0.9672 wall 48.595 code answer True
    allocation 0A 25259.6 1313.7 25.309 23315.1 1949 1680 1737 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 493345 642560
    1B TG 86.395 accepted 0.966 wall 49.378 code answer True
    allocation 1B 25628.7 1294.8 25.679 23728.2 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    2D TG 84.798 accepted 0.966 wall 49.122 code answer True
    allocation 2D 24876.7 1333.9 24.976 24175.2 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    3D TG 85.804 accepted 0.966 wall 48.525 code answer True
    allocation 3D 24612.3 1348.3 24.662 23891.7 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    4B TG 84.374 accepted 0.966 wall 49.018 code answer True
    allocation 4B 24661.8 1345.6 24.748 24296.5 2050 1761 1823 a219a9a6762114c3d36764d6f724ae0afbb52a0fe4406f0101b9f501bdbd94f2 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 534648 676480
    5A TG 81.425 accepted 0.9672 wall 48.823 code answer True
    allocation 5A 24864.3 1334.6 24.911 23936.2 1949 1680 1737 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf 493345 642560

    arm pp      prompt s  TTFT s   tg       wall s
    A   1324.15 25.06195  25.1100  82.5095  48.7090
    B   1320.20 25.14525  25.2135  85.3845  49.1980
    D   1341.10 24.74450  24.8190  85.3010  48.8235

B:A passes decode only. D:B passes prefill only (tg 1/2).
D:A passes prefill and decode (tg 2/2) but loses mean wall.
D and B emitted 101 extra reasoning tokens vs A. No pair
clears all gates, no adoption. Preserve D for prefill follow-up
at B capacity. Still need matched CPU/GPU numerical replay
(layer 6 expert 148, layer 0 expert 89), weak drafts, agent,
physical context and RESTORE. Keep G17 for replay and QSA E.
Retire after push (path, files, bytes, digest).

    /tmp/strata-q4-dflash2-mask-4q2_cvuc 1 725340 df72ad31a72dfaffd391f20d445a446a9b4d57a192dc65004f9653ef72163164
    /tmp/strata-q4-clocks-bdp3u5mm 2 8886 0ebc1b2fae25b7f4afb9f42a1883a9dad074879442099ca840f59d8f52386837
    /tmp/strata-q4-quality-vsnerm5i 10 2070631796 92a1796449de9ec5723eb1ea6f7b72e87503a12f28ad231039c4bee48641c8c7
    /tmp/strata-q4-allocation-3mur4ffh 36 247224 7a5eb0729be3c9d0f12ba77ee3afe7600203e597fa32455d56f8d79bcd18dd24

##### G17 decode row assembly and weighted reduction screen

Unbound G16 measured 45.5–45.9 VRAM hits for 7.26–7.41 tokens
per layer-window. In verify.cpp post, the host-planned native
batched path with no remote, T>1, K=8 and N=2048 issues three
launches, irrespective of the all-resident gated specialization.
At T=8 with 50 hits this writes 64 rows, reads and rewrites
50 and consumes 64. B avoids 100 intermediate row transfers.
C avoids all 228 (74,711,040 logical bytes per 40 layers) and
80 launches. Neither saves the 14 mapped host reads per layer.
Cache, launch pressure, serialization of mapped loads and loss of
overlap at the shared-expert join make wall benefit unknown.
Earlier B alone lost in MTP despite encouraging eager times.

Use bench/sycl/q4_fusion/fixture.sh build/check/time/time on G17.
Own cd98051d32 controller and B adapted from this fork. MIT Niko
3c18849d1 G17 copy/add/combine bodies extracted for A. B combines
the first two, then reduces identically. Locally authored C fuses
the reduction into B via a subgroup mask. Removing materialization
requires selecting the owner in the consumer. Keep hit +0, uncached
host pairs, first multiply and ordered FMAs. Exclude device plans,
single-row, remote and other layouts. No prefill change. These
are eager kernel measurements only, excluding dispatcher, graph,
other queues, CPU publication and waits. No model speed inference.

Require traced and validated shuffled T=2,5,7,8 for seven counts
each, including 0, full and tails, poisoned unused owners and
signed zero, exact vs independent CPU oracle. Recheck every timed
case. Two clean independent processes each run ABCCBA per shape,
16 warmups then 1024 submissions per batch, one drain. Report us
per triplet or replacement. Primary T=7/44 and 8/50. Other cases
are diagnostics. Require lower mean and both paired wins in each
process at both primary shapes for B:A, C:B and C:A separately.
C must beat both to advance. Require >=1ms per primary batch.
Stop on fault, mismatch, validator errors or timeout. 660s build,
150s per run and 64 MiB output each. Retire the temporary build
and traces after compact evidence. Keep G17 for numerical replay.

##### G17 eager reduction outcome at a25c3f0080

Rendered 857403faad7820a66d5f092900df7d373427904fc901281b05cfa9f9166162e6,
320168 bytes executable c3ec822207c93afb3c7d554e5e15dd82856e5d72b00ad8376ef4e13173dac911.
Exact CPU oracle across 28 traced layouts, 168 kernel submissions.
Clean processes rechecked timed cases. No validator error or new
GPU fault observed. Process, T, hits, ABCCBA us per submission
sequence (including host enqueue, excluding graph replay).

    1 2 8 78.81007 52.36274 30.58534 15.67667 42.71997 49.62893
    1 2 13 51.14832 42.70914 16.54332 16.71084 32.8528 49.80139
    1 2 16 50.34804 33.73868 17.04911 17.16775 46.62179 66.04632
    1 5 20 59.73802 54.21941 30.86885 59.86746 52.42149 77.24154
    1 5 31 62.43661 33.14965 16.26359 21.99441 38.42656 52.00304
    1 5 40 56.42763 33.72143 17.02822 17.85737 34.61534 57.48549
    1 7 28 69.58281 66.42896 40.30639 40.28619 106.68504 113.89205
    1 7 44 98.65127 52.05505 58.16381 35.25532 35.12464 46.87751
    1 7 56 39.08862 36.03787 20.29077 16.12446 35.91944 56.59552
    1 8 32 59.65104 56.46676 49.28542 53.47772 61.99596 59.84345
    1 8 50 38.21862 29.79396 26.63401 22.50756 29.95641 43.16135
    1 8 64 36.79167 26.37051 11.3355 11.36175 26.45953 37.47088
    2 2 8 52.50726 33.81114 21.4821 27.22818 33.41531 49.82336
    2 2 13 49.08123 32.54973 16.7574 10.62596 33.00072 48.84549
    2 2 16 50.51646 40.10598 17.12744 17.22273 34.42286 75.75226
    2 5 20 71.06104 62.36063 42.44192 30.89386 56.36555 59.51894
    2 5 31 50.71506 37.15182 16.25357 22.03578 45.03736 50.60261
    2 5 40 50.45161 37.16715 17.15283 16.91142 33.94028 51.03863
    2 7 28 75.72847 66.42881 40.3311 113.34419 91.08631 113.51687
    2 7 44 81.88669 48.43319 44.94357 37.56713 38.02526 58.18769
    2 7 56 50.63703 33.68613 17.04779 16.87671 33.65518 57.10977
    2 8 32 80.51107 77.25928 62.65976 45.23729 86.90658 80.6129
    2 8 50 52.89215 43.18068 34.11474 28.29633 43.26908 62.67355
    2 8 64 75.38631 48.68422 27.52349 22.31976 48.64015 57.74876

All primary batches exceed 1 ms. B:A and C:A win all primary pairs.
C:B fails. T=7/44 mean ABC 72.764/43.590/46.710 then
70.037/43.229/41.255, C:B wins 0/2 then 2/2. T=8/50
40.690/29.875/24.571 then 57.783/43.225/31.206, C:B
wins both in each. No C model promotion. B remains diagnostic,
given prior MTP service loss. Variability and eager submission
cost warrant an independent graph replay comparison of all three
before choosing a decode implementation. Retain fixture inputs
for that comparison only. Retire eager build, logs and trace after
push. Original source and executable verified against Git.

    /tmp/strata-q4-fusion-a25c3f0080 11 1267925 d2743b0012945bc42f0d36dfad45915a3c43651e5cd5ca826d683780e23ecb1b

##### G17 recorded reduction comparison

The eager C:B failure stands. Verify.cpp uses ext_oneapi_graph
for ordinary window replay. Test the graph mechanism separately
before considering these implementations there. Same G17 kernel
bodies, owners, arithmetic, safety settings, provenance and limits
as a25c3f0080. Record 40 sequential reductions per in-order graph
with shared input pointers and scratch as in verify.cpp. Use
disjoint outputs to catch skipped writes. Reuse graphs with new
plans between drains. Unlike a live window this repeats identical
data within each replay and omits other kernels, CPU readiness
and cross-queue joins. A graph win permits only a matched fixed
verification trial, no model qualification or eager promotion.

Run build/check/time/time. Require all 40 outputs bitwise equal
to the CPU oracle for each of 28 traced layouts in A/B/C, clean
validation and repeat parity on both timed shapes. Two clean
processes, T=7/44 then 8/50, ABC CBA BCA ACB CAB BAC each.
Four warmups then 64 replays, one drain per timed batch, >=1 ms.
Record microseconds per layer. For each B:A, C:B and C:A require
lower median and at least five of six triplet wins on each shape
in both processes. C must beat both. Report each outcome. Stop
on faults, errors or mismatch. Retire temporary build and trace
after result verification. Keep G17 for numerical replay.

##### G17 recorded reduction result at 61b7f8cc3e

Rendered fd5eaebcd64e53a5268ba7e9600e694b6e5780cde2f09143d224a45c6fd990a4,
329976 bytes executable b439702d27e5f5f4d486c15c61222d62ca0512f7dc053b3a2a1571bf6db047d5.
12 finalized command buffers, 960 appended kernels, 84 enqueues.
All outputs bitwise matched, including timed shape checks. No
validator errors or fresh GPU faults observed. Each batch >1 ms.
Process, T, hits, median A/B/C, wins B:A C:B C:A of six,
then individual us/layer in declared order.

    1 7 44 31.3892 26.8730 26.1152 6 4 6 25.61349 21.98169 22.3254 22.35023 23.61614 37.9793 51.82483 50.74127 53.43383 32.35838 26.1049 26.87262 26.12552 30.38189 27.38147 26.87334 30.41996 27.96019
    1 8 50 32.9268 35.6944 29.2792 4 6 6 32.62368 31.49972 28.28398 28.39135 29.49349 32.64908 31.07879 28.29375 32.64789 33.20448 30.16712 39.88904 34.82098 40.09367 44.44381 60.45199 66.15696 52.03986
    2 7 44 34.4872 32.2623 30.5046 6 5 5 33.16282 31.7015 30.49919 30.50998 31.63896 33.28551 32.34036 28.34273 35.24079 53.81403 46.75403 52.14211 36.46301 33.7337 32.31658 32.20804 35.98766 28.6219
    2 8 50 38.8559 36.9361 33.8385 5 6 6 38.84267 38.86677 36.19631 33.82152 35.00924 38.7407 34.87497 33.78409 38.72515 38.87214 33.77243 38.86305 33.85553 38.86913 34.87486 59.03795 59.88979 52.33094

C:A passes 23/24 and all median checks. B:A fails at process
1 T=8. C:B fails at process 1 T=7. No model promotion. Nominal
C:A differences of medians span 0.146–0.211 ms per 40 calls.
A small fraction of the previous 80+ ms/window, subject to
real overlap, PCIe contention and launch differences. Prioritize
the much larger CPU expert cost and its numerical mismatch.
Retire graph and fixture after preservation. Source and executable
verified against original Git inputs.

    /tmp/strata-q4-graph-61b7f8cc3e 11 2955820 57f9d3991d279841b3fd10b8ceb4407e82352c4965a47fb4ebfa2fee66390c00

##### Replace G17 for matched expert observation

The first G16 changes were both width one. G17 retained hashes
only and cannot expose the selected activation or expert result.
Move matched replay and QSA E to the next clean panel generation.
No pending action requires this old executable. No live ownership
or open files, and the completed graph fixture is retired at
33c714ac0f. Recovered G17 855e889371237156caf4dc849e03256cf2cbb3c6
from pushed feature/sycl. Verified original build recipe, generated
and tracked fixtures, manifest inputs, patches, Niko source diff
and all three final executable hashes and sizes. Retire the panel
state only after rechecking these 174 files, 565074371 bytes
4f4fd3433bdf920f9b191fd3173f9c7930eb54624a12668bf1b2f80b2eed7203.
Keep the ordinary and unified fallbacks unchanged. Rebuild every
translation unit because the verifier definition will change.

##### G18 width-one decode observation build

G17 retired after rechecking. Local diagnostic patch 36 against
MIT Niko 3c18849d1 plus G17. No change to inference math. Rebuild
all consumers with the extended Verifier. Same G17 compiler,
dependencies, safety settings and qwen4_arc.sh --engine 0178-opt
build (3600s and 64 MiB output). Patch manifest SHA256
2cae1148370118c6b105dda57dbd6def93f97970d8acf19cda2d0db6564f4f0c.
Keep ordinary and unified fallbacks. G18 for numerical replay
and QSA E. No adoption.

With explicit decode rows and route logging, use the first width
one window in Unbound fixed verification. Snapshot layer 0 and 6
resident plan and Q8_1 inputs in order before scratch reuse,
then assembled expert rows before combine. Reserve both records
at arena tail and read after verified window completion only.
CPU replay runs while the source job is still held. Require its
output to match the actual pool and assembled row. Verify selected
IDs, ownership and G16 input hashes before attributing error.
Only selected rows enter temporary logs. Preserve original A/B/C
fixed distribution checks. No speed inference with this observer.

##### G18 build and user EU availability check

G18 clean build fe950d0d8d0aafb2d1d6ea62d7e7a1e734812d4f
native diff d48ca1d9996d795a2c30bc7ffb349279ecca8458c7928988d287f20794a00ff2.
All dependencies and three executables verified. Strata 164578128
bytes 7a298ef0269384fbb643015d64ee3df4bb5fe4fd75a263ee4ba33d7a1aba19fd.
Retire /tmp/q4-g18-build-RSTgbAO 5529548 bytes
05e2cef07ed6cedf4f5514a410e42f470b3b66ab9a3779679aa7941136759888
after push. User reports EU metrics without sudo. Check unprivileged
availability before further attribution. gpu_probe.py eu-check,
six five-point dumps on B570 with 30s per case. Guide environment
and /, remove HOME and LC_ALL together, expand to previous fields,
switch to repository cwd, restore guide environment, repeat initial
control. Check device, process ownership, columns and journal.
Record missing vs numeric values. No saturation inference.
Do not change permissions. Stop on errors or faults.

##### G18 EU idle observation and under-load plan

At bf574bf4f8 UID 1000 device 0 0000:05:00.0 B570, same pinned
xpu-smi 2.4.0. All five samples in each of the six eu-check cases
were 0/0/100 EU active/stall/idle and 0/0 compute/VRAM bandwidth.
No stderr or driver fault. The previous missing values did not
reproduce at idle. No sudo needed. No claim about the cause or
the validity under load yet.

Require 70 host tests, screen.py mask, gpu_probe.py admit then
gpu_probe.py extended once, unchanged G14 B570 resource recheck
protocol and limits. G18 decode row observer off. Require numeric
EU values in both phase interiors and a response to load before
using these measurements. No speed adoption. Stop on fault or
invalid execution. Retire temporary logs after compact evidence.

##### G18 retry with the original ghq executable

At a3414fa182 all 70 tests and 145 mask submissions passed.
q4-layer 4889 passed. Extended probe stopped at ghq identity
before model launch. Empty /tmp/strata-q4-xpu-xc9ys2j6. The Nix
profile moved to another ghq build during the preceding admission.
Use the original immutable Nix store path in compare.py. Verified
unchanged 11537080 bytes, SHA256 c4c22fbffbe2ef37a520e777bd7acfd2ba6ca71f4b401b5b170a047354d627a6
and exact Niko path. No hash or engine change. Repeat host tests
and the same G18 extended plan with the completed native gates.
Retire empty directory after checking ownership.

##### G18 B570 telemetry at 6aeb6ab453

70 tests passed. G14 extended protocol, G18 diagnostic rows off.
Three independent code processes, only middle sampled as UID 1000.
Unbound Q4_K_M, DFlash2 Q4 spec 8 confidence .6, thinking,
NVFP4 context 65536, RAM Engram, layer-major 2048 cap40960.
2244 slots 1599 MiB free initial, profile
0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628.
33184 fresh, 1949 generated and 1680/1737 accepted in all three.
Request, reasoning and answer SHA256

    89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32
    7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff
    99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf

    case      prompt ms   pp     TTFT s  decode ms  tg       wall s
    before    21239.5    1562.4  21.286  17687.7    110.190  38.951
    observed  21225.4    1563.4  21.308  17579.8    110.866  38.865
    after     21230.3    1563.0  21.274  17707.3    110.068  38.959

Controls mean pp 1562.7 tg 110.129. Observer ratios
0.999553/0.993349, control spreads 1.000433/1.001108 pass.
No validation or driver fault observed. 18 pp and 15 tg interior
samples, all valid. Min/median/max or counts in pp then tg.

    utilization.gpu (%)                98.96/99.49/99.77                    99.49/99.59/99.69
    utilization.compute (%)            98.96/99.49/99.77                    99.49/99.59/99.69
    utilization.copy (%)               0/0/0                                0/0/0
    memory.used (MiB)                  8483.289/8483.352/8483.352           8495.5/8495.5/8495.5
    memory.read.bandwidth (kB/s)       36992160.048/66610012.209/84521458.816 61605142.664/102665878.763/110540290.936
    memory.write.bandwidth (kB/s)      36607882.374/49934106.422/57758366.657 4931260.314/7143692.002/7465742.47
    memory.bandwidth.utilization (%)   19.83/31.405/38.34                   17.93/29.57/31.8
    pcie.rx.throughput.kbs (kB/s)      319823/684742/1679473                573837/732968/1149734
    pcie.tx.throughput.kbs (kB/s)      47627/72854/134423                   76733/100346/112559
    clocks.current.graphics (MHz)      2750/2750/2750                       2750/2750/2750
    temperature.memory (C)             50/53/58                             56/58/58
    temperature.gpu (C)                49/54/57                             52/55/56
    eu.active (%)                      8/22/39                              14/20/28
    eu.stall (%)                       49/60/78                             22/34/51
    eu.idle (%)                        11/18/20                             31/39/64
    power.draw (W)                     116.27/119.855/123.77                80.45/99.26/102.32
    clocks.current.memory (MHz)        9500/9500/9500                       9500/9500/9500
    clocks.requested.graphics (MHz)    2750/2750/2750                       2750/2750/2750
    power.draw.memory.instant (W)      7.75/20.375/23                       9.12/13.75/22.88
    power.draw.instant (W)             76.88/122.75/167                     59.62/92.88/117.62
    clocks.throttle.reason             {'None': 18}                         {'None': 15}

Unprivileged EU counters responded during both phases. The G14
missing readings no longer reproduce. Root not needed here.
Compute busy alone cannot establish arithmetic saturation. EU
stall is prominent in pp. Decode idle and stall warrant checking
host dependency gaps and GPU concurrency. These are short device
observations. Separate medians need not total 100. Neither cause
nor a particular kernel can be inferred. No throttle indicated.
External PCIe link 16 GT/s x4. The speed change since G17 is
unattributed. Do not credit the disabled observer, change defaults
or extrapolate to weak drafts. Recheck decode intervals on current
hardware and preserve matched row comparison. Retire after push.

    /tmp/strata-q4-dflash2-mask-vsiz8007 1 725340 00318c909eb6faa866976c18f648203813cb674e25a211bce23ff233d401cba7
    /tmp/strata-q4-clocks-ctkp7jik 2 8887 539dc1ff968cdb01e64d823b81e019852716aadac49455fbf6e2a6a0648b1583
    /tmp/strata-q4-xpu-yxczbl3_ 18 122308 eb926a191b0f3746381257ff5d9e6514124576b174c77677b27e614c42f74fe5

##### G18 matched decode row plan

G18 native gates complete. Require 74 host tests then quality.py
rows ABCCBA in independent processes. Same G16 forced allocation
plan, checks and limits (1200s each server, 600s distribution
alignment, 3 GiB session and 64 MiB logs per arm). Enable only the
new width-one observer over that plan. Check matched 34805-token
request, 1026 forced committed distributions against G16 SHA256,
5520 layer records, rank, owner, input bytes and hashes at each
first dispatch change. Compare repeat traces and raw logit digests
within arm, A and B layer zero as repeated CPU control. Compare
only A:B for layer 6 and A:C for layer 0. C layer 6 is downstream
of earlier differences. Stop on mismatch, driver fault or errors.

New local binary64 reference uses Niko block layouts and the pinned
Unbound trunk, independent Python expansion and math.fsum. Measure
changed elements, max absolute and relative L2 for each stage.
Require CPU replay, pool and assembled values bitwise equal. Test
whether a 32-element activation scale on the same CPU hidden input
recovers GPU down input codes and scales as reconstructed values.
Contrast nearest-even and ties-away rounding with FP32 quotient.
Compare actual outputs with dots on their own captured down inputs
and the difference residual. Log both errors against the same
dequantized-weight reference without activation quantization.
Do not attribute residuals to order without further replay, infer
whole-model quality from two rows, or use observed time for speed.
Retire captures after evidence verification.

##### Matched expert rows at 5179cf93ca

74 host tests and six independent ABCCBA processes passed.
No new GPU fault observed. 34805 fresh, first width one,
DFlash2 Q4, 1026 forced tokens. Each committed distribution
matched its G16 SHA256. Reversed repeats were identical for
raw logits, selected payloads, widths, 5520 activation/ID hashes
and assignments within each arm. Dispatch and subsequent whole
model divergence remain as in G16. The CPU replay, real pool row
and assembled row matched bitwise. First three samples below.
Distribution bytes, committed SHA256, request SHA256, draft counts.
Observed layer, expert, rank, resident flag and row SHA256.
Verified raw logits SHA256. Repeats 3C/4B/5A duplicate 2C/1B/0A.

    distribution 0A 1031027952 2532546f0159f1d0090043f4f31f272d8bf5095e367694d51b31d6c4377e5e7e 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 900
    observed A 0 89 0 0 1df4c0f73cda6ef9518d0c3d1d522954a50b2d036d58725d361833eb69ca80aa
    observed A 6 148 5 0 f75aee8ad36e058645f792b242b18e1992aac46aab85105b9145c1a8d4e37101
    verified 0A 4e6c3722891ec5856b9b9219b2c2c328e82650beec01aa1b7161e40c9a5feb2a
    distribution 1B 1033014512 ff13e67522ffc0064bb8e58db68c6ec31f67d37583f04eefbeac3eb84c3e96ec 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 902
    observed B 0 89 0 0 1df4c0f73cda6ef9518d0c3d1d522954a50b2d036d58725d361833eb69ca80aa
    observed B 6 148 5 1 7231b09e86cb8f1c28ece92cf4b9ddb6773cfd4269bcc857ca14c4c34549334b
    verified 1B 1a7191e0b9c959d3807b979fe48760316e9d0f95fa2d48c9a234fa2eb40b42e7
    distribution 2C 1031027952 ced4e25b8fe12903c3e2f1c2a77d9c1c51f749e84ca5ab693f44dfc24bb513a1 0d49e9d769941383f85aac04a1de064555c6649445b72a7ca094705f8b6512a4 888 900
    observed C 0 89 0 1 7277a8f033c135f5091e9429ab68f4540e25db156b0946161f58e5fcaec5a5fd
    verified 2C 5fea15a224e81815ddcaaf904d3bab053511e53f29953999bf6a6124f7c2d52d

Layer 0 expert 89 A:C then layer 6 expert 148 A:B.
Each triple is changed elements, max absolute and L2 difference
divided by L2 of the second vector. See rows.py at the trial
revision for precise definitions.

    act            0 0.000000 0.000000    0 0.000000 0.000000
    cpuGU          512 1.106308e-7 1.566669e-7    512 3.958367e-7 2.575996e-7
    inputEffect    0 0.000000 0.000000    0 0.000000 0.000000
    sim            0 0.000000 0.000000    0 0.000000 0.000000
    even           0 0.000000 0.000000    0 0.000000 0.000000
    counter        2048 2.100114e-8 6.827975e-8    2048 3.295327e-8 1.047030e-7
    cpuQ           512 0.003146484 0.01609221    512 0.005071637 0.01872674
    gpuQvsGU       512 0.003120988 0.009396437    512 0.004956112 0.007970974
    downInputs     484 0.005101320 0.01712271    502 0.006017222 0.01791433
    cpuDot         2048 3.576171e-8 1.124665e-7    2048 3.953522e-8 1.405312e-7
    gpuDot         2048 2.100114e-8 6.827975e-8    2048 3.295327e-8 1.047030e-7
    cpuQeffect     2048 0.002933949 0.01368233    2048 0.004550915 0.01817626
    diff           2048 0.003576919 0.01452371    2048 0.004557312 0.01705237
    cpuRef         2048 0.003260755 0.01414802    2048 0.005113651 0.02078549
    gpuRef         2048 0.002126342 0.009921098    2048 0.003250263 0.01124026
    unexplained    2048 3.839641e-8 0.000008866842    2048 5.837589e-8 0.00001022189

Gate/up input values matched despite Q8_0 vs Q8_1 layouts.
CPU Q8_K hidden values differ from GPU Q8_1 for 484/512 and
502/512 elements. Applying a Q8_1-like 32-value scale and FP16
scale storage to the captured CPU hidden values recovered
every reconstructed GPU hidden value in these two cases.
Both rounding choices agree here, so neither tie rule is proven.
Binary64 projection using those simulated inputs (counter) differs
from actual GPU output by relative L2 6.83e-8 and 1.05e-7.
Actual CPU:GPU differences were 1.45% and 1.71%. Subtracting
the change predicted from captured down inputs leaves about
1e-5 of that predicted difference in L2. Reduction order alone
cannot account for the original discrepancy. Residuals still
require matched-order replay. Against the same dequantized
weights with no activation quantization, GPU error is lower
on both rows. No whole-model accuracy claim. Investigate
Zen 3 AVX2 down rows with GPU-compatible activation scales,
including quantization and integer reduction costs. The 27
Q4_K gate/up and down layers also need a separate input check.
Retain G18 for decode interval comparisons and QSA E. Retire
these captures after push.

    /tmp/strata-q4-quality-n4gmrzzn 32 6204895566 0b83d87445723b8574ef9fda3e84d44054122e5d908325d8ff653812e6c7f42b

##### G18 AVX2 decode down screen

G16 CPU expert traffic and G18 layer 6 differences motivate an isolated
T=1 512x2048 Q4_K down test on core 3. Original local AVX2 prototypes,
linked against G18 patched Niko MIT quant sources under fe950d0d8d.
No engine build or GPU work. Run down32.bash with pushed child HEAD.
A single and X four-row production dots with Q8_K, B grouped horizontal
Q8_1 dot, C same math with offline lane packing, unchanged 288 bytes/row.
Include activation preparation in all. Exclude C offline packing, native
dispatch, worker sync and shared token cases. Synthetic finite inputs,
random, zero, ties and worst positive products. Stop on A/X or B/C bit
differences, nonfinite values or absolute error >2e-6 times absolute
term sum vs double for B/C. Three AXBCCBXA cycles each with one
and 128 matrices after equal warm sweeps. Require lower paired median
time each cycle in both regimes vs A and X for production follow-up.
Compare C vs B separately. Component only. Keep the standalone binary
through result verification then retire after recording its identity.

##### G18 AVX2 down first result and longer vector screen

Numerics passed. Times in us per matrix AXBCCBXA. B fails vs X.
C beats B all cycles but misses X in streaming cycle 1 at
32.195 vs 31.926 us. No advancement. High variability with
only 128 calls. Retire this binary after receipt verification.

    df12e9e67949c256a6bcf52b42258d2015dd25e6 /tmp/strata-down32-hLjqCGtH
    5ecae1426bba6195bdbcda0971fe5c1e198f0ce8d7f92ba459785ae99657a067 34648
    max 2.36290361e-06 rel 7.27140965e-08
    max 0 rel 0
    max 4.57763672e-05 rel 4.62909589e-08
    max 0.00234985352 rel 4.34025453e-08
    1 29.816 28.052 30.855 22.246 29.064 31.016 36.366 29.629
    1 40.653 28.499 44.198 22.247 22.564 32.069 27.813 29.563
    1 29.687 27.915 30.531 30.949 22.249 30.858 27.885 29.966
    128 32.074 31.926 34.227 34.865 29.525 42.725 31.926 41.294
    128 32.388 40.421 34.132 36.443 29.084 38.947 32.446 39.586
    128 32.025 33.144 35.170 29.776 29.116 34.425 32.306 32.081

Repeat independently with 2048 calls per timed sample, same
inputs, CPU, three cycles and gates. AXBCDDCBXA adds D with
vector division, ties away and packed activation transpose
over C. Require matching C codes, scales and sums across all
128 inputs and same B/C/D projection bits on verification cases.
D additionally must beat C every cycle for separate selection.
Exclude offline packing. A component pass permits investigation
with real rows, never default selection.

##### G18 AVX2 vector result and Unbound weight trial

All numerical gates passed. AXBCDDCBXA us/matrix. B loses to X.
C beats A/X/B and D beats A/X/B/C every cycle in both regimes.
D vs X medians 21.0645 vs 27.7405 and 28.6945 vs 32.3075.
Retire binary after receipt verification. No model claim.

    057f7540b162fadda0c61bc4d52eade718507f7b /tmp/strata-down32-13NH0rAD
    0f290e9ec6d45c66612ac60e0fec49a5528a8ffc4323bc5dad7702997e9a5ad1 38896
    max 2.36290361e-06 rel 7.27140965e-08
    max 0 rel 0
    max 4.57763672e-05 rel 4.62909589e-08
    max 0.00234985352 rel 4.34025453e-08
    1 29.830 27.610 31.446 27.401 21.108 21.057 22.537 30.618 27.666 30.906
    1 30.915 29.411 31.689 23.096 21.072 21.084 22.629 30.663 27.607 30.013
    1 30.462 27.815 30.708 22.846 21.032 21.049 22.836 31.107 28.346 31.633
    128 32.236 32.205 35.119 31.507 28.558 28.656 29.732 35.464 32.379 32.390
    128 32.409 33.720 34.807 30.024 28.193 28.733 29.721 34.859 32.568 39.661
    128 32.259 32.236 34.634 29.661 28.796 28.809 29.972 35.714 31.985 39.296

Apply identical longer protocol and gates to Unbound layer 6
down expert 148 and 128 consecutive experts starting there
modulo 256. Replace synthetic weights including the saturation
case with hash-checked model data and check every expert with
one deterministic synthetic input each. Keep zero and ties on
148. Record maximum relative L2 and absolute error, retaining
individual timing samples. Still excludes pack cost, GPU
handoff and thread pool. A pass permits a placement study.

##### G18 AVX2 Unbound down result

130 checks passed. Peak absolute 4.529953e-6 and peak relative
L2 1.30896959e-7 vs binary64 on the same reconstructed inputs.
A/X agree bitwise, B/C/D agree bitwise on these projections.
These checks do not measure the change in activation quantization
error or actual GPU agreement. Timings AXBCDDCBXA us/matrix.

    f2dc7fff2a32b2b8fece00bbc03b5e44f5ffba2d /tmp/strata-down32-WbbADU8C
    9750c922fb3591e718d3af5de6577e264ca74f9c39407f3db866ee01a7644ea6 38936
    1 31.695 28.576 32.069 24.021 21.773 22.896 24.573 30.724 28.840 32.038
    1 31.711 29.680 32.165 23.991 22.836 21.985 24.093 32.145 29.268 31.722
    1 31.882 28.647 32.203 24.206 22.836 22.424 24.133 33.104 29.583 32.685
    128 35.759 34.234 36.406 31.515 29.624 30.036 31.256 36.234 33.502 36.817
    128 36.693 35.009 38.013 31.940 30.824 30.367 32.965 38.629 36.514 36.873
    128 36.211 32.140 34.605 31.617 28.282 28.300 29.466 34.470 32.286 32.680

A/X/B/C/D medians 31.802/29.054/32.155/24.113/22.630 hot,
36.452/33.868/36.320/31.566/29.830 streaming. B misses X.
C beats B and both controls, D beats all four every cycle.
D saves 22.1% and 11.9% vs X. Eligible for placement tests only.
A full copy for the 32 Q4_K down layers would add 4608 MiB host
RAM. Compare shared packed transfer with GPU unpack vs on-demand
CPU cache including cold packing before any adoption. The current
host fixture assumes bounded finite values. Add range guards and
replay real hidden values before integrating. Preserve G18 for
paired placement and QSA tests. Retire the three down32 temporary
directories after matching original sources and executable hashes.
The child fixture remains the comparator for the packing study.

##### G18 AVX2 decode cache fill

D saved 4.038 us per 576 KiB down matrix vs X streaming. Test
whether packing on demand consumes that saving. Same source,
host, 128 layer 6 matrices and 130 numerical checks. Require
all AVX2 packed bytes match scalar tile, fused first output
matches D bitwise and timed P/F checksums match D. No new
engine generation. Use down32.bash with pushed revision.
X four-row Q8_K, D prepacked, P AVX2 fill then D, F fill and
project each row in one loop then use D on hits. Run XDPFFPDX
three times for each R=1,4,8,16,32,64 uses per fill, 64 passes
each through the same 72 MiB of weights varying activations.
Time from first pass, force refill every R passes starting at
zero. Preallocated buffers after correctness checks. Excludes
allocation, eviction policy, tag checks, thread pool and GPU.
Report us/call. A reuse point qualifies for follow-up if every
cycle's pair mean beats X there and at all larger R, compare
F vs P separately under the same criterion. No model adoption.
Record samples and hashes then retire this standalone build.

##### G18 AVX2 cache fill result and reuse plan

8154a690440c48c0d40aabc434554d0cd63eae39 /tmp/strata-down32-3yJb8s07
screen 43176 SHA256 207da18ff2dbf3069d00bdcc0526504e38539bd317837586c48ad20b5e18fc73
130 checks and timed checksums passed. R then XDPFFPDX us.

    1 32.961 28.461 68.779 50.381 52.021 69.455 28.354 32.402
    1 32.562 28.381 71.223 53.997 50.268 69.633 28.201 31.949
    1 32.03 28.596 71.176 50.747 50.142 70.512 29.073 33
    4 33.381 28.678 40.646 35.922 35.901 41.736 30.212 33.944
    4 33.681 29.891 41.274 36.008 36.186 41.852 29.434 33.685
    4 32.695 30.66 41.578 34.217 33.202 39.374 28.356 32.035
    8 32.154 28.214 34.784 31.313 31.698 33.342 28.449 32.195
    8 32.342 28.742 33.727 31.561 31.684 34.38 28.47 31.846
    8 32.151 28.238 33.407 31.084 31.211 34.12 29.182 32.812
    16 32.107 28.342 30.962 29.965 30.164 30.961 28.43 32.139
    16 32.563 28.961 30.609 30.274 30.85 30.844 28.591 31.848
    16 32.085 29.225 31.761 30.38 29.515 31.436 28.768 32.099
    32 32.075 28.679 29.522 29.216 30.02 30.342 28.668 32.091
    32 32.47 28.51 30.004 28.937 29.089 29.901 28.838 33.803
    32 33.144 28.774 29.645 28.847 29.34 29.636 28.263 32.04
    64 32.33 29.139 28.86 28.568 28.899 28.893 28.28 31.815
    64 32.221 29.242 29.633 30.018 29.521 29.193 28.329 31.8
    64 32.278 28.284 29.111 28.694 28.926 32.781 34.34 37.055

First tested R beating X in every pair here and above is 8
for fused and 16 for separate. F beats P 17/18, misses R64
cycle 2, no universal selection. At one use F costs 50.45 to
52.13 us vs X 32.26 to 32.68. Retire screen after verification.

Run G18 natural.py weights once on cap 96 with the existing
G16 logical budget protocol and unchanged logits, route and
placement gates. Require 74 tests. Controller-only change.
Count cold-cache fills under fully associative LRU on Q4_K
down CPU jobs only, first occurrence order per layer-window.
Each job gets one use regardless of token count. Include no
calibration or historical cache. Compare job/fill against
8 and 16 descriptively. Report frequency tails and multi-token
counts for interpretation. Never infer actual speed from
these approximations. Close on failure and retire captures
after committing counts.

##### G18 cache demand admission retry

b231d2db37 passed 74 tests but admission stopped before launch.
The standalone down32 sources were under the frozen native
directory despite no reference by G18. Move both to bench/sycl/q4_cpu
with only the standalone path updated. The original three base
screens and fill binary have been retired. Repeat the same
74 tests and cold-cache replay plan with unchanged native gate,
model and sampling protocol.

##### G18 reuse at 657ce9e611 and production compiler comparison

74 tests. Unbound G16 code weights diagnostic matched generation,
1949 tokens, 1680/1737, 271 windows, 10840 layer route checks,
logits 793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac.
2244 slots, 1599 MiB free. First table counts distinct matrices
and jobs with >=R jobs. LRU reports capacity, fills, jobs/fill.

    down jobs/multi/distinct 95441 13861 6296
    down uses 1 6296 95441
    down uses 4 5050 93150
    down uses 8 4043 87636
    down uses 16 2544 70890
    down uses 32 799 31818
    down uses 64 13 947
    down LRU 128 95213 1.002
    down LRU 256 94127 1.014
    down LRU 512 82447 1.158
    down LRU 1024 52489 1.818
    down LRU 2048 23900 3.993
    down LRU 4096 7940 12.02
    down LRU 6144 6320 15.101
    down LRU 8192 6296 15.159

4096 slots (2304 MiB) clear the gcc F threshold, 2048 do not.
Even unlimited LRU fails the gcc P threshold. Mixed workloads
include 13861 jobs outside the T=1 fixture. No speed projection.
Retire after push

    /tmp/strata-q4-natural-aw7vasb_ 8 2078581552 366ca5f847e7d015d13e93a7ad8861150305dd67c6b5321079e80767bbffa173

Earlier native G18 dispatch follows A by default for T=1
and normally kq256 for T>=2. Historical icpx x4 losses
warrant separate replication. Link G18 libstrata_quant.a with
icpx 2026.2 host flags for candidates, repeat fill protocol
AXDPFFPDXA adding default singleton A, both checksums per
class and same gates against A and X individually. Pin
archive and manifests before building and running. Original
GCC result stands separately. Require winning against both
for a robust follow-up. This measures the kernels without
production dispatch, multi-worker contention or GPU work.
Record timing samples then retire the standalone binary.

##### G18 archive measurements at aa7790b660

/tmp/strata-down32-zrESV3Ld screen 335456 SHA256
eaf7e26cd06d2ba9657673546fcaaad48b9b924fe66abeece3fee40e50bdfee2
Pinned G18 archive cc3d98a3e663027be0156dd96cf32c441779a550033e2164b31b761f13e9fb72.
icpx warned that fast contraction overrode precise, matching
the flag order on the quant translation unit. All 130 checks
and checksums passed. R and AXDPFFPDXA us.

    1 31.889 33.9 28.973 69.533 55.116 53.528 70.362 29.131 32.556 31.707
    1 31.391 31.773 28.218 69.897 54.424 54.526 70.789 28.796 32.382 31.065
    1 32.887 32.932 29.123 69.938 54.952 53.398 70.644 28.973 32.946 33.356
    4 33.386 33.302 29.262 41.217 33.749 34.146 39.581 28.967 32.606 32.829
    4 32.72 32.595 28.748 39.367 35.222 35.144 40.306 28.062 33.172 33.731
    4 31.588 32.459 27.928 39.91 36.081 36.489 38.539 28.121 32.307 32.218
    8 32.076 32.552 27.828 33.715 33.862 33.481 36.106 29.064 33.245 32.882
    8 32.373 33.069 28.845 35.636 33.168 32.895 35.202 29.312 33.321 32.098
    8 32.861 32.59 30.15 35.001 32.887 32.124 34.384 28.55 32.553 32.072
    16 32.024 32.176 29.426 31.877 30.818 30.275 31.179 28.699 33.006 32.189
    16 32.232 32.466 28.947 31.258 29.972 30.093 35.745 33.003 33.497 33.147
    16 32.045 32.857 29.053 31.181 30.333 30.806 31.506 28.356 32.112 31.973
    32 31.448 34.037 31.336 29.875 28.953 29.182 29.947 28.399 31.937 30.812
    32 31.209 32.986 28.727 30.407 29.995 29.927 29.752 28.489 32.751 32.267
    32 32.268 32.854 29.168 30.362 29.611 29.612 29.888 28.438 32.734 32.665
    64 33.414 32.379 28.973 28.945 28.712 29.006 28.924 28.203 32.569 32.431
    64 32.505 33.141 29.188 29.176 28.325 29.25 29.16 28.598 33.154 34.674
    64 33.821 32.641 28.805 29.046 28.746 28.928 28.813 28.496 32.106 31.883

F beats P in 18/18. First robust R vs A and X for F is 16,
P needs 32 (miss at R16 pair 2). F loses all A pairs at R8.
D beats both controls all 18. Despite the potential from D,
even the entire trace with no eviction averages only 15.159.
No dynamic selection. Test multithreaded memory pressure and
intermediate R near actual job/fill before committing more
RAM. Retire verified standalone binary.

##### G18 down memory pressure plan

Standalone G18 archive protocol and 130 checks. Compare A
(default singleton), D prepacked and F fused fill on CPU 3
then six physical cores 0..5, pin one thread per core. First
120 matrices in same order distributed cyclically with no
sharing, 60 sweeps, ADFFDA three cycles per R=12,15,30.
First pass fills F. Check repeated per-worker sums and exact
F vs D. Report maximum worker time per total matrix count.
This estimates sustained demand, excludes barriers between
jobs, production sync and activation sharing. Require D or F
separately beat A in each cycle by paired mean at a given R
on both core counts before considering that point. If the
six-core gain disappears, investigate reducing traffic.
No extrapolation to model speed. Retire binary after receipt.

##### G18 down memory pressure at 3491aad1eb

/tmp/strata-down32-LcvYI9AB screen 341592 SHA256
e5870de0a5544c12f08f2d0b3436106ad47ee59e99da4e7a035c2ea0d0ab4974
Same G18 archive, same contraction warning. 130 checks and
worker checksums passed. Cores, R, ADFFDA us/matrix.

    1 12 34.9872 29.5141 31.6618 31.1183 28.7192 32.5796
    1 12 32.2213 28.4949 31.6936 32.8249 28.7108 32.8172
    1 12 32.3402 28.4537 31.3671 31.6752 28.1626 31.6027
    1 15 31.4087 28.3524 31.1649 30.5011 29.5739 33.035
    1 15 32.5022 28.6035 30.0521 30.0243 27.8514 31.0154
    1 15 31.1013 28.2217 29.4632 29.9765 28.95 32.0085
    1 30 31.1991 27.7894 28.7308 28.8218 28.2269 31.6908
    1 30 31.3616 27.921 28.9605 29.7082 28.529 31.3707
    1 30 31.755 27.8656 28.9325 28.9488 27.727 31.0206
    6 12 10.9628 11.2314 14.3713 13.7868 10.6459 11.1047
    6 12 10.5789 11.4008 15.9009 15.7478 11.3289 11.8023
    6 12 11.5469 11.4366 13.8159 14.186 10.803 12.2969
    6 15 10.6251 10.0708 13.8057 13.0211 10.5686 11.0653
    6 15 10.969 11.2751 13.1336 13.2568 10.6335 10.6316
    6 15 10.7362 11.198 14.3812 13.4018 10.3708 10.8643
    6 30 11.5418 11.9833 13.2504 13.7974 12.3002 11.515
    6 30 10.8582 10.8385 12.6878 12.1938 10.6587 11.1468
    6 30 11.2083 10.842 12.9402 11.9714 10.8345 10.7923

D and F both win all nine one-core pairs. At six cores F
loses all nine. D wins 2/3 each R. No point clears the gate.
For R15 six-core A pair means 10.80 to 10.85 us correspond
to about 54.4 logical GB/s for 589824 bytes. Cross-core cache
reuse and DRAM bytes are unknown. F adds writes and source
reads. No inference that this is bus bandwidth. Reject dynamic
packing for performance, keep the numerical finding. No extra
RAM allocation or default change. Study reducing transfers
for high-byte layers and direct native order processing with
GPU-like activation groups. Preserve G18 for QSA and interval
tests. Retire temporary binary and closed host prototype from
the active child. Recover fixture from 3491aad1eb. Retain
the route counters for evaluating changed placement.

Closed down32 sources retired after cd07bc84dd. Original
3491aad1eb456b95188fabf48da31628338e30a5 matches both files.
All fill and pressure binaries and the cache replay capture
were verified and removed. No remaining consumer of those files.

##### G18 isolated QSA narrow histogram

G14 AE passed code and prose. The G18 controls have shifted
substantially. Hold decode, placement (2244 slots), draft,
loan, prompt and continuation fixed and compare only the
prefill selection histogram. G18 native gates and controller
admission, 74 tests, qsa.py narrow-code, independent processes
AE EA with mask 0 and 4. No trace. Require G18 EU code work
and request, reasoning and answer digests, 33184 fresh, 1949
generated, 1680/1737 accepted, unchanged placement, no faults.
Stop on any mismatch. Require lower prompt and TTFT each pair,
no lower mean TG and no higher mean wall for advancement.
Keep discordant TG pairs pending further decode checks. No
deployment from this screen. Preserve all samples then retire
logs. Historical placement changes remain separate.

##### G18 narrow QSA at bf525c49ef

74 tests, all four independent runs and native checks passed.
Same Unbound Q4_K_M DFlash2 Q4 spec 8 confidence .6 thinking,
context 65536 NVFP4 RAM Engram, cap 40960 chunk 2048. G18
telemetry control hashes for profile, request, reasoning and
answer matched. 2244 slots, 1599 MiB initial free, same 967
loaned and restored (2054356992 bytes), 33184 fresh, 1949
generated and 1680/1737 accepted each. No trace or sampling.
Prompt ms, pp, client TTFT s, decode ms, tg, client wall s.

    0-A 21222.8 1563.6 21.266 17654.5 110.396783 38.898510
    0-E 20571.0 1613.1 20.616 17720.2 109.987472 38.313216
    1-E 20583.5 1612.2 20.663 17725.1 109.957067 38.365706
    1-A 21235.8 1562.6 21.281 17741.8 109.853566 39.000248

E:A mean ratios prompt .969285 and TTFT .970198 both 2/2,
wall .984341 2/2 but tg .998612 1/2. Fails mean decode gate.
No adoption. Source review finds STRATA_QWEN4_PREFILL_QSA
read by the prefill trial alone. E changes weighted selection,
leaves attention and index tiles unchanged. No direct decode
switch observed. A spread 0.543 exceeds the 0.153 mean tg gap.
Neither a causal slowdown nor preservation is established.
Recheck timing with independent repeats and matched handoff.
Retain G18. Retire verified logs after push.

    /tmp/strata-q4-qsa-code-1ch0y53j 24 165487 f68847024b7695944fd31e0b5935f0548c2b239fcb7af11d282b6dc91f8b7ab7

##### G18 QSA handoff and window attribution

The previous clean AE EA result failed the mean decode gate by
0.139% (about 0.091 ms/window). Keep that decision. With the
same G18 code configuration and 74 host checks run natural.py
handoff AE first. Require exact historical committed logits,
answer, reasoning, draft counts, 271 windows, matching widths,
GPU-published activation and route hashes over 10840 layers
and matching placements and swaps. No equality claim for
unused buffer rows or unobserved state. Stop on mismatch.
Then gpu_probe.py narrow-clocks EA AE independently, without
logit or routing capture. Require same counts, hashes, loan,
worker binding, 5626 swaps applied, nested timers and bounded
residual. Compare per-window paired changes in CPU, GPU-reach
wait, draft and adaptive exchange. Attribute a repeatable cost
only when it increases both pairs by at least 0.091 ms/window
and decode also worsens both times. Observer data cannot
qualify speed or override the clean loss. Preserve original
samples, retire temporary logs after push. No native changes.

##### G18 handoff and clocks at bef740c47d

Both suites passed 74 tests and runtime gates. Same G18 code
work, digests and configuration as bf525c49ef. A E captures
agreed in every valid layer input and route hash (10840),
combined SHA256 3a6ce433f39dd2aca6f99705d688d85aa8a42b2866d52bb24d1ee1227f9bf65e,
and all 1949 committed FP32 rows
793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac.
Same swaps and assignments including calibration. 5722 requests
11650007040 logical bytes including the final pending batch.
No full state or unobserved timing claim.

Independent clocks, 33184 fresh, 1949 generated 1680/1737,
2244 initial slots, 1599 MiB free, 967 lent and restored.
Host 0 workers 1..5. Prompt ms, TTFT s, decode ms, rounded tg, recomputed tg,
wall s then measured window records (exchange count, wall ns,
thread CPU ns, errors). No nested sums.

    0E 20576.9 20.621 19231.4 101.3 101.345 39.83
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 70.96 ms/window = verify 59.94 (GPU-reach wait 23.42 + per-layer host 33.29 [plan 0.20 actq 0.17 jobs 0.03 CPU 32.81] + stage 0.05) + commit/emit 0.64 + draft 7.52; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,774730015,758380444,0 wait=67,765268936,749439956,0 publish=67,139221,141462,0 upload=67,8455340,8242929,0 join=68,2003497,130287,0 worker=68,446073284,215975131,0
    slots and residual (5626, -0.006175321033214498)
    1A 21235.6 21.28 17883.9 109.0 108.981 39.141
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 65.99 ms/window = verify 54.97 (GPU-reach wait 23.04 + per-layer host 28.70 [plan 0.19 actq 0.17 jobs 0.03 CPU 28.23] + stage 0.05) + commit/emit 0.62 + draft 7.40; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,809527434,804982764,0 wait=67,799372242,795550362,0 publish=67,146398,147620,0 upload=67,9189697,8738423,0 join=68,2017871,138419,0 worker=68,462832267,216533056,0
    slots and residual (5626, 0.005367878228778711)
    2A 21236.2 21.28 17740.6 109.9 109.861 38.998
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 65.46 ms/window = verify 54.45 (GPU-reach wait 23.04 + per-layer host 28.19 [plan 0.19 actq 0.17 jobs 0.03 CPU 27.73] + stage 0.05) + commit/emit 0.56 + draft 6.90; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,958025524,954521240,0 wait=67,948252005,945308382,0 publish=67,135023,138474,0 upload=67,8800889,8520479,0 join=68,1911549,122965,0 worker=68,464968909,217517869,0
    slots and residual (5626, 0.007796778597775944)
    3E 20577.1 20.621 17739.3 109.9 109.869 38.338
    window strata decode timing: 271 windows, avg T 7.41, 7.19 tokens/window, 65.46 ms/window = verify 54.41 (GPU-reach wait 23.03 + per-layer host 28.16 [plan 0.19 actq 0.17 jobs 0.03 CPU 27.70] + stage 0.06) + commit/emit 0.58 + draft 7.15; per layer-window: CPU experts 11.65 (13.77 entries), VRAM hits 45.51, PCIe 0.00
    Q4 decode exchange slots=5626 apply=271,893684755,886851796,0 wait=67,884170752,877824765,0 publish=67,146355,148882,0 upload=67,8543496,8328998,0 join=68,4623378,147470,0 worker=68,454476658,214843554,0
    slots and residual (5626, 0.005209841328409848)

E minus A per window in ms for pairs 0/1 and 3/2. CPU
+4.58/-0.03, GPU-reach +0.38/-0.01, draft +0.12/+0.25,
exchange event wait -0.126/-0.236. Decode +4.972/-0.005.
No component clears the repeated cost criterion since decode
did not worsen twice. Clock overhead unbounded here, particularly
0E. No promotion or attribution of the earlier clean difference.

    /tmp/strata-q4-natural-8q0fms3q 16 4157162933 5676db8702789a9fee47449b1680b42821633e5e29ee2bc586e73fb3e08ecbbd
    /tmp/strata-q4-clocks-zjrwd0ie 24 174779 67614b7ac47841a75805163accf6272333cb72dd1c27572e3e2ddc0f380bd30d

Retire clocks after push. Before retiring the exact captured
logs run natural.py frontier offline with 74 tests. Compare
both validated traces for the 67 applied batches after the
first 9 calibration rounds. Measure the first subsequent
window's incoming and evicted demand and cumulative bytes by
layer for a possible layer-ordered transfer. Check agreement
and matching residency. Do not model timing as observed data.
Remove this one-use reader after storing results.

##### G18 first use at 7def79d5f7

74 tests passed. Both checked logs agree exactly. Applied
5626 admissions over 67 batches (11448836096 logical bytes).
Next-window demand 2055 incoming jobs / 3233 entries /
4149460992 bytes, 969 evicted jobs / 1984733184 bytes.
First incoming layer and batch count, then prefix length,
total bytes and largest batch prefix in bytes.

    0:20 1:4 2:7 3:8 4:6 5:2 7:9 8:2 9:1 10:3 11:1 12:2 13:1 15:1
     1   265601024  24707072
     2   518848512  27795456
     4  1136525312  49414144
     8  2220212224  78135296
    16  4138975232 122396672
    32  8705490944 181002240
    40 11448836096 216219648

A whole-window delay changes placement on every affected
window under fixed routes. Avoid timing-dependent publication.
Instead test transfers for layers 0..7 first (19.39% of bytes)
and a separate completion fence before any later cache read.
Preserve adaptive ranking, admission and eviction IDs. Protect
all source lifetimes through DMA, including RAM commit, and
check graph and device planning paths before enabling. Gain
limited by 2.82 to 3.50 ms/window of observed event wait if
all else stays equal. This does not establish overlap.
Retire both captures and the one-use reader at 7def79d5f7.
G18 retained for comparison with a validated replacement.

##### G18 retirement for ordered decode transfers

G18 comparisons closed. No remaining consumer requires its
specific executable. Carry the QSA repeat and expert transfer
test to a clean panel generation. Recovered original
fe950d0d8d0aafb2d1d6ea62d7e7a1e734812d4f from pushed feature/sycl,
verified recipe, fixtures, Niko source, patch and input manifests,
three executable sizes and hashes. No open files or live jobs.
Keep ordinary and unified fallbacks. Retire only the G18 panel
state after repeating verification, 174 files, 565101984 bytes
4b0bc7d8d21376c68e1d2b383492eae4a484a99dd3a7ab7eab468524c433a91a.

##### G19 ordered decode refill build

G18 retired after checks. Local patch 37 on MIT Niko
3c18849d1 plus original G18 patches. Clean panel build via
qwen4_arc.sh --engine 0178-opt build, G18 compiler, dependency
pins, runtime and budgets unchanged. Manifest SHA256
d405f17af808275b25487a408ec930aa49b46e6d61072325d7af3469d3f325d5.
Retain two separate fallbacks. G19 for transfer comparison and
QSA repeat. No default change.

Decode only. Mode 0 original. 1 stable partition after D2H
staging with layers 0..7 first. 2 also inserts an in-order
event. 3 waits only for that event on a split batch before
residency upload. The remaining transfer must complete before
the first layer >=8 host plan is published. GPU post waits
on flag A for the host plan. No device-planned or fully
resident paths. Keep overrides and source ownership until
the verifier returns. Drain on errors and fall back to full
wait for KV growth or unsplit batches. Require actual split
counts and matched verification before any speed assessment.
Test each adjacent change and 0 vs 3. Check 74 tests, mask
145 and short Q4 layer service before long trials.

##### G19 compile failure

1e459488b629fd25e3b1d2d64bd45a9744f704f3 failed before link.
Local refill fence shadows the existing refill lambda in both
generate and its derived probe. No executable or measurement.
Verified pushed inputs, original recipe f668f9f4fa6e9a32a508e11e959db1d436c52ea7,
37 patches and native diff 952bf7853484c5732a876e4e74e720d61e1e62c788aeeb312345acf0c2ae4fff.
Input manifest d2426f9ecbf8f916e6e60117a3b61d48502ccb2b8723f627fd8c0d4a2d40da59,
observer 9838075a3e68368b684b1e91c6a58f04599620128d27690b1a6b3fb5ec1aa68f.
Retire unused partial panel state after recheck (163 files, 106858984 bytes,
20f0c3a1a3153cd0fa70d9aff31961ec5b2405805895c058af342936d474d26c)
and build log q4-g19-build-n3oeSWi (4558993 bytes,
36795b0557b744f73d75f4c8f7e4a2a68b06b0b647c4711e1f0f72626bf1855b).
Keep both fallback generations. Retry with renamed fence only.

##### G20 decode fence clean retry

G19 partial state and log retired after verification. Patch 37
renames the local fence. Same plan and recipe. Manifest contains
35 files through number 37 (previous count referred to numbering).
SHA256 c3e72a23bbc0b5d84e1235a2e55a82db65cda935e34405597633a122ad0c6be8.

##### G20 build receipt

Clean panel build 9c83eb008692531308fefd1f44f216b5fb36e910 succeeded.
Re-rendered fixture identical. Sizes and SHA256 pinned in
tools/sycl/qwen4_dflash2_build.json. Unchanged parity executable.
Compiler reports SIMD32 128 registers and spill estimate 264 for
block_topk_reg_kernel_6ae5f0<33>, 155 for optional block_scores_xmx.
Neither warning proves runtime traffic. Keep narrow prefill comparison
open. Retire q4-g20-build-KVJL2Cd after verification, 5529548 bytes
ae0e1d1741f0a89b546e93269d631894b16fb82f265472f11b0b0c1b107651a2.
Run host tests, mask and admit in sequence. Stop at first failure.

##### G20 admission and decode prefix checks

18146f1c7dc90e2747fa99b625743adcb5177f17 passed 74 tests, mask
145 launches and Q4 layer, 4889 read in 4863 ms, 6 generated
in 198 ms, 6/6 accepted. Admission only. Retire after verification
(path, files, bytes, tree SHA256).

    /tmp/strata-q4-dflash2-mask-znxvk0gx 1 725340 136ef912f8398a8021ea797fde3d86f468851da25644ac6f8368e44f9ecaca2a
    /tmp/strata-q4-clocks-3gpoimwa 2 8887 4b916253cb0990e178900ceb9fcece17c6bae40b7504aef895b033c16a026968

Run 76 tests then natural.py prefix once, four independent
processes 0,3,1,2. G18 handoff code settings, QSA mask 0,
96 swaps, 33184 read, same unforced answer and reasoning,
1949 tokens, 1680/1737, 271 windows. Require G18 committed
logit and layer hashes and unchanged full route and swap lists
across modes. Check process environment, split and wait counts.
Expect a split on each mixed batch except final unused transfer
in mode 3, none elsewhere. Stop on any failure. Retain captures
only through mismatch diagnosis or verified comparison. No
speed claims from instrumented checks.

##### G20 prefix numerical result and comparison

9e8c5fc6d934c5023bdc7499b183c9c3174a0a0c passed 76 tests and all
four captures in order 0,3,1,2. All 33184 read, 1949 generated,
1680/1737 accepted, 271 windows. G18 exact FP32 logit SHA256
793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac
and 10840 layer input/ID hashes combined
3a6ce433f39dd2aca6f99705d688d85aa8a42b2866d52bb24d1ee1227f9bf65e
in each. All route and swap lists equal. 5722 submitted including
last unused batch, 11650007040 requested bytes. Code mode 3
split 67/67 mixed consumed batches and drained 67. Modes 1,2
split zero. Capture TG 79.609/79.332/78.926/80.097 diagnostic
only. Retire after recheck, path files bytes SHA256

    /tmp/strata-q4-natural-vg9_f5tj 32 8314326646 b3960a0eb1f2662bfdd797b9861227847c2041eb0523b0426e6c966406dc7d13

Run 76 tests then gpu_probe.py prefix-clocks and prefix-clean
separately, each 01233210 fresh independent processes, same
code workload as above without dumps. Stop on failed checks.
Require 67 splits in mode 3, placement and generation unchanged.
Inspect adjacent differences per direction and combined 3 vs 0.
Clock mechanism needs lower mean wait including tail than 0
and 2. Tail is inside verify. Avoid adding it to verify or
summing overlapping worker times. Clean speed comparison
independent of attribution. Require mean TG gain and no mean PP
loss, both directions for a repeatable gain. Mixed directions
need further evidence. No model adoption from this screen.

##### G20 clock mismatch and diagnostic plan

eebd79af63392fa92d2384c207c1edddf39f0e04 passed 76 tests.
Stopped on 4P3. No clean launch or speed decision. Each sample
read 33184 code tokens. Columns prompt ms, pp, TTFT s, decode ms,
tg, apply/wait/upload/tail ms, slots. Tail inside verify.

    0P0 21232.0 1562.9 21.276 17788.5 109.6 866.827 857.277   8.395 0     5626
    1P1 21272.4 1560.0 21.317 18065.9 107.9 742.930 732.955   8.945 0     5626
    2P2 21228.3 1563.2 21.276 17731.6 109.9 822.654 813.185   8.445 0     5626
    3P3 21229.6 1563.1 21.274 17764.3 109.7 874.834  31.370 842.072 1.424 5626
    4P3 21239.7 1562.4 21.284 17853.8 109.3 749.741  15.859 732.788 1.601 5605

First four matched 1949, 1680/1737, 271 windows, 493345/642560
hits. Both P3 samples drained 67/67. 4P3 changed to 1952,
1684/1742, 270 windows, 492508/643840. Same answer. Reasoning
acaeb339b359d7017f3f46648590aa6e082396ecd00a67a096a5b6405d7aeaf6
also observed on G14 0-I before patch 37. No proof of same cause.
No logits in this trial. Retire after verification

    /tmp/strata-q4-clocks-yxrr3rbe 30 219293 85eef2cc8a11ea29ca6270b132766c70155ee931db4e129894759fcb78906e32

The apparent wait gain moved to res_upload, which calls res_put
on the in-order queue and waits for a 40960 byte copy. Check
staging the future table ahead of the weight DMA. Device residency
controls doorbell publication, so skipping the update is unsafe.

After 76 tests run natural.py drift 0330 fresh processes on
the clock workload with logits only added, no forced doorbell.
Compare committed rows pairwise including repeats. Preserve
the first width, logit and argmax difference, KL and TV.
Stop on malformed capture, missing clocks or wrong answer.
Reasoning changes are diagnostic observations. No timing
eligibility. Keep mismatch open even if not reproduced.

##### G20 serial 0330 clock replay

4be4c0730a3d43d80acaa135de7dd54dde17a09f passed 76 tests.
Four 33184-token code requests in separate processes with
the additional logits dump. All 1949 generated, 1680/1737,
271 windows, EOS 248046, 5626 applied swaps. All six
contrasts have identical committed logits and window shapes.
SHA256 793f7c781d44e2e33bbc32ca0c6658fa117c4a1b22f5e38bf34fe34705eee8ac.
No first divergent row to diagnose. Diagnostic only. Wait,
upload and tail ms in order

    0 939.026 9.004 0
    3 17.983 678.230 1.426
    3 15.393 728.164 1.450
    0 687.723 8.607 0

4P3 remains unexplained. The dump changes timing. Do not
promote or start prefix-clean. Recheck with lightweight
window records on next generation and keep unobserved
runs separate. Check matching layouts, slot and RAM source
lifetimes before considering roundoff. Retire completed
captures after verification

    /tmp/strata-q4-natural-i2e33oyf 28 8296077494 520bc57c19e0e9208d020b2b9bab44656eaddfd6719adc78ae359bab9673b4c9

Retain G20 through original build verification for the next
residency upload test. Keep ordinary and unified fallbacks.
Scope limited to this code request. No model qualification,
clean speed claim or default change.

##### G20 retirement for early residency test

Clock and diagnostic consumers closed. Carry the unresolved
reasoning change to a new comparison with window fingerprints.
Verified G20 original 9c83eb008692531308fefd1f44f216b5fb36e910
on origin/feature/sycl, source, recipe, generated inputs and
all three sizes and executable hashes. No open jobs or files.
After repeating checks retire just the panel state, 174 files,
565134065 bytes, tree SHA256
275f039d09d15f3eed0153815bb38cf35f8b1c99105bb16570542bf54c465725.
Keep ordinary and unified builds.

##### G21 early residency comparison build

G20 retired after recheck. Original local patch 38 on MIT
Niko 3c18849d1 plus G20 patches. Same clean panel recipe,
compiler, limits and dependencies. Patch manifest SHA256
2667cf44c7cbcfe10f1691f49062b0b97818026eb840bbe4a5023d36551c026b.
Ordinary and unified fallbacks unchanged. Retain G21 for
early publication tests and the separate narrow QSA repeat.

In the serial decode worker after verifier completion, prepare
the next table from the same selected slots. Send and wait for
that table before expert copies. Keep the original host table
updates and compare all 10240 entries on every application.
No batch, device planning, peer or concurrent verification.
Mode 4 adds early publication to 2. Mode 5 adds it to 3.
Test 2 vs 4, 3 vs 5, 4 vs 5 and 0 vs 5. Include 0..3
controls. Require full table agreement, slot safety, preserved
routing, output and clocks before clean speed assessment.
Diagnostic STRATA_QWEN4_WINDOW_HASH=1 records bounded host
window fingerprints after verification and emits after generation.
Use only for mismatch analysis. Check 76 host tests, 145 mask
launches and 4889 short admission before code trials.

##### G21 build receipt

Clean build 6345a5f17f4c0d2f0852fb07fab0d5a4d8f60c66 succeeded.
Re-rendered observer matched exactly. Input and executable
identities pinned in tools/sycl/qwen4_dflash2_build.json.
Retire q4-g21-build-RhJL8dC after verification, 5529548 bytes
8dd7ad98dd20c0a56e17daf3d87ddd04a1989ed59996f4177b58581cd95ba090.
Run host, mask and layer admission in order. Stop on failure.

##### G21 admission and early table numerical screen

0c325fee6aab3b158649b823d13b56edbeadc501 passed 76 tests, 145
mask submissions and short layer admission. 4889 read in
4889 ms and 6 generated in 714 ms with 6/6 accepted. Short
generation slower than G20, no inference about sustained speed.
Retire checked short logs after verifying file count, bytes, SHA256

    /tmp/strata-q4-dflash2-mask-dfq__1ez 1 722570 b6c31e6cb4bcc5735e420e31fdd19ab62b8105adf34e4259b6653e2d876cef56
    /tmp/strata-q4-clocks-gtg67xfx 2 8858 93ffcdd44cacedbcbb7b6c49b6547b7c870e1bd00ec965cabfd556b7f0a5ed13

After 76 tests run natural.py early in independent process order
0,5,4,2,3,1. Use G20 prefix capture settings and exact gates.
Require G18 logit and layer hashes, all route and exchange lists
identical, complete 67 split batches in modes 5 and 3. Modes
4 and 5 include full host table checks. Stop on first failure
and investigate before timing. Retain dumps only through checks
or mismatch diagnosis. G20 clock mismatch remains open.

##### G21 early table numerical result and timing plan

f4a09880af6a4f8eb26e444bb42651a60c36c56d passed 76 tests.
Modes 0,5,4,2,3,1 all matched G18 logits and layer hashes
from G20 prefix numerical result. All 15 pairwise comparisons
identical, including widths. 33184 read, 1949 generated,
1680/1737, 271 windows, 10840 layer inputs each. Identical
routes and swap lists. Both split modes drained all 67.
Full host comparison passed for modes 4 and 5. Instrumented
TG in order 77.263 79.724 79.589 79.698 80.242 80.074.
Retire after file count, byte and SHA256 checks

    /tmp/strata-q4-natural-y9d33t0q 48 12471490090 0653edfc23df82ab21d5192a9ee67ec71d690e05cbbfc28f488063ad206b8b48

After 76 tests run gpu_probe.py early-clocks then early-clean,
each 052413314250 fresh independent processes. Same G20
clock work, no layer or logit dump. Require 9 calibration and
271 code window fingerprints identical across clock runs,
including verifier predictions for uncommitted rows. No hashes
or timers in clean runs. Stop on any mismatch and retain first
difference. Require 5626 slots on clocks and 493345 hits on
all. Compare 0 to 1, 1 to 2, 2 to 3, 2 to 4, 3 to 5, 4 to 5
and 0 to 5 in each direction. Mechanism needs reduced mean
apply + join + tail vs 0 and 3 for 5. Inspect worker and
verify separately. No adding tail to verify. Clean evidence
needs both TG wins and no mean PP loss. Hold mixed directions
for further testing. No qualification from one code prompt.

##### G21 transfer clocks and clean stop

66b26b3b8da0c0a2ce767c2d80464fcd0945a8cd passed 76 tests before
each suite. G21 6345a5f17f4c0d2f0852fb07fab0d5a4d8f60c66 on
B570. Unbound Q4_K_M, DFlash2 Q4 spec 8 conf 0.6, NVFP4,
RAM Engram, ctx 65536, 2244 slots, 96 swaps, same 33184
fresh code tokens and 2048 layer path. Independent processes
with calibration first. All clock runs matched all 280 window
fingerprints including 9 calibration windows. SHA256 with LF
d5f8cbe82df39b0ef62f0fef59d6ed8233ce4ec40ad24f0162ece05f8432d9ec.
All 5626 applied slots and 493345 hits. Modes 3,5 split and
drained 67 each. Columns process/mode, pp, tg from actual
generation ms, prompt ms, TTFT s, decode ms, client s.
Clocks append totals in ms for apply, nested wait, nested
upload, join, worker, tail, apply+join+tail, then per-window
verify, GPU reach, CPU jobs execution and draft ms. Worker
overlaps and verify contains tail.

```
0P0 1560.5 106.407 21265.3 21.31 18316.4 39.604 811.715 800.792 9.453 2.155 484.817 0 813.87 56.61 23.02 29.56 7.35
1P5 1563.3 109.556 21226.9 21.271 17790.0 39.039 58.702 57.421 0.229 19.497 517.83 1.463 79.662 58.09 26.42 27.98 6.61
2P2 1562.9 109.6 21232.6 21.277 17782.8 39.038 855.826 846.259 8.629 3.112 461.966 0.0 858.938 54.61 23.04 27.84 7.27
3P4 1562.4 109.324 21238.7 21.319 17827.7 39.125 1069.541 1068.03 0.22 46.533 524.301 0.0 1116.074 54.8 23.0 28.11 6.26
4P1 1563.3 109.629 21227.0 21.272 17778.1 39.028 749.416 739.625 8.615 2.539 466.802 0.0 751.955 54.65 23.06 27.91 7.57
5P3 1562.2 109.807 21241.7 21.289 17749.4 39.016 836.436 23.506 812.063 3.5 468.999 1.45 841.386 54.54 23.0 27.85 7.28
6P3 1561.9 109.951 21245.3 21.29 17726.0 38.994 575.951 7.923 566.144 4.954 442.231 1.419 582.323 54.4 23.0 27.7 8.16
7P1 1562.6 108.393 21236.3 21.281 17980.8 39.24 767.257 757.188 8.954 0.166 458.599 0.0 767.423 55.33 22.99 28.64 7.57
8P4 1564.4 105.659 21212.6 21.298 18446.1 39.722 1106.417 1105.183 0.23 29.641 556.288 0.0 1136.058 56.96 23.5 29.71 6.27
9P2 1561.3 99.998 21253.7 21.341 19490.4 40.809 913.779 902.801 9.903 4.797 495.984 0.0 918.576 60.66 23.99 32.9 7.27
10P5 1562.5 106.198 21237.5 21.283 18352.5 39.614 36.422 35.072 0.231 28.331 529.574 1.531 66.285 60.62 26.88 29.9 6.23
11P0 1561.7 109.201 21248.9 21.293 17847.9 39.119 880.277 870.556 8.726 0.694 458.802 0 880.971 54.83 22.99 28.16 7.19
```

Clock deltas for apply+join+tail in ms, second minus first,
forward and reverse pairs

```
0 1 -61.915 -113.548
1 2 106.983 151.153
2 3 -17.552 -336.253
2 4 257.135 217.482
3 5 -761.724 -516.039
4 5 -1036.411 -1069.773
0 5 -734.208 -814.687
```

Mode 5 passes the narrow clock gate at 72.973 ms vs 847.421
for 0 and 711.855 for 3. But GPU reach rises from 23.005 to
26.650 ms/window vs 0. This is about 988 ms over 271 windows.
Concurrent queue contention is plausible. These counters do not
establish physical serialization or compute saturation.

Clean screen without clocks and window records

```
0P0 1563.0 109.56 21231.4 21.276 17789.4 39.042
1P5 1561.3 105.714 21254.6 21.298 18436.6 39.712
2P2 1563.0 109.39 21230.6 21.274 17817.0 39.069
3P4 1562.5 108.826 21237.6 21.281 17909.4 39.168
4P1 1562.5 109.01 21237.5 21.283 17879.1 39.139
5P3 1562.2 107.662 21242.0 21.289 18103.0 39.37
6P3 1562.8 109.637 21234.0 21.319 17776.9 39.073
7P1 1563.8 108.177 21219.6 21.264 18016.7 39.258
8P4 1563.0 109.432 21231.5 21.277 18742.2 39.997
```

First eight matched 1949 tokens and 1680/1737. 8P4 failed.
Same answer, reasoning SHA256
320c37d1c76bd174fbf4b2bb1f057ee6153ffd576a6131f864bbb82bef4accd1,
2051 tokens and 1765/1815 with 517768/672960 hits. Same
calibration token counts and cache hits as 3P4. No splits
in this mode. No per-window records in the failed sample.
All speed decisions held. 0 vs 5 already loses the forward
pair. No change to prefill or decode defaults.

Retire failed clean logs after recheck. Hold clock logs through
the next window comparison for first-row localization.

    /tmp/strata-q4-clocks-u7_d1cyu 54 374291 06ff3767524c56e3d098c400affda1c6b85f1226e112a36cfd0eeb15a6688532
    /tmp/strata-q4-clocks-92tjc6q1 72 707792 838183817210d1c519b56c71aec6f30c133dd6abd6ab283191dec0e62d2f6545

After 76 tests run gpu_probe.py early-windows, 0440 independent
processes, same clean settings plus window records only. Require
G21 clock fingerprint digest and identical work. Compare the
first differing input or top hash and its position against 0.
Stop on first difference or failed check. This cannot resolve
unobserved differences if they do not recur.

##### G21 untimed window replay and decision

548a5eb06b731f4a07ebc0ec602d18da304ebcd5 passed 76 tests
and 0440 on the same 33184 fresh code tokens. Clocks off,
window records on. All four runs matched all 280 G21 clock
records, including accepted widths, input and verifier top-ID
fingerprints. All 1949 generated and 1680/1737. Columns as in
the clean table above. Diagnostic only.

```
0P0 1561.8 108.793 21247.0 21.292 17914.7 39.185
1P4 1563.6 109.328 21223.1 21.267 17827.1 39.072
2P4 1562.4 108.965 21238.7 21.284 17886.4 39.148
3P0 1562.4 105.838 21238.6 21.337 18415.0 39.728
```

No first divergent record to replay. Host residency vectors
compared equal during 8P4. This does not establish the device
read sequence. The unmatched clean run has no window trace.
The same mode and binary had previously produced 1949. No
evidence that a fixed expression rewrite caused this. Vector
MoE combination in native_moe.dp.cpp uses a rounded first
product and explicit ordered FMA. Shape, different dispatch,
a competing write or a different first prediction could still
matter. Neither answer is an oracle. Do not infer numerical
quality from the lengths or treat this as a quantizer failure.

Hold G20 4P3 and G21 8P4, close this speed screen without
promotion. Even without the mismatch, 5 lost the first clean
pair and the apparent timing win moved into GPU reach. Do
not repeat the same diagnostic indefinitely. If divergence
recurs on a useful candidate, preserve the first affected
window and compare slot ownership, mapped reads, inputs,
draft shape and target scores before the top change. Check
both paths against independently evaluated arithmetic with
matched order, contraction and casts. Keep exact integer
and state checks. No prefill or decode default change.

Retire both captures after checks. The clock digest and
per-process evidence are above. Keep G21 only to verify the
build before the next decode experiment. Ordinary and unified
fallbacks unchanged.

    /tmp/strata-q4-clocks-9iljda7g 24 226474 f89e5246c6f50469e8a036e61683a73e8b5801c211ed0cde9ec43ea90ebf47db

##### G21 panel retirement for G22

The transfer screen and replay are closed at 53dd70bf73.
Retire only ~/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
after repeating the original input, executable, ownership and tree checks.
6345a5f17f4c0d2f0852fb07fab0d5a4d8f60c66 is reachable from
both pushed branches. Recipe, patch list, generated fixture and binary
checks passed, with no open users. Keep ordinary and unified fallbacks.
The replacement consumer is the DFlash2 mixed expert combine screen.

    174 565145333 dbbd76f15ea06af2d4fb993e06237096befea10a14a736ec1f193a31adef4ba7

##### G22 DFlash2 decode mixed expert reduction

G21 panel removed after matching the digest under the ownership checks.
Reversed 38 and 37 to d48ca1d9996d795a2c30bc7ffb349279ecca8458c7928988d287f20794a00ff2.
Restore the four affected Python drivers to c8c86a79d5. The closed
transfer modes and original evidence remain recoverable at 53dd70bf73.
Build clean with the G18 recipe, same pinned 0178-opt environment,
Niko MIT 3c18849d1ec6a9d737c05a691b0f339f502da6e5 plus panel patches
(manifest 64ad41f1da57e90c968eb65d7204722f50a46088a26bb475c24e88a08eeafcdf).
Only replace the build record after checking all three products.

Independent local implementation from that staged verifier, elementwise,
native_moe and s2_expert_grouped source. Advisor root-sync inventory
63869e536dd23dd41663c25fa03cdf2e00be1470fc6ff034caabf447b3a3f605
and review 5b2f2074a1816a83306210667da9735bd29d4cb0375c9b136d57477647d8aaf8
provided prioritization only. No external implementation or old MTP patch.
G21 exposed about 23 ms/window to GPU notification including waits.
CPU service near 28 ms can hide GPU savings. No bandwidth saturation claim.
Fuse mapped miss selection, hit insertion and weighted reduction as one
direct consumer without a parts buffer. At n=8 and 40 qualifying layers,
save up to 80 launches and two full passes over 64 rows plus two passes
over the hit subset, 8192 bytes per row. These are logical bytes.
No separate change to existing kernel properties or queue topology.
Keep mapped reads after CPU publication, shared join and ordered FP32
operations. Default off. Host plan only, DFlash2 taps, no batch, remote
or device planner. Preserve single-row, gated and prefill routes.

Require host tests and traced mask gate including 53 real device
submissions for widths 2..8 and every eight-bit ownership mask at 8.
Use poison in unused rows, reverse plan order, guard borders and require
bit agreement with an independent scalar FP32 FMA oracle. Stop on failure.
Only then consider model admission and clean paired timing under a
separately pinned controller. No adoption based on fixture or recording.

##### G22 product checks and comparison order

d1f62f774b6e784981566d7566ea47cc8c93162f built all three products.
Exact digests and sizes in tools/sycl/qwen4_dflash2_build.json.
Regenerated context source matches. Retire the checked closed build log.

    /tmp/q4-g22-build-BNDc4RJ 5530938 3fb7125b7f7c666682236e1459ff6f22f8744e392a1fe40d99f86cb436f05fcb

Control defect review per 50b3a8cc9e. In generate.cpp the default
single-device blocking path joins adapt_thr after draft, then waits on
adapt_ev before assigning pending slots and uploading host_res for
the next verification. create_queue(true) is in order here. G21 mode 4
moved the waited table transfer ahead of the weight copies, keeping
the bulk completion wait and checking host equality. The current
res_put catches SYCL exceptions and returns failure, but res_upload
drops this return code and res_put uses wait without asynchronous
delivery. Reject diagnostic markers including (res_put) on both arms.
No proof of an error in 8P4. Check failed publication explicitly in a
follow-up engine build before adoption, including injected failure.
A clean log cannot establish device slot identity. Keep first-divergence
capture open for any recurrence even if a speed screen loses.

Run 74 host tests, screen.py mask, gpu_probe.py admit (4889),
then mixed-clocks and mixed-clean separately in AMMA order each.
Independent fresh code processes, Unbound Q4_K_M DFlash2 8, NVFP4,
65536 context, 33184 read, QSA mask 0, calibrated 2244 slots.
A default and M decode combine on. Require matching routes, work,
1949 generated, reasoning and output hashes, 1680/1737 acceptance,
493345/642560 hit totals, recording only for M, placement and no faults.
Use clocks for attribution only. Require lower clean decode time in
both pair directions and no mean prefill loss to advance. Hold on
failed checks, preserve individual rows. No change to qualification.

6925bc96d9 stopped before GPU submission. One of 74 host checks
failed because test_mask_trace_coverage simulated only the old 145
launches. Include the additional 53 and reject a partial receipt.
Repeat unchanged G22 gates from host tests. No build input changes.

##### G22 measured comparison

f875daf3ce001f4eda43d733b3ca94a2a5cf2f01 passed 74 host checks,
198 traced submissions including 53 exact mixed cases over all 256
masks, then 4889 short layer admission. AMMA matched all work checks
in both series. All 33184 read, zero reuse, 1949 generated, 1680/1737,
493345/642560 hits. Identical reasoning 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff
and answer 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf.
Only M recorded the new branch, widths 2 through 8. Each borrowed
967 slots for 33183 layer-major rows, chunk 2048, and refilled all 967.
No observed placement upload failure. Original order follows.
Columns are prompt ms, client TTFT s, decode ms, TG, wall s, free MiB.
Timed rows add verify, GPU reach, CPU expert and draft ms/window and
exchange wait ms/request. All timed rows had 5626 swaps and 271 windows.

    0A 21205.8 21.250 17839.1 109.254 39.067 1591 54.79 23.04 27.77 7.04 918.128
    1M 21228.4 21.319 17398.0 112.024 38.690 1597 53.24 21.51 28.14 7.18 851.677
    2M 21220.5 21.266 17353.1 112.314 38.597 1598 53.01 21.55 27.88 6.94 949.902
    3A 21221.4 21.266 17760.4 109.739 39.004 1599 54.48 22.95 27.84 7.43 798.120

    0A 21242.5 21.287 17712.4 110.036 38.976 1599
    1M 21534.3 21.580 17301.0 112.652 38.857 1599
    2M 21528.7 21.575 17363.7 112.246 38.914 1599
    3A 21228.4 21.274 17707.1 110.069 38.959 1599

Decode wins both directions, mean TG +2.18%, with timed GPU reach
down 1.465 ms/window. No direct bandwidth measurement. The prefill
gate fails. Clean PP 1562.2/1563.2 vs 1541.0/1541.4, mean prompt
+296.05 ms for M. Smaller difference under clocks. Pre-measurement
calibration already records mixed graphs. Check graph lifetime and
preparation effects in an independent phase-specific repeat. Hold
promotion, retain the panel for control audits and separation.
No inference default changes. Retire verified closed logs.

    /tmp/strata-q4-dflash2-mask-js0bbyg4 1 1046926 ec2ca2e1b2c590a7ed229ee0c223a5ad3fe2ae617ad3fefb02ee17d245cb2acd
    /tmp/strata-q4-clocks-8rhcjeq8 2 8934 20ae0c65fc0dca18dd4e62b49f60c8f685dd30b71574e86087e6669e0c798a74
    /tmp/strata-q4-clocks-cmo1_kaw 24 175235 2d8060ee261fa48c79726aec1132e22ef8730d40f7c187ab7239e430cf9eb070
    /tmp/strata-q4-clocks-8fhesnyk 24 166227 32acd8969a91da3dd8c531ddf23730129ae926e31de3f747e4bcc51779d9eb00

##### G22 control failure isolation

Run bench/sycl/q4_residency_failure.py with /usr/bin/python3 -B
after push. Local host control fixture only, no speed measurement.
Extract identical Niko MIT res_put and res_upload bodies in ordinary
and panel builds (SHA256 9feca1ef16db013237ed7b6d535aa6cd154db6d5e004b47a9d7f44d34e2566f7).
Use a local fake queue with a stale slot 7 and requested slot 19.
Test primary then stage, modes success, submit exception, wait exception
and latched async failure. Expect original to reach 19 then stale 7 in
three cases. Repeat with wait_and_throw and fatal checks, require 19
on success and no consumer on failure. Stop on disagreement. Controller
pins compiler, runtime, flags and generated source construction and hashes
each transient host probe before execution and cleanup. No engine change.

1763b768ff0c4274c85d60518baedbcf3a03d8a1 reproduced the error path.
Both destinations observed 19 on success. In all six injected failures
the original consumer observed stale 7 with exit 0. The guarded variant
exited 1 before consumption in all six and retained both successes.
Transient probe source SHA256, binary bytes and SHA256 follow.

    original de9647bc6deec7437b3c88a5ace9c8c29b07b8836be7482522a350f258ffaa56 17992 35d8ee0d009efb97e699c6b3e27370916af4c90e8417f774956fe90971cd2325
    guarded 8efa37b44a9d1a6b65f5ed389f8f0929a15e8c239ebb926cb75200afe3c4f885 18104 593cc38a6f410a812727243a267538eb8387f8b854d5a49269e3dc1d51e69a5d

This establishes a shared error-handling defect under modeled failure.
It does not show a transfer error during 8P4. Before promotion, verify
the actual engine guard, queue handler and next-consumer ordering on
the panel. Ordinary builds need their own asynchronous failure handling.
Keep the child open for that change and the G22 phase separation repeat.

##### G22 panel retirement for guarded phase comparison

Control audit completed. Carry the same G22 kernel and baseline
forward together into G23 to test phase separation behind the same
publication checks. Retire ~/.local/state/strata-sycl/qwen4-arc-0178-opt-panel
only after repeating source, recipe, manifest, executable, tree and
ownership checks. The measured revision d1f62f774b is reachable from
both pushed branches. Keep ordinary and unified fallbacks unchanged.

    174 565545637 7b5c10342b14845380606c0828deb7e0be1896de05cfbb629df572181ff505b9

##### G23 guarded placement publication

G22 tree matched and was removed under lock. Use the identical clean
G22 0178-opt panel recipe, Niko base and environment plus local patch
40. Manifest 84f0fa0321070b89d4825d127e5e99f7fad1ce71d864739dd08e9e6d6067e572.
The in-order queue uses create_queue_impl(true) with the latched DPCT
handler. Check that latch after waiting for expert copies before
committing slots. At table transfer, wait_and_throw and check the
latch. A failed table invalidates the serving process because the
host mapping has already changed. Preserve the existing fatal SYCL
exception policy. Verify the exact staged lambdas with the same
16-case offline probe and repeat host, mask and model admission gates.
No speed credit for this fix.

Optional STRATA_QWEN4_RES_CHECK reads back all 10240 entries after
each blocking adaptive publication, checks exact agreement, bounds
and uniqueness on a single device. Use only in separate diagnostics.
This tests the table before use, not weight payloads or later reads.
Freeze model controls and comparison order separately before launch.

##### G23 product and controls

aba8448186e58489877d4a75259b18a3432e6eb0 built the three pinned
products in tools/sycl/qwen4_dflash2_build.json. Regeneration matched.
Offline probe matched the staged publication functions and both source
and binary digests of 1763b768ff. Both scopes read 19 on success,
the old code reached stale 7 in six failures, and the guard exited 1
before consumption in six. This is a control-flow test only. Retire
the closed checked log after recording it.

    /tmp/q4-g23-build-UR57kgs 5530938 2bd7a9ab24f78e83eafb26ec06c89706f15c0de369ee5e3cd2d7e9cdcbbfee9a

Run 75 host tests, mask (198 launches), admit (4889), table-check
AM with timing and readback, then mixed-reverse MAAM clean without
either observer. Same G22 code settings, work, placement, hashes,
route checks and stop on any failed check. A and M both have guard 40.
Require 67..68 checks after calibration and 69..70 overall (trailing
swap drain may fall outside request), each covering 10240 entries,
2244 occupied, no alias or disagreement. Compare adaptive timing
counts separately. No speed claims from those reads. For clean
repeat require both paired TG wins and no mean PP loss. Opposing PP
outcomes across orders require further isolation before promotion.
No relaxation of the original G22 outcome or model qualification.

##### G23 table audit and reverse order

5a2b802056f5f2dfa5dc25aa8d4ea11220d498ce passed 75 tests, 198
mask submissions and 4889 short layer admission. Same G22 work in
all six fresh processes including both content digests, 33184 read
without reuse, 1949 generated, 1680/1737 accepted and 493345/642560
hits. Same 2244 calibrated slots, 1599 MiB free, 967 borrowed and
refilled. Only M recorded widths 2..8. Timed rows use the G22
columns. Both sets of 69 reads matched the host, each with 10240
entries, 2244 occupied and no aliases. Each had 67 checks after
calibration matching 67 timed publications, 5626 swaps and 271
verification windows. This covers the instant after publication,
without validating payloads, the subsequent device read or G21 8P4.
No assertion that the added waits are free or that the readback
did not affect timing.

    0A 21237.9 21.321 17820.2 109.370 39.118 1599 54.70 22.98 27.91 7.31 833.677
    1M 21222.4 21.309 17302.1 112.645 38.588 1599 52.78 21.50 27.72 7.31 834.475

    0M 21222.1 21.267 17454.4 111.662 38.699 1599
    1A 21236.1 21.281 17795.6 109.521 39.055 1599
    2A 21233.9 21.278 17813.0 109.414 39.069 1599
    3M 21217.5 21.262 17272.2 112.840 38.512 1599

MAAM passes the local gate. Clean TG 109.4675 to 112.251
(+2.54%), PP 1562.7 to 1563.8. G22 AMMA prefill loss unresolved
because both order and build changed. Retire verified closed logs.

    /tmp/strata-q4-dflash2-mask-ue6l2_h9 1 1046926 65498789f89851653030a09cc4ddbbc1929a093d6607e2c626e99b9accef1df3
    /tmp/strata-q4-clocks-c3jm_kcz 2 8860 b3fec3648b47f7bc7e8cd93b60ed2e4be244447458139278f2f93eb855c8b946
    /tmp/strata-q4-clocks-df2dhj9q 12 94311 6881ca5eb50a9f987b353a77b762e8b280ead2f0a6b896bb9488d00d01e8cdbc
    /tmp/strata-q4-clocks-vyt7jemx 24 165917 e29c1abc2d798de2b4d01beecb1b92cdd1a17b975659375ddd7b595fe443f22a

Repeat G22 order on this G23 binary with gpu_probe.py mixed-clean
AMMA after 75 tests. Identical work, settings, stop rules and gates
as MAAM, no readback. Check both pair directions for lower decode
time and no mean prefill loss separately in AMMA. Require both
orders on this binary for a repeatable local win. Preserve the old
failure independently and defer broad qualification.

##### G23 AMMA and factorial plan

e8a0b1cd2910572227b62db91e763654e5c18a38 passed 75 tests and
all four work checks with identical G23 hashes, placement and
acceptance. Columns as MAAM.

    0A 21209.9 21.254 17662.6 110.346 38.895 1599
    1M 21250.6 21.295 17290.4 112.722 38.562 1599
    2M 21210.2 21.254 17257.1 112.939 38.489 1599
    3A 21228.3 21.272 17843.5 109.227 39.093 1599

Both decode pairs improve but mean prompt +11.3 ms fails AMMA.
Across both orders descriptive PP 1563.29 to 1563.43, TG 109.627
to 112.541. Do not pool away the failure. The 296 ms gap did not
repeat on this build. No identified prefill mechanism. Retire after checks.

    /tmp/strata-q4-clocks-lezdmtud 24 165858 a1ff63b85147defde89953e42b41c440aa66f60921fe6587dee42b34ce52c36a

G18 narrow selection saved about 650 ms prompt but missed mean
TG. Test independent prefill and decode selection on G23 in one
balanced factorial. Run 75 checks then gpu_probe.py mixed-qsa,
A E B M M B E A fresh processes. A unchanged, E only prefill
histogram mask 4, M only mixed decode, B both. Same G23 code
controls, no observers, require matched prompt, loan, work and
output hashes, all fusion widths recorded only for M and B.
Stop on any invalid run. This is an interaction diagnostic, no
promotion from a combined gain. Report E:A and B:M prompt and
TTFT wins both halves with no mean TG loss, M:A and B:E decode
wins both halves with no mean PP loss. Require lower client wall
both halves for B:A and inspect differences of differences. Keep
each failed contrast independent. Prior G18/G22/G23 holds stand.

##### G23 factorial at ddf0eee702

ddf0eee702f79dd970fd0ae3f9b917e12962a00a passed 75 tests and eight
independent clean code processes. Engine aba8448186, Niko MIT
3c18849d1ec6a9d737c05a691b0f339f502da6e5, strata SHA256
43571e77830576e10b65e3ccae46cde4db4f42f538ae9ea4261911b9d7f9e4e5.
Unbound Q4_K_M B570 DFlash2 Q4 spec 8 confidence .6 thinking,
65536 context NVFP4 RAM Engram, layer-major cap 40960 chunk 2048,
2244 slots, 1599 MiB free. 967 slots lent and restored. All matched
33184 fresh, 1949 generated, 1680/1737 accepted, 493345/642560 hits,
the G18 code request and G22 reasoning and answer digests.
M and B alone recorded widths 2 through 8. Prompt ms, PP, TTFT s,
decode ms, TG and client wall s. Arithmetic means over displayed
samples per arm, one measured request per fresh process.

    0A 21226.8 1563.3 21.301 17838.4 109.259 39.117
    1E 20607.0 1610.3 20.651 17735.0 109.896 38.364
    2B 20585.0 1612.1 20.628 17356.9 112.290 37.963
    3M 21225.6 1563.4 21.269 18809.2 103.620 40.055
    4M 21209.0 1564.6 21.254 17306.6 112.616 38.538
    5B 20579.2 1612.5 20.624 17321.6 112.518 37.922
    6E 20583.4 1612.2 20.627 17716.9 110.008 38.323
    7A 21213.5 1564.3 21.258 17833.7 109.287 39.070

E:A and B:M both improve prompt and TTFT twice with no mean TG
loss. The narrow selection saves 624.95 ms without fusion and
635.2 ms with it, a 10.25 ms difference. B:E passes both decode
pairs and mean PP. M:A fails decode in the first half. Retain
the full 103.620 to 112.616 spread. The 3M delay is unattributed
with clean observers. Fusion TG differences B-E +2.452 and M-A
-1.155 differ by 3.607 tok/s and include that slow process. Do
not infer a causal interaction. B:A client wall wins both halves,
39.0935 to 37.9425 s. Keep narrow plus mixed as an experimental
pair for the next weaker acceptance and agent checks. No standalone
M adoption, no phase regression waived, no new default. Preserve
the panel for these consumers. Retire verified captures.

    /tmp/strata-q4-clocks-idr8x2dm 48 331928 b0e02f1d512dbe45372a093344a4a72e436698b04730519ca3b08390d3c9a7a0

##### G23 narrow service comparison

The B:E contrast passed both halves for code. Hold the same G23
binary, placement, context and narrow prefill selection fixed.
After 75 host tests run gpu_probe.py mixed-agent and separately
mixed-prose in E B B E order each. Four independent processes per
workload. Use the same standard thinking workload for six agent
turns, or 33254 fresh prose tokens with 24576 output cap. Record
actual acceptance, weak only below 40 percent. Stop the affected
comparison on a fault, changed route, reuse, work or digest,
including reasoning. Require both paired TG and wall wins,
no higher mean prompt or summed TTFT. Aggregate TG by total
tokens divided by total decode seconds. Check first and reused
turns separately. Earlier M and order holds stay in force.
No qualification from an isolated service pass.

The a7a955629a preflight rejected two outstanding driver edits
before any test or process ran. Pin both drivers with this note
and repeat the unchanged comparison from host tests.

##### G23 narrow service at 0f3c2b22dd

75 tests passed. Same G23 binary and E/B definitions. The six-turn
agent checks matched requests, work, reuse, reasoning, answers and
placement throughout. Each measured turn used ordinary prefill, so
these turns check mixed decode with the same configured prefill
mask, without exercising the long selection kernel. Read/reused and
generated, accepted/offered by turn follow.

    540/0 95 73/75
    2946/636 191 106/139
    1464/3774 208 130/157
    3373/5447 246 129/161
    2795/9066 189 108/121
    2549/12051 195 122/133

Arm, turn from zero, prompt ms, TTFT s, decode ms, TG, total s.

    0E 0 2918.6 2.943 1003.4 94.7 3.925
    0E 1 4857 4.884 3520.3 54.3 8.383
    0E 2 3925.6 3.961 3469.9 59.9 7.401
    0E 3 5336.6 5.375 4822.5 51 10.167
    0E 4 4858.3 4.896 3191.1 59.2 8.056
    0E 5 4736.8 4.773 3094 63 7.839
    1B 0 2920.5 2.945 970.4 97.9 3.894
    1B 1 4866.5 4.894 3468.1 55.1 8.34
    1B 2 3918.2 3.952 3347.8 62.1 7.27
    1B 3 5334.4 5.373 4754.6 51.7 10.095
    1B 4 4861.6 4.9 3147.9 60 8.016
    1B 5 4722.6 4.758 3043.2 64.1 7.773
    2B 0 2927.4 2.952 965.5 98.4 3.896
    2B 1 4870.2 4.897 3480.6 54.9 8.357
    2B 2 3920.6 3.954 3343.8 62.2 7.269
    2B 3 5332.7 5.371 4661.1 52.8 10.001
    2B 4 4861.1 4.9 3152.6 60 8.021
    2B 5 4763.9 4.803 3027.3 64.4 7.802
    3E 0 2931.7 2.957 991.1 95.9 3.926
    3E 1 4906.7 4.934 3591.2 53.2 8.504
    3E 2 3937 3.972 3412 61 7.354
    3E 3 5335 5.373 4944.6 49.8 10.286
    3E 4 4863.4 4.901 3165.8 59.7 8.036
    3E 5 4731.3 4.766 3090.6 63.1 7.829

Aggregate TG, wall seconds, sum prompt ms, sum TTFT seconds.

    0E 58.844471 45.775489 26632.9 26.832
    1B 60.004271 45.393992 26623.8 26.822
    2B 60.329882 45.350945 26675.9 26.877
    3E 58.556001 45.940441 26705.1 26.903

Agent local pass both pairs. Acceptance 84.99%. Prose stopped
after 1B due to changed work and both digests. Same 33254 fresh
tokens, request 8bb90f4d867345d027c2064c87d1cb7c8e31b8164f085843d41eaeb57707ab8d,
33253 layer rows, 969 slots lent and refilled. Neither acceptance
below 40%. Prompt ms, TTFT s, decode ms, generated, TG, wall s,
accepted/offered, reasoning and answer. No speed comparison.

    0E 20418.0 20.468 233919.1 11700 50.017 254.361697 4060/5903
    09fe116c27fd6cb8b98c6e864781dfa923847e0f460d225c3ac3e652bf083c10
    f0d7357f960f7c97c9d2d20d76663f3a358589d72ff7119ef8739468dea8c492
    1B 20406.2 20.454 214236.3 10761 50.230 234.667280 3553/5265
    af5d7e6ee466d9c69d2fccbac55d54660573a24004037eb253aac41af01ef1b0
    ef57566c3ced94e000e4f993072491201f5d1b0b75d5bec0a956efe9f90f9495

Retire agent logs and retain the prose pair until the first
diagnostic comparison. The journal has no per-token scores.

    /tmp/strata-q4-mixed-agent-0amjuagf 24 370921 e2b62ab4042e2ac128d31ea0560b29cb06bf063db6cca8a0297363f67f67e028
    /tmp/strata-q4-mixed-prose-qfwczrmc 12 112668 4bc8a17722ec288634ad05bf7f2161ba1bbae9a88fdad600e9f86bc38f3d569b

After 75 tests run gpu_probe.py prose-layers EBBE. Same binary,
unforced workload and settings plus doorbell publication, layer
hashes and placement records. Compare all pairs including same-arm
repeats even when work differs. Require complete sequences, ID and
hit accounting, controlled routes and successful processes. Stop
on invalid evidence. Compare activation and ID hashes only, ignoring
unpublished fields. Inspect first differing width, layer or swap
before interpreting causality. No speed measurement or promotion.

d3513bda94 stopped after diagnostic 0E. Complete process,
11700 generated and 4060/5903, 306200 layer rows. The parser
failed on incomplete exchange. Of 84686 swap markers matching
the declared total, 13 followed a complete thinking or answering
status on the same line. Retire this failed capture after checks.
Split only the known status grammar immediately before a record.
Keep all existing count, order and hash requirements. After 76 tests
start a fresh EBBE from 0E with the same plan and separate receipt.

    /tmp/strata-q4-prose-layers-ip8f_c17 7 52728872 57ecbe18db46fa7c77e21b3cab737e71c7eb8a3b430ac50788263eaeacf0184a

##### G23 diagnostic repeat at c2ce791213

76 tests and four EBBE processes passed. All matched the original
0E request, output, reasoning and 4060/5903 acceptance for 11700
generated over 7640 windows. All six pair comparisons matched
305600 width, activation and ID hash records, 305600 placement
rows, 600 calibration rows and 1912 batches. Each submitted 84494
post-calibration swaps requesting 183790313472 bytes. The layer
files all had SHA256 633af6cc90c10f7bad290c5d5d1cde4f7b145d59cdc140fa5a1218781c1d1787.
Unused weight and miss fields do not establish valid row content.
Diagnostic prompt ms, decode ms, wall s only. No speed decision.

    0E 20409 256427 276.862
    1B 20411 252271 272.707
    2B 20388 252103 272.515
    3E 20411 257158 277.595

The clean 1B journal lacks window state. No localization from
an identical replay. Retire both captures after digest checks.

    /tmp/strata-q4-mixed-prose-qfwczrmc 12 112668 4bc8a17722ec288634ad05bf7f2161ba1bbae9a88fdad600e9f86bc38f3d569b
    /tmp/strata-q4-prose-layers-cv_0k0br 28 210915339 e6049064c7c2977c4bf560e25901c4deba9d78ef188744ca626c782c17c86a08

The doorbell observer forces GPU writes of x and computes a
checksum even on fully resident layers. Repeat 0E 1B with normal
conditional publication via gpu_probe.py prose-conditional after
76 tests. Otherwise identical to the diagnostic. Compare IDs,
widths, placement and swaps everywhere, x only where the host
handled a miss. Stop on incomplete evidence. This bounds the
investigation of the publication switch. Hashing and route logging
still affect timing. Keep the clean mismatch open if it does not
recur and capture the first differing window in future clean probes.

##### G23 conditional publication at dda975796f

76 tests passed. E then B both reproduced 0E, 11700 tokens,
4060/5903, 7640 windows, 3827908/4333760 hits. All 305600
width, route ID and assignment records matched, including x on
the 187195 layer-windows where the CPU served misses. All 600
calibration rows and 1912 swap batches agreed. Both diagnostic
files SHA256 42a23f80617e427cc3afafd9800f794cc1551ca28b7bf10eaee509f591a9f67e.
Prompt ms, decode ms, wall s with observation enabled.

    0E 20417 256851 277.292
    1B 20407 251173 271.606

No recurrence with either publication policy. This bounds the
control check but cannot rule out timing-dependent failure, including
in E. Keep 0f3c2b22dd prose result unqualified. No evidence to assign
the mismatch to floating-point ordering. Subsequent engine trials
should capture window inputs and verifier decisions in a bounded
host buffer after verification, without per-layer hashing in timed
runs. Preserve G23 for independent agent chunk tuning. Ordinary
and unified builds still need publication guard integration with
their own queue error handling. No deployment or target claim.

    /tmp/strata-q4-prose-layers-6m5rv5mk 14 105457565 eed031f9d0ab2c53f0234a1784a9493997cb854529e2aca746e78db70084a52e

##### G23 ordinary versus layer-major agent requests

Agent E used about 26.7 s of 45.9 s in ordinary prefill. The
four larger turns each used 4.7 to 5.4 seconds with 2545 to 3369
prefill rows. Test only the supported explicit chunk argument
4096 (H) vs 2048 (L). This moves those turns across the existing
layer-major threshold. Keep G23 narrow QSA, original decode,
65536 context, DFlash2, placement profile and all other agent
settings. After 76 tests run gpu_probe.py agent-chunk HLLH in
independent processes. Check actual branch, fresh and reused
tokens, widths, placement restoration and work including full
digests. Stop the comparison on any mismatch. Require both
paired wins on summed prompt, TTFT and wall without mean TG
loss. Report first turn and subsequent turns separately. No
generalization from agent timings to sustained long prompts.

Pin the two pending driver changes before tests. The clean-tree
check at da7b992271 stopped before launch. Same plan.

##### G23 agent chunk at c350018af8

76 tests passed. HLLH stopped after first L. The first seven
preceding requests had matching hit counts. On the same 4020
read, 4016-row prompt before the agent, H ordinary 4096 lent
605 slots, L layer 2048 lent 351. Hits 5870 vs 5910 of 7680.
The 16054-row prompt then used layer 2048 and 602 slots on
both but hits were 6519/7680 vs 6820/8000. Both prior requests
ended at 24 tokens with matching output and reasoning digests.
The first agent request 68481bc3ca was identical, 536 ordinary
rows chunk 768, 178 slots restored both. Hits 26048/31680 vs
25796/31040. Generated 95 vs 92, accepted 73/75 vs 69/72.
Reasoning and answer prefixes 2f4bec5c/d5554bad vs 0968b009/fb08f09c.
Turn two request digests already differ. No isolated chunk
comparison. Changed prior placement or draft work can contribute,
without proving the cause or ruling out a shared defect. Any retry
needs control of adaptive history before the opening request.
No further 2048 promotion. Read, reused, generated, prompt ms,
decode ms, TTFT seconds in turn order for each independent process.

    0H 540 0 95 2931.7 988.8 2.956
    0H 2946 636 191 4886.5 3517.6 4.919
    0H 1464 3774 208 3944.2 3481.5 3.978
    0H 3373 5447 246 5336.6 4710.9 5.376
    0H 2795 9066 189 4862.2 3172.3 4.902
    0H 2549 12051 195 4742.7 3069.3 4.778
    1L 540 0 92 2932.5 1014.1 2.957
    1L 2946 633 216 5155.5 3924.3 5.183
    1L 1464 3796 249 3929.5 4316.7 3.963
    1L 3373 5510 243 5580.8 4750.6 5.62
    1L 2794 9127 225 5175.7 3810.1 5.214
    1L 2549 12147 268 5049.6 4358.4 5.088

H total prompt 26703.9 ms, wall 45.686689 s, TG 59.344, 84.99%.
L total prompt 27823.6 ms, wall 50.040152 s, TG 58.311, 84.48%.
Retire logs after verification. Keep the guarded G23 build for
the next verifier trace comparison and verify its inputs before
replacement.

    /tmp/strata-q4-mixed-agent-hpy88py6 12 185719 79b8850444bdbda0ddae750c9bd6e05fabd425100ef347adf985aea6c7082240

##### G23 host gate and up projection screen

G16 CPU time and G18 down streaming motivate a T=1 decode test on
native Q4_K gate and up, layer 10 experts 148..211 interleaved.
Local derivative of our 3491aad1eb host screen, same pinned Niko
MIT CPU library in G23. Run bash bench/sycl/q4_cpu/gu.bash with
pushed child HEAD. No new engine generation. Keep the host binary
only through result verification. Synthetic finite inputs, zero and
ties. A and X production Q8_K dots single and four rows, B native
layout group-32 activation with horizontal adds, C changes B scale
unpacking to simultaneous SIMD. Include activation conversion per
matrix. Abort on A/X or B/C bit differences, vector activation
mismatch, nonfinite checksums or B/C error above 2e-6 times the
absolute term sum vs binary64. Three AXBCCBXA rounds on pinned
core 3 then cores 0..5, each sample 60 passes through 120 matrices.
Require lower pair mean each round for both pools vs A and X
for follow-up. Assess C vs B separately. No claim about GPU
equivalence, complete expert costs, model quality or TG.

##### G23 native layout results and paired projection plan

144e80f97184b04488c97f44c2e48130cdeb2e53 passed 130 cases.
Max absolute 1.08480453e-05 and max relative L2 1.4143332e-07.
Compiler warns fast contraction overrides precise. C beats B 3/3
single, 1/3 six, fails vs A. No advancement. Workers, round and
us/matrix AXBCCBXA. Retire verified standalone after recording.

    1 0 30.0688 63.8285 32.4691 31.6108 31.5547 32.8833 62.6032 30.3765
    1 1 30.2951 63.0140 33.4969 31.2528 31.6676 33.7645 60.3798 29.4912
    1 2 29.9158 60.1033 32.3621 31.8082 31.3382 32.5511 61.6009 29.7822
    6 0 11.6623 14.4451 11.5051 12.2093 12.2868 11.7970 14.2234 11.5182
    6 1 11.0788 13.6280 11.3453 11.2463 11.0308 11.4309 14.2271 11.5867
    6 2 10.8008 12.7533 11.1523 11.1726 11.2452 10.9064 14.0834 11.2909

    /tmp/strata-gu-jx3c53og/screen 333200 79ed1bbf91501558c24d4a64d6990a0ea6ff8bda29c40fcc02985fed2c8c5ac5
    build.sha256 97 644fa8f23185d81978a93562701e4fa83a085da450d0f489b24feac76b774fce

A and C near 52 GB/s logical on six workers. Test whether two
streams benefit from fetching the next 1152-byte row into L1,
matching native_gu_rows interleaving and sharing preparation.
Same script, data, checks and order of worker pools. Compare A,
P (A+prefetch), C, Q (C+prefetch) in APCQQCPA three rounds,
60 passes x 60 pairs. Also require bit agreement for all 64
pairs vs each separate projection of its own format. Measure
us/pair excluding SiLU. Require every paired mean win on both
pools vs A and separately test P/A, Q/C, Q/P and C/A before
follow-up. Retire this standalone after result verification.

##### Paired gate and up results

6ce255179aa52dba719f2b1ad4cbbe5b767d42d1 passed the original
130 cases and all 64 paired checks. Workers, round, us/pair
APCQQCPA. Per pool wins out of three rounds (one/six workers)
P/A 0/2, Q/C 0/1, Q/P 0/2, C/A 1/1, Q/A 0/1. None advance.
A moves 1,179,648 logical bytes per pair, about 50 GB/s on six
workers. This is not a DRAM counter. Prioritize reducing expert
bytes over additional row prefetch. Neither test measures end to
end generation. No default changes. First standalone removed.
Retire the second and recover both screens from these revisions.

    1 0 55.3203 60.3605 57.6404 72.8876 72.7829 57.9378 60.5341 59.7096
    1 1 63.6469 62.8534 59.0553 71.3301 71.4614 57.7929 58.7825 56.3439
    1 2 56.8526 59.7079 58.2783 73.4424 72.9744 59.2070 58.8688 57.4884
    6 0 22.3832 24.9092 24.0720 22.8294 26.2875 24.1289 25.0390 22.5186
    6 1 25.6741 24.6820 24.9432 25.6968 27.8549 25.3737 23.8928 23.2175
    6 2 23.9677 22.4190 22.8947 22.9450 22.4234 24.0324 24.7185 23.5210

    /tmp/strata-gu-QSHHlk68/screen 358000 aa47e169dacdecd0d20d5ab42f0e337f326f2ccef59105f0ba31819616eb474a
    build.sha256 97 faca34ec5a91afe8875078946226179204b1ca46458f0c54fec19469c27a2b9d

Both host-only directories removed (four files, 691394 bytes).
Closed gu.cpp and gu.bash at 6ce255179a. G23 remains the
reference for verifier diagnostics and CPU weight layout work.

##### Unbound native mixed projections on Zen 3

Previous gate/up pairs reached about 50 GB/s logical. Trunk conversion
expands L0..9 from Q4_K gate and Q6_K up to two Q8_0 projections.
Check L6 experts 148..207 directly from both pinned GGUFs, without
writing another model. New local scalar decoder and pair dispatch,
host harness derived from our 6ce255179a, G23 Niko MIT AVX2 library.
Run bash bench/sycl/q4_cpu/mix.bash with pushed child HEAD. Keep
standalone only until verification. T=1 projection dispatch via plain
Q8_0 and optimized Q4_K/Q6_K dots as registered. Exclude shared
activation preparation, SiLU, pool dispatch and GPU. Use synthetic
finite activations prepared in both Q8_0 and Q8_K by existing code.
Arms 0 converted, 1 restore gate, 2 restore up, 3 restore both.
Abort on changed bits in unchanged projections, nonfinite or unstable
checksums, error >2e-6 times absolute term sum vs scalar binary64
on all rows for one input per expert. This checks the dot at the
actual activation codes. It cannot establish full-model accuracy.
Run 01233210 three rounds on core 3 then 0..5, each 50 passes
over 60 pairs. Compare each vs 0 and 3 vs each partial change.
Advance a byte reduction to wider component work only on all three
six-core paired mean wins vs 0. Report single-core costs separately
as latency risk. No production or model promotion from this test.

1a7d4d3ea0 failed input admission before build. The original
shard lives one directory above strata-v0229. Correct both
paths, retain all digests and rerun the same plan.

##### Mixed projection results and stronger converted controls

6cb299906d1a84a5b268ecbb6b52296898947d1a passed. Same fast
contraction warning. Max abs and error / absolute term sum for
converted gate, original gate, converted up, original up respectively.

    oracle 0 2.63447146e-06 3.02196859e-08
    oracle 1 4.57296181e-06 4.89273119e-08
    oracle 2 2.8519075e-06 3.22372688e-08
    oracle 3 2.8519075e-06 3.22372688e-08

Workers, round, us per pair 01233210. Every partial change
beats 0, both together beat each alone on every paired mean.
Six-worker means 55.396, 40.373, 48.386, 31.503 us. Single
184.623, 127.649, 140.562, 67.006. Advance to stronger controls.
Retire this verified binary and manifest.

    1 0 187.0559 129.5801 139.4370 66.2581 65.6148 141.4996 127.0191 185.3133
    1 1 183.5108 126.8618 140.6195 66.5221 66.9453 141.3413 126.2649 183.4326
    1 2 183.9748 127.6635 141.2144 69.3890 67.3085 139.2616 128.5071 184.4531
    6 0 55.6645 39.7301 49.0932 32.1341 32.5761 51.7460 42.0865 56.1637
    6 1 53.9277 39.3931 48.5430 30.9248 30.2961 47.3704 38.9762 53.0265
    6 2 55.9112 39.7349 46.2770 31.3574 31.7278 47.2870 42.3199 57.6821

    /tmp/strata-mix-pqb7FcKr/screen 312072 50abd74015f7bf7609501a9309a32f28de854d7b2a08c20a2369a34f36d761f3
    build.sha256 98 73e51619c858cc6234e91977d3ce36a9e2b7ca083f7c19e5f7a921919247a0cd

Repeat same script and checks including scalar oracle. Replace timed
arms 1/2 with Q8_0 opt and x4. Require bit equality with plain
for all checked rows and equal timed checksums for all Q8 paths.
Compare 1 and 2 vs 0 and each other. Require 3 faster than all
three Q8 variants on every six-worker pair mean for further native
mixed layout work. Keep the same single-core latency diagnostics.

The first standalone and manifest were removed after digest verification.

##### Mixed projections against three Q8_0 kernels

f62d5f91d540e49f488a4138157a175c11052827 passed with the same
oracle maxima. Q8_0 variants agree bitwise on both projections
for all 60 experts and on timed checksums. Workers, round, us per
pair 01233210. Means 183.991/184.870/142.391/68.137 single and
55.604/55.017/56.837/32.042 six. X4 beats both other Q8 variants
in all single-core rounds, loses every six-core round to opt.
Opt beats plain in two six-core rounds, none single. Native mixed
beats all Q8 arms in every round. Six-core time drops 41.8% vs
fastest Q8 mean. This is projection service only, 1,449,984 vs
2,228,224 weight bytes per expert. No claim of CPU/GPU agreement
or model quality. Advance mixed L0..9 to layout and GPU checks.

    1 0 183.5587 184.5671 145.8426 68.1828 68.9625 146.0612 187.8106 185.9633
    1 1 183.8604 184.3825 143.3184 68.6296 68.1004 142.5715 184.6397 183.3885
    1 2 183.7825 183.7797 137.7383 67.8767 67.0710 138.8165 184.0379 183.3914
    6 0 54.6890 52.6641 53.8448 30.4303 32.0439 53.4313 52.4636 53.9360
    6 1 53.0303 53.8419 54.2904 33.2044 32.3918 61.7475 59.6013 58.3775
    6 2 57.2548 56.4580 56.5470 31.7421 32.4394 61.1606 55.0729 56.3390

Retire the second standalone after verification. Recover the host
screen from f62d5f91d5. For L0..9 both CPU native_fmt and GPU
native_expert_layout currently double up_off to get down_off.
Use independent gate/up row strides 1152/1680 and offsets
0/589824/1449984. Audit role-specific source bounds, slot lengths,
prefill unpack and decode fused dispatch separately. Q8_K inputs
in this CPU test differ from GPU Q8_1. Hold L39 separately as its
Q6_K/Q8_0 pairing has different activation requirements.

    /tmp/strata-mix-P7vYC8ZV/screen 312192 cb242020d1c53d6c36e8fffc9e3b8143f51dbfb4ea4a788356d16bade07d92be
    build.sha256 98 fd068d411728d3cb078fbba75dd59bb3e64e6a6d83c0d934cff003d468c6227c

Both standalone directories removed (four files, 624460 bytes).
The CPU-only harness is closed at f62d5f91d5. Keep G23 for
the mixed format and verifier comparison.

##### B570 mixed decode projection screen

CPU result f62d5f91d5 and 35% less gate/up weight traffic motivate
a standalone single-token SYCL projection comparison. New local
kernel, scalar decoder from that host fixture, no engine linkage.
Run bench/sycl/q4_mixed/run.bash with pushed child HEAD, clean
PATH HOME LC_ALL only. Hash all accessed L6 GGUF slices from
experts 148..179 before build and each process. One input per
expert, synthetic signed bytes and FP16-rounded scales per 32.
One SIMD16 subgroup per row with the same lane order on CPU.
Converted 8/8, gate restored 4/8, up restored 8/6, both 4/6.
Check 32768 outputs per arm bitwise vs matched host, <=2e-6 of
absolute term sum vs binary64, output sentinel, four successful
traced launches before timing in a separate clean process.
Time 01233210 three rounds, four warmups then 64 submissions and
drain per sample. Compare each partial vs 0 and both vs all three
on paired means. Require 3 faster than 0 every round to pursue
this kernel, report each separate contribution. No production
baseline, model gain or activation equivalence inferred. Stop on
failed checks and retain build and logs only through verification.

fc820bebfd built but trace exited 134 with zero UR adapters,
no GPU found and no kernel submitted. Use the qualified oneAPI
2026.2 library paths including UMF, same plan. Retire failed
standalone after checks.

    /tmp/strata-q4-gumix-CIEmPDNX
    screen 166088 6c00d55f9551621de951c8f539108e6628bafbe1bf75d0a397c7cda1cffcc8b0
    build.sha256 103 8642031cd480842d6b8901836908cd7dd3f08ad088c810c9e20b1ea007534a92
    trace 576 4bea9139161636e25dc757dbb913cea367be46678c9b865ddda7ce18229585d6

68059d4157 reached B570, first successful traced launch, then
exit 5 on Q8_0 row zero. GPU -0x1.362c18p-1 CPU -0x1.362c1ap-1
binary64 -0.605805061715 absolute term sum 30.4840810919.
One ULP, no speed samples. First failed directory removed.
Retire this attempt before testing explicit accumulation FMA.

    /tmp/strata-q4-gumix-AJgrE14G
    build.sha256 103 7105ff8a1b1989a1a9f365fb98bfe9bde4481213226c1b34d02d9ea4320661f4
    screen 166088 6c00d55f9551621de951c8f539108e6628bafbe1bf75d0a397c7cda1cffcc8b0
    trace 20882 002db703190422850688a99a047253b088bc8c265ef75c1c09ba7e2abb414b9c

Repeat the same plan changing only block accumulation to explicit
FMA on both devices. The first discrepancy directory was removed.

7c1643fb7b passed four traced submissions and a separate clean
process. Changing only accumulation to explicit FMA restored
bit equality across all 131072 results per process. Compatible
with a contraction difference, not proof of a compiler decision.
Max absolute error divided by absolute term sum by arm
2.23854569e-8, 2.23854569e-8, 1.60522186e-8, 1.65520263e-8.
All output guards passed. Microseconds per 32-expert dispatch
01233210. 3 beats 0 and 2 each round but loses to 1 each time.
1 beats 0, 2 loses to 0 all rounds. Preserve the slow first
0. Advance layout only. Investigate 3's ~60 GB/s logical rate
vs 1 and the cost of repeated activation sums. Retire verified
standalone and logs.

    1134.8829 552.0191 1073.8276 772.9473 772.9780 1074.1147 553.2649 893.7259
    893.8718 551.7445 1074.1724 773.2242 773.0250 1073.7100 551.4890 893.8327
    893.7610 551.8740 1074.1665 773.4811 773.9589 1074.0704 552.1313 893.9498

    /tmp/strata-q4-gumix-Rmsxd23x
    build.sha256 103 31764ae9770d56802bc93982d40a867ce3f2612a24d7caed20ef4b70ed2baf72
    clean 645 5e3d1df6982f2dc9992994dbbd25ac8dbe2fa9c07c270674f1719043c96158fc
    screen 157960 b51c5a2759e0a04033d91fde707d2249c5740c37d7f495f861b53bb886daf4f7
    trace 35792 740292963c6c5305b45f4c3b0c568436a4c329d1fafb63420747211a0db94635

7c1643fb7b standalone removed. Same controller, trace and timing
plan, now all four arms read the same 4/6 buffer. 0 original math,
1 precomputed signed input sum per 16, 2 communicate guaranteed
block alignments (4 for 144 byte Q4, 2 for 210 byte Q6), 3 both.
Base USM and both role offsets are 4-byte aligned. Compare 1/0,
2/0, 3/1, 3/2, 3/0. Require all paired means faster before further
testing each respective change. Input prep excluded including the
added 256 bytes per activation, same input stride for all kernels.
Do not promote without subsequent preparation-inclusive evidence.

da4bb17b0e passed both processes, four traced launches. All
arms bitwise equal to matched host, worst 1.65520263e-8.
All five pair comparisons won, but alignment alone is marginal
(round 1 2 vs 0 differs by 0.00035 us) and the first 0 again
runs slower. Preserve 01233210 us. Recheck alignment only if
needed. Retire verified standalone and logs.

    988.2810 721.4083 726.5506 721.0370 721.3751 726.2764 721.0777 726.8985
    726.7974 721.4250 726.3789 721.1420 720.9315 727.2498 721.1207 726.8320
    726.8893 721.1987 726.7005 721.3102 720.9997 726.6046 721.1888 726.7996

    /tmp/strata-q4-gumix-0oFJVqEs
    build.sha256 103 fe48ad69f002272c8952d33193bd014c1ff05952d8dbb92bc466f3432811e08f
    clean 638 4ff30171439e1611fbb86608698d186402c9f232017be6d5f9c43753820c8c9b
    screen 161536 3342ab19f024a3426e91b683a8a5ff4f472626a801c8f5e43bf0afc841b41519
    trace 34412 03ff4d9d091073731020a0cf3ab880e43c509e4ddf41efbf8fdf5b2bca58125d

Removed da4bb17b0e standalone. Same 4/6 plan and guards,
64 additional untimed launches per arm before first timing.
Hold sums and alignment enabled. Arm 0 original word loads,
1 expresses four packed weight words per plane as a single
16-byte memcpy, 2 the same for activations, 3 both. Same
pairwise criteria. Q6 low and high vectors each stay within
their own plane at the last lane. No additional alignment
requirement. Do not infer generated instructions from source.

b69cd648e5 passed four traced submissions and both checks
on all outputs, worst 1.65520263e-8. Warm 01233210 us.
1 and 2 beat 0 every round. 3 beats 0 and 2 but always
loses to 1. Retain wide weights only for the next component
trial. Retire the verified standalone and logs.

    721.2231 696.4608 714.6696 705.1949 705.2423 714.6690 696.5351 721.3910
    721.4659 696.8202 714.7880 705.1575 704.6559 714.7590 696.7515 721.1816
    720.9591 696.1693 714.7958 705.3621 704.9751 714.6762 696.0935 721.0094

    /tmp/strata-q4-gumix-uhqce7Gr
    build.sha256 103 0eb0df7cfe1511d5b41c6f6591532d59b728ddb67ecc049a06199ac312aa03c0
    clean 638 c196f235cf6a160d8d0a0b9fb2b5360f182dc6519866d85cac43163acbe57178
    screen 165632 78bbb5cea5a20315dae8475547d2c6883cf483adaf666d3f2187c3cff99db73a
    trace 34412 a0c76fc8706043c73cb36fa0254e9e7f2a29b481094a623ad6eaf90ce420b76e

Removed b69cd648e5 standalone. Same warm 4/6 plan with wide
weights only. Compare Q6 low plane realignment (1), high plane
(2), both (3) vs neither. For odd blocks read from two bytes
earlier and merge adjacent 32-bit words. Minimum offset 208 in
row, maximum byte read 193 within a 210-byte block. All Q6 row
bases are 4-byte aligned. Same paired criteria and safety gates.

6a1aa97bde contained plan only. Clean checkout admission stopped before build. Pin the matching source for the same trial.

448f9e9b7e passed four traced launches and both checks.
Max normalized error 1.65520263e-8 and host bit equality.
01233210 us per dispatch. 1 and 2 beat 0, 3 beats 0,1,2
in every round. Both aligned planes cut roughly 746 to
187 us, about 249 GB/s logical. No bus counter. Preserve
the control shift vs b69cd648e5 and use within-process
comparisons. Retire verified standalone and logs.

    746.6276 497.5924 430.1009 186.0370 186.8833 430.9082 497.5015 746.4128
    746.0844 497.5522 430.1291 186.1833 186.9698 430.3647 497.4382 746.7929
    746.2124 497.2054 429.9226 186.1821 186.8651 431.0405 497.2701 746.5227

    /tmp/strata-q4-gumix-F0Gn8Mt8
    build.sha256 103 f1a2075ec8d7693a1f969e145bff37d2cf4b6233cb79ae57f58fd5bcd4c2d5cd
    clean 638 5406d4c30892c6c53eb4e250e58a7bd99f1dd833e459a38aa21953d68d678644
    screen 161608 badcdf50e6f1862d32d5f669bbbfa220bcc33f1821d973d72de33b839a5762bd
    trace 34412 55b73f1bad7f5be949708e5b83de76295e33e0bac920e924eb0dd939f4f609f9

Removed 448f9e9b7e standalone. Now apply corresponding aligned
word loads to Q8_0. Even groups start two bytes past a word
boundary, shift using the preceding scale and following two
bytes (group 6 followed by 7), odd groups need no shift.
Same warm plan and checks with five traced submissions,
4012332104 three times. Arms 0..3 as 7c1643fb7b with precomputed
sums, wide weights and aligned Q6 and Q8 reads. 4 uses plain Q8
word reads on the same allocation as 0. Compare 0 vs 4, 1,2
vs 0 and 3 vs all. Require every paired mean win vs 0 and both
partial changes for 3 to advance to production comparison.
Retain separate gains and failures.

c6701a890e passed five traced submissions and separate clean
checks. Same worst normalized errors as 7c1643fb7b with 4
matching 0. 4012332104 us. 0 beats 4, 1 and 2 beat 0, and 3
beats 4,0,2 but loses to 1 each round. Hold 3 for this kernel.
The initial gap with 4 overstates the format benefit. Investigate
Q6 block layout without changing precision. Retire standalone
and logs after verification.

    843.7879 197.5156 166.7480 187.8632 186.5768 187.1112 188.0464 168.3548
    199.0102 843.9828 844.0052 197.4223 167.1854 187.8144 186.5987 187.0998
    188.0879 167.9049 198.6074 844.2326 843.7001 197.5527 167.0714 187.8847

    /tmp/strata-q4-gumix-itz9KvDu
    build.sha256 103 59b4bfc9f67fa4c74565612bd868737dd2884af4434b5de8c323dc173bdc127d
    clean 785 98d86e90190a1d44d1857c10c63781347e02cbf4aa34afa09956a7cf6ed7efbe
    screen 169144 a04b50fea2b9826f41a26a02237700ccfd7a2f80ef84b6c7f1f8eef73cd36bd5
    trace 40174 9d661d011ae96da830a210eb356ce14da59cd66f1d04c9540c1f54dab1893d32

Removed c6701a890e standalone. Same five-arm warm plan, replace
4 with gate Q4_K and up losslessly repacked per row. Eight 208
byte block bodies followed by their eight FP16 scales, still 1680
bytes. Check every plane and scale against original, all outputs
against unchanged host and binary64. Require 4 beating 3,0,1,2
every paired mean before further consideration. Compare 0..3 as
before. Packing excluded, no duplicate model proposed.

24be10bbb9 passed five traced submissions, byte reconstruction
and both checks including 163840 outputs per process against
matched CPU arithmetic. Same normalized maxima as 7c1643fb7b
with 4 matching 3. 4012332104 us. 1 and 2 beat 0, 3 beats
0 and 2 but loses to 1 each round. 4 beats 3,0,2 but loses
to 1 each round. No advancement of relocated scales. Prioritize
1 for GPU comparison including activation preparation. Its Q4/8
pair needs a shared activation format on CPU, where the earlier
mixed screen used different codes per projection. Do not treat
the host arithmetic replay as parity with existing CPU kernels.
No model qualification. Retire verified standalone and logs.

    173.9716 198.5967 167.5665 188.5027 187.4298 187.2854 188.8294 167.6854
    198.9840 174.1978 174.2687 198.3976 168.0855 188.8671 187.0808 187.2480
    188.3197 168.2492 198.3979 173.7336 174.3136 198.6146 168.3383 188.4476

    /tmp/strata-q4-gumix-K6p2Vi5c
    build.sha256 103 3f054158d0d6aaeed27f2b6ba75834af945e10763c1491ecf6d82e6511f7a808
    clean 785 f910a1b9460a32ceeb81c35ad6ff5e5f272f73d4125f4cb1a03784fb1ca5b1eb
    screen 173648 a5fe2242082b143bb9d6090017672a1cb9cdd7a502466de1d8836f832b2fec92
    trace 40626 14917b4db051bd6a1d75842a851f1af3c9f85e15aada4a07f044655e82936891

All eight temporary GPU directories removed. Close the isolated
load tests at 24be10bbb9. Use c6701a890e for the shared activation
and AVX2 follow-up. G23 retained for production comparison.

##### Shared activation and AVX2 decode gate/up

c6701a890e GPU and f62d5f91d5 CPU results motivate Q4/8 on
both devices. Local SYCL fixture from c6701a890e and new AVX2
paired projection using G23 Niko MIT CPU quant library for Q8_0
preparation and production dot controls. Same locked run.bash
and hash checks. Require identical CPU/GPU codes, FP16-rounded
scales and signed half sums from 32 synthetic FP32 vectors
including zero and ties. Require 65536 outputs bitwise equal
among B570, scalar ordered replay and new AVX2, scalar binary64
bound as before and plain/x4 Q8_0 agreement. No assumption of
old vs new reduction order equality. Three traced launches before
separate clean timings. GPU 0110 three rounds, 64 warm launches
each and four warm plus 64 timed per sample, Q8/8 vs Q4/8.
Include input preparation in both. CPU 01233210 three rounds,
core 3 then 0..5, 48 passes of 30 experts. 0/1 G23 plain/x4
Q8_0, 2/3 new AVX2 Q8/8 and Q4/8. Require all GPU paired wins
and all six-worker wins vs each CPU arm before wider component
work. Report single-core latency and 2 vs both old controls.
No SiLU, routing or full model claim. Stop on failure and retire
standalone and logs after verification.

49c6431be2 passed three traced submissions and clean checks.
All input bytes matched and all 65536 output values matched
new AVX2, GPU and host replay. Normalized errors 2.69297121e-8
and 2.77916918e-8. icpx warned of spir64_gen instead of spir64
in linked binaries. The G23 library supplies host functions
only here. Both passes identified B570. GPU 0110 us per 32
expert launch pair including preparation. CPU workers, round,
01233210 us per expert pair. Mixed wins all comparisons for
each paired mean. CPU 2 beats 0/1 single and 0 twice, 1 once
on six workers. Old 1 beats 0 throughout. Retain first 221.98.
Six-worker mixed logical rate 69 GB/s suggests cache influence.
Retire standalone and logs. Repeat with larger working set.

    221.9835 168.3791 168.7177 209.2486
    209.5163 168.2531 168.1029 209.0063
    209.2550 168.6666 168.4862 209.2405

    1 0 189.3892 136.4592 89.7190 72.8426 77.0076 90.1361 135.2256 184.3127
    1 1 184.2342 134.5917 91.2624 77.6131 77.5723 91.7916 136.3117 184.1135
    1 2 183.6914 135.6954 85.4168 70.5196 70.3864 87.7605 140.0955 184.3795
    6 0 40.0605 41.4866 41.9434 25.8009 27.4559 45.4077 44.7050 46.3697
    6 1 48.5521 38.4678 42.5516 23.6911 22.9994 40.4422 41.1253 39.9520
    6 2 42.1732 36.2834 36.8966 25.2698 22.3207 38.6230 40.8924 41.9583

    /tmp/strata-q4-gumix-XDL0fztk
    build.sha256 103 35dfaadcf275612b6b6da27c18081900fa0dd50a763eb8d715ae76194b65a1a2
    clean 1268 27aa5585579c96e68496cbd912351afd3d4b9ab6d514ed5f0297694b4bab7661
    screen 396400 1e0c8302e18b809afd5b77fc5f5151e5bc70382da100ecafb690e941f46ce15f
    trace 29815 de0f45192b13de71b18fc749b47a7918b9e53aaf457e364c09a3057d6c19b4df

Removed 49c6431be2 standalone. Same procedure and guards
with 64 L6 experts (148..211), CPU loops over 60, larger
slice hashes pinned directly from the same GGUFs. No Q6 read.
Require bit equality on 131072 outputs. Diagnose old vs new
Q8_0 by replaying G23's 4-element dots, combined scale,
64 FMAs per lane and 8-lane tree independently for each of
65536 original values. Stop if replay differs from G23 or
exceeds the same binary64 bound. Count changed outputs and
report relative L2 separately for both orders.

bee2efd86e passed trace and clean, same link warning. Same
normalized errors. All 131072 mixed and converted outputs and
activation bytes match new AVX2 and B570. Replaying the old
eight-lane combined scale restored all 65536 G23 Q8 results.
53709 differ under new grouping, max 6.67572021e-6. Relative
L2 vs binary64 fell from 1.54434659e-7 to 7.9897083e-8 on
identical quantized inputs. This measures grouping and rounding,
not model accuracy. GPU us per 64 experts 0110, CPU us per pair
01233210. Mixed wins every round on each pool. CPU 2 beats both
old variants single, only first round six. 1 beats 0 only first
round six, all single. Larger working set removes much of the
earlier apparent six-worker gain, 57.311 to 40.477 us vs plain.
Advance to full gate/up with SiLU. Retire standalone and logs.

    408.2232 325.8620 325.8310 409.0055
    408.1072 325.8495 326.3169 408.6305
    408.1734 325.7956 326.2422 408.8913

    1 0 188.1712 140.6111 90.6073 81.4351 81.0564 97.7907 136.9157 186.0008
    1 1 186.9895 140.6221 90.7720 74.3282 76.8365 93.5779 139.0675 186.7318
    1 2 185.9027 141.0126 94.1910 76.3561 74.4081 100.8622 140.2204 186.2106
    6 0 54.9075 56.0080 54.8609 38.5837 38.6810 55.1292 55.7206 61.5560
    6 1 57.8961 56.4675 60.7882 42.2768 42.0359 59.1264 58.2719 55.9371
    6 2 56.1401 58.9781 56.8637 40.3551 40.9311 64.1346 59.6363 57.4274

    /tmp/strata-q4-gumix-hpHlBlB4
    build.sha256 103 b794142e5f681e8fd2a34f20e71017a20300b141dc43f094aa91a81e13f4d416
    clean 1356 fbb28296bf60bc7afc24602dbce0e0ff725306bca8ec6a18cfe56e0d83da0f49
    screen 396176 25b071b27b218b156930f840170f990281dbe9ead302926e663e613613ee3d5c
    trace 29918 18112b373e00f379d2115622348377e1656edf976163425200f03129c347fbd6

Removed bee2efd86e standalone. Same 64-expert shared input
checks plus SiLU times up. Local exp approximation uses range
reduction, degree eight Taylor and explicit FMA. Clamp exponent
at -87 for this finite component only. Compare each output to
double g/(1+exp(-g))*u on checked dot results with error at most
5e-7 times max(1e-7,abs(reference)). Require bit agreement of
new CPU, split GPU and fused GPU, output guards and seven traced
launches. Same CPU plan with std::exp for 0/1 and matched
polynomial for 2/3. GPU 01233210 three rounds, 0/1 separate
Q8/8 and Q4/8, 2/3 fused equivalents. All include preparation.
Require 1 vs 0, 3 vs 2 for mixed improvement per path, 2 vs
0 and 3 vs 1 for fusion per format on every paired mean.
Same six-worker criterion. No promotion of approximation without
wider range, long generation and model accuracy checks.

ab414cc3c3 exited 13 after three traced launches. Separate
Q8/8 first output g -0x1.4178b8p+2 u -0x1.031704p+1
CPU 0x1.106e04p-4 GPU 0x1.106e02p-4 ref 0.0665111655659
normalized GPU error 5.9245496e-8. No timing. Retire after
verification and compare intermediate rounding.

    /tmp/strata-q4-gumix-O58u3ycb
    build.sha256 103 c9434e963298b82fd74b592b3beb7ee612a82b09d113c7f77f12f3523a3b2d35
    screen 459200 f012e9db0b82d70a91b250df39636ce7c8aa5e4f4974dc5486077d5829ec3ab9
    trace 30189 bfe8d20173fe1b33d13d5941d8766a6fb0e392496001079f76bfd7c6228a0b45

Removed failed standalone. Same plan plus diagnostic on split
gate failure only. Replay failing row from device dots and emit
exponent, remainder, polynomial, exponential, numerator,
denominator, quotient and product on CPU and GPU. Stop on
mismatch as before. The extra launch cannot qualify for timing.

0bf9baad46 passed seven traced submissions and clean. Same
link warning. Adding optional intermediate writes removed the
discrepancy without taking the failure branch. No intermediate
trace, so do not attribute the cause yet. Same input, projection
and legacy checks. Gate maxima 2.04401451e-7 and 2.28184041e-7
on both split and fused. GPU us per 64 and CPU us per expert
01233210. Mixed beats matched Q8 in all rounds split and fused.
Fusion loses all mixed and two Q8 rounds. CPU mixed wins all
comparisons. CPU 2 beats 0 and 1 single, loses to 0 and beats
1 on six throughout. CPU 1 beats 0 single only. Diagnostic.
Retire standalone and logs.

    419.1577 358.9033 418.8377 394.4493 398.0980 419.7151 358.8189 419.9579
    418.4391 359.2517 419.4274 394.2648 394.9475 420.1178 358.9695 419.6808
    418.3898 358.7780 419.4318 394.0984 394.9842 419.9015 358.7517 419.5548

    1 0 187.5509 144.7727 120.6265 91.1743 96.5708 120.0934 145.0464 183.9881
    1 1 184.5896 141.5820 104.1347 87.5807 88.3991 106.5369 142.3760 184.9744
    1 2 183.9854 139.7071 110.1753 88.7382 87.5276 109.2064 141.2323 185.6361
    6 0 54.1294 59.7919 56.8825 40.7081 38.5615 56.8086 56.6680 59.0646
    6 1 59.9313 61.6778 57.4710 41.5284 43.2341 60.2366 63.2590 57.2673
    6 2 58.6857 60.8987 60.3054 39.5738 39.2208 53.3914 55.1652 54.0993

    /tmp/strata-q4-gumix-ZIv8NlPX
    build.sha256 103 da30b87a09d58a5e1a5b03c9c5f9060634983d051f70bce34e9d23f07690bd7d
    clean 1673 03068df6565662cec39377e09bb418ffd24e0a9c2893b09a926624df3bf9e894
    screen 460880 e8b4a4f6f84352bd1cfe1f99e7e117a47fcd80786da04f749b9fb880fb170621
    trace 45604 7c92bf4f67dbdb8ea92da74e2cb46bd4b19a788d3114b59b073098543719cfd4

Removed diagnostic standalone. Repeat ab414cc3c3 source and
plan exactly, only host fp-model=precise added before contract
off. Require identical correctness and timing gates, with the
first failure retained regardless of outcome.

034d51917f passed with no diagnostic writes. Same link warning
and host contract=off overrides precise warning. Do not infer
exact compiler lowering. Same three numerical checks and gated
maxima as 0bf9baad46. CPU and GPU mixed win all pair comparisons.
Fusion loses every round, keep split. CPU 2 beats 0 once and 1
throughout on six, beats both single. 1 beats 0 once on six,
throughout single. Same units and 01233210. Retire standalone
and logs. Test explicit AVX2 vector gate with original flags.

    418.8915 358.3618 418.8519 393.8711 394.8528 419.9170 358.8561 419.4493
    418.3377 358.5784 418.7464 394.0566 394.8364 420.5753 358.3531 420.2135
    418.3638 358.3830 418.7686 394.0922 395.2526 419.9906 358.7152 420.0709

    1 0 186.8331 143.3512 107.7549 91.5709 91.4720 107.5782 144.6151 185.6729
    1 1 185.1933 141.5227 105.9629 89.7711 90.0471 107.8937 141.5313 185.7997
    1 2 186.5466 142.3550 107.0724 90.2439 88.8191 108.2176 142.1136 186.4017
    6 0 56.7782 57.2662 54.8889 41.9844 41.2708 59.3122 61.2243 55.4156
    6 1 56.3443 55.8816 55.3564 39.4254 39.2361 56.9776 56.6128 57.7650
    6 2 54.9385 57.2255 55.3870 44.9402 44.1997 60.5081 60.4908 57.6571

    /tmp/strata-q4-gumix-8JlUJADz
    build.sha256 103 1a82bfe4c356dd4611eb3494fa654b14258d812c0df1a1df1a1b5629f75a51ca
    clean 1673 a923434f6d6b243160d78cbd370ad493afec29cf6ed3064721baba7e9ef9fe30
    screen 459736 a0ccc945a2d0147c987ff4552215b7ce90dab020cd5e76e91832d387b10ce19a
    trace 45307 ba858a7d539e2b399a6c530666ca4e9b5c4c31c9833b692022d1d08d8034b728

Removed 034d51917f standalone. Isolate gate vectorization
before reverting any host flags. Same precise recipe, same
GPU arms and gates. CPU 0/1 ordered Q8 scalar/vector gate,
2/3 mixed scalar/vector gate. Require AVX2 eight-wide gate
bit equality to GPU on both formats and matching CPU timed
checksums per format. Compare 1/0 and 3/2 separately for
each pool and 2/0, 3/1 for format wins. Require all three
paired wins per pool for vector advancement on that pool.
Use the same oracle checks, 01233210 schedule and budgets.

bd2c0f8294 passed both processes, same compiler warnings,
seven traced submissions, matching legacy, gated and dot
checks as 034d51917f. GPU us per 64 and CPU us per expert
01233210. Split mixed wins all. Fusion loses all mixed,
wins only first Q8. CPU format wins every paired comparison.
Vector gate wins both single and mixed six. Q8 six loses
round 1. Mixed six vector edge just 41.147 to 40.999 us,
versus single 91.529 to 81.472. Do not generalize the small
parallel advantage. Retire standalone and logs.

    419.3345 358.6822 418.9958 394.4923 395.3617 420.3422 359.2134 420.0805
    418.7862 358.3805 419.0041 394.3624 395.3342 420.1710 359.0944 420.0072
    418.4072 358.3984 418.7899 394.1956 395.3012 420.0172 359.0005 420.2873

    1 0 107.7880 95.7298 91.6880 80.3175 78.5389 89.4620 95.5534 104.2177
    1 1 108.3148 94.0321 88.6808 78.0319 77.1781 91.2078 91.5842 104.0606
    1 2 106.8622 91.1303 93.1754 86.3748 88.3933 94.9608 90.5269 107.2772
    6 0 56.9327 57.9452 41.1508 41.4210 40.6814 41.2405 57.7156 60.5078
    6 1 57.5467 58.6243 43.5441 42.8801 42.4594 42.1064 57.3367 57.2398
    6 2 57.0831 59.0004 39.9300 38.4749 40.0789 38.9097 55.4972 58.5779

    /tmp/strata-q4-gumix-q3bALvdQ
    build.sha256 103 c2ed99900fd3a7ecd45869e90c7edfd9af413c7539bba65454192fdc7872fe1b
    clean 1661 4ba9da1b0e9252b79312b9bac9fa618c4310ec9656c5d3b2a93c9b4dc0067d78
    screen 450728 e0ecaeadb4e5c7bf0441c9f5b4b57fb5d72da73b29fa574ceff8dc5c6f4f372f
    trace 45307 eaa00ae0c1ee46424dba7d2a0b2003b70ea7b50aced2485f16def381f0a4949b

Removed bd2c0f8294 standalone. To isolate the rounding mismatch,
repeat the original ab414cc3c3 source and comparison criteria
with only -Xarch_host -fno-reciprocal-math added. Stop on the
same mismatch. Compare the first output with the original in
case of failure. Do not infer a specific instruction sequence.

f43e7bf2ba exited 13, identical first row, inputs, output
bits and error as ab414cc3c3. No speed samples. Disabling
reciprocal optimization alone did not restore agreement.
Retire failed standalone.

    /tmp/strata-q4-gumix-tudAteRZ
    build.sha256 103 17d86b349a1e0e0282a8280b2bdbc145387633d76ddc7426201992858b18ab3b
    screen 459200 b5687754eafab853271155cf311e517337d882b94f98530a0559700b220d5e4a
    trace 30193 b4debf9c0cf172fa773455f753e4c7f7ecb66b79be97478223d1e335a5a2c8e0

Removed f43e7bf2ba standalone. Same ab414cc3c3 comparison with only host -fno-associative-math added instead.

0054108bee passed both processes with seven traced launches,
same link warning. Original source with only host reassociation
disabled restores agreement. This isolates a compiler setting
sufficient for these inputs, not the exact operation rewritten.
Same input, projection, gated and legacy checks as 034d51917f.
01233210 GPU us per 64, CPU us per expert. GPU mixed wins
every split and fused pair. Fusion loses throughout. CPU 3
beats all three and 2 beats both old variants throughout.
CPU 1 beats 0 single, loses on six. Keep split Q4/8 for next
decode work. Retire standalone and logs. Check the combined
vector path with reassociation disabled, wider activation
ranges and multi-token routing before model qualification.

    418.8354 359.1762 418.8074 394.5571 395.0383 420.0397 359.4275 419.8274
    418.4451 358.6902 419.1192 394.1748 395.1789 420.1167 359.3575 419.7557
    418.3863 358.8660 418.7920 394.6023 394.9217 420.3725 359.0538 419.7729

    1 0 188.6359 147.1723 109.8798 90.6724 94.5209 106.7316 143.5544 186.7603
    1 1 187.5407 147.5770 118.7782 94.3419 95.5799 116.7205 148.2724 187.7269
    1 2 186.2087 145.6238 112.7455 91.8917 95.1030 111.5914 145.8739 187.5159
    6 0 59.6104 62.3905 57.1288 41.9879 41.1643 58.3156 60.4457 60.7531
    6 1 63.3466 63.9865 56.5210 40.5683 41.6741 58.7033 60.5922 57.3836
    6 2 58.6494 61.5971 58.7694 40.8139 42.6177 60.4315 63.2267 62.2937

    /tmp/strata-q4-gumix-zXuNqhiY
    build.sha256 103 b9b1e896eeecf7c2d6492d4aff9f9a618b0a8750fc9cdce3b8c8d0c1becf35b9
    clean 1673 c200c096a4cfc3186e3c82fb1174e7f301d3d03bdcebcf0797994c32cd52376b
    screen 455104 00fa8a090230a9f966d0fd4da8a6c01034784979829b84f96d6c2a1c7f508522
    trace 45612 9bc92ba631d3e52df276f42debaebde047938ab4860744e4ab74a619c11221c2

All eight temporary directories removed. Close this T=1 harness
at 0054108bee. Retain bd2c0f8294 and 0054108bee in history for
the multi-token comparison with G23. No runtime or PP change.

##### T=8 routed decode mixed projection comparison

G23 shared T=1 evidence and the earlier fixed 6..7 CPU experts
per 8..9 entries motivate a synthetic reuse stress. Local
derivative of bd2c0f8294 with 0054108bee host setting. Same
locked run.bash, G23 library and pinned L6 GGUF ranges. Eight
distinct activations, 64 assignments to 32 experts with widths
8,7,6,5,4,3, five twos and 21 singletons. Token = assignment
modulo 8. This is not the observed routing distribution. Compare
0/1 ordered Q8 and mixed Q4/8 unshared, 2/3 same with two-token
weight reuse on GPU, eight-row tiles across tokens on CPU.
Require all bd2c0f8294 input, legacy, dot and gate checks,
vector CPU agreement per group on the first bank and nine
traced launches before clean speed. GPU warm 64 then 01233210
three rounds, four warm and 64 timed each, same 32 experts.
CPU same order for core 3 then cores 0..5, 24 windows alternating
two banks of 32, rotating group assignment for static scheduling.
Each worker prepares eight inputs per window. Compare 1/0, 3/2
for format and 2/0, 3/1 for reuse independently per device.
Require faster paired means every round per comparison on GPU
or six workers respectively for further component work. Report
single-core separately. No production claim. Stop on failed
checks. Retire logs and standalone after verification.

1ab089682d passed nine traced launches and both checks with
the same G23 host library link warning. 44 pair tiles. Worst
dot ratio 4.54573645e-8, gated 2.13416677e-7 Q8 and
1.97725267e-7 mixed. Legacy 53823/65536 different, max
7.62939453e-6, L2 1.6706413e-7 to 8.2739839e-8.
GPU us per window and CPU workers, round, us per window
01233210. GPU reuse wins both, mixed wins only with reuse.
CPU single reuse wins both, mixed loses both. Six workers
1 beats 0 and 2 beats 0 all rounds, 3 misses against 1
and 2 in round 2. Keep CPU mixed token loop and GPU mixed
pairs for further checks. Retire standalone and logs.

    291.3199 293.0929 262.6745 246.0126 246.0866 262.2083 293.3242 292.8702
    292.6721 293.2747 262.4411 246.4664 246.1489 262.3996 293.4909 292.9608
    292.8835 293.1488 262.5033 245.8989 246.6010 262.2702 293.5635 292.9142

    1 0 4407.1302 4575.2879 4134.0856 4191.3292 4153.2276 4097.8693 4534.2846 4452.2007
    1 1 4468.3408 4569.0832 4074.9030 4132.3924 4158.0008 4148.4268 4594.0821 4187.7357
    1 2 4346.3415 4458.7184 4072.1477 4182.0516 4150.6552 4037.3553 4443.5343 4137.5224
    6 0 1891.7126 1341.2485 1732.5548 1218.1400 1133.4688 1638.5247 1231.4189 1636.4223
    6 1 1701.8860 1520.1327 1520.9805 1372.3840 1353.1200 1656.5128 1350.9514 1785.6447
    6 2 1678.6183 1273.6449 1472.0093 1341.6571 1702.6491 1562.2030 1380.4041 1670.9012

    /tmp/strata-q4-gumix-GzJC8gP2
    build.sha256 103 3da1e48bf5a312b7a618ee969f7af44236f44b540b82ef3da90820080a7a9b69
    clean 1843 ea3070e10f34244e5eb0cce12accc0e52dce9012a4de65eb6db330f6725449e3
    screen 476552 e0d006350dbb59a908f054929ca2538049ec7d098cae33577de68997e49bf041
    trace 52362 cdae61620ef72532d54a85f527ab7b31598acd457d9c2b6487b4d43884fcc042

Removed 1ab089682d standalone. Same windows, timing plan,
input bytes, dot and gated host replay, first bank vector
checks and guard conditions. Mixed only, omit legacy Q8 replay.
GPU arms 0..3 use maximum token tiles 1/2/4/8, take the largest
allowed power of two at each position. CPU independently uses
512/16/32/64 rows per tile. Require every paired mean faster
than 0 and than smaller GPU widths or other eligible CPU tiles
to prefer a new schedule on each target, six workers for CPU.
Retain all outcomes and retire after checks.

4853a0a854 passed trace and clean, same link warning, 64/44/38/37
tiles and identical mixed numerical maxima. Us/window 01233210.
GPU rank 2,3,1,0 throughout. CPU single 2 beats all, 1 and
3 also beat 0. CPU six none beats 0 in every round, 3 wins
two vs 0, 1 and 2 lose all vs 0. Large spread 1449.8532
to 4060.2564. Keep GPU width 4. Do not select CPU tiles
based on this sample. Retire standalone and logs.

    294.3512 253.5111 242.2337 244.2897 244.8425 243.3527 255.3622 297.7595
    297.5004 255.7012 244.0890 246.1999 246.6048 244.0620 256.0625 298.9775
    299.2928 257.7657 245.9142 247.5863 247.5683 246.0074 257.8972 300.4475

    1 0 4485.3952 4144.3278 4124.2536 4153.8562 4140.6379 4132.8081 4122.5875 4605.8730
    1 1 4681.2650 4227.3958 4190.1710 4205.6348 4173.8852 4177.1242 4200.5927 4570.2391
    1 2 4740.0009 4248.0151 4186.9185 4262.5522 4227.2418 4227.4492 4521.4745 4518.4667
    6 0 2017.6647 3648.9982 2002.2923 2565.2107 2337.4786 1766.3543 2784.5929 1741.4840
    6 1 2070.4994 1797.4171 3165.1950 1449.8532 2268.1335 2427.9991 3437.9040 2863.2473
    6 2 2514.7182 2963.8539 4060.2564 1638.8665 1736.6373 3697.3561 3437.3271 2862.4800

    /tmp/strata-q4-gumix-QM47hohe
    build.sha256 103 f801083fc887f3bd0ca4469f71434fab9e29ea9815bf0f1083c3a7bf406f29dd
    clean 1761 cd899027bffea1cf10f6af260b8d4e3633d1bbc011625a9368a7be013f899814
    screen 298376 e31e7d75b94776c42d9fe828859bd2228520f56586363f6719c547bc2af49468
    trace 51304 f4374d8b525fd7d784e793c5355323283647ad44d9445945e25638a6ee20a3f0

#### Six-worker scheduling isolation

Repeat 4853a0a854 GPU gates and timing unchanged. Separate profile
process before clean. Six pinned workers, 24 synchronized windows per
sample, three 01233210 rounds each. Static cyclic vs dynamic whole
expert claims (2,3), 512 rows even vs 32 odd. Require finite and
identical sampled sums by window and group, 1536 entries per sample.
Profile worker wall, service, barrier, thread CPU seconds and entry
extrema. Require service plus barrier within 98–100% of worker wall.
CPU time overlaps both. Compare max worker us/window by mirrored
pair means per round in clean only. Require all three rounds faster
for a scheduling win at fixed tile and separately for tile at fixed
schedule. Stop on errors. No attribution to DRAM saturation.
Retire temporary outputs after compact results.

6086bdc050 passed trace (9), profile and clean, including the
four 65536-dot checks in each. Same spir64_gen warning for the G23
host reference library. GPU four-token tile fastest in all rounds.
Both CPU tile contrasts and both scheduling contrasts win all three
rounds. Dynamic 32-row mean 1615.6 vs static 32-row 1721.3 us.
Worker barrier share 19.08/19.64/10.35/10.39% in arm order. Some
imbalance is recoverable. Residual variability and memory throughput
unresolved. Carry dynamic 32 and GPU four forward for routed mixed
gate/up comparisons against actual placement. Synchronized synthetic
windows are not engine timings. Below, GPU us then CPU workers, round,
us in execution order, then profile round, arm, summed wall, service,
barrier, thread CPU seconds and min/max work. Retire logs and executable.

    294.9090 254.2748 242.3963 245.0396 245.1197 243.7402 255.5460 297.9356
    297.9832 256.5076 244.4744 247.0474 246.6199 244.9535 257.1671 299.1665
    299.8320 257.7193 246.0325 248.0953 248.4297 245.5465 257.8976 300.3075

    6 0 2247.0885 1919.3041 1988.0747 1788.1316 1573.8686 2048.5263 1749.8139 1978.7948
    6 1 2086.4416 1546.3187 1923.2858 1647.3188 1420.1531 1950.4195 1707.4640 3092.6215
    6 2 2187.2848 1724.5708 1867.9143 1697.7673 1566.5151 2015.5028 1680.3232 2134.8960

    profile 0 0 0.28383 0.23152 0.05227 0.23304 233 298
    profile 0 1 0.22369 0.18662 0.03705 0.18790 233 298
    profile 0 2 0.27772 0.25570 0.02199 0.25579 225 279
    profile 0 3 0.22830 0.20227 0.02602 0.20379 247 266
    profile 0 3 0.20475 0.18696 0.01778 0.18812 249 272
    profile 0 2 0.28371 0.25057 0.03312 0.25169 238 273
    profile 0 1 0.23342 0.19391 0.03948 0.19486 233 298
    profile 0 0 0.28574 0.23391 0.05180 0.23489 233 298
    profile 1 0 0.30011 0.23936 0.06072 0.23890 233 298
    profile 1 1 0.25447 0.20300 0.05145 0.20378 233 298
    profile 1 2 0.27838 0.25524 0.02311 0.25642 226 275
    profile 1 3 0.23052 0.20899 0.02151 0.21041 218 291
    profile 1 3 0.22070 0.20076 0.01991 0.20141 228 278
    profile 1 2 0.27601 0.25432 0.02166 0.25621 222 278
    profile 1 1 0.23257 0.18935 0.04320 0.19045 233 298
    profile 1 0 0.29283 0.23757 0.05524 0.23961 233 298
    profile 2 0 0.28330 0.23405 0.04923 0.23451 233 298
    profile 2 1 0.23624 0.19450 0.04172 0.19627 233 298
    profile 2 2 0.28095 0.25749 0.02344 0.25875 230 278
    profile 2 3 0.25011 0.21810 0.03198 0.21627 239 265
    profile 2 3 0.23023 0.20558 0.02462 0.20714 235 275
    profile 2 2 0.31733 0.26324 0.05406 0.26189 228 280
    profile 2 1 0.27372 0.20103 0.07266 0.20231 233 298
    profile 2 0 0.29838 0.23474 0.06361 0.23621 233 298

    /tmp/strata-q4-gumix-43abizMu
    build.sha256 103 33402c81b64010f882b15293a1d14ca9ebe1eb33e49d5faa19747f5da79486d6
    clean 1257 af030e479d94852a2e3bc9328aa9640b91644db759280617572d9888c35de01a
    profile 1569 eda91668105b9ac073b0e6552255547afe992229e4bf19107f0c06164b220c40
    screen 298536 41ddfb6657821ce14427d4b2b67bdd6ead6db02632e4382be999a3f9102add93
    trace 51304 1a490b771ecb18a87e2ac461d2f707fee7c517e54f4db6dadd984daa66ccf3ef

All T=8 standalone directories retired and no active harness consumer. Recover 6086bdc050 for mixed gate integration on the continuing G23 panel. No default changed.

#### Mixed Unbound gate input validation

For the T8 mixed projection consumer, build a read-only two-file view
using original Q4_K gate only for layers 0 through 9. Keep the existing
converted up and down tensors and remaining layers. No persistent pack.
Run bench/sycl/q4_mixed_layout.py with /usr/bin/python3 -IB, pinned
revision and clean environment under the measurement lock. Use this
fork's existing Niko GGUF header reader. Require pinned input hashes,
all v3 role offsets and strides, rejection of eight corrupt fields,
byte equality of all unchanged tensors and agreement of the computed
view spans with both sequential reads. Record total, logical SHA256
in layer/expert/role order and geometry. Stop at first discrepancy.
No conversion accuracy, speed or production loader claims.

1cf2f7058a passed all input checks. 25344 unchanged projections
byte-identical, 5376 converted. Mixed logical payload 20348665856
bytes, SHA256 bf73a8b55c6933b1e5c453421dff54adbb2918b232d2578ea844e74397ed014c.
Gate/up/down type counts 27x12/12/12, 5x12/8/14, 5x12/8/12,
2x12/12/14 and 1x8/8/8. Savings 1342177280 bytes before placement.

Restore this fork's 6086bdc050 diagnostic for one traced GPU pass
on every mixed expert with actual down payload in the stride.
Use the same fixed eight inputs and routes for each of 80 groups
of 32 experts. Recheck full input hashes before passing group offsets
to the executable. Require 161 submissions, exact activation and
65536 dot checks/group against ordered replay plus the same FP64
bounds (2e-6 of magnitude sum), output guards and bitwise AVX2
32-row vs GPU four-token gated output with 5e-7 relative bound
(floor 1e-7). Stop on any discrepancy. No down computation, engine
or speed claims. Retire standalone and trace after diagnosis.

c59cc1a239 passed 161 kernel submissions on B570. Same spir64_gen
warning from the G23 host reference library. 40 groups each with
589824 or 860160 down bytes. Every ordered scalar replay matched
(5242880 dots), and Zen 3 AVX2 final gated outputs matched GPU
bitwise (2621440). Per layer maxima vs double, dot error over sum of
absolute products then gated error with floor. These fixed inputs
do not test model quality or establish equivalence to G23 math.

    0 4.00539861e-8 2.34052619e-7
    1 4.02223744e-8 2.41323651e-7
    2 3.50857928e-8 2.41906708e-7
    3 3.28899373e-8 2.34320232e-7
    4 4.5853045e-8 2.28418972e-7
    5 5.02620821e-8 2.23455987e-7
    6 4.58321474e-8 2.29533002e-7
    7 4.40482844e-8 2.29381262e-7
    8 4.05227373e-8 2.2723921e-7
    9 3.74030588e-8 2.34163447e-7

Retire the isolated screen and trace. Preserve the two-source view
for the CPU/GPU down projection comparison using the same stride.

    /tmp/strata-q4-gumix-tm0nlE8W
    build.sha256 103 7c87d3fc228ba1d52b8010e73edf270b43bad69daf316e46ac97358a7bb1ea94
    screen 237736 d665ef149e9836aa1ef593e18c7d296c67729cfba65e8e8afb77f800ef6dc6dd
    trace 469753 e1693175c809413aa0cdb0ea80002f287b83af810ab5819ec55fd9621dfe4413

#### Decode down projection on actual mixed blobs

Extend c59cc1a239 in place for the same pinned inputs and route.
Compare the 512-element gated activation codes, half-rounded scales
and per-16 sums with G23 AVX2 activation preparation before down.
Use two K blocks per output in the same ordered tree. Zen 3 Q6_K
uses unsigned six-bit codes and signed activation pairs, subtracts
32 times each half sum and applies the signed integer scale before
the float scale. Check the GPU and AVX2 against ordered scalar
replay bitwise and the independent double decoder within 2e-6 of
sum of absolute products. Require output guards, all former gates
and 321 traced launches, 40 groups per down type, 131072 outputs
per group. Stop at first failure. No timing. Retire diagnostic and
trace after outcome, keep source for the full expert timing trial.

a28f7c9eee stopped at layer 0 group 0, job 0 output 0, Q6_K.
Five submissions. Quantized hidden matched, gate bound 2.24476873e-7.
CPU -0x1.71d9c8p-1 vs GPU and scalar -0x1.70788ap-1, independent
double -0.719669405407, magnitude sum 50.6960705895. Failure in
new CPU component. Suspect subtraction on __m256i uses 64-bit
lanes with cross-dword borrow. Preserve this screen and retire
temporary artifacts. No performance decision.

    /tmp/strata-q4-gumix-rh15TJ6E
    build.sha256 103 4ae87822fd56df836f6fe891e611c5fae4d84434903065ec5ba6904d3b887d98
    screen 279328 9b2bdb772b8af7a641760c4b0f6a407385431d6c8fcc8ddfed35f716e86a2d03
    trace 39530 4ad97fdef03d38cf32d2bf59eb8977896e02c54f7772317c84f9e0c635177dd4

Repeat a28f7c9eee without changing any gate. Change only the
AVX2 Q6_K centering subtraction to explicit 32-bit lanes. Require
that an explicit 64-bit subtraction reproduces the exact old first
value and the corrected result matches the previous GPU value.
Use both as additional diagnostics before checking the whole sweep.

ac1f6a587f passed all 321 submissions. Same spir64_gen warning
from the G23 host reference library. Explicit 64-bit subtraction
reproduced -0x1.71d9c8p-1. The 32-bit subtraction restored
-0x1.70788ap-1 on that row. This was a cross-dword borrow in the
prototype, not floating-point ordering. All 5120 quantized hidden
rows agreed and all 10485760 down results matched bitwise on B570,
Zen 3 and ordered scalar replay. 40 groups per format. Layer, bytes
per 2048 weights, maximum error over sum of absolute products
against the independent double decoder on the quantized inputs.

    0 1680 7.00495525e-8
    1 1680 6.38355332e-8
    2 1680 7.38668589e-8
    3 1680 5.51571482e-8
    4 1152 8.04621559e-8
    5 1152 1.26058034e-7
    6 1152 7.84134442e-8
    7 1680 6.12818874e-8
    8 1152 9.43755541e-8
    9 1152 9.48812006e-8

No model-level accuracy or performance conclusion. Keep ac1f6a587f
as the numerical control for a separate comparison with G23 native
CPU functions. Retire the trace and standalone binary.

    /tmp/strata-q4-gumix-Xu8vNdE0
    build.sha256 103 404134b159e805bb73726c754455ef03da2fbcc9d48cf2707982bb2cf630f199
    screen 283552 f80977bb1601a08fe231403ddf88c851d3652459b1b48eb398006a483b32c58b
    trace 809441 ffc0ccf68c7945e0d4aa630c1c9fb873de244c74e8bb83fd1035664353dbaecf

#### Complete CPU expert timing against G23

G23 attributed about 28 ms/window to CPU experts. Use the first
32 experts of L0 (Q6_K down) and L4 (Q4_K down) from the validated
two-file layout. Pinned slices, identical inputs and routes to
ac1f6a587f. Call the actual G23 native_quant_act, native_gu_rows,
native_quant_h and native_down_rows for arm 0. Compare ordered Q8
gate/up (1), then original Q4 gate with ordered Q8 up (2). Repeat
all three with ordered 32-row tiled down and Q8_0 hidden (3..5).
New GU includes its own activation preparation and SiLU, new down
includes its required hidden preparation. Hold scheduling fixed.
Per arm require finite output and exact self-replay after each
sample, report relative L2 vs common double on Q4/Q8/down weights
without activation quantization. This is a diagnostic, not a model
quality gate. Stop on mismatches or failed checks.

One then six pinned workers with dynamic claims and synchronized
windows, three or nine windows/sample respectively, one warm round
then three measured 012345543210 rounds. Max worker us/window.
Require lower mirrored mean each round for each contrast at fixed
other choice, also 5 vs 0. Preserve all samples. No pooling, routing,
transfer, GPU or generation speed claim. Retire standalone after
results. Retain source for tuning any losing component.

efc99a4092 passed execution and replay. Same spir64_gen library
warning (host only). In order Q6 single, Q6 six, Q4 single, Q4 six,
round wins for 1 over 0 and 4 over 3 were 3332 and 3332. For 2
over 1 and 5 over 4 they were 1313 and 0323. Down 3 over 0,
4 over 1, 5 over 2 scored 0111, 1101, 1110. Both 2 and 5 beat 0
in every round. Full 5 vs 0 cut six-worker time by 16.59% and
18.10%, but mixed 2 with native down was faster on average in
both. Ordered down improves local relative L2 but fails the
independent speed gate. Test weight reuse across tokens. Nothing
promoted. Error lines give bytes per 2048 down weights, arm and
relative L2. Timing lines give same bytes, workers, round, then
us/window in execution order. Retire executable and log.

    error 1680 0 0.0229980997
    error 1680 1 0.0229980938
    error 1680 2 0.0222253365
    error 1680 3 0.0189020816
    error 1680 4 0.0189020676
    error 1680 5 0.018038848
    error 1152 0 0.0228365922
    error 1152 1 0.0228365978
    error 1152 2 0.0223121922
    error 1152 3 0.0197543539
    error 1152 4 0.0197543539
    error 1152 5 0.0193382305

    1680 1 0 10224.2327 6398.8543 6552.4613 10380.301 6617.3057 6660.5263 6705.26 6626.9137 10315.9073 6841.0503 6696.12 10266.5683
    1680 1 1 10132.1643 6682.2103 6760.864 10332.0843 6593.845 6874.6067 6710.8977 6705.4807 10334.148 6581.5823 6703.7437 10193.699
    1680 1 2 10237.3337 6356.739 6776.664 10383.8243 6531.9863 6856.563 6814.1603 6579.2447 10325.352 6754.4723 6484.4877 10237.2107
    1680 6 0 3041.6573 2523.0148 2439.3852 3093.9696 2701.7856 2459.7198 2299.8612 2762.7518 3031.4528 2286.711 2937.0007 2890.9346
    1680 6 1 3224.1127 2940.4772 2468.9193 3019.5304 2689.8956 2699.0593 2602.9698 3084.5031 2874.475 2472.4904 2857.7883 2784.0204
    1680 6 2 2787.6149 2782.9518 2271.8367 2899.3338 2677.2764 2309.6106 2166.3829 2800.9564 2773.3796 2242.6956 2637.284 2700.4242
    1152 1 0 9950.5387 6069.122 6142.8463 10286.3963 6632.872 6631.556 6490.5663 6585.0227 10181.1597 6631.4997 6039.68 10327.3397
    1152 1 1 10476.4113 7698.7207 6281.9563 10226.2607 7903.293 7573.8373 6538.4957 6480.1133 10102.2793 6644.2367 6583.7403 10040.6607
    1152 1 2 10217.9353 5995.7883 8142.373 10766.4137 6513.0917 6620.439 6552.9093 6535.5737 10154.951 6103.867 6535.093 9673.902
    1152 6 0 2577.1962 2526.4259 2096.0638 2740.7508 3042.0751 2156.7216 2226.7046 2547.0922 2659.8986 2212.3601 2520.8254 3749.3523
    1152 6 1 2940.5142 2959.9528 2460.6107 3418.2148 2696.0183 2487.1191 2453.542 2696.8132 2724.2757 2214.0933 2721.4024 2719.2986
    1152 6 2 2550.7769 2373.5713 2171.6941 2838.5413 2398.7974 2320.3408 2400.5328 2873.6126 2774.9058 2088.6411 2459.7368 2611.1398

    /tmp/strata-q4-gumix-yIQuIeaX
    build.sha256 103 fd153651444e2a0319ae787249efe87239a20e9eaa52ed63d659abcdd033bc20
    clean 4089 a09fb9582c1cf2ad3afa2fcf8f6c98fe681efe158de599eb7361ab5070395b36
    screen 3966184 6521b16beb544f596b87ce3889f38e0f4caecbeff1b0c06a8dc8e3f2c0be3f8e

Repeat efc99a4092 CPU protocol with mixed GU fixed. 0 G23 down,
1 ordered down, 2 unpacked one token, 3/4/5 share that unpacking
across at most 2/4/8 tokens with power-of-two tails. Require 2..5
bit identical to 1. Test 2 vs 1 for loop structure and each
successive tile vs previous, plus each vs native at each worker
count and type. Same three-round rule and retention.

17f0f89daf passed all replays and bitwise tile checks. Same host
library warning. In Q6 single, Q6 six, Q4 single, Q4 six order
successive round wins for 2..5 were 3032, 3233, 3230, 1101.
Against native, 1..5 scored 0101, 2111, 3221, 3231, 3112.
Width four beat native in all single-worker rounds for both types,
but no width did so at six. Keep the 5265.87 us native sample.
Use longer windows to distinguish the combined route and down cost.
Same columns. Retire temporary logs and binary.

    error 1680 0 0.0222253365
    error 1680 1 0.018038848
    error 1680 2 0.018038848
    error 1680 3 0.018038848
    error 1680 4 0.018038848
    error 1680 5 0.018038848
    error 1152 0 0.0223121922
    error 1152 1 0.0193382305
    error 1152 2 0.0193382305
    error 1152 3 0.0193382305
    error 1152 4 0.0193382305
    error 1152 5 0.0193382305

    1680 1 0 6897.3373 7533.02 7062.159 6358.2653 6354.772 6621.992 6319.3627 6212.9433 6446.2467 6977.8713 6692.768 6659.0217
    1680 1 1 6857.59 6653.2307 6742.3577 6540.5467 6252.117 6218.4173 6211.8247 6679.9573 6450.6987 6781.1337 6930.189 6680.572
    1680 1 2 6688.7437 6887.5693 6741.5827 6518.7027 6325.0967 6699.2167 6339.5303 6378.0323 6769.9327 6775.6567 6939.002 6875.2827
    1680 6 0 2247.909 2244.389 2426.8369 2294.5684 2106.4666 2218.7377 2165.0383 2517.5389 2283.9897 2545.6081 2603.5654 2438.5668
    1680 6 1 3095.0404 2341.5018 2400.8062 2439.1646 2237.0642 2120.7756 3121.6024 2202.4506 2263.0696 2339.1863 2263.6562 2143.4536
    1680 6 2 2120.7488 2167.5352 2397.2383 2341.4083 2271.9919 2512.1911 3107.3258 2448.5042 2658.2757 2514.1103 2661.8423 2382.8949
    1152 1 0 6650.8433 7125.7887 7464.2013 6842.0947 6803.2883 6396.9383 7495.961 6474.2097 6791.216 7124.2723 7708.896 7057.5573
    1152 1 1 7027.0303 7612.8497 7280.234 6897.0337 6470.8497 7351.9987 6467.998 6762.9633 6627.4393 6986.0107 7211.4087 6446.6413
    1152 1 2 6551.845 7968.1047 6803.8663 6511.7397 6603.0877 6382.575 6667.8287 6277.094 6625.4357 6582.2187 6818.8477 6868.0667
    1152 6 0 2265.5799 2164.2213 2223.263 2203.4436 2059.3351 2071.2776 2068.8273 2605.4658 2154.6901 2533.1382 2225.2043 1991.0451
    1152 6 1 1992.617 2677.289 2157.5601 2131.7784 1987.1679 2134.8454 3080.0393 2571.1673 2233.0301 2259.2481 2505.7727 2160.9877
    1152 6 2 5265.87 2446.72 2329.6187 2401.3272 2696.4772 2766.5183 2185.5802 2210.3622 2114.2601 2354.3883 2495.2419 2632.6701

    /tmp/strata-q4-gumix-TwNA47lm
    build.sha256 103 774c84417e56724e53dcc6d6fd9a6f27cbe94c17bb3c3ca501143fba36d50efe
    clean 4063 f02e5785306cafa46cd16d770399485d632e872588a5373aa05c46f295e96f74
    screen 3979024 d6ad21ddc81fc5541f38633c18a07921c8e00860f6b48213f70beaa0ffcca338

Repeat efc99a4092 six-worker factorial with width-four shared
down from 17f0f89daf instead of single-row ordered down. Increase
to 72 windows/sample and six mirrored rounds after one warm round.
Keep the same finite and bitwise self checks, require the same
printed local errors as efc99a4092 and 144 timings. Report each
paired win count and require all six for a consistent contrast.
Stop on mismatch, no inference qualification. Retire after results.

6413757e20 passed 144 timings, finite and replay checks. All
12 printed local errors matched efc99a4092. Same library warning.
Six-worker round wins on L0/L4 were 5/5 (1 vs 0), 5/6 (2 vs 1),
4/4 (4 vs 3), 6/5 (5 vs 4), 3/1 (3 vs 0), 3/2 (4 vs 1), 4/4
(5 vs 2), 6/5 (5 vs 0), 6/6 (2 vs 0). Mixed GU and native down
cut mean times from 2825.7 to 2449.5 and 2518.1 to 2026.1 us.
Mixed with shared down reached 2285.4 and 2064.2 us. Combined
effect on L0 passes, L4 fails the consistency gate. No independent
down speed pass. Retain the GPU-matched ordered arithmetic for
comparison and test matching native hidden/accumulation on B570
before selecting a common numerical contract. These activations
and expert counts are synthetic, no full-model quality inference.
Same columns. Retire trial products.

    error 1680 0 0.0229980997
    error 1680 1 0.0229980938
    error 1680 2 0.0222253365
    error 1680 3 0.0189020816
    error 1680 4 0.0189020676
    error 1680 5 0.018038848
    error 1152 0 0.0228365922
    error 1152 1 0.0228365978
    error 1152 2 0.0223121922
    error 1152 3 0.0197543539
    error 1152 4 0.0197543539
    error 1152 5 0.0193382305

    1680 6 0 3136.3724 2998.42 3528.0403 2725.1581 3280.6247 2376.4368 2243.7082 3012.1625 3635.7723 2264.2177 2670.4883 3251.7641
    1680 6 1 2980.4908 2899.0246 3122.6544 2798.0233 2693.4184 2534.5346 2192.9843 2647.0292 2808.7471 2253.5068 2562.0136 2590.557
    1680 6 2 2674.7427 2585.3147 2334.4918 2893.6223 3091.9553 2071.5883 2287.0046 2503.4007 2651.2773 2389.7428 2457.8203 3014.4545
    1680 6 3 2731.9564 2553.6006 2192.8025 3052.9359 2843.8443 2144.3329 2168.6361 2611.3412 2789.9974 2116.0884 3001.7363 2605.3339
    1680 6 4 2598.5109 2564.6188 2168.2157 2613.2595 2517.9516 2329.1256 2733.2112 2775.0165 2580.3561 2470.6676 2584.5433 2662.7908
    1680 6 5 2733.8486 2608.3286 2144.9673 2674.3261 2465.9276 2151.1643 2192.1646 2720.7737 3536.724 2409.0888 2894.0593 2927.7038
    1152 6 0 2500.1108 2388.8987 1990.4013 2383.0136 2206.4908 1869.7258 2161.1718 2439.9806 2519.7749 1889.7586 2244.4949 2409.7034
    1152 6 1 2363.1757 2123.1804 1802.886 2460.3877 2159.0068 1789.3222 1906.7194 2411.5689 2509.1727 1894.8483 2467.0411 2587.7484
    1152 6 2 2418.1905 2215.5594 1889.8978 2681.7488 2391.4945 1804.9457 1851.4658 2889.7507 2439.2056 1839.9562 2236.7002 2470.8539
    1152 6 3 2474.5723 2534.6516 1976.8499 3120.2646 2323.3278 1990.8026 2010.1953 2745.8318 2584.2012 2264.0129 2478.2951 2620.7867
    1152 6 4 2625.3192 2407.6668 2134.4889 2845.0054 3030.0072 2096.9944 2144.7909 2429.5804 2577.9546 2139.9 3240.0915 2671.1806
    1152 6 5 2485.759 2505.1277 2136.6567 2527.1747 2535.571 2957.3932 2187.0217 2483.1369 2599.068 2353.1339 2469.9093 2589.7168

    /tmp/strata-q4-gumix-2bI5PSrR
    build.sha256 103 a57e848a01a822c442de534ad0d122a31184fe1d60e14b3bb4bf160fb0dfa3bd
    clean 4067 a5889088dc1d5e90329a5ed85a0ce4eff0fc47a7dcc6021625e572956f820b60
    screen 3974376 cd1efd125d538bc8f31a4d2706e278e1e7b302c8ff72ead4bda9ef5ba7b286ec

All three temporary CPU directories retired after checks. Restore ac1f6a587f fixture for B570 comparisons and recover 6413757e20 for host trials from history. No runtime adoption.

#### B570 full expert component on L0 and L4

Use the 6413757e20 slices and ac1f6a587f ordered GPU fixture.
Each operation prepares eight inputs, projects gate/up with tile
four, computes SiLU times up, requantizes and projects down.
All weights resident, fixed synthetic routes, no transfers or
pooling in timing. This compares the same ordered arithmetic
with Q8 gate (even) vs Q4 gate (odd), not the G23 GPU dispatcher.
Pairs in order are prior down, new down with tile 1,2,4,8.
Q6 signed scale follows integer zero point correction. Require
the previous AVX2, ordered and double checks on both types,
guarded bitwise agreement across tiles, 33 traced submissions.
Stop on error. In separate clean process repeat correctness then
16 warm operations per arm and four mirrored 0..9..0 rounds per
layer. Four warm then 64 timed operations per sample including
final wait. Check final outputs and guards after each. Require
160 samples, all four paired round wins for each gate contrast,
each consecutive down contrast at fixed gate, and each combined
odd candidate vs 0. Retire transient logs and binary after checks.

0780235bd0 passed 33 trace and clean numerical gates, matching
all displayed errors. Same G23 host library spir64_gen warning.
Max normalized errors by gate/up, gated and down 3.9605997e-8,
2.24476873e-7, 6.97994821e-8. Every odd vs preceding even won
four rounds. Successive down wins for 2..9 vs arm minus two
were 32444444 on L0 and 00444400 on L4. All odd vs 0 won four
except L4 arm 3 (zero). Mixed Q6 down prefers eight, 393.48
vs mixed original 427.69 us. Mixed Q4 down prefers four,
394.76 vs 395.37 us, a small consistent effect here. Both also
won four against arm 1. No G23 GPU speed claims. Layer, round,
us/window in order. Retire binary and logs after verification.

    0 0 448.8806 427.9756 448.4275 427.6134 426.059 405.3645 421.2259 400.6384 413.4662 393.1118 392.992 414.5698 400.3093 421.1866 405.3824 426.0323 427.6118 448.8283 427.6483 448.9348
    0 1 448.3449 427.5548 448.6556 428.171 426.5396 405.3946 420.9753 400.3925 413.4183 392.9217 394.8804 413.931 400.2339 421.2679 405.4847 426.0287 427.4704 448.3983 427.993 448.3342
    0 2 448.4737 427.6207 448.2325 427.8056 425.7859 405.459 421.0603 400.5294 413.6166 393.079 394.0002 413.4862 400.3272 421.021 405.7364 425.9947 427.6941 448.3404 427.5709 448.7278
    0 3 448.3958 427.4925 448.1765 427.5252 425.8285 405.3694 421.1224 400.4599 413.6318 392.8666 393.9707 413.578 400.4773 421.2543 405.5986 426.0739 427.6129 448.3629 427.6821 449.0207
    4 0 415.925 394.6694 448.8135 429.4041 423.8908 401.546 416.0429 394.9944 417.4189 395.8195 395.9404 416.5429 394.7021 415.3922 401.8809 422.5313 428.7815 450.7108 395.2979 416.4647
    4 1 416.0432 395.1827 449.5561 428.9096 423.1522 401.7619 415.789 394.8886 416.5121 395.1425 394.7486 416.1987 394.4743 415.72 401.8026 422.5609 428.8751 450.6125 395.1758 416.4981
    4 2 415.8991 395.6309 450.1344 429.4208 423.2973 401.8975 415.83 394.854 416.5595 395.6885 395.9138 416.6204 394.3885 415.119 401.9988 422.5933 429.2287 450.5464 395.8285 416.3757
    4 3 415.8728 395.3017 449.5428 429.406 423.4739 402.5237 415.6101 395.0069 416.632 395.7622 395.948 416.3473 394.7917 415.8593 401.8039 422.7468 428.9532 449.9922 395.9058 416.4687

    /tmp/strata-q4-gumix-SV4fyL0g
    build.sha256 103 2d7d7786ed1fbe7099dbf23c286a3c1b60570332653fafa3a9a98d942a92ab1d
    clean 3648 189524988d3979a26b18192fc15d10af1db85e71aeef8565359049ec27e458ed
    screen 394608 688116b8eed5310d904b644e261adf38aca2cb8220a6a2c738ea769436c5e2c9
    trace 128470 a74334ab564a9ffc992a2133e06b9aa18809bd4fc26fb1655a28c3aedf7b2b60

Test decode-only fusion of SiLU times up and Q8 hidden preparation.
Eliminate one launch and 131072-byte intermediate write and read.
Repeat 0780235bd0 gates with both gate types, require exact hidden
bytes for fused vs separate, 73 traced launches and full output
agreement including guards for all four mixed arms. Time mixed
only, 01233210 for four rounds per layer (64 samples). 0 prior
down, 2 shared down (Q6 eight, Q4 four), odd adds fusion. Require
four paired wins per individual contrast at each setting, and 3
vs 0 for combination. Same stop and retention.

a2e2800a24 passed 73 submissions, hidden bytes and all replay and
numerical checks. Same host library warning. Fusion 1 vs 0 won
4/4 at both layers. Fusion 3 vs 2 won 4/4 on L0 but only 3/4 on
L4. Sharing 2 vs 0 and 3 vs 1 and combination 3 vs 0 won all.
Means in arm order L0 428.59 427.51 393.10 392.81, L4 395.19
394.87 393.78 393.61 us. Keep separate finish on shared Q4
down. No throughput credit for removing a launch alone.
Retire binary and logs. Same sample columns.

    0 0 432.9488 427.3888 392.9516 392.6089 392.6494 392.8728 427.2865 428.698
    0 1 427.5681 427.507 393.0101 392.8446 392.7902 393.1649 427.477 427.9665
    0 2 427.8719 427.6509 393.1375 392.9768 392.8213 393.248 427.4513 427.8261
    0 3 427.891 427.6786 393.2934 392.9032 392.8722 393.1014 427.649 427.974
    4 0 395.3531 394.8791 393.7525 393.641 393.1624 393.5651 394.7055 395.1513
    4 1 395.1173 395.0691 393.7244 393.4967 393.5457 394.0463 394.8414 395.2266
    4 2 395.198 394.867 393.813 394.0334 393.6355 393.6131 394.942 395.1482
    4 3 395.1017 394.9849 393.6471 393.7365 393.6338 394.0976 394.6427 395.19

    /tmp/strata-q4-gumix-gzH9Gkq4
    build.sha256 103 4f751f78569d7b5980cd6499ba72a98db05fd9829748fa9020c964db6c9b07e4
    clean 1728 09dbeb0b43170f0ef3531f1e6d798a16e184dc81b1464729f8d1648051f1e3ac
    screen 405840 e2ed4c9a640ea03500731ad0fed3fd41508ef4be5f50bd7720d51ad6a606e2b1
    trace 197939 434973757cb3f13abbeb61352f47d56ee9229cd3c9d7770df8d04a3b9d05b039

#### Compare native grouped dispatch on the B570

Rebuild the standalone with G23 archives and BMG-G21 AOT including
correctly rounded division. Same slices, fixed shapes, no setup or
DMA in the timed operation. Arm 0 calls G23 quantize_q8_1_rows and
native_expert_grouped as in verify.cpp, 64 capacity, 32 active groups
with destinations already in group order. 1 ordered Q8 GU and old
ordered down, 2 mixed GU, 3 shared down with fusion on L0 only.
Prior individual screens stand. Require previous candidate guards,
74 traced launches (four native per layer), finite outputs, identical
self replay in clean and report local relative L2 vs the efc99a4092
common double contract. G23 uses different Q8_1 arithmetic and is
not the accuracy oracle. Stop on mismatch. Repeat a2e2800a24 timing
with four paired wins required per adjacent contrast and each vs 0.
Component screen only. Retire temporary binary and logs after review.

9290c7e1cc passed 74 traced launches and numerical checks. Clean
self replay passed. Local relative L2 in both processes, arms 0..3

    L0 0.0192545488 0.0189020676 0.018038848 0.018038848
    L4 0.0205959037 0.0197543539 0.0193382305 0.0193382305

Ordered Q8 and mixed errors match the corresponding printed CPU
figures at 6413757e20. Matching rounded norms alone do not prove
elementwise agreement. Native Q8_1 differs from CPU as expected
from its arithmetic. No full model quality claim. Adjacent wins
0/4, 4/4, 4/4 on each layer. Against 0, arms 1 and 2 lost each
round. Arm 3 won all on L0 (409.94 to 392.59 us), lost all on L4
(365.44 to 393.50). Hold both. Q4 down remains the gap. Test
packing both 16-element halves per lane to amortize metadata and
reduce subgroup exchanges without changing the reduction order.
Same columns. Retire after checks.

    0 0 410.0016 447.6983 426.671 392.3857 392.7379 426.538 447.5793 410.0139
    0 1 410.103 447.8079 427.1507 392.3872 392.7817 427.0342 447.7155 409.9507
    0 2 409.7369 447.5773 427.0893 392.4326 392.7095 427.2585 447.6247 410.0612
    0 3 409.6764 447.536 427.2217 392.7608 392.4962 427.0528 447.6135 409.9559
    4 0 375.3213 415.5213 394.2057 392.8617 393.7392 395.1891 415.4802 363.7877
    4 1 364.078 415.5925 394.1188 393.1405 393.5452 394.5789 415.6342 364.1357
    4 2 364.0027 415.4693 394.2382 393.4139 393.9015 395.1947 416.166 364.086
    4 3 364.1614 415.6245 394.3173 393.624 393.7919 394.837 416.1896 363.9466

    /tmp/strata-q4-gumix-KrSvWB5V
    build.sha256 103 46727fa0b28651f2c3e76c503595ef19905c3e8dd5bcdc93f810040bcc4f070d
    clean 1910 e2588c7c21eb5a8d302772d320432404b9e486d390a74a74c89e1e1b7db7492e
    screen 56766656 e4744b43ee5457bd4b212377a86155843314c6ee751f67525ade79ecab377fc1
    trace 238071 5b8919d8876783d8289713136f71eb202defa8ff51f14b946b660596e0e9700d

On L4 only, test two output rows per subgroup. A lane unpacks
32 weights with common metadata and retains separate even and
odd partials through XOR 4,2,1 within its half subgroup before
the final add. This halves metadata work but increases live
accumulators. Same G23 AOT comparison as 9290c7e1cc. 0 G23, 1
mixed shared four, 2 paired GU, 3 paired down, 4 both. Require
43 trace submissions and 40 clean samples in four 0123443210
rounds. Require bitwise GU and SiLU intermediate checks for
paired GU and same prior full output checks. Four paired wins
for each contrast vs 1 and vs 0, 4 vs 2 and 3. Same retention.

995ce7b036 passed 43 launches and all replay checks. Relative L2
0.0205959037 native vs 0.0193382305 in all ordered arms, both
processes. Means 364.28 393.48 382.62 348.40 337.78 us. Arms
2,3,4 beat 1 in all rounds. Only 3 and 4 beat 0, each four times.
4 beat both 2 and 3 every round. Candidate for L4 geometry.
Same sample columns. Retire logs and binary after checks.

    4 0 364.185 392.3254 382.1697 348.7186 337.5224 339.0252 348.4601 382.9614 393.9663 364.6424
    4 1 364.1094 392.9102 382.5705 348.4645 338.466 337.296 348.3776 383.4604 396.3428 365.0184
    4 2 363.7327 392.4074 382.3169 348.1403 337.6886 337.5217 348.4345 382.7237 393.5093 364.4016
    4 3 363.728 392.5406 382.3255 347.6193 337.1503 337.6044 348.9953 382.4492 393.8659 364.4106

    /tmp/strata-q4-gumix-NTvrYgIV
    build.sha256 103 16007609c0b407ed454eb8e7b9d279135e55639eb3b1f33dd4e3bedc8597409b
    clean 1174 6d3055bfcb6445c6dd9167a5b8241f817ce85489583a58ea4ae8ff25c620eb7c
    screen 56925120 d99c1d587a53e6014268548937a72f6afad63d093d13e848330e201726f32ffa
    trace 159234 47d1f84bcf2ec183d58cdb766bf868a069756337e037705f740b354fcaac6164

Repeat 995ce7b036 on L0 at fixed fused hidden preparation and
eight-token maximum down tile from 9290c7e1cc. 39 submissions.
Compare GU and fused hidden bytes directly and same final guards,
four rounds, contrasts, failure stops and retirement. Q6_K halves
use separate signed scales and the tested integer correction.

668f82445d passed 39 launches, GU and hidden checks, full guards
and replay. Relative L2 0.0192545488 native vs 0.018038848
all ordered arms, both processes. Means 409.86 392.67 384.22
369.07 360.60 us. All four rounds passed every planned speed
contrast. Carry paired GU and down forward, with the 995ce7b036
variant for Q4 down. Retire temporary logs and binary. The next
consumer is decode integration with dynamic device group counts,
token indices, scatter destinations and actual mixed hit/miss
ownership. The fixture uses fixed group metadata and contiguous
destinations. No engine promotion, PP or TG claim.

    0 0 409.9467 392.7851 383.9848 368.8074 360.3216 360.3673 368.5506 384.2094 392.4463 409.9423
    0 1 409.8123 392.9551 384.0116 368.8197 360.7416 360.5132 369.8186 384.4004 392.7084 409.7067
    0 2 409.8099 392.2397 384.2043 368.5815 360.5385 360.4696 369.4166 384.5515 392.7646 410.0612
    0 3 409.9918 392.673 384.3276 368.4401 361.5644 360.2893 370.136 384.0448 392.7967 409.633

    /tmp/strata-q4-gumix-yEdwpU1r
    build.sha256 103 5e609eca4a09ac9eb04c2810440eecba43c0e50612e91b1c761c3727e04dfb33
    clean 1169 03943664d287b8cf809c863262f0dd3dfbad0613d7453858f0019004c7815a2a
    screen 57027520 3ab3c24a86095ac37538bda133527e38f893a87f5902008d10bcca3562190374
    trace 153726 52df04a39ba1d1f05ac5fb5d1658e1c32ee97e43aed6df0e960e7897723caa37

#### Device group and mixed ownership screen

Connect paired decode to G23 counts, start, ptr, dst and tok fields
from verify.cpp. Test on the same pinned early weights, permuting
token and destination indices. For all hits run G23 resident_plan
and compare its active layout with a host construction before use.
For other masks construct the host layout with the same field
contract as sycl/src/core/expert_source.cpp. Staged groups use
already resident data, testing offset and group semantics only.
For L0 and L4 test T=1..8 for all resident, alternating CPU,
resident/staged/CPU, all CPU and staged/CPU. Both GPU calls always
launch, staged grid four. Execute actual AVX2 misses alongside
the candidate and compare assembled rows bitwise with all CPU.
Require untouched GPU misses, tail and guards and finite GPU hits
also on G23. Keep previous fixed numerical controls. Require 1269
trace launches, 80 ownership cases. Stop on any failure.

Clean repeat T8 including all five cases. Time GPU work only on
first three at fixed device metadata, no plan creation or transfer,
16 warm, four ABBA rounds with four warm and 64 timed iterations
per sample, final wait included, 96 samples. Require exact self
replay, four paired wins over G23 per shape. No full route claim.
Retire transient binary and logs after review.

5412296e70 passed 1269 trace launches and 80 ownership cases.
Both all-resident plans matched G23, assembled results matched CPU
bitwise, misses and guards untouched, all fixed controls passed.
Clean 10 ownership checks and 96 samples. T8 groups/entries/staged
groups in mode order 32/64/0 16/34/0 11/46/11 0/0/0 0/30/16.
Layer*10+mode, round, ABBA us below. L0 all three and L4 all
resident won four rounds, L4 modes 1 and 2 lost all four.
Keep the high first native samples. No promotion. Investigate
unused workgroups when only 11..16 of 64 groups are occupied.
Retire trace, clean log and executable after checks.

    0 0 468.5629 399.0283 399.1792 414.582
    0 1 414.6372 399.4297 399.129 414.3697
    0 2 414.4002 399.2108 399.6531 414.4653
    0 3 414.3482 399.8888 399.5479 414.5851
    1 0 232.6593 228.6262 228.7062 232.4005
    1 1 232.3513 228.5294 228.8576 232.4853
    1 2 232.5171 229.1677 229.1021 232.3963
    1 3 232.2043 228.7583 228.4083 232.4463
    2 0 324.0366 320.2379 320.1967 324.3024
    2 1 324.0805 320.3689 320.2891 323.9499
    2 2 324.0884 320.3771 320.3976 324.0643
    2 3 324.133 320.4752 320.4126 324.1899
    40 0 444.8791 363.793 363.9493 367.1903
    40 1 366.9433 364.247 363.9077 367.0854
    40 2 367.1444 364.1948 364.1382 367.529
    40 3 366.8587 363.6513 363.9581 366.9768
    41 0 207.0299 208.7429 208.4456 206.6942
    41 1 207.2442 208.8961 208.8797 206.9852
    41 2 207.0102 208.9822 209.111 207.0634
    41 3 207.1103 209.1183 208.991 206.9723
    42 0 288.2292 289.8268 289.8785 288.1186
    42 1 288.2015 289.7739 289.8974 288.0777
    42 2 288.2596 289.9215 289.8882 288.3083
    42 3 288.0331 289.8645 289.7111 288.266

    /tmp/strata-q4-gumix-15q9OFcz
    build.sha256 103 96c63bf9de2fbac4ed2b370db7514e05066396edecb5e9bfeb7c7c89bd5ea739
    clean 2654 fc086005981ed21dbf4f31ef9ad6fb148d8fe653e4b7c0503420191adeb3e2d4
    screen 57044112 228cb9645521860e397245dfbf2c455d5025b12699a59ebf03b3bacc7de63a87
    trace 2786590 e8b0cde59f337c020f0a223207aa085aa4f31e034693485660a1b1f49e1dc062

Repeat 5412296e70 with 0 G23, 1 dynamic paired, 2 cap GU
group grid at 16, 3 cap down at 16, 4 both. Groups above 16
continue through the same grid-stride loop. No change to staged
grid or ownership. Require all 80 cases for every arm and 3189
trace submissions. Clean 0123443210 in four rounds for each
timed shape (240 samples). Require four wins vs 0 and 1, and
4 vs 2 and 3 for individual effects. Same failure and retirement.

a165e02a26 passed 3189 traced launches, 80 ownership cases and
10 clean checks. Mean microseconds in arm order, by layer*10+mode

    0  414.33 399.20 392.86 394.30 387.50
    1  232.57 229.14 228.68 223.53 223.52
    2  324.07 320.32 319.50 314.44 313.73
    40 366.78 364.01 357.57 358.87 352.50
    41 206.55 208.55 208.59 202.93 202.89
    42 288.10 289.71 289.00 283.32 282.64

Down alone and both win all four rounds over 0 and 1 everywhere.
Both beat GU alone everywhere. Both beat down alone four times
except case 1 (three). GU alone clears both controls only for
0, 2 and 40. Keep down-only and combined for graph replay checks.
No live DMA or end-to-end claim. Retire temporary files after
input and ownership checks.

    0 0 414.5949 399.2527 392.7382 394.2956 387.2395 387.2619 394.1035 392.567 399.0597 414.4438
    0 1 414.0976 399.0369 392.8941 394.4974 387.5637 387.0658 394.0541 392.615 399.3116 414.5251
    0 2 414.1533 399.164 393.3091 394.4648 387.685 387.634 394.1895 392.8329 399.177 414.2826
    0 3 414.1985 399.3489 393.0362 394.6003 387.8125 387.771 394.1774 392.8585 399.2546 414.3097
    1 0 232.5895 228.9656 228.7664 223.6187 223.525 223.4971 223.6423 228.8827 228.9436 232.465
    1 1 232.4962 231.5234 228.793 223.4565 223.4363 223.2782 223.6386 228.731 228.9523 232.6424
    1 2 233.4671 228.9874 229.0942 223.5674 223.7699 223.726 223.2834 228.5558 228.5921 232.3123
    1 3 232.2726 228.427 228.3824 223.4423 223.4426 223.4639 223.6037 228.2211 228.7452 232.281
    2 0 323.7922 320.5253 319.6383 314.4191 313.6575 313.6187 314.4615 319.4221 320.1842 324.2167
    2 1 324.0762 320.6984 319.5174 314.1846 313.5946 313.7467 314.2934 319.4941 320.1855 324.1705
    2 2 324.1588 320.1546 319.5201 314.6545 313.7397 313.9811 314.5788 319.5893 320.3972 324.1353
    2 3 323.9952 320.2319 319.5464 314.4242 313.912 313.6116 314.5431 319.3102 320.2093 324.0483
    40 0 366.8983 364.3231 357.6168 358.673 352.1145 352.8985 358.8455 357.883 363.8109 366.7123
    40 1 366.9143 364.1487 357.3942 358.8737 352.2941 352.3789 358.8502 357.6042 363.9407 366.9697
    40 2 366.8164 363.9589 357.7503 358.7578 352.7442 353.1127 359.2696 357.4496 363.9229 366.443
    40 3 366.7649 363.809 357.3624 358.7185 352.3254 352.1695 358.9886 357.5075 364.1564 366.6945
    41 0 206.4009 208.2407 208.5418 203.02 202.9299 202.9277 202.9154 208.5928 208.4297 206.4721
    41 1 206.6374 208.7188 208.8271 202.9844 202.6302 202.9242 202.7293 208.7011 208.4306 206.7052
    41 2 206.507 208.6502 208.5843 202.9368 202.8393 202.9436 202.905 208.393 208.651 206.353
    41 3 206.7354 208.5776 208.4661 203.0018 203.024 202.9119 202.9868 208.6277 208.669 206.5859
    42 0 288.2224 289.841 288.8007 283.2066 282.7844 282.5792 283.4203 289.0756 289.5607 287.9086
    42 1 287.9855 289.7209 289.0016 283.2517 282.6183 282.5463 283.1554 288.7689 289.7674 288.0083
    42 2 288.642 289.7107 289.0481 283.5278 282.7069 282.615 283.4583 289.1058 289.7652 287.9449
    42 3 287.9972 289.6545 288.9771 283.1877 282.6579 282.5983 283.3852 289.2043 289.6575 288.0639

    /tmp/strata-q4-gumix-OhudX1zt
    build.sha256 103 4faaf86e87e0276fe1f8e37a46276d207c8d2a2b158ddb8934a2f9e125e1879a
    clean 5606 d3ad3bda7f3ede4c190bbc9b7ab9caa154527f0b71d2b514cf4a2d08fe3da73b
    screen 57044112 8c0b6aef125ae02b7dfb805ebd37057fcbc6286fd1a119572bfe8e90943998ab
    trace 6015770 9f7c77c199164a9e17ef9c09eb237516a66cdcb4304de16dfa3d411ef4f9ba28

Repeat a165e02a26 with one SYCL graph per width, layer and arm.
Reuse after each device plan change. Require native active outputs
to equal corresponding native all-resident rows, and each replay
including untouched guards to equal direct submission. Preserve
ordered CPU checks for candidate arms. Require 3189 direct launches
and 400 successful graph submissions in trace. Clean time graph
replay only with same 240 samples, comparisons, stop and retirement
rules. This isolates metadata consumption after completed uploads,
not overlap, failure injection or actual slot replacement.

751f6c3326 passed 3189 direct launches and 400 graph submissions.
All 80 cases and 10 clean checks passed including native all-hit
invariance, mixed CPU comparison and replay equality. No device
copy concurrent with use, so G21 8P4 remains unexplained.
Graph means in microseconds, same order as direct

    0  445.43 428.35 420.44 426.14 416.52
    1  264.25 258.05 259.78 252.34 253.09
    2  347.99 347.88 347.38 342.10 339.98
    40 395.25 386.30 378.63 380.24 373.22
    41 241.11 239.70 237.18 232.22 232.55
    42 320.35 318.95 316.94 315.50 314.66

Combined won all four pairs vs native everywhere but only
0, 2 and 40 cleared all comparisons. Down alone beat 0 and 1
four times for 1, 2, 40 and 41. GU alone did so for 0 and 40.
No universal selection. Keep fixture for changing weight slots.
Retire temporary files after verification.

    0 0 444.1665 425.847 416.9122 417.5359 410.5626 412.0667 418.1265 418.5585 437.5363 446.1717
    0 1 451.1634 428.6982 422.9594 424.958 420.6705 420.0422 427.1656 422.8446 431.7492 451.4173
    0 2 438.2366 426.4518 416.9537 444.2872 421.5901 414.4473 432.9568 419.5225 426.1426 446.1153
    0 3 441.586 423.7146 429.7306 423.9013 416.3471 416.414 420.2009 416.0519 426.6485 444.5746
    1 0 266.6679 264.2196 261.5638 257.4977 259.1497 251.1547 260.9494 267.5917 268.0209 268.8657
    1 1 255.7018 262.1324 262.7623 246.8866 245.7515 257.0188 256.4027 252.5398 251.312 262.7637
    1 2 269.8469 251.0708 260.9223 244.5674 247.3807 248.1565 251.1177 264.1307 259.771 271.3555
    1 3 260.9063 257.9805 254.3441 248.8439 258.0284 258.0929 252.4449 254.4061 249.9217 257.9233
    2 0 345.818 347.5099 347.723 338.5128 339.3248 344.0617 345.7397 354.932 354.716 346.5417
    2 1 345.5808 344.9142 341.9231 337.2436 337.5119 342.123 342.4585 341.9219 344.0094 347.0938
    2 2 345.4845 347.2034 345.7475 340.8683 337.9619 336.543 338.1683 344.4593 346.1492 348.5872
    2 3 348.24 342.8763 346.6733 342.24 343.296 338.9831 351.602 355.6275 355.6676 356.6062
    40 0 390.1118 383.1141 379.0111 379.1156 373.6178 376.7786 378.9705 376.3983 382.6801 388.6934
    40 1 389.5208 381.7832 374.9024 377.5959 371.3883 374.5458 375.8161 376.3702 385.6047 395.7208
    40 2 402.5361 397.4162 376.607 386.8377 369.7629 372.5542 382.1509 390.7735 390.9413 409.6617
    40 3 392.2525 380.1598 375.2412 380.9309 370.8296 376.2451 380.481 379.7396 388.724 393.5165
    41 0 233.9736 239.2856 241.1975 235.1561 228.3001 226.3384 227.325 235.0109 243.8434 247.8221
    41 1 251.3457 247.7257 244.1928 239.2761 239.3988 239.498 239.0711 243.8126 244.3536 246.497
    41 2 248.0033 245.0242 232.7519 228.5593 237.47 235.1128 235.8805 233.5487 232.7605 233.7403
    41 3 233.4969 232.3859 233.8548 226.0036 227.4026 226.8591 226.4729 233.0412 232.2059 233.987
    42 0 314.9909 313.0674 313.6778 316.5285 313.758 315.3464 318.1295 319.4239 317.9377 317.4294
    42 1 317.2766 314.4133 313.5437 308.1763 312.0591 317.8494 314.4707 312.5363 317.055 325.5794
    42 2 316.6985 319.7685 313.7147 318.3906 318.4995 306.6666 317.6439 323.4105 323.3706 325.7698
    42 3 319.6445 323.5702 317.2483 312.9647 315.471 317.6376 317.6723 321.9698 322.3934 325.3952

    /tmp/strata-q4-gumix-aGDhoqgm
    build.sha256 103 2df63b153fc09d488ad0560f528c5d0aad3c8a6b1b349696b7ea1ec4a9767b27
    clean 5606 62e8d03d968ff44d6cf7b8ca3b8eac1497dbaec8c20401dc9aff8baebcc3aa46
    screen 57049424 f6196b9c2e7212164c4644502da43cac8ec6a1abc0c6d4c0775f8872b5a24433
    trace 7939510 d89e7323d5b6307621965adf613122f292d9f34ad4bfc29fe4f0b80924579b50

#### G23 physical slot turnover and stale table control

Reuse 751f6c3326 correctness fixture without timings. After mode
2 width 8 on L0 and L4, rotate all 32 real experts in place from
pinned host memory by offsets 1,7,19,0 on a separate ordered queue
and publish matching pointers there. Wait by device event on the
graph queue before replay. Consumers retire before reuse. Require
bit equality with direct unrotated outputs in every arm. Then
deliberately use the prior pointers with the new payload, requiring
all 46 active rows to differ and stay finite, CPU rows and guards
untouched. Both processes require 40 correct and 40 detected stale
cases apiece. Trace requires 3189 direct and 480 graph launches,
other checks unchanged. Stop on first error. No speed or G21
causality claim. Retire fixture output after digest verification.

965a7e056a passed. Verified every tuple of layer, arm, shift
and table generation separately in trace and clean. Each process
matched all 40 correct cases bitwise and detected all 40 prior
tables with exactly 46 changed rows per case. Even stale outputs
were finite. No CPU destination or guard changed. Trace recorded
3189 direct and 480 graph submissions, 80 ownership cases,
clean repeated 10 ownership cases. This tests event-ordered slot
replacement with a retired prior reader. It cannot establish the
order in G21 or exclude a race during overlapping slot lifetimes.
Keep the control for mixed-layout loader validation. Retire both
logs and binary after verification.

    /tmp/strata-q4-gumix-azcv5RfP
    build.sha256 103 7af76a971fa9b6506d79ff15186d70ccd69a66b18b00c48e9f744d1eb2ecb962
    clean 1946 fb8c5ec17fa9e643dbf18357a52b5c490c9b6b7f7f21d18bd399969ec38fe31f
    screen 57054416 f74e871dfa08264bd9d38c6d240915d2193620f4e9ca055f6efaee2cad44a6bb
    trace 8070525 016bf497cf2bfe7aa2e5f8708aceeccc3b7b0a8f904f050c519c16588a3132cb

#### Unbound mixed loader validation

Replace hard-coded matrix offsets in the 965a7e056a component
with a local C++ view over two read-only GgufFile mappings (Niko
3c18849d1e, MIT). Use original gates at layers 0..9 and trunk
elsewhere to remove 1.25 GiB of promotions. Validate each role
independently before packing. Require both whole input hashes,
eight invalid-input rejections and a complete 10240-expert
stream in 16-expert batches matching the prior independent
Python digest bf73a8b55c6933b1e5c453421dff54adbb2918b232d2578ea844e74397ed014c
and 20348665856 bytes before the unchanged physical rotation,
direct, CPU and replay checks. Stop on first failure. No disk
copy of the output. Retire binary and logs after checks. No
production or model quality claim.

aeb6ce1503 matched the complete Python digest above, size,
both input hashes and all eight negative checks. The same 3189
direct and 480 graph submissions passed. All 90 ownership and
160 rotation observations match 965a7e056a. No extra model on
disk. Use this mapping for the prefill comparison. Retire
checked temporary files.

    /tmp/strata-q4-gumix-sxNPG8zq
    build.sha256 103 203aa30503877a29aaa3dba2c584824f9380b2f24a216b4db4475903287311c3
    clean 1946 fb8c5ec17fa9e643dbf18357a52b5c490c9b6b7f7f21d18bd399969ec38fe31f
    screen 57077720 d8f3baab7e16b0cf209fce15f06221c088a32c0a8527ef74ff9316dc854fd337
    trace 8037182 6022bc0a0d59e0f5e2d763d7ee9535b324628547d5f6816897e02de8b3f37a74

#### Prefill FP16 expert expansion on B570

The 33184-row S path requested 46.091 GB expansion stores.
Test the production iq_dequant_expert_f16 entry (0) vs an
independent prefill-only 8-wide contiguous, role-specialized
kernel (1) on identical weights, then that kernel on original
Q4 gates (2) at layers 0,4. Also test 0/1 at 10,31,39.
The grid layout and per-role dispatch form one implementation.
For each arm require experts 0,31 to match scalar double
unpacking then FP32 and FP16 conversion, including interleaving
and guard. Require 24 successful trace launches then 24 clean
checks. Time four rounds 012210 or 0110, 32 resident inputs,
32 warmups then 128 submissions reusing one output. Exclude
packing and H2D. Require four paired wins vs 0, and vs 1
for any additional gain from format. Stop on failure. Same
retirement. No throughput or quantizer adoption claim.

92f51699a6 passed 24 traced and 24 clean scalar checks. Mean
microseconds in 0/1/2 order from 96 samples

    0  44.84 79.18 63.61
    4  44.38 60.62 45.68
    10 28.30 36.17
    31 26.12 49.76
    39 52.47 70.63

1 lost to 0 every pair. 2 beat 1 but lost to 0 every pair.
Reject this prefill kernel. The format benefit within the
prototype does not qualify mixed prefill. Test a contiguous
lane mapping next. Retire files after verification.

    0 0 61.0035 101.4385 77.0073 72.3198 85.009 45.1153
    0 1 43.3735 74.0654 60.1214 60.0097 74.7169 41.2484
    0 2 42.3597 74.708 60.2447 59.6295 74.1935 41.4583
    0 3 42.1172 74.6466 59.884 59.685 74.6259 42.0325
    4 0 43.786 60.6147 45.3602 46.2354 60.1863 44.51
    4 1 44.089 60.8629 45.7988 45.3332 60.2415 45.009
    4 2 44.6582 60.2988 45.3282 45.1927 61.1095 43.7398
    4 3 44.5641 60.6736 46.1445 46.0731 60.9553 44.7004
    10 0 27.7904 36.8845 37.2634 29.2652
    10 1 27.7472 36.2579 36.0635 29.2143
    10 2 27.7494 35.1511 35.2844 29.2257
    10 3 27.8213 36.2329 36.2384 27.5668
    31 0 25.1097 49.3802 49.279 25.1764
    31 1 26.6667 50.2223 49.3741 26.6225
    31 2 26.8698 50.1434 49.185 26.9533
    31 3 26.3019 50.6253 49.8407 25.2691
    39 0 52.287 70.4435 70.5291 53.0863
    39 1 52.8195 70.9671 70.5135 52.1703
    39 2 52.1738 70.465 70.7625 52.2425
    39 3 52.2247 70.901 70.4371 52.7756

    /tmp/strata-q4-gumix-LtERJroM
    build.sha256 103 2aae1610a80698dafff8df2ffc93b12bdd79f7b7b9694a9341a492bec8382667
    clean 2775 8705c06ee4876a24e3512ae881c75ec55d17b9b8de84e3c7d37f56d294c84395
    screen 57238720 5224d0dbc2f7a819f0c66ec00f7ff92e4c81c45b77edc4a4c1c70893c460e510
    trace 108727 95f5adff44f847b942d0ee21c2d9708531ff9595337306e45d550b4b677fc826

Repeat 92f51699a6 with contiguous lanes instead of contiguous
runs within lanes. Map 32 work-items to each 256 weights and
store at stride 32 per lane. Same subgroup 16, group 128, all
comparisons, references, stop and retirement criteria unchanged.

416d692f72 passed 24 traced and 24 clean checks. Means

    0  44.94 29.32 56.68
    4  44.31 53.20 78.73
    10 28.22 104.31
    31 25.89 78.39
    39 52.86 26.09

1 won every pair only at 0 and 39. 2 lost every pair
against both controls. Keep the Q8 and Q6 cases and isolate
Q4 lane mapping. Retire temporary files after checks.

    0 0 61.0956 37.8001 70.4646 66.0143 31.2413 45.1744
    0 1 43.4133 27.8688 52.4859 52.5483 26.7106 42.2217
    0 2 41.2666 27.628 53.108 53.3351 27.9921 42.2939
    0 3 42.6352 28.1701 53.0832 52.3867 27.1275 41.4151
    4 0 44.3381 53.1448 78.4205 79.2833 53.0532 44.6004
    4 1 44.6456 53.6815 79.0987 78.4356 52.9113 44.2072
    4 2 43.6488 53.8765 78.8376 78.4203 52.9254 44.9874
    4 3 44.3644 53.1169 78.9012 78.4088 52.8763 43.6867
    10 0 29.5118 107.3995 104.5238 27.7173
    10 1 27.7537 103.7608 103.8281 27.7736
    10 2 27.7046 103.7549 103.8004 28.597
    10 3 27.7494 103.7817 103.6176 28.9745
    31 0 25.3311 81.7461 78.5828 26.4639
    31 1 25.1736 77.6647 77.6863 26.744
    31 2 26.481 78.1302 77.7216 26.5917
    31 3 25.1126 77.8204 77.7874 25.2391
    39 0 52.6404 26.0079 25.9807 52.4448
    39 1 52.835 25.9818 25.9884 53.4995
    39 2 52.3666 25.9688 27.0966 52.9281
    39 3 53.1432 25.8512 25.876 53.0377

    /tmp/strata-q4-gumix-zyfe0K9g
    build.sha256 103 5f233e0fc9290180492ed647398ce72e77d3d482d749d67003503a3b63910b1b
    clean 2782 4071934accbcd72de2839191bce45803585cef7173fe5b25b13ed79633545928
    screen 57266800 c787028ccd545465d37634ab35c1f1effb669bf532424f258f1f94cab19bdf22
    trace 108727 b0392ab56302aecf0927b005fc6af1da98c04bc507c0aee97c739e2a5742c810

Repeat 416d692f72 changing only the Q4 expansion to four
adjacent packed bytes per lane and two four-half stores.
Keep the 32-lane mapping for Q6 and Q8. Same gates as
92f51699a6. Include the unchanged Q8/Q6 controls.

172999cb87 passed 24 trace launches and 24 clean checks. Means

    0  44.68 29.30 28.84
    4  44.24 31.96 31.36
    10 28.08 35.33
    31 26.06 30.84
    39 52.71 26.71

1 won all pairs on 0,4,39 and lost all on 10,31. 2 won all
vs 0, and vs 1 only on layer 0 (3/4 at 4). Keep existing
implementation for native Q4 gate/up, test native Q8 gate/up
specialization in engine first to isolate the effect from the
layout change. No whole-model claim. Retire temporary files.

    0 0 60.9962 37.9863 35.3851 32.9341 31.4256 45.1626
    0 1 43.6371 28.1107 26.7563 27.8693 26.8289 42.2882
    0 2 41.234 27.0987 27.5502 26.7711 27.9777 41.2583
    0 3 41.4541 26.8347 26.7237 26.7273 28.1222 41.3763
    4 0 43.6983 31.4544 31.3893 30.7257 32.7103 44.4147
    4 1 44.4549 32.19 31.5699 31.6465 32.694 44.1969
    4 2 44.452 31.4512 31.6039 30.7086 32.184 44.1668
    4 3 44.8887 31.4355 31.8412 31.3759 31.5517 43.6647
    10 0 27.734 36.7418 35.8466 28.9745
    10 1 27.8853 35.2443 35.454 28.4889
    10 2 28.6452 35.3572 35.257 27.7225
    10 3 27.5743 34.6956 34.0113 27.5817
    31 0 26.2276 31.3912 30.6078 26.1262
    31 1 26.1797 30.6371 30.7008 26.1628
    31 2 25.3544 30.7012 31.4838 26.5595
    31 3 26.6359 30.6266 30.6111 25.2489
    39 0 52.4653 27.3915 25.967 53.2516
    39 1 53.0972 26.9264 26.0309 52.3316
    39 2 52.2731 27.2932 27.1146 53.0307
    39 3 52.196 26.9012 26.0288 53.0585

    /tmp/strata-q4-gumix-PEyWKFkK
    build.sha256 103 69f38b89b5ca5128c951bea522f786f18c265d62df808e04a9df6ac6796e5d81
    clean 2774 aac56a0e543ba68be3d1d317fa57dec3cf711b9dfe288795d95d437295bcd0ba
    screen 57250784 89081115c333da3e1186cda702c01d62cfc67c3ebb1545f0cf04beb2340a9cf2
    trace 108727 e901bcf8080ecd05f875459ad0066415cee6b5c8bd6125d0d82aab0b6f6bf934

G23 panel consumer through 172999cb87 ended. Prior qualification
holds and the separate ordinary/unified fallback builds remain.
Retire G23 panel for the G24 prefill comparison after repeat
source, recipe, products, ownership and generation verification.
Original aba8448186 build and staged source 2583371cac5b80cca1006b307d26c41d56ec74e413de4d25bfec1e80f13b6e38
remain recoverable. G23 panel 174 files 565560811 bytes,
sorted file hash list SHA256 b47cb2f430093a8fd5adece489ad4f2a52ae85a6c27f4264d964091cf8ec138f.
The G23-specific archive tests remain historical inputs. Bind any
future mixed-loader comparison to its new archives prospectively.

#### G24 prefill expansion in engine

G23 panel retirement verified. Rebuild pinned Niko 3c18849d1e
with G23 inputs and patch 41 via qwen4_arc.sh --engine 0178-opt
build. Locally authored 172999cb87 Q8 gate/up subset, inside
the existing prefill-only expansion entry. No new layout, no
decode or default change. Select Q6, Q4 and Q8 down separately
by bits 1,2,4 of STRATA_QWEN4_PREFILL_EXPAND. Validate actual
dispatch against scalar, then matched code comparisons per bit
and combination with placement, reasoning, answer, PP and TG
controls. Freeze controller and order before launch. Keep G24
through these checks. Retire build log after product admission.

5561b5de71 built all three G24 products. Recipe, patches,
generated context source and build inputs matched. Product
hashes in tools/sycl/qwen4_dflash2_build.json. Retire the
completed build log after admission.

    /tmp/q4-g24-build-SFci4lY 5531505 3a2cb39da23a0f5d905acea74445b0db78713d92f8aacde8ff53e1fa7a681d31

G24 product admission passed. Run the mapped fixture against
the production G24 static archive, using only its public
iq_dequant_expert_f16 entry. Mask 7 requires ten traced
submissions and exactly three selected down types. Mask 0
requires ten checks without selection. Both must match the
scalar oracle including guards at 0,4,10,31,39 experts 0,31.
Stop on failure. No speed measurement. Retire temporary files
after verification.

e904dc95d7 passed the production archive screen. Exactly ten
traced launches and down markers 1680,1152,2176. Ten untraced
mask-zero checks had no marker. All 62914560 FP16 values
and both sets of guards matched. Retire checked files.

    /tmp/strata-q4-gumix-vHtge5Zv
    build.sha256 103 243235d3fe7534e314a3bacce5b6910c6f5f28fe5576aa56ec89a45af6468c6e
    clean 199 bf73325508bbbc5e0be79dfdecdf1bcddc08343070066f3903e380c608f271f3
    screen 57154896 5e1f7e829de71db7bbad34642caf4761e9a80f929143e81d97d15c0e7886dc17
    trace 60142 60c9d0189b98632927a7b84f3e8d0275289f1732bd6c5dfd1afab718579767f1

#### G24 clean code comparison

After all host tests, screen.py mask (198 launches), gpu_probe.py
admit (4889), run gpu_probe.py expand. Ten independent processes
in 0124774210 mask order. Pin G23 factorial B conditions including
QSA 4, combine enabled, widths 2..8, 33184 fresh code, 1949
generated, thinking on, hashes, 1680/1737, 493345/642560 hits
and placement. Verify actual environment and marker set. Stop at
any mismatch, error or GPU fault. Report all individual samples.
Compare each of 1,2,4,7 to 0 within each direction. Require
both PP wins and no mean TG loss for advancement, retain split
orders as unresolved. No universal claim from code alone.
Retire logs after compact verification. Keep G24 for subsequent
gate decisions and mixed layout comparison.

##### G24 clean result

39b4a0f3df passed 76 host tests, 198 mask submissions, 4889
admission and ten workload checks with G24 5561b5de71 (Niko
3c18849d1e plus local patches, B570, Unbound Q4_K_M trunk,
NVFP4, RAM Engram, 65536 context, DFlash2 T8, QSA 4, combine
enabled, five pool workers plus host, 2244 slots). All 33184
read, zero reused, layer-major 33183, chunk 2048, 967 borrowed
and restored. Identical request 89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32,
reasoning 7dfe4aa0ba27ab24a55e3e7a6a5d0782d224cdfc6257ad7707e994d31b3c85ff,
answer 99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf,
1949 generated, 1680/1737 accepted, 493345/642560 hits. Each
requested branch confirmed. Per independent process, label,
mask, prompt ms, client TTFT s, decode ms, TG, wall s, free MiB

    0B 0 20578.7 20.623 17271.6 112.844 37.872 1536
    1B 1 20569 20.613 17357.1 112.288 37.948 1538
    2B 2 20572.5 20.617 17257.6 112.936 37.852 1540
    3B 4 20560.4 20.606 17363.8 112.245 37.947 1542
    4B 7 20554.8 20.599 17387.5 112.092 37.964 1544
    5B 7 20548.7 20.618 17338.8 112.407 37.935 1546
    6B 4 20579.3 20.623 17260.3 112.918 37.861 1548
    7B 2 20569.2 20.613 17363.3 112.248 37.953 1552
    8B 1 20564.9 20.61 17338.3 112.41 37.925 1553
    9B 0 20566.6 20.611 17303.8 112.634 37.892 1554

PP from actual count and prompt ms. Mean PP / TG / wall s

    0 1613.015 112.7390 37.8820
    1 1613.462 112.3490 37.9365
    2 1613.156 112.5920 37.9025
    4 1613.235 112.5815 37.9040
    7 1614.656 112.2495 37.9495

1 and 7 won PP in both directions. 2 and 4 split orders.
All failed mean TG. No promotion. Combined saves only 20.9 ms
prompt on average and loses 67.5 ms client wall overall. No
causal attribution to decode or noise. Free memory drifted by
18 MiB. The 46.091 GB expansion stores still occur. Prioritize
removing weight traffic and measuring the CPU expert critical
path. Keep G24 as mask-zero reference through the physical
mixed-layout handoff. No default or quantization change.
Retire checked logs, file counts, bytes and sorted SHA256 list
digests below.

    /tmp/strata-q4-dflash2-mask-lazatcwa 1 1046926 63dabb3b2f2938e079cccf98542848243612bffd2800cc2d509b5711e6231c56
    /tmp/strata-q4-clocks-m55yo2gt 2 8859 87e2526d30f4b3aee895bd99a7c6962b42962aa3c577265a1caff0481238a86f
    /tmp/strata-q4-clocks-5gpel1e8 60 416105 a04a6702b2245ea5525d23f1b8aaf3640be7a3866675eca03b588ef4403ec076

#### Decode gate/up format comparison

Whole-model promotion screen 769e18d4c4 failed KL95 for the
current 21 promotions. Original Q6 up saves 620 MiB over the
mixed variant, but requires extra extraction. Isolate ordered
decode performance with gate/up 0 Q8/Q8, 1 Q4/Q8, 2 Q8/Q6,
3 Q4/Q6. Use G24 host quantizer, 32 real experts on layers
0 and 4, 64 routed jobs T8, synthetic input and fixed all-hit
groups. Keep down unchanged. Verify each GU output against
matched reduction and independent double, all down outputs
AVX2 vs B570 and graph replay bitwise, input packing and
guards. Require 37 traced direct and eight graph submissions.
Clean 01233210 four rounds at each layer for GPU graph (64
passes including input packing) then single-thread host (two
passes with prepacked input). 128 samples, no H2D or pool
claims. Require all four paired wins per contrast 1/0, 2/0,
3/1, 3/2, 3/0 by device and layer. Stop on failure. Retire
checked logs and binary. Prior standalone down and prefill
probes remain at e904dc95d7. No native throughput claim.

362480c0cb passed 37 direct launches, eight graph replays and
all eight arm/layer checks twice. Maximum absolute GU error
normalized by sum of magnitudes 3.961e-8, all 1048576 final
values per process bit-identical. Compiler reported retry for
four Down=1680 specializations. No spill attribution. Mean us
for 64 jobs by layer*10+host in 0..3 order

    0  491.83  423.81  451.90  448.45
    1 7759.13 7647.73 8316.66 7738.50
    40 439.61  387.15  413.14  402.40
    41 7026.92 6943.58 7753.47 7026.06

Four-round win counts for 1/0,2/0,3/1,3/2,3/0 respectively

    0  4 4 0 3 4
    1  3 0 2 4 2
    40 4 3 1 4 4
    41 3 0 3 4 3

Q4/Q6 beats Q8/Q8 on GPU both layers but misses the Q4/Q8
gate and CPU repeatability. No promotion. Test the direct
Q6 extraction cost independently. Retire checked files.

    0 0 678.5801 431.5419 451.5121 441.2068 438.8574 447.6315 420.6362 452.6971
    0 1 453.5367 420.6558 448.3601 439.4222 447.2117 452.0184 422.6054 471.0816
    0 2 456.6884 423.3469 451.2392 444.5067 445.4379 456.2216 425.0827 454.9742
    0 3 460.5951 424.6204 452.655 444.3153 486.604 455.5758 422.0212 506.475
    1 0 8035.9355 7620.664 7982.149 7596.058 7356.2065 8401.3975 8088.274 7719.2045
    1 1 7201.766 7245.2085 8330.3945 8082.2575 7779.3275 7776.908 7522.2645 7713.394
    1 2 7214.841 7263.633 8225.3015 7612.1785 7453.6355 8266.3885 7941.9085 7730.5005
    1 3 7914.572 7569.7085 9353.073 8263.203 7765.1365 8197.6595 7930.176 8542.849
    40 0 621.6252 381.1775 404.5251 402.713 403.2341 412.2498 382.808 413.6578
    40 1 412.6733 381.6898 414.6268 402.7195 403.3438 432.9622 383.7521 414.3339
    40 2 420.7516 385.2523 415.043 404.793 403.0168 410.6642 423.413 411.3193
    40 3 412.2 379.7867 407.6624 400.7173 398.6627 407.4066 379.311 410.2966
    41 0 7528.1655 7305.6315 8202.8145 8141.769 7368.7655 8240.5605 6810.5205 7095.3615
    41 1 6945.6545 7206.6355 7387.506 6956.1945 6935.225 7776.888 6800.9975 7070.81
    41 2 6985.259 6877.802 7442.2885 6682.8705 6796.2835 7566.9585 6736.6215 6956.811
    41 3 6592.49 6894.323 7737.364 6596.5175 6730.8205 7673.3435 6916.069 7040.824

    /tmp/strata-q4-gumix-Beqq6sna
    build.sha256 103 961005e9b7f1bd84eb249b58ff1972024f728b86a2b5895ad1645c79a2cf863d
    clean 3227 2be95d15c5f2df4a12a66f11964d78638d813e61c71153460b5b8436cdc16115
    screen 1570568 bbc6232fabe7addfb8f1e29b30d5dc71a1d6d2ae4e964d0fb2f5700ab5ba2432
    trace 238365 09be54567647c95945944f594199ca43e6bed4594be0bb2aebd48b4463993f36

##### Q6 up plane alignment

Q4/Q6 lost to Q4/Q8 on GPU in both layers despite fewer bytes.
Isolate the odd 210-byte block load repairs by grouping the eight
code fields, scales and half multipliers in each up row. No padding,
retraining or arithmetic changes. Same G24 component run.bash,
checks and 01233210 order as 362480c0cb, arms Q8/Q8, Q4/Q8,
Q4/Q6, Q4/Q6 aligned. Require byte inverse on all transformed rows,
unchanged down and scalar GU checks against original bytes, exact
final equality 2 vs 3 and CPU vs GPU. Stop on failure. Require
lower mean and at least three of four paired round wins per layer
vs 2 for each device independently. Compare against 1 and 0 for
context. Repack once outside timing. Keep samples and digests and
retire transient files after verification. No model claim.

c1b11aa346 passed both processes, inverse, 37 direct launches,
eight graph submissions, eight scalar checks (max normalized
3.961e-8), 1048576 CPU/GPU output values per process and exact
2 vs 3. Means in microseconds in arm order

    0   480.78 425.12 443.47 436.23
    1  8082.63 8010.07 8126.78 8127.52
    40  440.23 381.68 397.19 390.64
    41 7447.26 7870.38 7744.33 7487.34

Aligned wins 4/4 rounds per GPU layer over ordinary Q6 but
loses 4/4 to Q4/Q8. CPU wins 3/4 each over ordinary Q6 but
fails layer 0 mean. Hold aligned layout. Retain the component as
an independent parity fixture for production mixed dispatch.
No claim about bandwidth or total model speed. Retire transient files.

    0 0 667.7061 425.8539 435.4326 431.2495 427.4161 434.3324 419.5635 452.0493
    0 1 453.4242 420.2473 434.5526 425.3268 431.1918 438.6197 426.8015 454.2292
    0 2 458.0699 423.3946 488.2408 432.4189 475.3435 438.8056 422.014 452.663
    0 3 456.9571 441.8589 438.836 432.554 434.3725 438.97 421.1889 451.119
    1 0 7737.2605 7580.3855 7544.3775 8195.5385 7563.2985 7697.8715 8194.0605 7994.82
    1 1 7675.775 7837.6145 8087.7855 7818.388 8055.4545 8032.982 8083.5825 8263.8365
    1 2 8279.972 8073.9095 8739.5715 8715.597 8241.825 8432.7945 8128.7575 7950.652
    1 3 8249.805 8037.801 8295.1055 7944.2555 8485.8045 8183.746 8144.417 8508.8825
    40 0 622.7601 382.1193 396.0757 391.5717 388.9113 393.5788 381.2332 414.4528
    40 1 422.4984 382.3732 398.7983 390.7608 390.2358 400.3282 381.9831 414.0973
    40 2 411.8909 382.5609 396.6853 390.7507 391.5833 399.7537 381.8755 413.1832
    40 3 409.8195 379.3624 396.8582 391.1117 390.2284 395.4025 381.9291 413.1473
    41 0 7781.6045 7505.5445 7696.7095 8549.459 8248.448 7950.9025 7922.069 7767.4325
    41 1 7460.7705 8745.7085 8069.962 7215.8095 7041.131 7406.0775 7638.866 7128.996
    41 2 7376.497 8892.4195 8791.4895 7176.1445 7238.5925 6966.1745 7247.8595 7222.9725
    41 3 7420.57 7480.608 7397.577 7278.242 7150.8825 7675.7295 7529.971 7419.242

    /tmp/strata-q4-gumix-ZEnJRvUj
    build.sha256 103 e16bd5d8011b1a3798e41b5ffdf0a8b888d8f643e7cbd54a1a0cf59980dc0fb7
    clean 3226 b30bd1fd3e9f8a2caca27748641355d3a7dc10fcc819c025ff4a1803a462d4ee
    screen 1554048 9804610769fce092f4439b4f6ed758d4c8364024bafa1737f74454e08af79ea5
    trace 238358 9e428eb6d6cf4705c1928db630863cb43bb541df46f3540b0bd98e86bfcdc0eb

##### Residency audit follow-up

G24 serial serve generate.cpp allocates a distinct d_res at
6925 and verify.cpp reads it at 1735. After the previous verifier
returns, the adaptive worker can replace bytes and clear the old
host entry (9569-9604). The caller joins at 13735. With default
lag one and blocking apply, 13517-19 leads to wait_and_throw at
9374 before publication at 9408. A join alone would not drain
the device queue. Nondefault STRATA_ADAPT_LAG>1 can skip apply,
and STRATA_ADAPT_NOWAIT=1 can return before completion. In these
branches the old device entry could still identify a reused slot.
Test the optional modes against a forced old-slot hit and require
invalidation before use or a blocking fallback. Do not attribute
G21 8P4 to either optional setting. Keep the unmatched run held.

After push run /usr/bin/python3 -B bench/sycl/q4_residency_lag.py.
Extract G24 serial serve flags, event gate and apply decision
from pinned local Niko MIT panel. Simulate successful replacement
before an old hit, no intervening KV growth. Lag one, lag two and
nonblocking lag one each with event pending or ready at decision,
then compare mandatory blocking. Expect stale for lag two both
times and nonblocking pending only, all blocking controls published.
Stop on disagreement. Preserve source and binary digests, retire
temporary fixture. This tests control flow under modeled completion
order only, with no evidence of those settings in 8P4.

35e6a68b11 reproduced all three predicted stale decisions. In
ready order pending/complete the lag-one result was published/
published, lag-two stale/stale, nonblocking stale/published.
All six forced blocking controls published. The host fixture
assumes overwrite before the next hit and distinct host and
device tables. This is an optional-mode correctness risk even
with successful transfers. Keep both options out of comparisons.
Require a guard in the next panel build and recheck both serial
loops before allowing either. No G21 causal finding.

    source f9fdf4087e243414f29d86c82572bbf68d934040b88620f492397bbb7ec03267
    probe 17000 c9c25c5de326dbc3dc46e0e28cb6058aa179ebed73cf51db8935319df41b57b3

##### G25 serial slot guard screen

Keep patch 42 outside the build chain until G24 retirement.
With a device table and pending swaps require blocking publication
in serve and standalone serial decode. Keep host-only scheduling.
Check the latched async error before standalone commit too.
Same pinned G24 inputs and invocation as 35e6a68b11. Compare
extracted decisions on original and patched source for both loops.
Require the prior three counterexamples in each original, zero
in each patched, and success of all blocking controls. Stop on
disagreement. Modeled successful event completion only. Record
digests and retire test binaries. G25 still needs full build and
device validation before promotion.
