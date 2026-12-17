# Qwen4-35B-A3B on this Arc B570

During extended Unbound tuning, report measured prefill and decode
periodically. Include workload, sample count and remaining gates.
Keep component timings and single high-acceptance results separate
from end-to-end qualification.

**Layer-major correctness hold.** The 0178-opt and unified
Qwen4 engines through patches 01–05 can reuse the host ID
buffer while a queued embedding upload is still reading it.
Use the ordinary path (`--no-layer-major` in the Qwen4 Arc
launcher) pending a corrected build. Hold all earlier
multi-chunk layer-major model qualifications, including
full-context and decode results reached through such prompts.
See [the input check](#layer-major-input-correctness) below.

Prioritize nokeepai Unbound `Q4_K_M` for tuning. Start NVFP4 prefill,
sustained generation and agent-session trials on Unbound. Use its measured
costs to choose candidates and check shared changes on Unsloth before adoption.
Prioritize engine implementation quality. Use settings comparisons to
isolate costs, then improve kernels, scheduling and state management with
explicit correctness, failure handling and performance checks.
Compare the limiting resource with theoretical and sustained rates for
this PC. Estimate recoverable wall time before optimizing a stage.
Compare direct Level Zero and SYCL submission on identical kernel
work. Separate submission, waits and device time, then verify the
benefiting phase in the model. Preserve the safe driver settings.
Target over 2500 tok/s on repeated long Unbound prefill and over
150 tok/s sustained decode. At 33184 input and 1949 generated
tokens this means under 13.2736 s and 12.994 s respectively
(strictly below 1949/150 s for decode). Check model structure
changes under the same quality and compatibility gates. Compare
existing and new encodings against Q4_K_M for size, quality and speed.
Select by end-to-end speed at comparable or lower trunk bits per weight
including metadata and excluding Engram. Hold KV fixed within weight
comparisons. Preserve other routes and stock clocks. Test offline first.
Require equivalent or better model quality as an adoption gate.
Use the same high-precision reference and held-out prompts, with full-vocabulary
KL and multiple complementary metrics across the complete network.
Local matrix errors only diagnose individual operations. Include task scores,
logit KL, long-context retrieval and drafter acceptance. Separate storage
from compute precision. Compare GPU alone with GPU plus Ryzen 5000 AVX2
for prefill and decode independently, including packing, transfers, handoff
and process memory. Limit CPU optimization to CPU-eligible operations
such as nonresident experts. Require the same quantized values to run
efficiently on B570, with device-specific packing and kernels where useful.
Require bit-identical activation rounding, accumulators and final job
outputs across placements by default, including fused operations and handoff.
Only verified floating-point residuals can qualify for the exception in the
linked checks. Retest promising prior failures under new plans.
Investigate discrepancies within and across devices using the
[numerical checks](SYCL_NATIVE16_PREFILL.md#qualification-and-operating-constraints).
For sparse routing, compare both score arrays and selections with an
independent calculation, including ties and causal boundaries. Distinguish
changed positions from changed membership. Treat speed and
quality metrics depending on suspect code as unreliable until verified
and rerun. Evaluate the encoding separately with fixed arithmetic.
Do not require AVX-512 or VNNI. Check saturation of
pairwise integer products. Avoid BF16 in CPU-eligible inference including
activation inputs. On B570 treat lower-bit floats as storage savings and
charge conversion costs without assuming faster GEMM than FP16.
Start KV experiments near 8 bits with unchanged weights and
check placement through physical 1M. Defer new 4-bit KV. Plan quantization-aware
training after kernel and numerical contracts stabilize. Keep experimental
weights separate from installed files. Use /data/llm_models for source
downloads. Converted models intended for inference may use the usual
Strata directory. Tune or replace the drafter independently, recording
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

The measurements and exact test sources through this
section's code and six-turn screens are available in the
[Qwen4 drafter trial at 8076b14a57](https://github.com/yqYo1/Strata/tree/8076b14a57dc090b6df94d2b21a8509e9c29fe44).
Paths to trial-only patches and launchers in this section
refer to that source. Preserve the working B launcher here.
The physical fills passed with fixed placement. Keep the
observed adaptive replay and output-count failures open,
including the final predicted token and the next request.
Neither selector passed both workload screens. The independent
varied-prose and window trials still use this temporary build.
Review its remaining consumers after those comparisons.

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

#### Streamed replay at native 1048576

Input revision b9818b95d6, controller 367206ee00, observer
identities 0d71136ccd and 6e812a9261 native build. Fixed
placement on Unbound, Q4 DFlash2 spec 8, NVFP4, RAM.
Both processes had 2033 expert slots and an initial prompt
buffer budget of 687 slots. Free VRAM 371 and 372 MiB.
KV used 5120 resident pages per layer (20480 tokens) with
5.63 GiB pinned host storage. Corpus SHA-256
`cc5725f65244cb179e0499703898d10f409511abc1a5a73e14eabf1be51bd09a`.
Initial 1048559 fresh tokens in 1371069.1 ms with ESIMD
DPAS. Diagnostic only. One result cannot qualify clean
speed or establish a bandwidth ceiling.

Saved 7522610444 bytes at 1048559 in 8480.4 ms. SHA-256
`4984539ab5d09220b5f2fb6e90a639e29e5ea078447bcab0cdcce9d2e616d7ee`.
The two warm and one fresh native restore intervals were
10925.6, 9600.4 and 10537.6 ms. Replies including the
immediate fingerprints took 49011.1, 46459.1 and 48270.8 ms.

All 22 warm and 10 fresh observations passed. Both processes
refused a full prompt plus one output. Test-only FILL reached
the physical limit three times. All live target fields, IDs,
30 GDN fingerprints and new DFlash2 K/V agreed through the
nine extents from 1048568 to 1048576. The whole 2047-row
draft ring agreed on warm replay. In the new process 2038
to 2030 older rows are absent by design. Expert hits per
320 at the nine points were 60/78/69/60/48/69/61/63/66
in all three passes. Final IDs 025cadae16312e70, target
KV 740a3e9e8013a354, suffix 3cc6f7cc2e010c51, warm ring
5daced58e9d81f7d. No overflow, driver fault or live worker.

|Cumulative observation since reset|Calls|Lookups|Misses|Requested miss bytes|
|---|---:|---:|---:|---:|
|1048559|10|5130|5130|11819520|
|First fill to N|110|92420|43412|100021248|
|Warm replay to N|100|87290|41251|95042304|
|Fresh replay to N|100|87290|41251|95042304|
|GEN after second warm RESTORE|50|56480|21393|49289472|

Each requested NVFP4 page is 2304 bytes. Duplicate requests
can occur. These counters do not measure bus traffic.
The normal eight-output GEN at 1048560 verified widths
1/1/2/4/3 and committed 1/1/2/3/3. Five of six offers
accepted, ten rows committed, two excess. Check the
length and EOS fix before adoption. Physical replay with
fixed placement leaves adaptive, HTTP, clean speed and
task quality open. Keep this generation for the matched
drafter and FP32 window comparisons, then retire it and
the observer. Retire the spent 1M fixture now.

- ~/.local/state/strata-sycl/q4-context-1048576-u_u1veik 4 7522680927
  `51b7b419f2100048b117c2ba28ba47235a4b9d9f575c7d8981fa71e4039c37da`

#### Initial placement in the drafter comparison

For both drafter and window cases use the fixed Niko calibrated
ranking file (81944 bytes, SHA-256
`0e0001755c0483faeab341816dbc47e98e0cfc465b4e1d64530f6e43b8b5a628`).
Require the exact native profile path, no profile save, 10240
ranked pairs, 2244 of 2244 initial slots and slot zero verified.
Check the hash before and after each process. Keep subsequent
native adaptation separate from initial placement. Pin ghq
1.12.0 by size and hash and append its resolved binary directory
for the launcher. Keep bench.sh on the pinned venv. Retain
the comparison order, workload and gates above. No inference
inputs or native build change.

#### Unbound drafter comparison on regular code

Use the matched draft and placement plans above at
`3da716b579ee8169827cff484d41dd541867ff30`.
The native binary identities and build inputs from
`6e812a9261f0ffc3c325d1c0ff4e3f340f8ce997`
were rechecked before launch. Native strata 163015752 bytes,
SHA-256 `76486982a9998bbef3fc32d583b245bd223b9ce9823abe04cfdf34c90507298c`.
The committed clean harness verifies the initial map, process
ownership, journal and actual server options. The per-request
engine numbers include the production prompt and verification
work. No per-kernel timing is enabled. Device saturation and
link traffic cannot be inferred from these samples.

Each fresh worker completed the standard warm-up, calibration
and prompt warm-up before one measured request. The order
below is chronological, starting at triple zero. Each read
33184 fresh tokens, zero reused, with thinking on. PP and TG
are tokens per second. First is client time to the first
nonempty reasoning or content. Wall covers request to final
event. Draft is accepted/offered. Use the full output hash
for comparison and show its prefix here. The aggregate uses
unweighted process means and pooled acceptance. Lower prompt,
first output and wall times are preferable.

Request SHA-256
`89d5b557bde32636ffd92ee7717d4f3a9ba7b9188b5044b14dd7866dd6dd7c32`.
All nine hash-chain journals passed verification after
closure. Warm-up reads were 45, 265, 911 and 1028. Every
request returned 5578 answer characters with a normal stop,
SHA-256
`99ceca676fbc02b8d8ba5ba58310339f19d54d2898d5c3ed477eda65220515bf`.
Reasoning length was 351 characters except 361 for 1-B
and 447 for 2-Q. Output length includes reasoning.

|Process|Free MiB|Prompt ms|PP|First s|Out|Decode ms|TG|Draft|Wall s|Answer|
|---|---|---|---|---|---|---|---|---|---|---|
|0-M|1001|27298.8|1215.6|27.352|1952|28958.6|67.407|1694/1700|56.281|99ceca67|
|0-B|1041|25989.3|1276.8|26.049|1952|26299.4|74.222|1689/1736|52.317|99ceca67|
|0-Q|1171|27690.1|1198.4|27.739|1952|26671.8|73.186|1688/1736|54.384|99ceca67|
|1-Q|1171|26508.4|1251.8|26.557|1952|25334.7|77.048|1690/1734|51.867|99ceca67|
|1-M|1001|26141.9|1269.4|26.236|1952|29323.4|66.568|1697/1705|55.530|99ceca67|
|1-B|1041|26538.3|1250.4|26.586|1955|24926.6|78.430|1690/1732|51.486|99ceca67|
|2-B|1041|25585.5|1297.0|25.634|1952|25164.7|77.569|1694/1723|50.771|99ceca67|
|2-Q|1171|25963.9|1278.1|26.014|1971|26291.1|74.968|1694/1758|52.279|99ceca67|
|2-M|1001|26669.3|1244.3|26.720|1952|27839.5|70.116|1694/1700|54.534|99ceca67|

|Arm|Mean TG|Mean prompt ms|Mean first s|Mean wall s|Accepted %|
|---|---|---|---|---|---|
|M|68.030|26703.3|26.769|55.448|99.61|
|B|76.740|26037.7|26.090|51.525|97.73|
|Q|75.068|26720.8|26.770|52.843|97.02|

|Change|TG %|TG wins|Prompt %|First %|Wall %|Screen|
|---|---|---|---|---|---|---|
|M to B|12.80|3|-2.49|-2.54|-7.08|pass|
|B to Q|-2.18|0|2.62|2.61|2.56|miss|
|M to Q|10.34|3|0.07|0.00|-4.70|miss|

All three qualify as strong-acceptance here. Only the
BF16-selector DFlash2 passed this workload against MTP.
All three B runs generated faster with lower total client
time. TTFT and prefill improved on average with two paired
wins each. Q4 freed 130 MiB more than BF16 at equal initial
slots. Its TG lost every pair to BF16. Against MTP the Q
prompt mean rose 17.47 ms and mean first output rose about
0.67 ms at journal precision. The small misses do not
establish a repeatable slowdown, and the original gate
still failed. No promotion. Adaptive cache activity and
the two changed generation lengths limit attribution.
Unresolved checks include agent and low acceptance, active
placement changes, exact output budget and termination,
handoff, default settings, Unsloth and unified delivery.

Retire the closed regular-code logs after publication.
Keep the generation for the other independent comparisons.

- /tmp/strata-q4-draft-code-843sqv7m 54 371867
  `75526dfa175ce9756fa1b9b87369a2f9653f37a72ea5efa49887e97617749f12`

#### Unbound drafter comparison on agent sessions

Same build, native hashes, 65536 context, initial map,
RAM Engram, 4096 layer-major prefill, drafter settings
and pinned bench.sh as the regular code comparison.
Enable prefix caching and keep the normal adaptive cache.
All nine independent processes use the warm-up and
calibration workload before six measured turns. The 32K
long-input check after the session is separate. Verify
the complete journals after closure. Require thinking and
a visible answer for every turn. Initial request SHA-256
`68481bc3ca4f1b8bb8a6e7b19e91d7299f4d157e86458e46479441a8f8a31cf7`.
The number of distinct request bodies by turn was
1, 4, 5, 5, 5, 5.

DFlash2 retains the normal ring log, the per-row history
used for replay. Timing and ring stats are disabled.
The ring setting also exists in the M process environment,
where no DFlash2 network is loaded. This comparison covers
that functional configuration. Turning off the log would
change reconstruction behavior. Initial placement equality
does not fix later adaptation. Read and reuse count actual
tokens. First sum adds the six client first-output times.
Use total generated tokens over the sum of engine decode
intervals. Wall spans the first request to the last reply
including client gaps. Compare the process means and paired
TG wins. The prompt and first-time gates apply only to the
fixed long inputs.

|Process|Free MiB|Read|Reuse|Prompt ms|First sum s|Out|Decode ms|TG|Draft|Wall s|
|---|---|---|---|---|---|---|---|---|---|---|
|0-M|1001|14398|30151|42689.9|42.940|1087|27544.5|39.463|711/915|70.283|
|0-B|1040|13666|30830|42203.6|42.454|1146|29626.9|38.681|659/794|71.879|
|0-Q|1171|13667|30577|40843.4|41.078|983|24612.4|39.939|568/702|65.507|
|1-Q|1171|13667|30858|44360.1|44.627|1122|28759.1|39.014|638/776|73.173|
|1-M|1001|14398|30151|41498.3|41.737|1087|26777.8|40.593|711/915|68.325|
|1-B|1041|13666|30830|41569.8|41.841|1146|29869.8|38.367|659/794|71.506|
|2-B|1041|13666|30639|42250.0|42.484|1042|25745.5|40.473|619/753|68.039|
|2-Q|1171|13667|30577|42391.1|42.627|983|24420.5|40.253|568/702|66.858|
|2-M|1001|14398|30151|43163.3|43.437|1087|26845.7|40.491|711/915|70.064|

|Arm|Mean TG|Mean prompt ms|Mean first sum s|Mean wall s|Accepted %|
|---|---|---|---|---|---|
|M|40.182|42450.5|42.705|69.557|77.70|
|B|39.174|42007.8|42.260|70.475|82.74|
|Q|39.735|42531.5|42.777|68.513|81.38|

|Change|TG %|TG wins|Prompt %|First %|Wall %|Screen|
|---|---|---|---|---|---|---|
|M to B|-2.51|0|-1.04|-1.04|1.32|miss|
|B to Q|1.43|2|1.25|1.22|-2.78|pass|
|M to Q|-1.11|1|0.19|0.17|-1.50|miss|

Per-turn journal values in the same process order. The
body prefix identifies the request. First and wall are
client seconds, prompt and decode are engine milliseconds.

|Turn|Process|Body|Read|Reuse|Prompt|First|Out|Decode|Draft|Wall|
|---|---|---|---|---|---|---|---|---|---|---|
|1|0-M|68481bc3|540|0|4634.3|4.667|92|1865.0|68/82|6.502|
|1|0-B|68481bc3|540|0|4767.3|4.799|95|1720.0|69/75|6.490|
|1|0-Q|68481bc3|540|0|4421.9|4.450|91|1514.6|63/68|5.941|
|1|1-Q|68481bc3|540|0|4393.5|4.422|91|1417.7|62/69|5.815|
|1|1-M|68481bc3|540|0|4834.6|4.867|92|1789.3|68/82|6.628|
|1|1-B|68481bc3|540|0|4680.6|4.714|95|1478.9|69/75|6.163|
|1|2-B|68481bc3|540|0|4398.9|4.427|92|1525.2|66/72|5.928|
|1|2-Q|68481bc3|540|0|4450.9|4.478|91|1491.1|63/68|5.945|
|1|2-M|68481bc3|540|0|4550.6|4.578|92|2014.4|68/82|6.569|
|2|0-M|a00aa523|3043|536|8428.5|8.462|193|5182.6|110/143|13.618|
|2|0-B|18dc141d|2946|636|8005.3|8.043|178|5472.2|94/139|13.484|
|2|0-Q|91b51505|2946|632|7702.2|7.741|170|5130.6|91/127|12.841|
|2|1-Q|91b51505|2946|632|8535.6|8.572|181|5242.6|97/118|13.784|
|2|1-M|a00aa523|3043|536|7137.1|7.165|193|5157.5|110/143|12.301|
|2|1-B|18dc141d|2946|636|7142.2|7.174|178|5877.3|94/139|13.027|
|2|2-B|62788c64|2946|633|7878.6|7.915|157|4319.7|85/108|12.205|
|2|2-Q|91b51505|2946|632|8293.8|8.328|170|4734.0|91/127|13.035|
|2|2-M|a00aa523|3043|536|7896.3|7.935|193|5499.9|110/143|13.405|
|3|0-M|3faa8ffb|1662|3575|5910.2|5.950|223|5624.4|144/189|11.541|
|3|0-B|e3e301fe|1464|3761|6006.5|6.049|188|4842.3|97/126|10.854|
|3|0-Q|ad2690e1|1464|3749|5735.9|5.774|160|3820.9|93/116|9.563|
|3|1-Q|1e728710|1464|3760|6379.1|6.428|205|5743.0|114/146|12.128|
|3|1-M|3faa8ffb|1662|3575|6340.5|6.385|223|5839.6|144/189|12.187|
|3|1-B|e3e301fe|1464|3761|6114.6|6.175|188|4809.0|97/126|10.944|
|3|2-B|e5c4ee7d|1464|3737|6809.4|6.848|186|4277.8|109/139|11.093|
|3|2-Q|ad2690e1|1464|3749|5707.5|5.753|160|4186.0|93/116|9.900|
|3|2-M|3faa8ffb|1662|3575|6192.0|6.246|223|5640.9|144/189|11.839|
|4|0-M|75735d46|3601|5233|8510.7|8.555|203|5247.1|130/164|13.767|
|4|0-B|09bfe277|3373|5414|8604.3|8.653|225|6505.5|116/134|15.121|
|4|0-Q|00e8e91d|3373|5374|8248.5|8.290|188|5393.2|90/109|13.649|
|4|1-Q|62bca85c|3373|5430|8851.9|8.903|219|5870.8|115/141|14.732|
|4|1-M|75735d46|3601|5233|8565.5|8.608|203|5190.3|130/164|13.763|
|4|1-B|09bfe277|3373|5414|8490.8|8.543|225|6014.4|116/134|14.513|
|4|2-B|71ac72be|3373|5388|8314.8|8.358|197|5317.8|107/120|13.639|
|4|2-Q|00e8e91d|3373|5374|8559.3|8.601|188|5145.4|90/109|13.712|
|4|2-M|75735d46|3601|5233|8369.5|8.423|203|4984.4|130/164|13.365|
|5|0-M|75ad2e7e|3002|8830|7435.0|7.485|145|4137.4|88/122|11.582|
|5|0-B|dc1123e3|2794|9013|7157.5|7.205|198|5090.9|117/139|12.258|
|5|0-Q|6c348856|2794|8936|7397.3|7.441|156|3843.9|89/114|11.252|
|5|1-Q|b89db7ac|2794|9023|8420.6|8.477|196|4977.3|111/129|13.413|
|5|1-M|75ad2e7e|3002|8830|7829.4|7.869|145|3634.3|88/122|11.473|
|5|1-B|dc1123e3|2794|9013|7397.7|7.446|198|5186.0|117/139|12.592|
|5|2-B|ed06b38d|2794|8959|7083.0|7.128|168|4626.5|95/126|11.717|
|5|2-Q|6c348856|2794|8936|7799.9|7.843|156|4080.7|89/114|11.888|
|5|2-M|75ad2e7e|3002|8830|8369.2|8.416|145|3796.4|88/122|12.175|
|6|0-M|50b37609|2550|11977|7771.2|7.821|231|5488.0|171/215|13.267|
|6|0-B|25004bbc|2549|12006|7662.7|7.705|262|5996.0|166/181|13.666|
|6|0-Q|a7e09130|2550|11886|7337.6|7.382|218|4909.2|142/168|12.255|
|6|1-Q|a06b115d|2550|12013|7779.4|7.825|230|5507.7|139/173|13.295|
|6|1-M|50b37609|2550|11977|6791.2|6.843|231|5166.8|171/215|11.965|
|6|1-B|25004bbc|2549|12006|7743.9|7.789|262|6504.2|166/181|14.257|
|6|2-B|dcaf80f4|2549|11922|7765.3|7.808|242|5678.5|157/188|13.451|
|6|2-Q|a7e09130|2550|11886|7579.7|7.624|218|4783.3|142/168|12.372|
|6|2-M|50b37609|2550|11977|7785.7|7.839|231|4909.7|171/215|12.705|

All processes also ran three chat requests and the same
4K and 16K checks before the measured turns, then the same
32K check after the session. Each prompt probe generated
24 tokens with zero reuse. They occur at different points
in the worker lifetime. These engine milliseconds and
client first-output seconds are diagnostics for future
placement and length comparisons. They cannot establish a
single time law or sustained generation speed.

|Process|4020 ms/s|16058 ms/s|32049 ms/s|
|---|---|---|---|
|0-M|5769.1/5.804|14834.6/14.880|25780.2/25.856|
|0-B|6354.9/6.386|15014.1/15.064|25317.7/25.401|
|0-Q|6328.1/6.359|15213.2/15.253|25841.5/25.894|
|1-Q|6385.6/6.415|14222.6/14.261|26028.2/26.095|
|1-M|6397.0/6.428|15303.8/15.346|25860.5/25.922|
|1-B|6966.9/6.998|14470.7/14.507|25495.1/25.558|
|2-B|5875.8/5.910|15554.5/15.594|26187.4/26.254|
|2-Q|6613.9/6.649|14796.0/14.836|25696.7/25.759|
|2-M|5963.1/5.993|15244.1/15.283|26257.6/26.332|

All 54 turns stopped normally. Only the opening prompt
is common to all nine workers. Mean first-turn client wall
was 6.566, 6.194 and 5.900 s in M, B and Q order with 91
to 95 generated tokens. The session verdict uses all six
turns. MTP led TG in the mean and beat B in all pairs.
Q passed the selector change against B, with two TG wins
and lower wall time. It missed the combination against M.
Neither DFlash2 arm advances. Draft acceptance alone was
a poor predictor of session throughput. On M, B and Q the
engine prompt totals averaged 61.0%, 59.6% and 62.1% of
mean session wall. Several turns read just 1.6K to 3.6K
tokens. That makes repeated short prefill and prefix
extension important to a separate placement experiment.
Different responses, cached prefixes and draft lengths
prevent attributing session deltas to a single kernel.

Retire the nine complete session folders with the code
logs. Keep this build for independent varied prose and
prefill-window work. No change to the qualified fallback.

- /tmp/strata-q4-draft-agent-r2fpzpct 54 828090
  `f28babe8ebf4738d862fe6a234b724b72a1d64efa9bd2e219ee6b01c4929da52`

#### Unbound drafter comparison on varied prose

Matched MBQ, QMB, BQM per the code screen, same profile,
FP32 window cap 40960, NVFP4 KV, thinking and measurement
definitions. Inputs at `8076b14a57dc090b6df94d2b21a8509e9c29fe44`
match the controller at
`3da716b579ee8169827cff484d41dd541867ff30` and the
same executable and fixtures as regular code. Here M denotes
MTP, B denotes BF16 selector DFlash2 and Q its Q4 selector.
Clean server measurements, no interval timing. Each process
received one long measured request after the standard warm-up,
calibration and prompt warm-up. Read 33254 tokens fresh, zero
reused, allowance 24576. Body SHA-256
`8bb90f4d867345d027c2064c87d1cb7c8e31b8164f085843d41eaeb57707ab8d`.
Verified all nine request chains, client intervals, engine
summaries, accepted and offered counts and cache counters.
Warm reads 45, 265, 911 and 1028 in each. All passed the
normal-stop, answer-length and thinking checks. No detected
driver fault or change in worker settings. PP and TG in tok/s.
Use the arithmetic mean of process rates and pool acceptance.

|Process|Free MiB|Prompt ms|PP|First s|Out|Decode ms|TG|Draft|Wall s|Answer|
|---|---|---|---|---|---|---|---|---|---|---|
|0-M|1001|25434.7|1307.4|25.496|12850|361360.9|35.560|5344/8246|386.825|e1f1c7ce|
|0-B|1041|25303.7|1314.2|25.366|13452|358766.6|37.495|4663/7138|384.101|61ac21cf|
|0-Q|1171|25971.8|1280.4|26.028|12743|334639.0|38.080|4577/6710|360.638|1d1db397|
|1-Q|1171|26082.3|1275.0|26.137|14559|379272.0|38.387|5079/7458|405.383|39546799|
|1-M|1001|25225.1|1318.3|25.282|14238|391263.5|36.390|5704/8793|416.518|20d86666|
|1-B|1040|25763.1|1290.8|25.822|11066|302976.7|36.524|3840/5513|328.772|2a8d4d6a|
|2-B|1040|25814.3|1288.2|25.868|8046|216880.7|37.099|2624/3888|242.722|8b526a95|
|2-Q|1171|25731.1|1292.4|25.790|13834|382611.1|36.157|4691/6642|408.371|10ac03a8|
|2-M|1001|26066.4|1275.7|26.128|16469|450596.0|36.549|6873/10391|476.691|1882453f|

|Arm|Mean TG|Mean prompt ms|Mean first s|Mean wall s|Accepted %|
|---|---|---|---|---|---|
|M|36.166|25575.4|25.635|426.678|65.33|
|B|37.039|25627.0|25.685|318.532|67.28|
|Q|37.541|25928.4|25.985|391.464|68.94|

|Change|TG %|TG wins|Prompt %|First %|Wall %|Screen|
|---|---|---|---|---|---|---|
|M to B|2.41|3|0.20|0.20|-25.35|miss|
|B to Q|1.35|2|1.18|1.17|22.90|miss|
|M to Q|3.80|2|1.38|1.36|-8.25|miss|

|Process|Hits|Lookups|Misses per output|Lookups / 320|Extra rows|Acceptance %|Reasoning / answer chars|
|---|---|---|---|---|---|---|---|
|0-M|4416657|5041280|48.609|15754|2|64.81|26202 / 5245|
|0-B|4602691|5096640|36.719|15927|0|65.33|16025 / 5835|
|0-Q|4263334|4760320|39.001|14876|0|68.21|14127 / 10909|
|1-Q|4877672|5420160|37.261|16938|0|68.10|17178 / 7992|
|1-M|4945280|5545600|42.163|17330|3|64.87|20380 / 9101|
|1-B|3580242|4076480|44.843|12739|0|69.65|19550 / 5141|
|2-B|2643894|2979200|41.674|9310|0|67.49|12707 / 5470|
|2-Q|4440273|5051200|44.161|15785|0|70.63|28054 / 4177|
|2-M|5671489|6395840|43.983|19987|0|66.14|29487 / 9353|

Extra rows compares counted lookups / (40 layers × 8 selected)
with output + offered − accepted. Two MTP processes differ
by a few rows. The counters alone cannot assign the cause.
Misses do not imply one PCIe transfer per miss. Cache contents
after adaptation and active routes can change across samples.

Even the lowest acceptance was 64.81%. This is a second
strong workload. All three TG comparisons passed on means
and wins. All missed prompt and first output. The difference
in B vs M mean prompt time was 51.6 ms. The Q improvement in
TG over M came with +353.0 ms in prompt time and about
+350 ms to first output. The distinct responses and
8046–16469 output range preclude attributing shorter wall
time to faster kernels. Wall is descriptive for prose.
These baseline results do not promote a drafter or establish
weak performance. Continue exact budget and terminal checks,
weak-case classification and matched placement. Separate
the long FP32 prefill window screen from this decision.

Retire all nine closed prose captures after publication.
Keep the executable and fixtures for the imminent window
trace and comparison.

- /tmp/strata-q4-draft-prose-ugdiitch 54 582693
  `df42eb728515dcefadc34ebab73a3aa2d89123032af04da2c31b818f0a2573b9`

#### Unbound FP32 prefill sweep count at 49019

Ran `compare.py window-trace` and `compare.py window` with
`994a4f2301f2d51efd256eec9e891c6970f22da4` on the
`6e812a9261f0ffc3c325d1c0ff4e3f340f8ce997` generation.
Inputs and gates at 3da716b579ee8169827cff484d41dd541867ff30 unchanged.
MIT Niko SYCL 3c18849d1ec6a9d737c05a691b0f339f502da6e5,
patches 01–07, worker 163015752 bytes SHA-256
`76486982a9998bbef3fc32d583b245bd223b9ce9823abe04cfdf34c90507298c`.
Intel B570, 0178-opt, RAM Engram, Unbound Q4_K_M, NVFP4,
65536 context, DFlash2 Q4 selector, confidence 0.6, spec 8,
no suffix, calibrated 2244 initial slots, adaptation on.
Thinking on. Zero reuse, 45-token warm-up then bench.sh
prefill-only minimum 40960. PP in tokens per second. First
is client seconds to the first nonempty stream event with
reasoning or content. Wall in seconds. Out counts short
diagnostic generation. Free is the initial reported margin.

Trace only. A caps at 40960 and B at 53248. With 49018
batched rows, A made two sweeps at W40960 and B made one
at W49018. Both dispatched NVFP4 ESIMD DPAS with FP32
residuals, 4096 outer and 2048 inner chunks. The bank
grows by 8058 × 45136 bytes (346.86 MiB). Reported
borrowed MiB were 2292 and 2639. Lent and returned 1131
and 1306 slots respectively. Lend 1.5/1.4 ms and refill
793.6/999.3 ms are nested in prompt time. Refill
completes before return in both processes.

First long input 49019 tokens, request `9de6f20fc632afc1d928695a32c9abffba2e2bb5971c6acf7c9c00584d44cc61`.

|Process|Free MiB|Prompt ms|PP|First s|Out|Wall s|
|---|---|---|---|---|---|---|
|0-40960|1171|39911.7|1228.2|39.972|24|40.570|
|1-53248|1171|34975.4|1401.5|35.034|24|35.565|

Clean AB BA AB. Same initial layout and workload per
position. No loan trace in these six processes.

First long input 49019 tokens, request `9de6f20fc632afc1d928695a32c9abffba2e2bb5971c6acf7c9c00584d44cc61`.

|Process|Free MiB|Prompt ms|PP|First s|Out|Wall s|
|---|---|---|---|---|---|---|
|0-40960|1171|39533.2|1239.9|39.609|24|40.235|
|1-53248|1171|35046.6|1398.7|35.170|24|35.762|
|2-53248|1171|35153.6|1394.4|35.216|24|35.953|
|3-40960|1171|39034.9|1255.8|39.107|24|39.810|
|4-40960|1171|38845.0|1261.9|38.912|24|39.530|
|5-53248|1171|35071.4|1397.7|35.203|24|35.740|

Subsequent fresh input 49019 tokens, request `7a50cc499ffa554fb69176017949d37fcf06dcdd8b621d4166cd6a72b0f2c1bb`.

|Process|Free MiB|Prompt ms|PP|First s|Out|Wall s|
|---|---|---|---|---|---|---|
|0-40960|1171|38847.4|1261.8|38.910|24|39.391|
|1-53248|1171|34918.5|1403.8|34.978|24|35.476|
|2-53248|1171|35312.3|1388.2|35.369|24|35.815|
|3-40960|1171|39867.5|1229.5|39.936|24|40.405|
|4-40960|1171|39162.5|1251.7|39.223|24|39.664|
|5-53248|1171|34997.5|1400.6|35.058|24|35.594|

|Process|First accepted/offered and reasoning hash prefix|Subsequent|
|---|---|---|
|0-40960|16/16 b72d3e2a2e97|16/19 3692a38d05ee|
|1-53248|17/17 54e5ba83b238|18/19 54e5ba83b238|
|2-53248|17/17 54e5ba83b238|14/15 54e5ba83b238|
|3-40960|16/18 b72d3e2a2e97|17/19 54e5ba83b238|
|4-40960|15/17 77b8e8e471cf|18/20 54e5ba83b238|
|5-53248|17/18 54e5ba83b238|17/17 54e5ba83b238|

|Means|A ms|B ms|Prompt Δ|B wins|A first s|B first s|First Δ|B wins|
|---|---|---|---|---|---|---|---|---|
|First long|39137.7|35090.5|-10.34%|3/3|39.209|35.196|-10.23%|3/3|
|Subsequent fresh|39292.5|35076.1|-10.73%|3/3|39.356|35.135|-10.73%|3/3|

Both positions pass the prompt and client time gates. The extra bank and measured refill cost fit
within the observed benefit of avoiding a second sweep.
No bus counters or attribution of the whole difference
to transfers. Test a balanced partition at fixed sweep
count separately. Keep the current cap until checking
other lengths, real admission, sustained decode at the
benefiting length, agent sessions, context, API and both model
variants on the unified route. The 24 generated tokens
end during thinking. Reasoning prefixes differ even within
A. These samples establish neither state equivalence nor
sustained TG.

Retire the closed trace and clean captures after push.
The last consumer of this development generation has
finished. Before retiring, replay the Git patches and
compare generated input, recipe, dependencies, original
receipts and all final executable identities again.
Private state `~/.local/state/strata-sycl/qwen4-arc-0178-opt-dflash2`
has 174 files and 717617912 bytes. SHA-256 of ordered
file digest and relative path lines
`860121182f204a0e9f28406c0b4815c7f2fdbf1db8ad453073261e1dfa74c02a`. Its native
`~/ghq/github.com/Niko1221/Strata/.worktree/qwen4-arc-0178-opt-dflash2`
worktree contains the 51 staged paths at tree
`232e1dd1047901bbedc2976a04b045e875a4e796`. The recorded diff is
`2f25e43b6971020d8f3527e91bab3d850a265ca7092672e657b15888175fbf1f`.
Retain 0178-opt as the validated B reference and
unified-arc for runtime-dispatch regression. Rebuild
the panel worker from committed inputs for the next
comparison. No production policy change.

- /tmp/strata-q4-draft-window-trace-bzwo_4mj 12 60382
  `4ad00744c8737329b3b1ff5e6f7d7afc0da02c499fca8fb666957397f16cf260`
- /tmp/strata-q4-draft-window-gizo0khf 36 219355
  `9dafca087cb7d2f1e87c47ac9c4f2151ea31f690d31ef206686f223f22ce2a17`

### Isolated Qwen4 prefill QK and PV on XMX

Compare G=8, HD=256, page size four, 2048 and 2051 selected
cells at LV2 on the Intel Arc B570. The paired integer trial at
2722b16b65 reduced the service time for 2048 queries from about
31 to 27 ms at 2048 cells, without establishing end-to-end decode
preservation. At 32768 queries and ten QSA layers, 31 ms per 2048
is 4.96 s if every slice costs the same. This is an extrapolation
to bound the opportunity. Early rows are shorter and cache reuse,
contention and layer time vary. The logical K/V payload is 11.25
MiB per full query for ten layers. The 31 microsecond transfer
minimum at nominal 380 GB/s excludes repeat reads, cache hits,
intermediate traffic, reordering, synchronization, QSA selection
and compute. Actual occupancy and achieved bandwidth are unknown.

The reference uses the user's doubled E2M1 representation with
the independent half-scale and two levels for Q and P. Per 16
selected cells, 256 dimensions and one KV head, QK issues
64 INT8 DPAS, paired 32, or 16 FP16 DPAS. The latter puts
the eight Q heads in A, the 16 cells in B. E4M3 scales times
the doubled E2M1 codes fit exactly in half, including subnormals
of the source scale format. The Q conversion rounds. For PV,
map sixteen cells at a time to K. Use P times the V half-scale
times 256 as a half operand to avoid dividing by a local maximum
and constructing two integer levels. Accumulate and rescale
the numerator in FP32, keep the original online softmax and
denominator. No persistent precision, KV layout, indexer,
drafter, model, clock, or decode change.

Local component code based on this fork's 2722b16b65 prefill
fixture and the committed 01–05 patch set on MIT Niko SYCL
3c18849d. Local half helpers and double oracle. Use oneAPI
2026.2 ESIMD xmx/dpas.hpp interfaces. No other engine import.
AOT bmg-g21. Generate just the measured LV2 NVFP4 variants,
each under its own namespace. Include the production prefill
entrypoint and dispatch. This fixture cannot qualify the worker.

|Arm|QK|PV|
|---|---|---|
|0|B|B|
|1|paired|B|
|2|FP16|B|
|3|B|FP16|
|4|FP16|FP16|
|5|paired|FP16|

Run `bash bench/sycl/q4_prefill_fp16/screen.sh ACTION DIR`
from the committed worktree, DIR a private
`/tmp/q4-prefill-fp16-*/fixture`. After retirement of the
DFlash2 trial generation or its replacement of B, verify
current source and comparison consumers. Use one temporary
component build only until this decision. Retain B and the
unified fallback. Do not build concurrently with engine
measurements. Order build (720 s), check, first and second
(240 s each), 16 MiB per log. Require the exact generated
source, script, dependency, geometry, binary hash and size.
Stop on a mismatch, bound, timeout, failed check or driver
fault. No timing from traced checks or warmup launches.

Trace 36 dispatches on eight queries at widths 1, 127, 2048,
2049, 2050 and 2051 with remapped pages, irregular cells and
unused poisoned IDs. Check normal scales plus full scale-byte
range at 1 and 2050, with smaller queries to avoid saturating
softmax. Require finite outputs, intact guards, exact paired
equality (1 vs 0 and 5 vs 3) and relative L2 <=0.003,
max absolute error / peak magnitude <=0.006 vs double at
each shape. These are component screens for a changed Q
and P rounding contract. Full model and routing evidence
is still necessary.

Use two independent clean processes. At each width 2048 and
2051 use 2048 queries, one untimed checked warmup per arm,
then twelve rotations of the six arms. Reverse slots after
six rotations and invert the starting direction across
processes. Time successful production dispatch plus wait,
timer mean below 1000 ns and at least 5 ms per measured
dispatch. Require lower median and >=9/12 matched round
wins at both widths in both processes for each contributing
unit. Compare 1/0, 2/0 and 3/0. Compare combinations 4 and
5 against 0 and both constituents, including 4/2, 4/3,
5/1 and 5/3. Record interaction effects separately.
Compare eligible half candidates with paired before choosing
a development lead. Never mix the later model gates into a
component decision. Require matched prefill, state handoff,
decode, long generation, agent, physical extent and route
gates on a separate plan before integration.

#### Extra prefill layout and rounding checks before compilation

The review of 0f9b0f0a4d raised a possible factor-of-four K
addressing error. The installed oneAPI 2026.2 ESIMD memory.hpp
at lines 276–322 specifies byte offsets for gather, including
a uint32_t pointer. Keep 128 and 16 bytes per K and scale row
and 8 bytes per 16 coordinates. Pin this dependency. No
change to the math or dispatch from this review.

The original integer / power-of-two queries all fit in half.
Add two off-grid FP32 query cases at 129 and 2051 selected
cells, over 90% changed on conversion before zeroing the
first head. Keep the same error bounds and check all six arms.
These are synthetic stress inputs. For arm 4, use sparse Q
to probe all 256 dimensions of each KV head. Identity V
makes log probability ratios expose score differences. Require
positive probabilities and absolute log ratio error <=0.0012
for 32 cells, allowing two half roundings of probabilities.
For 3, 4 and 5 check exact binary fractions with Q=0, one
nonzero V contributor per coordinate at most and all scale
bytes. Exercise remapped contiguous and scattered IDs up
to the last physical row. No extra code inside a timed kernel.
Require the original 36 traced launches plus 12 and 4, total
52, before collecting any timings. Same budgets and timing plan.

### Independent Qwen4 prefill weighted selection screen

Use the unchanged pinned B SYCL `qsa_block_topk` dispatcher
from Niko1221/Strata (MIT, 3c18849d1e plus the B patches),
including steps and active block bound. Main independently
authored the fixture and candidate from that source contract.
Keep the existing FP32 score order, four-cell blocks, versioned
KV and weights, and all decode routes. No other engine code.

At the 1M upper bound the wide selector can visit the whole
score row in four digit passes and two output passes. For a
triangular prefix over ten layers this extrapolates to about
30 TiB of logical FP32 loads before subtracting small/direct
cases. If all loads reached DRAM, 380 GB/s would imply about
87 seconds. Cache, register reuse, compiler lowering, contention
and actual bus utilization remain unknown. The 256-query terminal
score tile alone occupies about 256 MiB at 1M. Isolate the
selection dependency before attributing wall time to traffic.
This excludes scoring, page resolution and attention.

Arm 0 uses the production dispatcher with default policy.
Confirm the unchanged B device guard, normal wide and register
routes and absence of scan override. Arm 1 replaces the 1024-lane
wide or register algorithm by a single group of 256 with SG16,
one histogram per subgroup, weighted scan and ordered output.
The team partitions, counter offsets and stable emission use the
same work division. Treat this full selector as one alternative.
Arm 2 adds ordered compaction at the high byte. Keep all blocks
through the winning bin if they fit 1536 entries in local memory.
Arm 3 changes that coarse pass to a monotone exponent and
fraction bucket, including a full precise restart for clamped
ends. Arm 4 isolates that bucket without compaction. The rank
test uses the final partial block's true weight. In particular
one high scoring tail cell can require up to 514 ranked blocks
to fill 2051 cells. Keep original cell IDs in increasing order.

Use `bench/sycl/q4_prefill_select/screen.sh` via bash after
retiring the preceding component. One private fixture under a
fresh /tmp/q4-prefill-select-* directory. Serialized build
720 s, binary <=128 MiB. Then check, first and second with
600 s each, logs <16 MiB each, all in separate processes. Pin
compiler, geometry, source, manifests, executable and safety
settings through the controller. Stop on mismatch, new faults,
timeouts, trace errors, bad guards or failed correctness.
Retire after the component decision, keeping the source,
recipe, original outcomes, individual times and identity.

Require 35 traced launches at seven shapes, exact equality
against an independent host comparator for each ID, poisoned
slack and both guards, coverage of NaNs, extrema, signed zero,
ties, short rows, all partial tails, 1536/1537 candidates,
large strides and the final 1M row. Observe actual list length
or fallback per query and submission in every timed batch.
The untimed checks precede each comparison and also test the
last result of each batch. The distributions are synthetic.
Time the dispatcher and queue drain without setup, reads or
oracle work. Reuse a fixed tile to measure steady service,
including any cache benefits. No model-level speed inference.

In each clean process test 256 rows ending at 32768, 131072,
262144 and 1048576 with 96/24/12/3 launches per batch. Require
mean timer overhead below 1 us and every batch >=2 ms. Use ten
rotations per shape with reversed slots after five and opposite
initial direction across processes. At each shape separately,
require lower median and at least eight paired wins out of ten
per process. Compare 1/0, 2/1, 4/1, 3/2, 3/4 and each alternate
against 0. A faster combination must beat its constituent
alternatives. Keep a slower prerequisite only when needed by
such a winner. Retest uncertain subsets on a new pinned plan.
Require actual model scores and dispatch, whole-prefill
attribution and clean prefill, independent decode, RESTORE,
physical and route qualification before adoption.

##### Component memory admission

Before the first trial of either component, check each shape
on the in-order B570 queue. Require device USM, advertised
[subgroup widths and single allocation limit](https://github.khronos.org/SYCL_Reference/iface/device.html)
and [Intel free memory](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/supported/sycl_ext_intel_device_info.asciidoc)
covering the actual arrays plus 512 MiB. Check each allocation
and query the remaining margin again before dispatch. Record
the requested bytes, largest request, limit and both readings.
Free bytes are snapshots. These checks cannot prove permanent
residency or measured bandwidth. The common check is host-only
and outside both timers. Include its committed header in each
build receipt. No workload, timing or performance gate change.

#### Qwen4 NVFP4 prefill QK and PV component results

Ran the frozen 52-launch plan at
`743447382b66bc5959a077d28ac87e58ffb20e3a` with B, 01–05,
oneAPI 2026.2 bmg-g21, precise FP32, LV2, Intel Arc B570.
Generated source SHA-256
`4ee636beb16644f064ea628d42ee803594edf4c442de95274662a01666712350`.
Executable 2181048 bytes, SHA-256
`08e57dce636769dbab2b2bf9cc4c1d3680b0712515b6ba1d74d27ae15368ca81`.
Checked every original file, generated input, receipt,
admission and executable across the two clean processes.
No traced launch, driver or numerical gate failed. No
timings from the check process. Timers 26.574, 20.731 and
19.985 ns respectively. Both timing shapes requested 9
buffers, 102852096 bytes, largest 33555456, single
allocation limit 10666115072. Free bytes before and
after allocation at 2048 and 2051 respectively were
9893478400/9769160704 and 9767518208/9767518208 in the
first process and 9893478400/9769156608 and
9767514112/9767514112 in the second.

Both paired integer QK cases matched their unpaired
outputs exactly. The off-grid probes changed 30740 and
30717 Q coordinates on conversion. Layout log ratio error
0.000908721068. All three PV probes exact. Worst errors
against the double fixture follow.

|Arm|Checks|Relative L2|Error / peak|Absolute|
|---|---|---|---|---|
|0|8|0.0000358884499|0.0000727249|0.000520227654|
|1|8|0.0000358884499|0.0000727249|0.000520227654|
|2|8|0.000145112373|0.000250931509|0.000483891094|
|3|9|0.000209116173|0.000252093374|0.00452189206|
|4|10|0.000244360508|0.000264117414|0.00476913212|
|5|9|0.000209116173|0.000252093374|0.00452189206|

Use arm 5 as the next prefill candidate. Arm 1 and arm
3 both win individually and the combination beats both
in all 48 rounds each. Arm 2 fails the repeated 9/12
rule. Arm 4 also fails against 3. Hold FP16 QK out of
model trials. The median time interaction 5 − 1 − 3 + 0
is −0.316, −0.541, +0.338, −0.501 ms in table order.
Do not infer a stable additional gain from that term.

At width 2048 the layer reads a logical 2.25 GiB of NVFP4
K and V for 2048 queries before cache reuse. Arm 5 covers
about 106 GB/s of that logical payload. Its two matrix
products represent 68.72 billion dense operations or
about 3.0 trillion per second at the first median.
Neither is a DRAM counter or an XMX utilization reading.
At 32K, 160 equal full-width calls would save 1.34 to
1.35 s versus arm 0. Actual early rows are shorter and
other costs persist. Check routing after PV rounding, real
selection, prefix continuation and independent decode on
a fresh worker. No change to KV bytes, target weights,
clocks, decode or the unified production route.

Median milliseconds per dispatch, arms in plan order.

|Process and extent|0|1|2|3|4|5|
|---|---|---|---|---|---|---|
|first 2048|31.0959|27.0099|31.0298|27.0804|26.9082|22.6782|
|first 2051|33.1320|29.1960|33.0669|28.7417|28.6113|24.2651|
|second 2048|31.2083|26.8226|30.8960|26.9015|26.9004|22.8533|
|second 2051|33.1385|29.1175|32.9911|28.8259|28.7123|24.3041|

Change in median time and paired wins. Negative is faster.

|Trial vs reference|first2048|first2051|second2048|second2051|Pass all|
|---|---|---|---|---|---|
|1/0|-13.14% 12/12|-11.88% 12/12|-14.05% 12/12|-12.13% 12/12|yes|
|2/0|-0.21% 7/12|-0.20% 8/12|-1.00% 9/12|-0.44% 7/12|no|
|3/0|-12.91% 12/12|-13.25% 12/12|-13.80% 12/12|-13.01% 12/12|yes|
|4/0|-13.47% 12/12|-13.64% 12/12|-13.80% 12/12|-13.36% 12/12|yes|
|5/0|-27.07% 12/12|-26.76% 12/12|-26.77% 12/12|-26.66% 12/12|yes|
|4/2|-13.28% 12/12|-13.47% 12/12|-12.93% 12/12|-12.97% 12/12|yes|
|4/3|-0.64% 7/12|-0.45% 6/12|-0.00% 5/12|-0.39% 9/12|no|
|5/1|-16.04% 12/12|-16.89% 12/12|-14.80% 12/12|-16.53% 12/12|yes|
|5/3|-16.26% 12/12|-15.58% 12/12|-15.05% 12/12|-15.69% 12/12|yes|
|2/1|14.88% 0/12|13.26% 0/12|15.19% 0/12|13.30% 0/12|no|
|4/5|18.65% 0/12|17.91% 0/12|17.71% 0/12|18.14% 0/12|no|

|Process and extent|Arm|ms per dispatch in round order|
|---|---|---|
|first 2048|0|30.914270 30.590120 31.182797 31.273919 31.824706 31.101523 31.084111 31.226890 31.175683 31.090322 30.796118 30.570774|
|first 2048|1|27.022398 26.765513 26.968526 27.030292 27.501740 26.848129 26.789358 26.698807 26.997430 27.078092 27.211895 27.167780|
|first 2048|2|31.179621 31.054295 31.266484 30.755872 31.095211 30.689146 30.603445 30.928366 31.098498 30.736806 31.095171 31.005292|
|first 2048|3|27.355916 27.245518 27.077841 26.197814 26.380197 26.448085 26.075202 27.319577 26.910646 27.083021 27.714741 27.184953|
|first 2048|4|26.458184 26.717703 27.162651 26.986329 27.286946 26.857496 26.945702 27.299219 26.852497 26.870621 27.158143 26.853509|
|first 2048|5|22.613049 22.590386 22.522348 22.569767 22.906292 22.787918 22.495638 22.837001 22.743404 22.564517 23.021959 22.892325|
|first 2051|0|32.921653 32.789964 33.471149 33.371921 32.956969 33.055775 32.904170 33.354548 33.406606 34.435675 32.941921 33.208163|
|first 2051|1|28.862213 29.350284 28.944128 29.357958 29.371193 29.129578 28.797421 29.027686 29.262438 30.180217 28.995024 29.465991|
|first 2051|2|33.410013 33.690943 32.889793 32.846210 33.729715 33.047810 32.835510 33.086012 33.200549 33.324612 32.964423 32.913467|
|first 2051|3|28.519168 28.142238 28.600611 28.992910 28.731498 28.534767 28.642750 29.019089 28.809434 28.975417 29.013909 28.751866|
|first 2051|4|28.704166 28.443074 28.848969 29.036341 28.518386 28.250742 28.356000 29.052042 28.317707 29.069214 28.915023 28.228259|
|first 2051|5|24.111341 24.347226 24.278326 24.251917 24.235326 24.309856 24.200530 23.906186 24.452585 24.568824 24.420083 24.113266|
|second 2048|0|31.190050 30.815755 30.568248 31.482070 31.346104 31.252567 31.313203 30.855860 31.199768 31.216921 29.783550 31.786944|
|second 2048|1|26.534658 26.757938 26.937988 27.014862 26.667027 26.941945 27.159816 26.808073 27.041533 26.815627 26.829483 26.760664|
|second 2048|2|31.022985 30.951811 30.402937 30.640535 30.916144 30.894022 30.897889 31.328731 30.785688 30.937113 30.825333 30.783524|
|second 2048|3|26.898713 26.898744 25.939877 26.352845 27.036454 27.114401 26.852467 26.983744 27.204570 27.041422 26.429309 26.904284|
|second 2048|4|27.291945 27.029871 26.744403 27.010023 26.918040 27.316551 26.767927 26.708686 26.618576 26.807061 26.882784 27.035392|
|second 2048|5|22.977896 22.574426 22.853091 23.029884 22.848733 23.084847 22.853461 22.884820 22.520554 22.781867 22.555561 22.939624|
|second 2051|0|32.903839 32.870957 32.890354 32.817216 33.147749 33.348948 32.876848 33.457503 33.939440 33.148781 33.287131 33.129304|
|second 2051|1|29.265102 28.619577 28.935291 29.517969 29.967125 29.296772 28.756393 29.125219 29.447276 29.094300 29.087178 29.109690|
|second 2051|2|33.211889 32.915051 33.097534 34.107477 32.783773 32.676140 33.375538 33.086333 32.907646 32.578686 33.067097 32.864375|
|second 2051|3|28.725416 28.817129 29.111313 29.022726 28.797711 28.804805 28.880759 29.179402 28.834612 28.598486 28.816707 29.048675|
|second 2051|4|28.710338 28.874687 28.400884 28.515350 28.170901 28.629696 29.002768 28.763437 28.714325 28.770300 28.579290 28.967973|
|second 2051|5|24.517798 23.997027 24.389366 24.221520 24.261555 24.530081 24.494654 24.325375 24.053102 24.207663 24.282884 24.521315|

The component decision closes this executable's consumer.
Keep B and unified-arc. For the next stage use the committed
sources. Recheck the recipe, inputs, generated source, logs
and executable against Git before retiring this directory.

- /tmp/q4-prefill-fp16-dOfPx2aq 10 3157337
  `37d43f6f62d2071cba006c948a37a09e1dccd0da18655915df9ef72e06397dc2`

#### Qwen4 weighted selector component results

Ran the independent prefill screen at
`f9cafac7c8723d318f148d503f54d65aa6c0e960` on B, patches 01–05,
oneAPI 2026.2 bmg-g21, precise FP32, Intel Arc B570.
Generated source SHA-256
`3634937635cd0e14f95e7f68e729a48c46ecbedb2eb4075bd2612dbc96f7f69c`.
Executable 1571280 bytes, SHA-256
`0f4185030197f3f6437979e47359b79dd5343719ce56a1a0473833a629a5ea78`.
Checked every committed dependency and the final executable
across build, traced check and two clean processes. Timers
21.688, 24.705, 21.361 ns. No launch, driver or guard failure.
Four buffers per shape, maximum single allocation 10666115072.
Measured free bytes before/after the clean allocations follow.

|Extent|Bytes|Largest|First|Second|
|---|---|---|---|---|
|32768|10595200|8391040|9893478400/9862979584|9893478400/9862979584|
|131072|35687296|33556864|9769992192/9736368128|9769996288/9736372224|
|262144|69229440|67111296|9736368128/9669185536|9736372224/9669189632|
|1048576|270546816|268437888|9669185536/9400680448|9669189632/9400684544|

All 35 traced dispatches matched ordered IDs from the
independent oracle. Of 64, 128, 256, 23, 32, 64 and 80
rows in fixture order, arm 3 compacted 0, 61, 80, 5, 10,
12 and 15 and emitted 64, 67, 0, 18, 0, 0 and 0 directly.
The remainder used the exact wide path. All clean warmups
and end-of-batch ID checks passed. Counts from every
measured submission agree. Arm 3 compacted every clean
row. Arm 2 compacted only at 1M and then just 128 of
256 rows. Arms 1 and 4 always took the full path.

Arm 3 beats B, 2 and 4 at every extent in both processes.
Use 3 for the production-path experiment. Keep full restart
on overflow and boundary bins. Arm 4 alone also passes
against B and 1. The compaction in 2 alone loses against 1
through 262144. At 262144, both 1 and 2 lose against B.
Their code is useful only as the prerequisites of 3.
No universal speedup follows from smaller groups or
compaction by itself.

At 1M the terminal tile time falls from 6.51–6.52 to
2.85 ms. A single logical scan of 256 MiB in 2.85 ms
implies 94 GB/s, before rereads, short lists and output.
Synthetic positive scores favor the narrower first
histogram. Real Qwen4 scores may force many full paths.
The substantial change in B at the register/wide boundary
also rules out a single linear extrapolation from 128K.
Collect actual score and fallback counts alongside
component attribution before evaluating whole-prompt time.
Leave the stored index, all decode selection and KV intact.

Each batch of 256-row dispatches uses 96, 24, 12 and 3
launches respectively in increasing extent order. Report
the batch samples and the median of per-dispatch times.

Median milliseconds per dispatch, arms in plan order.

|Process and extent|0|1|2|3|4|
|---|---|---|---|---|---|
|first 32768|0.653233|0.174857|0.272387|0.122528|0.136052|
|first 131072|2.188735|0.708743|1.088305|0.385539|0.581652|
|first 262144|1.481866|1.532574|2.108437|0.714325|1.278441|
|first 1048576|6.507735|6.411264|6.171941|2.852884|5.405782|
|second 32768|0.653014|0.174839|0.272343|0.122549|0.136128|
|second 131072|2.188667|0.708080|1.088795|0.385438|0.582048|
|second 262144|1.480482|1.535429|2.124815|0.723628|1.279708|
|second 1048576|6.523867|6.419928|6.182092|2.852598|5.401843|

Change in median time and paired wins. Negative is faster.

|Trial vs reference|first32768|first131072|first262144|first1048576|second32768|second131072|second262144|second1048576|Pass all|
|---|---|---|---|---|---|---|---|---|---|
|1/0|-73.23% 10/10|-67.62% 10/10|3.42% 1/10|-1.48% 9/10|-73.23% 10/10|-67.65% 10/10|3.71% 0/10|-1.59% 9/10|no|
|2/0|-58.30% 10/10|-50.28% 10/10|42.28% 0/10|-5.16% 10/10|-58.29% 10/10|-50.25% 10/10|43.52% 0/10|-5.24% 10/10|no|
|3/0|-81.24% 10/10|-82.39% 10/10|-51.80% 10/10|-56.16% 10/10|-81.23% 10/10|-82.39% 10/10|-51.12% 10/10|-56.27% 10/10|yes|
|4/0|-79.17% 10/10|-73.43% 10/10|-13.73% 10/10|-16.93% 10/10|-79.15% 10/10|-73.41% 10/10|-13.56% 10/10|-17.20% 10/10|yes|
|2/1|55.78% 0/10|53.55% 0/10|37.57% 0/10|-3.73% 10/10|55.77% 0/10|53.77% 0/10|38.39% 0/10|-3.70% 10/10|no|
|4/1|-22.19% 10/10|-17.93% 10/10|-16.58% 10/10|-15.68% 10/10|-22.14% 9/10|-17.80% 10/10|-16.65% 10/10|-15.86% 10/10|yes|
|3/2|-55.02% 10/10|-64.57% 10/10|-66.12% 10/10|-53.78% 10/10|-55.00% 10/10|-64.60% 10/10|-65.94% 10/10|-53.86% 10/10|yes|
|3/4|-9.94% 9/10|-33.72% 10/10|-44.13% 10/10|-47.23% 10/10|-9.98% 9/10|-33.78% 10/10|-43.45% 10/10|-47.19% 10/10|yes|

|Process and extent|Arm|ms per batch in round order|
|---|---|---|
|first 32768|0|64.348566 62.683920 62.747791 62.600633 62.726159 62.658662 62.768379 62.694550 62.804056 62.630680|
|first 32768|1|16.783102 16.780739 16.784586 16.781579 16.810033 16.795326 16.788022 16.782853 16.790377 16.788323|
|first 32768|2|26.133441 26.176733 26.118563 26.178767 26.124314 26.206248 26.159510 26.138811 26.095389 26.197612|
|first 32768|3|11.726234 11.758375 11.747164 11.772973 13.698561 11.771410 11.766982 11.758456 11.812427 11.737877|
|first 32768|4|13.054518 13.054718 13.064255 13.049187 13.063053 13.055389 13.059036 13.067572 13.062892 13.066190|
|first 131072|0|52.614327 52.547370 52.532132 52.493829 52.522463 52.493238 52.527143 52.547039 52.485924 52.533895|
|first 131072|1|17.013838 16.986756 16.996464 17.012605 17.007215 17.024127 17.037743 16.964695 17.012445 17.005311|
|first 131072|2|26.153609 26.116148 26.097664 26.103594 26.129394 26.122490 26.105418 26.111750 26.136967 26.179729|
|first 131072|3|9.252193 9.241573 9.261240 9.245981 9.260058 9.250580 9.262032 9.253665 9.260619 9.245931|
|first 131072|4|13.949764 13.962287 13.957689 13.956928 13.968119 13.961607 14.081833 13.950946 13.952610 13.966536|
|first 262144|0|17.836989 17.777617 17.836017 17.715180 17.924653 17.787175 18.381134 17.634948 17.725569 17.651870|
|first 262144|1|18.480021 18.403967 18.431128 18.375564 18.358391 18.356578 18.353251 18.441087 18.377818 18.409738|
|first 262144|2|25.297996 25.172279 25.108860 25.470081 25.260176 25.500268 25.356978 25.226022 25.304489 25.438031|
|first 262144|3|8.459790 8.690996 8.472384 8.581700 8.587962 8.485308 8.585046 8.493454 8.665989 8.562102|
|first 262144|4|15.354591 15.345173 15.328883 15.340535 15.329725 15.350775 15.342047 15.331959 15.337760 15.356836|
|first 1048576|0|19.364167 19.562520 19.666335 19.975418 19.580524 19.478711 19.592235 19.446061 19.316276 19.483892|
|first 1048576|1|19.380627 19.246595 19.166183 19.188956 19.208433 19.219534 19.278604 19.231026 19.236555 19.405464|
|first 1048576|2|18.468729 18.431199 18.676300 18.810422 18.227044 18.448632 18.660410 18.362930 18.812356 18.562916|
|first 1048576|3|8.556262 8.554157 8.557655 8.555520 8.585968 8.559649 8.596587 8.555962 8.563636 8.561972|
|first 1048576|4|16.210964 16.234168 16.209432 16.198551 16.230481 16.191548 16.223067 16.227747 16.211627 16.228569|
|second 32768|0|62.697215 62.759030 62.684881 62.764111 62.573661 62.607525 62.585044 62.740426 62.667047 62.693788|
|second 32768|1|16.783955 16.782191 16.775489 16.782291 16.785177 16.785127 16.789134 16.780057 16.818439 16.793021|
|second 32768|2|26.196980 26.122400 26.092543 26.188585 26.211017 26.101590 26.088747 26.167414 26.069219 26.226275|
|second 32768|3|14.702783 11.760810 11.752073 11.674047 11.720735 11.768544 11.743587 11.772401 15.104621 13.164385|
|second 32768|4|17.751458 13.078914 13.059828 13.060609 13.071139 13.048606 13.065378 13.073524 15.309176 13.059377|
|second 131072|0|52.533875 52.460437 52.507475 52.503738 52.544074 53.171867 52.545627 52.514378 52.522153 52.567157|
|second 131072|1|16.993550 17.008748 16.992587 16.979502 16.994311 17.020360 16.998549 16.988290 17.027644 16.972840|
|second 131072|2|26.140424 26.104737 26.113954 26.103825 26.133371 26.105508 26.130996 26.496895 26.131157 26.133651|
|second 131072|3|9.251291 9.248947 9.265147 9.249618 9.249748 9.252955 9.256722 9.248616 9.238567 9.257203|
|second 131072|4|15.985721 13.961727 13.954142 13.976574 14.326724 13.982716 13.961456 13.951738 13.957158 13.985612|
|second 262144|0|17.811010 17.773669 17.690954 17.741018 17.757900 17.810098 17.897893 17.807763 17.734005 17.726130|
|second 262144|1|18.450104 19.063340 18.424835 18.445745 18.336530 18.435326 18.368720 18.400601 18.425467 18.412413|
|second 262144|2|25.402333 25.497062 25.410368 25.498495 25.359793 25.851690 25.886866 25.362829 25.591810 25.837493|
|second 262144|3|8.676158 8.386582 8.690925 8.583874 8.588894 9.093744 9.073557 8.979509 9.056033 8.624391|
|second 262144|4|15.319445 15.321790 15.336256 16.004647 16.460806 15.733546 15.354321 15.729217 15.335024 15.358669|
|second 1048576|0|19.465597 19.548764 19.485003 19.530309 19.594440 19.721168 19.696382 19.524027 19.732159 19.716700|
|second 1048576|1|19.214324 19.266852 19.295507 19.252716 19.195168 19.326034 19.367242 19.196110 19.926105 19.144101|
|second 1048576|2|19.092945 18.100845 18.404247 18.482334 18.610215 19.163988 18.978870 18.190434 18.937442 18.385622|
|second 1048576|3|8.560429 8.549840 8.559688 8.555901 8.549439 8.545512 8.545512 8.900340 8.570258 8.562864|
|second 1048576|4|16.198271 16.202629 16.209352 16.199163 16.247664 16.235681 16.187951 16.178774 16.208430 16.222096|

This ends the selector fixture comparison. Keep B and the
unified reference. Reconcile generated input, recipe,
log digests and final executable against the original Git
inputs again before retiring the complete fixture.

- /tmp/q4-prefill-select-zAtDxHtV 10 2605123
  `a97ab8831e806c898d851fb1dd4dbaca4b365ac2ccef6796636f4ee07824b3dd`

### Unbound panel and serial boundary decisions

The following measurements belong to the
[panel trial at 5e7f0ea91b](https://github.com/yqYo1/Strata/tree/5e7f0ea91b3efa594eaf870831eda9e8641e735b).
Their patches 06–22, test paths and generated-engine
[build identity](https://github.com/yqYo1/Strata/blob/5e7f0ea91b3efa594eaf870831eda9e8641e735b/tools/sycl/qwen4_dflash2_build.json)
refer to that revision. Integrate the independent Unbound
startup checks and tests. Preserve the active B launcher
and its working API. Keep panel, budget, QSA, balance,
short CPU and decode head paths in the trial pending their
separate decisions. The 33185 mismatch near the end of
this section also holds earlier multi-chunk layer-major
evidence on B and the panel trial, including the physical
fills above. Repair and verify input lifetime before any
new affected measurement. No inference default change.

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
in [the trial record](https://github.com/yqYo1/Strata/blob/5e7f0ea91b3efa594eaf870831eda9e8641e735b/tools/sycl/qwen4_dflash2_build.json).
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

### Layer-major input correctness

Patch 03 on 3c18849d1e uploads from the same prefix of
`tok_host` for successive subchunks. Submission on an
in-order queue serializes device commands, but the next
host write can occur before the previous H2D finishes.
See the SYCL [queue](https://github.khronos.org/SYCL_Reference/iface/queue.html)
and [event](https://github.khronos.org/SYCL_Reference/iface/event.html)
contracts. Prior B, unified and derived trials have no
independent proof of input correctness on this path.
The failure receipt at 96bfa156d5 remains failed. Diagnostic
8193-token repeats that once agreed also differ from the
corrected observers. Neither proves a unique cause for any
earlier result.

Use [the trial source and observations](https://github.com/yqYo1/Strata/blob/732776af64581e6dca7a8b31da3659c61253905c/docs/QWEN4_ARC.md#layer-major-prefill-recovery-and-component-screens)
at `732776af64581e6dca7a8b31da3659c61253905c`.
Main authored patch 23 in this fork against the MIT Niko
engine and local 03. The trial uses one persistent int32
element per sweep position. Subsequent subchunks write
disjoint spans. Reuse follows completion of the sweep.
Mode 0 uses that storage without readback. Bit 0 forces
a wait before reusing a single buffer. Bit 1 also downloads
every device ID before embedding and compares all against
the original prompt at the layer-zero routing wait.

The three executables at a47553585a passed the panel
service checks at 3e43ade83c. These results apply to
Unbound Q4_K_M, RAM Engram, DFlash2 Q4, NVFP4 and the
recorded fixed profile. Each test consumes the final prompt
token separately. The signatures include recurrent state,
PLE, tail, pooled keys, KV, prompt IDs and the draft ring.
They cannot establish equality of every intermediate.

#### Input lifetime check at 8192 rows, resident 65536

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
stress data.

#### Input lifetime check at 33184 rows, resident 65536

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
stress data.

#### Consequences for earlier measurements

Keep original samples as historical observations. Mark
the 50 affected model entries in the performance index.
They cannot qualify a prefill or downstream generation
comparison. This includes the old DFlash2 versus MTP
and 49019-token sweep trials. The ordinary route, host
startup and isolated kernels have separate evidence.
Recheck routing, both model variants, long generations,
agent workloads, physical limits and RESTORE with the
corrected implementation. Keep all model and KV formats.
The trial diagnostics and unqualified alternatives remain
isolated. The standalone and unified engines need their
own rebuilt and tested correction.

##### Bounded prefill trial decisions for integration

Preserve the following experiments through
`b34fa44d3d16ab34639bf98d7e25c4f7d65dcdb3`.
Keep trial-only kernels, debug controls, fixtures, generated
build evidence and controller sources on the active panel
branch. Retain original commits on feature/sycl. Incorporate
the independent prefill host ID lifetime and bounded launch
work into the standalone and unified release candidate with
separate queue owner tests. Recheck both executables before
default rollout. No promotion of the isolated FP32 leading
dimension, GDN or unpack results. Keep the failed timing
and device gates. No inference change to Flash-Next, Qwen4
decode, model or KV precision.

The ordinary Unbound checks include Q4 and BF16 DFlash2
and MTP. Target session reuse succeeded. A new process
missed the previous DFlash2 rows. Keep cold draft recovery,
independent generation and agent cases, long input,
physical context and deployed API checks open. The 32k
and 8k checks compare host intent with actual GPU input
on the panel. They leave the older engine hold in force.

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

G8 publication covers measurements only. The panel stays separate.
Keep the ordinary deployment and the layer-major hold above.

### Unbound integer group experiment for Xe2 and Zen 3

At 33185 tokens G8 C0 needs to move from 22.8024 s to below
16.5925 s (6.2099 s saved) to exceed 2000 tok/s. The earlier
4097-row diagnostic found 1596 small Q4_K slices with 10.04 GB
of FP16 stores. This is a reason to test register expansion,
not a measured bandwidth limit. The earlier CPU small-miss
trial improved short prompts but regressed decode by 1.303%.
Keep separate scheduling, caches and handoff for each phase.
Benchmark both processors on real expert row histograms before
assigning small cold misses to the CPU. Charge gathers, input
and result copies, host contention and delayed GPU submissions.

Main's independent offline reference uses the existing local GGUF
reader and Q6_K block layout. No external engine code. [Shelf's
RDNA4 results](https://github.com/kusuriya-labs/shelf/blob/943135bdb2ca649ff0fc6e66d88f241eb72c2719/docs/perf/exl3-int8-prefill-quality.md)
(MIT) motivate separating storage and compute precision only.
Store signed W4 codes, a positive four-bit multiplier per G weights,
and one FP16 scale per output row. The expanded signed byte is in
[-120,105]. Quantize activations symmetrically per token to [-127,127].
Use FP32 row and token rescaling after the full int32 dot. Target
K32 signed byte XMX tiles for GPU and AVX2 abs(weight) times
sign-adjusted activation for CPU. Pairwise maddubs magnitude is at
most 30480 and the K2048 sum at most 31211520. No AVX-512 or VNNI.
The reference models arithmetic, without claiming native performance.

Run `OPENBLAS_NUM_THREADS=1 python3 -IB bench/sycl/unbound_quant/probe.py $(git rev-parse HEAD)`
with the pinned Strata venv. Verify source, Python 3.12.3, NumPy 2.5.3
and original shard first. For every Q6_K expert tensor use the first
16 output rows of experts 0, 127 and 255. Use 16 deterministic signed
byte inputs per width (seed 5600). Compare relative Frobenius errors
for weights and products against decoded Q6_K. Compare uniform
per-row and FP16 group-32 absmax with integer gains at G32/16/8.
Require exact emulated integer dots and lower errors on both widths
than row-only for further exploration. Compare size with the original
120 routed tensors including scale bytes, before padding. No timing,
model quality or Q4_K_M superiority claim from this proxy.

Use [QQQ](https://arxiv.org/abs/2406.09904) to guide activation
smoothing and Hessian compensation, and [MoEQuant](https://arxiv.org/abs/2505.03804)
to check calibration coverage of rarely routed experts. Compare
[AWQ](https://arxiv.org/abs/2306.00978) and [GPTQ](https://arxiv.org/abs/2210.17323)
on original weights. Evaluate foldable transformations first.
[SpinQuant](https://arxiv.org/abs/2405.16406) suggests learned rotations
where model equivalence and execution cost can be established.
For KV compare key channel scaling and value token scaling as motivated
by [KIVI](https://arxiv.org/abs/2402.02750), against token scaling for
both at eight bits. Account for incomplete groups, streaming and rollback.
Test [LLM-QAT](https://arxiv.org/abs/2305.17888) teacher distillation
with the actual packing grid and activation rounding after PTQ screening.

The first inventory guard at e1c6567c14 stopped before sampling.
The shard contains three additional MTP tensors in block 40.
Enumerate the intended 120 trunk names and dimensions exactly
before rerunning the unchanged screen. Leave the drafter out.

#### Unbound expert proxy and packing check

Source `1333325e9f4f6f1a03c31dfa3865303210e2b1a7`, recipe above.
Verified original shard, Python and NumPy, four unit tests passed.
All integer results matched. K2048 sampled 528 rows from 11 tensors,
K512 sampled 336 from seven. Relative errors below use decoded Q6_K
and generated signed byte inputs. FP16g32 uses 4-bit weights with
a floating scale per 32, without the gain search. It is not Q4_K_M.

|K|Variant|bpw|Weight error|Product error|
|---|---|---|---|---|
|2048|row|4.0078125|0.17896098|0.17689364|
|2048|fp16g32|4.5|0.09720856|0.09850901|
|2048|i4g32|4.1328125|0.09369157|0.09481144|
|2048|i4g16|4.2578125|0.08231116|0.08419793|
|2048|i4g8|4.5078125|0.06913853|0.06965080|
|512|row|4.03125|0.13881795|0.13682170|
|512|fp16g32|4.5|0.09511761|0.09309141|
|512|i4g32|4.15625|0.09074748|0.08862309|
|512|i4g16|4.28125|0.07986445|0.07857527|
|512|i4g8|4.53125|0.06691447|0.06559882|

The 120 original expert tensors total 19633537024 bytes for
32212254720 weights (4.87604 bpw). G8 in this table means eight
weights per gain, unrelated to the G8 engine generation. At that
group size, 18182307840 bytes (4.515625 bpw) cover the same shapes,
including one FP16 scale per output row. G16 needs 17175674880
bytes (4.265625 bpw). Both pass the row-only comparison. Carry
group 8 first for accuracy. No model or KV file changed.

Next run the same pinned screen with two independent layout checks
for group 8. On AVX2 move the gain to madd_epi16 after maddubs.
On Xe2 pack 16 output columns and 32 input channels into 64
dwords of paired nibbles and 32 bytes of gains. Unpack to 128
VNNI dwords without inter-byte carries. Require all recovered
weights and K32 tiled dots to match exactly for the original sample
and boundary tests. Reject any saturation. Keep timing separate.

#### Group 8 packed result and direct BF16 comparison plan

At f6e0c165abd313a644df4dd324eb32657dbbf5a6 the five tests and
the same numerical screen passed. All 13824 group-8 output dots
matched for the deferred Zen 3 and tiled Xe2 arithmetic references.
All reconstructed bytes matched. The Xe2 step pairs the low and
high four-channel halves of each group. For each dword, offset
the nibbles by eight, multiply by the common gain, add a repeated
byte of 128 minus eight times the gain and flip each sign bit.
Before the flip each byte lies in [8,233]. This avoids inter-byte
carry. On CPU apply each gain in the 16-bit multiply-add after
the unsigned-signed pair sum (absolute bound 2032). No native
kernel performance claim.

Use original [BF16](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound/tree/51d1db697eb4613ba5aa478d485f0df0feb06190)
from the base named by the [GGUF publisher](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/tree/cba214e66a68eb0388dd6573ff7f88d23b64d479).
Fetch bounded BF16 slices into /data/llm_models/nokeepai. Verify
the pinned revision, byte ranges, tensor geometry and file digest.
For layers 0, 9, 10, 19, 28, 39 use 32 rows from experts 0, 127,
255 in gate, up and down. Compare the original mixed GGUF against
group 8 and 16 encoded from BF16. Report aggregate relative
Frobenius errors for weights and products by source type, projection
and overall. Use 16 signed byte vectors per width as above. Reject
mismapped tensors (relative GGUF error over 0.3 per slice).
Require lower overall errors on both metrics than original for
a quality lead on this sample. Keep the existing precision on
sensitive tensors as a separate mixed candidate, changing only
Q4_K tensors to group 8. Retain the BF16 sample for the next
calibration check. No QAT, task or service claim.

#### BF16 sample result and fixed-budget tail plan

Source d2132cf415b1ed240076417c637b88baa29c902f, same recipe plus
`--bf16`. Six tests passed. The 5308416-byte sample collected by
801a17de64 has SHA-256
`9309201233afffbfad4873c9a52212e9f935a130fc75f63a6472c5d2f2a7339b`.
All 54 row ranges passed the correspondence guard. Errors over
2654208 weights and deterministic products, in that order per pair

```
weights 2654208 pairs of weight/product relative errors: GGUF G8 G16 mixed
all 0.06021909 0.06063009 0.06817020 0.06815581 0.08092740 0.08118789 0.05568114 0.05530560
gate 0.06763485 0.06791784 0.06854078 0.06870401 0.08138270 0.08230653 0.06248605 0.06219871
Q4_K 0.07370406 0.07425456 0.06800840 0.06756686 0.08071503 0.08073060 0.06800840 0.06756686
up 0.05235974 0.05276044 0.06818363 0.06796266 0.08090456 0.08046297 0.04863135 0.04799985
Q6_K 0.01849634 0.01859898 0.06856474 0.06935109 0.08148455 0.08278714 0.01849634 0.01859898
down 0.05814931 0.05869326 0.06656816 0.06659307 0.07912432 0.07939709 0.05320336 0.05279680
Q8_0 0.00555698 0.00552676 0.06825532 0.06898459 0.08094665 0.08027228 0.00555698 0.00552676
```

Reject uniform replacement. Retaining original Q6_K and Q8_0
and replacing only Q4_K improves both sample errors but increases
expert storage from 4.876042 to 4.888802 bpw. This comparison
includes 68 gate/up and 32 down Q4_K tensors. Extra scales cost
51380224 bytes across the full routed weights. No claim of reduced
KL or model-level accuracy from matrix error.

Next keep the same test, including all previous arms. On original
Q4_K matrices compare changing only the last 64 input channels
to group 16 during the common row-scale search, with group 8
elsewhere. This saves four gain nibbles for the FP16 row scale.
Use exactly 144 bytes per 256 values on average for both widths.
Check the physical payload including scale, exact round trip,
Xe2 and AVX2 dot agreement. Require both overall errors below
GGUF with no size increase. Preserve the mixed G8 result even
if compression loses some of its gain. No change to installed weights.

#### Fixed-budget tail result and unseen rows

At f6be106c06e9212a0bc8c36900d03176b470e772 the seven tests,
previous arms and all exact packing and numerical checks passed.
The four earlier columns repeated exactly. Fixed column only

```
all 0.05612874 0.05576985
gate 0.06287221 0.06269896
Q4_K 0.06857073 0.06815065
up 0.04891036 0.04821267
Q6_K 0.01849634 0.01859898
down 0.05460441 0.05407755
Q8_0 0.00555698 0.00552676
```

Both errors improved over the GGUF on this sample. Full expert
payload remains 19633537024 bytes if packed without additional
padding. The comparison covers stored rows. The arithmetic
oracles expand the shared tail during staging. Native paths
must account for staging or consume the tail directly.

Freeze the fixed candidate and existing controls. Check layers
3, 6, 14, 23, 31, 36, experts 13, 84, 203, starting row 224
in each projection. Use new deterministic vectors (seed 570).
Use the same guards and thresholds. Report individual win counts,
worst relative ratio and aggregate errors for both metrics.
No retuning on this set. Use separate pinned BF16 rows under
the same model root. Review both samples for the next native
component verification after scoring.

#### Disjoint BF16 validation

At 3f881623373b21909bd645d08b7234658967764d with unchanged
encoder f6be106c06, run the previous command with `--held-out`
instead of `--bf16`. Seven tests passed. The second 5308416-byte
sample has SHA-256
`581f21cdc68734593564dc03267a4e4b1e80f348702ec66ee98b76dbeda400c0`.
To obtain missing source samples run the colocated bf16_slices.py
once without options and once with `--held-out`. Existing samples
are never overwritten. Keep both as original model assets for the
first native integer-kernel comparison. Do not stage model bytes.

```
weights 2654208 pairs of weight/product relative errors: GGUF G8 G16 mixed fixed
all 0.06772758 0.06774254 0.06846575 0.06887737 0.08132500 0.08159258 0.06282901 0.06308104 0.06331943 0.06335688
gate 0.07423289 0.07414043 0.06896558 0.06956967 0.08193466 0.08227564 0.06896558 0.06956967 0.06939143 0.06988268
Q4_K 0.07395009 0.07401363 0.06853192 0.06885656 0.08140752 0.08158306 0.06853192 0.06885656 0.06907462 0.06916186
up 0.06214572 0.06231949 0.06831589 0.06857410 0.08106710 0.08134664 0.05788682 0.05776180 0.05824059 0.05772512
Q6_K 0.01817306 0.01786033 0.06814530 0.06897723 0.08092538 0.08163828 0.01817306 0.01786033 0.01817306 0.01786033
down 0.06230307 0.06232325 0.06704171 0.06732513 0.07990839 0.07984044 0.05629292 0.05658853 0.05770692 0.05801074
changed 42 wins [42 37] worst [0.94766108 1.03677874]
```

The fixed candidate improves aggregate relative errors at equal
serialized expert bytes. Of the 42 changed slices, weight error
improved in 42 and product error improved in 37. The worst product
error increased by 3.68% relative. The remaining 12 Q6_K slices
were retained. No independent tests of Q8_0 on this second set.
Generated inputs do not test activation quantization, routing,
logits, task accuracy or runtime. Never treat the matrix result
as model qualification. Recheck per-expert activation statistics
and routing on separate calibration and evaluation data.

Next compare AVX2 nonresident expert kernels and B570 DPAS on
the same values. Include unpack and scales, layout conversion,
row tails, fused gate/up, activation rounding and down projection.
Measure the native GGUF control and the candidate on each device
before selecting eligible CPU jobs. Keep the ordinary B and
unified builds and G8 until its independent service checks close.
No extra engine generation, production rollout or KV change in this trial.

### Whole Unbound distribution gate

Speed is the objective. Use the fixed-size mixed candidate from
f6be106c06 on the 100 Q4_K routed tensors, preserving the 20
higher-precision routed tensors. Include every text layer, Engram
and output head. Use only trunk tensor bytes and trunk weights for bpw.
Exclude the per_layer_token_embd lookup table, unused MTP and vision.
Keep PLE projections in the trunk. Report lookup storage, file overhead
and runtime costs separately. Test Q8_0 lookup with matched controls.

Use nokeepai BF16 51d1db697eb4613ba5aa478d485f0df0feb06190
as the common teacher. Compare the original cba214e66a GGUF Q4_K_M
with the fixed candidate in weight-only and W4A8 variants. Apply
symmetric per-token A8 at the changed projections, including the
down input after SwiGLU. Preserve the original arithmetic elsewhere.
Use CPU FP32 evaluation from decoded parameters with identical
causal masks, independently selected experts, full vocabulary and
no cache or drafter. This isolates quantization effects from native
engine optimizations. Do not time the evaluator as inference speed.

Use fixed independent text windows, teacher forcing and every next-token
position except the last. Report mean and p95 forward KL in nats,
Jensen-Shannon divergence, top-1 agreement with the teacher, teacher
argmax inclusion in top five, target NLL and perplexity. Report
per-window results to expose regressions. Screen for non-inferiority
with mean and p95 KL and JS at most 1.05 times control, perplexity
at most 1.01 times control and both agreement rates no more than
one percentage point below control. These are provisional screening
margins, not proof of equivalence. No adoption from this small test.
Require larger held-out tasks, actual native throughput on this PC,
long-context, service and handoff checks before rollout.

Use the standalone quality venv, Python 3.12.3, torch 2.15.0+cpu,
Transformers 5.27.1 (Apache-2.0 Qwen4Moe decoder), gguf 0.19.0
(MIT block decoder), NumPy 2.5.5, numba 0.68.1, llvmlite 0.50.0,
safetensors 0.8.0 and tokenizers 0.23.3. Check the tensor transforms
against corresponding BF16 values before scoring. Layout references
include the GGUF metadata and ggml-org/llama.cpp conversion notes
at abeada335e2e78bd3fe63febafab7e900ce75810 (MIT). Original adapter
and metrics. No native engine build or new production format.
Verify the 33 source shards against the publisher LFS SHA-256 list.
The initial root tokenizer request failed because the publisher uses
tokenizer-compat/tokenizer.json. Use the verified compatibility file.
Keep the full source model under /data/llm_models for conversion and
subsequent quality checks.

Use 12 original windows in bench/sycl/unbound_quant/windows.txt,
first 112 tokenizer IDs each without special tokens, 111 scored
predictions per window. No prompt joining. Keep the same corpus
for all arms. First verify the dense transforms on layers 1, 2, 3
against already verified BF16 shards 31–33. Stop on a shape or
source mismatch or relative error at least 0.30. Verify each
layer before use in the full run. Unit-check the streaming encoder
against the packed reference. Keep float inputs for comparisons
without A8. No training on these prompts.

The dense mapping screen d2b8345359 passed layers 1–3 with
maximum relative error 0.00874. The full harness command is
`HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6 NUMBA_NUM_THREADS=6 python -IB bench/sycl/unbound_quant/verify_full.py $(git rev-parse HEAD)`
in the quality venv. First append --prefix for a layer zero
integration check. Check all loaded files, tensor assignments,
ranges and exact code recovery. A8 simulation uses integer-valued
FP32 products only when the absolute sum bound guarantees exact
INT32 agreement. Otherwise use INT32 directly. Verify hashes again
when starting the complete trial. Stop on any integrity, nonfinite,
mapping, geometry or coverage failure. Only complete trials with all
40 layers, final mixer and 248320 logits per position can be scored.
Log scalars only. Keep metric distributions per input. No engine
speed or user-facing quality decision from the prefix.

The layer-zero prefix at 77460c72be4125785c53b566669c75162aef6736
passed the ten input hashes, strict parameter load and finite-state
checks. All three variants had 0.9921171 mean top-8 router overlap
with the teacher at the first layer. This layer routes before its
changed projections. No model quality conclusion from this check.
For the complete run use --wait-shards to overlap checksumming
of closed files with receipt of later shards. Timeout two hours
for pending files and four hours for the whole process. Check all
38 input hashes before inference, including both original GGUF
shards, and check file identities at closure. Same corpus and gates.

#### Full-model decision on the fixed-size Unbound candidate

**Do not adopt either variant.** Source and measurement plan
`654d7054b03ea4fc18c227e9cfa11ed72d25e3e7`, command above
with --wait-shards, 2026-12-15 UTC. All 38 files verified,
40 layers and the final mixer and LM head completed. All 882
non-MTP GGUF tensors were accounted for, using accessed embedding
rows only. Process exit 0 and final input checks passed. The
initial root tokenizer lookup failure was resolved before this run.
All BF16 assets reside in /data/llm_models/nokeepai under the pinned
model and revision. Keep these source weights for further format
and activation calibration tests. No raw logits or duplicate models
written. Nine unit tests passed.

The 35037607040 trunk weights occupy 22724039168 bytes
(5.188491 bpw), plus 20480458752 PLE weights in 14080315392
bytes charged separately to Engram.
The two GGUF files occupy 37302154144 bytes including 486792192
bytes of MTP tensors. Headers and padding remain outside the payload metric. The candidate has equal logical
payload by construction. No candidate file was exported. Runtime
layout, scales in temporary buffers and peak memory are separate.

Teacher uses original BF16 weights evaluated in FP32. GGUF decodes
original Q4_K_M and Q5_0 Engram in FP32. Weight substitutes only
the 100 Q4_K routed matrices from the original teacher. A8 also
rounds their activation inputs, including the applicable down
projections. All arms independently select experts. No native KV
quantization or draft tokens. Temperature 1, full vocabulary.
The counts below are teacher argmax matches at rank one and within
the first five. Perplexity uses the actual next token. KL and JS
are in nats. Window order follows windows.txt, zero-based.

```
window arm positions mean_KL p95_KL mean_JS NLL PPL top1 top5
all teacher 1332 0.00000000 0.00000000 0.00000000 2.08380580 8.03499037 1332 1332
all gguf 1332 0.06590166 0.25230049 0.01448865 2.16524900 8.71677215 1198 1328
all weight 1332 0.07121181 0.27931942 0.01552099 2.17675255 8.81762490 1196 1329
all a8 1332 0.06963941 0.25372647 0.01535635 2.17245442 8.77980699 1184 1330
0 teacher 111 0.00000000 0.00000000 0.00000000 3.16510731 23.69128613 111 111
0 gguf 111 0.10895386 0.42915501 0.02324486 3.28833195 26.79812574 95 110
0 weight 111 0.09774398 0.35370182 0.02133256 3.39219656 29.73118680 96 111
0 a8 111 0.10005240 0.44106718 0.02171916 3.33232368 28.00333707 97 111
1 teacher 111 0.00000000 0.00000000 0.00000000 2.28149814 9.79133823 111 111
1 gguf 111 0.06426326 0.20198950 0.01478425 2.41021179 11.13631945 103 111
1 weight 111 0.07329271 0.28280791 0.01648398 2.36472445 10.64110629 100 111
1 a8 111 0.07509580 0.30485773 0.01749146 2.36128949 10.60461715 98 111
2 teacher 111 0.00000000 0.00000000 0.00000000 2.53008836 12.55461536 111 111
2 gguf 111 0.08980057 0.28909684 0.01891253 2.72774842 15.29840271 96 111
2 weight 111 0.08585163 0.39660899 0.01856874 2.72573588 15.26764497 102 111
2 a8 111 0.07616839 0.29742565 0.01680069 2.71375103 15.08575668 104 111
3 teacher 111 0.00000000 0.00000000 0.00000000 2.10055054 8.17066691 111 111
3 gguf 111 0.08408900 0.33755224 0.01843956 2.27219240 9.70064519 104 110
3 weight 111 0.06806251 0.27467930 0.01562159 2.25059534 9.49338591 101 111
3 a8 111 0.07990474 0.25424756 0.01845533 2.31854188 10.16084778 98 111
4 teacher 111 0.00000000 0.00000000 0.00000000 2.46357127 11.74668731 111 111
4 gguf 111 0.08105640 0.27052154 0.01862743 2.53537987 12.62122439 91 111
4 weight 111 0.08985903 0.28153241 0.01983996 2.59915701 13.45239303 92 111
4 a8 111 0.08139978 0.32149420 0.01843538 2.52715472 12.51783863 93 111
5 teacher 111 0.00000000 0.00000000 -0.00000000 1.74776891 5.74177793 111 111
5 gguf 111 0.03323959 0.13136873 0.00765968 1.78586740 5.96475153 99 111
5 weight 111 0.03279561 0.11492504 0.00762600 1.77030993 5.87267322 100 111
5 a8 111 0.02945934 0.10302667 0.00689026 1.77436612 5.89654225 99 111
6 teacher 111 0.00000000 0.00000000 0.00000000 2.41276172 11.16475251 111 111
6 gguf 111 0.06038969 0.19007164 0.01376909 2.53674841 12.63850885 96 111
6 weight 111 0.07843288 0.19519978 0.01736232 2.54033051 12.68386241 96 111
6 a8 111 0.08773820 0.24499261 0.01910651 2.53019813 12.55599359 96 111
7 teacher 111 0.00000000 0.00000000 0.00000000 2.02662916 7.58846368 111 111
7 gguf 111 0.03224986 0.09225811 0.00761816 2.04553581 7.73330102 102 110
7 weight 111 0.04520634 0.13595803 0.01086414 2.06652608 7.89734070 97 110
7 a8 111 0.04273580 0.14500658 0.01031007 2.06933126 7.91952525 99 110
8 teacher 111 0.00000000 0.00000000 -0.00000000 0.75866680 2.13542737 111 111
8 gguf 111 0.00997810 0.05065158 0.00231190 0.76718671 2.15369874 108 111
8 weight 111 0.00978831 0.05428376 0.00229937 0.76381028 2.14643920 107 111
8 a8 111 0.00951361 0.04448957 0.00227372 0.75240621 2.12210009 108 111
9 teacher 111 0.00000000 0.00000000 0.00000000 0.58358819 1.79245859 111 111
9 gguf 111 0.01471587 0.06723685 0.00359495 0.60725193 1.83538070 110 111
9 weight 111 0.01089082 0.05552479 0.00266642 0.59034658 1.80461376 110 111
9 a8 111 0.01246624 0.05017422 0.00307194 0.59517804 1.81335376 108 111
10 teacher 111 0.00000000 0.00000000 0.00000000 2.80872552 16.58876264 111 111
10 gguf 111 0.12386734 0.38964065 0.02520855 2.74684351 15.59333394 98 110
10 weight 111 0.15813436 0.54830705 0.03057857 2.77209576 15.99211454 99 110
10 a8 111 0.13795387 0.33450538 0.02758766 2.80540898 16.53383659 92 110
11 teacher 111 0.00000000 0.00000000 0.00000000 2.12671371 8.38725853 111 111
11 gguf 111 0.08821643 0.33409106 0.01969285 2.25968984 9.58011731 96 111
11 weight 111 0.10448354 0.40375429 0.02300818 2.28520220 9.82767313 96 110
11 a8 111 0.10318472 0.37937238 0.02213401 2.28950355 9.87003653 92 111
```

Recomputed the aggregate mean KL, JS, NLL and both agreement rates
from all 12 windows and checked all predicates. Each candidate
reduced mean KL in six windows and raised it in six. For A8 the
largest absolute mean KL increase was window 6 (English transit).
Weight alone fails KL (+8.06%), p95 KL, JS (+7.13%) and PPL
(+1.16%). A8 fails mean KL (+5.67%), JS (+5.99%) and top-1
(14 fewer matches, −1.051 percentage points). It passes p95 KL,
PPL (+0.72%) and top-5. The improved local Frobenius error did
not predict the complete model result. No token-speed qualification
or claim of statistical significance. These short windows do not
exercise the long-context sparse budget, cache or RESTORE behavior.

Keep the fixed grid as the negative control for the next decision
on the same inexpensive integer dot. Test activation-aware scaling
and expert-balanced calibration on separate data, without adding
per-group floating operations to the hot loop. Use new held-out
windows before any adoption decision. Native B570 and AVX2 throughput
and matched service speed remain the selection criteria for eligible
formats. Do not promote a numerical improvement alone.

#### Activation-weighted integer groups and independent Engram screen

Use the same verified full command and original 12 windows for development
only. Run once in lockstep, stopping on any verification, routing, finite,
shape or mapping failure. Four separate calibration sequences of 64 tokens
pass through each teacher layer before scoring. Estimate a diagonal input
second moment per expert, shrink toward the layer with 64 pseudo-observations,
clip relative importance to [0.125,8], minimize weighted reconstruction error
and refit the final half scale by scalar weighted least squares. Gather the
down inputs after SiLU multiplication. Preserve all packed fields, including
the shared tail. This original design tests a cheap diagonal approximation
motivated by the calibration papers above. No trellis decoder or online
smoothing. Isolate the encoder from the earlier fixed grid via the same
controls and windows. Treat the joint fit as one candidate for screening,
with separate moment and refit ablations required before adoption.

Keep Q5_0 Engram for the baseline, gate-only, up-only, down-only, gate+up,
all changed weights with float inputs, and all with A8. Test a separate
Q8_0 Engram control and all-A8 arm using gguf 0.19.0 on accessed teacher
rows. Require the previous six quality screens against the same Engram
to advance any trunk variant to a native component trial. Use the Q5_0
baseline to judge the Engram-only change. No selection from Q8_0 masking
a failed Q5_0 comparison. Count only 35037607040 trunk weights and their
payload for bpw. Charge lookup storage on the host and later measure its
latency separately. No format deployment from this development set.

#### Calibrated development outcome

Measured source c2581b39b6345029d70d3f15c5b1879ff8869f01,
ten unit tests passed. All 38 inputs verified before scoring and
identities checked after. Same 1332 positions, controls identical to
654d7054b0. Of 256 experts, 147 to 230 observed per calibration layer
(2048 assignments each). Host table bytes 14080315392 or 21760487424
for Q8_0. No lookup latency result. All trunk payloads 5.188491 bpw.
Only Q4_K projections change. Gate, up, down and pair use A8 on the
changed projections. Q8 and a8q8 alone change the lookup table.

```
arm KL KL95 JS NLL PPL teacher_argmax_hits top5_hits failed_screens
teacher 0.00000000 0.00000000 0.00000000 2.08380580 8.03499037 1332 1332 -
gguf 0.06590166 0.25230049 0.01448865 2.16524900 8.71677215 1198 1328 -
q8 0.06641514 0.24604026 0.01454095 2.16471385 8.71210859 1188 1327 -
gate 0.06867961 0.25906934 0.01466424 2.16479294 8.71279762 1198 1328 -
up 0.06577256 0.24561708 0.01455420 2.17015505 8.75964210 1198 1330 -
down 0.06983641 0.25176686 0.01526016 2.18081386 8.85350888 1189 1327 kl,js,ppl
pair 0.06862160 0.27404138 0.01514708 2.17153007 8.77169508 1203 1330 kl95
weight 0.06796594 0.25632777 0.01481556 2.17121235 8.76890857 1176 1330 top1
a8 0.07130875 0.27367096 0.01529178 2.17271382 8.78208471 1191 1328 kl,kl95,js
a8q8 0.06849802 0.25680196 0.01480797 2.17880150 8.83571030 1191 1330 ppl
```

Per-window mean KL in input order for the interaction comparison.
Full scores can be regenerated using the pinned command and inputs.

```
gguf 0.1089539 0.0642633 0.0898006 0.0840890 0.0810564 0.0332396 0.0603897 0.0322499 0.0099781 0.0147159 0.1238673 0.0882164
q8 0.1035276 0.0773693 0.0857519 0.0707232 0.0748763 0.0316942 0.0681449 0.0305667 0.0088182 0.0155133 0.1465626 0.0834335
gate 0.1169291 0.0693378 0.0917929 0.0734235 0.0680271 0.0303142 0.0671289 0.0289270 0.0100009 0.0137855 0.1589243 0.0955640
up 0.0943947 0.0652489 0.0873696 0.0924668 0.0730368 0.0354891 0.0721751 0.0363103 0.0094928 0.0128605 0.1210962 0.0893301
down 0.1117351 0.0834284 0.0770287 0.0884576 0.0774238 0.0345002 0.0828736 0.0354947 0.0092808 0.0163987 0.1462102 0.0752051
pair 0.0937570 0.0763550 0.1025908 0.0987186 0.0721486 0.0293255 0.0681280 0.0336927 0.0092664 0.0119193 0.1278840 0.0996732
weight 0.1121530 0.0773982 0.0904743 0.0656598 0.0777577 0.0349529 0.0785152 0.0376617 0.0096910 0.0110085 0.1378696 0.0824494
a8 0.1216236 0.0789043 0.0998718 0.0741398 0.0684497 0.0303036 0.0761021 0.0300835 0.0096953 0.0109157 0.1619098 0.0937055
a8q8 0.1040685 0.0862775 0.0884493 0.0716235 0.0813363 0.0336035 0.0751889 0.0345160 0.0090226 0.0102847 0.1366182 0.0909872
```

Advance only individual gate and up dots at K2048 to component
screening. Up has lower mean and p95 KL, unchanged top-1 and slightly
higher JS and PPL. Combined gate+up fails p95. Keep Q5_0 Engram for
matched tests. The Q8_0 lookup alone passed but gave mixed changes.
No equivalence or adoption claim. K512 remains an arithmetic check.

Every nonresident job eligible for CPU dispatch can run on B570 too.
Require identical inputs, activation rounding, dot sums, scales, fused
operations, final bits and handoff across placements. CPU executes
only nonresident work explicitly left off GPU by the scheduler.
See [the isolated comparison](../bench/sycl/expert_int8/README.md)
for the narrower shared A8 dot check and its limits.

#### Native integer dot comparison

Measured 3b8852e529c9f54159ca0d1bb6de45d95068b856 using the committed
[fixture and plan](../bench/sycl/expert_int8/README.md), B570 Level Zero,
oneAPI 2026.2 and Zen 3. Component 306288 bytes SHA-256
`8b32d0a8a36aea6753046e15dfe2e545935e20da0e6f65be728f560d681f3669`.
Smoke and both processes completed, no fresh kernel fault observed,
temporary build retired by the verified recipe. Bitwise agreement of
AVX2 M1 and M4 with XMX M8 on the same A8 packet, raw dot and FP32
scaled result for 4096 K2048 and 16384 K512 outputs. No assertion
about whole experts, activation preparation or service performance.

Microseconds per sweep, two forward then two reverse observations.
0 control, 1 grouped, 2 expanded INT8, 3 expanded FP16.

```
device K M matrices mode forward1 forward2 reverse1 reverse2
cpu 2048 1 1 0 49.534 42.815 37.624 35.095
cpu 2048 1 1 1 21.711 22.687 21.861 24.472
cpu 2048 4 1 0 83.258 75.681 80.750 78.980
cpu 2048 4 1 1 53.225 49.290 50.461 49.696
cpu 2048 1 128 0 5665.615 6117.040 6616.757 5831.838
cpu 2048 1 128 1 4626.488 3917.448 4428.410 4046.601
cpu 2048 4 128 0 10423.395 10757.279 10804.112 10694.721
cpu 2048 4 128 1 6975.006 6875.639 7020.572 7515.699
cpu 512 1 1 0 58.827 55.512 51.755 51.111
cpu 512 1 1 1 31.519 26.330 26.232 27.653
cpu 512 4 1 0 94.617 94.250 105.757 97.790
cpu 512 4 1 1 56.883 56.722 57.376 56.453
cpu 512 1 128 0 9369.220 9843.563 6986.628 7059.255
cpu 512 1 128 1 5906.774 6016.466 4710.742 4733.239
cpu 512 4 128 0 12169.569 12635.421 13805.139 13665.637
cpu 512 4 128 1 7811.497 8051.753 8308.237 8389.485
gpu 2048 8 16 0 270.439 25.835 55.830 25.663
gpu 2048 8 16 1 21.716 69.465 36.092 25.041
gpu 2048 8 16 2 32.106 29.137 29.271 72.216
gpu 2048 8 16 3 97.741 139.701 109.081 112.658
gpu 2048 32 16 0 78.433 44.124 84.421 44.077
gpu 2048 32 16 1 112.904 90.307 46.190 84.013
gpu 2048 32 16 2 121.543 77.539 97.982 63.007
gpu 2048 32 16 3 144.459 159.484 129.219 144.792
gpu 512 8 16 0 17.095 16.906 16.896 60.366
gpu 512 8 16 1 14.892 14.903 14.879 21.571
gpu 512 8 16 2 90.482 50.200 47.747 86.386
gpu 512 8 16 3 109.169 101.096 100.792 101.002
gpu 512 32 16 0 100.782 87.879 74.753 53.571
gpu 512 32 16 1 91.303 77.552 46.930 73.049
gpu 512 32 16 2 100.654 62.216 90.917 91.415
gpu 512 32 16 3 123.602 118.369 122.471 118.222
```

For K2048 CPU ratios are 1.38 to 2.08 across process means. Each
staged row uses 1284 bytes including gains and FP32 unit versus 1152
control bytes. L3-exceeding M1 processes gave 1.38 and 1.47. K2048
GPU M8 passed by means but with severe spread including a 270.439 us
control sample. M32 failed in both orders. No GPU service speed claim.
The K512 checks are diagnostic only. Proceed to the M32 reuse test.

#### M32 reuse screen

1a840a0a506c97447a53b1e2ab666d97e615bb78, 432032 bytes
`9a34e45e534cb57dd11a7490c829b2d99d9e28080ce6a4903ebf0b893be929c9`.
Both orders completed. No fresh kernel fault observed. Temporary
build retired as planned. Each variant matched AVX2 dots and FP32
bits for 16384 outputs. Microseconds for 16 matrices, K2048 M32.

```
process mode six_samples mean
0 0 71.63 52.054 52.878 46.212 52.984 46.309 53.6778
0 1 51.572 44.807 51.565 51.618 44.764 63.919 51.3742
0 4 26.197 34.002 26.149 34.276 33.147 33.393 31.194
0 5 33.418 25.403 33.714 25.934 20.231 27.739 27.7398
1 0 74.642 89.513 46.294 46.275 53.04 52.9 60.444
1 1 59.275 73.632 78.998 55.994 44.733 49.969 60.4335
1 4 79.572 57.915 78.187 26.126 34.095 26.24 50.3558
1 5 44.275 20.227 56.147 20.176 33.408 33.597 34.6383
```

Both reuse variants beat modes 0 and 1 by process means. Mode 5
(four tiles) is faster than mode 1 by 1.85x and 1.74x. Attribute
this to reusing the unpack, not to the quantizer. Measure the
affine control with the same reuse before comparing formats.

#### Equal reuse screen

c96a752b965356b876d9c47ce47df27099e9815f, 471408 bytes
`a22790d8455307edec5a529736a969b0ffc7fd004cb20002d71cea9aaf643774`.
Same checks, zero mismatches on each 16384-output smoke, two clean
exits, no new kernel fault observed, temporary build retired. Modes
6 and 7 reuse affine across two and four tiles. Units as above.

```
process M-mode six_samples mean
0 8-0 43.974 31.181 22.34 22.331 22.236 27.584 28.2743
0 8-1 24.51 24.7 17.551 17.501 17.658 17.619 19.9232
0 32-0 55.144 50.576 43.878 60.791 60.342 111.787 63.753
0 32-1 44.839 51.593 51.739 44.803 111.986 44.851 58.3018
0 32-6 35.667 30.281 37.006 37.226 66.267 72.715 46.527
0 32-4 34.052 34.013 26.106 26.118 62.422 55.657 39.728
0 32-7 48.027 54.505 52.751 52.831 48.062 97.29 58.911
0 32-5 33.955 25.587 20.949 28.434 69.391 46.875 37.5318
1 8-1 37.498 17.462 17.489 35.745 29.733 17.652 25.9298
1 8-0 26.16 29.827 29.815 22.355 23.185 29.721 26.8438
1 32-5 43.414 33.825 25.605 20.927 28.321 20.916 28.8347
1 32-7 48.219 54.623 54.637 52.759 48.144 87.364 57.6243
1 32-4 42.659 33.24 26.14 34.39 33.885 46.339 36.1088
1 32-6 46.248 30.392 37.964 30.296 30.418 63.673 39.8318
1 32-1 107.732 50.288 51.58 51.527 49.92 57.974 61.5035
1 32-0 57.539 43.861 43.769 50.719 48.838 48.563 48.8815
```

M8 ratios 1.42 and 1.04, sensitive to order. M32 mode 1 loses
to mode 0 in reverse. Both reuse variants pass against matching
affine, mode 5 vs best affine mode 6 gives 1.24 and 1.38.
Affine uses prearranged FP32 scale and offset arrays. This
does not measure a production Q4_K kernel. Advance mode 5 only
as an M32 arithmetic candidate pending real packet parity,
staging, actual Q4_K comparison and end-to-end evidence.

#### Shared projection packet check

At 84acbd86711255b63f7699238c63015779aea03c the standalone diagnostic
used 499584-byte executable SHA-256
`7d05ca35dea3485751cf1ea2601c82fbc51a176ee98d664f8b1897d4943b6d44`
and the 1050752-byte in-memory fixture
`1774684aae364eda06d50235edaafb7b73d6f9944f0afb2db152bd4b82d060e1`.
Verified smoke exit, no fresh fault observed, temporary executable and
objects retired. Separate CPU and GPU packet preparation matched all
65536 A8 codes and 32 FP32 scales. The raw sums and FP32 outputs
matched bit for bit across NumPy, AVX2 M1 and M4, and XMX M32 for
all 16384 outputs on pooled real up rows and synthetic inputs. This
uses uniform importance to isolate the arithmetic, with correctly
rounded device division. No timing inferred for this build.

Retain the two teacher row samples under the model directory for
the next production comparison. Prioritize up alone against the
actual dispatched Q4_K kernel. Include activation packing, row
conversion, placement, fused gate interaction, final routing and
synchronization. Check identical completed job outputs under forced
CPU and GPU placement before switching dynamically. Evaluate on
new held-out sequences before adoption. Keep ordinary Unbound and
the unified fallback intact, with G8 pending the separate handoff
and service qualification. No runtime format or scheduler change.

#### Native Q4_K prefill preparation cost

Keep existing quantizers eligible and compare preparation costs before
replacing a format. Follow this experiment through each applicable gate.
At 4097 rows the 1596 small 12/12 slices requested 10.04 GB of FP16
stores. G8's sequential path invokes iq_dequant_expert_f16 on all three
planes, then Gemm::f16, swiglu_interleaved and Gemm::f16. The default
gemm_run calls oneMKL with FP16 operands and FP32 output. BMG normally
disables the separate staging copy. Neither oneMKL's exact instruction
mix nor DRAM saturation is established by this source path.

Run `/usr/bin/python3 -IB bench/sycl/q4_small/run.py $(git rev-parse HEAD)`.
Isolated component, no server or engine selection changes. Use the verified
Niko 3c18849d1e MIT checkout with the 47209e2402 G8 patch set, same
oneAPI 2026.2 AOT and Zen 3. Build only the component target in a private
temporary tree. Recheck recipe, source and final executable, remove that
tree when closed. Existing ordinary, unified and G8 consumers unchanged.
Main wrote the subgroup product from the GGUF Q4_K layout and the local
G8 arithmetic contract. No additional engine source. Process a complete
expert on one in-order GPU queue, device-resident, no extra weight layout.
Use actual G8 production calls for control. This GPU-only prefill fixture
does not qualify any dynamically CPU-eligible work. No decode selection.

Select layer 19 experts 0–1 in smoke and 0–15 for clean samples,
deterministic FP16 inputs, M1 through M7. Test native chain 0,
direct gate/up 1, direct down 2, both 3 and both without the now unused
dequantization 4. Compare 1 and 2 against 0, 3 against both and 0,
4 against 3 and 0. Preserve half rounding in the direct dot but change
accumulation order. Require all guards, finite values, unmodified inputs,
untouched row padding and worst per-expert relative L2 at most 0.0001
gate/up, 0.001 after SwiGLU and 0.002 down. This is a diagnostic screen,
not a replacement for exact job parity. Abort on any failure. One warm
pass per arm after the reference. Time M1,4,7 in two independent processes,
0 through 4 then mirrored and the reverse order in process two. Require
1000 clock calls under 1 ms and 32 sweeps with one drain at least 1 ms.
Keep UR validation for both arms. Compare process means in both orders.
Only advance a faster full chain per shape, then test actual row frequencies,
transfers, numerical equivalence, dispatch and service before adoption.

#### Q4_K small resident products

At e6f77777e9d8526c696a42fa36a33ce48aaccd00, component 59589512 bytes
`232940833d07119937ada2ce3eff737853ac1f31e5c16cd39741ac669f31efe0`,
Unbound B570 L19. Both orders and smoke passed verification, no
driver event, temporary tree retired. Maximum relative L2 per expert
1.8381e-7 gate/up, 3.5988e-5 SwiGLU and 3.2136e-5 down. Not bitwise.
Microseconds per expert, samples then process means.

```
M mode forward1 forward2 reverse1 reverse2 meanF meanR
1 0 74.9901 83.3504 86.9822 78.2776 79.1702 82.6299
1 1 62.566 69.2308 83.331 59.4885 65.8984 71.4098
1 2 76.7017 82.2755 75.3651 63.0495 79.4886 69.2073
1 3 61.9702 62.217 95.393 54.5581 62.0936 74.9755
1 4 43.4675 35.1972 66.5281 39.4764 39.3324 53.0022
4 0 81.2995 130.1358 90.6815 71.0429 105.7176 80.8622
4 1 105.3435 220.5856 89.8465 87.16 162.9646 88.5033
4 2 63.8166 131.823 94.3731 63.6793 97.8198 79.0262
4 3 97.3863 191.6922 101.1568 105.1077 144.5393 103.1322
4 4 68.772 134.0466 67.7519 65.2485 101.4093 66.5002
7 0 131.7463 65.2997 183.5224 160.6652 98.523 172.0938
7 1 112.5355 114.2237 171.3636 219.2515 113.3796 195.3075
7 2 98.0844 71.0763 70.9434 155.0862 84.5804 113.0148
7 3 126.6028 142.3525 130.2913 180.4034 134.4776 155.3474
7 4 93.188 97.3968 96.9096 90.0582 95.2924 93.4839
```

1 vs 0 only wins at M1. 2 vs 0 wins M4 and M7. 3 does not
consistently beat both individual changes. 4 vs 3 and 0 wins by
process means for each M. Ratios 2.01/1.56 at M1, 1.04/1.22 at
M4 and 1.03/1.84 at M7. Large dispersion limits inference. The
omitted DQ in 4 also removes a submission. Avoid attributing all
of the gain to memory traffic. Keep the direct chain for comparisons
only. Do not route dynamically. Compare a preparation change retaining
the original oneMKL accumulation order before integrating anything.

#### Alternative formats and an integer trellis

Compare existing formats as well as Q4_K_M execution improvements.
Sources below are design and measurement references only. No external
code, codebook, artifact or training sample imported.

- [Shelf EXL3-INT8](https://raw.githubusercontent.com/kusuriya-labs/shelf/943135bdb2ca649ff0fc6e66d88f241eb72c2719/docs/perf/exl3-int8-prefill-quality.md)
  reports a path-dependent quality difference on R9700 and Qwen3.8-27B.
  Neither its ROCm performance nor its KV/control comparison establishes
  Arc throughput or Qwen4 equivalence. Retain per-window KLD checks.
- [QTIP](https://arxiv.org/abs/2406.11235) separates a trellis decoder
  from the large effective codebook. Test a two-state path below that
  decodes independently at K32 boundaries. Compare with independent
  rounding and a fixed offset to isolate state benefits.
- [QServe QoQ](https://arxiv.org/abs/2405.04532), [QQQ](https://arxiv.org/abs/2406.09904)
  and [Shifter Quantization](https://arxiv.org/abs/2611.33080)
  prioritize cheap reconstruction for integer matrix operations. Our
  group gains already allow one full integer reduction. Test replacing
  the multiplier with a shift only if its grid passes model quality.
  Do not assume uniform shift cost for byte lanes on AVX2.
- [T-MAC](https://arxiv.org/abs/2407.00088) suggests lookup products
  for CPU misses. The lookup construction cost per token and a second
  compatible GPU path need measuring. [QUIK](https://arxiv.org/abs/2310.09259)
  preserves high precision on outliers, adding a side matrix and another
  reduction that must have identical ordering across devices.
- [QuIP#](https://arxiv.org/abs/2402.04396), [HIGGS](https://arxiv.org/abs/2411.17525),
  [Leech lattice VQ](https://arxiv.org/abs/2603.11021) and
  [AQLM](https://arxiv.org/abs/2401.06118) motivate transformed or
  multi-codebook vectors. Charge transform, gathers, auxiliary memory
  and conversion to DPAS lanes. None of these published results establishes
  an advantage over this machine's current native path.

Original experiment, not an implementation of the papers. Keep the
same fixed 4.5 bpw Q4_K projection payload and shared 64-element tail.
Use a W4 signed code and 4-bit gain 1..15. At each K32 packet reset
the entering state to 0. The low bit of the previous gain selects
whether to add floor(gain/2) to the current signed byte product.
The tail uses two 16-element groups per packet. Find the minimum
error path with two states and refit one half scale per row. Compare
0 no offsets, 1 trellis, 2 always offset, with identical row-scale
search and refit. Arithmetic stays in [-120,112]. Require exhaustive
agreement for sample packets and exact AVX2 and Xe2 emulation.

Use the same quality venv, isolated Python and environment as verify_full,
running path_screen.py with the full revision after unit tests. Use the
two previously verified BF16 row samples, 16 symmetric A8 vectors
per width from seeds 5600 and 570 respectively. Include all projections
as sensitivity checks, even those normally preserved at higher precision.
Compare aggregate relative Frobenius and product error per sample,
report per projection. Advance the trellis only if both aggregate metrics
improve over mode 0 in both samples. Same rule for mode 2. Stop on
invalid bytes, range, numerical or coverage failure. Require separate
whole-model evaluation and timed native evidence before adoption.

#### Packet selection results and whole-model screen

16b379be1504298d0cdaed3894a5dbd772f29f60, 12 tests passed. First and
second samples, each 2654208 weights. Pairs are weight and product
relative errors in order 0,1,2. Both alternatives pass the aggregate
proxy, although offset increases second-sample up product error.

```
0 all 0.06871845 0.06874465 0.06569982 0.06596473 0.06797991 0.06757908
0 gate 0.06896030 0.06931115 0.06589244 0.06547755 0.06821721 0.06739739
0 up 0.06857969 0.06834573 0.06558246 0.06640591 0.06791156 0.06770109
0 down 0.06829332 0.06798761 0.06539016 0.06616785 0.06728097 0.06783894
1 all 0.06901145 0.06915494 0.06597547 0.06587064 0.06831744 0.06869658
1 gate 0.06937430 0.06987961 0.06633814 0.06674453 0.06867850 0.06913185
1 up 0.06872804 0.06859288 0.06567655 0.06486688 0.06806297 0.06885940
1 down 0.06872140 0.06856058 0.06575103 0.06649065 0.06791283 0.06621408
```

Require the streaming implementation to agree exactly with the packed
implementation on the two samples and random weighted rows before the
next run. Resolve exact half-scale fit ties by retaining the original
scale. Repeat path_screen.py and tests first. Repeat verify_full.py once
with the same 38 hashes, 12 development sequences, 4 disjoint calibration
sequences, Q5_0 Engram, six predeclared quality criteria and controller.
Keep the same FP32 teacher and GGUF controls. Run 0 plain, 1 path and 2
offset with actual activation weighting, each on gate, up, down, gate+up
and all eligible projections. Quantize the corresponding inputs to A8.
Preserve all higher precision projections. Compare each to GGUF and
to its matching plain scope. A failed single scope does not qualify
through a different scope. No selection based on partial metrics.
Prioritize passing wider coverage with a cheap decoder for separate
kernel checks. These development data cannot establish adoption.
Allow up to 8 hours for the single serialized offline run.

#### Complete integer decoder screen

Source 6612c2cc24b451f5bdd9f4904a08b2909c27bf8a. Verified the
source before and after, all model inputs, 40 layers and 12 windows
of 111 positions each. Reference PyTorch convolution and DeltaNet.
Calibration touched 147 to 230 experts per layer. GGUF metrics exactly
repeated the prior control. All trunk payloads including metadata
are 5.188491 bpw. Replacements use 4.5 bpw on the selected tensors.
The all scope replaces 100 routed tensors and leaves the other 20
unchanged. Engram stays separate. This is offline development evidence
without KV quantization or speculative decoding.

```
arm KL KL95 JS top1 top5 nll ppl failed
teacher 0.00000000 0.00000000 0.00000000 1.00000000 1.00000000 2.08380580 8.03499037 control
gguf 0.06590166 0.25230049 0.01448865 0.89939940 0.99699700 2.16524900 8.71677215 control
plain_gate 0.06691220 0.25789386 0.01435107 0.89639640 0.99699700 2.17471642 8.79968931 pass
plain_up 0.06608767 0.25226828 0.01452155 0.90165165 0.99699700 2.16775823 8.73867193 pass
plain_down 0.06834672 0.25936425 0.01512790 0.89039039 0.99774775 2.17369145 8.79067451 pass
plain_pair 0.06990364 0.27389539 0.01526015 0.89489489 0.99774775 2.17676898 8.81776977 kl,kl95,js,ppl
plain_all 0.07141170 0.28272413 0.01533997 0.89414414 0.99624625 2.16915942 8.75092511 kl,kl95,js
path_gate 0.06543114 0.23325546 0.01430830 0.90165165 0.99774775 2.15460765 8.62450567 pass
path_up 0.06507941 0.25528927 0.01452041 0.90090090 0.99774775 2.16584564 8.72197442 pass
path_down 0.06616014 0.24471897 0.01428532 0.89339339 0.99549550 2.17231942 8.77862179 pass
path_pair 0.06625440 0.26982147 0.01444975 0.88963964 0.99774775 2.15789339 8.65289022 kl95
path_all 0.06450200 0.23896800 0.01431791 0.89864865 0.99924925 2.17297235 8.78435548 pass
offset_gate 0.06987488 0.26033626 0.01497297 0.89864865 0.99624625 2.16550801 8.71903014 kl
offset_up 0.06307110 0.23640234 0.01423424 0.89789790 0.99924925 2.16976626 8.75623710 pass
offset_down 0.06468210 0.25171440 0.01412551 0.90915916 0.99774775 2.17029909 8.76090397 pass
offset_pair 0.06990277 0.25490276 0.01483454 0.89564565 0.99624625 2.17266371 8.78164463 kl
offset_all 0.06491942 0.23452715 0.01424425 0.89564565 0.99849850 2.16595177 8.72290013 pass

window GGUF_KL delta_plain_all delta_path_all delta_offset_all
0 0.1089539 0.0119250 -0.0184861 -0.0177161
1 0.0642633 0.0192728 0.0215732 0.0087936
2 0.0898006 0.0108307 -0.0225151 -0.0056927
3 0.0840890 -0.0153537 0.0110621 0.0194238
4 0.0810564 -0.0089272 -0.0113448 -0.0222975
5 0.0332396 -0.0018904 -0.0014472 -0.0004063
6 0.0603897 0.0151367 0.0126926 -0.0002405
7 0.0322499 -0.0001781 0.0031257 0.0087628
8 0.0099781 -0.0001370 0.0003163 -0.0010408
9 0.0147159 -0.0035611 -0.0016626 0.0016644
10 0.1238673 0.0270545 -0.0004362 0.0152188
11 0.0882164 0.0119482 -0.0096738 -0.0182565
```

Both path and offset pass all six development gates at full eligible
coverage. Neither passes every narrower scope. Preserve the failures
above. The two all arms have slightly higher PPL than GGUF. No quality
superiority claim. Screen both decoders against plain at equal XMX reuse
and on Zen 3 as specified in bench/sycl/expert_int8/README.md. Check
whether the extra bias arithmetic consumes the available speed margin.

#### AVX2 and XMX decoder costs

fa2ee5d380fc97341d17a43c40f336b7a4899aff. Packet 3152256 bytes
`8ec3976c05a9451090f78dbc26b06e8e6891a5f4a82c8379ca88a5c7576e58fb`.
Executable 632912 bytes
`d272ed6f7813fc6f287638e886a665f55975b692332c5b4916d05ebaa1df9623`.
UR smoke and both clean workers passed. Per mode all 65536 A8 codes,
32 scales, 16384 dots and outputs matched exactly. No new kernel
fault observed. Retired temporary files after verification. Individual
microseconds per call by process in forward then reverse order.

```
cpu1-0 23.84 23.6845 28.6354 22.0567 mean 24.5541
cpu4-0 51.8168 56.963 60.6619 51.6286 mean 55.2676
gpu32-0 40.6137 20.2416 38.2599 20.2108 mean 29.8315
cpu1-1 21.5381 29.5259 20.003 23.0383 mean 23.5263
cpu4-1 45.064 50.9388 52.2927 45.3093 mean 48.4012
gpu32-1 36.5834 36.7438 52.5365 43.2441 mean 42.2769
cpu1-2 19.0504 23.3629 20.9808 19.422 mean 20.7040
cpu4-2 47.3565 52.0514 44.311 48.1512 mean 47.9675
gpu32-2 59.0714 58.6018 30.8603 31.0226 mean 44.8890
cpu1-2 22.4552 19.6907 19.9417 20.1619 mean 20.5624
cpu4-2 42.2598 43.8159 43.6465 47.6252 mean 44.3368
gpu32-2 45.9036 22.9649 23.0515 22.2279 mean 28.5370
cpu1-1 20.8502 18.7683 19.8556 29.3942 mean 22.2171
cpu4-1 42.1644 42.2035 41.8836 52.0829 mean 44.5836
gpu32-1 48.5384 37.384 36.5335 36.7313 mean 39.7968
cpu1-0 21.6039 24.9428 21.2134 21.4181 mean 22.2945
cpu4-0 51.4155 58.1129 53.909 50.7918 mean 53.5573
gpu32-0 31.8473 23.4164 21.9682 31.0459 mean 27.0694
```

Both CPU variants beat plain in both orders but the small M1 path
difference in reverse needs caution. Neither GPU variant beats plain.
GPU service varies considerably. Compare the cost of deriving group
offsets at runtime with a precomputed metadata byte and independently
test packed unsigned multiply-add. No service, fused job or token rate
claim. CPU and GPU use different M and expert counts.

#### Xe2 bias variants

f39c2ea7c06e89e9ebb927ed6a123b13b5d14c73, same packet. Executable
958696 bytes `13f7b750d4ae47205e293f8869e73ccf9146ed50ca5972287f4361c5656835ec`.
All nine passed smoke and both process checks, no new kernel fault
observed, temporary build retired. Microseconds, forward then reverse.

```
gpu32-0 46.5687 36.6498 50.0175 23.4876 mean 39.1809
gpu32-1 63.5203 50.9123 36.0313 62.9813 mean 53.3613
gpu32-2 42.139 37.6516 61.3236 37.5342 mean 44.6621
gpu32-3 29.5663 63.1906 57.8484 46.7017 mean 49.3268
gpu32-4 63.2447 59.8263 61.0893 57.5 mean 60.4151
gpu32-5 46.408 46.3001 52.8334 60.7 mean 51.5604
gpu32-6 62.4015 29.53 47.4154 50.5063 mean 47.4633
gpu32-7 62.6576 50.2713 64.6538 62.6337 mean 60.0541
gpu32-8 55.0943 37.9052 51.3176 24.3975 mean 42.1786
gpu32-8 60.9968 61.5474 60.9476 47.3176 mean 57.7024
gpu32-7 70.0581 70.3886 70.1183 64.9589 mean 68.8810
gpu32-6 59.6979 65.3467 47.3416 60.3165 mean 58.1757
gpu32-5 58.0247 67.5479 43.3796 59.7578 mean 57.1775
gpu32-4 60.8235 65.3419 33.2461 44.2044 mean 50.9040
gpu32-3 60.1346 68.712 62.8702 33.1107 mean 56.2069
gpu32-2 32.7236 62.0928 55.8146 40.4494 mean 47.7701
gpu32-1 72.402 74.6181 73.1718 64.659 mean 71.2127
gpu32-0 40.955 41.1342 40.5598 39.3488 mean 40.4994
```

Only 3 over 1 wins both orders among single changes. Neither combined
arm beats both prerequisites in both orders. No variant beats plain
in both. Do not spend extra VRAM on these layouts. Keep compact offset
as the simplest passing all-scope comparator. The measured sensitivity
to unpack work motivates testing native mixed-width products.

#### X2A evaluation

Track the [user's shared Gemini design](https://share.gemini.google/G2vgLbusoICz)
as a hypothesis. Independently implement from the mathematical description.
Do not import sample code. Compare Q4_X2A, down L10–39 Q5_X2A, and
additional gate L20–29 Q5_X2A. Recount all 120 tensors and trunk bytes
from actual geometry, excluding Engram. Keep other tensors fixed to
isolate the change. Check optional dense and Engram changes separately.
First isolate rotation and bit allocation using scale fitting, then
test calibration and Hessian error feedback. Require model quality
before advancing a format. Check mixed s4 by s8 compilation, actual
lane layout, high-plane correction, AVX2 sums, FP32 order, parity and
performance including rotation, packing and placement. Keep final job
bit equality even where the proposal permits tolerance. Evaluate
decode and prefill separately before any service change.

First X2A screen. Run unit discovery, then one verified offline run
with the previous 38 inputs, identical 12 windows and controls. Stop
on any check failure or after 8 hours. No fitting on evaluation data.
Use unweighted group least squares, three scale iterations and actual
plane round trips. Use A8 per 128 and ordered FP32 accumulation.
Compare unrotated Q4 against GGUF, compact Had128 Q4 against both,
down promotion against compact and hybrid against down. Apply the same
six development gates against GGUF to every arm. Also report the
proposal's stricter mean KL and top1 direction against this control.
Keep the 4096-token test and full Hessian calibration separate. No
external numeric threshold from a different corpus or qualification
from the development set.

#### X2A initial results and mixed DPAS feasibility

abae27096abf9f129f8419cd6e8a9231452360ed. 15 unit tests passed.
Verified source twice, all 38 inputs, 40 layers and 1332 positions.
GGUF control reproduced exactly. Trunk payload with other tensors
held at their original GGUF formats, then full-network scores.

```
payload unrotated 0 20706578944 4.7278523148822895
payload compact 0 20706578944 4.7278523148822895
payload down 30 21713211904 4.957692887921606
payload hybrid 40 22048756224 5.034306412268045
arm KL KL95 JS top1 top5 nll ppl failed
teacher 0.00000000 0.00000000 0.00000000 1.00000000 1.00000000 2.08380580 8.03499037 control
gguf 0.06590166 0.25230049 0.01448865 0.89939940 0.99699700 2.16524900 8.71677215 control
unrotated 0.08651098 0.33061541 0.01877630 0.88813814 0.99774775 2.18633795 8.90255178 kl,kl95,js,ppl,top1
compact 0.07696855 0.26512177 0.01693352 0.88588589 0.99849850 2.19752373 9.00269280 kl,kl95,js,ppl,top1
down 0.07524369 0.27847070 0.01661546 0.89789790 0.99774775 2.19129755 8.94681452 kl,kl95,js,ppl
hybrid 0.07390936 0.27114707 0.01639915 0.89789790 0.99849850 2.19536710 8.98329824 kl,kl95,js,ppl

window KL unrotated compact down hybrid
0 0.1229551 0.1191272 0.1215690 0.1209441
1 0.1072660 0.0804060 0.0787495 0.0797791
2 0.1079215 0.1254103 0.1096350 0.1125638
3 0.1230877 0.1026240 0.1122178 0.1073019
4 0.0888459 0.0764344 0.0786065 0.0746585
5 0.0401354 0.0398389 0.0417606 0.0373783
6 0.0877882 0.0642332 0.0633897 0.0578631
7 0.0508642 0.0423148 0.0322443 0.0327250
8 0.0113037 0.0099505 0.0084255 0.0092094
9 0.0140182 0.0119213 0.0121693 0.0119165
10 0.1806900 0.1549657 0.1445008 0.1416305
11 0.1032560 0.0963962 0.0996565 0.1009422
```

Had128 lowers mean KL but worsens top1 and PPL. Down promotion helps
all three. Gate promotion lowers mean KL again but increases PPL.
None passes either quality rule. Keep all out of service. Test
calibration and precision allocation before reconsideration.

Independent hardware feasibility question for these and other formats.
Use expert_int8/screen.py REV --x2a. Same toolchain with FP contraction
off. Do not advance these weights. Independently check Had128 and A8
on 32 input rows, AVX2 M1/2/4 and ESIMD M32 on the same pooled up
rows as the previous experiment. Check each integer SB and final
FP32 bits against the oracle. Compare native s4 (4) and u4 plus
signed 2-bit correction (5) to preexpanded signed bytes (6 and 7).
Q5 correction is 16 times (high bit minus one) on unsigned low codes.
Abort on mismatch or driver error. Smoke UR then clean two processes
45677654 twice then 76544567 twice. Require both process means lower
for a win over expanded. Same timing rules, GPU count and exclusions
as the three-decoder screen except 128 hot CPU repeats with A8
rearrangement and group sums. Retire verified temporary files.
No comparison to service speed.

ec068a92f7 stopped before link on missing NAN declaration. No launch. Retired the two verified objects. Include cmath and use group_barrier. Repeat the same plan.

27b82ce5f5, 316096 bytes
`42bdf629106e5b8c14014805475dd8371698e60a9d898c92042bb495cdd4f7da`.
Smoke passed the first s4 by s8 integer check but output 0 was
-0.973865211 vs -0.9738651514. No timing. No new kernel fault.
Verified and retired. Materialize FP32 terms by canonicalizing
negative zero before addition. Keep all gates and repeat.

#### Mixed-width DPAS feasibility result

b012bd3e2478204cba961573f917d057cb63d1a3. Packet 3835904 bytes
`b4903265c464ed764f3b23242b396de0b9f5b980de8e0368def846f292c13f60`.
Executable 320192 bytes
`54f0d8112ee7872e5fb4e2f7f646d8960cd18731f701fc9f3b5ab6bd4b5960d2`.
Compiler warned about the explicit contraction override. Passed UR
smoke and both clean processes, no new kernel fault. Each weight
width matched 65536 activation codes, 512 steps, 262144 integer
block dots and 16384 FP32 outputs on both processors. Temporary
build retired. Individual microseconds in process order.

```
cpu1-4 37.8276 38.646 38.6011 39.951 mean 38.7564
cpu2-4 59.736 58.4143 58.0633 65.7297 mean 60.4858
cpu4-4 102.0881 103.3795 100.4014 106.8983 mean 103.1918
gpu32-4 49.5131 23.5707 24.6879 21.3628 mean 29.7836
cpu1-5 59.7831 53.1414 55.4425 51.9846 mean 55.0879
cpu2-5 67.1061 68.2998 70.8059 75.1666 mean 70.3446
cpu4-5 117.7929 114.2048 124.9261 122.4658 mean 119.8474
gpu32-5 36.0203 35.5354 35.7845 35.4505 mean 35.6977
gpu32-6 51.1111 51.152 53.0133 53.3243 mean 52.1502
gpu32-7 53.6025 53.3016 54.7827 48.1487 mean 52.4589
gpu32-7 56.9833 53.5024 48.191 54.6563 mean 53.3333
gpu32-6 51.4419 51.2483 53.0767 51.9212 mean 51.9220
cpu1-5 52.6707 55.4744 54.4421 51.2594 mean 53.4616
cpu2-5 67.3266 76.1706 70.3442 68.1595 mean 70.5002
cpu4-5 112.5575 135.9632 120.7196 126.2433 mean 123.8709
gpu32-5 42.2737 35.956 42.2177 42.5751 mean 40.7556
cpu1-4 38.8835 48.5264 43.4276 38.6128 mean 42.3626
cpu2-4 58.1984 59.3036 70.1947 61.4891 mean 62.2965
cpu4-4 106.9476 101.9934 108.7704 118.5836 mean 109.0737
gpu32-4 21.5672 21.5676 32.6448 21.64 mean 24.3549
```

B570 at M32 uses 16 distinct copies. Mixed s4 by s8 is 1.75 and
2.13 times as fast as expanded INT8 on the same values. Two-DPAS
Q5 is 1.47 and 1.31 times as fast as its expanded control. The
two-bit correction consumes a quarter byte per weight at runtime
in place of the one-bit disk plane. CPU numbers cover one hot
matrix only and include activation rearrangement and group sums.
They motivate removing horizontal reductions from each block.
These are compute fixtures without rotation time or staging, with
pooled up rows, no native Q4_K_M throughput comparison and no
quality advancement. Keep the experiments isolated from service.

#### X2A full covariance development screen

Address the first screen's KL gap without increasing runtime work.
Compare Had128 compact to hybrid and to preserving the 20 original
higher precision experts (protected). For each latter allocation,
compare unchanged rounding to damped GPTQ, then one reverse coordinate
sweep to GPTQ and unchanged rounding. Keep scales and runtime math
fixed within allocation. Use the same four disjoint calibration
sequences. On each expert with observations use all routed teacher
inputs for that projection, rotated and regularized with 2% of mean
Hessian diagonal (floor 1e-20). Use the complete K by K covariance
implicitly via rank-one inverse updates in sample space. Absent
experts retain the original fit. Independent dense solve test before
the run. This tests the method on sparse calibration data, far less
than the suggested calibration corpus. Same 38 inputs, 12 evaluation
windows, FP32 teacher, GGUF control, six development gates and two
additional directions as the initial screen. Repeat compact and
hybrid as controls. Stop on check failure or at eight hours.

#### Full covariance results

2f5f51485a90ad5b0ea3043eba699d87ca51ea12. All 16 tests passed.
Source verified twice, 38 inputs, 40 layers, 1332 positions. GGUF,
compact and hybrid repeated the initial metrics exactly. The offline
calculation uses x2a.product with ordered accumulation and no SYCL
fixture dependency. The earlier failed FP32 device smoke did not
supply any logits or timing evidence here. Protected is 22304608768
bytes, 5.092724 trunk bpw.

```
arm KL KL95 JS top1 top5 nll ppl failed
teacher 0.00000000 0.00000000 0.00000000 1.00000000 1.00000000 2.08380580 8.03499037 control
gguf 0.06590166 0.25230049 0.01448865 0.89939940 0.99699700 2.16524900 8.71677215 control
compact 0.07696855 0.26512177 0.01693352 0.88588589 0.99849850 2.19752373 9.00269280 kl,kl95,js,ppl,top1
hybrid 0.07390936 0.27114707 0.01639915 0.89789790 0.99849850 2.19536710 8.98329824 kl,kl95,js,ppl
hybrid_gptq 0.07611176 0.27350891 0.01621179 0.89639640 0.99699700 2.19146975 8.94835530 kl,kl95,js,ppl
hybrid_cd 0.07738594 0.27680720 0.01641650 0.89939940 0.99549550 2.19752947 9.00274448 kl,kl95,js,ppl
protected 0.07443148 0.27463546 0.01613169 0.89264264 0.99549550 2.17753755 8.82454948 kl,kl95,js,ppl
protected_gptq 0.07811193 0.29295943 0.01684648 0.89189189 0.99774775 2.18195056 8.86357837 kl,kl95,js,ppl
protected_cd 0.07830561 0.27533437 0.01684770 0.89714715 0.99849850 2.19396096 8.97067530 kl,kl95,js,ppl

window KL compact hybrid hybrid_gptq hybrid_cd protected protected_gptq protected_cd
0 0.1191272 0.1209441 0.1186466 0.1267569 0.1051789 0.1188832 0.1200575
1 0.0804060 0.0797791 0.0684234 0.0708900 0.0883632 0.0930814 0.0912659
2 0.1254103 0.1125638 0.1079104 0.0996593 0.1036087 0.1044516 0.0951329
3 0.1026240 0.1073019 0.1251229 0.1374210 0.0981160 0.1012224 0.1288101
4 0.0764344 0.0746585 0.0876915 0.0796885 0.0701482 0.0722893 0.0698454
5 0.0398389 0.0373783 0.0388565 0.0348244 0.0407710 0.0443798 0.0399716
6 0.0642332 0.0578631 0.0615434 0.0682765 0.0775553 0.0738251 0.0752415
7 0.0423148 0.0327250 0.0432061 0.0343660 0.0382690 0.0453264 0.0442132
8 0.0099505 0.0092094 0.0078678 0.0096562 0.0086937 0.0112830 0.0107181
9 0.0119213 0.0119165 0.0107571 0.0118288 0.0136440 0.0109974 0.0118032
10 0.1549657 0.1416305 0.1525255 0.1564117 0.1707672 0.1473130 0.1411786
11 0.0963962 0.1009422 0.0907898 0.0988519 0.0780625 0.1142906 0.1114294
```

Neither feedback pass passed on either allocation. GPTQ worsened KL
in both cases. Coordinate descent made the hybrid top1 tie GGUF but
missed KL. Retain these as sparse calibration results. The calibration
sample is too small to generalize to larger corpora.

#### Layer allocation evidence

Read metadata only from 11 public repositories, 12 configurations.
The following table gives all 120 routed tensor types per model with
inclusive layer numbers. An unqualified type spans 0–39. Exclude
MTP, vision and Engram. Output, input embedding and the first QSA
indexer key projection are controls outside the expert bank.

```
name gate up down output token_embd indexer_k_L3
UD Q4_K:0-23,Q5_K:24-39 Q4_K:0-23,Q5_K:24-39 Q5_K:0-15,Q6_K:16-39 Q6_K IQ4_NL BF16
GSQ IQ2_XXS:0,IQ1_M:1,IQ2_XXS:2,IQ2_XS:3,IQ2_S:4,IQ3_S:5-7,IQ3_XXS:8-9,IQ3_S:10,IQ3_XXS:11-13,IQ3_S:14-17,IQ3_XXS:18,IQ3_S:19-21,IQ2_S:22,IQ3_S:23-36,IQ3_XXS:37,IQ3_S:38-39 IQ2_XXS:0,IQ1_M:1,IQ2_XXS:2,IQ2_XS:3,IQ2_S:4,IQ3_S:5-7,IQ3_XXS:8-9,IQ3_S:10,IQ3_XXS:11-13,IQ3_S:14-17,IQ3_XXS:18,IQ3_S:19-21,IQ2_S:22,IQ3_S:23-36,IQ3_XXS:37,IQ3_S:38-39 IQ3_S:0-1,IQ2_S:2,IQ3_S:3-14,IQ3_XXS:15,IQ3_S:16-34,IQ3_XXS:35,IQ3_S:36-39 Q6_K BF16 BF16
MIX Q4_K Q4_K Q6_K:0-4,Q4_K:5-6,Q6_K:7,Q4_K:8-9,Q6_K:10,Q4_K:11-12,Q6_K:13,Q4_K:14-15,Q6_K:16,Q4_K:17-18,Q6_K:19,Q4_K:20-21,Q6_K:22,Q4_K:23-24,Q6_K:25,Q4_K:26-27,Q6_K:28,Q4_K:29-30,Q6_K:31,Q4_K:32-33,Q6_K:34-39 Q6_K BF16 BF16
Unbound Q4_K:0-38,Q6_K:39 Q6_K:0-9,Q4_K:10-38,Q8_0:39 Q6_K:0-3,Q4_K:4-6,Q6_K:7,Q4_K:8-30,Q6_K:31,Q4_K:32-34,Q6_K:35,Q4_K:36-38,Q8_0:39 Q8_0 Q8_0 BF16
Balanced Q6_K:0-4,Q5_K:5-34,Q6_K:35-39 Q6_K:0-4,Q5_K:5-34,Q6_K:35-39 Q6_K:0-4,Q5_K:5-34,Q6_K:35-39 Q8_0 Q6_K BF16
Compact IQ4_XS Q4_K Q5_K:0-2,Q4_K:3,Q5_K:4,Q4_K:5-8,Q5_K:9,Q4_K:10-13,Q5_K:14,Q4_K:15-18,Q5_K:19,Q4_K:20-23,Q5_K:24,Q4_K:25-28,Q5_K:29,Q4_K:30-33,Q5_K:34,Q4_K:35-36,Q5_K:37-39 Q8_0 Q6_K BF16
Variable Q4_K Q4_K Q4_K Q8_0 Q8_0 BF16
SG Q4_K:0-14,Q5_K:15-28,Q4_K:29-39 Q4_K Q4_K:0-7,Q5_K:8-15,Q6_K:16-30,Q5_K:31-39 Q8_0 Q5_K BF16
Forge IQ4_XS IQ4_XS Q4_K Q6_K Q8_0 BF16
Openference Q4_K Q4_K Q6_K:0-4,Q4_K:5-6,Q6_K:7,Q4_K:8-9,Q6_K:10,Q4_K:11-12,Q6_K:13,Q4_K:14-15,Q6_K:16,Q4_K:17-18,Q6_K:19,Q4_K:20-21,Q6_K:22,Q4_K:23-24,Q6_K:25,Q4_K:26-27,Q6_K:28,Q4_K:29-30,Q6_K:31,Q4_K:32-33,Q6_K:34-39 Q6_K Q4_K BF16
Q4X IQ3_S:0-14,IQ4_XS:15-39 IQ3_S:0-14,IQ4_XS:15-39 IQ4_XS Q5_K Q5_K BF16
ggml Q4_K Q4_K Q4_K Q8_0 Q8_0 BF16
```

Reproduce with the repository GGUF reader on the first 16 MiB of
each shard (HTTP 206, in memory). Hash the prefix through the
aligned data start, including padding. These are metadata hashes
only, no full weights downloaded. Shard order follows filename.

- [UD](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/3260a77d6f04ad2a5b227b1915b6a1d148140fad/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf) 11006560 `db8a39671d084224d8d1e4228f4d8a6e7854e4ace016ca15304a86b9f7ff20be`, 192 `32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad`
- [GSQ](https://huggingface.co/tanarchy/Qwen4-35B-A3B-Uncensored-GSQ-RCO-GGUF/blob/bad7184ee8bd64398632e0669824f06c1ce0853d/Qwen4-35B-A3B-Uncensored-GSQ-RCO-IQ3_S-00001-of-00002.gguf) 11006752 `548238b8c2f3ada8f4748c4259574ad4afcc35b001d1cea90380a4695186cb1d`
- [MIX](https://huggingface.co/qnixsynapse/Qwen4-35B-A3B-GGUF-MIX/blob/5cdde00fce8ad30ddc1282c333e6bf46f9072618/base_Q4_K_M.gguf) 11006496 `eea864b38780635ce1fd03c16fe5a47e0ee166d04a57d7b2e2d975f90836f188`
- [Unbound](https://huggingface.co/nokeepai/Qwen4-35B-A3B-Unbound-GGUF/blob/5602bf05badf05ff423cefbda65ce652deeab713/Q4_K_M/Qwen4-35B-A3B-Unbound-Q4_K_M-00001-of-00002.gguf) 11006592 `88df663c8d07446bcac8e4c5f2e549e033570447640f39769221de7efaab097e`, 192 `f2514277fe44a1788a3ece21a3466077ddca0bc1d49998c7069e8ca004c201c9`
- [Balanced](https://huggingface.co/alphaZimuth/Qwen4-35B-A3B-Uncensored-APEX-GGUF/blob/964f64cae90bae020145f32bed86bf709e8ea8b5/Qwen4-35B-A3B-Uncensored-APEX-I-Balanced.gguf) 11005216 `a64b4751852678b36ed7dbef72bf694fb5615dd55bbc88a6d65c07230c037019`
- [Compact](https://huggingface.co/alphaZimuth/Qwen4-35B-A3B-Uncensored-APEX-GGUF/blob/964f64cae90bae020145f32bed86bf709e8ea8b5/Qwen4-35B-A3B-Uncensored-APEX-I-Compact.gguf) 11005216 `12ced3de48f16757dee6c97279fb75ecb7bd5be41f3f7438e5ce573b3d117421`
- [Variable](https://huggingface.co/ShoggothAnalytics/Qwen4-35B-A3B-variable-GGUF/blob/814bb697ede4b6a3e28d9c6780bf4c88b86b9e21/Qwen4-35B-A3B-backbone-Q8skel-Q4experts.gguf) 11006464 `c941f63b72cbcb8aa0582879c71caab037fba7ccec1676af317c2f575c13cad5`
- [SG](https://huggingface.co/dymoo/Qwen4-35B-A3B-GGUF/blob/776ce052840e50db6805fa48881d498d51793936/Qwen4-35B-A3B-SG-Q4_K.gguf) 11006528 `104cad243279c2235c01e59c18d8d3bb892cfc6fa65e09c43452b13191c95dd1`
- [Forge](https://huggingface.co/Tensward/Qwen4-35B-A3B-Forge-GGUF/blob/7784a57779eb93eca0da2d05dd815b8621954e9e/Forge-Balanced-4.33bpw/Qwen4-35B-A3B-Forge-FullGPU-4.33bpw-00001-of-00002.gguf) 11006528 `fe3da04a866287142a7bdfa088f2f8993d59149eddd7748b35adf83fa76f4452`, 192 `32f2c96b5a92756a497112459f901baf16d8f3d27729c412b6cbd9b8dfd114ad`
- [Openference](https://huggingface.co/OpenferenceLabs/Qwen4-35B-A3B-GGUF/blob/e197df45894e3c6a0f6bdb76647ea2afbbec8f44/Qwen4-35B-A3B-Q4_K_M.gguf) 11004704 `1a3718473a418167b117ef3e5aafe1589698104bb7db235d0d0210e40beab4da`
- [Q4X](https://huggingface.co/matheusbgodoi/Qwen4-35B-A3B-Q4X-GGUF/blob/839234ab6e7608222c07c3d0ee86f0b2ca2f21ca/Qwen4-35B-A3B-Q4X-r4.gguf) 11006752 `eba47058e637f1f13810549c0660c20caeb911fa0b555967b099d5dd6aa0c8fd`
- [ggml](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/blob/3491e7cd686ae33d406931faf76db98fc6cb9c06/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf) 10948032 `3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c`, 8768 `8997b125ab7eebbbb664f99274176314c90dca06279f2e851c4c6a39edb38eb4`, 48032 `728d32bd36b902bee3faf72e39c0a6eedaa6566372dd6336dde6015ed840395b`

Compare designs, not votes. MIX and Openference repeat the same
expert allocation. The GSQ file is a different derivative and
bit budget. SG and the [sensitivity study](https://huggingface.co/dymoo/Qwen4-35B-A3B-Sensitivity/blob/88cc6471e7d510e4182a13cf70eb209646bc1f36/README.md)
are one family. Its simultaneous band tests motivate middle
protection even though isolated probes can favor early layers.
[Strata's card](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/blob/7075570aadec5c33168c9295521d032bc2b83c48/README.md)
describes endpoints and frequent experts with QAT. This is card
evidence, not a decoded strata manifest. Unbound's early up
precision, UD's later layers, APEX endpoints, SG middle and
the uniformly thin Variable backbone suggest competing hypotheses.
The tensor choices establish neither sensitivity nor speed in this
engine. Test independently using one source and equal trunk bytes.

#### Batch invariance diagnostic

Following [Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/),
compare a fixed row in different request groupings. Repeat the
mixed-width feasibility plan with the same packet, controller and
timing gates. Add smoke checks of original and permuted rows at
GPU DPAS repeat 1, 2, 4 and 8, in descending batches with raw
dots and ascending batches with only FP32 outputs. Compare M32
and CPU 1, 2 and 4 to the original oracle after remapping. Preserve
ordered 128-element reductions. The split test changes actual
launch geometry and DPAS width, keeping the physical input tile.
No engine-wide invariance claim. Stop on any discrepancy.

#### Batch invariance result

c42f16f413c2f6976ee1970914f135afb904607d, same packet, executable
573000 bytes `348788bf4b287da714d0f34e61892d49e3e8567fe8a7e599e807c5cffb9f5a2c`.
UR smoke passed original and permuted samples at all planned widths
for both formats including trace and clean FP32 outputs. Both timing
workers passed verification, no new kernel fault observed, retired
temporary build. Microseconds, forward then reverse.

```
cpu1-4 37.4762 41.8737 42.5096 39.5497 mean 40.3523
cpu2-4 59.9826 58.6075 58.7497 59.3953 mean 59.1838
cpu4-4 102.6627 103.8319 105.8512 103.3749 mean 103.9302
gpu32-4 56.6673 33.1006 33.1429 47.6721 mean 42.6457
cpu1-5 52.7562 52.1565 55.6168 57.424 mean 54.4884
cpu2-5 68.0698 77.522 69.721 70.5563 mean 71.4673
cpu4-5 122.7037 118.1272 124.1126 118.209 mean 120.7881
gpu32-5 59.7531 55.6241 64.4338 68.5656 mean 62.0941
gpu32-6 58.0151 66.6144 76.4033 92.4845 mean 73.3793
gpu32-7 48.3647 66.0934 78.8595 48.2676 mean 60.3963
gpu32-7 108.2278 65.5659 69.6362 57.7303 mean 75.2901
gpu32-6 99.9318 46.4794 68.3595 68.3281 mean 70.7747
cpu1-5 57.5222 54.2194 52.0475 52.878 mean 54.1668
cpu2-5 70.8029 69.9908 69.7874 69.5499 mean 70.0327
cpu4-5 113.8969 116.7523 115.3709 115.6526 mean 115.4182
gpu32-5 36.3702 36.5353 56.0036 36.4678 mean 41.3442
cpu1-4 38.155 37.3854 42.3971 38.6909 mean 39.1571
cpu2-4 59.8555 58.9694 64.7817 59.4543 mean 60.7652
cpu4-4 102.6417 103.6632 110.0421 106.0676 mean 105.6036
gpu32-4 21.6101 34.9425 33.4178 33.9321 mean 30.9756
```

Q4 still wins both orders. Q5 loses forward and wins reverse.
The previous Q5 speed advantage over expanded bytes does not repeat.
Results apply only to this up projection. Dynamic placement remains
unqualified until fused job, scheduling and handoff checks pass.

#### Fixed-budget placement plan

Repeat the initial whole-network X2A development plan using Had128,
original scale search and no feedback. Reproduce GGUF, compact and
hybrid. Use exactly 40 Q5 planes per mixed arm (5.034306 trunk bpw).
Compare promoting only down, up or gate for all layers. With down
10–39 promoted, vary the remaining ten up layers across 0–9 (early),
30–39 (late), 20–29 (middle) and 0–4 plus 35–39 (edges). Use the
same down prerequisite and vary gate 0–9 (first), 30–39 (last)
and 20–29 (hybrid). Compare like band pairs to separate projection
and position. Compare all arms with compact and GGUF, applying all
six gates and checking the additional KL and top1 directions.
Use the same controller, hashes, 12 windows, 16 unit tests and
8-hour stop. Interpret these as whole-model distribution results
under a fixed byte budget. They cannot establish layer causality
outside the tested combination or service performance.

#### Fixed-budget results

781fbf05ec022f8b2c5e38f441fa20161d279560, 16 tests passed.
Verified source twice, 38 inputs, 40 layers and all 1332 positions.
Compact, hybrid and GGUF repeated exactly. Each mixed arm uses
22048756224 trunk bytes excluding Engram.

```
arm KL KL95 JS top1 top5 nll ppl failed
teacher 0.00000000 0.00000000 0.00000000 1.00000000 1.00000000 2.08380580 8.03499037 control
gguf 0.06590166 0.25230049 0.01448865 0.89939940 0.99699700 2.16524900 8.71677215 control
compact 0.07696855 0.26512177 0.01693352 0.88588589 0.99849850 2.19752373 9.00269280 kl,kl95,js,ppl,top1
hybrid 0.07390936 0.27114707 0.01639915 0.89789790 0.99849850 2.19536710 8.98329824 kl,kl95,js,ppl
down 0.06871185 0.25059019 0.01522451 0.89414414 0.99699700 2.19744148 9.00195230 js,ppl
early 0.07363546 0.26781858 0.01605726 0.89414414 0.99774775 2.18048207 8.85057180 kl,kl95,js,ppl
late 0.07385983 0.28175167 0.01624014 0.89264264 0.99699700 2.18891420 8.92551657 kl,kl95,js,ppl
middle 0.07495663 0.27391702 0.01656081 0.90015015 0.99849850 2.18592231 8.89885224 kl,kl95,js,ppl
edges 0.07464194 0.26599817 0.01599752 0.89414414 0.99699700 2.20139665 9.03762707 kl,kl95,js,ppl
last 0.07488259 0.27241879 0.01655204 0.90090090 0.99774775 2.19509360 8.98084163 kl,kl95,js,ppl
first 0.07320968 0.29898645 0.01629115 0.89414414 0.99849850 2.19129225 8.94676710 kl,kl95,js,ppl
up 0.07204343 0.27159684 0.01584526 0.89264264 1.00000000 2.17939323 8.84094024 kl,kl95,js,ppl
gate 0.07511873 0.27564404 0.01652678 0.89564565 0.99624625 2.17714126 8.82105312 kl,kl95,js,ppl

window KL compact hybrid down early late middle edges last first up gate
0 0.1191272 0.1209441 0.1232186 0.1133835 0.1250035 0.1275116 0.1382399 0.1311513 0.1201722 0.1191855 0.1180454
1 0.0804060 0.0797791 0.0827494 0.0714116 0.0716037 0.0794262 0.0671362 0.0758404 0.0820646 0.0778411 0.0912164
2 0.1254103 0.1125638 0.1053005 0.0960493 0.1075977 0.1140936 0.0919506 0.1116202 0.1021751 0.1078777 0.0988696
3 0.1026240 0.1073019 0.0855621 0.1154754 0.1041828 0.1095724 0.1361519 0.1100546 0.1066817 0.1066663 0.1209458
4 0.0764344 0.0746585 0.0652050 0.0760260 0.0797691 0.0786784 0.0614132 0.0770445 0.0843365 0.0635019 0.0826142
5 0.0398389 0.0373783 0.0331168 0.0388273 0.0413623 0.0373551 0.0389441 0.0402759 0.0387578 0.0370342 0.0397653
6 0.0642332 0.0578631 0.0656078 0.0758116 0.0594034 0.0617553 0.0712255 0.0626022 0.0682727 0.0663095 0.0670878
7 0.0423148 0.0327250 0.0337880 0.0385721 0.0324029 0.0326230 0.0407225 0.0318612 0.0399043 0.0383049 0.0390181
8 0.0099505 0.0092094 0.0092658 0.0075704 0.0085760 0.0096001 0.0082696 0.0085256 0.0077680 0.0106052 0.0106192
9 0.0119213 0.0119165 0.0136435 0.0121080 0.0127481 0.0118889 0.0150067 0.0116092 0.0128264 0.0154262 0.0129285
10 0.1549657 0.1416305 0.1023519 0.1540547 0.1462311 0.1383426 0.1419905 0.1413766 0.1211245 0.1413781 0.1329884
11 0.0963962 0.1009422 0.1047329 0.0843357 0.0974372 0.0986325 0.0846527 0.0966294 0.0944323 0.0803907 0.0873263
```

All-down minimizes mean KL, KL95 and JS among the ten mixed
allocations. It misses JS and PPL. For single projections mean KL
orders down, up, gate, but gate has the lowest PPL. Moving the
remaining promotions to early layers gives better mean KL than
middle and late for both gate and up. Top1 favors late gate.
No mixed arm passes all gates or the two strict directions together.
Do not infer a universal ranking. Preserve the passing integer
alternatives as development candidates.

#### Native small expert prefill comparison

Revisit the resident G8 comparison with tightly packed M rows, same
build, model, toolchain, observer and guards as e6f77777e9. Recover
the measured direct kernel gain without changing the arithmetic.
Use mode 0 native, 4 diagnostic direct, 5 SG32 vector FP16 expansion
with two slots, 6 one slot per expert, 7 one expansion submission for
the bank, 8 all gate/up then all activations then all down, 9 grouped
activation. Require expansion bits identical before timing. At M1–7
require exact FP32 and half bits at all three stages except mode 4
retains the original relative bounds. Stop at any mismatch or fault.
Two-expert smoke then two independent 16-expert workers. At M1,4,7
use 0456789 then mirror, twice and rotate by seven for the second
worker. Time 32 sweeps per batch, 1 ms floor, clock guard as before.
Require a lower mean in both orders against 0 and compare each change
to its immediate prerequisite (5 against 0). No change to decode.
This measures the component with UR checks, not clean service speed.

#### Native small expert results

8ca9d22a2b22b33e3faf7fbd1b0e12dda2ade096, 59613440 bytes
`b3848cb37f5002620cd1d0dcd49aaa68e9dba70f4c156055209f2167d40d7ae8`.
All three processes passed the guards, driver checks and planned
numerics, with 315 error records and 168 timed batches. Verified
and retired the temporary build. UR validation enabled throughout.
Microseconds per expert.

```
process M-mode samples mean
0 1-0 96.1821 80.4207 92.8764 111.1043 95.1459
0 1-4 59.3336 78.9826 57.6559 93.0097 72.2455
0 1-5 96.2095 110.9119 92.457 124.7405 106.0797
0 1-6 122.8382 98.7224 101.131 112.9641 108.9139
0 1-7 102.509 105.9461 111.0027 107.7912 106.8123
0 1-8 110.0022 104.3555 100.019 116.6028 107.7449
0 1-9 89.6137 86.1741 96.7184 97.8063 92.5781
0 4-0 108.0064 85.1793 78.2599 117.7706 97.3041
0 4-4 86.6598 64.4743 65.7513 125.1091 85.4986
0 4-5 216.1058 116.3531 120.6874 157.4761 152.6556
0 4-6 290.7719 177.2518 132.4957 162.791 190.8276
0 4-7 200.3732 178.2104 100.9544 137.2284 154.1916
0 4-8 253.5763 178.2341 77.8868 121.3868 157.7710
0 4-9 210.029 193.4443 76.7632 87.7455 141.9955
0 7-0 67.948 134.0344 111.215 92.3861 101.3959
0 7-4 106.3334 83.055 166.0269 106.2817 115.4243
0 7-5 77.0594 96.5289 125.1347 89.8157 97.1347
0 7-6 83.2094 91.2518 139.8989 102.7627 104.2807
0 7-7 81.8669 88.3434 170.6699 90.0576 107.7345
0 7-8 85.6045 88.4372 117.3561 90.6142 95.5030
0 7-9 82.2645 74.9379 79.5795 82.5472 79.8323
1 1-0 87.9333 75.7339 91.9955 83.4286 84.7728
1 1-4 50.1772 65.9987 38.9244 48.4398 50.8850
1 1-5 95.4892 94.9069 71.4042 61.0482 80.7121
1 1-6 98.3036 118.8404 85.5958 67.6144 92.5885
1 1-7 89.9279 229.7525 81.6539 80.4835 120.4544
1 1-8 88.5722 143.4616 79.1985 75.6478 96.7200
1 1-9 127.0909 72.3866 72.5987 71.7277 85.9510
1 4-0 65.2204 66.4979 126.9158 114.1846 93.2047
1 4-4 64.7682 62.3357 107.7626 74.2357 77.2755
1 4-5 76.8503 64.6671 118.8586 120.402 95.1945
1 4-6 68.5191 68.1469 97.3475 166.87 100.2209
1 4-7 76.9615 82.1685 92.4894 122.7664 93.5965
1 4-8 80.7233 75.1748 75.8861 76.3025 77.0217
1 4-9 72.4228 71.0016 71.0583 71.0187 71.3753
1 7-0 90.8477 72.8607 86.6862 89.0764 84.8678
1 7-4 87.833 92.729 88.3499 87.8644 89.1941
1 7-5 76.4468 64.4184 106.5446 80.0914 81.8753
1 7-6 84.8654 72.8714 117.7262 90.9251 91.5970
1 7-7 76.7306 81.1124 95.7701 78.1048 82.9295
1 7-8 75.7894 75.8486 75.8157 76.7607 76.0536
1 7-9 71.0744 71.8027 71.7494 71.8263 71.6132
```

Mode 4 wins at M1 and M4 only, with different arithmetic. Hold
it out of placement parity. At M7 mode 5 beats 0, mode 6 loses
to 5 and mode 7 splits against 6. Mode 8 beats 7 and 0 at M7
only in both orders. Mode 9 beats 8 for every tested M in both
orders but only beats 0 in both at M7 (21.3% and 15.6% less time).
M1 and M4 against 0 split. No general adoption. Mode 9 also needs
sixteen expanded expert slots instead of two. Isolate grouped
activation with native expansion before crediting the extra
workspace. Preserve ordinary and unified fallbacks and G8 for
its independent handoff check. No throughput qualification.

#### Unbound DFlash2 candidate count, host screen

G8 already trims verification after scoring seven rows at confidence
0.6. Paying for rows later discarded could limit low-acceptance TG.
The GPU time saved is unknown. Repeated set_max_drafts would discard
graphs. As background, [InferZero's draft guard](https://github.com/rizagp/inferzero/blob/d5b10579f287f3871684b4245da37d5c228a28a3/src/draft_guard.h)
(Apache-2.0) measures commitment cost including plain probes.
No source imported or adapted. Independent trial on the local
Niko-based G8 patch stack. No change to production or prefill.

Prepare both graph banks, retaining all tap sizes. Arm 0 is the
original route. Arm 1 always scores seven. Arms 2/3 cap verification
at three proposals plus anchor, fixed/adaptive respectively. Arms
4/5 also narrow the selector and head on short rounds. Keep the
draft body intact. Compare 1 vs 0 for setup, 2 vs 1 and 3 vs 1 for
verification, 4 vs 2 and 5 vs 3 for head work and 5 vs 1 overall.
Require matched placement, account for different accepted prefixes,
and check draft prefix equality before timing. Keep strong and weak
workloads separate. No change of defaults on host evidence.

First run only /usr/bin/python3 -IB bench/sycl/q4_auto/check.py
with the full committed HEAD. Require G8 patch applicability,
invalid observation rejection, high yield protection, low yield
switch, periodic recovery and aggregate cost weighting. Stop on
first failure. Remove the verified temporary host executable after
checks. Defer SYCL build and model timings until a trial slot opens.

#### Native expansion and grouped activation screen

Use the same resident L19 G8 fixture, guards, pinned toolchain,
timing, mirrored orders and temporary build retention as 8ca9d22a2b.
Small expert launches were sensitive to grouping at M7. Check
whether shorter groups can avoid paying for 16 expanded slots
(6 MiB per expert). All slots remain allocated for the comparison,
so no claim of actual model admission. Measure 0,10,11,12,13,14,
15,16,17,8,9,4 then reverse, twice, reverse initial order in the
second worker. Modes 10/12/14/16 use native expansion then gate/up,
activation and down in groups of 2/4/8/16. Each adjacent odd mode
groups activation. Compare 10 to 0 for scheduling, each odd to
preceding even, adjacent group sizes holding activation fixed,
8/9 to 16/17 for bank expansion, all against native 0. Retain 4
only as the different-arithmetic speed reference. Require exact
bits except 4 under previous bounds, no guard or device failures,
lower mean in both orders per M for each claimed gain. Use two
experts for smoke, clamping group size. Require 84 smoke errors
(all checks printed), 228 checks and 144 times per full worker.
No service promotion. Stop on first failed guard.

#### Direct Level Zero prefill launch screen

Mode 9 beat 8 for all three small expert shapes when grouping
activations. Probe the recoverable submission cost with an independent
bounded SwiGLU using the same interleaved shape, based on Niko
3c18849d1e G8 prefill swiglu_il_kernel and the
[command list API](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/api/apis/command_list.html).
Use one OpenCL C module for both paths. Compare a SYCL interop
kernel (A) with direct argument binding and immediate in-order
Level Zero compute launches (B), no copy queue or driver setting
change. Same context and allocations. Drain before crossing owners.
This tests dispatch only. A wrapped SYCL kernel need not represent
compiled production SYCL. No model adoption from this result.

Run /usr/bin/python3 -IB bench/sycl/q4_l0/run.py with committed HEAD.
First require device and validation smoke, five separate device
timestamp pairs per M, exact FP16 output equality, intact tails and
absolute error below 0.003 for bounded inputs. Then two independent
clean processes ABBA twice and BAAB twice per M=1,4,7. Each batch
128 repeats over 16 experts. Require at least 1 ms per batch,
1000 clock reads below 1 ms, and lower mean wall per launch
in both processes per shape before advancing. Report submission
and completion wait separately. Stop on any fault, timeout, mismatch
or diagnostics. Temporary build and generated module consumed
immediately and retired after verification.

463c3d0fe3 host width guard stopped before compilation. Its scan
ran beyond record_block into other methods in search of an indented
return. Bound the scan to the local catch with the original seven
head sites required. Repeat the unchanged applicability and host plan.

#### Direct prefill submission result

Width host test 38356ae48ed23540f326b2f106e435ea62824185 passed
including G8 patch check. Patch SHA-256
45b37f4ad4f04e37618c571ae82bea229eab6f0fbff5b6075753b9bee2d0ed7f,
host 16128 e9e463626eda42a7d9769f3421c12b10c7ca8e41bf998a466d4c08a5da836803.
Temporary host executable retired. No GPU width measurement yet.

Level Zero 463c3d0fe330a94d920c6b82bc0320e6b93fe9c7. All three
processes passed guards, output and driver checks. Build retired.
The following are SYCL/direct device ns pairs for smoke, then
clean batch microseconds per launch (M, direct flag, host submit,
remaining wait and wall). Independent process order 0 then 1.

```text
build [('q4_submit', 145744, 'ffddd305359f908a036d47bb731b6d176897f1e8213926869784d8b26bd39b24'), ('activation.bc', 4644, '464ac16033a8f9e5afaea72367b0a948c648a0c127d4481ab89ab7c6d1be8a90'), ('activation.spv', 1612, 'b5d8d049af1d11191d8144346e7e560e3e7ff91ed12a37564a26f9c2954eb041')]
Intel(R) Arc(TM) B570 Graphics order -1
device_ns 1 3125.0 3125.0
device_ns 1 3125.0 3125.0
device_ns 1 3125.0 3125.0
device_ns 1 3125.0 3125.0
device_ns 1 3125.0 4062.5
device_ns 4 4167.0 4062.5
device_ns 4 4063.0 4062.5
device_ns 4 4166.0 4166.7
device_ns 4 4166.0 4166.7
device_ns 4 4063.0 4062.5
device_ns 7 4167.0 4166.7
device_ns 7 4271.0 4166.7
device_ns 7 4167.0 4166.7
device_ns 7 4167.0 4166.7
device_ns 7 4271.0 4166.7
Intel(R) Arc(TM) B570 Graphics order 0
time 1 0 13.71047 8.18894 21.89941
time 1 1 11.15626 7.85006 19.00632
time 1 1 12.41420 10.70598 23.12019
time 1 0 11.87357 10.04827 21.92184
time 1 0 11.63030 7.23650 18.86679
time 1 1 9.66670 11.78784 21.45454
time 1 1 9.31870 9.01224 18.33094
time 1 0 13.58720 4.73800 18.32520
time 4 0 9.95244 10.11892 20.07137
time 4 1 16.23308 15.03293 31.26602
time 4 1 16.12933 10.43666 26.56599
time 4 0 21.69624 9.40211 31.09835
time 4 0 22.19211 9.10489 31.29700
time 4 1 16.00369 15.39114 31.39483
time 4 1 16.43163 10.22037 26.65200
time 4 0 22.75935 8.54843 31.30778
time 7 0 22.29095 8.75185 31.04280
time 7 1 21.13972 1.86773 23.00745
time 7 1 12.79644 8.48942 21.28586
time 7 0 15.68957 2.54224 18.23181
time 7 0 15.41948 2.87690 18.29637
time 7 1 14.79457 14.15586 28.95043
time 7 1 10.05707 8.83926 18.89633
time 7 0 13.55013 7.52205 21.07218
Intel(R) Arc(TM) B570 Graphics order 1
time 1 1 21.50033 1.55399 23.05432
time 1 0 15.88011 2.56522 18.44533
time 1 0 18.83416 7.02889 25.86305
time 1 1 14.77908 15.48368 30.26275
time 1 1 15.82599 15.55804 31.38403
time 1 0 20.93557 10.72468 31.66025
time 1 0 19.16967 7.58919 26.75886
time 1 1 16.99743 14.42557 31.42300
time 4 1 16.04763 15.31451 31.36214
time 4 0 22.46557 9.13983 31.60540
time 4 0 21.90166 3.44881 25.35047
time 4 1 13.20168 7.87346 21.07513
time 4 1 19.24615 4.31347 23.55962
time 4 0 35.71388 0.03357 35.74746
time 4 0 26.10557 6.24898 32.35455
time 4 1 15.56106 14.86538 30.42644
time 7 1 24.23903 6.00091 30.23994
time 7 0 30.15552 3.00026 33.15578
time 7 0 28.01442 3.37882 31.39324
time 7 1 18.43005 4.64218 23.07223
time 7 1 16.84540 1.42446 18.26986
time 7 0 29.58168 0.31720 29.89888
time 7 0 27.26700 0.02524 27.29223
time 7 1 14.75633 6.55945 21.31578
```

Mean SYCL/direct wall per M in order 0 was 20.253/20.478,
28.444/28.970 and 22.161/23.035 us. Order 1 gave 25.682/29.031,
31.265/26.606 and 30.435/23.225. Host submission fell for all six
but the rest of the wait grew. No shape wins twice. Separate
timestamps do not establish the cause of the extra wait. Reject
simple substitution. Test fewer submissions with recorded lists.

#### Level Zero regular command list follow-up

New synchronization unit, no cross-run comparisons. Retain the
same module, validation, timer and bounds gates. Drain every
16-expert group for each arm to protect replay, 128 groups per
batch. A SYCL, B immediate, C regular in-order list reset,
recorded and closed per group, D replay of a prerecorded group
with stable addresses. Keep only one queue active at a time.
Check two different inputs after recording, full-bit parity and
unchanged tails for each. Report initial record time separately.
Order ABCDDCBA twice and mirror in another process. Compare B/A,
C/B, D/C, C/A and D/A per M on wall with both orders required.
D is eligible only for fixed topology and addresses. No inference
adoption, no driver direct submission. Same failure and retirement
rules as the first screen.

#### G8 native grouped expansion and Level Zero follow-up results

38356ae48ed23540f326b2f106e435ea62824185, q4_small 59617504 bytes
68c92edde7e02a882cac80bfc1c59d9508c6931d050201b3e9b5e0612a4b32e8.
540 checks and 288 batches. All guards and driver checks passed.
Exact results except diagnostic 4 within its bounds. Build retired.
Order M mode, four us/expert samples and mean.

```text
0 1 0 164.1238 118.4591 78.3567 102.6969 115.9091
0 1 4 56.8532 45.0781 126.0284 90.8063 79.6915
0 1 8 101.9756 122.771 145.9413 138.1463 127.2086
0 1 9 87.219 96.8656 127.7771 110.2158 105.5194
0 1 10 131.089 102.6612 81.9243 82.954 99.6571
0 1 11 99.8927 85.3296 92.8169 78.287 89.0816
0 1 12 153.5198 112.7896 113.4834 105.5336 121.3316
0 1 13 147.7597 114.412 91.8104 82.3703 109.0881
0 1 14 130.8555 199.1584 151.3799 103.7337 146.2819
0 1 15 122.1753 146.7159 113.679 98.1478 120.1795
0 1 16 127.9019 139.5176 136.9822 169.8525 143.5635
0 1 17 133.0631 135.1775 144.0654 155.1194 141.8563
0 4 0 100.2301 79.4575 107.947 76.5807 91.0538
0 4 4 81.9335 73.6418 94.2236 86.0615 83.9651
0 4 8 85.7167 92.2446 86.1416 100.4988 91.1504
0 4 9 80.4765 85.1385 81.0949 80.296 81.7515
0 4 10 94.2047 88.6947 112.5356 86.9313 95.5916
0 4 11 95.0876 147.2439 156.1569 97.9268 124.1038
0 4 12 150.015 125.5102 199.1635 128.2076 150.7241
0 4 13 122.3293 111.2172 183.929 98.8054 129.0702
0 4 14 103.6571 126.3778 221.0536 106.2655 139.3385
0 4 15 98.6107 115.2452 187.9582 98.1069 124.9802
0 4 16 147.1618 138.076 106.0223 106.3973 124.4143
0 4 17 123.0905 98.4911 104.9013 97.6778 106.0402
0 7 0 85.2221 146.829 124.4973 74.958 107.8766
0 7 4 107.6051 114.1338 105.1656 108.7635 108.917
0 7 8 96.2009 88.1559 87.2024 102.5703 93.5324
0 7 9 87.3521 80.1263 87.4013 80.3035 83.7958
0 7 10 99.1501 105.7498 102.588 77.4657 96.2384
0 7 11 94.1957 108.5234 76.1691 120.3581 99.8116
0 7 12 139.1422 154.4238 101.827 128.5869 130.995
0 7 13 119.6447 126.8316 98.8093 98.8939 111.0449
0 7 14 135.1649 184.4719 112.5393 102.4927 133.6672
0 7 15 109.6257 87.4824 98.7469 98.2285 98.5209
0 7 16 138.5581 100.7594 107.3192 126.4895 118.2816
0 7 17 120.4379 92.8424 96.7211 122.8556 108.2142
1 1 0 65.533 69.3106 110.9043 101.1597 86.7269
1 1 4 71.8671 59.9352 61.2457 72.1224 66.2926
1 1 8 88.3618 148.3884 75.9161 150.8168 115.8708
1 1 9 75.4483 116.3025 72.013 126.7491 97.6282
1 1 10 66.5466 66.4981 91.2437 104.7618 82.2625
1 1 11 62.3598 58.4687 55.6393 80.8584 64.3315
1 1 12 82.1371 93.0973 81.5888 114.0296 92.7132
1 1 13 95.0854 91.0478 79.1312 104.9322 92.5491
1 1 14 110.2413 158.2698 94.2902 111.3171 118.5296
1 1 15 79.1116 177.1115 79.1076 116.5281 112.9647
1 1 16 86.9829 225.0815 92.3777 201.9673 151.6024
1 1 17 83.5015 146.1294 78.0867 196.4691 126.0467
1 4 0 117.3218 102.601 72.4332 68.3002 90.1641
1 4 4 66.8801 66.4674 63.988 62.2309 64.8916
1 4 8 96.2379 75.7693 75.6257 76.8872 81.13
1 4 9 88.4648 71.148 72.3995 71.4521 75.8661
1 4 10 165.0069 117.973 63.8101 82.0131 107.2008
1 4 11 128.8996 101.2922 59.8482 73.5456 90.8964
1 4 12 123.1755 113.2557 103.3583 106.5395 111.5822
1 4 13 285.5108 80.8709 98.4069 80.9651 136.4384
1 4 14 121.867 87.7187 82.8932 83.6986 94.0444
1 4 15 92.3732 79.8212 79.7852 80.8451 83.2062
1 4 16 128.4366 87.8013 92.5847 125.5188 108.5853
1 4 17 101.7226 99.4189 84.0511 79.1331 91.0814
1 7 0 102.7258 121.8118 88.1643 102.7425 103.8611
1 7 4 87.9013 91.6295 87.1333 107.4729 93.5343
1 7 8 76.2301 77.4428 76.0689 92.5362 80.5695
1 7 9 73.9371 71.6854 72.5702 86.773 76.2414
1 7 10 176.6026 86.0233 84.6045 114.7781 115.5021
1 7 11 73.7392 102.4979 76.0545 67.8407 80.0331
1 7 12 101.3641 158.2788 114.1995 107.2882 120.2827
1 7 13 92.9561 151.561 110.9244 117.1085 118.1375
1 7 14 84.0995 143.3949 126.2184 135.1728 122.2214
1 7 15 84.4178 100.8677 106.2161 96.0827 96.8961
1 7 16 88.6947 88.4533 150.8949 107.5082 108.8878
1 7 17 79.0936 99.6267 85.7426 98.5583 90.7553
```

At M1, two native slots (11) beat 0 and 10 in both orders, cutting
time vs 0 by 23.1% and 25.8%. At M4 and M7 mode 9 beats 0 and 8
both times, but not at M1 vs 0. 9 beats 17 on all shapes. Native
grouping alone misses the M4 gate. Keep 11 at M1 and 9 at M4/7 for
follow-up. The fixture does not measure the cost of extra residency.

c4e5139199d5f7bea28333dd5bf493151758651e q4_l0. Guarded smoke and
two independent orders passed. Temporary build retired. Record times
in smoke then clean process order, GPU ns for profiled smoke only.
Table order M arm, four submit/wait/wall triplets then their means,
us per activation. Arm 0/1/2/3 = A/B/C/D.

```text
build [('q4_submit', 154272, '62a8fc907f3c404a86d1045acc33ce17f55515e65560b1d49d85cd28d4b296ca'), ('activation.bc', 4644, '464ac16033a8f9e5afaea72367b0a948c648a0c127d4481ab89ab7c6d1be8a90'), ('activation.spv', 1612, 'b5d8d049af1d11191d8144346e7e560e3e7ff91ed12a37564a26f9c2954eb041')]
record_us 1 27.4820
device_ns 1 3021.0 3020.8
device_ns 1 2917.0 3020.8
device_ns 1 2916.0 3020.8
device_ns 1 3021.0 3020.8
device_ns 1 3020.0 3020.8
record_us 4 28.9240
device_ns 4 2917.0 2916.7
device_ns 4 2917.0 2916.7
device_ns 4 2916.0 3020.8
device_ns 4 2917.0 2916.7
device_ns 4 2916.0 2916.7
record_us 7 174.1780
device_ns 7 3542.0 3541.7
device_ns 7 3541.0 3541.7
device_ns 7 3646.0 3541.7
device_ns 7 3542.0 3541.7
device_ns 7 3542.0 3541.7
record_us 1 32.1300
record_us 4 15.0880
record_us 7 13.8960
record_us 1 29.0240
record_us 4 41.4280
record_us 7 19.7070
0 1 0 16.6453/13.85387/30.50051 22.46138/28.26338/50.72642 15.62536/27.65243/43.27915 16.00011/11.3682/27.36963 17.683 20.2845 37.9689
0 1 1 12.23979/34.22453/46.46572 13.68185/28.07395/41.75731 11.8598/19.87349/31.73463 11.08531/14.10301/25.18968 12.2167 24.0687 36.2868
0 1 2 5.08313/11.01848/16.10933 5.43979/10.64967/16.12422 2.97243/7.01232/9.99886 4.42606/7.27292/11.70053 4.4804 8.9883 13.4832
0 1 3 1.89922/9.56336/11.80574 3.18503/9.682/13.03433 1.18043/7.5285/8.73584 0.97736/7.2923/8.27118 1.8105 8.5165 10.4618
0 4 0 12.78753/17.86118/30.65014 10.83111/16.5328/27.36522 12.0617/12.90711/24.97022 11.49336/17.10523/28.59999 11.7934 16.1016 27.8964
0 4 1 7.78235/18.57795/26.36169 8.40511/18.36635/26.77301 9.51157/16.52596/26.03896 8.58725/12.03154/20.62013 8.5716 16.3755 24.9484
0 4 2 1.75111/5.44475/7.19724 2.54195/5.7889/8.3322 3.07359/5.54278/8.61773 2.532/5.22709/7.76041 2.4747 5.5009 7.9769
0 4 3 0.65624/6.54883/7.20639 0.71919/6.29694/7.01748 0.83522/6.4233/7.25998 0.73097/6.369/7.10141 0.7354 6.4095 7.1463
0 7 0 10.42207/10.18434/20.60773 10.15011/16.8532/27.00461 12.55222/11.43969/23.9933 11.0209/17.62231/28.6446 11.0363 14.0249 25.0626
0 7 1 9.32281/13.67763/23.00181 8.88931/21.16478/30.05554 9.77273/13.31038/23.08452 8.15906/11.29692/19.45747 9.036 14.8624 23.8998
0 7 2 3.44626/5.17947/8.62715 3.29306/5.27967/8.57415 2.5548/5.37923/7.93545 1.80589/4.46592/6.2732 2.775 5.0761 7.8525
0 7 3 0.70957/7.02546/7.7365 0.69578/7.00698/7.7045 0.67959/6.04244/6.72337 0.81107/7.54751/8.35988 0.724 6.9056 7.6311
1 1 0 11.60597/9.43292/21.04026 11.11545/18.24941/29.36628 10.18296/14.10717/24.29144 10.00157/16.51714/26.52002 10.7265 14.5767 25.3045
1 1 1 9.6536/13.71981/23.37482 8.02141/18.26082/26.28356 8.14275/15.79619/23.94025 9.10147/20.59553/29.69833 8.7298 17.0931 25.8242
1 1 2 3.14011/5.57102/8.71269 2.76324/5.22476/7.98935 2.57168/5.57133/8.14438 2.7376/5.79744/8.53638 2.8032 5.5411 8.3457
1 1 3 0.82236/6.63099/7.45471 0.93865/7.11118/8.05119 0.75546/5.81283/6.56959 0.76122/7.23817/8.00081 0.8194 6.6983 7.5191
1 4 0 11.11459/13.06542/24.18134 10.16282/13.06991/23.23405 12.35343/10.91806/23.27285 10.9474/14.73826/25.68698 11.1446 12.9479 24.0938
1 4 1 8.24864/21.3776/29.62757 7.69394/18.46187/26.15716 8.6185/13.88059/22.50047 7.99745/9.49032/17.4892 8.1396 15.8026 23.9436
1 4 2 2.19185/4.74838/6.94155 2.34059/5.42231/7.7642 1.4236/4.06297/5.4879 1.23836/3.25155/4.49126 1.7986 4.3713 6.1712
1 4 3 0.56902/4.02477/4.59511 0.66302/5.61567/6.28003 0.51723/4.74831/5.26692 0.61664/3.07905/3.69714 0.5915 4.367 4.9598
1 7 0 10.04553/8.93567/18.98257 9.99234/9.28103/19.27466 9.06957/10.09063/19.16152 9.1454/6.61669/15.7634 9.5632 8.731 18.2955
1 7 1 7.85767/10.21473/18.07379 7.27342/6.10168/13.37647 7.07018/10.83578/17.9073 7.0211/7.92097/14.94336 7.3056 8.7683 16.0752
1 7 2 1.44351/2.92638/4.37145 1.94904/4.0982/6.04856 1.28504/2.96574/4.25211 1.12369/3.23006/4.35505 1.4503 3.3051 4.7568
1 7 3 0.78485/4.2369/5.02316 0.58161/4.09106/4.67398 0.79319/7.41428/8.20877 0.39316/3.99554/4.38999 0.6382 4.9344 5.574
```

C beats both A and B in all six comparisons. D beats A in all six
but wins against C in both orders only at M1/4. B beats A in both
orders only for M4/7. No model speed claim. Check if a single
larger dispatch achieves the same benefit first.

#### Grouped SYCL control

Retain the c4e5139199 safety, timing, retirement and admission
plan unchanged, substituting 02344320 twice and its mirror.
Arm 4 runs one SYCL launch over the same contiguous 16 experts.
Compare 4 with 0,2,3 per shape. Require lower wall in both orders
for a win. No assumption that the full model has contiguous rows.

bf012273c9f66260c174f0a6bbc08c70b0ae0472 q4_l0. Smoke and both clean processes passed all checks.
Build retired. Same units and columns as the regular list result.

```text
build [('q4_submit', 154440, '3b5815a370950e8c119a9f740d86dadb0717704300959793892a4496345d085f'), ('activation.bc', 4644, '464ac16033a8f9e5afaea72367b0a948c648a0c127d4481ab89ab7c6d1be8a90'), ('activation.spv', 1612, 'b5d8d049af1d11191d8144346e7e560e3e7ff91ed12a37564a26f9c2954eb041')]
record_us 1 30.3880
device_ns 1 2813.0 2916.7
device_ns 1 2812.0 2812.5
device_ns 1 2812.0 2812.5
device_ns 1 2812.0 2916.7
device_ns 1 2813.0 2812.5
record_us 4 23.4840
device_ns 4 2813.0 2812.5
device_ns 4 2812.0 2812.5
device_ns 4 2813.0 2812.5
device_ns 4 2813.0 2916.7
device_ns 4 2813.0 2812.5
record_us 7 158.8190
device_ns 7 2917.0 2916.7
device_ns 7 2917.0 2812.5
device_ns 7 2812.0 2812.5
device_ns 7 2917.0 2812.5
device_ns 7 2917.0 2916.7
record_us 1 29.6660
record_us 4 16.6310
record_us 7 27.5020
record_us 1 33.0230
record_us 4 19.0560
record_us 7 18.3740
0 1 0 13.81166/21.54065/35.35366 10.73755/11.43409/22.173 10.15032/9.43922/19.59087 10.37123/8.72242/19.09498 11.2677 12.7841 24.0531
0 1 2 5.36025/6.28876/11.65043 2.57421/4.56449/7.14002 2.42423/4.80854/7.23406 1.56707/4.11854/5.68692 2.9814 4.9451 7.9279
0 1 3 0.90188/6.80636/7.70995 0.85314/6.72168/7.5762 0.65246/5.20789/5.86167 0.56325/2.72421/3.28875 0.7427 5.365 6.1091
0 1 4 1.05856/2.7594/3.81936 1.14897/4.02078/5.17124 0.77876/1.73152/2.51159 0.96379/4.11655/5.08164 0.9875 3.1571 4.146
0 4 0 10.69613/12.87004/23.56754 11.42213/8.24803/19.67151 12.388/9.82285/22.21222 13.54725/10.40438/23.95305 12.0134 10.3363 22.3511
0 4 2 2.70444/4.27677/6.98254 2.98641/4.16081/7.14858 2.76897/4.29595/7.06631 3.20089/4.278/7.48032 2.9152 4.2529 7.1694
0 4 3 0.48815/3.21104/3.70054 0.79367/5.13616/5.93128 0.72479/5.2143/5.94047 0.62048/2.86331/3.48565 0.6568 4.1062 4.7645
0 4 4 1.06894/4.19589/5.26621 0.6656/2.02633/2.69325 0.8737/1.63662/2.51171 1.18605/3.78602/4.9735 0.9486 2.9112 3.8612
0 7 0 16.36546/10.15545/26.52228 15.03982/35.27421/50.31543 11.78626/24.81034/36.59795 12.8573/27.08953/39.94831 14.0122 24.3324 38.346
0 7 2 6.05149/8.67744/14.74965 6.3174/7.60703/13.92591 4.75813/6.94036/11.69983 2.57012/5.08592/7.65733 4.9243 7.0777 12.0082
0 7 3 1.35665/7.41998/8.81079 1.53251/6.49549/8.02969 0.85036/7.41483/8.26657 0.91669/7.29826/8.21631 1.1641 7.1571 8.3308
0 7 4 1.32145/6.96934/8.30477 1.24169/7.11843/8.36783 1.1937/6.43142/7.62647 1.11854/6.25533/7.3752 1.2188 6.6936 7.9186
1 1 0 12.07618/12.23434/24.31188 11.34441/14.74765/26.09336 11.40729/15.10796/26.51658 11.33437/18.9117/30.24739 11.5406 15.2504 26.7923
1 1 2 4.71953/7.90934/12.63031 2.39923/5.51791/7.91852 2.85365/5.26328/8.11836 2.76745/4.92136/7.69018 3.185 5.903 9.0893
1 1 3 0.57138/7.04756/7.62022 0.67336/6.76527/7.44024 0.6996/5.7405/6.44142 0.75406/6.27382/7.02928 0.6746 6.4568 7.1328
1 1 4 0.69796/2.55449/3.25377 0.84976/3.63347/4.4847 0.7454/3.47228/4.21896 0.695/2.16829/2.86461 0.747 2.9571 3.7055
1 4 0 10.28875/14.91458/25.20465 10.27792/13.39444/23.67368 10.53259/9.50693/20.04082 11.0378/18.29841/29.33755 10.5343 14.0286 24.5642
1 4 2 2.52575/4.89851/7.4256 3.15203/5.16187/8.31522 2.51438/4.94268/7.45835 2.41446/5.0829/7.4987 2.6517 5.0215 7.6745
1 4 3 0.75786/5.8408/6.60009 0.73424/5.6989/6.4345 0.68523/5.69121/6.37777 0.63624/6.67832/7.31587 0.7034 5.9773 6.6821
1 4 4 0.772/2.25728/3.0306 0.62501/2.40185/3.02816 0.82246/4.391/5.21476 0.63492/2.72996/3.36616 0.7136 2.945 3.6599
1 7 0 12.88576/28.54082/41.42803 12.75763/27.36833/40.12734 12.18847/21.87561/34.06547 12.22145/27.14942/39.37221 12.5133 26.2335 38.7483
1 7 2 4.14431/6.60436/10.75005 5.06852/7.44736/12.51749 6.735/7.04327/13.7796 6.86325/7.3756/14.2402 5.7028 7.1176 12.8218
1 7 3 1.01183/9.07722/10.0905 0.77616/6.64658/7.42408 0.83423/7.71126/8.54687 0.88543/6.14876/7.03566 0.8769 7.396 8.2743
1 7 4 0.67753/2.48776/3.16662 0.84777/3.53468/4.38379 1.14133/6.03907/7.18176 0.66436/2.63961/3.30528 0.8327 3.6753 4.5094
```

4 beats 0,2,3 on all six comparisons for contiguous inputs.
A single dispatch wins even against replaying sixteen commands.
Check both backends with this same grouped topology. Keep all
guards and timing settings. Add 5 direct grouped immediate,
order 01455410 twice then mirror in a separate process. Compare
5/4 and 1/0 for backend, 5/1 and 4/0 for grouping. Require lower
mean wall in both processes per shape. No adoption on this alone.

00dc9f5c51d493058fcaf4f292c6d07616c16869 q4_l0. Smoke and both clean processes passed all checks.
Build retired. Same units and columns as the regular list result.

```text
build [('q4_submit', 154440, '52ccafe9e258eb0894d3abe0b69bcc08bc038d0d24b2ffec360bf1e15e524c3c'), ('activation.bc', 4644, '464ac16033a8f9e5afaea72367b0a948c648a0c127d4481ab89ab7c6d1be8a90'), ('activation.spv', 1612, 'b5d8d049af1d11191d8144346e7e560e3e7ff91ed12a37564a26f9c2954eb041')]
record_us 1 36.3690
device_ns 1 4166.0 4166.7
device_ns 1 4166.0 4062.5
device_ns 1 4166.0 4166.7
device_ns 1 4062.0 4166.7
device_ns 1 4166.0 4166.7
record_us 4 27.3220
device_ns 4 4167.0 4166.7
device_ns 4 4166.0 4062.5
device_ns 4 4167.0 4062.5
device_ns 4 4167.0 4062.5
device_ns 4 4167.0 4166.7
record_us 7 15.9200
device_ns 7 4375.0 4375.0
device_ns 7 4375.0 4270.8
device_ns 7 4271.0 4375.0
device_ns 7 4375.0 4270.8
device_ns 7 4271.0 4375.0
record_us 1 28.5230
record_us 4 14.7980
record_us 7 23.8950
record_us 1 26.0790
record_us 4 13.8360
record_us 7 14.0260
0 1 0 21.32764/13.06087/34.38981 14.80089/11.11457/25.91704 11.55618/12.59776/24.15535 11.83085/12.55745/24.38964 14.8789 12.3327 27.213
0 1 1 10.91626/18.46277/29.38043 11.94584/14.36026/26.30758 9.75573/14.48821/24.24536 8.29552/15.54697/23.84385 10.2283 15.7146 25.9443
0 1 4 1.22357/6.05453/7.27942 1.14201/5.3272/6.4707 0.75926/5.54597/6.30656 0.91833/4.3404/5.26003 1.0108 5.317 6.3292
0 1 5 0.8211/3.22904/4.05145 1.01804/5.41604/6.43562 0.80497/5.32933/6.13563 0.65228/3.4356/4.08919 0.8241 4.3525 5.178
0 4 0 11.75255/16.4659/28.21979 12.51594/27.20752/39.72482 11.57567/25.75231/37.32927 11.87159/12.1275/24.00049 11.9289 20.3883 32.3186
0 4 1 11.14277/26.68609/37.83029 9.77266/24.0698/33.84383 8.17348/25.96315/34.13795 8.61044/14.5378/23.14963 9.4248 22.8142 32.2404
0 4 4 1.09621/7.28333/8.38092 1.19944/6.96085/8.16167 1.00466/6.83728/7.84324 0.69168/3.13084/3.82382 0.998 6.0531 7.0524
0 4 5 1.15291/6.80421/7.96069 0.76309/7.21361/7.97814 1.12988/6.70698/7.83848 0.75593/5.37258/6.12991 0.9505 6.5243 7.4768
0 7 0 12.26253/12.72131/24.98517 11.17852/12.5859/23.76576 11.09345/14.43742/25.5322 11.10818/13.11881/24.2284 11.4107 13.2159 24.6279
0 7 1 8.23297/16.05686/24.29121 8.79013/14.92817/23.71966 7.96995/18.85157/26.82289 9.8862/15.14992/25.03756 8.7198 16.2466 24.9678
0 7 4 0.90471/4.98762/5.89368 0.95996/5.17235/6.13366 0.75096/5.00772/5.75999 1.15612/4.73292/5.89052 0.9429 4.9752 5.9195
0 7 5 0.77469/5.08182/5.85787 0.48549/2.73906/3.22589 0.7732/4.99105/5.76582 0.49453/2.72168/3.21751 0.632 3.8834 4.5168
1 1 0 13.30813/27.04982/40.35941 15.05193/23.27792/38.33124 13.59701/11.54921/25.14769 19.29802/17.09757/36.39693 15.3138 19.7436 35.0588
1 1 1 11.17694/23.96399/35.1425 8.91983/17.8113/26.73246 10.05383/14.10969/24.16499 12.85804/13.00554/25.86496 10.7522 17.2226 27.9762
1 1 4 1.53878/7.27883/8.81902 1.18845/5.27292/6.46283 0.95223/3.4786/4.43219 1.56038/4.88505/6.44682 1.31 5.2288 6.5402
1 1 5 1.19119/7.31731/8.50988 0.98177/5.52061/6.50377 0.88154/4.68782/5.57071 0.67794/2.84262/3.5219 0.9331 5.0921 6.0266
1 4 0 15.3401/13.11398/28.45556 12.45929/15.58929/28.04999 10.3934/14.14271/24.53745 10.91343/13.02576/23.94051 12.2766 13.9679 26.2459
1 4 1 10.10049/15.20747/25.30928 8.49578/18.91679/27.41391 7.85924/15.6565/23.51705 8.24921/16.80285/25.05344 8.6762 16.6459 25.3234
1 4 4 0.88355/2.63642/3.5215 0.642/2.87747/3.52075 0.68468/3.01911/3.70511 0.85562/5.01338/5.8703 0.7665 3.3866 4.1544
1 4 5 0.9166/4.77195/5.68991 0.7583/5.62555/6.38545 0.61821/5.78815/6.40769 0.70737/5.38844/6.09713 0.7501 5.3935 6.145
1 7 0 12.09871/15.0203/27.12042 11.5375/14.12264/25.66154 11.36476/16.33197/27.69806 10.68132/10.05219/20.73482 11.4206 13.8818 25.3037
1 7 1 8.35012/18.06705/26.41856 9.0509/15.27753/24.32984 10.56065/10.39094/20.95308 7.97036/14.64652/22.61818 8.983 14.5955 23.5799
1 7 4 1.02585/4.98552/6.0127 0.99169/5.00263/5.99572 0.92419/4.98666/5.91217 0.84148/4.8561/5.6989 0.9458 4.9577 5.9049
1 7 5 0.54799/2.96187/3.5112 0.52088/2.69986/3.22207 0.75572/5.17179/5.92888 0.50778/2.89986/3.40898 0.5831 3.4333 4.0178
```

Grouped 5/1 and 4/0 win for all M and orders. 1/0 wins twice
at M1 and M4 only. With grouping held fixed, direct 5/4 wins
twice for M1 and M7 but loses twice for M4. Prioritize production
grouping and measure the full path before changing backends.
This experiment uses an isolated queue drain after each group and
an interop kernel. No qualified model speedup or adoption.

#### GPU-resident control of resident prefill work

[Group scheduling in Shelf](https://github.com/kusuriya-labs/shelf/blob/a542c4f13ce4bf381817a2bbe975d1cbb604cf95/docs/mcu/architecture.md)
and its [dispatch entry](https://github.com/kusuriya-labs/shelf/blob/a542c4f13ce4bf381817a2bbe975d1cbb604cf95/src/shelf/inference/execution/mcu_moe_dispatch.hip)
(MIT, kusuriya-labs) motivate moving dynamic decisions onto the GPU.
Independent B570 experiment using our own activation screen and
[Level Zero indirect launch](https://oneapi-src.github.io/level-zero-spec/level-zero/latest/core/api/apis/command_list.html).
No Shelf code or AMD queue implementation imported. No persistent
polling. Single compute list, unchanged driver settings. Distinct
from CPU placement decisions, which still require host visibility.
The earlier grouped activation trial included a host wait every
group. Test removing an additional intermediate host decision.

Use /usr/bin/python3 -IB bench/sycl/q4_l0/run.py HEAD_SHA route.
Synthetic mask for 16 resident experts with one packed row each.
A GPU plan, copy grid to host, synchronize, exact launch. B same
plan with device grid, indirect launch. C same plan, bounded launch
with inactive groups returning early. Empty mask uses one guarded
group on A/B. All arms drain each step. No race with other queues.
128 steps, independent output regions, six of eight steps with
1/4/16 active respectively, plus one empty and one full. Require
exact output bits across arms, host reference within 0.003,
unchanged inactive lanes and tails, correct step state and no
faults. Same toolchain, guards, warmup, clock floor and retirement
as the activation screen. Validated smoke then two independent
clean processes 012210 twice and mirror. For B/A, C/A and B/C
require lower mean wall in both orders per shape. Record explicit
middle and final waits. No component speed inference about the
production scheduler, router, transfer path or drafter.

#### Resident dispatch decision result

aa4a681f5d3fd538e2aea29299f18e1fe8c7bb8c. Validated smoke and
both orders passed reference, inactive slots, input schedule,
guard, bitwise and driver checks. Temporary build retired.
Order, typical active count, arm, four samples of intermediate
wait/final wait/total us per step, then three means.

```text
build [('q4_submit', 143016, 'b9d58052d81a9fc91154494c97e306c52cc9e78876945030306f01985f033a1e'), ('activation.bc', 6444, 'c6171cc0becbbb06ec2f246e152ac82cb3c77acfff0b151e4b8ab78256c3a157'), ('activation.spv', 5736, '2676f55e31a12651b9089e8211d3d0c4eb29446195946d0078a2e00147e47c68')]
0 1 0 96.7183/79.56357/209.52281 90.26983/79.76508/208.6262 93.24743/83.69585/215.7857 100.76801/92.53273/224.97788 95.2509 83.8893 214.7281
0 1 1 0/90.75571/114.03932 0/82.29063/105.84599 0/94.67463/114.33598 0/97.96105/118.30933 0 91.4205 113.1327
0 1 2 0/101.16737/119.42878 0/94.16592/115.48369 0/102.21091/119.41289 0/95.12412/115.5996 0 98.1671 117.4812
0 4 0 86.32459/84.63641/200.91808 83.24525/80.08384/195.41059 97.35176/94.76082/226.29927 86.49948/93.02222/209.28361 88.3553 88.1258 207.9779
0 4 1 0/97.2563/117.38398 0/76.22259/94.62421 0/100.65107/119.12602 0/83.25975/102.76276 0 89.3474 108.4742
0 4 2 0/89.08337/107.42444 0/80.23699/97.20752 0/96.18684/115.44916 0/77.37652/97.2321 0 85.7209 104.3283
0 16 0 70.55075/72.50048/175.71565 89.93326/78.73857/201.58676 77.5758/75.09532/180.46907 86.26496/67.84875/181.36536 81.0812 73.5458 184.7842
0 16 1 0/59.24029/76.01101 0/88.4081/113.07376 0/77.02891/93.17288 0/52.36018/69.02033 0 69.2594 87.8195
0 16 2 0/57.61282/73.31577 0/88.24633/106.29488 0/64.90818/80.20336 0/55.61388/71.58563 0 66.5953 82.8499
1 1 0 83.25007/89.54577/205.2957 71.34063/64.00838/161.99275 96.14403/93.27419/222.62062 98.0889/91.71927/223.63895 87.2059 84.6369 203.387
1 1 1 0/71.69591/92.62262 0/69.94489/86.81786 0/75.84724/91.49057 0/96.02307/116.64321 0 78.3778 96.8936
1 1 2 0/86.20784/112.87478 0/84.51869/102.02848 0/100.28018/118.32772 0/122.75444/141.97838 0 98.4403 118.8023
1 4 0 90.53202/87.0622/208.57406 100.65785/91.83103/225.28916 89.91524/81.24241/200.59262 97.76768/84.68838/214.04774 94.7182 86.206 212.1259
1 4 1 0/75.06506/90.63044 0/97.34147/117.39768 0/88.02199/107.42701 0/97.81364/117.59055 0 89.5605 108.2614
1 4 2 0/79.11499/97.16166 0/76.82246/92.22093 0/97.40906/117.09352 0/99.77034/117.64298 0 88.2792 106.0298
1 16 0 75.97681/73.98946/178.53589 84.19088/74.14175/187.64555 93.67923/88.29481/218.57871 85.78695/83.1687/201.84733 84.9085 79.8987 196.6519
1 16 1 0/52.00681/67.42387 0/70.93701/88.36624 0/87.97489/118.61529 0/69.61691/89.29957 0 70.1339 90.9262
1 16 2 0/56.26042/72.45782 0/53.13748/69.0752 0/48.37371/68.84366 0/54.43825/70.6963 0 53.0525 70.2682
```

Both GPU paths beat A across all six cells. B removes 47–54%
of A wall. B wins against C at one active slot in both orders.
C wins at four and sixteen in both orders. Host visibility costs
include the extra copy launch and synchronization. This test
models one mid-step round trip. The regular SYCL graph may
already avoid it. No direct conversion to model throughput.
Check the actual GPU/CPU dispatch split before integrating.

#### Stable GPU routing for layer-major prefill

G9 lm_experts in Niko 3c18849d1e plus our patches through 32
downloads IDs and weights and builds stable expert rows on host.
It uploads tokens and weights per group. 33183 rows x 8 x 40 x
16 bytes requests 169896960 bytes across both directions. With
1627 groups in the older 32K diagnostic, that is 3254 row uploads
vs 80 with full banks. Neither is measured bus traffic. Dispatch
overlap and actual attainable savings are unknown.

Run q4_l0/run.py with committed HEAD and group. Independent
SYCL B570 AOT fixture, synthetic hot/mixed 256-expert router
tables, eight distinct experts per token, 4097/33183/65535 tokens.
Same queue. A CPU counting sort and per-group uploads with G9
16-slice/8192-row packing, B same with two bulk uploads,
C stable device grouping and host count readback. All use full
destination tables to compare bytes. Production A reuses a smaller
scratch pair. C requires extra device scratch and cannot replace
an active full-ID observer. Keep CPU slice planning and validate
bounds. Exact counts, row order, finite positive weights and guard
checks against CPU output before accepting times. Smoke then
two processes 012210 twice and mirror per shape. 16 sweeps per
batch, at least 1 ms and clock checks as above. Require lower
mean both orders per B/A, C/B and C/A. Same safety, stop and
retirement rules. Timing excludes expert staging and projection.
No full-model inference from the component.

#### Stable expert grouping component outcome

d18097fb67080fd9e4bd35d075be282668740bd7. Single B570, temporary
167880 byte fixture
89ac7cf2a168a9004c53b80d537317e1e88973216099447d4875a9d267b64483
retired after checks. Smoke, both orders, counts, order and
weight equality, tails and driver checks passed. 16/35/69 groups
for increasing synthetic lengths. Order, tokens, arm, four samples
of us per layer and mean.

```text
0 4097 0 1044.67069 1001.19819 998.71037 1011.37363 1013.9882
0 4097 1 691.08494 649.33569 275.05981 866.74006 620.5551
0 4097 2 116.64463 118.12494 99.08969 106.2995 110.0397
0 33183 0 3249.9365 4015.43025 3501.73181 3200.80838 3491.9767
0 33183 1 2472.80706 2489.06019 2481.66119 2651.141 2523.6674
0 33183 2 132.33669 132.11756 122.90331 105.87438 123.308
0 65535 0 8298.63281 8008.69819 7342.66856 11000.60006 8662.6499
0 65535 1 4749.31144 4819.61312 5438.04569 8441.51744 5862.1219
0 65535 2 455.105 170.5605 313.31244 150.246 272.306
1 4097 0 1189.95419 1041.02694 594.56694 958.31994 945.967
1 4097 1 301.89969 656.16287 664.10288 627.60163 562.4418
1 4097 2 472.82019 112.14737 111.13675 104.14544 200.0624
1 33183 0 3306.51619 3122.93487 3172.1995 3107.12631 3177.1942
1 33183 1 2431.12169 2637.67125 2507.60138 3091.84819 2667.0606
1 33183 2 117.22694 109.24631 111.71344 515.73537 213.4805
1 65535 0 9102.39994 8533.90394 7960.098 6428.92125 8006.3308
1 65535 1 8294.66913 5118.55656 5303.00888 5172.37544 5972.1525
1 65535 2 533.68544 224.07313 161.62931 155.96744 268.8388
```

All three comparisons won in both orders at each shape.
At 33183 tokens, A/B/C per layer 3492/2524/123 and
3177/2667/213 us. A to C savings times 40 give 119–135 ms
without overlap. Only about half a percent of the measured
service prompt time even at that extrapolation. The host
needs counts for planning transfers. Preserve full diagnostics
and host routing callbacks when required. Test reuse of
projection scratch and consume sorted rows in the router banks
before considering any service qualification.

For the separate G9 draft trial, see perf/q4-df2-panel
def3f33458 and 98c5a5ac37. Widths passed the graph prefix
check. With free generation, adaptive TG 38.73/37.55 lost
to 38.79/38.20 fixed wide on the 33254-token prose input.
Different generated lengths prevent attributing the difference
to dispatch. Production settings remain unchanged.

### Prefill grouping with router bank reuse

Repeat the isolated B570 grouping comparison with D copying sorted
rows back to the input banks from disjoint scratch (6293504 bytes
at 65536 tokens). A per-group host uploads, B bulk host uploads,
C separate GPU outputs. Refresh banks outside each timed interval
in every arm. Validation first including 1/31/32/33/65536 tokens,
bad ids, invalid lengths and short workspace. Require exact counts,
stable rows, weights, guards, full coverage, no driver or validation
errors. Stop on any failure. Clean independent orders 01233210 twice
and its reverse-arm mapping, 32 passes per batch, minimum 1 ms,
4097/33183/65535 tokens. Advance D for production-path investigation
only if it beats both host means at each length in both orders.
Compare C separately to quantify reuse cost. No model inference claim.

B570 b6dbcce772073c16e23c6374a54446fb3c1d650f
build [('q4_submit', 178400, 'c39b9b18ddc9f1131407bbdd242a8b030cf9f2b17b5032bf58c6b145e007bd04')]
Validation passed all 32 cases and negative controls. Clean order,
tokens, arm (0=A through 3=D), four batch means and mean in us.

```
0 4097 0 1101.77116 824.73609 1140.16213 1038.69519 1026.3411
0 4097 1 741.28459 517.55131 769.98734 512.19981 635.2558
0 4097 2 86.34728 295.37625 88.74847 269.41384 184.9715
0 4097 3 311.07434 116.00409 317.63156 119.71088 216.1052
0 33183 0 4767.41297 4567.65841 3722.07038 3276.59941 4083.4353
0 33183 1 3562.08184 3477.17803 2698.03575 2904.30831 3160.401
0 33183 2 317.04863 328.41372 302.40534 346.71347 323.6453
0 33183 3 367.43997 297.80888 331.02609 115.59953 277.9686
0 65535 0 7784.25987 8055.34184 7116.23753 10632.65234 8397.1229
0 65535 1 6246.00209 5939.79738 4031.7275 8581.73822 6199.8163
0 65535 2 339.79384 251.13228 152.99287 369.20497 278.281
0 65535 3 169.37537 168.21116 168.583 374.49734 220.1667
1 4097 0 1289.83797 1354.23119 1456.37603 1409.93728 1377.5956
1 4097 1 528.99288 623.19847 844.60134 550.85978 636.9131
1 4097 2 285.49575 324.76591 342.13981 336.24266 322.161
1 4097 3 379.38053 117.26744 378.64372 119.2255 248.6293
1 33183 0 4225.04116 3977.93209 3475.37728 3693.94134 3843.073
1 33183 1 3855.20297 2987.1155 3100.62106 2730.11659 3168.264
1 33183 2 295.01466 144.44791 330.88766 301.56353 267.9784
1 33183 3 386.95666 117.61491 279.53113 332.685 279.1969
1 65535 0 10807.46634 9757.6335 8979.95844 8194.71928 9434.9444
1 65535 1 6519.49453 6084.41241 8049.95388 5362.63472 6504.1239
1 65535 2 356.35481 350.05381 316.79659 340.75063 340.989
1 65535 3 358.80494 551.54444 411.95825 289.57641 402.971
```

D beats both host controls in all six cells. C vs D mixed.
Proceed to production-path integration study. The synthetic
33183 savings over A extrapolate to 143–152 ms across 40 layers
before overlap. This alone cannot close the PP gap. Temporary
fixture verified and retired after both orders.

G8 prefill trial renderer in bench/sycl/q4_l0/render.py.
Generated patch SHA256
9ed2719a8516d3099754754e332db46b436ae57120e2ced89503cac3318644b7.
Original implementation from this fork's synthetic component.
STRATA_QWEN4_PREFILL_ROWS 0 unchanged selection, 1 CPU bulk,
2 GPU for 32–65536 tokens with the tested geometry and no
ledger, projections or route callback. Smaller tails and unsupported
cases retain per-group CPU uploads. ID check bit 1 additionally
audits every GPU token and weight bit against the actual router
inputs, preserving original order. Require all 40 markers per
eligible window before speed tests, then compare separate 0/1
and 1/2 arms plus 0/2 with identical GDN and decode settings.
No extra device allocations. The source applies to G8, pending
a coherent build after G9 retirement and full model checks.
The first 32K audit must verify actual dispatch, handoff and
output before any clean runs. No default change.

### Unbound recurrence, draft width and row dispatch evidence

The following trial records preserve the scope and gates of the original comparisons. G9 and G10 did not qualify. Both temporary builds and checked logs are retired. Keep G8 safety fixes and prefill controls on the experimental branch for phase isolation and the projection fence comparison. The release engine stays unchanged.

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

### B570 prefill index scoring evidence

All disposable index fixtures below were verified and retired. Preserve the FP32 width and causal split measurements for real-model dispatch tests. No XMX selection is eligible. These original Niko-based component trials have no production dependency on the earlier model engine.

### Independent prefill indexer dot products and four-head reduction

The earlier Q4 DFlash2 physical-context diagnostic reached
1160.4 tok/s at 262127 rows and 764.8 at 1048559. That difference
includes placement and other layers. One cost grows with the
full prefix even when sparse attention has stopped growing.
At 1M, the 256-query oneMKL route in B can write and reread about
43.99 TB of logical dot products at 16 B in each direction per
query and key block. If those requests all went to VRAM, 380 GB/s
would imply about 116 seconds. Actual DRAM traffic, arithmetic
throughput, matrix dispatch and the share exposed on the critical
path are unknown. See the [panel source and estimate](https://github.com/yqYo1/Strata/blob/5ec2ef8e58876e38c1206b9b7fcbd6f154ec8b69/docs/QWEN4_ARC.md#qwen4-prefill-indexer-scratch-and-full-tile-reduction).
Review score.py and actual route/interval evidence before
scheduling. This component experiment is independent of the
ongoing model, selector and DFlash2 comparisons.

Use the unmodified B SYCL scoring reduction and selection dispatcher
at MIT Niko 3c18849d1e with fork patches 01–05.
The direct oneMKL call, score oracle, queue and memory guards
derive from the fork's own 5ec2ef8e58 score.inc and parity.cpp.
The isolated comparison and admission follow our earlier selector
fixture at 743447382b66bc5959a077d28ac87e58ffb20e3a.
No outside engine code. Main wrote the pack and ESIMD computation
against the installed Intel oneAPI 2026.2 interface. The arithmetic
idea follows [Ootomo and Yokota, Eqs. 8 and 18](https://arxiv.org/pdf/2203.03341).
Their device results do not predict Xe2 performance or rounding.
No persistent precision, model, cache, production dispatch or
decode changes.

The controlled prefix covers multiples of 128 keys strictly
below the first query's completed-block count. Keep the
remaining 1–192 positions, including the dead key, causal
mask and tail bias, on oneMKL and the existing reduction.
The split operands are transient arrays of binary16 heads
and 2048 times the FP32 remainder rounded once to binary16.
Every matrix tile always packs both halves for the high-only
controls as well. Corrected modes accumulate high times high
and the two different cross products in separate FP32 sums,
then rescale the combined cross term. They omit low times low.
This is a finite-range approximation. A deployed path would
also need out-of-range handling. Pack once for all 1024
query-head rows and once per key tile. The largest staging
area is 16.5 MiB. Separate FP32 scratch can still hold a
4096-column unfused dot tensor. Each ESIMD thread handles
four queries by 32 complete keys. Read adjacent K pairs
transposed as words, add the four positive parts in original
head order, and store scores directly on fused arms.

|Mode|Prefix keys per tile|Arithmetic|Head reduction|
|---|---|---|---|
|0|4259, original unsplit span|oneMKL|B|
|1|4096 plus separate edge|oneMKL|B|
|2|4096|high only|B|
|3|4096|corrected|B|
|4|4096|high only|fused|
|5|4096|corrected|fused|
|6|16384|corrected|fused|
|7|32768|corrected|fused|
|8|4096, original unsplit span|oneMKL|B|

No fourth generation. Use a private fixture only after
closing the previous temporary comparison, with B and the
unified fallback retained. Retire this extra generation on
the component decision after rechecking source, recipe and
executable and publishing the useful individual results.
From this tree use bench/sycl/q4_prefill_index/screen.sh
with build, trace, check, first, second in order, each with
the same fixture subdirectory of a private mktemp directory
/tmp/q4-prefill-index-XXXXXXXX. Release flags in screen.py
pin oneAPI 2026.2, bmg-g21, znver3 and sequential oneMKL.
Use the existing measurement environment with copy offload
and direct submission disabled. Abort on build failure,
source or receipt mismatch, driver fault, queue error,
incomplete coverage or budget violation. Build 720 s,
each worker 900 s, logs below 16 MiB each, binary <=128 MiB.
Capture only the diagnostic trace with UR logging. Retain
parameter validation in the component comparison.

Check full geometry and allocation including guards, free
reserve and maximum allocation. Require successful trace
activity on 33343 cells, at least one pack for the queries
and one pack and one product per XMX tile, two operations
per oneMKL tile and a separate reduction per unfused tile.
Validate 8191, 16384, 16639, 16640, 33184, 262127 and 1048576
cells. Include all four residues. Compare against a double
reference. Require exact dyadic scores and IDs, exact guards,
ordered live IDs and exact equality between each fused arm
and its matching unfused XMX result. At the two non-dyadic
lengths check absolute error <=0.0001 on corrected and oneMKL
arms, <=0.04 on high-only diagnostic controls. Count changes in
actual selected IDs. Keep divergent arms for attribution only.
No high-only promotion. New numerical or scheduling rules
require a new committed comparison.

Measure the last 256 queries at 32768, 131072, 262144 and
1048559 cells. In each process run one warm cycle per shape,
then nine cycles rotating the first arm, reversing the
order in the second process. Batch ceil(524288/active) calls,
at least 2 ms each batch and mean clock cost below 1 us.
Include packing, both kinds of tiles, dispatch and completion.
Leave input upload and correctness readback outside timing.
Compare 8/0 for tile width, 1/8 for the edge split, 1/0
for their combination, 2/1 for
transient packing and XMX, 3/2 and 5/4 for correction,
4/2 and 5/3 for fusion, 6/5, 7/5 and 7/6 for tile growth.
Compare the corrected routes to 0, 8 and 1. For each length
require preserved IDs and lower medians in both processes
against 0, 8 and 1, also 5 over 3 and 6 or 7 over 5 as applicable.
Choose among eligible arms by measured shape. A model trial
still needs real operand ranges, complete selected-ID and
task checks, physical-context admission, fresh matched
prefill, sustained generation and session tests.

#### Independent indexer coordinate and residual checks

Before any fixture run, strengthen the plan from
`469287e594fd284e5bbba581928ca8dae0eb2e43`. The 257-entry basis can
hide a wrong key address separated by a whole period.
Original code and fixtures here are local. The native reviews
of address mapping, coverage and the residual bound informed
these new controls. They supplied no implementation.

Add 16385 and 16642 cells to the correctness set. Use exact
dyadic ordinal keys at both, 16639 and 1048576. Their first
queries cover all four tail sizes. Reserve two coordinates for
the exact key ordinal divided by 1024 in head zero. Keep three
dense signed heads beyond the first query. Check its strictly
increasing completed scores and the exact 2051 ordered tokens
independently, including the partial block and the first cells of
a block at the threshold. Keep the original non-dyadic and
timed datasets.

In the 16385 check reuse the admitted buffers before loading
the full shape. Require the expected binary16 bits on 131072
high and scaled residual pairs including both halfway directions,
signs, subnormal and finite upper boundaries. A high part rounded
to finite binary16 has absolute rounding error at most 16 in
the tested range, so the scaled residual magnitude is at most
32768. For a one-coordinate query basis over 128 dimensions
and 256 keys compare 524288 signed, unreduced products with
the host mapping across both XMX variants. Also compare ten
values probing both cross terms, cancellation and omission of
the low-low term. All comparisons exact. Do not infer arbitrary
range or cancellation safety from these probes.

The prefix grid uses four 128-float high accumulators per
thread and four additional cross accumulators for corrected
paths. This is source-level storage. Each completed key is
512 B before packing and another 512 B as two transient
binary16 rows. The pack output is 2 B per key per query for
256 queries, separate from subsequent load requests. Neither
the requested loads nor the 43.99 TB estimate measures bus
traffic. Keep the published admission, stop and timing gates.

### Independent indexer build inputs

Use the corrected Unbound evidence in 6187ada48d60e291c7be96256e068c9d2efc5c73
and ccfdf7c1e1356ba899a2642b80e52d6a65b7c858.
Actual 33184-row index scoring was 559.220 ms across
ten QSA layers. The original 1M physical speed in the
motivation predates the layer-major upload correction.
It cannot qualify the model. The corrected-component
oneMKL comparison at 1048559 cells reduced 25.135 and
25.141 ms to 16.218 and 15.566 ms with LD 4096.
Recheck that contrast inside this component.

Component source remains the same 01–05 Niko tree.
The old engine executable never runs in this fixture.
Remove the requirement to retain that executable and its
build directory. Derive the exact geometry header from
the Niko writer and the existing absolute shape path
at build time. Compare against the same pinned digest and
reject additional generated headers or changed inputs.
Recompute the two original manifests with the committed
patches and the same eleven tool and runtime paths at each
admission. Check their identities against the original
hashes. Tie the recipe and patches to
`b03f33e9fb0d5768a56073988c54b6c22a372cf9`.
Keep the actual 01–05 applied tree as a source input until
this component closes. Recheck the admission path and
rendered geometry against the live reference before
retiring any old products. Check driver errors including
engine resets even after timeouts. The comparison order,
numerical, dispatch and time gates above remain in force.
Use the published build-to-second sequence only after
a generation slot is available.

### Index scoring on B570 at b3d2339ebd43bb897b0d44a887a71302a85f3d72

Fixture 1827232 bytes SHA256
8bf371376c15d5b616fd3e2f8c0641af50765e9f89b24de696ed1c8fed087df9.
Trace launches 5 6 9 9 7 7 5 5 6. Exact checks passed.
On 33184/262127 rounded stress inputs, high-only changed
31518/189384 ordered ID positions with peak 0.00295591354,
corrected changed 13914/45556 with peak 2.38418579e-6 /
1.90734863e-6. These count differing positions, not set
differences. Modes 1 and 8 preserved IDs. All XMX arms
ineligible even though mode 6 at 1048559 took 3682/3678 us
vs 25110/25100 original. Mode 1 at 15233/15267 beat 0 and
8 there, but not 8 at every length. No model claim.

Process (0 first, 1 second), cells, mode, nine measured
batch us in round order. Divide by ceil(524288 / active).
Retire /tmp/q4-prefill-index-0bKvXzHy after rechecking inputs.
Fixture tree 12 files 3030304 bytes digest
033eb98bd96c18f2fd41a64467bcf04f0f9ad0d3ff98940af78d6d413d27e593.

```
0 32768 0 46787.676 46742.671 46762.268 46736.489 46812.814 46766.065 46829.755 46754.193 46660.486
0 32768 1 32196.781 32148.069 32313.550 39035.423 32579.521 32163.358 32258.998 32198.032 39792.799
0 32768 2 19577.679 23462.878 23118.940 36064.275 19641.359 19620.199 19580.565 23390.532 36283.649
0 32768 3 26370.474 23164.486 26324.328 27076.005 26476.335 26143.748 26068.787 23178.161 41938.490
0 32768 4 8824.012 13000.620 10403.126 8318.390 27900.978 22767.638 6382.694 10272.802 16116.319
0 32768 5 9923.894 13873.774 9938.251 9984.418 18985.475 10024.213 9989.888 9947.648 18949.226
0 32768 6 8938.117 8918.850 8943.187 8951.301 8959.107 8970.808 8930.051 8987.240 17652.362
0 32768 7 9004.192 9031.273 8996.045 13416.162 12594.064 8958.686 8959.838 12700.645 17529.651
0 32768 8 32025.067 31928.835 32063.439 31938.363 33005.113 32033.273 32221.376 33704.390 35304.113
0 131072 0 52811.903 51469.184 54157.678 51684.089 50660.070 51150.945 51995.365 53361.378 50923.084
0 131072 1 32697.583 32114.925 33548.386 35512.136 32700.159 32136.737 41006.605 32580.393 35293.693
0 131072 2 19243.810 22736.309 21880.617 22072.428 21778.735 22487.059 19096.613 22563.985 19280.058
0 131072 3 26465.324 25712.887 26867.742 37497.825 25624.911 26386.174 29027.199 26527.451 26512.061
0 131072 4 7007.610 6002.166 6080.143 8273.876 6553.094 6882.294 12559.048 10408.818 5965.127
0 131072 5 13398.078 11002.105 10302.708 12032.286 10048.499 13763.457 15931.370 14960.001 10050.783
0 131072 6 8838.890 9433.541 8515.671 10065.641 9229.446 9321.830 9334.354 10428.474 8703.064
0 131072 7 10346.029 10319.859 10454.793 10823.850 9994.627 10818.580 10875.146 11270.050 10701.779
0 131072 8 35334.661 35850.863 42803.901 40690.341 33673.993 38318.492 42394.330 38844.022 37553.881
0 262144 0 51331.615 52292.895 51888.122 53484.970 52270.051 51541.940 51321.545 52452.876 51027.952
0 262144 1 38018.286 32425.010 30753.791 33723.164 30805.989 35894.775 33496.487 32256.892 33261.836
0 262144 2 21387.458 19028.414 18576.653 42940.147 21795.857 34613.942 22632.654 35286.990 22345.422
0 262144 3 23257.380 23032.166 23045.641 24621.009 26522.721 46154.261 22413.500 44928.824 26324.588
0 262144 4 6760.885 6354.149 6635.880 7471.915 5593.757 6424.281 6125.920 16667.627 6123.074
0 262144 5 10226.112 10149.418 9757.210 9154.694 9354.481 13896.016 10447.861 10295.633 10561.474
0 262144 6 9090.013 8980.466 8770.882 8183.225 7788.732 9094.111 8623.955 9099.471 8996.657
0 262144 7 9929.695 9903.445 9757.701 8954.518 8763.888 10605.037 9744.345 9645.520 9590.024
0 262144 8 36234.727 36580.818 34927.454 33354.090 34019.233 37412.514 35978.733 35701.381 35366.810
0 1048559 0 75330.881 75273.471 75352.881 75938.173 75328.644 75210.662 75388.036 75307.153 75320.257
0 1048559 1 45831.874 46144.332 45614.262 45697.700 45389.789 45413.754 45787.328 50776.005 45419.053
0 1048559 2 33684.071 42713.720 30369.457 30609.117 50158.893 30161.554 30474.784 30940.662 50622.956
0 1048559 3 39623.399 36048.564 33147.108 36303.554 36154.232 40016.728 33055.025 35136.324 36081.455
0 1048559 4 8070.092 8093.827 8076.975 8050.494 8089.218 8080.711 8075.291 8054.161 8101.700
0 1048559 5 22208.905 17253.310 16909.352 17626.132 16788.033 13425.469 13405.612 16935.140 13420.089
0 1048559 6 11013.046 11031.600 11001.383 11014.488 11057.218 11067.618 11089.148 11045.977 12824.447
0 1048559 7 11809.776 11843.249 11839.602 11810.478 11794.828 11826.928 11910.435 11805.207 11889.215
0 1048559 8 46108.835 45841.912 47435.343 45765.767 48138.256 45877.318 56535.043 45866.547 46706.058
1 32768 0 46751.663 46692.632 47197.904 50664.874 46773.764 46755.260 46771.850 46662.616 46782.010
1 32768 1 32160.068 48583.634 34833.614 48305.860 32332.293 32119.312 32091.529 32222.735 32161.401
1 32768 2 19598.116 19633.463 19660.202 35773.595 22899.714 23159.294 22966.781 41071.974 23224.807
1 32768 3 26105.383 26203.137 26705.754 49012.021 25530.009 23206.051 26003.041 47012.014 23163.412
1 32768 4 8871.430 6235.596 15796.826 18656.533 7085.246 6251.024 8806.358 16095.317 10729.040
1 32768 5 9912.101 9907.111 19328.658 27876.259 13787.410 9941.446 9931.938 19898.310 9944.271
1 32768 6 8927.457 8959.487 18589.766 12816.743 9022.445 8964.176 12769.914 17687.027 8982.460
1 32768 7 8999.842 8936.523 17434.290 17626.972 8928.658 8925.062 8991.737 8939.949 8972.201
1 32768 8 31969.860 47330.624 41753.318 37558.045 32150.189 32074.146 36495.364 32432.321 39211.219
1 131072 0 50181.594 51626.125 52366.609 51956.176 50784.809 51722.476 52819.773 51178.110 51312.333
1 131072 1 33732.009 32238.946 31068.051 33272.082 31150.736 31841.548 32632.127 31404.003 33177.795
1 131072 2 26416.279 23971.484 22219.514 25644.394 21296.435 19099.967 22383.412 19065.793 22890.146
1 131072 3 30021.008 29711.285 25089.710 29080.778 47627.622 34862.789 26790.944 47184.217 29205.482
1 131072 4 15404.316 6966.372 6100.732 11362.091 15406.481 15012.228 7353.903 16868.424 7999.989
1 131072 5 19792.181 14425.462 19550.877 14922.358 11910.095 19797.050 12170.224 19303.030 13060.150
1 131072 6 13905.773 8729.384 8089.938 11807.671 9289.017 8990.384 9405.877 9397.601 9690.133
1 131072 7 11458.664 8640.476 9078.201 8953.415 9100.322 9252.939 9189.740 8981.527 11006.472
1 131072 8 32361.226 32184.674 32625.474 32726.053 30894.884 32060.911 31723.065 30898.902 33330.763
1 262144 0 53691.555 53273.307 52606.420 53449.368 54096.917 53439.299 53634.817 53891.431 54807.025
1 262144 1 33144.682 31107.394 33372.551 31458.496 31298.665 34081.766 32009.433 36658.330 30662.866
1 262144 2 22198.203 25282.783 22809.014 26451.053 18865.295 35531.197 21840.649 19216.707 34476.239
1 262144 3 29745.489 43085.948 26390.048 44531.431 32921.192 22878.545 47731.628 25845.122 24409.198
1 262144 4 7307.805 15944.603 7234.497 16720.124 11045.796 6507.898 7386.173 6700.591 6493.751
1 262144 5 13070.550 14050.024 11437.323 11866.592 17928.190 9432.427 15884.331 11742.128 10988.157
1 262144 6 9785.102 9235.145 8436.331 9018.877 9448.919 7764.566 9245.706 8985.184 8297.419
1 262144 7 9277.015 8883.473 9297.272 9021.262 8808.783 9222.232 8990.665 8208.291 8639.433
1 262144 8 31871.374 32595.527 31048.924 32844.657 31791.613 32470.041 31991.579 30716.248 32552.376
1 1048559 0 75263.106 75312.218 75299.805 75262.433 75383.782 75266.620 75346.190 75319.910 75297.929
1 1048559 1 45237.159 45799.568 45706.152 49206.615 45808.003 45976.020 45710.730 45720.277 46566.421
1 1048559 2 33135.464 30236.112 43434.172 30476.676 30892.228 30654.069 36146.274 31011.292 30467.959
1 1048559 3 33102.332 53174.941 36330.923 36374.224 35858.563 55967.700 39403.239 37379.377 35174.944
1 1048559 4 12214.437 8051.155 8080.410 8057.788 20242.348 9457.093 15321.188 10414.376 11799.255
1 1048559 5 16858.224 13396.313 17159.773 22021.500 13434.706 13394.991 17176.623 31729.415 17230.093
1 1048559 6 11037.390 11028.714 11033.182 10983.248 11034.083 11151.314 11082.986 11023.634 11005.890
1 1048559 7 11808.382 11816.257 11812.329 11897.099 11832.126 12590.846 11843.929 11817.199 11831.665
1 1048559 8 46044.239 46730.822 45994.755 45831.227 45984.946 45931.134 45891.581 45896.369 47560.413
```

#### Consistent index scoring through the causal edge

The repeated period-257 input places identical keys in both the
XMX prefix and oneMKL edge. A tiny mismatch can break ties.
Retired the preceding fixture after source and receipt checks.
Use the same build through second sequence and bounds with
12 arms and 12 rotating rounds after warmup. No old samples
included. Modes 9/10/11 change only the edge of 3/5/6 respectively.
Pack the complete keys only and zero-pad the remaining rows to
128 or 256. Reuse the unfused corrected product and existing
causal reducer for the last tile, retaining dead-key semantics.
Require three edge launches and the existing query and prefix
counts. Check 10 and 11 against 9 before selection. Also count
queries with set differences and actual added token IDs on both
rounded datasets. Keep exact ID requirement and all original
safety, error and speed gates. Compare 9/3, 10/5, 11/6 as edge
costs. Require 9, 10 or 11 to beat 0, 8 and 1 in both processes,
10 also over 9, 11 over 10. No adoption without real inputs.
Retire after checked component result.

#### Consistent edge results at aff6de7d22ac7a74560e3f536daba53206b01cb9

B570 fixture 1842232 bytes SHA256
1ede0743147f6d5b63c50c2ec35a424677b32a857464b3aad2f696c7ec1ce96f.
Trace launches 5 6 9 9 7 7 5 5 6 10 8 6. Exact dyadic, pack,
coordinate, correction and fused equality checks passed.
Rounded 33184/262127, affected queries out of 256 then added
token IDs (not ordered-position mismatches) per input.

    0,1,8      0/0    0/0
    2,4       74/803  94/1376
    3,5,6,7   26/388  23/1092
    9,10,11    6/316   1/1004

Modes 9–11 reduced differing positions to 6746 and 1004,
peak 1.43051147e-6. Mixed arithmetic explains part of the
divergence on repeated keys. No XMX promotion. Mode 11
1048559 medians 3674.6/3675.6 us vs 25096.3/25099.2 original.
Mode 1 15326.5/15279.7. Do not extrapolate to model speed.
No cache format changes. Retire /tmp/q4-prefill-index-GmlAT4Jb after recheck.
Fixture tree 12 files 3181503 bytes digest
b2a77940da60b193a9ea6f932e1c60e3c322163fd695eee414d55e3de223f9b1.
Same batch us format, 12 measured rounds.

```
0 32768 0 46728.499 46803.350 47051.217 46701.538 46688.704 46797.479 46778.203 46668.637 46849.386 46682.202 46771.200 46795.505
0 32768 1 32075.712 35369.195 33551.602 31947.931 31914.207 32204.384 31939.475 32121.317 34576.441 31944.384 31936.549 32108.594
0 32768 2 23014.937 22786.115 36161.166 23197.380 23345.900 36418.821 19608.450 22999.268 23265.829 19665.709 23544.614 23566.635
0 32768 3 23200.245 26437.834 48934.184 26825.974 23174.237 48806.393 23196.038 23188.935 27030.489 31830.581 23176.260 23186.380
0 32768 4 12649.204 6298.362 6219.043 8233.037 6374.386 10353.771 6387.290 13022.767 8679.798 15824.804 12911.217 13064.586
0 32768 5 9974.206 9935.673 18937.016 14001.210 9997.750 9937.296 14318.358 9956.311 9968.194 9964.047 10000.645 9931.345
0 32768 6 8946.319 9015.641 26791.860 8950.738 9012.684 13107.808 17627.009 8959.274 8969.282 8993.579 8954.034 8951.790
0 32768 7 9010.801 12718.575 17653.489 8996.103 12945.622 8927.204 22995.500 8951.259 8990.253 18491.958 9008.496 9032.202
0 32768 8 32018.454 32710.307 48562.283 34937.381 32428.847 31815.331 35778.425 31833.917 35887.561 45538.257 31863.551 31827.324
0 32768 9 26554.433 24598.209 26567.999 26761.684 23252.754 23248.637 43435.106 23248.817 27060.095 26523.674 26896.016 26898.762
0 32768 10 10154.335 14030.295 9980.798 10161.669 13899.910 13885.172 10030.622 10030.792 10000.155 9966.732 19650.149 10080.977
0 32768 11 12876.703 9022.013 9014.147 9036.910 9004.810 9070.344 17828.508 9025.439 9081.794 12902.571 18204.777 9003.036
0 131072 0 54941.367 55496.422 55378.460 56574.192 52995.101 54801.153 55869.194 55545.414 50871.090 57459.709 56014.207 58829.599
0 131072 1 32602.584 36707.576 31886.926 33828.984 32633.001 31989.770 32255.370 31830.970 33077.659 33901.289 32519.147 31259.273
0 131072 2 19254.885 34316.813 22559.569 35985.346 22339.975 22378.257 27377.874 22275.203 21967.784 35333.917 22549.830 18677.578
0 131072 3 25804.881 23798.632 26202.801 25568.446 26008.625 26172.664 33466.321 26354.145 25968.249 30603.048 26573.228 26080.840
0 131072 4 6175.000 10203.057 5900.362 7084.733 6289.636 5925.219 15375.818 6278.726 6495.764 10028.317 11494.359 16234.847
0 131072 5 10404.396 11848.986 14585.431 10367.757 10609.532 9552.631 14830.893 15517.826 15913.732 9814.405 15670.063 10104.982
0 131072 6 9276.281 10588.542 8944.906 9306.227 9097.314 8594.016 9060.645 10058.574 10161.197 8887.609 10350.484 13672.932
0 131072 7 10126.152 11562.978 9435.671 8918.236 10249.714 10122.826 9959.457 10295.510 11458.871 10244.825 11281.317 8493.126
0 131072 8 36825.879 37921.702 46026.746 38539.776 37230.621 39352.036 34794.582 36693.308 36173.438 37410.950 36603.719 32891.337
0 131072 9 25409.116 25607.780 27040.429 41224.322 22890.282 42985.228 25177.198 27587.027 47762.967 31092.650 40172.691 26909.311
0 131072 10 13697.307 9296.009 13944.683 10372.676 9609.529 18241.516 9486.998 13984.949 18050.537 14204.843 9901.248 13569.216
0 131072 11 8721.406 10049.337 8943.925 9701.322 7684.833 8342.672 9357.063 9226.497 7701.505 10171.687 8833.928 14508.335
0 262144 0 54595.204 56507.075 58218.979 54390.198 55988.258 58272.650 52897.647 55333.194 57052.452 53141.747 56867.103 53218.932
0 262144 1 31025.193 35360.779 31227.103 33021.092 31066.760 30837.389 32287.169 32382.208 31641.353 35909.471 30982.241 31909.979
0 262144 2 21465.207 18759.051 34481.663 18994.244 34278.099 22129.408 19154.635 18658.531 19025.793 18963.665 22740.579 21427.416
0 262144 3 22543.889 26018.122 23172.513 23229.911 40481.202 24446.763 25954.232 36744.805 24882.644 25379.800 25993.756 24628.044
0 262144 4 5904.460 6395.265 6408.480 5812.357 5924.128 5692.462 6049.373 14947.612 6196.601 5867.922 16110.963 6196.400
0 262144 5 9261.313 9288.123 10102.727 9169.319 11067.986 19127.945 10625.532 9656.928 10677.039 9938.218 18381.880 15287.793
0 262144 6 13581.770 7796.504 8654.320 8467.668 9605.070 8427.773 9028.575 8111.347 9124.174 8570.852 7566.480 10012.528
0 262144 7 10804.048 8594.457 9925.523 9898.863 11033.180 10051.420 10076.548 10152.060 10112.095 9534.507 8357.491 10942.709
0 262144 8 33728.043 32036.988 36876.933 34701.276 39095.041 37138.536 35802.981 34849.916 31499.166 35621.879 32303.680 37226.962
0 262144 9 23237.986 24579.653 25138.617 47972.291 22449.531 25325.078 46122.706 22306.803 26177.803 27263.027 26588.015 29412.575
0 262144 10 9660.795 10770.736 13565.028 17699.185 10681.417 13341.647 17895.124 9127.570 10146.690 18615.650 10050.449 18180.872
0 262144 11 8581.602 9545.157 8921.874 8751.873 9098.366 8949.425 7620.602 8221.104 8774.595 13300.911 9362.623 8943.634
0 1048559 0 75290.721 75291.272 75249.422 75345.113 75281.332 75344.401 75294.136 75273.668 74127.749 75138.802 75287.092 75344.359
0 1048559 1 48119.257 46005.166 48682.447 45862.245 45954.098 54307.841 45692.265 45913.251 62703.123 45855.833 45945.833 46221.090
0 1048559 2 30495.945 30094.649 30198.324 33958.437 46372.276 30395.836 31211.733 30156.375 33708.775 30570.465 31044.658 30353.867
0 1048559 3 36600.032 35820.744 66156.227 36295.257 36360.419 36864.680 35192.119 39341.855 41437.422 35945.698 43238.202 35959.805
0 1048559 4 16016.915 14495.981 8068.726 10482.673 9373.874 10482.954 20163.716 9379.535 8073.204 18701.582 13373.246 8068.045
0 1048559 5 13542.506 13456.804 13469.297 13418.411 22115.662 25836.189 13506.638 17315.821 32393.608 13437.307 13425.655 17722.518
0 1048559 6 15128.122 11016.128 11036.145 11050.712 11004.014 11044.270 10997.041 11107.018 11043.930 12937.876 11050.722 11062.014
0 1048559 7 11806.827 11863.123 11800.926 11836.653 11820.683 12417.416 11912.686 11825.232 11840.660 11831.753 11806.395 11844.498
0 1048559 8 45715.520 47995.093 48191.864 45661.577 45884.908 60501.126 45899.866 46064.967 54671.245 46014.111 46068.012 45719.165
0 1048559 9 36359.559 36659.674 36470.438 37482.763 36524.138 35331.942 36396.899 35010.858 42364.418 35109.885 35062.805 34839.665
0 1048559 10 13427.389 17174.906 16954.151 17616.839 21891.380 13438.960 17175.608 13465.591 17234.418 13407.892 21662.839 13410.136
0 1048559 11 15338.047 11001.821 11000.588 11058.247 11011.649 10996.560 11065.961 11006.069 11027.739 16132.964 11038.910 11019.644
1 32768 0 46718.507 46666.690 46716.713 46714.028 46671.588 46759.734 46715.611 46789.941 46756.858 46788.479 47129.651 46688.972
1 32768 1 32217.406 32259.235 49463.065 32231.092 32150.771 32283.651 32111.717 32183.592 32556.445 32308.127 32885.675 32297.978
1 32768 2 26078.014 26278.321 19704.060 19618.669 19621.814 19604.682 19671.919 19648.585 23482.646 23291.846 27784.357 19655.057
1 32768 3 26686.841 26205.404 26665.470 26196.527 26119.602 26097.971 26587.543 49180.403 26280.435 27035.617 46173.009 26196.456
1 32768 4 13201.874 7274.921 6247.927 6278.745 8845.960 8870.136 8745.030 18353.185 7868.279 6375.948 16473.505 8853.243
1 32768 5 13876.895 16031.843 9975.066 19190.463 9927.436 9973.824 9971.550 10026.163 9971.851 9969.346 19031.543 15602.355
1 32768 6 9021.170 8990.401 8972.699 17474.120 9026.380 8953.533 17536.979 9030.598 9035.638 12751.866 18548.413 10720.019
1 32768 7 8961.077 12818.933 8990.192 17521.159 8980.694 8969.092 18099.948 8992.296 9038.132 8961.487 17846.170 14357.610
1 32768 8 31946.807 32947.190 32862.651 42169.449 32057.095 32166.480 47533.722 32004.055 31993.885 32533.933 40095.904 31998.023
1 32768 9 26379.131 30236.265 26578.125 26677.663 23255.478 26455.445 39656.126 26356.158 26524.495 23305.242 26388.328 26883.510
1 32768 10 13916.370 14143.928 28537.205 10069.133 10030.550 10006.055 19231.249 10538.257 10014.771 14144.529 10019.831 10035.771
1 32768 11 8996.133 9026.731 18280.619 12909.833 9022.001 13033.386 17864.886 9021.360 9010.700 9046.327 9015.740 12714.506
1 131072 0 50467.297 53101.157 50456.647 51804.465 51245.993 51500.953 52429.983 52573.954 51418.367 50382.708 51943.798 53471.084
1 131072 1 33795.198 33396.005 34928.151 34042.213 31120.921 38023.331 34646.020 31209.088 34434.161 36182.072 31718.196 33452.181
1 131072 2 22755.727 22511.747 33495.182 23396.694 18911.237 19573.323 22611.495 18731.798 23339.616 21019.697 22791.634 26738.617
1 131072 3 28623.628 26690.347 27594.229 27729.864 25823.945 24496.224 27086.302 24629.876 27274.948 30185.970 27799.205 26975.714
1 131072 4 6629.125 7611.896 10006.876 10657.151 9688.426 7305.438 7386.081 16756.648 7273.408 6114.876 11455.805 7623.808
1 131072 5 11369.863 11151.131 13653.655 11228.126 9322.578 14253.494 10967.566 14752.354 12720.898 19026.623 14380.783 11658.647
1 131072 6 9136.808 8695.837 7983.806 8698.171 15148.770 8378.389 10545.170 8952.070 9620.990 7934.132 8399.519 8940.778
1 131072 7 9079.290 16376.903 8439.975 8834.579 9408.169 9097.103 9010.980 9034.716 10148.863 9016.572 8600.568 9023.154
1 131072 8 33784.849 36797.783 33610.901 36074.520 34055.758 33690.120 31414.634 33561.037 33985.605 34408.102 32733.708 33356.100
1 131072 9 28508.431 27857.064 27423.738 27829.833 23472.356 27609.508 23246.992 27864.999 26228.798 23913.857 26314.759 37401.800
1 131072 10 12489.873 14124.761 15260.331 11843.556 9434.448 10065.857 9669.881 12077.245 19480.438 10280.281 13877.356 18861.622
1 131072 11 14709.403 8635.624 8097.410 8645.953 7805.280 13593.591 7956.385 8973.982 14645.352 7820.659 11207.338 14480.481
1 262144 0 51365.798 53838.866 52538.517 52900.399 52495.235 52778.598 52767.488 53015.886 52902.923 52466.181 52435.112 51311.546
1 262144 1 34819.717 33952.864 31931.016 33518.256 32711.757 33043.412 33047.329 35988.508 38597.021 35877.839 33721.168 34603.309
1 262144 2 19719.479 20594.495 19187.977 22294.308 19191.654 33916.706 19299.056 21880.608 33773.927 20178.472 35958.762 23246.000
1 262144 3 27568.300 24143.019 26292.106 25377.605 29141.863 37078.992 26306.534 26251.880 38583.325 27236.195 26410.570 27379.264
1 262144 4 6498.138 7291.732 5774.996 6968.584 6716.019 6443.676 10968.237 6284.155 7209.758 6109.586 6988.852 10899.798
1 262144 5 11832.365 12072.727 28781.886 11853.474 11413.526 14819.260 14257.161 12388.341 11668.165 10372.695 12479.001 10982.273
1 262144 6 8585.940 8879.803 8507.503 9017.783 8731.505 8336.009 8371.186 9272.073 8949.796 7869.521 9441.933 8674.386
1 262144 7 8549.492 8924.608 8755.169 8590.639 8901.855 8845.248 8652.596 8956.618 8837.514 8324.468 9025.778 8797.759
1 262144 8 33395.235 31118.696 34381.541 37299.297 33396.145 33781.742 37734.446 33429.278 35621.296 35004.685 33828.390 30742.608
1 262144 9 26812.347 25360.022 24702.683 22269.460 26839.368 27824.422 36432.454 27084.259 27620.167 29392.575 24930.793 25415.395
1 262144 10 14506.751 17850.789 11830.661 18355.720 11166.179 13891.021 10251.126 10377.324 11643.879 13402.261 11500.679 12950.420
1 262144 11 8335.208 8399.729 8722.087 13799.479 8422.222 8168.594 8592.543 10419.453 8651.393 7520.273 8599.396 12411.745
1 1048559 0 75389.352 75396.094 75394.511 75330.159 75428.274 74403.955 75217.908 75258.945 75280.546 75273.532 75314.408 75273.171
1 1048559 1 45795.417 46043.674 54745.272 45793.854 45649.221 50474.298 45542.581 45882.621 46083.179 46072.378 45501.072 45675.560
1 1048559 2 30336.904 27499.140 30724.644 30417.245 34089.661 30145.302 50230.920 30858.867 27506.774 27524.888 30949.347 52640.417
1 1048559 3 34993.013 36197.832 35568.828 62608.020 37837.770 36198.602 36722.039 33138.360 36757.576 35764.225 33081.543 35948.051
1 1048559 4 8084.615 8078.604 8064.989 10420.405 17507.101 8070.630 8079.977 19547.174 12018.604 19435.683 8079.206 10357.386
1 1048559 5 16956.694 16994.465 13369.008 17270.205 13477.352 13402.330 17278.811 17630.454 17310.681 13426.627 13592.228 17283.309
1 1048559 6 10995.678 11001.710 15541.289 11007.480 11072.423 15219.173 12284.516 12741.756 11031.175 11050.180 11054.399 11081.349
1 1048559 7 11818.098 11828.767 11859.275 11969.712 11819.630 11853.403 11831.933 11845.188 11889.552 11882.328 11824.890 11862.941
1 1048559 8 45613.324 45939.769 45571.254 57157.085 45912.918 48014.946 45872.422 46010.180 45768.696 45910.904 46057.880 46129.375
1 1048559 9 36363.554 35575.740 36433.436 36334.549 39493.428 35493.384 36687.974 39395.353 36611.460 65655.619 36713.222 35014.642
1 1048559 10 17456.526 31970.611 17182.299 22195.451 17631.836 13416.988 13438.809 17103.852 17180.756 17227.564 13450.981 13426.667
1 1048559 11 11025.765 11064.578 11012.620 11043.338 11013.923 11023.841 11068.084 15360.729 11028.119 11031.325 10995.698 11000.688
```

### Independent arithmetic replay for rounded index cases

Reopen the aff6de7d22 scoring discrepancy because the corrected
kernel took 3.68 ms against 25.10 ms for the final 256 queries
at 1048559. Also revisit the earlier two Q8_0 seven-row logit
failures with the registered-weight discriminator in G11. Preserve
the failed adoption gates. Separate the inconsistent free G9
continuations from arithmetic comparisons until their first
different state can be isolated.

Run /usr/bin/python3 -IB bench/sycl/q4_index_oracle/replay.py
with committed HEAD, 300 s and 64 KiB stdout cap. Reconstruct
the two stress inputs exactly as stored in binary32. Integer
multiples of 2^-28 give exact products and sums in 2^-56 units.
Check the periodic rank shortcut against a full independent stable
sort. Compare final rounding alone, separate product and sum,
fused dot accumulation, reverse K, pairwise sum, reverse head
addition. Count changed queries and selected token memberships
against exact arithmetic and between isolated changes. The dead
row when live has a 1e9 bonus. No full key can exceed 512 in
this dataset. Preserve the first swapped keys and exact score
gap. Stop on any invariant failure. Host models alone cannot
identify the device reduction tree. Compare actual GPU scores
and IDs before attributing either device path or adopting a fix.

At 601759bda4eab4847415c39bf0364fefedd3fe9f replay.py passed the
rounding and stable sort checks. Each cell gives queries changed
out of 256 and total new members relative to exact scores. Last
column gives the first changed query, removed and added basis
and exact gap in units of 2^-56 for the shorter length.

    mode          peak abs     33184  262127  first
    round-final   4.738472e-7  5/246  1/500   65 204 125 6072195281
    split         2.408340e-6  5/393  1/1004  6 22 34 13495823967
    fma           2.212685e-6  4/333  1/1004  6 22 34 13495823967
    reverse K     2.444264e-6  2/242  1/500   123 174 3 962665174
    tree          9.358585e-7  5/271  0/0     91 52 245 2045663121
    reverse heads 2.576523e-6  5/333  1/1004  6 22 34 13495823967
    split vs fma               3/180  0/0
    split vs tree              6/494  1/1004
    fma vs reverse K           5/449  1/504
    fma vs reverse heads       2/120  0/0

All longer differences start at query 223, basis 255 vs 99,
gap 4572658942 units. Final rounding alone changes membership.
The repeated basis amplifies cutoff effects. No device attribution.

Next repeat unchanged cases, also forming the stored FP16 high
and scaled residual (2048) as in the pinned index_xmx.hpp. Sum
their exact products with and without low times low, apply positive
part per head and compare before and after final FP32 rounding.
Use the same guards and record discrepancies even if they shrink.
Omitting the low product is an approximation outside the order
exception. No timings or model extrapolation.

#### Device audit of the earlier Indexer failures

Run the extended host replay first. For the immediate comparison
with actual B570 scores, use a disposable standalone fixture only.
The script and controller derive from our MIT screen at
aff6de7d22ac7a74560e3f536daba53206b01cb9. Recover its exact test,
admission, reference and XMX source from Git, inserting only the new
host audit after ID readback. Use the original Niko SYCL 3c18849d
01–05 source, patches and safety configuration. No engine rebuild
or user traffic. G11 remains for the model index and QSA audits.
Ordinary and unified references retain the existing hold.

Run bash bench/sycl/q4_index_oracle/screen.sh with build, trace,
check in order against one private /tmp/q4-prefill-index-*/fixture.
One invocation each. Stop on any guard failure including toolchain,
input, forced tail, dispatch, driver and ordered ID checks. Keep
all previous check shapes, 12 modes and split/fused parity limits.
For both rounded cases require the device IDs to match an independent
host partial sort of the actual device scores on every query. Compare
each mode to integer 2^-56 exact scores, bound rank inversions by twice
the peak absolute error plus 1e-14 for double reporting, count changed
queries and new tokens, and count unequal scores for repeated keys
inside and outside the last partial span. Keep first witnesses.
Do not time or promote. Retire private output after verification
against committed inputs and compact evidence. Use anomalies to
select the next arithmetic or layout test.

At e829fee5f37d56dd9abfef81eb3ed47f61e5c774 both replays passed.
Prior host results repeated. Exact accumulation of packed operands
with four vs three products changed 2/152 vs 2/152 at 33184, zero
at 262127. Peak errors 5.72924e-7 vs 6.28826e-7. After FP32 final
rounding 4/197 vs 4/273 and 1/500 vs 1/500, peaks 7.02335e-7 vs
8.11591e-7. Pairwise four vs three differed only after rounding
at 33184 (2/76). Original vs packed four rounded scores changed
3/75 there. First swaps q91 52/245 and q223 255/99 as above.

Device trace launch counts 5 6 9 9 7 7 5 5 6 10 8 6.
All nine check shapes passed. Every device selection agreed
with host ranking of that device's scores. Below are differences
against exact arithmetic (queries/new tokens, unequal scores
among repeated keys, peak score error and worst inversion gap).

    cells  modes       changed  unequal   peak         gap
    33184  0,1,8       4/333        0     2.212685e-6  1.872922e-7
           2,4        74/884    17029     2.956148e-3  1.188963e-3
           3,5,6,7    25/327    13859     2.212685e-6  1.872922e-7
           9,10,11     5/255        0     1.234205e-6  1.872922e-7
    262127 0,1,8       1/1004       0     2.212685e-6  6.345839e-8
           2,4        93/372    21950     2.956148e-3  0
           3,5,6,7    22/88     17857     1.734470e-6  0
           9,10,11     0/0          0     1.234205e-6  0

All nonuniform repeated scores were in the mixed oneMKL edge.
At 33184 q6 mode 0 ranks blocks 22/34 by 3.88347125/3.8834722,
reversing their exact order. Mode 11 ties repeats of those keys
at 3.88347197. At 262127 q223 mode 0 reverses 1026/1127
(5.5695591/5.56956053). All 1004 membership differences there
favor mode 11. This reopens the consistent edge candidate for
quality tests. The shorter case remains mixed. No model claim.

Private /tmp/q4-prefill-index-OCltwvrb generated source SHA256
5984a5ef8078aa82c80403a126cc3a9515e6d787cafe6ec921df3b28faa2eccb,
1858800 byte executable 3fadbfd357eaa981a9474c3f211536db6d175776f654442914b2782d6b826dca.
Reconstructed source, build recipe, dependencies, geometry, executable
and stage hashes verified. Retire after push, 12 files 3075336 bytes
relative fixture list 45f5d7d159923e9d801788793ff5c8f7cb103f36c9a9a9b644b767118712cb9d.

#### Factorial replay of the corrected Indexer dot

Use the device audit recipe above with a third script argument.
Run original, four, reverse, four-reverse in that order, each
with a new temporary build, trace and check. Verify the original
matches the earlier audit. Close and retire each before the next
build. Stop on any existing safety, finite, dispatch, or numerical
guard failure. Preserve incomplete cases. Keep both independent
changes isolated and test their interaction.

Four adds the product of both stored low parts to the two cross
terms, with exact power-of-two factors, before adding to high
times high. Update the analytical cancellation witness to include
the square of its low part. Reverse traverses the same eight
K tiles in reverse while keeping the lane mapping and products.
These are diagnostics. Compare peak absolute error, changed
queries and memberships, worst rank inversion and edge consistency
in modes 9–11 against the exact host oracle. Prefer a candidate
with no increase on either shape and a strict improvement on at
least one of those metrics for subsequent timing. Otherwise keep
the original for further investigation. No whole-model acceptance
on synthetic data. The phase references and G11 consumers remain
unchanged.

Arm original at 856efb51e5b762b0f2609368ccb3a3108bba3efc passed trace and check.
All groups reproduced the prior table, including 9–11.
    audit cells=33184 mode=6 affected=25 added=327 first=6 nonuniform=13859 edge=13859 peak=2.21268512046e-06 gap=1.87292181306e-07
    audit cells=33184 mode=11 affected=5 added=255 first=6 nonuniform=0 edge=0 peak=1.23420506259e-06 gap=1.87292181306e-07
    audit cells=262127 mode=6 affected=22 added=88 first=23 nonuniform=17857 edge=17857 peak=1.73447035579e-06 gap=0
    audit cells=262127 mode=11 affected=0 added=0 first=-1 nonuniform=0 edge=0 peak=1.23420506259e-06 gap=0

Kernel 0294738a276dd65b8b8776a78c562ec3885cc85a751e2e6be0fe297f5f88bac6
source 5984a5ef8078aa82c80403a126cc3a9515e6d787cafe6ec921df3b28faa2eccb
exe {'sha256': '3fadbfd357eaa981a9474c3f211536db6d175776f654442914b2782d6b826dca', 'size': 1858800}
Retire /tmp/q4-prefill-index-ZNQYBs62 after push. Verified against
Git and recipe, 12 3073313 files/bytes, fixture list SHA256
6635f506327ce3ad84cd330f1f2f46ede7075071496ec7a1a4aa22f0a471ee7d.

Arm four at 84647a4bba626d9b547fd130e4e3f1bd4c1ab80b passed trace but failed check.
At 16642 mode 10 index guard or range 0, after mode 9 passed.
The USM border check passed. Live expected score zero, actual
value not retained by original exception. No driver event reported.
Stop before reverse trials. Keep the failure and diagnose before
any speed claim.


Kernel 725404848a35c86c099fec6c53677557e242d83b27e5fdff8694dceba1d52802
source 6aa82c0729f06f5130e2ce33b6062d5765b1295eee43396cf5f97f9e47352445
exe {'sha256': '331dc85356e3b3b76cae6fef4bbe82bcd23d78702ad173ec433db8b681654428', 'size': 1862896}
Retire /tmp/q4-prefill-index-B6wXLHIZ after push. Verified against
Git and recipe, 11 3065912 files/bytes, fixture list SHA256
461e5d573c4207dcb0037dede0e42f232246780b88b1b38582bfd92fc9301408.

#### Diagnose the four-product range failure

In-order queue, waited host inputs/readbacks and buffer borders,
prefix of 4096 full keys and a separately allocated padded scratch
span fit the recorded extents. Mode 10 stores all complete prefix
scores with the fused kernel. A nonnegative sum on zero data cannot
explain a range failure. Use a failure-only readback and report the
two hex floats, untouched live cells, padding corruption, negatives,
nonfinites and bit changes. Keep the exception. One fresh four
build, trace, check, unchanged gates. Stop on failure. On a pass
retain the intermittent failure and withhold four from timing.
Then run the independent reverse case with the same reporting,
and only if both complete, the combination for attribution.

Arm four at 92c37d48f728ccc5d4ec61e7b8a529a30c4e71d7 passed trace and check.
Failure-only logging build. First failure did not reproduce and remains unresolved. Modes 9–11 agree but regress both lengths. No timing.
    audit cells=33184 mode=6 affected=28 added=405 first=6 nonuniform=13763 edge=13763 peak=2.21268512046e-06 gap=2.05147880433e-07
    audit cells=33184 mode=11 affected=5 added=321 first=6 nonuniform=0 edge=0 peak=1.26637722087e-06 gap=2.05147880433e-07
    audit cells=262127 mode=6 affected=19 added=572 first=26 nonuniform=17785 edge=17785 peak=1.73447035579e-06 gap=6.34583905146e-08
    audit cells=262127 mode=11 affected=1 added=500 first=223 nonuniform=0 edge=0 peak=1.26637722087e-06 gap=6.34583905146e-08

Kernel 725404848a35c86c099fec6c53677557e242d83b27e5fdff8694dceba1d52802
source c2d6fd74bd5d84c14b1e67a8c743acc81e33137023fdfeafb7fbe0e48530f9cb
exe {'sha256': 'fc535be6e22ba7c694699263b765c58a6891c103b05013c8e16637a343da5dab', 'size': 1863000}
Retire /tmp/q4-prefill-index-pkvvowct after push. Verified against
Git and recipe, 12 3081711 files/bytes, fixture list SHA256
8fd228ba47022493dd70fb22ad225b8126967846f393a38312e25de4b07f52b2.

Arm reverse at 81f51208138f77b7587d8d01ccf9342ec5738d65 passed trace and check.
Mode 11 reduces short-case inversions and changes but raises peak error. Retirement verification first requested four in error. Verified the actual reverse variant with original hashes unchanged.
    audit cells=33184 mode=6 affected=26 added=233 first=31 nonuniform=13879 edge=13879 peak=2.21268512046e-06 gap=2.83892787195e-08
    audit cells=33184 mode=11 affected=3 added=146 first=91 nonuniform=0 edge=0 peak=1.46062386808e-06 gap=2.83892787195e-08
    audit cells=262127 mode=6 affected=26 added=104 first=26 nonuniform=17871 edge=17871 peak=1.73447035579e-06 gap=0
    audit cells=262127 mode=11 affected=0 added=0 first=-1 nonuniform=0 edge=0 peak=1.46062386808e-06 gap=0

Kernel bdc4f46d33dadbd34bdae27f8e4dd60fbd757f1a75ceae5762f2807e28b2555c
source 0e155ab6c5a3346b0eff217123d796ea2d3953c9b3c67e3132730d1f2bdf293d
exe {'sha256': 'da8bf387e48784c9574e449bd02b6f429db67a1b37692155b9cbd5f89f32cbdd', 'size': 1858904}
Retire /tmp/q4-prefill-index-ymnYsW3g after push. Verified against
Git and recipe, 12 3076629 files/bytes, fixture list SHA256
891927d9b250fe3a5502e22c9989abf902f03b034edf6145f6569ba5cb0523f2.

Arm four-reverse at 6cb83541372790b8c2d46908179681ea639e3f3d passed trace and check.
Mode 11 still has greater peak error and short-case membership loss than original. No variant meets all criteria. Keep the original consistent edge for real-model score and quality checks only. No timing for these variants.
    audit cells=33184 mode=6 affected=28 added=356 first=31 nonuniform=13770 edge=13770 peak=2.21268512046e-06 gap=8.42686376373e-08
    audit cells=33184 mode=11 affected=5 added=272 first=65 nonuniform=0 edge=0 peak=1.31846926976e-06 gap=8.42686376373e-08
    audit cells=262127 mode=6 affected=23 added=92 first=26 nonuniform=17847 edge=17847 peak=1.73447035579e-06 gap=0
    audit cells=262127 mode=11 affected=0 added=0 first=-1 nonuniform=0 edge=0 peak=1.31846926976e-06 gap=0

Kernel ddd24bb9a86e0acf9a23526524d4fd91744bb70c898cd6cc27ed8bbffff235e9
source c2d6fd74bd5d84c14b1e67a8c743acc81e33137023fdfeafb7fbe0e48530f9cb
exe {'sha256': '5649175a07d656e585775358a8d132e0c5380e9016bdac50c2976dd88ffe2917', 'size': 1863000}
Retire /tmp/q4-prefill-index-vRifEPyt after push. Verified against
Git and recipe, 12 3081275 files/bytes, fixture list SHA256
0acd420b05254dbda141dd2874345f8a1064aacf2e4dfda130f16947876c8cab.

### G11 Q8 head and FP32 Indexer results

Retain the original trials through 35adc98bf2. The 4096 tile failed both prefill comparisons. The seven-row decode head passed component gates only. The controller changes apply to the isolated G11 fixture and remain there for QSA checks. No default inference change. The XMX hold below permits subsequent independent checks under the revised numerical policy.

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

### Qwen4 G12 B570 telemetry

Diagnostic controller and build inputs remain together on the isolated trial
at 1b92468930285571bea06b6a6a532009b6298667. No production route change.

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

### Qwen4 G12 QSA safety hold

Keep the G12 trial out of production. The small isolated check passed, but the long model audit stopped.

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

### Qwen4 B570 prefill attention checks

Source and tests at 6b10ed09986a1e60f76c06eaa89c973f9283c7ac on feature/sycl.
The isolated trial uses Niko source and local changes only. No production changes.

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

### Qwen4 G13 repaired prefill measurements

Patch 32 and trial controllers stay isolated at 46878e3ff20a4afcf631f08f01eb1857cccd4669.
No production adoption. G12 fault remains unresolved.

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

### Qwen4 G13 sustained generation and fixed quality

Trial at d7908dea4a5b1ee3dffcbedddff7f0aa1d21f1a2. Keep the original test controllers in trial history. No runtime adoption. The same G13 build remains needed for separate decode and precision checks.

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

### Qwen4 G14 eager diagnostics and exact QSA generation

Measured trial 9214abf507ae1cc47c96f5e24059be787092806f. Fixture and controller sources remain in trial history for follow-up. No production selection. Retain G14 for code divergence and service investigation.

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

### G14 natural code diagnostics and clean crossover

Trial d6dfc338126b4e5f697a313a725e0715ffa10e19. Preserve the instrumented controllers in trial history for reuse. Hold deployment. G14 remains the comparison build for resource checks and exact selection.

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

### Qwen4 G14 resource intervals

Trial 326c458c3552d82a5a6942446e6f010958376a27 retains the diagnostic controllers and tests. Preserve adaptive placement and both production phases unchanged. Keep G14 for exchange timing and the isolated prefill E comparison.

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
    memory.read.bandwidth (kB/s)      36357049.215/53077095.888/80193298.017  44978742.822/74691223.816/99023063.222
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

### Qwen4 G15 exchange completion waits

Trial dc2ee284b099127d00be8ae6a23b147ee4d53bc8 retains patch 33 and its diagnostic controllers. No production prefill or decode changes. Keep G15 for placement divergence, overlap analysis and isolated prefill E.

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

### Qwen4 G16 placement and transfer analysis

Trial 3faa7cb3be69b20b847d9e1a7ad381a81ff26770 retains the diagnostic sources and receipts. Keep production prefill and decode unchanged pending expert replay and end-to-end tests.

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

### Qwen4 G16 CPU scheduling and weight demand

Trial b80472cadec25425fc0c69f22c744f862c024575 preserves the diagnostic controllers. Both decode pairs favor existing scheduling. No prefill or decode implementation change.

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

### Qwen4 G16 expert capacity and distribution checks

Trial 91ad0423beb29a1680d1cdcab668f5e232ec344d retains local measurement controllers. No production change. Increased capacity requires decode isolation and further numerical validation.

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
