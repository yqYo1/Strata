# Hardware resources in prefill tuning

Measure which resource limits the dependency path before selecting an optimization.
Stage times alone do not identify PCIe, RAM, VRAM, matrix arithmetic, local memory,
synchronization or CPU submission as the limiting resource.

Measure the engine process across all threads, including helpers. Take monotonic
wall and process user/system CPU snapshots at request phase boundaries (Linux
`getrusage(RUSAGE_SELF)`). Keep prefill body, restoration of decode placement,
other handoff work and decode disjoint. Reconcile against the original timers
and state which intervals they include. Validate coverage and observer cost
against matched controls. Flag missing counters rather than substituting zero.

Divide user plus system CPU time by elapsed time for average cores scheduled.
This includes polling and parallel work. Never subtract it from wall time to
estimate waiting. Compare identical work and placement with per-thread runnable
delay, CPU inside GPU waits, context switches and concurrent system load before
assigning a slowdown to another application. Keep slower samples in the record.
Do not feed one phase's counters into the other phase's tuning decisions.

For each fixed long-input case, record source/binary/runtime/driver, actual tokens,
chunk/context, precision, KV format, placement and effective pre-exec environment.
Use the official benchmark workload and keep instrumented profiles separate from
repeated clean speed samples. Tiny runs are numerical/collector safety gates.

Check `xpu-smi` as the invoking user after driver or permission changes.
Match the GPU by PCI address and model. Record version, counter names,
units, interval, duration and which counters returned usable values.
Keep missing, unsupported and permission-denied metrics distinct from zero.
Run the sampler as a bounded external process in an owned diagnostic
session. Preserve the engine's Sysman and queue settings. Compare
observer overhead against a matched unobserved workload. Align samples
with known request boundaries and exclude transitions. Device-wide
samples include other clients. They cannot attribute a single kernel
or establish XMX saturation from GPU busy time alone.

On the local 2.4.0 build, EU Active and Stall use a short observation
window (100 ms requested per tick). Idle is the residual. See Intel's
[sampling constants](https://github.com/intel/xpumanager/blob/v2.4.0/hal/core/metric.h)
and [calculation](https://github.com/intel/xpumanager/blob/v2.4.0/hal/core/metric.cpp).
Treat unavailable EU values as unknown and the unsupported fan reading
as expected. Compare identical queries as user and administrator before
attributing missing values to privilege. If the owner confirms success
and installs a root-owned fixed sampler, verify its identity and arguments
before using it in isolation. Never allow arbitrary dump parameters,
including output paths. Keep ordinary counters unprivileged. Validate
sample timing, overhead and fault-free teardown before use. High Active
can include polling. High Stall does not identify the stalled instruction.
Check parallelism and host dependencies when Idle is high.

On this B570, check that the invoking user can read the device's
`/sys/class/intel_pmt/telem*/telem` files. Match the resolved paths to
the BDF. Repeat the capability check after permission changes. In the
[G12 comparison](QWEN4_ARC.md#qwen4-g12-b570-telemetry), PMT access
enabled VRAM read/write rates and utilization, PCIe RX/TX, GPU temperature
and power. EU fields were missing then. The later
[G18 check](QWEN4_ARC.md#g18-b570-telemetry-at-6aeb6ab453)
returned all three EU fields as the ordinary user during idle,
prefill and decode on the same B570. Continue using the unprivileged
sampler. No special sudoers rule is needed. A zero copy-engine reading
coexisted with measurable PCIe traffic. For the exact external sampler
and its tests, use `bench/sycl/q4_dflash2/gpu_probe.py` and
`test_gpu_probe.py` with the matching trial tree at
`5a0f8a65e03a07939cacf5455877798f9ce414fd` on `feature/sycl`.

Check startup values observed inside the executable as well as the initial
environment supplied before exec. `/proc/PID/environ` records the initial exec
region and does not generally reflect later environment changes; matching it
alone does not prove the current process environment stayed unchanged. See the
[Linux environment documentation](https://man7.org/linux/man-pages/man5/proc_pid_environ.5.html).
If startup adds a runtime control, identify the observed value and supply it
before exec for the next qualified run; do not attribute its origin without evidence.

| Resource | Application evidence | Capacity comparison and limits |
| --- | --- | --- |
| PCIe | Copy direction, requested bytes, intervals, dependencies and copy/compute overlap | Measure both directions with matching sizes/allocation types. Requested bytes are not wire traffic; topology is not attained bandwidth. A fast busy copy can occupy a small fraction of the request. |
| RAM | Staging/packing bytes when source-proved, CPU time, measured memory traffic and data access pattern | Match single/multiple threads and streaming versus gather/copy. Separate logical read/write accounting from physical traffic. |
| VRAM/cache | Per-kernel physical read/write/cache counters when available, plus copy measurements | A logical device-copy roof is operation-specific. Do not infer kernel DRAM saturation from source load counts or copy bandwidth. |
| GPU arithmetic | Actual kernel work, dimensions, datatype/accumulation, supported arithmetic activity counters | Compare matching kernels/shapes. Large GEMM throughput and vendor peak are not utilization measurements for a tiled attention kernel. |
| SLM/registers/synchronization | Actual supported stall/occupancy/conflict counters or controlled component comparisons | Compiled SLM/register metadata and barrier counts do not measure occupancy or barrier wait. |
| CPU/control | Issuing-thread CPU time inside waits versus outside waits, submission/packing/grouping, other threads, observed command gaps | Completion polling can saturate one core. Gaps are not proof of hardware idle or CPU causality; check library fallback explicitly. |

Calculate service sums and interval unions separately; report overlapping work
and uncovered intervals. Name exact observed windows. An attention envelope is
not the whole prefill, and startup/decode/teardown must not silently enter its
utilization denominator. Do not bridge unrelated host/device clocks by assumption.

Call a compute-command interval union **command coverage**, never arithmetic
utilization. A command can spend its execution time on gathers, memory waits,
barriers, reductions or poorly filled matrix tiles. For example, the recorded
77.31% covers compute commands in a 94.945-second attention envelope; it does
not mean 77.31% of the GPU's FLOP capacity, or of the whole prefill. Multiplying
a resident model's tok/s by that fraction does not predict this engine's speed.

Keep measured resident-model results as hardware references. Record actual input
length, weight quantization, KV formats, flash attention, batch/microbatch,
warmup and timed boundaries. Active parameter counts alone do not account for
recurrent/attention work, routing, hyper-connections or matrix shapes. Such
differences are hypotheses to quantify, not evidence that a slower implementation
has reached its hardware limit. Preserve supplied results as user observations
until reproduced; do not invent their individual samples from a mean and spread.

Measure resource capacities for the operations actually used. Label older-stack
or different-shape figures as references. Use controlled changes to distinguish
competing explanations: lower bytes, better overlap, fewer submissions or better
arithmetic should predict a measured dependency-path change. Record uncertainty;
"GPU compute commands dominate" does not identify the resource inside kernels.

Recheck capacity when an unchanged binary becomes slower. Keep allocation type,
sizes, repetitions, CPU affinity and effective environment explicit, and compare
with the telemetry observer disabled. A difference across measurement dates is
not a source regression by itself. Read PCIe link metadata during the relevant
work, but reconcile it with attained copy bytes/time; a contradictory sysfs field
is not a usable performance ceiling. Keep the contradictory observations.
Capture the endpoint and every parent bridge, with PCI addresses, rather than
reading only the endpoint's link fields. Keep idle topology snapshots separate
from link samples taken during copies. An encoding-adjusted estimate from an
upstream link is still a theoretical link estimate, not a measured payload roof.

Do not declare counters unavailable solely from a policy file. Test bounded
capability enumeration without changing permissions, then separately qualify
activation/collection and interpretation. Conversely, enumeration does not prove
collection works. Preserve API failures and stop before unqualified model runs.

The December 3 host inventory finds VTune 2026.6.0 and its
`gpu-hotspots` characterization presets for global memory accesses
and extended compute. Xe observation policy is 1 and
`perf_event_paranoid` is 4. The exposed Xe PMU events cover engine ticks,
frequency and C6 residency. Verify collection on an isolated known-work
fixture before attributing GDDR traffic or execution-unit activity.
For a VTune characterization check, disable
`dump-compute-task-binaries` and use the existing safe runtime envelope.
[Intel GPU analysis setup](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2025-1/set-up-system-gpu-analysis.html) · [Intel GPU Hotspots characterization](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/gpu-compute-media-hotspots-analysis.html)

The installed 2026.6 help confirms `gpu-profiling-mode=characterization`,
`characterization-mode=global-memory-accesses` and
`dump-compute-task-binaries=false`. For a first capability check, recover
the retained `sycl_profile_compat_window` fixture from its exact build
receipt. Run the ordinary control and a separate VTune process with
collection active from launch under the same safety settings. Require
the fixture's full checked replay sequence and collection through normal
exit. Inspect the actual observations before selecting a longer known-work
case for bandwidth or compute metrics. The short control establishes
collector coexistence and coverage. Sustained rates require a longer
calibration. Preserve the separate Level Zero query-pool refusal recorded in
[the metric inventory](../bench/results/2026-10-15-pr6-recovery-audit/metric-inventory-current.json).

The [VTune fixture controller](../bench/profile_compat_vtune.py) pins
the retained ordinary graph fixture, the installed VTune launcher, the
interpreter and the runtime. Use its `prepare`, `direct` and `vtune`
stages under the existing measurement lock. Commit the exact compact
plan and then the direct result before starting the collector. Run
characterization from application launch because Level Zero does not
support the attach target. Pin the native validation preload at the final
fixture exec and check its startup evidence before releasing the runtime
gate. Both arms must complete guarded replay and teardown with no new Xe
faults. The computing-task report qualifies replay coverage when it
contains four instances of each named fixture kernel. Keep metric-column
presence separate from counter calibration. The collector uses a 24 MB
data limit, with a 96 MiB total budget for the two arms and the report.
[Intel GPU Compute/Media Hotspots](https://www.intel.com/content/www/us/en/docs/vtune-profiler/user-guide/2026-1/gpu-compute-media-hotspots-analysis.html) ·
[Intel VTune GPU CLI examples](https://www.intel.com/content/www/us/en/docs/vtune-profiler/cookbook/2025-4/profiling-gpu-from-cli.html)

Keep numerical/lifetime/fault gates, physical262144 and RESTORE requirements.
Serialize builds/tests/GPU/cleanup, fix provider controls before native exec,
and follow [artifact retention](ARTIFACT_RETENTION.md). Commit compact evidence
and all samples used by decisions; retain large captures only for a named current
question with a finite budget and review point.

## Collection through the production graph adapter

The selected decode configuration sets `STRATA_SYCL_VERIFY_NATIVE_CAPTURE=0`.
Its ordinary compatibility graph uses `cudaStreamBeginCapture`, unprofiled
`cudaGraphInstantiate` and `graph_launch_with_completion` from the SYCL backend.
An SDK-only `command_graph` collection pass does not cover these wrappers.
[profile_compat_window.cpp](../tests/sycl/profile_compat_window.cpp) exercises
that adapter, its kernel submission hooks and checked completion/retirement,
with two named integer kernels and guarded allocations. It requires an external
owner to acknowledge each gate; its source alone establishes no collector result.
The manual `sycl_profile_compat_window` CMake target links the production
`strata_sycl_runtime`; it is excluded from the default build and from CTest.
Its controlled build recipe, compiler-input census and execution owner must be
committed before running it. Do not reuse an older SDK fixture's qualification.
[build_compat_profile.py](../tools/sycl/build_compat_profile.py) prepares and
builds only this target from the selected engine's configure recipe. It requires
the frozen six-process comparison to close and the original measured child
revision to be reachable from the pushed primary. It verifies the21runtime
sources against that build, then checks the four actual translation units and
compiler/link inputs. It performs no device work. The fixture-only build at
source `f4f83be4f` produces ELF `5046a535…`; its four translation units cover
711 actual compiler inputs and 24 external link inputs, with zero uncovered
inputs. The earlier preflight refusal remains failed at `7b8f50629`. A new
reviewed source audit proves that three Python-only changes leave the collector's
generated native files, 460 compiler dependencies, recipe and ELFs unchanged.
[profile_compat.py](../tools/sycl/profile_compat.py) controls the three cases in
separate processes,with a result commit between them. Its prepared host controls
in`tools/sycl/test_profile_compat.py`reject missing post-window copies,wrong
kernel inventories,unobserved replays and ambiguous/boundary-crossing instances.
The device controller requires all five host controls to pass without skips,
with their original committed source/plan recoverable and unchanged. The
device controller requires `compat_profile_window_host_v2`. Its
620-input plan at`4e5d7074d`passes all five controls with zero skips,normal0
and closed ownership at source`65b6b6349`. V1remains available in Git history;
the active proof is V2. This qualifies the host reader, not a new collector
device result. The selected-native reader recovers its original841
project inputs from the pushed primary and checks the original1461-compiler/
29-link census,SDK and same-build ELFs. It no longer needs the integrated child
checkout or the ended f633 fallback binaries. The fixture build instead retains
the selected90f binary and both independent phase guards. Admission now passes
before and after physical retirement of the old checkout/build and private
cohort root,including the production-adapter build-basis check.

Qualify direct execution, fully active graph construction/collection, and then
paused construction as separate cases. Keep the original paused-construction
SDK failure intact. The clean replay window contains six named kernel instances
and three readbacks. A subsequent replay adds two named instances and one
readback; the initial upload precedes the window. Verify native flow identities,
clock bounds, exact instance counts, numerical/guard results, normal exit, owner
closure and fresh faults. Keep collection active through native exit/flush.
The direct case passes at `e2ccc46a6`, and the active-before-construction case
passes at `44b5fac45`: all eight named instances and five copies are retained,
with six kernels/three readbacks in the inner window and two kernels/one
readback after it. The paused-construction case remains failed at `4d1528859`:
native guarded execution and normal exit0 pass, but the timeline contains only
four readbacks and no kernels. All three owners close with quiet validation
and no fresh GPU fault. Do not use this failed mode for model attribution.
[profile_compat_exec.py](../tools/sycl/profile_compat_exec.py) prepares a separate
active-from-exec control using the existing aggregate launcher with explicit
host/call logging. At controller source `6aa32694f`, all three CPU controls pass
with zero skips. Its same-ELF device process also passes: eight kernels/five
copies, unique native joins, contained clocks, normal0, quiet validation,
closed ownership and no fresh fault. `compat_profile_exec_v1` records this
separate pass; the three-case V1 and paused construction remain failed.
The model screen in `dflash2_device_service_v2` is now closed: three fresh
90f processes, each with one short thinking warmup and two exact32769-input,
24-output requests. All native/benchmark exits are0, owners close, validation
is quiet, no fresh fault occurs and all15final model hashes match. The626-input
controller is `66313f4f2`; its20CPU controls pass without skips.
Against the median of the two bracketing references, profile/reference prompt
ratios are1.066501/1.099303, clientTTFT1.070085/1.101877 and decode
1.516427/1.515178. Both decode ratios fail the declared<=1.5observer screen;
the cohort remains `passed=false`. Do not promote these observed services into
representative unprofiled attribution, clean speed or sustained TG.

The two guarded profile windows observe Q6-column service292.242/294.660ms
and mapped-row-copy service186.532/215.580ms. These sums select questions,
not hardware saturation or critical-path costs. The unprofiled caller ledgers
instead retain roughly0.96–1.02s in the CPU-pool wrapper and0.95–1.08s nested
native waits per24-output request; pool time includes scheduling/waits and the
wait thread's CPU time is not expert arithmetic. Mapped host-memory reads are
not counted by explicit copy-command payloads. Keep PCIe/RAM traffic and
complete device coverage unknown. The row-uniform-copy component is a bounded
next hypothesis. Its separately owned direct-entry screen now passes five CPU
controls,716compiler/24link input checks,80+1120guarded numerical cases and
600timing samples in three fresh processes. No host-USM cell improves in all
three;the only repeated win uses device input. Keep production unchanged and
model admission false. The next graph-replay comparison needs its own plan;
the direct-entry result does not settle that different dependency path.
An unprofiled completion must expose no graph timestamps. These checks do not
measure kernel arithmetic utilization, physical traffic, a lossless pause with
pending work, model observer overhead or inference performance. Requalify the
current collector/provider inputs before execution, preserve the owned launcher's
`ZES_ENABLE_SYSMAN=0` policy, and serialize this work after the frozen model cohort.

### DFlash2 decode time budget

The closed V2 request-clock bracket at `e26315def2` has two unobserved
controls and one observed process using the same 33,217-token code prompt.
The [request-clock controller](../bench/sycl/dflash2_v2_decode_clocks.py)
checks the native footer against the client journal.
The caller ledger conserves the observed request wall time. Its 4,111 outputs
use 1,345 verifier windows, or 3.057 outputs per window. The caller spends
152.19 of its 327.28 CPU seconds inside native completion waits (46.50%).

| Disjoint caller wall interval | ms per window |
| --- | ---: |
| GPU layer completion | 106.115 |
| Expert pool wrapper | 110.293 |
| All other caller intervals | 35.370 |
| Total | 251.778 |

At this yield, 70 tok/s gives the whole window 43.664 ms. A sensitivity
calculation replaces the sum of the first two intervals with their maximum,
keeping their durations fixed. Perfect overlap at the recorded yield gives
20.98 tok/s with the other intervals unchanged and 27.71 tok/s with those
intervals entirely removed. The calculation assumes overlap even for intervals
whose dependencies may forbid it. Use it to prioritize cutting service time
and increasing useful verifier yield together.

The width-clock build at `7c3c01b25` retains an inline native PCIe
projection with `--pcie-frac 0` and the separate launch disabled. Both
96K requests report zero expert copies and staged groups. The inline
projection still records five SYCL commands per layer: a three-plane
scratch clear, Gate/Up, SwiGLU, quantization and Down. With count zero
the projection kernels skip their weight reads, while the clear and
epilogue use the full width-dependent scratch geometry.

| Request in `dflash2_decode_width_clocks_v1` | Verifier windows | Verified rows | Source command count | Requested scratch clear |
| --- | ---: | ---: | ---: | ---: |
| 96K code | 1,024 | 3,272 | 245,760 | 12.062 GB |
| 96K prose | 5,177 | 10,041 | 1,242,480 | 37.015 GB |

The counts use all 48 layers and `10 × 640 × 4 × 3` clear bytes per
verified row per layer. The [same-image comparison](https://github.com/yqYo1/Strata/blob/448cd29c2/bench/sycl/decode_empty_pcie.py)
uses the retained dual-image executable in JIT mode and the two original
96K workloads with thinking. Two opposite-order pairs compare inline
capture with the existing separate-launch selector. Verify zero copies
and zero separate replays through every request, and require matched
work before screening decode. Keep PP and TTFT measurements because the
selector also changes prompt capture. A repeatable decode gain advances a
decode-only implementation. The transfer-adding trial has separate inputs.
Provider execution counts, VRAM traffic and elapsed-time savings require
runtime observation.

The [closed four-process screen](https://github.com/yqYo1/Strata/commit/e708a043701d019888dca020f6789516293767ac)
finds zero copies and zero separate replays in all four processes. The two code
pairs match prefill geometry, output, draft accounting and expert work.
Separating the empty graph raises code decode from 15.937 to 16.193 tok/s
and from 16.000 to 16.170 tok/s, gains of 1.61% and 1.06%. The matched prose
pair gains 1.13%, and its other pair fails the same-work rule with 8,618
and 7,412 outputs. A single out-of-band `smaps_rollup` read overlapped the
first separate prose request. Its timing effect is unmeasured. All four
owners exit normally with no fresh Xe faults. Only code qualifies a
decode-specific trial. The screen selector affects prompt capture, so
measure prefill preservation on the phase-local implementation.

A decode-only omission needs the effective request-level PCIe share.
The server accepts a `pcie_frac` override and assigns it to the expert
dispatcher after parsing each request. Include the selected copy policy
in any captured graph identity that can survive a request. Compare
zero-share, positive-share and zero-share requests in one process and
check the executed graph and expert counts for each. Keep the phase's
existing copy behavior for requests whose planner can stage an expert.
[Serving PCIe share selection](../src/program/generate.cpp)

The candidate `STRATA_SYCL_DECODE_OMIT_EMPTY_PCIE` omits the projection
only for stock, unsplit spec4 DFlash2 decode with a local
zero-share expert plan. Both speed arms retain the tested ordinary Arena
copy capability. A policy change drains the commit, compute and copy
owners, then retires all cached decode widths. Prompt and commit graphs
keep their handles. The optional receipt counts completed omitted
windows, and a staged group under the omission policy fails before the
combine graph can read it. Require actual positive-share copies and
reentry into the zero-share route in the same serving process before a
speed comparison. Use the existing thinking-enabled short prompt and
per-request `pcie_frac` values `0`, `0.25`, `0`, with prefix reuse
disabled. Bind the decode omission counts and completed copy counts to
each request. Require the prompt graph capture to stay reusable across
both transitions. The five candidate source edits at `8efc65112`
project and reverse exactly against the measured dual-image source.
The [candidate build](https://github.com/yqYo1/Strata/blob/448cd29c2/bench/dflash2_decode_empty_pcie_build.py) admits
only the measured donor and the reversible five-file decode policy delta.
An initial preparation attempt stopped before materializing source because
the old reader required the retired coherent binaries. Use the existing
historical foundation reader with the identical committed proof and live
compiler inputs for both diagnostic builds.
The first host fixture exited with an empty owned session, but its supervisor
charged the whole engine build directory to the 2 MiB fixture output limit.
That attempt did not capture stdout. Preserve the failed observation and run
the same hashed binary under a dedicated output root.
Run the host fixture and the [same-process transition](https://github.com/yqYo1/Strata/blob/448cd29c2/bench/sycl/dflash2_decode_empty_pcie_transition.py)
before the model speed comparison. Keep the dual-image stock decode reference and the primary mode-16
prefill fallback through this candidate's trial. Review all three generations
at the first failed gate or trial closure before building the rank observer.
Prose and agent-session validation remain open.

The isolated host fixture passes. The first three-request native case exits
normally with no fresh Xe fault and reproduces all 32 output IDs and draft
counts on each request. The zero-share requests omit 10 of 10 windows each.
The positive share omits none and completes 2,218 expert copies totaling
4,550,169,600 bytes, with matching submission and dispatch counts. The
prompt captures appear only in the first request. The controller rejects
the run because it requires a short-prefill route marker that is emitted
only with `STRATA_TRACE`. Preserve the failed gate and repeat the same case
with tracing under a separate receipt before advancing to speed measurements.

The traced case passes with the same executable and requests. It confirms
the short cache-window prefill on all three requests and captures the prompt
widths one and four only on the first. Decode captures widths one, two and
four each time. Effective shares are 0, 64 and 0 of 256. The two zero-share
requests omit all ten windows with zero copies, and the middle request
completes all 2,218 copies without omitting a window. All output and draft
counts match, the 15 model asset hashes pass, and the owner exits without a
fresh Xe fault. This permits the same-executable clean speed comparison.
The [speed comparison](https://github.com/yqYo1/Strata/blob/448cd29c2/bench/sycl/dflash2_decode_empty_pcie_speed.py)
uses the original 96K code and prose inputs in two opposite-order pairs.
The reference keeps the inline decode projection; the candidate omits it.
Both use inline prompt capture, the same JIT prefill, ordinary Arena copy
capability and fixed expert placement. Require matching native work and
two decode gains per workload. Prefill and TTFT paired medians must be at
most the reference, with no individual pair more than 2% slower. The
previous inline code samples differed by about 1.4% in prefill time. Keep
the screening outcome separate from full context, RESTORE and agent checks.

All four processes close normally at `448cd29c2`, with matching final
model assets and no fresh Xe faults. In both pairs, input, output, reasoning,
draft counts, prefill work and CPU expert work match. The candidate omits
all 1,024 code and 5,177 prose windows in each process. Both policies submit
zero expert copies for those requests.

| Workload | Inline first pair (tok/s) | Omit first pair (tok/s) | Inline reverse pair (tok/s) | Omit reverse pair (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Code, 3,195 outputs | 16.1274 | 12.5114 | 13.6599 | 13.3986 |
| Prose, 8,618 outputs | 11.1845 | 8.2420 | 9.9328 | 10.4025 |

Neither workload passes the repeated decode gain or prefill preservation
gate. In the reverse code pair, prefill time rises 4.01% and client TTFT
rises 4.02%. Inline decode rates differ between fresh processes with the
same observed work. Preserve each pair's measured difference and keep the
stock projection. The next comparison captures the prompt's expert ranking
and its following decode route. [Original result](https://github.com/yqYo1/Strata/commit/448cd29c2).

The removal restores the five affected verifier, serving and fixture files
to their exact bytes from `91baea9e6`. The original native source
`8efc65112`, projected build inputs `292363ad2`, four controllers and
compact results remain in Git. The recovery audit reconstructed 1,328
project files and the exact recipe and checked 1,477 compiler inputs,
142 objects and all 13 candidate executables. It matched the four speed
and three diagnostic outcomes to their original receipts. The first
host observation retains its failed budget result and reaped owner.

The audited scopes below were removed under the measurement lock. All five
sealed root receipts and the 23 executables in the retained prefill and
decode generations match their pre-removal hashes. The inventories cover
sorted paths relative to each root, file kinds, sizes, content hashes and
symlink targets.

| Root | Paths | Files | Bytes | Inventory SHA-256 | Retained record SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| `dflash2-decode-omit-empty-pcie-native-v1` | `build`, `cache`, `host`, `host_ownership.json`, `owned`, `ownership.json`, `source`, `tmp` | 1534 | 227456873 | `b3b72deebc829e3cffe248cfcce51d11c347af529a51d1b6b5514cb0933b23a1` | `89c2e838102b147c014fdf477d1724659a3f01d930a30a275d9aefdbb44fbeef` |
| `dflash2-decode-empty-pcie-speed-v1` | `0`, `1`, `2`, `3`, `host` | 292 | 60544851 | `c748e0aebb4ae44e79b5c6433cb2f7ebe1aee84701eff0cc38c68939461aaa08` | `a4f9f703e017d5fcfe1c8d93790fd63caa89d52b11dbe0989f0c4bf664e486a2` |
| `dflash2-decode-empty-pcie-host-v2` | `execution.json`, `owned`, `plan.json` | 4 | 5057 | `50b1cdd59adb2edd4cd6a2f5a0014dc70b9a346fc49f6fa1b5c4bc1d7d6ea586` | `20c5df26940254380b679c60dd422d638d34e16abfb8019c7cef6300034dfdde` |
| `dflash2-decode-empty-pcie-transition-v1` | `cache`, `execution.json`, `owned`, `tmp`, `validation.log` | 46 | 11535886 | `03078ee71f5fef4cbf763b75f3ae5af91225612210e6e7a4d35e275b21755b12` | `af47b08a52e7c3eadf45de340df16ddfde417f1ad8830b3cc374550104b06e50` |
| `dflash2-decode-empty-pcie-transition-v2` | `cache`, `execution.json`, `owned`, `tmp`, `validation.log` | 46 | 11538046 | `198ad3385baf3482922e12f5df29ff4fc2123eb03c23b2470857275bb3058380` | `afde5c29a73f738f89c255f31a04906d484e0f83cf90634a4745e6c12a5ce130` |

The qualified 96K code caller ledger charges 0.205 s to 49,152
copy-retirement calls across 198.961 s of decode. Removing the entire
measured retirement interval would save about 0.10% of that request's
decode time. Keep the checked copy retirement in both arms so the
comparison isolates the empty graph commands.

In the retained Arc verifier at `968e71988`, a QSA layer scores blocks and
then launches one 256-thread selection workgroup per query. With a step at
96,204 cells, the selection path visits 24,052 scores in each of 32 threshold
rounds and two emission passes, or 3,271,072 logical score bytes per query.
At a 262,144-cell step the corresponding count is 8,913,032 bytes. These
counts describe loop visits; the repeated scans can reuse cached scores.
The SYCL build turns off the CUDA `STRATA_VERIFY_PROFILE` timer, so these
source counts supply neither physical traffic nor GPU stage time.

The radix histogram mapping available to the prefill selector scans the
same scores in eight threshold rounds, with more group reductions. It is a
candidate for a separate decode entry. A component comparison must keep the
current score inputs, cell weighting, tie order, partial final blocks and
exact selected IDs at verifier widths one through four. Compare the total
score-to-selection time and the isolated selector time. The existing shared
dispatcher also serves prefill and the single-token layer path, so a verifier
trial needs a phase-specific call site.

The separate [two-bit selector fixture](https://github.com/yqYo1/Strata/blob/a780fc94979106d163c6517d1123f4ead45a63a7/bench/decode_qsa_topk_packed.py)
kept the reference scorer and started from the retained binary-threshold
selection entry. It tests sixteen two-bit scans in place of thirty-two
one-bit scans. Each scan counts the three nonzero digits of the current
prefix in 19-bit fields within one unsigned 64-bit sum. Each query covers
at most 262,144 cells, so no field can carry into its neighbor.
The zero digit is the remainder. Rank advances inside the selected prefix,
while the retained emission pass keeps the existing weighted tail and
ascending tie order.

For width four, subtracting the original scorer envelope from the original
combined graph in the profiled run below gives about 0.386 ms at 96K and
1.561 ms at capacity. This motivates a selector-only clock. Separate graph
envelopes can also differ in overhead. Compare selector-only and combined
completion on the same device allocation and stock score input, in three
independent processes. Check raw repeated keys, signed zero, infinities,
NaNs and negative scores alongside live scorer values, guards, all tail
remainders and replay across changing extents. Faster completion needs
measurement because the packed count adds integer operations.

The packed two-bit selector comparison closes at `a780fc949`. The traced
smoke and full checks preserve all selected IDs and guards at widths one
through four, including the final physical extent and a full count in the
highest packed field. Every process closes without a fresh Xe fault. All
288 clean timing batches meet the duration and empty-clock gates. Candidate
medians are lower in every process for each of the eight measured shapes.
Ratios below are paired geometric means for completed graph wall time.

| Width | 96K selector | 96K scorer + selector | 256K selector | 256K scorer + selector |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.6895 | 0.7951 | 0.6238 | 0.6348 |
| 2 | 0.7692 | 0.7529 | 0.5958 | 0.6483 |
| 3 | 0.6899 | 0.7415 | 0.5924 | 0.6739 |
| 4 | 0.6620 | 0.7768 | 0.5995 | 0.6884 |

Width four combined medians move from 0.6640 to 0.5198 ms at 96K and
2.0694 to 1.4371 ms at 262,144 cells. A separate profiled run passes 160
ordered device intervals. Its combined medians are 0.5909 to 0.4497 ms
and 1.9940 to 1.3559 ms, respectively. The reverse width-one process adds
first-capture time and would need 1,166 combined replays to amortize it at
96K. Track setup, first-use, warmed generation and shape independently.

The native projection `2bc5c88f4` applies the measured arithmetic to
V3 at `a5af7bf61`, whose QSA sources match the measured stock fixture.
The opt-in `STRATA_SYCL_DECODE_QSA_PACKED_TOPK=1` is read during DFlash2
verifier initialization. The new entry is scoped to the decode phase,
one to four queries and the physical 262,144-token allocation with the
measured 2,051-ID capacity. Check finalized graph dispatch and numerical
parity before a matched sustained comparison. Use the original V3 scorer,
placement and direct PLE settings in both arms. The native build control
pins the complete original translation set because class layouts change.

The coherent V3 candidate build closes at `74b8bc2f4` with 139 fresh
objects, 11 build targets and verified compiler and linker inputs. Its
separately built host policy test and all 16 traced GPU tap cases pass.
The [short model admission](https://github.com/yqYo1/Strata/blob/afe2f553b32a94443bc8ab458935ff71c977fcab/bench/dflash2_decode_qsa_packed_admission.py)
uses the same executable for both arms. Both read 82 tokens, emit the
same 32 IDs and accept 23 of 23 drafts. Each prompt capture uses the
reference selector in all 12 QSA layers. Each candidate decode capture
at widths one, two and four uses the packed selector in all 12 layers.
Quiet validation, loaded providers, driver state and owner teardown pass
in both processes with no fresh Xe fault.

The sustained screen completed six independent processes on the V3
direct-reader route. Every request read 96,204 fresh tokens and generated
3,195 with thinking enabled. Output, reasoning and observed expert work
matched, and each accepted 2,173 of 2,248 drafts. All owners closed normally
with matching model assets and no fresh Xe faults.

| Process pair | Reference TG (tok/s) | Packed TG (tok/s) |
| --- | ---: | ---: |
| Reference then packed | 15.49948 | 15.49937 |
| Packed then reference | 15.56948 | 15.51315 |
| Reference then packed | 15.48566 | 15.67967 |

The paired TG geometric mean was 1.00294. One of the required two pairs
improved. The median paired prefill-time and client TTFT ratios passed at
0.99865 and 0.99921. Keep the reference selector. The candidate source
remains reachable from the permanent primary branch. The original record
also pins the controller, recipe, executable and all recorded samples.
[Complete sustained record](https://github.com/yqYo1/Strata/commit/0d7aee858e774e9f42cfb25fcdec155301e2f962).

The retirement audit recovered 1,333 native project inputs, the matching
recipe, 139 build objects and 11 executable identities. It recovered the
component fixture's 693 compiler and 27 link inputs and verified its
executable. The host policy target's 178 include paths and executable
also matched. The validated V3 fallback's executable hash was verified
after cleanup. These closed roots were removed under the measurement lock.
The inventory digest hashes sorted state-relative path, size and SHA-256
tuples.

| Retired state root | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-qsa-packed-native-v1` | 1,532 | 225,169,807 | `cd963046f41b137e99ba50f4ff68fff14279d22424e4977b3c86220ba8c5297e` |
| `decode-qsa-topk-packed-v1` | 70 | 2,696,164 | `9665d2e0c6153ea66213c242613d34f3d852ae4a97779a1a82cb60b4bb25e1e0` |
| `dflash2-decode-qsa-packed-admission-v1` | 108 | 25,618,059 | `61d4ae44d01f24f85d8328528bce73cd938661808cf11d6b42514e279f052742` |
| `dflash2-decode-qsa-packed-speed-v1` | 437 | 90,786,369 | `d4258e13beb1da36a30b12b51f393ebf6e67955d9716228e1d292ba424b8dd81` |

The [decode scorer grid comparison](../bench/decode_qsa_score_grid.py)
isolates the preceding score dispatch. At the 262,144-cell allocation,
the existing scorer launches 65,538 workgroups per query. A 96,204-cell step
uses 24,052 of those groups. The candidate uses 4,096 groups per query and
reads the live step bounds inside the captured command. It retains the exact
FP32 operations and work-item reduction order from the committed stock
source. The independent fixture links the verified serving archives and
compiles two isolated units. Serving continues to call its original scorer.

The fixture replays the same graphs through short, 96K and physical-capacity
steps, including all tail remainders, tied scores, invalid steps and a
large-to-small transition. It checks complete score bits, ordered selected
IDs, guards and actual completion. After the traced smoke and boundary
checks, use three independent timing processes for widths one through four.
Measure scorer replay and scorer-plus-existing-selection replay separately,
with 512 dispatch/completion iterations per batch. Record graph setup and its
amortization. Advance a shape only if both clocks improve in all three
processes. Model speed and physical GPU traffic require separate evidence.
Run the component at a model-comparison idle boundary.

After the three clean timing processes close, use one separate profiled
process on the same fixture. Measure five alternating graph completions per
arm and shape. Record the outer graph's start-to-end device interval, timer
resolution and host launch-to-completion time. Check timestamp order on the
serial stream and repeat the score and ID checks. Graph profiling can change
graph realization. Use these samples for attribution and retain the clean
decision separately if device timestamps are unavailable.

Both correctness processes and all three timing processes close normally
without fresh Xe faults. Across widths one to four, the same graph passes
short, 96K and 262144-cell steps, including all four tail remainders, tied
scores, invalid steps and large-to-small transitions. All 288 timing
batches pass the duration and timer gates. Time ratios below are the
geometric means of paired process medians. Every shape passes both gates
in all three processes at `0bdc2446e`.

| Verifier width | 96K scorer | 96K scorer + selector | 256K scorer | 256K scorer + selector |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.8443 | 0.9635 | 0.9600 | 0.9954 |
| 2 | 0.7700 | 0.9306 | 0.9449 | 0.9906 |
| 3 | 0.7169 | 0.8979 | 0.9011 | 0.9793 |
| 4 | 0.6925 | 0.8741 | 0.9059 | 0.9766 |

At width four, the combined median moves from 0.65484 to 0.57247 ms
at 96K and from 2.05994 to 2.01132 ms at capacity. One measured width-one
setup charges extra first capture to the candidate in reverse order.
That process would need 15,793 combined replays at 96K or 35,374 at
capacity to recover the extra setup. Preserve separate first-request
and later-request clocks in the model comparison. The measured 96K width-four
difference saves about one millisecond per window if applied to all twelve
QSA layers at that shape. Actual widths, surrounding dependencies and setup
determine the model-level gain. Advance the decoder's verifier call site
as a separate candidate with its own numerical and matched model checks.

The separate profiled process passes 160 ordered device-interval samples
with a 52 ns timer resolution and no fresh Xe fault. At width four the
combined graph's median device interval is 0.591 → 0.509 ms at 96K and
1.994 → 1.942 ms at capacity. The same process's wall medians are
0.656 → 0.574 and 2.066 → 2.011 ms. These are outer graph timestamps
with profiling enabled. They locate the reduction inside the graph in
that test. Arithmetic occupancy and physical memory traffic remain open.

The [coherent build](../bench/dflash2_decode_qsa_grid_native.py) applies
`d1bdd6872` to the exact retained primary source and compiles every target
from fresh sources. The changes touch verifier class definitions, so the
build includes the same-build host policy target and checks every affected
compiler input. The [admission runner](../bench/dflash2_decode_qsa_grid_admission.py)
checks real finalized graph scorer calls and short thinking-prompt parity
with the grid off and on. The grid stays off by default.

Short admission closes at `22ae164ed` with the same 82-token input, 32
generated IDs and 23 of 23 accepted drafts in both native processes. The
reference uses its existing scorer in every capture. The candidate uses the
existing scorer in both prompt captures and the bounded grid in all twelve
QSA layers of each decode capture at widths one, two and four. Both native
owners exit normally, with quiet parameter validation and no fresh Xe fault.

The [model timing plan](../bench/dflash2_decode_qsa_grid_speed.py) keeps
the stock global expert profile fixed and switches only
`STRATA_SYCL_DECODE_QSA_SCORE_GRID` between six fresh processes. It uses the
same 96,204- and 96,274-token thinking requests to resolve sustained decode,
prefill and first output timing. Finish the short native control before
timing. A successful timing screen permits the separate full-context,
RESTORE and quality checks.

The reverse-order second pair closes with both owners reaped and no fresh
Xe fault. Stock and grid emit 3,195 code tokens and 8,618 prose tokens.
Stock to grid changes code TG from 16.333 to 16.298 tok/s (−0.21%) and
prose TG from 11.636 to 11.676 tok/s (+0.35%). Code PP changes from
941.59 to 934.02 tok/s and TTFT from 103.530 to 104.354 seconds. Prose PP
changes from 1,040.19 to 1,041.07 tok/s and TTFT from 92.740 to 92.657
seconds. Finish the third matched pair before deciding.

The sixth process finishes both workloads and the native server exits 0
without fresh Xe faults. Its code and prose clocks are 938.642 and
1,040.725 tok/s PP, 16.263 and 11.625 tok/s TG, and 103.842 and 92.695 s
TTFT. The original comparison ends failed at its final build-controller
check. All 836 frozen measurement inputs match. The retained build's
historical controller selection includes all of `bench/sycl`, and three
CPU replay files changed during execution at `4a251fbf6`. Preserve the
sixth receipt and its failure and do not use the cohort for adoption.
The next cooperative-KV comparison needs a retained-build reader that
recovers the original controls from Git and verifies the current run's
inputs separately. It still needs the same candidate executable.

The closed samples in `eb99d69fb` limit the case for repeating the grid
immediately. In the first pair, the grid gains 1.99% code TG while changing
the generated count from 3,195 to 3,269 and the draft totals. The second
pair preserves code work and loses 0.21%. The two fully checked prose pairs
preserve work and gain 0.13% and 0.35%. The positive differences from the
third pair remain observations from the failed final build check. Keep the
reference scorer fixed for the cooperative-KV comparison. Revisit the grid
on independent model evidence before combining it with another change.

Retired the raw comparison and admission output scopes below after verifying
the closed owners and the compact committed decisions. Verified the root
`record.json` files. The cooperative KV comparison used the primary
fallback and the QSA build.
The inventories hash sorted state-relative paths, byte counts and SHA-256
values. No current reader uses those output directories.

| Scope under the tuning state root | Evidence | Files | Bytes | Inventory SHA-256 |
| --- | --- | ---: | ---: | --- |
| `dflash2-decode-ranked-generation-blend-v1/{host,0,1,2,3,4,5}` | `5e75c7dbe` | 436 | 90736645 | `03df792418095e2ec885876c36282b4f34befb1b05898a682109bc2958defb36` |
| `dflash2-decode-qsa-grid-admission-v1/{host,reference,grid}` | `22ae164ed` | 95 | 23090175 | `af84718cb8856aefc04661263fcbe113d9bc491ea1a277c426c0119ea8ce3b30` |
| `dflash2-decode-qsa-grid-speed-v1/{host,0,1,2,3,4,5}` | `eb99d69fb` | 436 | 90839294 | `ee1f2723cef99b759ffff0b3c5ced4a4aeef30ebd007183bc0c5bbb2d0f8e350` |

The closed cooperative KV comparison at `7017faf91` ends the QSA
candidate executable's last named use. The width-three model build
recovers its source and recipe from the compact record at `4ea51e5bc`
and applies the four committed width-three files. The pre-retirement
audit matches 1,327 original project files, 520 Git-pinned build controls,
1,476 compiler inputs, 30 link inputs, 140 objects and all 12 executable
identities, including the measured `strata` executable. The QSA admission,
QSA timing, KV admission and KV timing owners have all closed. Preserve their
original outcomes, including the failed QSA timing postcheck.

The retirement selection is every descendant of
`dflash2-decode-qsa-grid-native-v1` under the tuning state root except its
original `record.json`. It contains 1,525 regular files and 223,866,799
bytes, with SHA-256
`7e74fb0de99e62cc51ec4cabb9bf19a382530e94c1b322e75c4ce920271813c9`
over the compact JSON array of sorted state-relative paths, byte counts
and file hashes. The inventory matched immediately before deletion under
the measurement lock. The original receipt remains byte-identical. All 23
executable identities across the primary prefill and independent decode
references match before and after retirement.

Retired the component's raw runs and fixture from `decode-qsa-score-grid-v1`
under the tuning state directory and verified the path is absent. The
recovery check reproduces the recipe and generated
sources from `44bb81e4b`, all 693 compiler inputs and 27 link inputs,
and the exact fixture SHA-256
`dd309b0d35a51a389ac401417e3e7a3c63c9f15eaf19a0690348c0c2db9d6013`.
The closed evidence is reachable at `a3e2a9a3d` and the CSV at `973f5697b`.
The tree contains 70 files and 2,524,102 bytes. Its SHA-256 over sorted
relative paths, byte counts and file hashes is
`8fa279557ece815396e13e9346524edbc67d268aa14a964bdfa32b617931a679`.

### Cooperative KV resolution on DFlash2

The earlier MTP comparison `decode_kv_speed_v1` found paired decode gains
of 6.77% for code and 7.00% for prose. Its separate warmed 64K prefill check
failed preservation. The retained primary DFlash2 source `968e71988` already
contains the selectable decode resolver. The 262,144-cell K8V8 configuration
with 20,480 resident cells gives 65,536 logical and 5,120 resident four-cell
pages. Those dimensions match the existing gate. The gate also requires the
two-head, 256-element, 2,051-selection shape and width two or four. It
excludes prompt captures. The retained environment already fixes
`STRATA_SYCL_KV_COPY_GROUPS=0`, so the experiment can switch only
`STRATA_SYCL_DECODE_KV_COALESCED` before launch on the same executable.

Keep the QSA scorer and expert placement fixed. The [short admission runner](../bench/dflash2_decode_kv_admission.py)
compares a bounded native request in each arm with validation enabled. It requires matching
output IDs and drafts, scalar KV in every prompt capture and verified
cooperative calls at every intended layer of a decode width-two or width-four
capture. Verify scalar fallback at width one. Record resident page shape and
actual dispatch. The [timing runner](../bench/dflash2_decode_kv_speed.py)
then compares the same 96K code and prose bodies in three counterbalanced
process pairs against scalar KV. Report emitted tokens,
draft acceptance, PP, client TTFT and sustained TG. Advance only on repeated
decode gains and preserved prefill and TTFT within each workload. Test
physical context and RESTORE on the selected route before any default change.
The MTP result gives a reason to test this component. DFlash2 benefit and
interaction with the QSA grid need their own measurements.

The reader reconciles all 18 finalized captures from the first clean QSA
reference at `40c76d2f1`. A synthetic cooperative version activates seven
eligible captures. Four malformed variants are rejected, covering prompt
dispatch, width-one fallback, double dispatch and a missing capture. The
prepared short pair pins the exact executable and 82-input/32-output
request. Both native cases now pass with the same 32 output IDs and 23 of
23 accepted drafts. Both native owners exit normally with quiet validation
and no fresh Xe fault. The control uses the scalar resolver in all twelve
layers of the five captures. The candidate preserves both prompt captures
and width-one decode, and uses the cooperative resolver in all twelve
layers of the width-two and width-four decode captures. This qualifies the
short dispatch and parity checks. The 96K timing, capacity and RESTORE
checks remain pending.

The retained-build reader at `460621507` recovers the original QSA build's
controller files from the recorded Git revision and checks them against the
committed build receipt. The subsequent model comparison pins its own live
inputs separately. The cooperative-KV plan at `8e12b034d` prepares all six
processes with the same retained executable and passes both frontend host
probes. The original QSA comparison remains failed.

The first scalar process closes all route, executable and asset checks with
exit 0 and no fresh Xe faults. All 18 verifier captures use the scalar KV
resolver on the 12 QSA layers. The 96,204-token code request emits 3,195
tokens at 934.726 tok/s PP and 15.963 tok/s TG, with 104.284 s client TTFT.
The 96,274-token prose request emits 8,618 at 1,038.092 tok/s PP and 11.478
tok/s TG, with 92.928 s TTFT. Draft acceptance is 2,173/2,248 and
3,442/4,864 respectively. During this process the separately capped
report worker and native reviews use 62.186 CPU seconds in total, including
one timed-out review.

The first cooperative process closes with exit 0, quiet validation, no fresh
Xe fault, and matching final executable and model assets. Seven decode
captures switch all twelve layers to cooperative resolution. The two
prompt captures and the nine width-one or width-three decode captures use
scalar resolution. Both requests match the first scalar process's input
hashes, generated counts and draft totals.

| 96K workload | Prefill tok/s, scalar → cooperative | Client TTFT s, scalar → cooperative | Decode tok/s, scalar → cooperative |
| --- | ---: | ---: | ---: |
| Code | 934.726 → 937.323 | 104.284 → 103.978 | 15.963 → 17.134 |
| Prose | 1,038.092 → 1,039.622 | 92.928 → 92.790 | 11.478 → 11.867 |

The first pair improves decode by 7.34% and 3.38% respectively. The code
clock comes from the first long request and the prose clock from the next.
Complete the other two independent pairs before deciding whether the gain
and prefill preservation reproduce.

Both processes report the same KV resolver counters at the long request
footers. Code ends at 20,162,064 page lookups and 1,356.5 MiB of rounded
logical miss payload. Prose ends at 61,872,480 lookups and 1,878.2 MiB.
The footer reads the cache counters accumulated since map initialization
or reset and computes payload at 4,224 bytes per miss. Use the matched
totals as a work check at each footer. They include the requests' preceding
work since the reset. They give no physical PCIe byte count, achieved
transfer rate or separate decode interval. The TG gain motivates measuring
resolver work and its place in the dependency chain at fixed recorded demand.
[Counter readout](../src/program/generate.cpp#L7614) ·
[Map reset](../src/kernels/sycl/kv_stream.cpp#L147).

The second cooperative process closes normally with quiet validation,
unchanged assets and no fresh Xe fault. Code measures 938.946 tok/s PP,
103.797 s TTFT and 17.091 tok/s TG. Prose measures 1,040.538 tok/s PP,
92.706 s TTFT and 11.947 tok/s TG. Both requests match the preceding
cooperative process's input hashes, generated counts, draft totals, KV
footer totals and all 18 capture dispatch records. Compare this process
with the following scalar process in the reverse-order pair.

The reverse-order scalar process closes with quiet validation, matching assets
and no fresh Xe fault. Its code request measures 939.920 PP, 103.683 s TTFT
and 16.272 TG. The cooperative code request is 5.03% faster in TG at the
same output and reasoning hashes, 3,195 outputs and 2,173/2,248 drafts. Its
prefill is 0.10% slower and TTFT is 0.114 s longer. The scalar prose request
measures 1,035.824 PP, 93.127 s TTFT and 11.601 TG. Cooperative prose TG is
2.98% higher in this pair, with 8,618 outputs and 3,442/4,864 drafts versus
9,371 and 3,771/5,378 for scalar. The prose rate includes changed generation
work. Keep the original speed screen and report the work difference.

The third scalar process closes normally with quiet validation, matching
assets and no fresh Xe fault. Code measures 941.014 PP, 103.580 s TTFT and
16.264 TG. Prose measures 1,029.666 PP, 93.688 s TTFT and 11.601 TG. Both
requests reproduce the first scalar process's input, output and reasoning
hashes, emitted token counts and draft totals. The final cooperative process
matches both requests' exact output and reasoning hashes and draft totals.
Code measures 940.448 PP, 103.638 s TTFT and 17.128 TG. Prose measures
1,039.353 PP, 92.813 s TTFT and 11.948 TG.

All six processes close normally with quiet validation and no fresh Xe
fault. Decode improves in every pair, with geometric-mean gains of 5.889%
for code and 3.120% for prose. Code has the same work in all three pairs.
The second prose pair includes the different generated work recorded above.
The paired median candidate/reference prefill-time and TTFT ratios are
1.000602 and 1.000560 for code, and 0.995469 and 0.995479 for prose. The
predeclared prefill and TTFT limits therefore fail on code. Preserve the
scalar model selection and the original outcome. These paired differences
establish the screen result. The exact prompt dispatch is unchanged, and
the differences alone do not establish a causal prefill slowdown.

The archived prose trace at `b28a9372b` records a 33,287-token request
with 11,783 outputs on the unsplit DFlash2 cap-four path. It uses the same
262,144-cell logical and 20,480-cell resident K8V8 geometry. Replaying its
request footers and verifier positions accounts for 6,485 windows and 13,387
target rows, including all 6,902 offered drafts.

| Actual verifier width | Windows | Target rows |
| ---: | ---: | ---: |
| 1 | 2,533 | 2,533 |
| 2 | 1,987 | 3,974 |
| 3 | 980 | 2,940 |
| 4 | 985 | 3,940 |

The admitted width-two and width-four shapes cover 45.83% of these windows.
Width three adds 15.11% of windows and 21.96% of target rows. The resolver in
`decode_kv_stream.cpp` iterates across the provided query count, while the
verifier admission is restricted to the two measured widths. The same page
bound below gives at most 1,542 simultaneously selected pages for three
queries, within the stock 5,120 slots. These counts cover the archived 33K
workload and do not predict 96K TG.

After the current comparison, build the existing
[Arc fixture](../tools/sycl/kv_copy_groups_bench.cpp) in a private component
directory. The retained primary build has the three standalone compile
commands for the fixture and both resolver translation units, plus its
original `libstrata_sycl_runtime.a`. Both resolver sources, their public
headers and the oracle header match `968e71988`, the compared `d1bdd6872`
image and the current worktree. Reuse the retained runtime archive after
checking the actual header and link-input census. Build only those three
translation units, with the new committed fixture as the sole source overlay.
The [width-three controller](../bench/decode_kv_width3.py) freezes these
commands, the runtime and the comparison order in its `prepare` stage.
It uses the shared measurement lock and the existing input and ownership
checks. Commit the recorded stage before advancing through `build`,
`smoke`, `validate` and the six numbered timing processes.

Run `--planner-width3-smoke` first in a separate traced process. Require
two direct cases and two graph replays before proceeding to
`--planner-width3-validate` with parameter validation. Require five graph
replays per resolver in that second process, including zero and partial widths,
the last physical cell, epoch rollover and a rejected width. Require two
exact replays per resolver and miss count in the 5,120-slot shape at 0, 384
and 1,539 misses. Both resolvers must match the CPU reference for page maps,
counters, K/V and scale payloads, and guards. Stop on a failure, including
an input mismatch, provider warning, budget stop, unclosed owner or fresh
Xe fault.

The three-unit component build verifies 672 compiler inputs and 25 link
inputs at `8c6935fa4`. Its traced smoke passes two direct calls and two graph
replays. The full Arc check matches five fingerprints across both resolvers,
including the final physical cell, and checks two exact replays per resolver
at each of the three miss counts. Both device processes close normally and
report quiet validation and no fresh Xe fault.

Run `--planner-width3-benchmark scalar|cooperative` in three fresh process
pairs, alternating scalar-first, cooperative-first, scalar-first. Keep all
nine samples per process. Follow the existing warm-up, calibration and timer
checks. Require every paired median completion-time ratio below one for all
three miss counts before a model trial. The fixture covers the KV input to
attention. Validate downstream outputs and actual width-three dispatch in a
separate same-binary model check, with other widths and prefill fixed.
Keep the temporary fixture build for the bounded kernel trace below.
Review the build and its logs when the trace decision closes.

All three independent pairs complete their 54 timing samples with quiet
validation and no fresh Xe fault. The table gives the median of the three
process medians per arm and the range of paired reductions.

| Missing pages | Scalar completion (ms) | Cooperative completion (ms) | Paired reduction |
| ---: | ---: | ---: | ---: |
| 0 | 1.412 | 0.531 | 62.39–62.43% |
| 384 | 3.615 | 2.821 | 21.95–21.99% |
| 1,539 | 5.709 | 5.013 | 12.16–12.24% |

All nine paired ratios pass the component timing gate. Run the bounded
trace to attribute the change between the resolver and copy kernels.
Model throughput, actual width-three dispatch, prefill preservation and
physical-context/RESTORE checks remain open.

The model-trial source reads `STRATA_SYCL_DECODE_KV_COALESCED=3` at verifier
initialization. It admits cooperative resolution only for the three-query
decode operation on the DFlash2 target, at the existing streamed K8V8
geometry with the existing copy-group cap of zero. A fresh process with
`=0` runs the scalar reference. The earlier `=1` experiment still selects
only widths two and four. The host verifier-policy fixture covers all three
settings, malformed options, phase, owner and geometry. Build the model-trial
source only after the component speed gate. Rebuild all translation units that
consume the changed verifier or window policy headers. In both model arms
verify the finalized prompt and decode captures, and require actual width-three
work before comparing the results.

The [model-trial controller](../bench/dflash2_decode_kv_width3_native.py)
reconstructs the measured QSA model source from its committed projection and
applies only the four selector and policy-fixture files. Start its `prepare`,
`configure`, `compile` and `policy` stages after the committed width-three
component decision, with the applicable engine retention slot available.
Require the same-build host policy fixture before model execution. The exact
original QSA build receipt in Git supplies the baseline identity and recipe.
One new executable serves both scalar and width-three arms. Retain the
validated primary fallback through the comparison.

The previous 82-input admission processed widths one, two and four. For
width-three admission, recover the exact 33,287-input varied-prose prompt from
`b28a9372b` and bound the output for the initial probe. The archived process
verifies widths 1, 3, 3, 3, 4, 4, 1 and 2 in its first eight decode windows.
Keep spec4, draft confidence, starting placement and the unsplit verifier
fixed in both arms. Require width three and at least one scalar fallback width
in both actual traces. Keep the bounded output probe separate from the paired
96K throughput and physical-context/RESTORE checks.

The coherent build at `9f09133ae` checks 140 fresh objects, all 12 executable
identities and zero uncovered inputs. The same-build verifier policy fixture
passes at `ee148b6a7`. The [bounded model probe](../bench/dflash2_decode_kv_width3_admission.py)
recreates the archived thinking request using the original 200- and 800-word
calibration counts. Its HTTP body hash matches the archive. Both arms consume
the same 33,287 rendered tokens through native GEN with a 48-token output cap.

The original scalar attempt at `f2b5bd202` executes fresh layer-major
prefill, emits 48 tokens, accepts 21/30 drafts and captures decode widths
1, 3, 4 and 2. It exits normally with no fresh Xe fault. The checker
incorrectly expected a verifier prompt capture on the dedicated long
prefill path. Keep the failed outcome. The new plan binds the layer-major
route to one native footer with 33,287 fresh input tokens and 48 outputs.
It requires actual width-three and scalar fallback decode captures in both
fresh processes with the same native commands and prompt.

Both corrected model processes pass with quiet validation, normal exit and
no fresh Xe fault. Each reads 33,287 fresh tokens, emits the same 48 token
IDs and accepts 21 of 30 drafts. The scalar arm reports 12 scalar KV calls
at each captured width (1, 3, 4 and 2). The cooperative arm reports 12
cooperative calls at width three and 12 scalar calls at widths one, four
and two. Both enter the checked layer-major prefill route. This
establishes bounded same-model dispatch and output parity.

The [matched 96K controller](../bench/dflash2_decode_kv_width3_speed.py)
requires closed same-binary admission. Bind both workloads to the previous
96K request hashes. Validate scalar prompt captures in the short warm-ups
and layer-major prefill in both long workloads. Require width-three and
scalar fallback decode captures in each long request on the same binary.

The six independent processes match request, output and reasoning hashes,
draft counts and expert work in both workloads. The code request consumes
96,204 fresh inputs and emits 3,195 outputs. Prose consumes 96,274 and emits
8,618. Each candidate capture uses cooperative resolution in all 12 KV
layers at width three, with scalar captures at widths one, two and four.
All six exit normally with quiet validation and zero fresh Xe faults.

| Workload and pair | Prefill tok/s, scalar → cooperative | TTFT s, scalar → cooperative | Decode tok/s, scalar → cooperative |
| --- | ---: | ---: | ---: |
| Code 1 | 940.447 → 939.464 | 103.637 → 103.768 | 16.404 → 16.395 |
| Code 2, reverse order | 925.623 → 941.370 | 105.327 → 103.553 | 15.505 → 16.490 |
| Code 3 | 932.837 → 884.840 | 104.523 → 110.134 | 15.533 → 15.560 |
| Prose 1 | 1,040.051 → 1,038.072 | 92.752 → 92.941 | 11.692 → 11.758 |
| Prose 2, reverse order | 1,032.650 → 1,040.008 | 93.444 → 92.757 | 11.117 → 11.340 |
| Prose 3 | 1,033.254 → 1,022.204 | 93.372 → 94.377 | 11.105 → 11.205 |

The decode screen passes with paired geometric gains of 2.117% for code
and 1.157% for prose. Median paired prompt time increases by 0.105% and
0.191%, and median TTFT increases by 0.126% and 0.204%. Both preservation
gates fail. Keep the scalar route and end model qualification for this
candidate. The scalar code and prose rates fall about 5% between the first
and last scalar processes. The last pair's four warm-up prefill times agree
within 0.40%, while the measured code prompt time increases 5.42%. The
finalized prefill dispatch and work agree across arms. These clocks
leave the cause of the spread unresolved. The compact result retains
all six samples under `dflash2_decode_kv_width3_speed_v1`.

Retired the candidate build and the six closed timing processes below.
The two original `record.json` receipts remain byte-identical. The comparison is reachable at `0944ce4dd`
on `feature/sycl`. The recovery audit matches 1,327 original project files,
522 committed build control inputs, the original compiler and link inputs,
140 fresh objects and all 12 executable identities. It also matches the
six terminal process receipts to the committed outcomes. Inventory hashes
cover sorted state-relative paths, byte counts and SHA-256 values.

| Scope under tuning state | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-kv-width3-native-v1` | 1,528 | 223,893,554 | `0eefd91b0d0c473331639f0f5284b0169d0b668835628d98343b256fe018c708` |
| `dflash2-decode-kv-width3-speed-v1` | 439 | 90,973,435 | `9a415fa3562d2393eca72f94f1b8ba2da4298f04bf179e6ee6c69ae838d99746` |

All 23 executable identities match before and after retirement across the primary
prefill and independent expert-service builds. Removed the opt-in width-three
selector from the active engine and restored the four affected files byte for
byte to their pre-trial state. Recover the trial source from `9df3b8c66`.
Review the separate width-three component
fixture and both short admission directories at the next cleanup boundary.
Their evidence is closed. Check source recovery for the component fixture
and retain the original failed admission outcome before selecting files.

The earlier varied-prose model capture at `b28a9372b` has 6,485 decode
windows at 33,287 input tokens. The width counts are 2,533, 1,987, 980 and
985 for widths one to four. Their weighted sum of 13,387 rows agrees with
6,902 draft offers plus 6,485 windows. Width three accounts for 15.1% of
windows and can reach 11,760 layer calls across the 12 QSA layers. The
source log SHA-256 is
`6d4a4924485de26670e199318b8653cf3435da7237b3ee239e22d275430a0eb5`.

Applying the fixture's 0.696–0.881 ms savings to every such call in
series would save 8.19–10.36 seconds, or 0.71–0.90% of that capture's
1,151.62-second decode. This sensitivity calculation assumes the fixture
intervals transfer and every call is on the critical path. Miss density and
overlap can change the effect. The corresponding archived 96K window and
row totals permit at most 821 width-three windows in code and 2,432 in
prose, using widths one to four and the recorded width-one initial window.
Use the ongoing paired measurements for the 96K speed decision. The
limited scope of this change keeps CPU expert work and other verifier
widths in the optimization queue.

The earlier component result at `34cbaf29c` gives a control for the
mechanism. With zero missing pages, median launch-through-completion time
falls from 0.965 to 0.375 ms at width two and from 1.876 to 0.699 ms at width
four. Both arms still launch the copy kernel with zero payload. A separate
older trial that reduced copy workgroups to 128 or 512 had all-hit K8V8
time ratios of 0.9977 and 0.9971. It kept the scalar resolver and used
different fixture inputs. These results support inspecting the page-table
kernel before another change to copy geometry.

Use the fixture's bounded `--planner-width3-trace ARM MISSES` after clean
timing in a separate collector process. At each selected miss count it
replays the same two-node graph five times and checks the full oracle after
each launch. Begin with zero and 384 misses in both arms. Require five
distinct resolver instances and five matching copy instances on the same
native GPU, with successful setup, replay and exit and quiet parameter
validation. Separate the two kernels from map resets and readbacks. Keep
kernel service, launch gaps and wall completion separate. Match each kernel
to the fixture's `CLOCK_MONOTONIC_RAW` launch-through-completion bounds and
the collector's native process flow. The fixture records these bounds in
trace mode, between the completed map reset and oracle readback. Reuse the
pinned indexed UnitTrace collector only after its provider and instance checks
pass for this fixture. The controller runs `trace-scalar-0`,
`trace-cooperative-0`, `trace-cooperative-384` and `trace-scalar-384` in that
order and records each case separately from the unprofiled timing decision.

All four collector processes complete normally with quiet validation, no
fresh Xe fault and five native resolver/copy pairs per process. These are
medians of the instrumented device intervals and enclosing replay wall time.

| Missing pages | Resolver, scalar → cooperative (ms) | Copy, scalar → cooperative (ms) | Wall, scalar → cooperative (ms) |
| ---: | ---: | ---: | ---: |
| 0 | 3.134 → 1.117 | 0.0124 → 0.0125 | 3.271 → 1.259 |
| 384 | 7.203 → 4.794 | 0.5010 → 0.5019 | 7.843 → 5.418 |

The median gap between the kernels stays within 2.6–2.9 μs. The
resolver accounts for the observed savings at both miss counts. Use the
separate unprofiled samples for the speed decision. Physical PCIe traffic
and model TG remain unmeasured in this fixture. Retire complete traces
after reviewing the build and log dependencies.

#### Resident KV tiles at decode width three

The component at `dfb6f604c` uses a group reduction to count consecutive
resident runs in each 256-cell tile. Invalid IDs and misses take the
reference ordered scan. Both arms keep the same victim policy, copy graph
and 65,536 logical pages by 5,120 resident slots. The fixture validates
three direct and graph smoke cases, five paired full-context graph replays
through cell 262,143, and eight interleaved-miss cases against the oracle.
All eight independent validation and timing processes passed their runtime
and ownership checks with no fresh Xe fault.

| Missing pages of 1,539 | Cooperative process medians (µs) | Resident-batch process medians (µs) | Paired time ratios |
| ---: | --- | --- | --- |
| 0 | 528.62, 531.66, 528.75 | 78.89, 78.60, 79.14 | 0.14924, 0.14784, 0.14967 |
| 16 | 2,139.77, 2,142.36, 2,139.61 | 1,979.63, 1,978.03, 1,979.77 | 0.92516, 0.92330, 0.92529 |
| 64 | 2,203.38, 2,203.27, 2,203.64 | 2,215.02, 2,215.74, 2,214.03 | 1.00528, 1.00566, 1.00471 |
| 384 | 2,826.20, 2,827.40, 2,824.46 | 2,837.26, 2,837.98, 2,837.83 | 1.00391, 1.00374, 1.00474 |

The timed envelope includes graph launch and completion. Map resets and
oracle checks are outside it. The 64- and 384-miss cases miss the
predeclared gate in all three pairs. Close this version at the component
stage. The measured model route and default selection stay stock.
[Exact inputs and results](https://github.com/yqYo1/Strata/commit/11dff2bb5d7e6db8f8628d007efc7b39f0bbbafb).

The 16-miss case adds about 1.61 ms in the cooperative reference over the
all-hit case. Its 67,584 requested payload bytes correspond to about
10.4–10.7 µs at the separate bulk H2D reference rate. The synthetic initial
map sets the reference bit in every resident slot, so the first miss can
require an entire second-chance sweep. The resolver advances the clock
hand using a variable 64-bit remainder on each visited slot. Test replacing
that expression with an increment and conditional wrap as an isolated
change. Check exact hand, reference bits and victim order for wrap, protected
slots and overflow before timing. The small copy estimate does not measure
scattered device reads or establish how often this initial state occurs in
the model.

The fixture and eight case directories can be retired after the recorded
inputs are recoverable from the pushed `feature/sycl`. The audit matches
234 pinned build inputs, the four compiler and link commands, 672 actual
compiler inputs, 25 link inputs and all terminal outcomes. Keep
`decode-kv-resident-batch-v1/record.json`. Retire the fixture build and
`{smoke,validate,0,1,2,3,4,5}` beneath that root. Its 76 files total
2,524,016 bytes with sorted path, size and content-hash inventory SHA-256
`1f7a46c38891fe54548e4eea09a22b30ddae2d8245fa923601d8a9ab3dfb2d68`.

#### Conditional wrap in the decode KV replacement loop

In the width-three cooperative resolver, replacing the per-slot remainder
with a bounded increment and conditional wrap preserves the eviction
order. The same-binary fixture at `036842526` validates second-chance
eviction across the end of the ring, overflow with all residents
protected, reset of an invalid hand, and the full physical last cell.
The eight independent processes complete normally with exact map,
counter and payload checks and no fresh Xe faults.

| Missing pages of 1,539 | Cooperative process medians (µs) | Conditional-wrap process medians (µs) | Paired time ratios |
| ---: | --- | --- | --- |
| 0 | 529.77, 530.16, 530.31 | 529.80, 530.95, 530.07 | 1.00007, 1.00149, 0.99955 |
| 16 | 2,129.00, 2,129.60, 2,131.30 | 1,453.78, 1,452.68, 1,454.64 | 0.68285, 0.68214, 0.68251 |
| 64 | 2,192.54, 2,191.95, 2,193.73 | 1,503.58, 1,505.23, 1,505.85 | 0.68577, 0.68671, 0.68643 |
| 384 | 2,816.36, 2,815.25, 2,815.89 | 2,076.68, 2,076.51, 2,076.98 | 0.73736, 0.73759, 0.73759 |

The candidate passes the component decision. It reduces the timed
graph-launch-to-completion interval at all three miss densities. The
zero-miss median is within the matched control range.
[Exact comparison and decision](https://github.com/yqYo1/Strata/commit/1b671df2e1f23f2f9743817966f171232f5d05f8).

The scalar comparison consumes the committed decision and original
`decode-kv-clock-wrap-v1/record.json`. Its own fixture will use the
retained primary runtime archive. The recovery audit matches 234 pinned
inputs, four original commands, 672 compiler inputs, 25 link inputs
and all eight terminal outcomes. Retire the fixture build and
`{smoke,validate,0,1,2,3,4,5}` under that root. The 76 files total
2,396,527 bytes with sorted path, size and content-hash inventory SHA-256
`e64cdb96ffd62cab0725d0c0b6c72863f5ef1be11aaa90e27e28de15d3870c33`.

The same arithmetic change in the currently selected scalar planner at
`daffa0d18` passes the same map, payload, boundary and overflow checks.
All eight processes close normally without a fresh Xe fault. The
six clean processes change only the clock-hand update inside the
scalar resolver. Copy geometry and miss placement stay fixed.

| Missing pages of 1,539 | Scalar process medians (µs) | Conditional-wrap process medians (µs) | Paired time ratios |
| ---: | --- | --- | --- |
| 0 | 1,412.13, 1,412.49, 1,411.25 | 1,410.40, 1,407.73, 1,410.55 | 0.99877, 0.99663, 0.99951 |
| 16 | 2,953.64, 2,953.74, 2,953.29 | 2,294.34, 2,292.39, 2,291.92 | 0.77678, 0.77610, 0.77606 |
| 64 | 3,015.43, 3,014.66, 3,013.52 | 2,344.96, 2,347.26, 2,346.00 | 0.77765, 0.77862, 0.77849 |
| 384 | 3,613.15, 3,616.32, 3,613.68 | 2,890.64, 2,888.66, 2,890.19 | 0.80003, 0.79878, 0.79979 |

The scalar candidate passes the component decision. Its model trial uses
an immutable decode selector, the existing scalar copy configuration and
the K8V8 streamed shape. Verify that prompt captures keep the existing
resolver. Check same-build route and output parity before collecting
matched 96K thinking samples. The component fixture resets the map;
measure actual evictions and usable throughput in model requests before
claiming a model-level gain.
[Exact scalar comparison and decision](https://github.com/yqYo1/Strata/commit/9a20db11dc6043cd12e128e61e2afc3c72721176).

The scalar fixture retirement audit recovers 234 pinned inputs and
four build commands, matches 672 compiler and 25 link inputs, and
reconciles all eight terminal outcomes. Keep the original
`decode-kv-scalar-clock-wrap-v1/record.json` for model-test admission.
Retire `{fixture-build,smoke,validate,0,1,2,3,4,5}` under that root.
The 76 files total 2,895,019 bytes with sorted path, size and content-hash
inventory SHA-256
`e88302672c429678a4b1214aa1de75d3adf00ae4623c6a04864ec06949e6a62b`.

The 96K model comparison closes at `5b59c28d9`. Both workloads match exact
request, output and reasoning hashes, draft counts, expert work and KV miss
totals across all six processes. Every process exits normally with no fresh
Xe fault. The clean rates in tok/s are below.

| Pair | Code scalar → wrap | Prose scalar → wrap |
| ---: | ---: | ---: |
| 1 | 16.3691 → 16.2589 | 11.6993 → 11.6710 |
| 2 | 16.3263 → 16.3122 | 11.6857 → 11.6827 |
| 3 | 15.9828 → 16.3397 | 11.6347 → 11.6938 |

Wrap wins one pair for each workload. The geometric rate ratios are 1.00483
and 1.00080, driven by the third pair. The median code PP-time and TTFT
ratios are 1.00065 and 1.00073. The prespecified two-win and code prefill
preservation criteria fail. Keep the scalar resolver. Retain the original
build, controller and verification results in Git, with the compact model
samples under `dflash2_decode_kv_clock_wrap_speed_v1`. The component result
does not change. The next candidate uses the recovered primary prefill build
and its early PLE schedule.
[Original model comparison](https://github.com/yqYo1/Strata/commit/5b59c28d9eab0602adbdc1fea661649b2c76b4cd).

The retirement audit for the finished model candidate checked
its original 1,327 project files and recipe, 1,476 compiler inputs, 30 link
inputs, 140 objects and all 12 executables. The six terminal model results
match their committed values and recomputed decision. The listed closed
comparison files were retired under the measurement lock. All four original
receipts and the 23 executables in the two retained phase builds still match
their hashes. The inventory hashes sorted tuples of
paths relative to each root, sizes and SHA-256 values.

| State root and retirement paths | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-kv-clock-wrap-native-v1/{build,cache,owned,ownership.json,policy,source,tmp}` | 1,528 | 224,041,343 | `b68a8be0043e07b0686788e6db4957e7483821992745f9783b3c3bd6f40b38ed` |
| `dflash2-decode-kv-clock-wrap-admission-v1/{clock-wrap,scalar}` | 46 | 11,590,154 | `40c03a8b75bc7724faa1c48a6a7f764b3e6da6f9847f586fbff01c6f2c358406` |
| `dflash2-decode-kv-clock-wrap-admission-v2/{clock-wrap,scalar}` | 92 | 23,180,347 | `2b6aab0c5cab8e894423f60b636a310455942f2084f7786c17f7ed4ba51da910` |
| `dflash2-decode-kv-clock-wrap-speed-v1/{0,1,2,3,4,5,host}` | 436 | 91,115,419 | `dc48e111fcea374be01a06a5918cf2b50824acce356f8c608a130a808d68fc82` |

#### Width-four KV cache working set

The retained K8V8 verifier at `968e71988` scores four-cell blocks and
allocates space for 2,051 selected cells per query. The SYCL selector emits
all four cells of each selected full block, except for at most one
threshold-tie cutoff block. At most one more block is partial at the end of
the context. Therefore a query touches at most
`floor(2051 / 4) + 2 = 514` pages. An identity selection touches at most
513 pages. The union over at most four queries fits in 2,056 pages. The
scalar resolver pins all selected hits before choosing victims and stamps
each newly placed miss in the same epoch. This bound covers the pages it
must keep simultaneously for one verified selection with a valid map.
The same conservative bound is 4,112 pages for width eight. Keep the
existing 5,120-page default for other configurations and shared callers.
[Selector](../src/kernels/sycl/qsa_select.cpp) ·
[Resolver](../src/kernels/sycl/kv_stream.cpp) ·
[Current sizing](../src/core/layer.cpp).

Each K8V8 page carries 4,224 bytes. Across 12 QSA layers, the allocation
reductions below exclude changes to the stage, indexer, page table and host
mirror. Slot metadata saves another 20 bytes per removed slot per layer.

| Resident pages per layer | Resident cells | KV payload saved versus 5,120 pages |
| ---: | ---: | ---: |
| 4,096 | 16,384 | 49.5 MiB |
| 3,072 | 12,288 | 99.0 MiB |
| 2,056 | 8,224 | 148.1 MiB |

The 3,072-page point leaves 1,016 slots above the width-four union bound.
Treat this as an experimental cache size. Window-to-window hit rate,
prefill placement, append, reject/rewind, RESTORE and capacity remain
unverified.
At 5,120 pages the scalar reference in `a5645a43d` logged 20,162,064
block lookups, a 98.33% hit rate and 1,356.5 MiB of requested KV payload
for the 96,204-token code request. The 96,274-token prose request logged
61,872,480 lookups, a 99.25% hit rate and 1,878.2 MiB. Both are fresh
requests. `session_zero` resets the per-layer map counters before each one.
The cooperative decode gate currently matches exactly 5,120 pages.
For a smaller-cache screen, keep the scalar resolver and expert placement
fixed in both arms. Check the K/V host mirror, full context, reused and
rejected suffixes and small-to-large requests before clean timing. Use the
existing KV stream miss, lookup and overflow counters with their map reset
points, plus separate clean TG and TTFT samples. Convert misses to requested
page payload using the verified K8V8 shape. The B570 bus traffic and overlap
remain separate measurements. Test allocating the released VRAM to expert
slots as its own comparison after the smaller-cache cost is known.

For the fixed 96K routes, divide requested KV payload by the 3,195 code or
8,618 prose outputs and multiply by the 70 tok/s target. At the measured
miss counts this gives 31.2 and 16.0 MB/s. Losing one percentage point of
hit rate at the same lookup and output counts adds 18.7 and 21.2 MB/s.
Even charging one 4,224-byte transfer to every lookup gives 1.87 and
2.12 GB/s of average requests, respectively. The large Host-USM calibration
reaches 6.29–6.49 GB/s with different copy geometry. These calculations cover
the KV resolver's requested page payload. Dependent per-layer transfers,
competing traffic, CLOCK scan work and queue completion can still extend
decode time. If the smaller-pool comparison slows down, measure the exposed
miss service by layer or window before attributing it to link bandwidth.

The initial implementation selects the smaller pool at session initialization
with `STRATA_SYCL_DFLASH2_KV_12288=1` and `--kv-resident 12288`.
Both arms request 12,288 cells. With the switch off, ordinary clamping gives
20,480 cells. With it on, require native single-device DFlash2, width four,
262,144 context, the two-head 256-element K8V8 shape and scalar resolve.
Check the actual resident count from the native session. The one-query
fallback can ask for at most 2,051 cells even with arbitrary page IDs.
Long batch prefill uses its own identity staging layout and the host mirror
still has all 262,144 cells. Their runtime checks remain separate.

The existing [SYCL KV fixture](../tests/sycl/kv.cpp) has a bounded
`--dflash2-kv-resident` case with 65,536 logical pages and 3,072 resident
slots. The four synthetic queries select 2,056 different pages, including
full pages, tied cutoffs and partial tails. Replay the same selections and
then switch the full pages while retaining the tails. Check actual selection
IDs, the four K/V and scale planes, inverse map, guard cells and hit/miss
counters before testing the real model.
The [isolated build](../bench/dflash2_decode_small_kv_build.py) now reads the
four-file projection `2fb2f3efa` on measured V3 `a5af7bf61`. The controller
verifies the original delta through `4fd969361` and recovers the exact
V3 compiler, dependencies and recipe, adding the same-build KV fixture.
The first [syntax check](../bench/dflash2_candidate_sycl_syntax.py),
at controller `a17905e15` on source `08f852e85`, passed both generator
units (809 and 810 verified inputs) and the layer unit (726 inputs) on the
earlier stock projection. The V3-based build at `0c78b7156` verified
1,333 project files, 1,482 compiler and 30 link inputs, 140 fresh objects
and 12 executable identities with zero uncovered inputs.
The same-build Arc fixture passed its 2,056-page selection, 3,072-slot
pool, hit replay, eviction, K/V planes and map and guard checks.
Both the Level Zero probe and all 33 initialized executable providers
passed, with normal process closure and no fresh Xe fault.

Retain V3 for validation and speed comparison and stock `968e71988` for
the pending no-observer route-census comparison at `ec8e42013`. The audit
recovered the completed `be65a4811` whole-window source and exact recipe
from the pushed primary. It verified 1,333 project inputs, 1,481 compiler
inputs, 30 link inputs, 139 objects, all 11 native and both host fixture
executables, and closed owners. Small-KV admission passed with reads of
the whole-window payload denied. Closed whole-window trials can recover
their measurements and recipe from Git. The deferred stock clock comparison
would first need to rebuild its original placement and reference engines.

Retired 1,539 files totaling 224,576,560 bytes under
`dflash2-prefill-ple-record-window-native-v1` under the measurement lock.
The two sealed `record.json` receipts remained byte-identical.
The SHA-256 of sorted relative paths, sizes and file hashes before removal is
`baecbf3573f4c8fd98a4ea33d422eaf14464cd2adafb3f2589b53f9228822742`.
Both retained executable hashes and small-KV admission passed again after
removal. Retire the eventual small-KV executable after
the capacity and sustained comparison or the first unresolved validation failure.

After the same-build KV fixture passes, the
[bounded native admission](../bench/dflash2_decode_small_kv_admission.py)
starts two fresh processes with the same direct-I/O configuration and
the same thinking request. Require the actual `INFO` line to show 20,480
and 12,288 resident cells respectively, with 1,256 expert slots and
262,144 logical cells in both processes. Record free VRAM at readiness,
KV lookup and requested-payload counters after the request, and the two
exact output and draft-count records. This short run checks real allocation,
fallback and numerical parity. Hold the expert budget fixed again for the
long KV-cost comparison. Changes to that budget require a subsequent
comparison with the approved KV capacity held fixed.

Both native processes completed with quiet parameter validation, 37
verified initialized providers, normal teardown and no fresh Xe fault.
Both held 1,256 expert slots at a 262,144-token logical context, read 82
tokens, emitted the same 32 output IDs and accepted all 23 offered drafts.

| Resident K8V8 cells | Free VRAM at readiness (MiB) | KV page lookups | Hit rate | Requested KV payload (MiB) |
| ---: | ---: | ---: | ---: | ---: |
| 20,480 | 1,781 | 20,184 | 98.28% | 1.4 |
| 12,288 | 1,881 | 20,184 | 98.28% | 1.4 |

The smaller layout makes 100 MiB available at readiness. It also passes
the [standalone context check](../bench/dflash2_decode_small_kv_context.py)
on the same build. The 16,385-token mode-10 case matches all four output
IDs. The 262,144-token mode-2 case processes 262,143 batch rows with
122,880 GPU and 139,263 host rows, consumes the final input slot and
emits zero tokens. Its 1,632 KV mirror calls and 3,321,876,096 requested
D2H bytes match the full V3 control. All 15 final model asset hashes
match, the processes close normally and no new Xe fault is recorded.

Retired the closed standalone captures `host`, `short-copy`,
`full-copy`, `tokens-short.txt` and `tokens-full.txt` under
`dflash2-decode-small-kv-physical-v1`. The committed controller recreates
the two token fixtures. The inventory covers 119 files and 26,523,722 bytes.
Its SHA-256 over sorted paths relative to that root, sizes and file hashes is
`1cafae902bff347703fc97d5d2e9ea29eb59ea05c4cee158f48e640ccc526209`.
The RESTORE reader uses the committed result and retains the sealed
`record.json` with SHA-256
`b1c5f7cd7a56d196b52afe4250f9276fe12c11992627510e220334853cb09ea2`.

The [matched RESTORE](../bench/dflash2_decode_small_kv_restore.py) passes
at both capacities. Both processes restore 16,385 tokens from RAM after
a 33-token conversation, then process 118,785 fresh tokens along the
15-chunk mode-16 Direct I/O route. Snapshot, output IDs, active state
and every suffix KV check agree with each other and with the original V3
reference. All 15 asset hashes match at closure and there is no new Xe fault.

The [96K code comparison](../bench/dflash2_decode_small_kv_speed.py) closes at
`27aec6c47`. All six processes finish normally with quiet validation, matching
final model assets and no fresh Xe fault. Each timed request reads 96,204
fresh tokens after the original short warmups, emits 3,195 tokens including
thinking, and accepts 2,173 of 2,248 drafts. The output and reasoning hashes,
prefill work and expert dispatch counts agree within all three pairs. The
same executable uses 1,256 expert slots in both arms.

| Pair order | PP tok/s, standard → smaller | Client TTFT s, standard → smaller | TG tok/s, standard → smaller |
| --- | ---: | ---: | ---: |
| Standard then smaller | 951.538 → 958.333 | 102.489 → 101.743 | 15.5667 → 15.3225 |
| Smaller then standard | 955.007 → 956.119 | 102.136 → 102.012 | 15.4870 → 15.4930 |
| Standard then smaller | 954.505 → 955.789 | 102.192 → 101.989 | 15.5165 → 15.4539 |

The median paired prompt-time and TTFT ratios are 0.998657 and 0.998014.
The paired TG geometric-mean ratio is 0.993532; the capacity-only screen
fails its TG preservation gate. Keep 20,480 cells as the selected layout.
Both arms record 20,162,064 KV lookups in every run. The hit rate drops
from 98.33% to 97.19% and requested miss payload grows from 1,356.5 to
2,278.5 MiB. At the separate 6.29–6.49 GB/s bulk reference, the additional
922.0 MiB takes 0.149–0.154 seconds. The measured decode time differences
range from −0.079 to +3.272 seconds. The footer counts requested bytes.
Use separately observed replacement, dependent fetch and queue intervals
to attribute any reproducible penalty.

The allocation plan including the 512 MiB reserve is 3,162,851,936 bytes
in all six mode-16 requests. Device-reported room beyond that plan is
500.92–500.97 MiB at 20,480 cells and 372.33–372.40 MiB at 12,288 cells.
Startup free VRAM increases by 100 MiB in the smaller layout. The
prefill admission reading moves in the opposite direction and still
admits every 96K request. Record both boundaries in placement checks.

The [expert-capacity comparison](../bench/dflash2_decode_small_kv_experts.py)
closes at `1d672ca24`. The 1,304-slot arm adds one expert in each of the 48
layers, for 98,227,200 more aligned bytes (93.68 MiB). Both arms keep the
12,288-cell scalar KV pool. All six processes read 96,204 fresh tokens on
the same mode-16 Direct I/O prefill route. Each requests 41,499,571,200
expert upload bytes in prefill, closes normally with quiet validation and
records no fresh Xe fault. All 15 final model asset hashes match.

| Pair order | PP tok/s, 1,256 → 1,304 | Client TTFT s, 1,256 → 1,304 | TG tok/s, 1,256 → 1,304 |
| --- | ---: | ---: | ---: |
| Base then extra | 892.530 → 866.050 | 109.479 → 112.725 | 12.6197 → 12.0757 |
| Extra then base | 734.964 → 887.414 | 132.741 → 110.227 | 9.7718 → 12.6239 |
| Base then extra | 892.797 → 899.805 | 109.316 → 108.614 | 12.7764 → 12.6417 |

The median paired prompt-time and TTFT ratios are 0.992212 and 0.993578.
The paired TG geometric mean is 1.069443, driven by the slow second base
sample. The extra slots win only one TG pair. Within each arm the three
output and reasoning hashes, generated counts, drafts and expert work agree.
The 1,256-slot route emits 3,195 tokens and accepts 2,173 of 2,248 drafts.
The extra route emits 3,176 and accepts 2,127 of 2,220. GPU expert hits rise
from 159,452 of 1,570,560 lookups to 165,840 of 1,570,080. CPU routed entries
fall from 1,411,108 to 1,404,240, while distinct CPU jobs rise from 1,133,707
to 1,137,521. CPU jobs per routed lookup rise by 0.367% in each pair.
The prespecified TG repeatability and CPU work gates fail. Keep the
20,480-cell and 1,256-expert production selection.

Startup reports 1,881 MiB free at 1,256 slots and 1,787 MiB at 1,304. At
the later mode-16 prefill admission, device-reported room above the
3,162,851,936-byte plan is 372.39 and 482.16 MiB respectively, with all
residual rows on GPU. The test covers the measured 96K request. The two
readings describe different allocation boundaries.
After the long-prefill handoff, verifier width-one capture reports
235.2–235.3 MiB free at 1,256 slots and 141.5 MiB at 1,304. Widths two,
three and four report 0.0 MiB in all six processes. These are the SYCL
device free-memory readings at graph capture. Any larger allocation
needs its own post-activation and executed-path admission.

The [fixed-budget replay](../bench/dflash2_decode_extra_capacity_replay.py)
at `7b67231a4` holds the original 1,256 stock placements, captured routing,
verifier windows and packed formats fixed. Both arms use up to 98,227,200
added bytes. The uniform arm adds one stock-profile expert per layer.
The ranked arm uses CPU jobs per aligned byte from one half of the recovered
33,287-token prose capture, then scores the other half. The stock replay
conserves all 4,668,262 CPU jobs across the two halves.

| Evaluation half | Stock CPU jobs | Uniform CPU jobs | Ranked CPU jobs | Ranked extra slots and bytes |
| --- | ---: | ---: | ---: | ---: |
| Second, 3,243 windows | 2,581,636 | 2,576,473 | 2,515,299 | 52 / 97,740,800 |
| First, 3,242 windows | 2,086,626 | 2,077,503 | 2,030,962 | 47 / 96,230,400 |

The ranked arm removes 2.37% and 2.24% more CPU jobs than uniform placement.
Requested logical weight bytes fall by 2.17% and 2.22%. This passes the
two-direction replay gate within one prose request. The new profile
must preserve the original residents, fit the exact loader byte cap and
retain checked prefill scratch loans. An engine trial needs measured
allocation and separate code and prose requests before a throughput decision.
For the loader geometry check, insert the ranked additions after the 132
protected stock slots and before the original borrowed tail. Preserve
all 1,124 tail slots in order and their 2,321,664,000 bytes. Use the
existing global loader's cap and stop-pair calculation. The check at
`a1e1090cf` recovers the original 1,256-slot global control with
`--expert-cache 968` and an identical profile digest. The first-half-trained
candidate gives 1,308 effective slots and 2,672,947,200 bytes with
`--expert-cache 1004`. Its forecast loan begins at slot 184 and preserves
the original tail's exact slot order and size. The
[native check](../bench/dflash2_decode_ranked_capacity_restore.py) at `9eb31f093` uses the
retained small-KV build and global loader in both arms. Check stock output
and restored state against the existing per-layer result. In the ranked
arm check the actual 1,308 initialized slots, two borrow/refill sequences,
all resident expert bytes and the restored suffix's absolute KV work.
Both arms pass the same live RAM restore and mode-16 Direct I/O route.
Startup free VRAM is 1,881 MiB at 1,256 slots and 1,788 MiB at 1,308.
Each arm lends 1,124 slots twice and verifies all occupied expert bytes
on both refills. The measured scratch requirement is 2,319,958,528 bytes,
and the actual borrowed region is 2,321,664,000 bytes in both arms.
The RAM snapshot covers 16,385 tokens and 232,840,704 KV bytes, and the
restored suffix processes 118,785 fresh tokens over 15 mode-16 chunks.
All 12 layers match the absolute suffix KV ledger across the two arms.
Both processes close normally with quiet validation, no new Xe fault
and matching final model assets.

The [standalone physical check](../bench/dflash2_decode_ranked_capacity_context.py)
closes at `96dd6545d` on the same profile and small-KV build. Both native
cases initialize 1,308 experts and 12,288 resident KV cells. The short
fixture reads 16,385 inputs and emits four tokens. The full fixture
processes 262,143 batched rows in mode 2, with 122,880 GPU rows and 139,263
host rows, then commits input position 262,144 with zero outputs.
The 12-layer KV ledger verifies all 384 mirrors, 1,632 D2H calls and
3,321,876,096 requested D2H bytes. Both processes exit normally with
no fresh Xe fault and all 15 model asset hashes matching. This closes
the physical and live-restore gates needed for a clean comparison.

The [six-process speed comparison](https://github.com/yqYo1/Strata/commit/6635bcb210875976260f7249c13800b4a2c77cc0) holds the executable, global loader and 12,288 resident KV cells fixed.
All six owners exit normally without fresh Xe faults, and the final 15
asset hashes match. Both 96K thinking-on workloads preserve input hashes,
zero reuse, the mode-16 prefill route and the requested transfer bytes in
every pair. The two layouts produce different generation work. Code emits
3,195 versus 3,355 tokens in every pair. Prose emits 8,618 on stock and
6,770, 6,770 and 5,998 on the ranked runs.

| Workload | Ranked TG change across the three pairs | Geometric mean change | Ranked wins | Median paired PP time / stock | Median paired TTFT / stock |
| --- | --- | ---: | ---: | ---: | ---: |
| Code, first long request | +4.08%, −4.22%, −4.06% | −1.47% | 1/3 | 1.00156 | 1.00191 |
| Prose, second long request | −5.85%, −0.96%, −1.49% | −2.79% | 0/3 | 0.99540 | 0.99555 |

CPU expert jobs per routed lookup fall 0.76% in every code pair and
2.40–3.62% in prose. Jobs per emitted token rise 0.60% in code and fall
2.08–3.29% in prose. These counts and the differing draft yields are recorded
with the sample clocks. The ranked layout fails the TG repeatability gate in
both workloads and prefill preservation in code. Keep the production
20,480-cell, 1,256-slot configuration. Per-lookup work alone is insufficient
as a predictor for selecting the next verifier optimization.

The closed capacity and sustained-generation comparisons end the live
consumer for the 12,288-cell executable. The retirement audit recovers
`2fb2f3efa` and its build controller `e257c2bb7` from the pushed primary,
reconstructs the exact V3-based recipe, and verifies 1,482 compiler inputs
and all 12 executable identities. The recipe SHA-256 is
`6c088e7a634a25391b691af42a2b69b947d494cba82bd8df9d3ffc91a71b478d`.
The retirement scope is
`dflash2-decode-small-kv-build-v1/{build,cache,device,owned,ownership.json,source,tmp}`.
Removed 1,536 files totaling 225,183,493 bytes under the measurement lock.
The clean detached source worktree was also removed after confirming the
original commits remain reachable from the pushed primary. The sorted root-relative path,
size and SHA-256 inventory is
`3ff257f1f68b9b83edcfb4625f67bb354b9366e11e8c9e3ff53f988db119f732`.
Keep the sealed `record.json` with SHA-256
`e60dc48496639cd9fc747847144d9391098429d4d5d71397d21719d490769c07`.
Keep the original V3 executable through the outstanding matched sustained
decode comparison. Its hash and the primary fallback's hash match the
original receipts at this review.

Retired the routine ranked-capacity captures after the raw outcomes and
closed owners matched the sealed receipts and the original pushed results
at `9eb31f093`, `96dd6545d` and `6635bcb21`. The speed record retains SHA-256
`40ceed59167629108b639d8c418fd4dba5d7edfa8c673de6c2a2d76eb050d0e7`.
The sealed RESTORE and physical records and two exact profile files are
retained for reproducing the global-loader placement check. The standalone
controller can recreate its token inputs. Inventory hashes cover sorted
paths relative to each root, file sizes and file hashes.

| Root and retired paths | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-ranked-capacity-restore-v1/{host,stock,ranked}` | 119 | 25,005,917 | `f312f30714442dae50ab73cff1167fe073eca5990f088e1a3a4216e7109e08a5` |
| `dflash2-decode-ranked-capacity-physical-v1/{host,short-copy,full-copy,tokens-short.txt,tokens-full.txt}` | 119 | 26,523,923 | `88dce242244f71195894eeecbc0793e2db1e5b3a63f0d27ce47ebbeee962c754` |
| `dflash2-decode-ranked-capacity-speed-v1/{host,0,1,2,3,4,5}` | 436 | 90,796,105 | `ab7d0c65675c186c48f609255515dcf9b13371dc295c308a19f112566285498b` |

Retired the closed expert-capacity run directories
`dflash2-decode-small-kv-experts-v1/{host,0,1,2,3,4,5}` after matching
all six owner receipts to `1d672ca24`. They contained 436 files and
90,365,591 bytes. The sorted root-relative path, size and file-hash
inventory has SHA-256
`00c07b709b7e1b556ac14420db0c1dff1a3e2e894407f29ccb2aba51b2df7b1c`.
The sealed `record.json` retains SHA-256
`4cccf6aae91a400119562f6786c8ba228dae241775e6331ee5a6d743d1b6b7ff`.

Retired the closed 96K timing and matched RESTORE captures after replaying
the new expert-capacity verifier against all three original smaller-KV logs.
The compact results at `27aec6c47` and `c02c2d9b6` match the sealed receipts.
Each root retains its unchanged `record.json`. The inventories hash sorted
root-relative paths, sizes and file hashes.

| Root and retired subdirectories | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-small-kv-speed-v1/{host,0,1,2,3,4,5}` | 436 | 90,342,661 | `047a624ba013345119720d14605c3c3975913b2e096e31462a92d989b133a5b4` |
| `dflash2-decode-small-kv-restore-v1/{host,standard,smaller}` | 117 | 24,992,164 | `ad6a9e2be4ae4d9c5f5f404434a6bf648ee1532ce8712109a388b91dab98d1e3` |

Retired both short-run output streams of
`dflash2-decode-small-kv-build-v1/device/owned/resident-kv` and of the
`standard/owned/standard` and `smaller/owned/smaller` cases in
`dflash2-decode-small-kv-admission-v1`. The closed receipts preserve useful
data and outcomes. The inventory covers 6 files and 185,048 bytes with
SHA-256 `0701ef06dbc7b76f41b38c716b3a9061119715198141d66efadf4324981b023d`
over sorted state-relative paths, sizes and hashes. Keep the candidate
executable for the matched long-input comparison.
The fixture failed because `qsa_block_topk` had no visible declaration.
The correction in `4fd969361` includes the declaring header. The retry at
`56e6d5f53` passes all four units with no diagnostic: the two generator
units verify 809 and 810 inputs, the layer unit 726 and the fixture 695.
The V3-based result above supersedes that source-only stage. The controller freezes
the `sycl_kv_test --dflash2-kv-resident` invocation in its build record.
Its `validate` stage runs the checked executable with the retained Level Zero
providers and parameter validation. It requires the cold fill, all-hit replay,
eviction, payload and map guards to pass, followed by normal process closure
with no fresh Xe fault. Preserve the component result for a model comparison
with unchanged expert placement. Retire routine traces after source recovery.

### DFlash2 expert service and placement

The independent worker-leaf bracket at `6bbd3e3e1` uses native source
`96832af6f` with the same request, output, reasoning and draft counts. Its two
observed runs use 156.12 and 156.24 CPU ms per emitted token across six expert
threads. Gate/Up accounts for 105.29 and 105.34 CPU ms. Six fully available
cores provide 85.71 CPU ms per token at 70 tok/s. Holding work and the other
CPU leaf times fixed would require reducing total leaf time by about 45%,
or making Gate/Up alone 3.02 to 3.03 times faster. This budget gives zero
extra CPU time to scheduling or work outside the measured leaves. Keep it
separate from the V2 caller-wall budget. Both apply to their measured routes.

The earlier default-route query observation at `55265f9e3` covers
208.368 s of decode. The resident pool-return query consumes 354.338 ms of
wrapper wall time, or 0.170% of decode. Its partner at launch adds 150.074 ms.
This puts the two resident queries at 0.242% on that measured route.

The width-four controller at `14f102cdb` uses the retained 16.694 tok/s
incumbent with two clean processes bracketing separate caller-ledger and
query observations. It checks identical serving inputs and expert work,
binds each observer to the actual request, and records its individual
overhead gate. Existing source and the offline control checks pass. Use
the completed attribution bracket's largest intervals and observed
format bins to choose placement and kernel candidates. Physical RAM
traffic, GPU saturation and the attainable overlap remain unmeasured.

The first clean process at `6dbbf2b02` emits 4,111 tokens at 16.696 tok/s
with 1,449,976 CPU expert jobs, or 352.71 jobs per output. The two worker
observations at `6bbd3e3e1` use the same executable, input, output and reasoning
hashes, draft counts, attention and KV path, and CPU job and entry totals as
the four width-four processes at `e0cb8fc25`. Their format and width counts
also agree with each other. Keep the timings from these two cohorts separate.

Using those format counts, sum `jobs × blob_bytes` for each gate/up and Down
format pair and width in `routes.leaves.format_nt_jobs`. The size for each
pair is constant across the 48 layers of `tests/data/native_experts/iq3_s.txt`
and matches the packed model manifest byte for byte. The sum is **2,956,400,972,800
logical bytes**, or **719.14 MB per output**. At 70 tok/s the same mix would
require 50.34 GB/s if each job read its full packed blob once. The separate
six-thread 256 MiB checksum-read calibration reached 24.03 GB/s of requested
payload. Expert and cache reuse, partial reads and the packed kernel's access
pattern determine actual DRAM traffic.

The 48-layer retained pack has 50,292,326,400 expert bytes. Every blob in
its manifest is already a multiple of the cache's 256-byte slot alignment,
so removing slot padding would save zero bytes. If every logical visit in
this capture reached DRAM, the separate 39.30 GB/s six-core streaming rate
would allow 561.43 MB per output at 70 tok/s, a 21.93% reduction from
719.14 MB. At 42.27 GB/s on three cores the corresponding budget is
603.86 MB, a 16.03% reduction. These are full-visit payload bounds that
exclude decompression work and other memory users. Measure physical traffic
or fixed-work elapsed time before crediting a compressed layout with a gain.

Splitting the same packed-weight visits by projection assigns
1,748,634,496,000 logical bytes to Gate/Up and 1,207,766,476,800 to Down.
Use the quantization block sizes for the 2,560×640 tensors and check the
sum against each layer's packed blob size. At 70 tok/s, one full visit
per job would require 29.77 GB/s for Gate/Up and 20.57 GB/s for Down.
These are conditional logical byte rates from the same 4,111-output
capture. They do not estimate actual cache reuse.

With six fully available CPU cores, moving all Down work to the GPU
would still leave 105.6 CPU ms per emitted token in Gate/Up and hidden
quantization, or an optimistic CPU ceiling of about 56.8 tok/s on this
workload. Removing Gate/Up instead would leave 50.8–50.9 CPU ms per token.
If Down and hidden quantization stay fixed, at least 66.9% of the measured
Gate/Up CPU time must go to leave CPU room for 70 tok/s. These bounds assume
the same generated work, no extra CPU cost and perfect core availability.

The 1,812,670 routed CPU entries give a single-boundary activation payload
of `entries × 640 × bytes_per_value`. At 70 tok/s it is 39.5 MB/s for two
bytes per value or 79.0 MB/s for four. At the independent 6.29 GB/s bulk
copy rate, payload-only time would be 0.090 or 0.179 ms per emitted token.
CPU Gate/Up with GPU Down sends that intermediate to the device and saves
CPU Down service. GPU Gate/Up with CPU Down sends it to the host and saves
CPU Gate/Up service. Neither estimate includes the dependent handoff,
layout conversions, result return, GPU service or selection cost. Before
any equal-VRAM comparison, measure the actual layer handoff and qualifying
device format/width coverage. Increasing the CPU budget alone cannot
remove the GPU dependency chain.

In both worker observations, 1,154,781 jobs (79.64%) handle a single token.
The three largest Gate/Up bins are single-token IQ3_XXS, IQ2_S and IQ3_S,
each with IQ4_NL Down. Together their Gate/Up work is 40.31–40.32% of total
leaf CPU time. Even eliminating all three would fall short of the roughly
45% leaf CPU reduction needed at fixed work and six available cores.

For decode kernels selected by Gate/Up format regardless of Down type,
sum the single-token bins across both Down types. The two pinned leaf logs
in `dflash2_decode_adapt_cost_replay.py` match their original hashes,
request work and total leaf CPU clocks. They give the following eligible
work per emitted token on that capture.

| Single-token Gate/Up format | Jobs per request | CPU ms per emitted token | Share of all CPU leaf time |
| --- | ---: | ---: | ---: |
| IQ3_XXS | 415,143 | 30.17–30.26 | 19.31–19.38% |
| IQ3_S | 228,839 | 21.32–21.36 | 13.65–13.67% |
| IQ2_S | 489,581 | 25.36–25.40 | 16.24–16.26% |

A twofold speedup of just the IQ3_S bin would leave 145.46–145.56 CPU ms
per emitted token, which gives a 41.22–41.25 tok/s CPU-leaf budget at six
fully available cores. The 70 tok/s budget would require removing about
92% of the three selected formats' combined single-token Gate/Up time
if other leaf work stayed fixed. Select the isolated IQ3_S replay for
the next kernel check. Keep expert placement, scheduling and GPU service
reduction in scope for the throughput target. These budgets use summed
CPU leaf time under fixed work and ideal core utilization.

The IQ3_XXS sign comparison targets the largest measured single-token
Gate/Up bin. The direct paired reference builds a 32-lane sign vector from
four table entries per chunk. The fixture candidate uses BMI2 PDEP to place
the four seven-bit codes in separate bytes, restores each parity bit with
unsigned XOR folds, then expands them into the same AVX2 signs. Both arms
use the original packed grid, activation sign instruction, integer scales,
block FMA order and final reduction. The candidate is independently authored
from this fork's IQ3_XXS layout and the instruction contract. It leaves the
ordinary decode and prefill dispatch alone.
[PDEP instruction contract](https://www.intel.com/content/dam/develop/external/us/en/documents/cpp_compiler_classic.pdf#page=1475).

Use [the existing pair controller](../bench/sycl/cpu_roofline/iq3_pair.py)
with `--expanded-signs` once the current capture closes. Compile the
CPU-only Zen 3 fixture with the same packed model slices, compiler and
GGML oracle. Each timed process checks all 128 sign indices in each of the
four positions and compares actual rows bitwise against GGML. The six
processes use the existing opposite-order cells for 128 and 640 rows on
hot and rotating expert sets, with the original timer and guard checks.
Require a repeat gain on rotating weights before using a decode-pool
comparison. Kernel timing, CPU/GPU overlap and sustained model timing
remain separate gates.

The CPU comparison closes at `ff88ddd5e`. All six processes pass the
sign check, 2,016 real-weight row checks before and after timing, and all
240 timed batches. The expanded signs reduce time in every pair across
all eight cells. With rotating weights and prequantized inputs, the
paired geometric-mean time falls by 3.47% for 640 rows and 4.48% for 128.
With activation quantization charged, the reductions are 4.52% and 4.69%.
The next comparison uses the dispatch-inclusive decode pool on matched
captured jobs. Compare ordinary GGML, the existing opt-in pair with its
table, and the same pair with expanded signs. This separates the effect
of switching to the paired dot from the benefit of changing its signs.
Set `STRATA_IQ3_PAIR` to `0`, `1`, or `expanded` before starting the
CPU-only sign fixture. Run the existing pool check for each value before
timing to verify the selected IQ3_XXS row count and prefill dispatch.
Reuse the eight held-out layer batches in the existing fixed replay with
descriptor `931fa301`. Its 97 single-token IQ3_XXS jobs out of 201 total
make the mixed replay more sensitive to this change than the full model.
Use the archived `38006368a` pool replay controller's process-local
selector and route-audit pattern. Collect the same mixed and IQ3_XXS
layer clocks in three independent blocks, rotating which of the three
selectors runs first. Keep other dispatch choices and worker affinity fixed.
Check route and work counts, full pool time and the original prefill
dispatch. Keep deployment selection pending.

The [pool controller at `316dc8ef5`](https://github.com/yqYo1/Strata/blob/316dc8ef5/bench/sycl/cpu_roofline/fixed_replay.py)
adds `--iq3-signs` for this comparison. It takes the existing `prepare`,
`build`, `check` and `measure` stages under the measurement lock. The
same-build phase fixture checks the prefill and decode routes for every
selector. The eight captured batches provide a second check of actual
decode rows and identical outputs, followed by nine clean timing processes.
Each process records the mixed pool replay and the IQ3_XXS width-two and
width-four cells. A cell advances only when both whole-pool and Gate/Up
times improve in every paired block for its comparison. Recover the three
controller and fixture changes from that commit after the placement-clock
bracket closes, then perform the serialized CPU build and runtime checks.

The comparison closes at `fa2f92d4a`. On the same build, all three
prefill/decode route checks return the same output checksum. Nine timing
processes cover the eight original batches, 201 expert jobs and 226 routed
entries with five pinned workers. Each supplies five eligible samples per
shape. The table reports paired geometric time ratios against stock.

| CPU replay | Table signs, pool / Gate/Up | Expanded signs, pool / Gate/Up | All paired timing gates |
| --- | ---: | ---: | --- |
| Mixed work | 0.9780 / 0.9722 | 0.9736 / 0.9640 | Both |
| IQ3_XXS, two-token verifier width | 1.0216 / 1.0095 | 0.9605 / 0.9419 | Expanded |
| IQ3_XXS, four-token verifier width | 0.9735 / 0.9635 | 0.9812 / 0.9616 | Table |

The four-token expanded route has one slow pool pair (1.0197). The
two-token expanded route also beats the table producer in all three
pairs. Scope the next opt-in to the measured decode paths. Keep the
worker's single-row eligibility separate from the outer verifier width.
Test paired table at width four and paired expansion at width two
independently against stock, then test their combination with the same
prefill path and decode placement. The fixture leaves model throughput,
prefill/TTFT preservation and other widths open.

The opt-in `STRATA_IQ3_PAIR` values are `width4-table`, `width2-expanded`
and `by-width`. Only the ordinary row-split CPU pool of an unsplit,
single-stage SYCL decode verifier receives the outer width. At that pool,
select once per batch and publish with the existing worker protocol. The
selected helpers still require an IQ3_XXS single-row expert job and the
original CPU dispatch checks. Expanded signs are available in the Clang
Zen 3 BMI2 build. Other builds fall back if the helper is unavailable.
The old `0` and `1` settings and the fixture's `expanded` mode keep their
original meanings. Decode width selectors leave prefill, plus decode
widths one and three, on their prior dispatch.

Use `fixed_replay.py --iq3-window-signs` for the same-source CPU comparison
of the two scoped controls and the combination. Four cyclic blocks keep the
original routed batches, weight slices and worker affinity. For each arm,
the untimed audit conserves the exact selected and expanded row counts at
each width and checks the existing phase fixture. The timing processes
disable those observers. Compare enabled shapes and the mixed CPU pass,
and keep the component result separate from the 32K-or-longer model,
agent and physical-context qualification. The audited model footer keeps
legacy `IQ3_GU_DELTA` stable and gives the width-scoped modes a separate
`IQ3_GU_WIDTH_DELTA` record.

The checked CPU states at `9825f8f94` conserve 62,080 eligible NT1 rows.
The width-four control selects 41,600 table rows. The width-two control
selects 20,480 expanded rows. The combined control selects both with the
same output and prefill/decode fixture checksums as stock. The committed
`560cf9ceb` syntax runner checks the committed source with the retained
oneAPI compiler settings. Both generator targets, `expert_source.cpp`
and `verify.cpp` pass with 810, 811, 719 and 877 verified dependencies.
This check covers the new SYCL call sites. Model qualification still
requires a coherent linked build and a separate same-binary comparison.

The width-scoped CPU comparison closes at `1167eb3fd` with four audit
processes, sixteen timing processes and 240 eligible samples. Both
output checksums agree across every applicable arm. Against stock, the
width-two expansion gives pool/Gate-Up ratios of 0.9768/0.9636 in the
width-two cell, with every pair faster. The width-four table gives
1.0067/1.0012 in its cell and misses the repeated gain criterion. The
combined selector gives 0.9720/0.9597 at width two and 0.9896/0.9834 at
width four. Its mixed-pass ratio is 0.9862 for total pool time, with one
pair above one. Of the separately scoped changes, width-two expansion meets the gate
against selector `0` on its own shape. The mixed pass and other settings
remain component observations.

Recovering the retained 96K launch shows `STRATA_IQ3_PAIR=1` in the
prefill, continuation and placement timing references. Close the first
native plan before compilation. Its `0` and `width2-expanded` arms would
replace the existing table path outside the measured width. The CPU
results against selector `0` remain valid within their original scope.
`table-width2-expanded` keeps the retained table producer at all other
decode widths. The corrected comparison against selector `1` closes at
[`330a1f864`](https://github.com/yqYo1/Strata/commit/330a1f864fac3162d52f717de09233d047d7c297)
with two audited cases, eight timing processes and 120 eligible samples.
The 62,080 paired rows are conserved and only 20,480 width-two rows use
expansion. The replay output and prefill/decode checksums agree. The width-two
pool ratios are 0.9560, 1.0888, 0.9757 and 0.9812. Geometric-mean ratios are
0.9991 for the pool and 0.9955 for Gate/Up. The second pair is slower in both
clocks and also varies in the unchanged width-four cell. Keep all four pairs
and the original gate failure. Retain the production table selection and
retire the scoped experiment and unexecuted native controller. No model
build or GPU job launched for the corrected comparison.

The corrected fixture recovery matches 213 project inputs, 641 compiler
inputs, 22 external link inputs, the recorded recipe and both executables.
Retired the completed `cpu-fixed-expert-iq3xxs-retained-table-v1` descendants
except `record.json` after verifying owner closure and reachability of the
source and result on `feature/sycl`. The 163-entry inventory contains
19,826,334 regular bytes, SHA-256
`5141e49b2951f54f51279358163385a038ab6b93a38d47dc203659483482ffbf`.
The retained receipt SHA-256 is
`f9abd0dc290d5eed23d07ea8757b0757d11f9fa6b2ffc0f1f7850efaa8b88ae4`.

The completed width-scoped CPU build recovers 213 project inputs and
641 actual compiler inputs, plus 22 external link inputs and both final
executables. The corrected replay consumes its committed result. Retire
its built outputs and the uncompiled first native plan's source view.
Preserve both original root receipts.

| Scope under tuning state | Entries | Bytes | Inventory SHA-256 | Retained `record.json` SHA-256 |
| --- | ---: | ---: | --- | --- |
| `cpu-fixed-expert-iq3xxs-width-signs-v1/{build,cache,compiler-inputs.json,execution.json,external-inputs.json,owned-build,owned-check,owned-measure,replay.txt,tmp}` | 187 | 19,885,969 | `89b9a07ea9661a941041a5260edb33760e62b89213a847104152f82a2ed01604` | `414f856d7b44e7376f8cbf42bb599677a3aa27d5b54a560c0ed3c85673ff6349` |
| `dflash2-decode-iq3-window-native-v1/{source,owned,tmp,cache}` | 1,420 | 19,209,563 | `bd19c6bdfae386ebc83bd54805d18c7345046c19d673d373d4b534f08744cb5f` | `a9acca4de0d4e3c672465ff8910cc6200761ad3cfaf386c00cbfbf22fb6cc971` |

Retire the completed IQ3_XXS comparison and the rejected SMT comparison
before building the width-scoped fixture. Their original Git sources and
recipes recover 213/212 project inputs, 641/634 compiler inputs and 22
external link inputs each. The executable hashes, compiler databases and
original replay descriptors match. The width-scoped experiment consumes
the committed IQ3_XXS result and the shared original route capture,
which remains available. Keep both original root receipts.

| Scope under tuning state | Entries | Bytes | Inventory SHA-256 | Retained `record.json` SHA-256 |
| --- | ---: | ---: | ---: | --- |
| `cpu-fixed-expert-iq3xxs-signs-v1/{build,cache,compiler-inputs.json,execution.json,external-inputs.json,owned-build,owned-check,owned-measure,replay.txt,tmp}` | 169 | 19,810,710 | `8161d3669d877db62dbb345af2ca1f4dd829902c0c1e8e83b559a6c2e147cda6` | `10244a5ccb09b7b329c23f3409a3bcbc98b52544f9be9a46a17b4260fbe4698a` |
| `cpu-fixed-expert-smt-v1/{build,cache,compiler-inputs.json,execution.json,external-inputs.json,owned-build,owned-check,owned-measure,replay.txt,tmp}` | 160 | 16,218,250 | `194803925475836abb69b77c22f2f0f7e19a86beaf63a94d0deb2ccf10e21c9e` | `d0e6b4d9efc4727969e5941b3d44e15ee872ccc3205aa265ece3427261cf0782` |

At the original code work mix, applying the 3.47–4.69% rotating-weight
component reductions to the full 30.17–30.26 CPU ms of eligible Gate/Up
work would save 1.05–1.42 CPU ms per output, or 0.67–0.91% of the measured
CPU leaf budget. This sensitivity assumes the same reduction on every
eligible job, prior to any placement change. Use it to size the pool
measurement and prioritize changes that remove whole groups of expert
jobs. The comparison does not estimate CPU/GPU overlap or model TG.

The fixed-quota ranking replay at `410332a8f` uses the separate native
varied-prose capture at `b28a9372b`. Its 33,287-input, 11,783-output request
uses 6,485 verifier windows. Replay of the incumbent conserves 4,668,262 CPU
jobs, 5,982,938 routed CPU rows, all NT bins and 9,529,065,216,000 logical
blob bytes. Select experts per layer using only the first 3,242 windows.
Score against the original profile on the remaining 3,243 windows.
All profiles use the same 1,256 slots and 2,575,206,400 bytes of aligned
allocation.

| Profile | CPU jobs on held-out windows | CPU rows | Logical CPU blob bytes |
| --- | ---: | ---: | ---: |
| Incumbent | 2,581,636 | 3,359,952 | 5,266,123,776,000 |
| Rank by first-half distinct jobs per window | 1,928,873 | 2,361,989 | 3,923,950,464,000 |
| Rank by first-half routed rows | 1,924,474 | 2,351,266 | 3,915,350,502,400 |

The routed-row ranking replaces 1,124 slots and saves 25.46% of held-out CPU
jobs and 25.65% of logical CPU weight visits. It assigns 1,008,686 more rows
to the resident GPU path. The holdout is the second half of the same request,
so it measures within-request rank persistence after a long observation.
The earlier code-only static rank saves just 0.046% of jobs on the separate
prose request, and its traced cache-loan check at `489ac7c6c` raises CPU jobs
by 7.57–8.19% on the six synthetic requests. Keep the stock static rank.

The projection-granular replay at `c40be6f89`, run after the 126,977-token
process closed, conserves the original full-request stock counters. It uses
the same prose windows, first-half distinct-job rank and per-layer byte caps.
The table scores the held-out half. Intermediate readback counts the extra
requested 640-element FP32 transfer for each split row.

| Placement | CPU Gate/Up jobs | CPU Down jobs | Logical CPU weight bytes (TB) | Extra intermediate readback (GiB) |
| --- | ---: | ---: | ---: | ---: |
| Stock full experts | 2,581,636 | 2,581,636 | 5.266 | 0 |
| Ranked full experts | 1,928,873 | 1,928,873 | 3.924 | 0 |
| Three quarters of slots reserved for full experts | 1,868,217 | 2,046,398 | 3.951 | 0.552 |
| Half of slots reserved for full experts | 1,818,197 | 2,169,439 | 3.995 | 1.102 |
| One quarter of slots reserved for full experts | 1,764,723 | 2,392,635 | 4.120 | 2.040 |
| Gate/Up only | 1,716,822 | 2,736,969 | 4.352 | 3.523 |

Maximizing training logical weight bytes saved selects full experts in
all 48 layers. Gate/Up-only residence removes a further 11.0% of CPU
Gate/Up jobs relative to ranked full residence, but adds 41.9% more CPU
Down jobs and 10.9% more logical CPU weight visits. Give the bounded
full-expert counting and placement comparison priority. Revisit the split
only with an execution design and measurements that can price the Down
handoff, synchronization and GPU work. Physical DRAM and PCIe traffic and
model latency are unmeasured in this replay.

For a CPU-service sensitivity against ranked full residence, let `G` be the
Gate/Up jobs avoided and `D` the new CPU Down jobs. At positive marginal CPU
costs `C_GU` and `C_D`, a split only saves CPU service when
`C_GU / C_D > D / G`, before charging the handoff. These are the thresholds
for the same held-out prose requests and expert byte budgets.

| Full-expert quota | Gate/Up jobs avoided | Down jobs added | Break-even ratio |
| --- | ---: | ---: | ---: |
| Three quarters | 60,656 | 117,525 | 1.938 |
| Half | 110,676 | 240,566 | 2.174 |
| One quarter | 164,150 | 463,762 | 2.825 |
| Gate/Up only | 212,051 | 808,096 | 3.811 |

The separate code capture at `6bbd3e3e1` averages 298.6 μs of Gate/Up and
143.4 μs of Down CPU service per job, a ratio of 2.082. Applying those means
as a sensitivity gives a 1.26 CPU-second saving for the three-quarter
quota and an increase for the other splits. The three-quarter quota also
requests 0.552 GiB (about 0.094 s at the independent bulk-copy rate) of
intermediate readback. The CPU sums and the isolated copy do not predict
elapsed time. Prose-specific marginal cost, dependent transfer latency and
GPU service could change the result. Gate/Up-only residence removes 33.50%
of the stock CPU Gate/Up jobs on this replay. Counts alone cannot establish
the 66.9% CPU time saving needed in the separate code budget. Keep full
experts as the measured baseline and isolate per-miss work and verifier
critical-path costs before adding a split-residency trial.

The earlier `f6e3af5fa` replay offers the smaller runtime comparison. After
256 windows it projects a 3.27% suffix CPU-job reduction with 96 in-layer
swaps and 197,913,600 requested bytes in each direction. Use the same
decode counts in both arms after separately checking counting overhead.
Charge resident GPU work, publication and exact restoration of the original
profile before the next prefill. Compare a separately reserved sustained
workload and verify prefill preservation. The long-observation reader is
recoverable with `git show 410332a8f:bench/dflash2_decode_residency_replay.py`.
The counters describe assignment and logical work. Actual DRAM traffic and
end-to-end latency remain open.

Evaluate whether the prompt itself can seed a smaller request-local
placement before decode starts. The layer-major prefill route already
owns per-expert counts after its existing router readback. Sample those
host-owned counts after the checked drain for each completed window.
Accumulate the whole prompt and its final 8,192 rows by layer, with
absolute positions formed from the pass start and the window's local
row. Read the counts before the window resets its route owner. Each
48-layer, 512-expert 32-bit histogram occupies 98,304 bytes. Start
with fresh requests and bind the range to the planned batched rows.
The final prompt token can go through the separate verifier, so use
the observed prefill extent when checking ten entries per covered row.
For a window that straddles the 8,192-row cutoff, use `offsets()` and
`source_rows()` on the same route owner. Rows are ascending within
each expert's span. Find the cutoff with a lower bound in that span
and count the remaining entries. Full-window counts suffice only
when the whole window lies inside the range. Reject missing, repeated
or out-of-range windows before ranking; a reused prefix has no such
fresh routing evidence.
[Existing prefill grouping and drain](../src/prefill/moe_window.inc)

Use `STRATA_SYCL_PREFILL_MOE_RANK_END` in an owned diagnostic process to
select the known exclusive end of one long request's batched rows. The
observer emits both counts after each accumulator window's checked HC
drain. It uses the pass start and the window-local offset for the
absolute start, including across recursive sweeps. Run one long input
per process so each workload has its own pinned end. The replay must
bind the records to the actual request and verify every layer covers
the expected range before it consumes any decode trace. Keep this
observer disabled for speed measurement.

The source audit at `ccbab4b5e` recovers all 1,328 dual-image inputs
from Git and matches the committed donor recipe. Five reversible edits
and one independent host fixture make up the observer projection. The
audit uses committed receipts for the retired intermediate builds.
After the zero-copy comparison closes, build the projection with the
pinned recipe and pass the same-build host boundary fixture before the
four diagnostic captures. Retain the ordinary and dual-image engines
through this temporary third build, then review the observer and its
raw traces at replay closure.

Use each request's prompt counts to select a frozen rank before reading
the decode trace. Replay the same 1,256-slot layout and the existing
96-swap and 197,913,600-byte caps, keeping the protected 132 slots.
Score unique CPU jobs and logical weight bytes on the subsequent
decode, first across the opening 128 outputs and then the remaining
outputs. Use independently captured code and prose requests. Start
a serving comparison only after a repeated reduction on both workloads.
Charge publication at the prefill-to-decode handoff, restoration before
the next prefill and the extra resident GPU work. Keep the deployed
placement during this replay.

The observed 96K startup lends 1,124 of 1,256 slots to prefill. The
existing checked refill issues each lent slot's previous expert before
publishing residency. If the replay qualifies, evaluate substitutions
of equal-sized experts in the same layer among slots already due a
refill. Verify the actual lent map at the request boundary. Count
upload bytes and compare publication and restoration clocks before
advancing to a speed test.
[Checked refill and publication](../src/program/generate.cpp)

The [layer-quota replay](../bench/dflash2_decode_layer_quota_replay.py)
uses the same verified prose trace and holds out its second half. It keeps
the first 132 stock experts and the exact width of every one of the 1,256
slots. Rank the remaining experts by unique CPU jobs from the first half.
Compare the stock map, a new within-layer ranking, and a ranking across
layers with the same aligned slot size. The third arm can change layer quotas
with 2,575,206,400 total arena bytes and the same 2,321,664,000-byte loan
tail. Each full global profile places a maximum-size excluded expert at the
first excluded position to preserve the loader's actual stop rule.
Advance to native admission only if the held-out CPU jobs and logical bytes
both fall against both controls. On the native build, compare the original
per-layer stock map with the same rank/slot map loaded globally first. Verify
actual mapping, byte accounting, occupied loan/refill, short handoff and
RESTORE before a profile comparison. Real traffic and latency require separate
measurements. The replay captures only compact workload results and ranking
hashes. Defer generating profile files until a named native trial needs them.
The first attempt at `46b767500` stopped before reading the trace because
the old physical checkout path for the stock profile had been retired.
The reader now recovers that tracked input from the original capture's
source revision and requires its hash to match both the recorded profile and
the working repository's profile. The original capture and hashes stay fixed.

The [decode-only capacity replay](../bench/dflash2_decode_extra_capacity_replay.py)
prices hypothetical extra residency after releasing long-prefill scratch.
Preserve all original 1,256 slots in order, then append prefixes of one
ranking at 256, 512 and 768 MiB. Rank nonresident experts by CPU jobs per
aligned slot byte on the captured training half. Measure job, row and
logical weight-byte savings on the unchanged held-out half. These caps
are hypotheses. Before a native trial, measure post-handoff headroom and
charge added upload, GPU work and retirement before the next prefill.

The replay at `a5328e29d` reproduces the original 4,668,262 CPU jobs. On
the holdout, the extra caps admit 137, 272 and 402 experts and remove 6.30%,
12.05% and 16.89% of CPU jobs, respectively. At 768 MiB the logical weight
visits drop by 0.890 TB (16.90%). These are same-work replay counts. Use
`dflash2_decode_extra_capacity_replay_v1` for the exact tested byte budgets,
rank hashes and sample counts. Check actual post-prefill headroom and
maximum allocation before choosing a native capacity test.

All three closed placement processes report 1,781 MiB free at startup and
845,776,220 accounted drafter bytes on each long request after activation.
The 96K prefill path reports a per-allocation maximum of 10,132,807,680
bytes. These observations are taken at different boundaries. The long
prefill destructors retire request scratch before cache refill, while the
draft arena is loaded after refill and the prompt tap owner is then released.
The existing loan audit observes free memory before the draft activation.
The three closed 96K processes leave at least 525,243,808 bytes above the
prefill plan's reserve; the 126,977-input primary run leaves 65,571,840.
Charging the replay's first 268,211,200 bytes at startup would consume
more than the latter margin, with other allocations fixed. A startup
trial needs an actual route check even if its 96K admission succeeds.

The stock native serve route now accepts the opt-in
`STRATA_SYCL_DECODE_HANDOFF_MEMORY=1` observer. It records byte-precise free
and total memory and the current expert arena immediately before prefill,
after refill, after DFlash2 activation and tap release, and after the last
decode commit completes if a window ran. Use a separate diagnostic process.
Bind the four ordered records to the same accepted prompt, actual split-prefill
allocation limit and unchanged stock placement. A missing query stops the
diagnostic. Source `b72ed4fb0` passes the retained serving target's C++20
`-fsyntax-only` check with oneAPI 2026.2 `icpx`, with no compiler output and
closed process ownership. The pinned compile database SHA-256 is
`660138a4f65f93f17485225cad35b3155ba262644b14dca894013d1d8e1e5e4b`.
The [handoff diagnostic controller](../bench/dflash2_decode_handoff_memory.py)
rebuilds the original source and targets with only the serving generator
observer changed. It checks the restored stock profile, two fresh
94,209-input requests and two fresh 126,977-input requests, with each
length in its own process. Keep the qualified prefill and decode references
through this temporary third generation and retire the observer build after
the diagnostic closes. The isolated configuration passes with 1,327 exact
source files and the original eleven-target recipe. Only the serving
generator is overlaid. CMake's new compile database is pinned in
`dflash2_decode_handoff_native_v1`. The build closes with 139 fresh objects,
1,475 verified compiler inputs and all 11 executable identities. The
`strata` binary SHA-256 is
`1c7531daa1667461952eb5a808e04090eb07bf5cf51e7c2f1cc13493393e8ecc`.
The model plan binds that binary and 820 committed inputs to both pairs of
original request hashes, with 94,209 followed by 126,977 input tokens.
Both current-source frontend probes pass. The 94,209- and 126,977-token
processes close normally without new Xe faults. All four fresh prompts keep
the expected mode16 route, expert arena, draft width and 24-output scope.
The final model asset hashes match. Free memory in bytes is:

| Input | Request | Before prefill | After refill | After draft activation | After decode |
| ---: | --- | ---: | ---: | ---: | ---: |
| 94,209 | First long request | 1,154,351,104 | 761,860,096 | 217,968,640 | 217,772,032 |
| 94,209 | Subsequent long request | 955,392,000 | 761,659,392 | 217,763,840 | 217,763,840 |
| 126,977 | First long request | 1,154,351,104 | 694,493,184 | 180,158,464 | 179,961,856 |
| 126,977 | Subsequent long request | 955,396,096 | 694,292,480 | 179,953,664 | 179,888,128 |

The reported single-allocation limit is 10,132,807,680 bytes. The lowest
decode free-memory sample is 179,888,128 bytes (171.6 MiB), leaving an
88,323,072-byte shortfall against the replay's first 268,211,200-byte slice.
Keep the stock expert arena and test the head allocation reduction first.
Keep diagnostic durations out of the speed comparison.

The separately prepared 3,072-page KV pool would remove 103,809,024 bytes
of K8V8 payload and 491,520 bytes of slot metadata before allocator effects.
Apply the combined change only as a sensitivity calculation. Start with the
lowest post-decode free-memory reading above and the 65,571,840-byte prefill
margin beyond the existing reserve at 126,977 inputs. Assume the smaller
pool and larger startup expert arena change both budgets by their requested
bytes, with the original loan extent and all other allocations held fixed.

| Additional startup expert bytes | Remaining decode free bytes | Remaining prefill margin bytes |
| ---: | ---: | ---: |
| 134,217,728 (128 MiB cap) | 149,970,944 | 35,654,656 |
| 268,211,200 (first 256 MiB replay slice) | 15,977,472 | −98,338,816 |

The 256 MiB slice would exhaust the measured long-prefill margin under this
model. The matching 128 MiB [capacity replay](../bench/dflash2_decode_extra_capacity_replay.py)
adds 70 ranked experts in 133,529,600 bytes. On the held-out half of the
original prose trace it saves 87,691 of 2,581,636 CPU jobs (3.40%) and
167,777,766,400 of 5,266,123,776,000 logical weight bytes (3.19%).
The compact result is `dflash2_decode_extra_capacity_same_budget_replay_v1`.
The smaller KV and two roughly 94 MiB expert additions have since been
measured. Both the uniform and ranked additions miss their sustained
decode gates. Keep the 20,480-cell and 1,256-expert production layout.
The larger replay cap remains a fixed-route workload estimate. Before
another capacity trial, require new evidence of graph-backed decode
headroom and a reason to expect fewer jobs per emitted token.

Recovered all 1,327 build inputs and the relocated recipe at `212cc99cb`,
including 1,475 compiler inputs, 139 objects and all 11 executable hashes.
Both model owners were closed when the two scopes below were retired.
Each root now contains only `record.json`. Both retained phase executables
and all four receipts match their pre-retirement hashes. Inventories hash
sorted tuples of state-relative path, bytes and SHA-256.

| Scope | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-handoff-native-v1` except `record.json` | 1523 | 223655597 | `c5cc173c8f7874a846cb11fdc4db103c46ad396784c24d8d345e32d2b108208f` |
| `dflash2-decode-handoff-memory-v1` `host`, `0` and `1` | 146 | 25058990 | `dbbb63d8a2fc9144f43841368fdf86acedf2a0a1cd6ecf0d63c96c334eb27eb1` |

The existing successful layer-major runs already verify that this runtime
exposed and returned the Intel free-memory query during prefill. The
reported bytes, per-allocation limit and physical residency are distinct.
Follow a positive post-activation margin with a separate bounded allocation
and completed device-page touch/readback on the same runtime before making
a coexistence claim.
The reviewed cache-lifetime audit confirms that existing captured hit
readers use one cache base and a residency table. A contiguous startup
tail keeps that representation at the cost of persistent capacity. A
request-local arena requires a graph-visible lookup for both allocations
and checked reader retirement before unpublishing the extra slots. Recheck
the 256 MiB budget after a measured reduction in existing decode allocations.

The 94,209-token observations make the DFlash2 vocabulary projection a
capacity candidate. `Dflash2Drafter::bind` gathers the 106,299 configured
vocabulary rows out of the resident 248,320-row canonical Q6_K head. Each
row is 2,100 bytes. The duplicate accounts for 223,227,900 bytes, or
212.9 MiB, and the same allocation appears in both requests' launch logs.
The unchanged vocabulary map has SHA-256
`b1e1d3a7a9e4bf862dcd5923ce661fb59bbd07907e594df5cf86a62ac235cb91`.
It contains 15,377 contiguous runs and one backward jump. The gathered
copy and indexed view visit the same logical weight bytes. The indexed
addresses span more pages, so measure their GPU service cost.

Test a DFlash2-only Q6_K entry that reads the canonical head through the
existing device vocabulary map. Preserve its output row order, exact
MMVQ arithmetic, Q8_1 input, top-k mapping, queue ownership and borrowed
head lifetime. Leave the gathered implementation available for the
comparison. Verify all selected rows and widths, boundary and nonmonotonic
IDs, buffer guards and actual dispatch before timing. The archived MTP
indexed packed-DPAS result uses a different kernel and reference; recover
its time and guards from `a0ede5973` and its recorded comparison.
Compare the DFlash2 head change alone first. Measure end-to-end memory at
the same handoff marks and sustained decode separately. Evaluate any
additional expert residency as its own change once real allocation coverage
and capacity allow it. Preserve long-prefill and RESTORE admission at both
steps and in any combined candidate.

Source `9866bec75` adds `STRATA_SYCL_DFLASH2_INDEXED_HEAD=1` for canonical
Q6_K with a draft vocabulary. The startup log reports the indexed path
and owned head bytes. The `--indexed-q6-head` fixture compares gathered
and indexed output bits at 256 and 2,560 input elements over seven draft
widths, including tail, invalid row and canary cases. Head release already
refuses any still-live DFlash2 owner, and the long request destroys that
owner before release and binds the next owner after restoration. The
[isolated build](https://github.com/yqYo1/Strata/blob/5a187fc59/bench/dflash2_decode_indexed_head_build.py) overlays the
five changed sources and the previously measured memory observer, then
rebuilds all primary targets with the same recipe. Configuration passes
with 1,327 exact source inputs, 522 controller inputs and the original 11
targets. The build verifies all 1,475 compiler inputs, 139 fresh objects
and 11 executable identities. The `strata` SHA-256 is
`0722edfc2fb1db9a0bc57c77ade047065cf16474de38c8fdec149c8d2f93bf23`.
The [traced GPU fixture](https://github.com/yqYo1/Strata/blob/5a187fc59/bench/dflash2_decode_indexed_head_fixture.py)
binds the new test to this build and the retained loader and runtime.
All 14 cases pass bitwise parity, invalid-row and output-canary checks.
The traced native process exits normally, ownership closes and validation
reports no fresh Xe fault. The model admission reads the committed fixture
result. After inventory verification, retired
`dflash2-decode-indexed-head-fixture-v1/indexed` and preserved the root
receipt and executable hashes. The six files occupied 4,348,547 bytes with
SHA-256
`13a6b856107cba6163b4e5b16c5358ad88925fc7d3febe9a55634d1fd3b90e0d`
over the sorted state-relative path, byte-count and SHA-256 tuples.

The [indexed head memory comparison](https://github.com/yqYo1/Strata/blob/5a187fc59/bench/dflash2_decode_indexed_head_memory.py)
uses the same executable, stock expert arena and two exact 126,977-token
bodies in each arm. Each request checks its actual head path, drafter-owned
bytes and all four memory boundaries. The gathered arm runs first and the
indexed arm uses a fresh process. The allocation-probe gate requires matching
recorded work, positive free-memory deltas at both decode boundaries and
enough reported room for the existing 268,211,200-byte candidate. A separate
device allocation and touch/readback will test physical capacity. Use a
separate sustained comparison to judge throughput. Both current-source
frontend probes pass with the pinned 823 controller inputs and exact
request bodies. The gathered arm closes normally with no fresh Xe fault.
Each request observes 223,227,900 owned head bytes. The first and subsequent
post-decode queries report 179,892,224 and 179,818,496 free bytes,
respectively. The indexed arm closes normally with no fresh Xe fault and
records zero owned head bytes in both requests. Actual mode16 prefill,
expert work, KV residency and draft counters match the gathered control.
The indexed post-decode queries report 179,892,224 and 179,822,592 bytes,
for gains of zero and 4,096 bytes. The after-activation gains are also
zero and 4,096 bytes. The second indexed request reports 261,099,520 fewer
free bytes before prefill, then reaches the same after-refill value.

The lowest indexed decode result leaves an 88,388,608-byte shortfall
against the proposed expert budget. The allocation-probe gate fails.
Keep the gathered selection. The follow-up diagnostic used the same executable
and the existing `client_resources.snapshot` reader at the
owned prefill-only request gates. Compare deduplicated Xe client requested
and resident VRAM with the SYCL free-memory marks. This tests whether
driver allocation or residency changed despite the free-memory result.
[DRM client memory counters](https://docs.kernel.org/gpu/drm-usage-stats.html#memory).

The [Xe memory comparison](https://github.com/yqYo1/Strata/blob/5a187fc59/bench/dflash2_decode_indexed_head_drm.py)
reverses the original process order and reuses the two exact 126,977-token
requests in each arm. The host reads Xe counters at each existing begin and
end gate while the client is waiting, for four snapshots per process. Retain
per-client requested, resident and shared bytes with the owned native
identity. Require unchanged, private client membership within each process
and matched work across arms before aggregating VRAM deltas. Associate the
end readings with the native post-decode marks. Admission of additional
allocations and clean speed still have separate evidence requirements.

Both arms close normally with no fresh Xe fault. All four requests match the
frozen input, prefill route, expert work, KV placement and draft counters.
Each native process has one private DRM client at all four boundaries. Its
reported requested and resident VRAM totals agree at every sampled boundary.

| Request boundary | Indexed minus gathered, Xe VRAM | Indexed minus gathered, SYCL free VRAM |
| --- | ---: | ---: |
| First begin, before prefill | −223,285,248 B | 0 B |
| First end, after decode | +4,096 B | −4,096 B |
| Second begin, before prefill | +4,096 B | −261,103,616 B |
| Second end, after decode | 0 B | 0 B |

The initial 212.94 MiB per-client reduction is consistent with removing the
gathered head. It disappears by the first post-decode boundary, including
when running the indexed process first. Aggregate counters cannot assign the
intervening growth to particular allocations. Keep gathered selection and
close this capacity candidate. The 256 MiB expert allocation remains below
its admission gate. Use a separate decode experiment for the CPU result copy
and any further residency changes.

The shared contiguous-head review closes the source-level queue question for
`968e71988`. The target head and the DFlash2 drafter allocate through the
compatibility adapter. `cudaMalloc` registers a device USM allocation in the
selected runtime, and `cudaStreamCreateWithFlags` creates the drafter queue
from that runtime's context and device. `Dflash2Drafter::bind` already checks
the full target span on this queue. A contiguous borrowed prefix can use the
same registered span check for its exact byte extent.
[SYCL USM context rules](https://github.khronos.org/SYCL_Reference/iface/usm_basic_concept.html#usm-accesses-must-be-within-the-sycl-context-used-for-allocation).

`NativeHead` owns the allocation. At an eligible long-prefill boundary the
request destroys and drains the old drafter before detaching the target head.
Restore allocates target storage again, and the new drafter binds only after
it is ready. Any borrowed prefix
must follow that existing lifetime and keep the release refusal on routes
with a live drafter. `cudaFree` checks registered queues and releases only the
original allocation base. The explicit verifier graph retirement covers
future submissions across detach and restore.

Keep the gathered layout selected. A reordered target would first need
matched C1 and C4 tests that emit logits in canonical token order while
retaining the existing gathered draft. Preserve the configured draft row
order and tie behavior when testing a borrowed prefix separately. Before a
model trial, account for application-owned device bytes and Xe resident bytes
at owner destruction, refill, draft binding and decode completion. The prior
indexed trial saved the startup allocation and finished with a gap of
88,388,608 bytes. Advance the extra-expert experiment only after a separate
completed allocation and device touch/readback admits its requested bytes
at the decode boundary. This capacity check has separate TTFT, sustained
decode and full-context qualification.

The Xe comparison reads the closed head-memory result at `6cae88023`,
its exact executable and frozen request hashes. That result preserves the
phase bytes and all request gates. Retired its `host`, `0` and `1` directories
under `dflash2-decode-indexed-head-memory-v1` after verifying the inventory.
The root receipt and executable hashes are unchanged. The inventory contains
146 files, 25,295,661 bytes,
and hashes to `913d712ab541ffd026bfc802d358ab2a9d91536331ed26e4c96dfc1045e3e570`
over the sorted state-relative path, byte-count and SHA-256 tuples.

The indexed-head experiment is closed at `5a187fc59`. Its source-only change
at `9866bec75` and the four one-off controllers are retired from the active
tree. The original commits preserve the source and evidence. Verified the
recovered Git projection, actual compiler and linker inputs, and all 11
executable hashes before retiring the comparison generation. Retained the
root receipts with verified hashes and the independently validated prefill
and decode engines. The same sorted inventory format identifies these scopes.

| Root and retired paths | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-indexed-head-drm-v1/{host,0,1}` | 146 | 25301020 | `bdf3484ddc94ca87a5afdc94123eee6e783cba6770cc0fe5a68513bbcd85ea2a` |
| `dflash2-decode-indexed-head-native-v1/{build,cache,owned,ownership.json,source,tmp}` | 1,523 | 224263473 | `f1252cd7fa60ceabbc4d208f8ddb7b3cbe805fa33f5c341bec0eb9e73e780cab` |

The replay at `e3d371974` verifies 4,668,262 original stock CPU jobs.
Training uses the first 3,242 verifier windows and evaluation uses the
remaining 3,243. All arms preserve the same protected members, 1,256 slot
widths and loan extent. The simulated global loader requests 968 maximum-size
slots and stops after the exact 1,256-slot budget.

| Held-out map | CPU unique jobs | CPU routed entries | Logical packed bytes visited |
| --- | ---: | ---: | ---: |
| Stock | 2,581,636 | 3,359,952 | 5,266,123,776,000 |
| Within-layer rerank | 2,013,072 | 2,475,778 | 4,086,496,000,000 |
| Across equal-size layers | 1,967,341 | 2,409,104 | 3,999,896,140,800 |

The cross-layer map lowers CPU jobs by 23.79% against stock and 2.27%
against the within-layer control. Its logical bytes fall by 24.04% and
2.12% respectively, passing the prospective replay gate. Its layer quotas
range from 16 to 45. The packed rank-order identities are `07362e5b275d`
for stock, `f731c6a0fd04` for within-layer and `2863acb7b313` for cross-layer
(SHA-256 prefixes). The measured workload supplied both halves. Check the
exact stock global layout and prefill/RESTORE control first, then use separate
workloads to measure whether the change reduces decode time.

The cost-weighted replay at `037164c91320b2b290cbaadbebd3497de95e4834`
uses the two closed worker observations at `6bbd3e3e1` to estimate CPU
leaf work by Gate/Up format, Down format and rows per job. Match the
original 33,287-token route at `b28a9372b` and keep all 1,256 slot sizes,
the first 132 experts and the prefill loan extent. Both rankings learn
from the first 3,242 windows. In the remaining 3,243, the count and
cost-weighted ranks visit 1,967,341 and 1,969,204 CPU jobs and
3,999,896,140,800 and 4,002,498,560,000 logical weight bytes. Modeled
summed CPU leaf time moves from 864.771 to 865.138 seconds. The weighted
rank lowers the training cost but misses both held-out conditions.
Keep the count rank. These timings model worker effort on the fixed
trace. Actual request latency and physical traffic remain unmeasured.
The original commit preserves the `--leaf-cost` reader for reconstruction.

### Decode Gate/Up task claims

The [IQ2_S packed-index comparison](https://github.com/yqYo1/Strata/commit/3195517619999690dad02cb73ff0a87e5e86c9c3)
closes nine independent processes on the same build. Each reads 96,204
tokens and emits 3,195 with thinking enabled and 2,173 of 2,248 drafts
accepted. The three paired packed-index/current-lookup decode ratios are
1.013806, 1.010294 and 0.995064. The median rates are 15.924 and 15.874
tok/s. Median paired prefill and client TTFT ratios exceed one, so
packed-index fails preservation. Pairing alone passes the code screen
with a 0.256% geometric-mean decode gain. Both choices require a separate
decision before wider testing. Keep the current serving choices and close
this build's execution consumer. The varied-prose cohort was unrun.

Recover the projected source and original recipe at `24a600333` and
`efae51514`, including all 1,328 source files, 1,478 compiler inputs,
30 external link inputs, 143 objects and 14 final executables. Preserve
the original build receipt's false aggregate ownership field. Every
recorded command has an empty session, with no live owner, and the nine
serving processes close normally. The listed paths and two empty directories
were removed under the measurement lock from
`dflash2-decode-iq2-packed-native-v2`. The original commits remain reachable
from `feature/sycl` at `8662092db`; the finished local and remote child
branches were retired.

| Path | Files and links | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `build` | 200 | 225,324,560 | `8aea7d8489fc0f0c9c191d6378fd6b1bda4c388f7dba3bd19e5ab6880ec0135c` |
| `source` | 1,328 | 18,677,937 | `0e56e4b04710395093f3531118fbb6c435acafb099f59357d0e480fbba177fb9` |
| `owned` | 4 | 2,689,147 | `a07603f0b5f5800229e1c45a5874145d9b73d371ff2a35ccbe92ecf1a25cdb18` |

The reviewed Zen 3 report recommends trying coarser work claims with
unchanged packed arithmetic. The [CPU replay](https://github.com/yqYo1/Strata/blob/bed3f9f91/bench/sycl/cpu_roofline/decode_gu_groups.py)
keeps fifteen logical row partitions and five pinned worker cores with the
caller reserved. A claim handles one, two or four existing partitions in
order. The existing epoch, retirement and per-phase barriers remain in use.
There are 15, 8 or 4 Gate/Up claims per submission. Hidden quantization and
Down retain their original scheduling. The selector is compiled only in the
explicit CPU fixture target build.

Replay IQ3_XXS, IQ3_S and IQ2_S Gate/Up with IQ4_NL Down. Use eight single-row
expert jobs per batch and eight submissions per pass from the held-out
DFlash2 route. The hot case repeats its first batch and the rotating case
covers more than 64 MiB of actual packed weights. Check exact output bits,
buffer guards, actual claims and affinity before and after timing. Run three
cyclic independent process rounds with five batches of at least one second
per arm. Reconcile completed claims with the iteration count in every timed
batch. Advance a format and group only if all three rotating comparisons
improve both Gate/Up time and total pass time. The group of four can leave
one worker idle at the start, so its reduced claim count must also pass the
end-to-end comparison.

Preparation at `bed3f9f91` recovers the original route and freezes the six
descriptors and exact shard slices. All cases have 64 single-row jobs in
eight submissions. The hot cases use 15,769,600–18,636,800 packed bytes and
the rotating cases use 124,185,600–142,105,600 bytes. The verified Zen 3
fixture passes all 18 correctness cases and finishes 54 independent timing
processes. Each has five eligible timing batches. The rotating results below
are geometric means of the three paired total-time ratios.

| Gate/Up type with IQ4_NL Down | Two partitions per claim | Four partitions per claim |
| --- | ---: | ---: |
| IQ3_XXS | 1.120 | 1.322 |
| IQ3_S | 1.135 | 1.207 |
| IQ2_S | 1.098 | 1.290 |

Both group sizes take longer in every hot and rotating pair, on both the
Gate/Up and full-pass clocks. The group-claim changes fail the component gate.
Keep one partition per claim. The control validates work, placement and claim
counts. The results leave worker imbalance, weight traffic and arithmetic
cost unresolved. Use the existing worker-scaling methods with fixed native
expert work and a matched streaming control before attributing the gap to
memory bandwidth or scheduling.

The compact result at `9f19d2c6d` retains all 270 timing batches and the
original build identity. Verified the original Git source, actual compiler
and linker inputs and executable before retiring the build and run outputs
under `cpu-decode-gu-task-groups-v1`. The 226 retired files occupy
16,258,030 bytes. The sorted inventory SHA-256 is
`501b57ad0cd4392634ed9e4edd6349cba9ec289b51fa024fdc26a49368500213`.
The root receipt is unchanged. The grouped-claim fixture and test-only
scheduler are retired from the active tree. The measured source remains
recoverable at `bed3f9f91`.

The [fixed CPU replay](../bench/sycl/cpu_roofline/fixed_replay.py) now has a
locality comparison for the Gate/Up interval. Use the first eight ordered
CPU jobs from width-two window 4,801 in each of layers 0 and 17 of the same
held-out descriptor used at `cd60b5041`. Keep both packed-weight formats,
seeded activations, row order, five pinned workers and the reserved caller.
Both arms allocate four identical weight copies. Each pass submits the same
eight jobs four times, either reusing one copy or cycling through all four.
The active address footprints are 17,408,000 versus 69,632,000 bytes for
IQ3_XXS and 18,636,800 versus 74,547,200 bytes for IQ3_S.

The first preparation stopped before creating its run directory because the
capture referenced a retired worktree. The reader now checks the tracked
profile against the capture digest and the identical bytes at its original
source revision. It preserves the original resident membership and descriptor.

Check complete serial output, every copied weight byte, buffer guards and
affinity. Gather per-worker calls and rows in separate observed processes.
Use three counterbalanced clean process pairs per format with five timing
batches each. Compare whole-pass and Gate/Up intervals and keep the observed
worker distribution as context for interpreting the pair.

The CPU build verifies 633 actual compiler inputs. All four observed cases
pass exact serial-output and worker-accounting checks. The 12 clean CPU
processes complete 60 eligible timing batches. Table times are medians of
process medians. The percentage changes are geometric means of the three
paired rotating/hot time ratios per format.

| Gate/Up type | Hot pass | Rotating pass | Full-pass time change | Gate/Up time change |
| --- | ---: | ---: | ---: | ---: |
| IQ3_XXS | 2.737 ms | 2.812 ms | +2.56% | +1.28% |
| IQ3_S | 3.297 ms | 3.386 ms | +2.51% | +1.71% |

Rotating takes longer in every pair on both clocks. The effect is modest for
this repeated eight-job shape, with actual worker assignments recorded in the
separate observed runs. Keep reducing routed CPU work and measuring verifier
service before choosing a larger locality rewrite. Physical DRAM traffic, the
last worker's completion latency and model speed need separate evidence.

The active 96K decode reference logs that its 46.84 GiB CPU expert arena
uses the anonymous 4 KiB fallback. The explicit hugetlb pool is empty, while
Linux has process-advised transparent huge pages enabled. The later 33K JIT
confidence control also reports zero `AnonHugePages` and zero hugetlb bytes
over 51.28 GiB of anonymous RSS at one live sample. Ask whether page
size changes the price of the existing routed jobs before changing arena
allocation. The [fixed replay page mode](../bench/sycl/cpu_roofline/fixed_replay.py)
keeps the existing two rotating weight workloads and uses the measured decode
pair selectors. Both arms use the same aligned mapping and bank strides.
`MADV_NOHUGEPAGE` and `MADV_HUGEPAGE` select the policies for this mapping.
Read its `AnonHugePages` before and after the work in each process, requiring
zero in the control and at least 90% in the candidate. Require exact output and a lower
whole-pass median in all three pairs for each advancing shape. First touch
and page inspection are outside timing. This checks the CPU component with
about 70 MiB of rotating weights, separate from 46.84 GiB serving readiness
and GPU overlap. Run it after the frozen model cohort. [Linux THP behavior](https://docs.kernel.org/admin-guide/mm/transhuge.html)

The 33K V3 control uses the same CPU expert source, headers and phase selectors
as the live tree's page replay scope. Its startup receipt records 23,983
requested explicit 2 MiB pages, an empty hugetlb pool and failed `mlock` before
the ordinary anonymous arena's buffered load. The two replay slices use
IQ3_XXS and IQ3_S with IQ4_NL Down. Of the first eight jobs in each slice,
seven and six respectively have one token row. The measured replay must keep
the same job lists and actual backing check. Freeze every anonymous THP size
policy as well as PMD size and global defragmentation policy, since the kernel
may fall back to smaller sizes on the advised mapping. `AnonHugePages` measures
PMD-mapped anonymous bytes. Keep these checks outside the timed interval.
[Linux THP accounting and per-size policy](https://docs.kernel.org/admin-guide/mm/transhuge.html#monitoring-usage)

The V1 check closes at `5f0b4b0ed` with a JSON reader rejection after the
first base-page process exits normally. Its output appended the integer
value of a multi-character C++ literal instead of closing the JSON line.
The V2 producer emits the correct delimiter. Use a fresh build and the same
shape, worker, page-coverage and timing criteria. The failed V1 receipt is
recoverable from Git and supplies no timing or THP admission evidence.

The [closed V2 replay](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-pages-current.json)
at `6e310ebb8` verifies 640 compiler inputs and closes all 16 CPU processes.
All four correctness cases pass, and the 12 timing processes contribute
60 clean timed batches. Each 4 KiB mapping has zero PMD huge backing and
each advised mapping has full PMD huge backing before and after replay.
All three pairs improve whole-pass time for both shapes. The intervals
below are medians of process medians. The percentage uses the three
paired ratios' geometric mean.

| Gate/Up type | 4 KiB pass | 2 MiB pass | Paired whole-pass time change |
| --- | ---: | ---: | ---: |
| IQ3_XXS | 2.771 ms | 2.740 ms | −1.31% |
| IQ3_S | 3.511 ms | 3.368 ms | −3.08% |

The [full-size admission](../bench/results/2026-10-15-pr6-recovery-audit/cpu-full-arena-thp-current.json)
uses the production buffered loader, six readers and the actual 46.84 GiB
private arena. Both processes close normally and match the sampled data at
both ends of every layer. The 4 KiB process has zero PMD backing. The advised
process gets 8.28 GiB of PMD backing, 17.68% of its mapping, below the frozen
90% gate. Keep the ordinary production allocation. This pair covers host
loading only. The 49.3775 s and 44.9805 s load intervals were collected in
that order, so file-cache state and device activity can affect the difference.
The next decode comparison should prioritize reducing the number of CPU
expert jobs and the GPU verifier's critical path. A future page-size proposal
needs a mechanism that can reliably change backing at the actual arena size.
The full-size fixture and smaller replay builds have no remaining execution
consumer. Verify exact original recipes, sources and executable identities
before retiring them.

The Ryzen 5 5600X exposes six sibling pairs. The serving pool uses one
logical CPU on each of five worker cores and reserves the sixth core for
the caller. The fixed CPU replay compares five workers against seven
and ten using the same worker cores. The seven-worker case adds siblings
on the first two worker cores, and the ten-worker case adds all five.
Keep the caller's expert participation and reserve its sibling from other
workers. Use the same four captured verifier windows, with IQ3_XXS, IQ3_S
and IQ2_S Gate/Up and IQ4_NL Down. The first two formats' eight batches
have the original selection hash. The four added IQ2_S batches bring the
total to 300 expert jobs, including 266 for one token. This covers the
three largest measured single-token Gate/Up bins. Keep the decode pair
settings and verify affinity and exact outputs. Each process times the
complete mixed-format replay first, then the four batches of each format
in separate cells. Record five whole-pass, Gate/Up and Down samples per
cell in three independently ordered process blocks. The mixed-format pass
still determines whether a worker count advances. The separate cells
identify a format whose response differs from the aggregate. A repeated
whole-pass gain warrants a separate serving comparison with the GPU and
prefill active.
[Replay controller](../bench/sycl/cpu_roofline/fixed_replay.py).

The repaired near-capacity executable at `1efd0750d` uses the
`968e71988` pool source and header in its projection. Its measured
configuration uses five workers and the default physical-core affinity.
Its decode IQ2/IQ3 pair selectors match the SMT fixture. The current
fixture selects `PoolAffinity::WorkerSmt` from `74d296414` directly.
The [closed SMT replay](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-smt-current.json)
passes the output, placement, work and timer checks. The three whole-pass
time ratios against five workers are 1.058, 1.026 and 0.853 for seven
workers, and 1.131, 1.129 and 0.953 for ten. Each mapping is slower in two
blocks and fails the repeated improvement gate. Keep five workers with
the computing caller. GPU overlap, physical RAM traffic and model speed
need separate live measurements.

The [fixed replay](../bench/sycl/cpu_roofline/fixed_replay.py) also compares
`STRATA_IQ_SINGLE_EXACT=0` and `iq3s` through `--iq3s-single`. The latter
selects the already parity-tested native single-token IQ3_S Gate/Up entry
only in decode. Keep the original eight batches, five worker cores, packed
weights, IQ3_XXS pairing and multi-token dispatch. Of the captured jobs, 81
are single-token IQ3_S. Verify exactly 103,680 candidate GU rows in a
separate audited control, from the pool and its serial check, and compare
the guarded output digests across every process. Use three independent
counterbalanced, unobserved pairs with five eligible samples per process.
Require lower GU and total pool medians in all three pairs. This compares
the exact single-stream entry with GGML through the production row-split
pool, separate from the prior paired IQ3_S experiment.

The [closed IQ3_S result](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-iq3s-single-current.json)
uses source `38006368a` and a build with 633 verified compiler inputs.
Each replay covers 201 expert jobs, 226 routed entries and 374,425,600
bytes of unique packed weights. The check processes report zero candidate
rows in the reference and exactly 103,680 in the candidate. All eight
processes return the same guarded output digest and close normally.
The six counter-free timing processes supply 30 eligible batches.

| Pair | Gate/Up ms, reference → IQ3_S | Whole pool ms, reference → IQ3_S |
| --- | ---: | ---: |
| 1 | 15.812 → 15.487 | 21.217 → 20.961 |
| 2, reverse order | 15.885 → 15.518 | 21.354 → 20.968 |
| 3 | 15.846 → 15.160 | 21.208 → 20.455 |

Paired geometric mean time falls 2.907% for Gate/Up and 2.192% for the
whole pool. Both clocks improve in every pair. This passes the CPU
component gate. An isolated model comparison must bind the production
dispatch to the same format and keep prefill and expert placement fixed.
The replay does not measure PCIe, GPU overlap or model throughput.

The isolated model build projects
the two CPU selector files from `c0db4198f` onto the measured `968e71988`
engine. Its inputs match the replay's AVX2 arithmetic source and the
primary CPU selector preimages. Retain the primary recipe and link the
existing GGML parity fixture against the same CPU library. Keep the
ranked-refill and smaller-KV options outside this source projection.
After parity, compare `STRATA_IQ_SINGLE_EXACT=0` and `iq3s` in fresh
processes with the same expert map. Verify the actual native decode work
before clean model timing. The separate route-census phase reference
remains needed through its pending comparison. Retire this temporary
candidate at a failed model gate or closing timing decision.

The isolated build finishes with 140 fresh objects from 135 translation
units and 12 executable identities. Run its existing `iq_single_exact_test`
once without arguments in the pinned build environment, with a 30-second
wall limit. Require normal closed ownership, no diagnostic stderr and the
exact 384 single and 80 paired GGML parity and row-canary result. This host
fixture uses the same CPU library as the serving executable.
It exits zero and returns that exact result with empty stderr and closed
ownership. The compact proof pins it to the serving executable's build
receipt under `dflash2_decode_iq3s_parity_v1`.

The two bounded model runs read
33,287 tokens through the dedicated layer-major prefill and emit the same
48 IDs with 21 of 30 DFlash2 drafts accepted. The CPU census matches all
48 expert residency masks and 17,075 jobs, including 2,970 single-token
IQ3_S jobs. Both processes exit normally with quiet validation and no fresh
Xe faults. The census establishes eligible work. The production executable
omits the test-only per-row selector counter.

The 96K timing comparison changes
only this selector on the same executable. It uses three counterbalanced
independent pairs with the fixed global expert map and the two thinking
workloads. The six processes complete normally with all final assets checked
and no fresh Xe fault. The table uses the paired geometric-mean change in
decode throughput and the median paired changes in prompt time and TTFT.

| Workload | Matched generated work | Decode tok/s | Prompt time | Client TTFT |
| --- | ---: | ---: | ---: | ---: |
| Code, 96,204 input tokens | 3 of 3 pairs | −0.754% | +0.442% | +0.424% |
| Prose, 96,274 input tokens | 2 of 3 pairs | −0.420% | +1.072% | +1.073% |

Code has one positive decode pair and prose has two. The last prose pair
emits 8,618 GGML and 9,053 IQ3_S tokens, with different drafts and expert
work. Treat that pair as workload throughput. The three GGML repeats span
15.571–15.891 tok/s for code and 11.108–11.371 tok/s for prose. The comparison
fails sustained gain, prompt-time preservation and TTFT preservation.
Keep GGML on the selected model route. The compact result retains the six
processes and the decision under `dflash2_decode_iq3s_speed_v1`. The CPU
fixture's gain applies to its captured work. [Original build and comparison
controllers](https://github.com/yqYo1/Strata/tree/369ea6cb1/bench).

At `369ea6cb1`, the recovery audit matches 1,327 Git source files and 521
controller inputs, the recorded compiler/link inputs, 140 objects and 12
executable identities. The six terminal timing receipts match the committed
samples. Retired the temporary build and both model-run output trees. All
three original `record.json` receipts and 23 retained phase-reference
executables match after removal. Removed this experiment's format selector,
CPU replay mode and model controllers. The original comparison is recoverable
from the published commit. The inventory hashes cover sorted state-relative
file paths, byte counts and SHA-256 digests.

| Root, excluding `record.json` | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-iq3s-build-v1` | 1,529 | 227,143,188 | `9a9f2b06753cd6d1862cefe40e79ffe0b2db345f13c16f726cef58b3f1831fe1` |
| `dflash2-decode-iq3s-model-v1` | 118 | 25,213,590 | `f1bf5c524a997a3a49b26e23984f866014030556865aa0f55b5ec89b06c743fd` |
| `dflash2-decode-iq3s-speed-v1` | 436 | 90,760,069 | `b36b85ab4d2f1e05a609c6753a2ce81fc20f41af8044059224a2dc1eabd69623` |

The timed CPU fixture has no live executable consumer. Its source and results
are reachable from `feature/sycl` at `14180e833`. The recovery check matches
210 project inputs, 1,376 GGML inputs, all 633 actual compiler inputs, the
external linker and runtime inputs and the final executable. The eight
processes have closed. Retired the descendants of
`cpu-fixed-expert-iq3s-single-v1` under the tuning state root and verified
that only its original `record.json` remains. The 93 files total
16,164,268 bytes. SHA-256 over
sorted run-relative paths, byte counts and file hashes is
`9e8274aeca70722e211780434302e3f55624a933d4ffe62989fb9bce633a6cd3`.

The [closed CPU result](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-locality-current.json)
at `0b7646e0c` retains all samples and the exact build recipe. Retired
`cpu-fixed-expert-locality-v1` and verified its absence. Recovered the project and
GGML source from Git and verified the actual compiler and linker inputs,
runtime identities and executable. The closed inventory has 110 files and
16,503,343 bytes with SHA-256
`9277f3d5034636228953e60f273a02269c494243834bfbcf3376cbee7d89f2b2`
over the sorted compact JSON list of relative paths, sizes and file hashes.

The same [fixed replay](../bench/sycl/cpu_roofline/fixed_replay.py) has a
`--schedule` comparison for the dependency between Gate/Up, hidden
quantization and Down. The reference retires all Gate/Up row tasks,
quantizes the intermediates on the caller, and starts a second pool epoch
for Down. The candidate keeps these three operations in one claim per
expert and retires all jobs before returning. Its scratch and output
ownership remain per job. It uses the regular pool's claim and retirement
protocol. Only the CPU replay build can select this candidate.

Replay the original eight held-out batches with 13–36 distinct jobs per
batch, 201 jobs and 226 routed entries in total. The weights cover IQ3_XXS
and IQ3_S with IQ4_NL Down and the inputs exercise one to three rows per
expert. Use five pinned workers and the caller, with the current DFlash2
IQ3 selection. Check serial-output bits and guards in each arm. Three
counterbalanced pairs each time the full eight-batch pass first. Then time
the two captured batches for each combination of Gate/Up format and width.
Use five eligible timing samples per group in each process, with separate
warm-up and the existing timer-overhead check. Reconcile jobs and logical
packed bytes with the original descriptor for each group.

| Gate/Up and verifier width | CPU jobs per captured batch | CPU token rows per captured batch |
| --- | --- | --- |
| IQ3_XXS, width two | 20 / 13 | 20 / 14 |
| IQ3_XXS, width four | 36 / 35 | 39 / 39 |
| IQ3_S, width two | 17 / 14 | 20 / 16 |
| IQ3_S, width four | 35 / 31 | 40 / 38 |

Require the by-expert median to be faster in all three pairs for the
proposed scope. A broad follow-up requires the full replay and all four
groups to pass. A group that passes independently can enter a separate
scoped check. Earlier Down20 synthetic data included regressions and
some mixes exceeded the width-four routing limit. These two batches per
group are legal captured work, with seeded activations and a narrower
repeated working set when isolated. Treat scope results as component
evidence for those batches. A gain includes changes in balance, locality
and epoch costs. Per-stage wall times from the split scheduler do not
transfer to the candidate's overlapping worker stages. Native serving and
hardware throughput claims require separate evidence.

The first timing attempt at `8191a29dd` passes both host correctness
cases. Its first timed process hits the 180 CPU-second limit after
31.011 wall seconds with 22 of 25 samples and no success marker.
The owner exits with SIGXCPU and is reaped. The attempt has no eligible
pair. The retry uses the same executable hash, workloads, order, sample
floor, timer limit and decision. It gives each process 300 CPU seconds
within the same 60 wall seconds.

The comparison at `b4500d7f5` closes with all six processes and 150
timed samples. Exact outputs, job counts and worker placement pass in
every process. Use the original phase-split CPU scheduler for width two.
Restrict the early-publication follow-up to width four, where both
format cells pass all three pairs.

| Replay scope | By-expert over split time, three pairs | Geometric mean |
| --- | ---: | ---: |
| All eight batches | 0.9305 / 0.8480 / 0.9666 | 0.9136 |
| IQ3_XXS, width two | 0.9778 / 0.7926 / 1.0618 | 0.9371 |
| IQ3_XXS, width four | 0.8368 / 0.7186 / 0.9239 | 0.8221 |
| IQ3_S, width two | 1.0878 / 1.0710 / 1.0736 | 1.0774 |
| IQ3_S, width four | 0.9742 / 0.9780 / 0.9684 | 0.9735 |

The production reference and candidate both use five workers plus the
caller in this fixture. Measure the same width-four work with the
caller reserved before attributing an overlap gain to the early callback.
[CPU scheduling results](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-schedule-current.json).

The width-four `--handoff` replay measures four arms across the same four
captured layers. All use five pinned workers. The caller either computes
with the stock scheduler, stays reserved with the stock scheduler, stays
reserved with the by-expert scheduler, or observes first-pair readiness
in the by-expert scheduler. Measure five samples per format and arm in
three independently started, counterbalanced blocks. Use the identical
137 expert jobs and bitwise output checks. The early arm divides the pool
call at the actual publication callback, retaining time through retirement
and the outer wall clock. The measured tail bounds the available CPU-side
overlap. A format can advance when hiding that tail would leave positive
headroom against stock with caller participation in each block. GPU graph
costs and actual overlap need their own measurement.
[CPU replay controller](../bench/sycl/cpu_roofline/fixed_replay.py).

The replay at `7d38b0680` closes all 12 timed processes with 120
eligible samples and exact work, guards, affinity and numerical results.
Each format row sums two captured layers. The values are medians over
the three independent blocks, in milliseconds.

| Format | Stock with caller | Stock reserved caller | By-expert reserved caller | Early reserved caller | Early readiness | Time after readiness | Ideal headroom versus stock |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| IQ3_XXS | 5.402 | 6.073 | 5.731 | 5.747 | 3.126 | 2.638 | 2.272 |
| IQ3_S | 6.026 | 6.833 | 6.857 | 6.818 | 4.059 | 2.767 | 1.962 |

The early arm costs 0.346–0.390 ms more than stock for IQ3_XXS and
0.774–0.812 ms more for IQ3_S across the matched blocks. The integrated
trial must recover those intervals and charge the extra GPU work and
submission costs. Both formats have positive CPU-only headroom in all
three blocks. The replay keeps the early strategy eligible for a
combined CPU/Arc test.
[Handoff result](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-handoff-current.json).

Keep `cpu-fixed-expert-handoff-v1` as the current fixed-work CPU
reference through the combined replay. The earlier scheduling result
supplies its width-four eligibility from Git.

The `--prefix-help` comparison reuses those 137 jobs and five pinned
workers. The caller may claim only first-pair dependencies and publishes
after the same completion counter reaches the original prefix length.
Compare against the reserved caller in three independent pairs for each
format. Record first-pair readiness and full pool retirement separately.
The build covers 633 compiler inputs. Both correctness processes pass
bitwise outputs and the captured, empty and full-prefix callbacks. All six
timing processes and 60 eligible samples close on the same executable.

| Format | First-pair readiness time ratio | Full pool retirement time ratio |
| --- | ---: | ---: |
| IQ3_XXS | 0.9210 | 0.9309 |
| IQ3_S | 0.8509 | 0.9197 |

Both clocks improve in every pair. Advance the bounded claim to a
decode-only model comparison using the same two-half graph and placement
in both arms. Check first-half GPU submission, output and draft work,
prefill, TTFT and whole decode. CPU replay accounts for the jobs and pool
overhead. Measure the GPU overlap on the model route.
[CPU replay result](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-prefix-help-current.json).

The model selector `STRATA_SYCL_DECODE_T4_PREFIX_HELP=1` applies only with
the early T4 schedule. The verifier owns the result count through the
synchronous pool call. With the existing T4 audit active, a separate line
records the caller's completed prefix jobs per checked width-four window.
Require zero jobs in the control and positive participation on the enabled
route, with unchanged prompt taps, active state and draft work in the short
probe. For timing, keep the two-half GPU kernel choice fixed and compare
the first-pair helper against the reserved caller on one new native build.
The `--prefix-help` build, shared-plan check, short model and 96K timing
stages reuse the existing T4 controllers. The initial isolation uses the
original early T4 kernels in both arms. The build checks the six-file
native difference from the original recipe and both measured CPU formats.
The paired short probes compare the same 82-token body, exact state and
work and verify actual caller participation. The long plan uses three
96K pairs and keeps the existing runtime validation and owner gates.
At `db885d640` the plan pins 1,337 project inputs. Configuration completes
with SYCL enabled and the pinned oneAPI compiler. The coherent build at
`529948493` checks 141 fresh objects and 13 executables with zero uncovered
inputs. The same-build host policy and traced Arc shared-plan checks pass
at `3af39f5fa`. The combine fixture passes its numerical and buffer guards,
loads the expected providers, and closes with quiet validation and no fresh
Xe faults. The 82-input model plan at `5e602169e` compares the reserved
caller and prefix help on the same engine, with 23 eligible layers and
the original dense DPAS choices in both arms.
Both 82-input/32-output processes reproduce the checked prompt taps,
output, active inference state, draft totals and width sequence. Both
retire seven width-four windows with 46 dense C4 calls. The caller
completes zero prefix jobs in the reserved arm and 363 with help enabled.
Both processes exit normally with quiet validation and no fresh Xe fault.
Advance to the six-process 96K comparison on this exact executable.

The first 96,204-input pair matches the request, output, reasoning,
drafts, expert work, verifier windows and logical prefill work. Both
arms generate 3,440 tokens and accept 2,268 of 2,376 drafts. Caller work
goes from zero to 40,393 prefix jobs. Decode improves from 15.400 to
15.908 tok/s (+3.30%), prefill from 939.11 to 941.96 tok/s and client
TTFT from 103.811 to 103.498 s. Both owners close without a fresh Xe fault.
The reverse-order pair closes at 15.679 tok/s reserved and 15.976 tok/s
with help. The request, visible answer and logical prefill work match.
The reserved arm generates 3,440 tokens, accepts 2,268 of 2,376 drafts
and replays 680 width-four windows. The helper arm has different reasoning,
generates 3,358 tokens, accepts 2,236 of 2,327 drafts and replays 667
width-four windows. Client TTFT is 103.465 s reserved and 103.626 s with
help. The observed rate rises 1.89%, with different decode work. This
pair fails the matched-work requirement of the speed screen.

The final pair matches decode work and improves from 15.751 to 15.921 tok/s
(+1.08%). Prefill falls from 940.28 to 908.91 tok/s and client TTFT rises
from 103.687 to 107.233 s with the same logical prefill work. All six
independent processes close successfully with no fresh Xe fault. The
geometric-mean TG ratio is 1.02089 across all three pairs and includes the
unequal second pair. The predeclared fixed-work speed screen fails. Keep
the selected reference and use stock scheduling for the separate placement
trial. This audited result does not qualify clean throughput.
[Original samples](../bench/results/2026-10-15-pr6-recovery-audit/fused-moe-service-current.json).

The closed caller-help result at `494d91b2e` has no remaining executable
or raw-output consumer. The placement build reads its predecessor's
committed recipe and source identity. The retirement audit recovered the
1,337 native project files, matched 1,481 compiler inputs and 30 link
inputs and verified all 13 executable sizes and hashes. The primary
reference remains selected and matches its original executable. Under
the measurement lock, retired the following paths and verified that
only the unchanged `record.json` remains in each root. Each inventory
hashes sorted relative paths, byte counts and file hashes.

| Root and paths selected for retirement | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-t4-prefix-help-native-v1/{build,cache,owned,ownership.json,source,tmp}` | 1537 | 236806193 | `eb8a203fb6fb1e4a5123aa41cc23490a9756c194498a35e20f2b621025ded3cd` |
| `dflash2-decode-t4-prefix-help-speed-v1/{0,1,2,3,4,5,host}` | 436 | 91199545 | `089c215e7855b9e1840ca06335e07aa21814eb80ea50557b66b9e159c9f72866` |

The 96K controller reads the compact short-model proof and the coherent
engine build. The two closed short validations have no remaining raw-output
consumer. Retired 103 files totaling 23,601,467 bytes under the measurement
lock after verifying the pushed result at `591cfc4ef`. Both receipts and
the candidate executable still match. The inventory excludes `record.json`
and hashes sorted paths, sizes and hashes.

| Root | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-t4-prefix-help-shared-plan-v1` | 11 | 524,909 | `8f52fb36638cf665d074a9e875073e437b3eddad04ae54919cc447d2a047c41e` |
| `dflash2-decode-t4-prefix-help-model-v1` | 92 | 23,076,558 | `c64f265f6488d5b739c9a9cee5492b1e63408a833d260deffe2c5a65603214fa` |

The closed roots below have no active consumer beyond their receipts.
The recovery audit verifies each build's 210 Git project files,
1,376 Git ggml files, 633 actual compiler dependencies, link inputs and
original recipe. The retired paths are the contents below except
`record.json`, with inventory hashes over sorted relative paths, byte
counts and file SHA-256 values.

| CPU fixture root | Original result | Files | Bytes | Inventory SHA-256 |
| --- | --- | ---: | ---: | --- |
| `cpu-fixed-expert-publication-v1` | `62d23a297` | 79 | 16,136,713 | `63b4355c9268d912b3c3448a5786e4129ed4174f3d45be6a70d5d764f8082c61` |
| `cpu-fixed-expert-schedule-v1` | `8191a29dd` | 83 | 16,143,593 | `6240dc46daa4c91ee0471b02c219501acf93436287399d5f61e60c8875cd8021` |
| `cpu-fixed-expert-schedule-v2` | `b4500d7f5` | 93 | 16,194,661 | `db394a41c71bbd10808009fd95b87c591444e57c9340c0a0669781790c260840` |
| `cpu-fixed-expert-prefix-help-v1` | `2c6c66ec8` | 93 | 16,207,455 | `dbe3307b024d5588973a0bb0b9d6b22c163a6589b88fe38762152c7f43a21710` |

The [stock admission controller](../bench/dflash2_decode_stock_global_restore.py)
uses the retained primary executable and recovers the original restore plans
from `3d75f7e91`. It generates only the stock global profile. Both loaders
run the 32,769- and 253,919-token park/restore protocols with the same short
handoff and 8,209-token resumed suffix. Require identical active state,
output, full loan/refill and all 48 actual membership masks. Advance reranked
profiles only after this control passes. The stock file and four native plans
are pinned at `033583182`, and both owned host protocol cases pass. The
per-layer stock arm parks 32,769 tokens, switches to a 33-token prompt,
then restores and reads the 8,209-token suffix to reach 40,978. Its native
process exits normally with its holder closed and no fresh Xe fault. The
identical global arm passes with the same request states and outputs, snapshot
payload, placement and loan/refill. Its owner closes normally with no fresh
Xe fault. The near-capacity per-layer stock arm then restores 253,919 tokens
from RAM, reads 8,209 new tokens and emits one token at 262,128. The readback
verifies 3,607,695,360 bytes of target KV and 118,069,304 bytes of running
state. All three requests match the expected 48-layer placement, both loan
and refill cycles pass, and the owner closes normally with no fresh Xe fault.
The near-capacity global arm matches the per-layer arm exactly across the
three request states and outputs, RAM restore payload, loan/refill and
48-layer placement. Its owner closes normally with no fresh Xe fault and all
15 final asset hashes match. Both extents pass, closing the stock control.
Keep the generated profile for the ranked comparison. These cases qualify
identical placement admission and restore behavior at the tested extents.

After stock admission, the same controller's `--ranked prepare` action
materializes the exact within-layer and cross-layer rerankings from the
original captured route. It checks the expected ranking digests and
held-out counts, keeps every slot size and the first 132 members, and
freezes the two generated profiles before launching. The global loader
uses each profile's first 1,256 pairs as the expected membership. Both
profiles get the same short-handoff and near-262144 restore checks, each
against its own saved state. Native placement, clean PP/TG, and full-context
qualification follow in separate checks.

The host replay at `62125e84b` reproduces both held-out job and byte totals
and both complete ranking hashes. Writing and reading the resulting profile
files preserves every pair, the protected slots and the 1,256-slot loader
extent. The within-layer ranking passes its first native case at `f4c4f9daa`.
It restores 32,769 parked tokens and reads 8,209 more. The readback, actual
membership, two loan/refill cycles and native teardown all pass with no fresh
Xe fault. Its final output differs from the stock control, and its three
single-token requests use 471, 476 and 442 CPU jobs versus 469, 469 and 414
on stock. The cross-layer ranking passes the same case with its own verified
snapshot and membership and no fresh Xe fault. Its three outputs match the
stock outputs and it uses 465, 474 and 447 CPU jobs. The near-capacity
within-layer run also passes. It restores 253,919 parked tokens, reads 8,209
and emits one token at 262,128. Its three output hashes match the stock
control at this extent, the saved-state readback and both loan/refill cycles
pass, and no fresh Xe fault occurs. The cross-layer ranking also passes the
same near-capacity readback, extent, membership and loan/refill gates, with
normal exit and no fresh Xe fault. Its first two outputs match stock. The
resumed request emits a different token and stops at 262,128. Both placement
controls close with final model asset hashes verified. This admits the two
profiles to the matched speed comparisons. Check numerical and task behavior
before adopting either profile.

After closing both controls, verified the compact results against the local
receipts and retired their owned raw outputs. Both original receipts and all
three profile files retain their original hashes. The reviewed numerical-scope
record remains in the research index. The following inventories hash sorted
state-relative paths, file byte counts and file hashes.

| Retired scope | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| Stock restore `host`, `short-stock`, `short-global`, `near-stock`, `near-global` | 233 | 50392534 | `54dbaddbe4191093dd5836c1d289861f17d921a64b96940f444c49ca00ffb817` |
| Ranked restore `host`, `short-within`, `short-cross`, `near-within`, `near-cross` | 233 | 50392654 | `0b54c8a36a1033920794db457ffb8b9c2f9eb5b80930e76530db1d776768d62d` |
| `dflash2-expert-placement-numerics-20261126` report, control, review and source-view roots | 40 | 1533998 | `6917b6bbeda44ea22a058872cc1a99570b50de9f34242cd2c9f5dd324860a6bc` |

The [ranked generation comparison](../bench/dflash2_decode_ranked_generation.py)
keeps the global loader fixed. First compare stock with the within-layer
ranking, then compare within-layer with cross-layer in a separate run plan.
Each plan uses three counterbalanced process pairs and both fixed 96K
thinking workloads. The controller verifies the generated files against the
short and near-capacity RESTORE receipts before launch. It checks actual
prefill dispatch and records decode rate, draft acceptance and CPU expert
jobs per output separately. The long-form code and prose screen can advance
a candidate to task, agent, observed-weak and physical-context qualification.
The host check at `c22a389b5` replays the prior native routes through the
original parser and the new startup branch. It checks that the comparison's
arguments differ only by profile path and that a prefill slowdown blocks
advancement even when the decode comparison passes. Both RESTORE controls
are closed. The pinned stock/within-layer comparison passes its frontend
checks at `5b4bf351d` and closes its first stock process with no fresh Xe fault.
The 96,204-input code case measures 941.5 PP and 15.92 TG tok/s with 3,195
outputs. The 96,274-input prose case measures 1,040.1 PP and 11.34 TG tok/s
with 7,687 outputs. Both exercised the same prefill routing and requested
expert-upload bytes as the earlier per-layer reference. Code output and draft
work match that reference. Prose uses the identical input and emits 931 fewer
tokens, so keep the output, stop and draft counters when comparing its decode
rates. The first within-layer process also closes with no fresh Xe fault.
Both arms match the two actual prefill routes and requested upload bytes.
Code measures 933.0 PP and 15.89 TG tok/s with 3,370 outputs and 365.4 CPU
jobs per output, versus 354.8 on stock. Prose measures 1,041.1 PP and 13.15 TG
tok/s with 6,820 outputs and 263.3 CPU jobs per output, versus 403.4 on stock.
Prose TG is 15.94% higher in this pair. Both requests change generated work.
Keep that distinction and complete the remaining counterbalanced pairs
before selecting a placement.

The third process completes the within-layer arm of the reversed pair with
normal exit and no fresh Xe fault. Code repeats the preceding within-layer
output and reasoning hashes, 3,370 outputs and 2,273 of 2,387 accepted drafts.
It gives 941.0 PP and 15.96 TG tok/s. Prose gives 1,040.9 PP and 13.10 TG
tok/s with 6,939 outputs and 2,679 of 3,901 accepted drafts. Its reasoning hash
matches the preceding within-layer arm and its answer hash differs. Both
requests keep the matched prefill dispatch and requested upload bytes. The
fourth process closes the reversed stock arm with normal exit and no fresh
Xe fault. It repeats the stock code output and reasoning hashes at 939.2 PP
and 16.05 TG tok/s. Prose gives 1,040.2 PP and 11.61 TG tok/s with 8,618
outputs and 3,442 of 4,864 accepted drafts. The prefill route and upload bytes
still match both arms. The within-layer TG ratios are 0.9979 and 0.9943 for
code and 1.1594 and 1.1285 for prose so far. The frozen screen needs two TG
wins on each workload, which the within-layer profile can no longer meet on
code. Complete the third pair to measure the remaining spread and finish the
recorded comparison without changing its criteria.
The fifth process closes the final stock arm without a fresh Xe fault.
It repeats the code and prose output and reasoning hashes of the fourth
process. Code reaches 939.9 PP and 16.23 TG tok/s on 3,195 outputs; prose
reaches 1,038.9 PP and 11.61 TG tok/s on 8,618 outputs. The final within-layer
process closes normally with no fresh Xe fault, matched prefill dispatch
and matching final model asset hashes. Its code request gives 940.3 PP and
15.93 TG tok/s with 3,370 outputs. Prose gives 1,038.8 PP and 13.08 TG tok/s
with 6,939 outputs. Both repeat the preceding within-layer draft counts.
All three process pairs preserve median prefill time. The within-layer
TG ratios are 0.9979, 0.9943 and 0.9816 for code and 1.1594, 1.1285 and
1.1268 for prose. CPU jobs per output rise from 354.8 to 365.4 for code and
fall from 398–403 to 263 for prose. Generated work changes between maps.
The sustained gain screen fails on code. Keep the stock map. Cross-layer
placement has independent RESTORE evidence and no clean generation result.

The [blended rank replay](../bench/dflash2_decode_blended_rank_replay.py)
tests whether both workloads can reduce CPU expert work at the same VRAM
budget. Use the verified code usage reconstructed at `b28a9372b` and the
first half of its separate prose capture. Preserve the original code run's
parser failure and use only the closed offline reconstruction. Normalize
distinct job counts by each workload's own stock CPU misses. Compare code
weights of 0, 25, 50, 75 and 100 percent within the same per-layer quotas,
protected prefix and slot widths. Select among the three blends by the
smallest worst training ratio across jobs and logical bytes in both workloads.
Break ties toward 50 percent, then the lower code weight. The second half of
the prose capture cannot influence selection. Advance to a new independent
capture only if both metrics fall against stock on both training workloads
and the prose suffix. Code training has no holdout and the replay measures
neither actual traffic nor throughput. Keep stock for serving.

The replay on `7a5b12b5a` conserves the native stock counts and reproduces
the prose-only global map's 2,013,072 suffix CPU jobs. The selection uses
75% code weight and 25% prose weight with the original 1,256 slots and
2,575,206,400 bytes. Relative to stock, CPU jobs and logical weight bytes
fall by 17.57% and 17.74% on code training, 8.48% and 8.52% on prose
training, and 9.24% and 9.37% on the reserved prose suffix. The two
single-workload maps each raise CPU jobs on the other training request.
This passes the replay gate. Check a separately captured current-route
code workload and a distinct prose request before native placement or
throughput testing. Keep the all-ratio counts and selected map digest in
`dflash2_decode_blended_rank_replay_v1`.

The [independent placement replay](../bench/dflash2_blend_independent_capture.py)
reconstructs only the frozen 75%-code blend at `03d0b3cac`. Require its
ranking digest, protected prefix and packed slot sizes before using the two
separate counted 96K code and prose request bodies from `9261c4b44`. Each
body runs on the retained primary engine with the ordinary stock placement
and four official warm-ups in a fresh process. The task types match training
and the request bodies and long context differ. Keep the actual warm-up and
last-request journals, route checks and CPU counters binding each trace.
Score both layouts against the exact same routes. Advance to a new placement
trial only if CPU jobs and logical packed bytes improve on both captures.
This diagnostic does not change the live map or establish throughput or
physical traffic. The bounded raw traces serve only this comparison.
The preparation at `2e4136098` stops before any host probe or model process.
The ordinary suite requires matching final bodies between arms. The new
plan keeps that rule for normal comparisons and checks matched warm-ups
plus distinct, predeclared long bodies in this capture.
The separate preparation at `dde46c573` also stops before launch. Its
appended trace option moved after resolution by the serving frontend.
The next plan uses the resolver's user option slot and checks that resolving
the saved arguments again preserves the exact argv.

The two earlier preparation roots are retired. Both held only the
verified setup configs and unlaunched receipts. Inventory hashes use sorted
state-relative paths, byte counts and file hashes.

| Retired root | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-blend-independent-capture-v1` | 5 | 118,297 | `2f1249199a1acb377ad4e3fee02ce05c49ddcec8b266280b4975bc129daea0b9` |
| `dflash2-blend-independent-capture-v2` | 5 | 118,379 | `7f5f9cb24c8c4726e1e0aba3c93001b244c883e68409f7fb495ee7853d868157` |

The independent 96,204-input code capture completes with 3,195 outputs,
1,024 verifier windows and 3,272 verified rows. The replay reconciles
1,133,707 native CPU jobs and 1,411,108 native CPU entries. The frozen blend
would use 936,662 CPU jobs and 1,907,371,315,200 logical packed bytes versus
2,312,898,073,600 on stock. The reductions are 17.38% and 17.53% on these
captured routes.

The independent 96,274-input prose capture completes with 8,618 outputs,
5,177 verifier windows and 10,041 verified rows. The replay reconciles
3,430,897 native CPU jobs and 4,484,620 native CPU entries. The blended map
would use 3,113,832 CPU jobs and 6,353,114,547,200 logical packed bytes,
compared with 7,005,568,563,200 logical bytes on stock. CPU jobs fall 9.24%
and packed bytes fall 9.31%. Both native processes close normally with
quiet validation, closed ownership and no fresh Xe fault. The final model
asset hashes match. The frozen map passes the two-workload gate for live
placement validation. Serving keeps the measured stock placement while the
candidate's native RESTORE and clean throughput remain open.

At 70 output tok/s, the same 96K routes would request the following
logical full-expert volumes. The replay holds the original outputs and
routing fixed when it substitutes the blended membership.

| 96K workload | Stock MB/output | Blend MB/output | Stock GB/s at 70 | Blend GB/s at 70 |
| --- | ---: | ---: | ---: | ---: |
| Code | 723.9 | 597.0 | 50.67 | 41.79 |
| Prose | 812.9 | 737.2 | 56.90 | 51.60 |

The separate 1 GiB continuous-read medians are 42.27 GB/s on three cores
and 39.30 GB/s on six. If every job reads its full blob from DRAM, the
more favorable rate leaves 603.9 MB per output. The blended code route
nearly uses that budget and the prose route still needs 18.1% less
payload. At the six-core reference the corresponding reductions are
5.9% and 23.8%. Cache reuse, partial loads and the actual expert access
pattern can change the physical cost, and the calculation budgets the
entire read rate to expert weights. Prioritize reducing bytes per output
alongside CPU kernel time and GPU verifier time.
[96K replay](https://github.com/yqYo1/Strata/commit/a7c068890dec4f57c71dc7cd7ccb58039463b9bb)
· [RAM calibration](../bench/results/2026-10-15-pr6-recovery-audit/cpu-roofline-current.json).

The [request-local rank capture](../bench/sycl/dflash2_prefill_rank_capture.py)
will score stock, the frozen blend and the two prompt-derived selections on
each recorded verifier route. The original blend changes 979 slots and
would load 2,010,419,200 packed bytes from stock. The prompt-derived plans
retain the same slot geometry, protect the same 132 experts and cap each
install at 197,913,600 bytes. Compare CPU jobs and logical expert bytes
over the full request and at the opening. For output caps of 128, 512 and
1,024, score only verifier windows starting after at least 32 outputs and
before the cap. Charge the entire window to its starting interval.
Report what each affected output would have to save to repay both the
install and the return to stock. At the maximum prompt-derived budget,
the measured 256 MiB host-USM bandwidth gives 61.0–62.9 ms of serial
bulk-copy time, or 0.64–0.66 ms per affected output if the map takes
effect at 32 and the request ends at 128. Individual expert copies,
slot refill scheduling, overlap and actual CPU time need native measurement.
Retain the verified `blend.bin` in the blend RESTORE state directory through
this replay. Run the diagnostic build's `host-fixture` stage in its own
output root before the rank capture.
[Bulk copy calibration](https://github.com/yqYo1/Strata/commit/badfafe750471fb68f76f2a90b299184a1dce868).

Use the rank build's CPU leaf observer in one capture per workload. The
older measurements used a different CPU pool and IQ3_S sign load. Check
all measured format and width job counts against the captured stock route.
Use the observed CPU costs only when the unprofiled repeat matches output,
reasoning, verifier windows and routes, and its decode time is within a
factor of 1.10. Replay the costs by format and width over the same delayed
placement windows. Keep the summed CPU time and its six-core budget at
70 tok/s separate from GPU waits and measured decode throughput. If a
replacement needs a bin absent from the observation, retain the work counts
and mark that cost estimate incomplete.

For each recorded request, bound the work a single placement change could
save even with advance knowledge of its post-switch routes. Keep the same
per-layer slot counts and protected experts. Pair each layer's coldest
eligible residents with its busiest misses. The best 96 gains without a
byte limit and the fractional best gains within the byte limit each bound
the achievable saving. Use the smaller bound separately for CPU jobs,
logical weight bytes and the rounded CPU-time model when its bins qualify.
If even this bound leaves more than 85.71 CPU ms per output, the placement
change at this budget cannot meet the six-core work budget for 70 tok/s in
that model. Use the gap between the bound and the prompt-derived choices
to decide how much effort belongs in ranking versus kernel service time.

The closed code capture at `b60af3205` reconciles 1,133,707 CPU jobs on
3,195 outputs. Whole-prompt and recent-prompt ranks add 1,033 and 1,096 jobs
respectively when scored on the whole observed route. Under the same
96-swap and 197,913,600-byte constraints, future-aware selection bounds
savings after the switch at 43,782 jobs and, separately, 90.69 GB of logical
weight visits. Even with that byte saving, each output still accounts for
695.53 MB of logical visits, equivalent to 48.69 GB/s at 70 tok/s if each
visit reaches RAM. The independent host streaming reference is 42.27 GB/s.
Use the bound to limit work on the small swap policy. Finish the matched
worker clocks before crediting a CPU service improvement. Physical traffic
depends on reuse and the packed-kernel access pattern.

For the same observed routes and qualified leaf costs, keep all stock
residents and allow additional whole experts to remain in VRAM throughout
decode. Sort CPU time saved per aligned byte and relax the final expert to
a fraction. The resulting extra-byte lower bound for the six-core CPU
budget prices memory expansion separately from replacement. Compare it
with the driver-reported free VRAM immediately after captures of each
decode width in the same request. Keep the rounded observations separate
from allocatable capacity and prefill headroom. Actual allocation, owner
lifetimes, transfer, GPU projection and scheduling still need measurement.

The [fixed expert-count replay](../bench/sycl/dflash2_decode_topk_replay.py)
scores the first 10, 8, 6 and 5 ranked experts per row on the same verifier
windows and stock residency. Top-10 must reproduce the captured work. For
both workloads compare CPU jobs, logical packed bytes and, where the matched
leaf clocks permit it, CPU time by quantization and shared-row width. Count
the resident groups and rows separately. Keeping resident experts beyond
the cutoff while pruning only the CPU tail gives the same modeled CPU work
on the recorded windows. The count of retained resident contributions shows
the workload tradeoff. Use the results to select any decode-only live trial
and keep prefill at top-10.
Give new trials separate quality, draft acceptance, full-context, prefill
and sustained decode checks. The replay holds output and routing fixed.
[Fixed-count comparison](https://arxiv.org/abs/2610.28369) ·
[Expert-weight normalization study](https://arxiv.org/abs/2609.04575).

The four captures at `c623bcc55` close with no fresh Xe fault. Both
observed routes match their unobserved repeats. Their decode time ratios
are 1.0122 for code and 0.9860 for prose. Both prompt rankings fail the
whole-request and opening work gate. Even a future-aware 96-slot change
at the same byte cap leaves at least 138.73 and 151.92 CPU ms per output.
The fixed-count replay uses the matched leaf clock model for both workloads.

| Ranked experts | Code CPU ms/output | Prose CPU ms/output | Code logical GB/s at 70 | Prose logical GB/s at 70 |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 145.21 | 165.99 | 50.67 | 56.90 |
| 8 | 116.51 | 132.90 | 40.84 | 45.62 |
| 6 | 87.59 | 100.09 | 30.85 | 34.44 |
| 5 | 73.08 | 83.79 | 25.81 | 28.89 |

Top-5 fits the 85.71 ms aggregate CPU budget for these fixed routes. The
prose margin is 1.92 ms before other host work. Use it for the first
decode-only screen. Preserve the original 10 router weights, output spans
and resident GPU jobs. In the CPU classification for the admitted local
verifier route, zero the output rows of CPU experts beyond the cutoff and
omit their jobs. This isolates CPU work from a different normalization or
GPU scheduling change. The replay counts 61,403 code and 159,781 prose
resident rows that this policy would retain relative to uniform top-5.
The experiment selects `STRATA_SYCL_DFLASH2_CPU_TOP5=1` before launch. It
starts after the first output, with fixed residency and zero PCIe expert
share. The same binary with the selector unset is the control. Check a
routed expert shared across rows on opposite sides of the cutoff. Check
the resident tail entries, output guards, and refusal of prompt phase and
nonzero PCIe share in the existing native dispatch bounds fixture.
Require a verified fixed-work comparison first, then test output quality,
draft yield, actual sustained speed and prefill preservation on pinned
requests. Measure host overhead and physical RAM traffic separately from
the replay. Keep the reference route for serving during trials.
See `dflash2_decode_fixed_topk_replay_v1` for the exact counts and source.

The CPU top-five admission closes two independent native processes on the
same coherent executable. Both process 82 input and 32 output tokens.
All 32 output tokens and the first ranked verifier window match exactly. The
candidate omits 6,579 CPU entries after that window, and the captured
ranks reproduce its 5,120 CPU jobs and 6,343 retained CPU entries. Stock
reconciles 9,573 jobs and 12,590 entries. The verifier handles 33 rows in
stock and 34 in the candidate, so keep the work counts with their actual
routes. Both runs report zero PCIe expert copies, quiet validation and no
fresh Xe faults. The same-binary host test passes ten cases in an isolated
output directory. The first host attempt hit its artifact budget because
its output directory shared the build root. Both results remain in the
compact evidence. The next check uses the held-out 35,915-input-token
reconciliation request and its exact visible-answer scorer.
[Short admission controller](../bench/dflash2_decode_cpu_top5_admission.py) ·
[Task comparison](../bench/dflash2_decode_cpu_top5_quality.py).

The held-out 35,915-token reconciliation request passes on both arms at
`cac8bd3bb`. Each fresh process uses the same binary and answers correctly.
Both process an additional 48,221-token answer prompt after the thinking
budget transition. Asset verification and owner closure pass with no fresh
Xe faults or requested PCIe expert copies.

| Measure | Stock | CPU top five |
| --- | ---: | ---: |
| Native output tokens | 15,151 | 15,105 |
| Accepted / offered drafts | 10,379 / 11,482 | 10,280 / 10,894 |
| Decode tok/s across both segments | 15.957 | 21.220 |
| Client TTFT (s) | 71.276 | 70.232 |
| Client time to completion (s) | 1,069.656 | 830.979 |
| CPU expert jobs | 5,569,008 | 2,772,811 |

CPU jobs per output fall by 50.1%. The request uses a single sample per arm.
The different output and draft counts describe workload-level timing.
The quality gate advances to three counterbalanced process pairs on the two
original 96K thinking workloads. Match actual prefill work and measure decode,
prefill time and TTFT separately. Agent, weak-draft and full-context
qualification remain open.

The first 96K pair closes at `43eb98b77` with matched prefill dispatch and
no fresh Xe fault. Decode throughput rises 32.0% for code and 23.9% for prose.
Output counts rise 43.5% and 69.3%, while client time to completion rises 6.9%
and 32.6%. Keep the workload completion time alongside per-token speed.
The second candidate process at `699b5aa8b` repeats the answers, reasoning,
expert work and draft counts for both workloads. Candidate decode is
20.42–20.56 tok/s for code and 14.09–14.22 tok/s for prose. Code TTFT ranges
from 102.92 to 106.96 s on those identical outputs.

The reverse-order stock process also repeats the first stock answers,
reasoning, CPU expert work and draft counts. Both pairs match prefill work.
All four processes exit normally without a fresh Xe fault. In the reverse
pair, the candidate increases throughput again: 16.02 to 20.42 tok/s on
code and 11.37 to 14.22 tok/s on prose. Its TTFT is 1.92% and 0.19% lower.
Answer completion takes 327.19 versus 304.20 s for code and 1,119.01 versus
851.55 s for prose.

The final pair completes the original speed screen. All six
processes match prompt work and exit normally without a fresh Xe fault.
Within each arm, the output, reasoning, draft counts and CPU expert work
repeat. The candidate wins all three TG pairs for each workload.

| Workload | Stock TG range (tok/s) | Candidate TG range (tok/s) | Paired TG geomean | Median paired prefill time ratio | Median paired TTFT ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 15.58–16.02 | 20.42–20.69 | 1.29998 | 1.001085 | 1.001116 |
| Prose | 11.28–11.37 | 13.96–14.22 | 1.24295 | 0.998534 | 0.998352 |

The code ratios miss the original `<= 1` gates. The candidate stays opt-in,
and the caller and context brackets remain gated. Within-arm timing spread
is larger than the median code difference. Its cause remains unresolved. Candidate answer
completion increases in every pair as generation grows from 3,195 to 4,584
tokens for code and 8,618 to 14,592 for prose. Both prose arms exceed the
weak-draft acceptance threshold. Continue the independent confidence comparison
with all experts on the retained JIT engine.

The six-process result at `ef07b407e` preserves prompt identities, individual
timings, generated output and reasoning hashes, draft work, routing counts
and ownership closure. After the first confidence process closed, retired
the six numbered case directories under `dflash2-decode-cpu-top5-speed-v1`.
The current confidence comparison consumes the committed result. A later
scoped top-five comparison can use the root `record.json` for its sealed
launch reference. Verified the root and host receipts and all three retained
engine executable hashes before and after retirement. The inventory hashes
sorted root-relative file paths, sizes and content hashes, directory names
and any symlink targets. The total is 432 files and 90,806,100 bytes.

| Case directory | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `0` | 72 | 15,122,201 | `80b94d8a252758fcc6494bf68af798627fa0fdbbd5e6fde643e25ce4e2a9f533` |
| `1` | 72 | 15,146,597 | `38cbc56b56a156aabc9dd1f4f5c1cac252487808ceb8b1d613ddcb81436bed7f` |
| `2` | 72 | 15,145,947 | `913e92b9b2ed0c35b0018cbfc5bade855639a8c37e2e0a58010b7a27cfa39a7f` |
| `3` | 72 | 15,122,007 | `5c199429f3b73610188441902916cb3a5b955d499b33fffa2973a7c76d78c34a` |
| `4` | 72 | 15,122,290 | `f3df04e5c82270373a074880c96e66b4f52ddcd1d652d9537adf6aaa69c4bc35` |
| `5` | 72 | 15,147,058 | `e7f7b31daf11397a5bcec949d53aa01573b2cf9d4541e648e51a4b158952519c` |

The first pair also bounds time per verifier window from output and draft
counts. Allow up to four final target positions that were verified but never
emitted. The candidate emits nearly the same number of tokens per window as
stock and uses about half as many CPU expert jobs per output. Its shorter
windows account for the observed per-token gain.

| Workload | Stock → candidate ms/window | Candidate outputs/window | Candidate ms/window budget at 70 tok/s |
| --- | ---: | ---: | ---: |
| Code | 199.87–200.65 → 146.49–146.88 | 3.012–3.020 | 43.03–43.14 |
| Prose | 146.33–146.45 → 121.35–121.41 | 1.710–1.711 | 24.42–24.44 |

At the candidate's measured time per window, four outputs on every window
would yield at most 27.31 tok/s for code and 32.97 tok/s for prose. This
arithmetic holds the measured window time fixed. The 70 tok/s target needs
shorter windows or wider windows with measured cost and yield. Attribute
the remaining intervals with the caller clocks below.

On the first weighted-tail pair at `017f96961`, fixed five spends about
146.3–146.6 ms per window for code and 121.0 ms for prose, including
work between verifier calls. Even eight outputs in every window at those
unchanged costs would give at most 54.7 and 66.1 tok/s respectively.
Eight outputs at 70 tok/s allow 114.3 ms for the whole window, before
accounting for any additional work needed by the wider route. This is a
sensitivity calculation with perfect acceptance and fixed cost.

In the separate stock code comparison at
[`03e307dc1`](https://github.com/yqYo1/Strata/commit/03e307dc1),
each request reads 33,217 fresh inputs with draft confidence zero. Width
five raises emitted tokens per window from 3.37 to 4.00 and elapsed decode
from 213.00 to 279.91 ms per window. The repeated model medians are 15.81
tok/s at width four and 14.29 at width five. CPU jobs per window rise from
1,355 to 1,597, with roughly 400 jobs per output at both widths. The window
count falls from 921 to 760 and target rows increase from 3,681 to 3,796,
raising target rows per output from 1.187 to 1.249. Both arms use the TTFT
route with scratch borrowing disabled and produce different work.

At the observed width-five yield, matching the width-four rate requires
252.97 ms per window, 26.94 ms (9.63%) below the measured width-five
median. Granting six emissions per window at the measured width-five
cost would yield 21.44 tok/s. At six emissions the 70 tok/s budget is
85.71 ms per window. Width six's actual yield and execution time remain
unmeasured on this route.

The current scratch-loan policy requires spec4, and the fixed-five
dispatcher separately caps the width at four. Keep width four for the
next cost attribution. Revisit wider windows after an isolated change
lowers per-window cost and preserves prefill admission. Measure actual
accepted depth, expert work and whole-window time together.

The separate 35,915-input reconciliation task at `b28fe6c18` gives a similar
bound with both answers correct. Apply the width-four window-count estimate
to each native segment because answer-room continuation starts a fresh
generation. The stock and fixed-five arms emit 3.170–3.175 and 3.125–3.131
tokens per estimated window. Elapsed decode falls from 198.27–198.60 to
147.30–147.54 ms per window. At the latter cost, four outputs on every
window would yield 27.11–27.16 tok/s. At the observed yield, the 70 tok/s
budget is 44.65–44.72 ms per window. This held-out result makes the
remaining verifier cost the priority for the next eligible caller-clock
comparison. It uses one process per arm and estimates the windows from
the native counts.

The closed three-arm task at `e331f5353` adds the 6.25% route-weight limit.
All three processes answer correctly, close normally and verify their model
files with no fresh Xe fault. Each first leg reads the same 35,915 tokens.

| Decode selection | Native TG (tok/s) | CPU expert jobs per native output | Client completion (s) |
| --- | ---: | ---: | ---: |
| Stock | 15.987 | 367.57 | 1067.255 |
| Fixed five | 21.218 | 183.57 | 831.516 |
| 6.25% weight limit | 16.502 | 350.94 | 1046.376 |

The 6.25% arm passes the task screen. Prioritize fixed five for the next
matched repeated speed comparison because it removes about half the CPU
jobs per output and gives the largest gain in this task. Preserve the earlier
failed PP and TTFT gate and use a fresh committed comparison with unchanged
prefill settings. Keep the exact weighted-tail executable as the named stock
and fixed-five comparator through that decision. The measured source and
full task receipts remain reachable from this integration. The active engine
selection stays stock pending repeated performance and phase qualification.

The retained 96K code snapshot at request 5, position 96,249, layer 18
has four verifier rows with actual FP32 router weights. Its 40 entries
include 26 CPU entries across 25 distinct CPU expert jobs on the stock map.
Compare the archived row-suffix rule with an exact small enumeration that
drops only whole CPU jobs. Each omitted row must be at rank six or later and
each token's omitted weight must fit the same fraction of its total weight.
The enumeration considers an expert once across all its routed rows and
counts a full read as saved only when every row of that CPU job is omitted.

| Omitted-weight cap per token | CPU entries / whole jobs dropped by suffix rule | Maximum whole CPU jobs dropped |
| --- | ---: | ---: |
| 6.25% | 1 / 0 | 0 |
| 12.5% | 4 / 3 | 4 |
| 25% | 12 / 11 | 11 |

Fixed five drops 13 entries and 12 whole jobs here, omitting 20.50–27.81%
of each token's total route weight. The 6.25% case drops one row of a job
that is still read. At 12.5%, optimizing the set can save one more full
expert read. These counts concern one layer and one window. The fractions
do not bound model error or establish a decode speed benefit. Keep the
original payload SHA-256 `370f8608e397f86efb3868c38d9d7d48a0040b337b1f4e4bac5517cdbbcdf13f`
and stock profile SHA-256 `6e9b9a654ced2fa26b999f8f3802f51a38c0748ce3db86117ba9421fc2a9c31d`.
The rank traces used for the full replay write zero weight fields. The
production `Verifier::run` already waits on the event covering the
`doorbell_publish` copies of activations, IDs and weights to mapped host
storage. A separate bounded observation can read those weights at that
existing handoff in the decode phase. Evaluate whole jobs, retained rows
and omitted mass across strong and weak draft workloads before proposing a
new selector. Keep the exact stock verification path and independent quality
and prefill/TTFT gates.

The [first pair on the weighted-tail build](https://github.com/yqYo1/Strata/commit/017f96961)
adds 232.8 ms to code prompt time and 139.6 ms to prose. The corresponding
client TTFT increases are 225.0 and 138.0 ms. In the measured native source
`381aa5038`, short prompt windows use the standard pool with
`VerifyInput::prompt`, and the engine records prompt time after DFlash2
activation. The last prompt token uses the standard pool in a one-token
window. Rank filtering starts in the second decode window, after the prompt
clock ends, and only the separate weighted mode enables router-weight
publication. Prior-request effects and timing variation remain possible.
Keep the existing preservation criteria and use the reverse-order pair before
attributing the prompt and TTFT differences.

The archived speed cohorts also enable omission in the benchmark warmups.
The ordinary long-generation suite's warmups emit 24, 1, 1 and 8 tokens.
The archived repeat already matches their visible-output and reasoning
hashes across arms. The experiment isolates verifier work and any state
effects left by the different dispatch, even with the same warmup text.
The new `STRATA_SYCL_DFLASH2_CPU_TOP5=after-32` choice leaves every one of
those requests on the stock verifier. On a sustained request only later
verifier windows can use top-five, after 32 emitted tokens. The old `1`
choice remains available for an exact comparison with its previous behavior.
Before the next clean speed comparison, verify the short workload, the 32nd
output and first subsequent window, and the unchanged prefill dispatch in an
owned admission run. Check the reported first window's prior output count
against the captured verifier positions and accepted drafts. Isolate code
and prose as separate first-long requests
with identical warmup outputs and state. Preserve both original performance
gates and check thinking-on answer quality again, since delaying omission
can change subsequent tokens and acceptance. Measure the whole generation,
including the initial stock windows. This is an unmeasured candidate.
The first preparation at `440a68ed0` stopped before creating a build because
the weighted-tail receipt had already been retired from the current result.
Recover the exact build and its donors through the committed `dee9af18d`
speed snapshot. The delayed selection changes only the serving generator
of that archived build. Both the original fixed-five and weighted selections
remain available for paired controls.
The coherent build at `eb104e7d3` rebuilds 142 objects and 13 targets from the
1,328 projected native files. Its census covers 1,477 compiler inputs and 30
linked inputs without archive reuse. The CPU dispatch fixture passed at
`a17684802`. The delayed speed controller schedules four counterbalanced
pairs per workload on this same executable. Each process times one fresh 96K
request with the standard warmups. Require identical warmup output, reasoning
and draft counts, matched long prefill dispatch, at least three decode wins,
positive geometric-mean decode gain, and median prefill-time and TTFT ratios
at or below one. Use the sustained answer and context checks before adoption.

The three short model processes close at `d755e362c` with one shared
32-token prefix, verified runtime assets and no fresh Xe fault. The delayed
32-output case omits zero entries. The delayed 48-output case first changes
dispatch after 33 emitted tokens, the next eligible window on that route.
Its observed 3,018 omitted entries agree with the captured ranks. Both
48-output processes produce the same output IDs and accept all 32 offered
drafts. CPU jobs fall from 14,412 to 11,900 for this diagnostic. The clean
96K code comparison consumes the committed admission and the new build.
Keep the build through the paired checks; retire the short raw capture at
the next serialized cleanup after confirming that its proof is in Git.
The [delayed answer comparison](../bench/dflash2_weak_benchmark.py) uses
the existing seed-1 contradiction and revision tasks on that same build.
Each task compares two independent servers at the same pinned request and
thinking configuration. Require both visible answers to pass their exact
oracles and end normally. Record the decoder counters and require actual
generation after an observed delayed omission to qualify the candidate on
that task. An answer that finishes before the switch remains available as
an observation. The 15 fixture and client checks pass. Both pinned requests
match their archived wire bodies and input counts. The 53,789-token revision
comparison passes its frontend check at `7962aa8e6` and awaits native runs.

The first independent 96K code pair at `87f2f1eef` matches all four warmups,
including output and reasoning hashes and draft counts. Both long requests
read 96,204 fresh tokens and use the same prefill dispatch. Both GPU owners
close without a fresh Xe fault.

| First long code request | Stock | Delayed top-five |
| --- | ---: | ---: |
| Prefill (tok/s) | 937.7 | 937.6 |
| First client output, including thinking (s) | 102.772 | 102.797 |
| Decode (tok/s) | 15.989 | 19.665 |
| Output tokens | 3,195 | 4,998 |
| Decode time (s) | 199.823 | 254.151 |
| Drafts accepted / offered | 2,173 / 2,248 | 3,181 / 3,328 |
| CPU expert jobs | 1,133,707 | 884,659 |

The candidate starts omission after output 32 and omits 1,104,649 entries.
The decode rate rises 23.0%, and the longer generation takes 54.328 s more.
Prefill takes 13 ms longer and client TTFT increases by 25 ms. This first
pair leaves the repeated prefill and TTFT preservation gates open. Continue
the counterbalanced order and retain the individual samples and output work.

The [reverse-order pair](https://github.com/yqYo1/Strata/commit/5f680c918)
matches its warmups and prefill work, with normal exits and no new Xe fault.
Stock and delayed repeat their own output and reasoning hashes, draft counts
and expert work from the first pair. In stock/delayed order, decode is
15.881/19.583 tok/s, PP is 937.1/929.3 tok/s and client TTFT is
102.872/103.706 s. The 23.31% TG gain accompanies 0.859 s more prefill,
0.834 s more TTFT and 54.032 s more decode on the longer output.

The [third pair](https://github.com/yqYo1/Strata/commit/9e7b9c68a)
matches the warmups and prefill route, with normal exits and no new Xe
fault. In stock/delayed order, decode is 15.562/19.346 tok/s, PP is
938.4/926.3 tok/s and client TTFT is 102.712/104.050 s. The 24.32% TG
gain accompanies 1.342 s more prefill, 1.338 s more TTFT and 53.040 s
more decode on the longer output. Output and expert work repeat within
each arm. Each of the first three pairs has a greater-than-one time
ratio for both first prefill and TTFT. Even if the last pair contributes
the smallest ratio, the four-pair median is at least 1.004248 for
prefill and 1.004175 for TTFT. Complete the frozen order for the full
measurement record. The candidate already misses both preservation gates.

The final pair completes the frozen order. In stock/delayed order, decode
is 15.968/19.211 tok/s, PP is 894.9/930.7 tok/s and client TTFT is
107.689/103.554 s. The delayed process emits 5,575 tokens and accepts 3,472 of
3,685 drafts. It spends 90.103 s longer in decode for that output. The
other three candidate processes emit 4,998 tokens.

All eight processes close normally without a new Xe fault. Decode
throughput improves in all four pairs by a geometric mean of
22.725%. The median paired prefill-time ratio is
1.004247825 and the median TTFT ratio is
1.004175210. Both exceed the predeclared preservation limit.
The after-32 route is rejected for adoption. The prepared held-out answer
comparison has no native outcome and is closed to further runs on this
generation. Preserve its preparation record with the timing evidence.
[Closed four-pair measurement](https://github.com/yqYo1/Strata/commit/26944f8a07fe9ceeef622045c89bab0ac65bb865).

The final-window emission bound gives 1,817–1,821 verifier windows for
each of the first three delayed samples. Their whole decode time implies
139.6–142.2 ms per window. At the same output yield, 70 tok/s allows
39.2–39.3 ms per window.
Even four emitted tokens per window at the observed cost would give at
most 28.7 tok/s. This bound prices timing and yield separately. Attribution
still needs the observer bracket on the exact qualified route. Its host
replay checks the committed inputs and actual clean log. Synthetic
brackets verify rejection of a changed cutoff or excess observer overhead.

The short GPU and host captures have no raw consumer after `d755e362c`.
Retired `stock`, `delayed-short`, `delayed-long` and `host` under
`dflash2-decode-cpu-top5-delayed-admission-v1` after checking their owners
and the published evidence. The sealed `record.json` stays available, and
all 36 reference and candidate executables match. The inventory covers
313 entries and 36,180,223 regular bytes. SHA-256 over ordered scope-relative
paths, kinds, file sizes and content hashes or link targets is
`25934582588d0bbd6b9f16b0a7c6d3caceea74dd9dd207e84a81ef796c7ccda3`.

The closed four-pair decision releases the after-32 generation. Git
recovery verifies 1,328 native sources, 15 controllers, 1,477 compiler
inputs, 30 linker inputs, 142 objects and the 13 original executables.
Removed 363,774,888 regular bytes under the measurement lock. Each root's
sealed `record.json` and all committed measurements remain available. All
23 retained serving executables match after removal. The manifest is
`dfcb6bd7b87507030dba9f44356ca2abf9bb6d95c42ce4a75c4bb0a04ebe021f`.
Inventory hashes cover sorted relative paths, file kinds, regular byte
counts and file hashes or symlink targets.

| State root | Paths | Entries | Regular bytes | Inventory SHA-256 |
| --- | --- | ---: | ---: | --- |
| `dflash2-decode-cpu-top5-delayed-native-v1` | `build`, `cache`, `owned`, `ownership.json`, `source`, `tmp` | 2,105 | 243,278,177 | `14fc07e862c0e1a0dc99cbc629ef6c996abceb07dcd695c3be7a56e1af609f3a` |
| `dflash2-decode-cpu-top5-delayed-speed-regular-code-v1` | `0`–`7`, `host` | 1,125 | 120,469,065 | `5a0ab1c4d5a13e4ec0d622d168e74bce883d79a5853ce0fc2039213ac2d7c50f` |
| `dflash2-delayed-top5-revision-review-model-v1` | `0`, `1`, `host` | 15 | 27,646 | `74160cd0af62a3d19f64772d6e8ee3c05603dfb4a8035df3240237fcbcfff957` |

In the 96K comparison, all three fixed-five processes report the same jobs
and output counts for each workload.
The verified 48-layer pack spans 1,510,400 to 2,662,400 bytes per expert.
Multiplying each workload's observed CPU jobs per output by the two pack
extremes brackets the logical packed visits. The bracket needs no assumption
about which layers supplied the remaining jobs.

| Candidate workload | CPU jobs/output | Logical MB/output | Logical GB/s at 70 tok/s |
| --- | ---: | ---: | ---: |
| Code | 177.57 | 268.21–472.77 | 18.77–33.09 |
| Prose | 201.23 | 303.94–535.76 | 21.28–37.50 |

The upper ends leave 6.21 and 1.80 GB/s respectively against the separate
six-core 39.30 GB/s continuous-read reference, if each visit reads a whole
expert from RAM once. Cache reuse, contention and the actual read pattern
determine physical bandwidth. Even the lower ends exceed the 6.49 GB/s
large-copy reference by 2.89 and 3.28 times. This rules out transferring
every remaining job as a fresh full expert at that rate. Measure work per
miss and the exposed CPU/GPU waits before choosing a smaller staging policy.

If a new scoped comparison qualifies this route, use the
[CPU top-five caller clocks](../bench/dflash2_decode_cpu_top5_clocks.py)
with `--after-warmup regular-code` or `--after-warmup varied-prose`.
Each bracket uses the same executable, launch settings and first-long
workload from its own qualifying speed record. Run clean, observed and
clean processes in that order. Only the middle process enables the request
and caller clocks. Require matching warmups, prefill work, generated output,
draft work, CPU work and the delayed cutoff and omission count. Require
both observed decode times to stay within a factor of 1.10 of the clean
times. Compare the caller's native wait and thread CPU time within each
region and use the measured output yield to calculate the budget at
70 tok/s. The bracket measures the whole generation, including the initial
stock windows. Physical memory traffic and GPU saturation need separate
measurements.

An independent Zen 3 trial replaces only the IQ2_S Gate/Up codebook index
assembly inside the existing paired single-token producer. It assembles
the four indices from two BMI2 deposits. Both arms keep the same packed
weights, activation arithmetic, scale/FMA sequence, row dispatch and CPU
pool. The six-process comparison uses both real expert formats, two
route-derived job mixtures and repeat and streaming working sets.
All outputs match bitwise, with complete paired work on the same six
physical cores. [Source and original measurements](https://github.com/yqYo1/Strata/commit/2ca53de6f1b6fb12803a092c18f848b73f95c786).

| Down format | Whole-pool time ratio | Three independent paired ratios |
| --- | ---: | --- |
| 20 | 0.9040 | 0.7727, 0.9759, 0.9799 |
| 42 | 0.9612 | 0.9405, 0.9743, 0.9693 |

Both formats pass the component gate. Format 20 has a larger first-pair
gain. Its other two pairs save about 2% of pool time. Model throughput
remains pending. The measured DFlash2 launch already sets
`STRATA_IQ2_PAIR=1`. Use that as the serving reference. Compare pairing
disabled, the existing paired route and the packed-index route in the
same executable to isolate each step. The build reconstructs 1,328 source
inputs from the measured after-32 build and projects five changed files.
The first compile failed because the older native expert source lacked
`<cstring>`. The corrected build records 143 fresh objects and 14 linked
executables. The original host runner exceeded its artifact cap by including
the build tree. The same phase fixture passes all three modes with an
isolated output directory and the original budget. It checks prefill,
single-token decode and two-token decode with exact output and guards.
[Build record](https://github.com/yqYo1/Strata/commit/02c841922eed843934164ff292ee7aad934d756e) ·
[Host record](https://github.com/yqYo1/Strata/commit/e77fb9486).

All three Arc processes read 82 tokens, produce the same 32 outputs, accept
23 of 23 drafts and close normally with quiet runtime validation and zero
new Xe faults. Each processes 1,685,120 IQ2_S single-token rows. Both paired
settings pair every such row, while the unpaired control pairs zero. Each
case records zero expert blob transfers. The timed comparison uses the same
source, executable and prefill route with the three startup selectors and
the frozen code and prose inputs. Retire the failed first build and completed
CPU fixture and short captures at the next eligible serialized review after
verifying their Git inputs and the remaining comparison's receipt dependencies.
[Arc dispatch record](https://github.com/yqYo1/Strata/commit/6598c34ce) ·
[Matched model comparison](https://github.com/yqYo1/Strata/blob/d30e22fc0/bench/dflash2_decode_iq2_packed_speed.py).

All nine 96K code processes close without new Xe faults and match 96,204
input tokens, 3,195 outputs, 2,173 of 2,248 accepted drafts, output hashes
and expert work. Median decode is 15.859 tok/s unpaired, 15.874 tok/s with
the existing pair, and 15.924 tok/s with packed-index. The packed-index
geometric rate gain is 0.636% over the existing pair and 0.893% over
unpaired. Both contrasts miss the declared prefill and TTFT preservation
gate. Keep the serving selector at its existing paired value and leave the
prose qualification unlaunched.
[Original nine-process record](https://github.com/yqYo1/Strata/commit/319551761).

The third group has a host-interference hold. A broad filesystem search
overlapped process index 6 and a Git history scan overlapped index 7. Both
scans were stopped. Preserve the original samples and controller decision.
If a later optimization needs this comparison, repeat the whole third group
under a new committed clean plan before advancing the candidate. The
numerical and dispatch gates pass. Keep the exact source and original result
reachable from the primary branch when closing the child.

The independent draft-head candidate at local source `74d0a1f0f` keeps
the existing 106,299-row gathered Q6_K allocation and compares three
quantized activations of length 2,560. Generic MMVQ already reuses its
decoded weight across columns inside each work-group. The candidate changes
the dot products to XMX with 16 output rows per item and preserves the
activation and output layout. Both arms use the drafter's eager in-order
queue. The fixture waits after each projection to charge its dispatch and
completion. The production queue continues from the head into top-k and
candidate selection before the draft result is consumed. The build and device
controllers select `--draft-c3` for bounded small and full-head checks,
then three clean timing processes. A source preflight recovered all 31 runtime
inputs and the original recipe from Git and the sealed build receipts. The
retired snapshot executable is unnecessary for this fixture build. The C3
host check gives its existing output budget a private directory to exclude
the CMake products. The built fixture records 801 compiler inputs and 24
external linker inputs. All 37 host cases, eight traced small cases and
both full-head checks pass. The full checks compare 318,897 outputs per
implementation, including a scalar oracle for 545 rows and the guarded
unpadded tail. All GPU owners close with no fresh Xe fault.

Three independent processes time five eligible eager batches per arm.
The reference completion medians are 4.616, 4.618 and 4.623 ms. The
candidate medians are 2.360, 2.357 and 2.367 ms, for a geometric time ratio
of 0.5112. This advances the shape to a serving comparison.
[Original C3 device result](https://github.com/yqYo1/Strata/commit/7496b6725).

The [closed serving comparison](https://github.com/yqYo1/Strata/commit/779c9924a013b62391a295f6d6d5c4bc357cf87b)
uses the same B570 executable for both arms and counterbalances the
96,204-input thinking-enabled code request. Both C3 processes execute
1,023 projections, with the same 3,195 generated tokens, reasoning, draft
acceptance and expert work as their controls. Decode rates are 16.027 to
16.185 and 16.020 to 16.124 tok/s, a paired geometric-mean gain of 0.818%.
The median paired prefill time rises 0.078% and TTFT rises 0.083%. The
predeclared preservation gate fails, and the cause of those small timing
differences remains unresolved. C3 stays unadopted. The original commit
preserves the native source, recipes and full receipts. The performance
CSV and `dflash2_decode_q6_c3_speed_v1` retain the four long-request samples.

The [CPU top-five context check](../bench/dflash2_decode_cpu_top5_context.py)
uses the candidate's paired diagnostic and serving executables after speed
qualification. Reuse the checked JIT full-slot, parked-image and STOP inputs.
The parked case requests up to 16 outputs after restoring the checkpoint so
the candidate's CPU cutoff executes after the anchor. Check active-state and
short-retry parity within the candidate. The full-slot anchor must consume
token 262,144, emit zero tokens and record zero omitted entries.
The host check matches the saved launch arguments, model and drafter assets,
all full-slot wires, and the replacement STOP plan. It verifies the new
restore wire's 16-output limit before native execution.

Use a fixed rank cutoff as the control for any adaptive follow-up. Match
actual grouped CPU work and charge the selection overhead. The current
route traces contain expert IDs. The verifier already publishes router
weights to mapped host storage beside those IDs. An adaptive experiment
can observe these weights after the existing publication wait, subject to
the same ownership and lifetime checks. Use weight mass to describe the
terms removed from the mixture and score answer quality independently.
[Repeated timing controller](../bench/dflash2_decode_cpu_top5_speed.py) ·
[Matched-compute comparison](https://arxiv.org/abs/2610.28369) ·
[Expert importance audit](https://arxiv.org/abs/2606.10703v2).

At the same 42.27 GB/s reference, the stock route would need to avoid
16.6% of its logical packed-weight reads for code and 25.7% for prose,
even if the entire budget served weights. A fresh H2D upload also reads
its source from host memory, so the separate bulk RAM and PCIe calibrations
are unsuitable as an additive budget. Keep resident reuse and reduced
weight traffic ahead of blanket miss streaming. Actual DRAM traffic
depends on the measured access pattern and cache reuse.

MatMoE shares an activation lookup table across routed experts and both
Gate/Up projections. Its CPU timings use recalibrated bit-plane weights
on a Raspberry Pi 5. On Zen 3, the existing CPU path already quantizes
each verifier row once for all experts. A same-byte IQ3_S experiment
could share an exact subset table at that preparation point. Charge
construction once per row and codebook/sign translation on every use.
Expanded four-bit IQ3_S storage costs 21.8% more weight payload and
belongs outside this comparison. Advance a table only after matched
fixed-work replay on the current packed layout.
[MatMoE system implementation](https://arxiv.org/html/2611.01704v1#S4.SS5) · [IQ3_S layout evidence](SYCL_NATIVE16_PREFILL.md#decode-and-resource-evidence)

The IQ3_S biased-grid comparison at `95780f6d5` uses a 32 KiB table of
512 grid codes by 16 sign patterns. It reuses the activation correction
across experts and charges its preparation. The actual layer-17 Gate/Up
weights and four deterministic Q8_K rows match the existing AVX2 pair
bitwise in all six processes. The explicit `-128` fallback matches too.

| Experts per activation | AVX2 pair, μs/expert | Biased grid, μs/expert | Paired geometric time ratio |
| ---: | ---: | ---: | ---: |
| 6 | 325.44 | 529.22 | 1.626 |
| 32 | 326.44 | 529.71 | 1.609 |

Times are medians of independent process medians. All 60 batches qualify
and the candidate loses all three pairs at both working-set sizes. Keep the
existing Gate/Up implementation. The comparison establishes whole-component
time with the unchanged packed format. Actual cache misses and instruction
throughput remain unmeasured. The result is `cpu_iq3s_biased_grid_v1`.
The [original comparison](https://github.com/yqYo1/Strata/commit/201082363744282f07e32cd62fad9a0465792acc)
preserves all batch samples and the rebuild recipe. After comparing the
12 committed project inputs, 409 compiler inputs, 22 link inputs and
the final executable, retire the standalone prototype and its private
`cpu-iq3s-biased-grid-v1` root. It has 33 entries and 370,101 regular
bytes with inventory SHA-256
`78efcf38dd443e0512f40b883875d441871316211f2cb733f9c8ace68861253e`.

The width-four clock capture on the same 96K code task records 645
width-four windows out of 1,024, with 3,195 outputs and 1,133,707 CPU
expert jobs. The native pack lists 2,329,600 bytes per layer-17 expert
and 98,227,200 bytes for one expert in each of the 48 layers. Assume
every width-four window has an eligible miss in each selected layer.

| One staged miss per eligible layer and width-four window | Requested H2D per request | Isolated copy time at 6.292–6.485 GB/s | Maximum share of CPU jobs moved |
| --- | ---: | ---: | ---: |
| Layer 17 only | 1.503 GB | 0.232–0.239 s | 0.057% |
| All 48 layers | 63.357 GB | 9.770–10.069 s | 2.731% |

At 70 tok/s the request has 45.643 seconds to decode. The all-layer
example averages 1.388 GB/s across that interval. Without overlap, its
isolated copies would occupy 21.4–22.1% of the interval, before submission
and GPU projection. Actual eligibility, transfer time and CPU completion
depend on the routed jobs and overlap. Use the one-layer comparison to
measure local completion. For larger gains, compare persistent expert
reuse and CPU/GPU scheduling independently with the same prefill layout.
[Width and expert counts](../bench/results/2026-10-15-pr6-recovery-audit/fused-moe-service-current.json).

The separate 33,287-input prose replay at `b28a9372b` uses the recorded
stock residency and verifies all 4,668,262 CPU jobs. Keep the first half of
its 6,485 windows for selection and score the last 3,243, including 661
width-four windows. For each layer, select a non-resident expert with the
most routed rows, require at least two, and break ties by first routing
occurrence. Retaining the last selected expert from that layer would serve
66 of 661 layer-17 copies from its retained slot. Rank layers by the
training half's saved bytes and start the held-out half with empty slots.
Across the 16 selected layers, reuse saves 2,619 of 10,572 copies and
5.860 of 23.461 GB. The staging policy moves 0.410% of the held-out CPU
jobs. As a separate placement, pinning the 16 most frequent training
misses across all widths moves 22,094 of 2,581,636 held-out CPU jobs
(0.856%) after a 31.283 MB initial load. Both calculations fit the byte
capacity of the verifier's existing 16 staging slots. They use the
recorded routing and leave allocation ownership, GPU service and request
time for actual measurements. Keep the one-layer joined-time trial and
prioritize larger reductions in CPU work before expanding staging.
[Captured prose route](https://github.com/yqYo1/Strata/commit/b28a9372bc1943812a87d170402435cc1c7425f0).

Replay the same captured request in layer and first-routing order with a
32 MiB, whole-blob LRU cache, matching the shared L3 capacity reported by
Linux for CPUs 0–11. This model finds zero cross-call hits over all
4,668,262 CPU jobs. For a single layer in a width-four window, the median
CPU expert footprint is 52.224 MB and only 2,799 of 47,280 calls fit in
32 MiB. At width one, all 121,584 layer calls fit, with a 19.712 MB median.
Actual cache behavior also depends on intra-kernel cache-line reuse,
worker interleaving and other traffic. Prioritize reuse within a layer
and reductions in its packed reads. Use attributable memory counters to
measure physical DRAM traffic.

The [native placement controller](../bench/dflash2_decode_stock_global_restore.py)
uses the exact capture decision and reconstructs the selected profile before
preparing it. Preserve the stock control's 1,256 physical slots, slot widths
and first 132 resident entries. Use the same retained executable and check
actual loader membership and loan/refill payloads, live RESTORE and the
first verifier row on the 32,769- and 253,919-token parked prefixes. The
[generation comparison](../bench/dflash2_decode_ranked_generation.py) admits
the blend only after both checks close. It keeps the global loader fixed and
compares PP, TTFT and sustained TG on the same two 96K bodies in three process
pairs, accounting for changes in output length and draft acceptance.

The host protocol checks pass. On Arc, the short case restores all 32,769
parked tokens from RAM, reads 8,209 new tokens and reaches position 40,978.
Both long requests return all 1,124 loaned slots with matching payloads, and
the recorded decode membership matches the selected profile. Validation is
quiet and the native process exits normally without a fresh Xe fault.

The near-capacity case restores 253,919 tokens, reads another 8,209 and
emits one token at a 262,128-token prompt extent. The RAM snapshot checks
3,607,695,360 KV bytes across 12 layers and 118,069,304 bytes of running
state. Its two loan/refill operations match all 1,124 payloads and all three
decode requests match the expected resident map. The process exits normally
with quiet validation, closed ownership, unchanged model assets and no
fresh Xe fault. Both native extents now qualify the frozen map for the
clean generation comparison.

The first speed pair closes under the same retained executable and global
loader. Both 96K request hashes match, the dedicated prefill dispatch and
expert upload counts match, and both processes close without a fresh Xe
fault. The raw output lengths change with the placement.

| Workload | Output, stock → blend | Decode tok/s, stock → blend | CPU jobs/output, stock → blend | Client TTFT s, stock → blend |
| --- | ---: | ---: | ---: | ---: |
| 96,204-token code | 3,195 → 3,591 | 16.212 → 17.262 | 354.84 → 295.48 | 103.836 → 103.633 |
| 96,274-token prose | 8,618 → 8,212 | 11.601 → 11.835 | 398.11 → 361.11 | 92.749 → 92.871 |

Both cases show fewer CPU jobs per emitted token. The exact draft totals
and first/subsequent prompt timings remain in the speed result. Two read-only
research scopes overlapped part of the candidate process, each capped at
30% of one logical CPU. They accounted for 26.2 and 27.3 CPU seconds before
closure.

The reverse-order second pair closes at `44bb81e4b` with the same two
requests and native executable, normal exit and no fresh Xe faults. Code
decode is 16.298 → 17.498 tok/s (+7.36%), and prose is 11.637 → 11.933
tok/s (+2.55%), reporting stock before blend. Prefill is 938.743 → 942.207
tok/s for code and 1037.003 → 1038.282 for prose. Client TTFT is 103.816 →
103.437 and 93.027 → 92.910 seconds. Stock code emits 2,997 tokens in this
process, versus 3,195 in the first pair, while both candidate processes
emit 3,591.

The third pair and frozen decision are recorded at `5e75c7dbe`. All six
processes exit normally without fresh Xe faults. The two exact request bodies
and the prefill dispatch match in each pair. Decode improves on every pair.
Across pairs, the geometric mean gain is 7.13% for code and 2.64% for prose.
Stock and blend decode medians are 16.298 and 17.498 tok/s for code and 11.616
and 11.933 tok/s for prose. The highest individual code sample is 17.583 tok/s
with 3,591 emitted tokens and 2,389 of 2,484 drafts accepted. Median CPU
expert jobs per emitted token fall from 354.84 to 295.48 and from 398.11 to
361.11, respectively. The paired median prompt-time ratios are 0.996324 for
code and 1.000694 for prose, so the prefill preservation gate fails. Keep
stock placement. To revisit the decode gain, isolate cache selection from
prefill admission and handoff, then measure under a new matched plan.

The two admitted profile files at `5e75c7dbe` have the same first 132
experts and the same aligned size in each slot. Comparing their verified
packed manifest gives 979 changed slots, all in the 1,124-slot loan tail.
The stock and blended tail each refill 2,321,664,000 payload bytes.
Restoring stock first and then installing the blend would issue another
2,010,419,200 H2D bytes. The measured bulk-copy reference puts that extra
copy at about 0.31–0.32 s before copy scheduling or queue delays.

In the serving generator, the same refill routine also runs before a
prefill window and when a larger scratch loan replaces a smaller one.
Only the final successful prefill handoff can select the alternate tail.
Earlier window refills and cancellation still need a valid map for the
ordinary request flow. Check the actual loan covers every changed slot and
that both source and destination sizes match before issuing any alternate
copy. The cache maintains both an internal CPU residency table and the
published host/device table. The current adaptive replacement requires the
cache to be ready. A refill-specific publication must complete under the
checked lease, before admitting decode readers, and stop on partial failure.
Charge final refill and draft activation to prompt time as the existing
server does. Bind intermediate window work and repeated request paths to
their actual residency before making a phase-separation claim.

The default-off `STRATA_SYCL_DFLASH2_DECODE_REFILL_PROFILE` path takes a
STRP file and starts with the normal global profile. Startup validates every
admitted slot, checks equal packed payload size at that slot, and retains
source pointers from the immutable RAM arena. At a successful final handoff,
the existing loan must cover the entire changed range. A refill under the
lease validates both residency maps, submits and drains the replacement
payloads in the existing loan's destination order, publishes the device
table and commits the CPU table before
reopening decode admission. Early window refills, cancellation and a
partial loan preserve the current valid placement. The standalone physical
context diagnostic exercises the full fill separately from the serving
request's output reservation. After a successful switch,
subsequent short requests can use the now-installed decode layout.

The [isolated build](../bench/dflash2_decode_ranked_refill_build.py) applies
the six-file change through `ffc455c22` to the retained primary DFlash2 recipe.
The generator projection excludes the separate memory observer. Under the
existing cache-loan audit switch, the generator checks the CPU residency map
and reads the GPU map at each prefill segment and after final refill. It emits
the request, phase, span, masked-slot boundary and map digest. Keep this
readback off for clean timing. Rebuild all affected objects and both same-build
fixtures. The fixture runner at `a57499a15`
checks the host lease fixture and runs the bounded SYCL ranked-refill cases
with parameter validation. The device fixture covers
wrong extent, changed prefix, missing or aliased slots, reader exclusion,
payload and both tables, and fail-stop after an injected copy or publication
failure. The standalone host precheck uses the three fixture/lease source
files from `4757120ec` with `/usr/bin/x86_64-linux-gnu-g++-13 -std=c++20
-O2 -Wall -Wextra -Werror -pthread -Iinclude tests/core/prefill_scratch_test.cpp`
in a private source tree. The compiler SHA-256 is
`1353e9bdd29a7295c7226bf6c63abccce056d8cac31f112e5cdbecc3f28c2769`.
All 40 cases pass, including rejected and repeated check admission on the
same generation. The standalone result checks 267 system headers and uses
no SYCL runtime. The temporary executable is retired. For the separate
native syntax precheck, use all six compile database entries for the
changed generator, cache implementation and host/device fixtures. Materialize
the frozen projection in a private tree. Keep the retained compiler,
options, working directory and environment. Redirect source paths to the
projection and replace `-o … -c` with `-fsyntax-only -MD -MF …`. Validate
actual compiler dependency hashes against the committed project and retained
external inputs. This check creates no native executable.
The first syntax invocation stopped at the compiler's unused
`-fsycl-id-queries-range=size_t` message. Keep the original flag. Accept only
that exact driver warning, a zero exit and a verified dependency list on
the retry. The retry on `da6ff1b5d` passes all six entries with one instance of that
warning. The two generator variants check 809 and 810 inputs, the two
ExpertCache variants check 660 each, and the host and device fixtures
check 272 and 735 inputs. The updated projection matches the five unchanged
files. The [repeat check](../bench/dflash2_candidate_sycl_syntax.py) at
`a17905e15` passes both generator units for `ffc455c22`, with 809 and 810
verified inputs and no compiler diagnostic. The full link and device runs
remain pending.
The live RESTORE runner at `a57499a15`
uses the previously checked request bodies on the new build. Compare stock
and final ranked refill at each parked extent, 32,769 and 253,919 tokens.
In each process check a fresh long prefill, an unrelated 33-token request
and the restored prefix with an 8,209-token suffix. Bind the masked prefix,
the full map used for the short prefill, and the final payload and map in
order. The near-capacity request reaches 262,128 tokens. The standalone
context runner first checks
bounds and a 16,385-token handoff, then requires consuming the final slot of
the 262,144-token context with zero output.

The final live case sends native `STOP` after the masked expert map and
the first QSA KV-stage marker on a 32,769-token request. A cancelled read
must emit zero tokens, republish the same map and payload, and admit a fresh
33-token request through the decode cache. Repeat after a successful prefill
has installed the blended placement. Only the successful long request may
publish the alternate tail. Keep the native case and the physical full fill
as separate qualification results.

The offline check at `0715d2d3c` uses the retained primary build metadata
to reproduce the four live request plans and the two standalone requests.
The phase reader accepts four synthetic traces and rejects sixteen with
changed map digests, failed payload checks, premature or extra publications,
or a missing final handoff. The masked, stock and blended digests are
`9377e60e8ad8ea63`, `9e0b070ebe90ab9b` and `68eea56314d4990b`.
The host controls at
`2c8df018b` pass five tests. An in-process native-protocol peer confirms
both STOP/recovery sequences, mask rejection and refusal to count a late
STOP as prefill cancellation. The timing reader also refuses missing,
early, late and wrong-size refill events.
The isolated build is configured at `d15fe1cb6`. Its recorded inputs
cover 1,327 project files, the six ranked-refill overlays on `968e71988`,
the two original profile files and four generated build recipe files.
The full build at `edabb557c` closes with 141 fresh objects from 136
translation units and 13 executable identities. The same-build host
fixture passes all 40 lease cases at `7a8e4195d`.
The first device fixture exits zero and verifies the replacement payloads
and both maps. The runner stops because full UR tracing exposes the
qualified preload's deliberate null-platform query before main. It reports
`UR_RESULT_ERROR_INVALID_NULL_HANDLE` once at that query. The validation
logger is empty and no fresh Xe fault occurs. Preserve this failed fixture
cohort and use a fresh plan for the corrected trace check.
The revised runner at `78fdc2e3d` reuses the shared strict trace reader.
It accepts the original complete trace and rejects six mutations, including
a duplicate probe and an identical null-handle result after startup.
The fresh four-process cohort at `c6839420b` uses the same native executable.
It passes all 40 host cases, replacement payload and CPU/GPU map checks,
and both expected failure exits with decode admission blocked. All three
device validation logs are empty and the processes close with no fresh
Xe fault. The live RESTORE plan pins this successful fixture receipt.
The stock and ranked 32,769-token RESTORE cases both pass on this build.
Each parks the long state, serves an unrelated 33-token input, and reads
8,209 fresh tokens after restoring, reaching 40,978 prompt tokens. Their
batched segments use the same masked map and report the same work. The
ranked arm publishes 2,321,664,000 bytes at both long handoffs. Its 33-token
request uses the installed decode map without another refill. Each case
verifies its own saved KV and running state, whose digests differ across
the two placements. The first verifier window processes the last prompt
token after handoff under the selected decode layout. All three one-token
outputs match across arms. Both owners close with quiet validation and
no fresh Xe fault.

Both near-capacity cases restore 253,919 tokens from RAM and read 8,209
fresh tokens to reach 262,128. Each verifies 3,607,695,360 bytes of target
KV across 12 layers and 118,069,304 bytes of running state at the parked
extent. The two long segments match in prefill attention and KV-stage work.
The ranked arm verifies both 2,321,664,000-byte payloads and the published
ranked map. The intervening short request uses the installed map without
refill. All three one-token outputs agree. Both owners close normally with
empty validation logs and no fresh Xe faults.

The cancellation case sends STOP after the first QSA KV-stage marker
with stock and then ranked placement installed. Both requests return zero
output and restore the original map and payload. Each is followed by a fresh
33-token request that completes on the preserved map. The intervening
successful 32,769-token read is the only request to publish the ranked
tail. The owner closes normally with quiet validation, no fresh Xe fault
and all 15 model asset hashes checked. This closes live RESTORE and
cancellation qualification.

The same-build standalone diagnostic passes the 16,385-token check with
16,384 batched rows on the GPU and four expected output IDs. Its full
case consumes all 262,144 context tokens. It batches 262,143 rows, with
122,880 in VRAM and 139,263 in host RAM. It verifies the final physical
slot, emits zero output tokens, exits normally and records no fresh Xe
fault. The diagnostic uses the stock profile without a serving cache loan.
The live tests above qualify the separate ranked handoff.

The timing plan at `796e418c1` consumes the committed validation results.
The two closed validation captures were retired after matching the terminal
receipts to `3d260ae32` and `d74bc9428`. Both original `record.json` files
remain byte-identical. Inventory hashes cover sorted state-relative paths,
byte counts and file hashes.

| Scope under tuning state | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-ranked-refill-restore-v1` | 290 | 62,771,581 | `52a4ba3e7761a461ecf07072d57627db1d2bb52ecfc85d219b929e96a84583bd` |
| `dflash2-decode-ranked-refill-context-v1` | 119 | 26,523,244 | `6c3f079a7f625edc8e7b8e801160aa1ac46901532f51e3b0fc0edcb18b160ecb` |

Retired the closed device fixture traces after the first live pair and
verified both original `record.json` files are unchanged. The failed V1
evidence at `1afe5f82e` remains
distinct from the closed V2 proof at `c6839420b`. Inventory hashes cover
sorted state-relative paths, byte counts and file SHA-256 values.

| Scope under tuning state | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-ranked-refill-checks-v1` | 7 | 249,123 | `e42e3a390d09f5e92a8db995b84a9cdf7b41ed878c0d442bc1e351cb4e2e5719` |
| `dflash2-decode-ranked-refill-checks-v2` | 15 | 496,278 | `971f8af45108f2f488e978c4843fd7d1a9a85897f27b9681a948ec2ebef2b455` |

The primary prefill executable supplies the ranked-refill baseline. The
pending route-census comparison also checks that executable and the
independent `96832af6f` decode build. Keep the two checked phase references
and the ranked-refill candidate through this serialized comparison. Review
the added generation at the first failed qualification gate or the closing
timing decision, before starting another engine build.

After the native gates, the timing runner at `a57499a15`
uses one binary and the same starting profile for three matched independent
process pairs. Enable only final ranked refill in the candidate. Confirm
both actual long handoffs and the 2,321,664,000-byte payload publication,
and check that the short warmups leave the startup map in place. Keep the
first-use and subsequent PP, client TTFT and TG measurements separate.
Require both workloads to keep their actual prefill work and pass the phase
preservation gates. This prototype is original fork code. The speed
controller requires the closed live RESTORE and physical-context receipts
from this executable's build before launch.
The frontend checks pass at `af9c68a6a`. Run the fixed stock/refill,
refill/stock and stock/refill process pairs on that plan.

All six independent processes exit normally with quiet validation and no
fresh Xe faults. Paired requests match in fresh input and actual prefill
work. In each candidate process, the two long handoffs each publish
2,321,664,000 bytes. The short warmups use the stock map.

| Workload and pair | Generated tokens, stock → refill | Prefill tok/s, stock → refill | TTFT s, stock → refill | Decode tok/s, stock → refill |
| --- | ---: | ---: | ---: | ---: |
| Code 1 | 3,195 → 3,591 | 932.545 → 932.471 | 104.545 → 104.549 | 15.604 → 16.833 |
| Code 2, reverse order | 3,195 → 3,591 | 933.658 → 930.479 | 104.424 → 104.769 | 15.535 → 16.789 |
| Code 3 | 3,195 → 3,591 | 930.097 → 932.845 | 104.828 → 104.516 | 15.621 → 16.616 |
| Prose 1 | 9,670 → 8,212 | 1,034.828 → 1,028.080 | 93.223 → 93.838 | 11.218 → 11.244 |
| Prose 2, reverse order | 8,743 → 8,212 | 1,024.013 → 1,036.069 | 94.210 → 93.116 | 11.184 → 11.500 |
| Prose 3 | 8,618 → 8,212 | 1,033.543 → 1,033.014 | 93.342 → 93.389 | 11.157 → 11.427 |

Decode improves in all three pairs. The paired geometric gains are 7.437%
for code and 1.819% for prose. Median CPU expert misses per output fall
from 354.84 to 295.48 for code and 396.57 to 361.11 for prose. Each layout
repeats its code output and draft counts in all three runs. The candidate's
prose outputs and draft counts also repeat, while the stock runs record
three distinct output hashes and the lengths above.

The median paired prompt-time increases are 0.00785% for code and
0.05121% for prose. The median paired TTFT increases are 0.00383% and
0.05035%, respectively. The preregistered preservation gates both fail.
Keep the stock path. The measured stock TTFT spans 0.404 s for code and
0.987 s for prose. This comparison leaves the cause of the TTFT spread
unresolved. The compact result retains all samples and the verdict under
`dflash2_decode_ranked_refill_speed_v1`.

#### Placement after early decode output

The same-binary comparison at `ac3638fb3` closes all six independent
processes in stock/blend, blend/stock, stock/blend order. The native source
is `d3618e336`. Both arms use the same stock prefill placement and T4
schedule. Each process runs the 96,204-token code and 96,274-token prose
inputs with thinking enabled and zero prefix reuse. The native route and
logical prefill work match between arms. All owners close with normal
exits, matched final model assets and zero fresh Xe faults.

| Workload and pair | Prefill seconds, stock → blend | Client TTFT seconds, stock → blend | Decode tok/s, stock → blend |
| --- | ---: | ---: | ---: |
| Code 1 | 102.1628 → 102.3075 | 103.519 → 103.656 | 16.389 → 17.740 |
| Code 2 | 102.2576 → 102.6707 | 103.683 → 104.034 | 16.368 → 17.776 |
| Code 3 | 102.2289 → 102.1406 | 103.566 → 103.481 | 16.068 → 17.680 |
| Prose 1 | 92.5147 → 92.4994 | 92.705 → 92.685 | 11.592 → 12.017 |
| Prose 2 | 93.1709 → 92.6509 | 93.358 → 92.835 | 11.613 → 12.017 |
| Prose 3 | 92.7722 → 92.4856 | 93.025 → 92.669 | 9.719 → 11.863 |

The candidate installs after the first client output and at least 32 native
outputs. It restores stock before request completion. Each direction
requests 2,010,419,200 H2D bytes across 979 slots. The combined transitions
take 670.064–672.456 ms per request, included in the measured decode clock.
Both arms charge final commit retirement. Earlier bounded checks at
`3c0a8d8aa` verified the map, boundary payloads, cancellation and successive
requests on the same executable.

The candidate wins all three pairs in both workloads. Paired geometric
decode gains are 8.96% for code and 9.40% for prose. The third prose control
has the same output, draft and expert-job counts as the first two but is
about 16% slower. Its cause is unresolved. The first two prose gains are
3.67% and 3.48%. Output lengths are 3,195 → 3,135 for code and
8,618 → 8,052 for prose. CPU expert jobs per output fall from 354.84 to
296.67 and from 398.11 to 361.01. These are job counts on the observed
routes. The comparison leaves physical DRAM traffic and CPU service time
unmeasured.

The median paired code prefill time and TTFT rise 0.142% and 0.132%.
The predeclared preservation gate fails. Keep the stock route and close
qualification for this version. Task and agent validation, physical
262,144-token capacity and live RESTORE remain separate checks for any
future version. The measured implementation prepares the placement tables
before serving. A follow-up can defer that work to decode and hold the
entire prefill path constant. The current timing evidence leaves the cause
of the prefill difference unresolved.
[Committed timing and decision](https://github.com/yqYo1/Strata/commit/ac3638fb3708cccaa6e73bc8629cb048af148e7d).

The later per-layer build at `398d6480b` already defers preparation until
after first output. That six-process comparison at `ba12854cc` fails its
performance gate, with code and prose geometric TG ratios of 1.014 and
0.955. Two blended repetitions with the same emitted and verified work
differ by about 120 seconds on code, almost entirely between completed
installation and restoration. The sub-second transition cannot explain
that spread. The independently prepared global eager/deferred projection
at `4c5f7fd75` has no runtime evidence. Keep its source in Git history and
the stock placement active. Both historical profiles use 1,256 actual
slots. The global loader's requested `--expert-cache 968` expresses the
packed byte budget, and the profile fills those 1,256 slots.

The [budgeted replay](../bench/dflash2_decode_placement_budget_replay.py)
screens smaller changes to the same map before another model comparison.
It compares one-eighth, one-quarter and one-half of the original one-way
transfer budget against stock and the same full set of 979 disjoint
substitutions. It retains the original layer quotas, slot sizes and 132
protected slots. It orders changes by the measured training counts and the
original 75/25 code/prose weighting, normalized by each workload's stock
logical weight bytes and each swap's transfer bytes. The reserved prose
suffix stays out of selection. Require exact reconstruction of the original
profile hashes, slot geometry and replay totals before scoring the subsets.
Select the smallest copy budget that preserves at least half the full map's
reduction in jobs and logical packed bytes on both training workloads. If none
does, select the positive candidate with the best worst recovery across those
four metrics. Verify that the chosen map also improves both metrics on the
reserved prose suffix and commit its score and rank digest. The suffix
validates the choice without participating in the ranking.

The replay reconstructed all 979 substitutions and selected 486 at the
half-budget point. The selected map requests 2,008,473,600 bytes for
installation and restoration together. CPU jobs and logical packed bytes
fall by 11.30% and 11.48% on training code, 6.42% and 6.50% on the training
prose, and 5.29% and 5.42% on the reserved prose suffix. The smaller
budgets miss the half-recovery gate on at least one training metric.
The selected rank digest and each original score are stored under
`dflash2_decode_placement_budget_replay_v1` in the service result. Actual
throughput and transfer overlap remain unmeasured.

Use the [CPU leaf cost replay](../bench/dflash2_decode_adapt_cost_replay.py)
with `--placement-budget` to price the same 486-slot map on the training
code. Bind both leaf observations to that request's body, output, thought,
draft counts and exact format-by-width CPU jobs. Reconcile the stock sum
to the two observed clocks within per-job rounding. Apply the same unit
costs to the candidate's remaining jobs. Compare estimated CPU time per
output against the 85.71 ms available from six fully available cores at
70 tok/s. Report the estimated copy time separately. This calculation
preserves the selection and estimates neither CPU/GPU overlap nor held-out
latency. It helps price the remaining CPU work before selecting further
changes to the verifier and CPU expert kernels.

The corrected controller at `4725f0e58` reconciles both stock CPU leaf
clocks and all 28 format/width groups on the 4,111-output code request.
This estimates 156.18 CPU ms per output for stock and 137.19 for the
selected map, a 12.16% reduction. The six-core leaf-only rate moves from
38.42 to 43.74 tok/s. Reaching 70 tok/s requires another 37.52% cut to
the candidate's CPU leaf time at this work mix, before scheduler or GPU
costs. The requested round trip at the separate 6.291 GB/s large-copy
reference is 0.319 s. The initial invocation at `d98390889` stopped before
the replay because the entrypoint omitted its module argument.
The compact result is `dflash2_decode_placement_budget_cpu_leaf_v1`.

The [independent capture](../bench/dflash2_decode_placement_budget_capture.py)
reconstructs that committed subset and verifies the same rank digest against
the closed training evidence before capture and scoring. Use one stock
process for each of the existing independent 96K code and prose bodies.
Require their original body identities, native work reconciliation and both
replay metrics to improve on each. Keep the stock native placement during this
test. A positive result permits a separate native placement trial with the
same prefill route and matched speed conditions. Revisit the raw captures
after the independent replay closes, retaining only required samples and
evidence in Git unless the placement trial needs their actual bytes.

Both independent requests close normally without a fresh Xe fault. Stock
replay reconciles with the native CPU counters on both routes. Applying
the unchanged 486-slot map gives the following reductions.

| Workload | Fresh input / generated tokens | Verifier windows | CPU jobs removed | Logical packed weight bytes removed |
| --- | ---: | ---: | ---: | ---: |
| Code | 96,204 / 3,195 | 1,024 | 125,216 (11.04%) | 259,221,196,800 (11.21%) |
| Prose | 96,274 / 9,357 | 5,612 | 242,862 (6.51%) | 502,291,148,800 (6.59%) |

Both criteria pass on both bodies. The next placement test must check the
actual installed slots, bounded switch and restoration, then charge both
transitions in a paired native comparison. The model in this capture
used stock placement. No native speed or quality gain is established.
The [profile materializer](../bench/dflash2_decode_layer_placement_build.py)
uses `budget-profiles` to recover the original slot order, verify the
selected rank digest and write the stock and half-budget profiles for that
native admission. The held-out counts do not participate in selection.
The materialized profiles preserve 1,256 slots including the first 132
protected slots. Readback reproduces the selected digest for all 486
changes and the 2,008,473,600-byte round trip. The exact file identities
and source recipe are recorded under `dflash2_decode_placement_budget_profiles_v1`.

The native placement check at `01197b300` uses these profiles on the
retained primary engine with only the owned decode generator projected.
All three bounded owners close without a fresh Xe fault. The 486-slot
switch and restoration request 1,004,236,800 bytes each and take
339.769–349.567 ms together in the two audited cases. The three capped
controls match stock output and state after restoration. The injected
failure drains the first copy, verifies the masked map and exits before
another verifier window. Use the paired 96K plan for actual throughput.

The first closed pair at `db4c0213a` changes the code width counts from
170/105/104/645 to 91/52/77/625. The stock body, output and width counts
match `dflash2_decode_width_clocks_v1`. Pricing both mixes with that
observer's stock width means raises the reference verifier time from
183.34 to 193.44 ms per window. The measured whole-decode interval falls
from 197.40 to 195.91 ms per window. Holding the old width
costs and the other stock costs per window fixed gives a 207.50 ms
candidate reference. The measured candidate is 11.59 ms below it. Use a
new matched-width comparison after the speed check to locate changes in
CPU service, GPU work and waits.

The second placement repetition at `84bfb6651` preserves the candidate's
code and prose output, draft counts and CPU jobs. Normalize those jobs by
output length before using them to size a further placement change.

| 96K workload | CPU expert jobs per output, stock / candidate | Logical weight visits at 70 tok/s, stock / candidate (GB/s) | Time allowed per candidate window at 70 tok/s |
| --- | ---: | ---: | ---: |
| Code | 354.84 / 317.36 | 48.25–53.83 / 42.59–48.62 | 48.67 ms |
| Prose | 399.46 / 370.12 | 54.25–60.65 / 49.84–56.55 | 23.65 ms |

If the 33.72 GB/s sequential CPU read calibration were fully available
to the expert reads, at least 20.8% of the candidate code's lower-bound
weight visits and 32.3% of the prose visits would still need to be
avoided or supplied outside DRAM. This compares logical packed-weight
volume with a separately measured access pattern. Cache reuse,
effective DRAM demand for the live route and CPU arithmetic cost remain
open. Give reductions in whole expert jobs priority over small changes
to one dot-product bin.

The six-process clean comparison closes at `308c855dd`. Both workloads
match actual prefill work across all three pairs. Every process verifies
the model assets, exits normally and records zero fresh Xe faults.

| 96K workload | Median PP, stock / blend (tok/s) | Median TTFT, stock / blend (s) | Median TG, stock / blend (tok/s) | Paired TG geometric ratio |
| --- | ---: | ---: | ---: | ---: |
| First long code request | 929.67 / 930.87 | 104.908 / 104.719 | 15.752 / 17.255 | 1.09624 |
| Subsequent prose request | 1038.11 / 1037.31 | 92.924 / 93.003 | 11.344 / 11.606 | 1.02255 |

The prose prompt-time and TTFT ratios exceed one in all three pairs. Their
paired medians are 1.000837 and 1.000850, so the candidate misses the
prefill-preservation gate and remains opt-in. The code rates increase on
all three pairs, with 3,195 stock and 2,879 blend outputs and different
verifier work. Prose produces 8,618–9,011 stock and 8,446 blend outputs.
The 486-slot round trip requests 2,008,473,600 H2D bytes per switch/restore
pair. Preparation and both copies take 335.711–353.673 ms across the six
candidate requests. Use the width-four bracket below to attribute the
change in service and waiting across placements. A phase-preservation
retest would need a separate first-long control for each workload.

The placement build's compiled verifier and clock header retain the
original width-four observer. The source hashes match its build receipts.
It accepts `wall:5` and `5` for the wall and device arms at native request
5. The narrowed-width and resident-envelope selectors belong to newer
source and need separate build qualification. The width-four observer
samples windows 9–12 of that width. The placement switches after at
least 32 emitted tokens, before the next verifier window. For the
placement arm, check each sampled position against the actual logged
switch offset from the last prompt position. The historical stock
positions 96249/96253/96257/96261 establish neither the new positions
nor placement at those positions. Match positions and work within each
placement's wall/device bracket and verify whole-request overhead.
Cross-placement timing of different token or expert work is conditional
attribution. A fixed-work comparison requires a captured replay input.

Use the [code-only timing controller](../bench/dflash2_decode_placement_window_clocks.py)
after the six-process speed experiment closes. It runs four fresh
processes on the same half-budget executable, with the observer order
reversed for the second placement. Retain this executable and its
verified inputs through that comparison. The code body and actual
request counters are checked against the completed clean cohort.
The controller also requires the observed blend samples to appear
after the native install record and before restoration in the same
request. Profile overhead is checked separately within each placement.
With the measurement lock held between the last two clean runs, the
parser smoke check combined the first closed stock and blend code
frames with synthetic clock records. Both observer modes passed for
both placements. A position before installation, a record before
installation and a record after restoration were rejected.

The first stock wall-clock run at `5a2920a96` completes the original code
work and closes both owners without a new Xe fault. The four wall-clock
samples are 196.821–204.964 ms. Post-run validation rejects the three changed
CPU replay inputs from `316dc8ef5`. They were outside the direct measurement
source list and inside the retained build controller's source inventory.
The result remains failed and is excluded from the four-arm timing decision.
V2 restores the three tracked inputs to their recorded build hashes and
includes the retained build's controller source map in its committed
measurement pins. Keep the same executable, workload, cases, observer
overhead limits and stopping rules for the fresh comparison.

The V2 stock wall control closes at `ca6c57fda`. It matches the clean
request, output, draft counts and verifier width mix. All postconditions
pass, with a normal exit and no fresh Xe fault. The four width-four
windows at positions 96249, 96253, 96257 and 96261 take 187.135, 183.627,
198.858 and 203.127 ms. The first device-observed run uses this control to
check the clock overhead. Placement attribution needs the full bracket.

The stock device arm at `77af4a4a9` matches the wall control's request,
output, verifier work and sample positions. All postconditions pass with
zero new Xe faults. Measured window-time ratios are 1.0723, 1.0450, 0.9716
and 1.0305. The whole-decode time ratio is 1.0042. Both overhead checks
pass the fixed 1.10 bound. The medians of the four summed GPU graph
intervals and the disjoint inter-graph intervals are 93.625 and 97.880 ms.
The host wait and CPU pool callback clocks cover overlapping intervals.

At width four, four emitted tokens allow at most 57.143 ms per window at
70 tok/s. Holding the observed median graph time fixed would allow only
42.72 tok/s at that output yield even if all gaps vanished. Use this bound
for these width-four samples. Improving the graph time, increasing actual
verifier yield, or both is required alongside waiting-time work. The 12
GDN-to-QSA boundary segments total 48.930 ms median graph time. Use a
finer breakdown before choosing a kernel inside those segments, which
cover operations on both sides of the boundary.

The blend device arm at `875fb9982` matches its clean code workload and
passes all postconditions with no new Xe fault. Placement is installed
after 32 outputs, before the four sampled windows. The median graph and
gap times are 93.459 and 95.329 ms; GDN-to-QSA contributes 49.024 ms.
Across the whole decode, the stock and blend arms produce 3.120 and 3.407
tokens per verifier window. Total decode time divided by the window
count, including placement transitions, is 198.417 and 197.968 ms.
The observed 9.45% throughput difference is accounted for by 9.20% more
tokens per window and 0.23% less time per window. This describes the two
realized trajectories. The output and routing work differ. Use a
fixed-routing replay to test placement effects on service independently
of token yield.

The complete clock comparison at `776474665` closes all four owners
without a new Xe fault. Each placement independently matches its clean
work, output and four window positions. Blend graph-enabled/wall-only
window ratios are 0.9114, 1.0095, 0.9808 and 0.9288. The whole-decode
ratios are 1.0042 for stock and 0.9991 for blend. Both pass the frozen
1.10 factor. Wall-only TG is 15.791 stock and 17.195 blend on this code
body. Cross-placement attribution remains conditional on their actual
workloads, and the prior prefill-preservation decision still applies.

Retire the closed timing captures, placement build and completed CPU sign
component build below. The historical placement reader recovers 1,327
project inputs, 1,475 compiler inputs, 30 link inputs, 139 objects, the
recorded recipe and all 11 executables. The CPU component's original
`d82a92370` source and GGML revisions recover 210 and 1,376 inputs. Its
recipe, 628 compiler inputs, 22 external link inputs, three executables
and the same-build archive match. The next CPU pool comparison consumes
`ff88ddd5e` and the original routing capture, and builds its own two
targets. The fixed-routing experiment needs a new capture. Keep the
materialized placement profiles for that comparison.

| Scope under tuning state | Entries | Bytes | Inventory SHA-256 | Retained `record.json` SHA-256 |
| --- | ---: | ---: | --- | --- |
| `dflash2-decode-placement-budget-native-v1/{build,cache,owned,ownership.json,source,tmp}` | 2,093 | 223,778,762 | `e4f88d6ccbf5dc06ba6f5d7f58e9a7273285b367c79b00bf163d83f11689ee0f` | `3c52a25b95355fa53899515c9602249d63e0e7f12bef256d370131231c0a72c8` |
| `dflash2-decode-placement-window-clocks-v2/{0,1,2,3,host}` | 565 | 60,342,277 | `2216cc21a72749233d003bcf5d51d08c0fd9702bd9ef52f87c69db498eee8122` | `6b77530c769fad1d8f5be16ccb55cd1c32b8cdd72368ac46baec2ee602a8454f` |
| `cpu-iq3xxs-sign-expansion-v1/{build,cache,compiler-inputs.json,execution.json,external-inputs.json,owned-0,owned-1,owned-2,owned-3,owned-4,owned-5,owned-build,owned-check,tmp}` | 163 | 23,062,274 | `4ffb3b8df825596826ec0e21eeb6e111392c2c1de81428488e3544e49d86ce7d` | `70af5b797c09c2d821542827bc34f0dd1f577a9f9e4e2ecb38a4428b8f70e0e6` |

Each inventory hashes the sorted path, type, byte count and file digest
or symlink target. Preserve the two validated native phase references
for the weak-draft and prefill comparisons. The IQ3_XXS pool comparison
is the additional temporary CPU fixture build through its correctness
and timing screens.

Use zero-based layer 2 of the four-token code window for the first
fixed-routing capture. `doorbell_publish` writes the four FP32 expert
input rows, ordered top-10 IDs and combine weights to `h_x_`, `h_ids_`
and `h_w_`. Copy these 41,280 bytes on the host after the checked layer
event and before entering the CPU pool or queuing work that can reuse
them. Bind the copy to width, position, layer, request, selected expert
shard hashes and the exact completed replay. The older routing-only
capture writes zero in the weight field and lacks the activation rows.
It still supplies the existing CPU sign comparison's seeded workload.

The diagnostic producer on the retained engine uses `wall:5` and
`STRATA_SYCL_DECODE_ROUTE_SNAPSHOT` in private launch storage. It stages
the first sampled window's layer-2 payload after the checked incoming
layer event. It writes one exclusive `STRATAR1` file after completion of
both window streams and any head sampling. The file starts with the
eight-byte tag, eight unsigned 64-bit fields (request, position, window,
layer, width, embedding, top-k, expert count), and the four input and four
verifier output token IDs as signed 32-bit values. The contiguous FP32
activations, signed 32-bit route IDs and FP32 weights follow in token order.
The 41,384-byte total uses the pinned x86 host's little-endian representation.
The normal launch leaves the capture disabled. The candidate produced 11
fresh targets with 1,475 verified compiler inputs and 30 link inputs.
The first short control at `80e68f392` generated all 64 tokens and exited
normally with no fresh Xe fault. It rejected the newer explicit-width
selector. Its trace starts nine width-four windows and its selector never
arms the observer. Keep that failure. The second plan uses the retained
adapter's `wall:1` selector and a 128-output cap to reach four sampled
windows. The paired check at `0d57c34a1` emits the same 128 tokens, accepts
62 of 73 drafts and reaches the same sampled positions 130, 168, 170 and
197 in both processes. The capture matches the emitted anchor and first
output at position 130. It holds 40 ordered route entries for 30 distinct
experts. Both owners close normally with unchanged assets and no fresh Xe
fault. This validates the producer and reader on the 82-input case.
The two pinned placements classify the same six resident experts and
eight resident entries in this payload. Use it to verify replay input and
combine handling. Verify that the long capture exposes different actual
residency before using it to compare the placement change.
For the long case, use the exact 96,204-input thinking code body and four
original warmups, the retained stock placement and `wall:5` on the same
image. Bind the snapshot to the first completed sampled position, pin the
selected layer's expert shard hashes and use a single guarded case before
measuring either placement. The short check supplies no sustained speed
or long-context performance evidence.

The 96,204-input capture closes with the reference's 3,195 outputs,
2,173 of 2,248 accepted drafts, matching output and reasoning work, and no
fresh Xe fault. Request 5, position 96,249, layer 2 holds 40 ordered entries
for 33 experts. Both maps classify 9 experts and 10 entries as resident.
The maps agree on every expert at layer 2, so the replay gate fails for
any window at that layer. The other 43 changed layers include layer 28,
where 38 expert assignments differ. Before another capture, select a
layer with verified map differences and still require changed assignments
among the real recorded rows. The traced model run supplies no clean
speed sample. The exact capture and both map identities remain under
`dflash2_decode_route_snapshot_long_v1` in the compact result.

The existing capture guard requires a GDN layer followed immediately by
QSA and excludes drafter tap layers. The pinned geometry at `968e71988`
uses QSA at layers `3, 7, ..., 47` and taps at `5, 15, 25, 35, 45`, with
zero-based indices. Layer 28 is followed by GDN and fails the guard.
Layer 18 is the eligible layer with the most map differences
at 34. Layers 26, 34 and 38 each have 22. The original capture's pinned
`native_experts.txt` verifies the layer-18 and layer-19 layout records.
Keep the existing guard and change the payload layer, reader and plan
together. The short diagnostic checks the new capture contract. The 96K
replay still requires a tier change in the actual captured rows.

The layer-18 observer passes the paired 82-input check at `67abd1133`.
Both processes emit the same 128 tokens, accept 62 of 73 drafts and
complete the same four observed positions. The snapshot binds position 130
to the continuation IDs. The pinned maps move six of the 40 captured rows,
two to GPU and four to CPU.

The guarded 96K capture at `427496254` matches the original 96,204 inputs,
3,195 outputs, 2,173 of 2,248 accepted drafts, and the original output,
reasoning and expert work. It exits normally with no fresh Xe fault.
Request 5, window 9, position 96,249 yields 40 ordered routes across 37
experts. Both layer-18 maps hold 26 experts. Seven routes move from GPU to
CPU and one from CPU to GPU, for seven changed distinct experts. The stock
map has 12 resident experts across 14 rows in this window. The half-budget
map has seven across eight. This completes admission for fixed-work replay.
The tracing run qualifies the capture only.

With `427496254` reachable from the pushed primary, recovered the exact build
inputs, recipe and executable identities and retired the completed diagnostic
scopes under the measurement lock. Keep the three sealed receipts and
the 41,384-byte long payload with SHA-256
`370f8608e397f86efb3868c38d9d7d48a0040b337b1f4e4bac5517cdbbcdf13f` for the
fixed-work replay. All 23 phase-reference executables matched after retirement.

| Removed scope | Entries | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-route-snapshot-native-v2/{build,cache,owned,ownership.json,source,tmp}` | 2,093 | 223,721,486 | `9d5e2fae0ecb55df36ebeb02b0f31923bfc37afa2a1db01bc4fb05616272ad5a` |
| `dflash2-decode-route-snapshot-check-v3/{control,snapshot}` | 203 | 23,110,426 | `b0e23de7da9c40772950fd1cf80b4da291af99ab35edc67269839a2f2dc6c3db` |
| `dflash2-decode-route-snapshot-long-v2/{host,0/*}` except the long payload | 144 | 15,298,627 | `f753cbc579ca456500d39468c24ae79da0132fa9776b2c01324760f6eaae1f10` |

Retired the V1 `control` and `snapshot` directories and the V2 `control`
directory and `snapshot` descendants except `route-snapshot.bin`.
Their closed owners and evidence are verified on the pushed primary.
V1 has 104 entries and 11,532,628 regular bytes (SHA-256
`e9773275a383927b71eb485236664a606f53102d427a9dce7cbf2c0b1f1822a7`).
V2 has 201 entries and 23,069,118 regular bytes (SHA-256
`aba7ecb977b4164f166823997bb6ac5169d543c088838d071005dbf4f9e02c07`).
The 96K capture at `d86bb10b7` resolved the short payload's last consumer.
Both payloads record identical assignments at layer 2. Recovered the
original snapshot build's 1,327 source files, 1,475 compiler inputs, 30
link inputs, 139 objects, recipe and 11 executables from its pinned
inputs. Under the measurement lock, removed the following owned paths
and verified all 23 retained phase-reference executables again. Keep the
sealed result receipts. The inventory digest covers sorted relative path,
type, byte count and file digest or symlink target.

| State root and removed scope | Entries | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-route-snapshot-native-v1/{build,cache,owned,ownership.json,source,tmp}` | 2,093 | 223,725,452 | `746f929bd6e7a1bad621cc17dafd20a9748c133538a6d7e920bbd71e46b60be2` |
| `dflash2-decode-route-snapshot-long-v1/{0,host}` | 146 | 15,340,012 | `ebe9eac3918c4afabf75cc8c88490338380ed1bdfdb1ea928d36837d6e96819a` |
| `dflash2-decode-route-snapshot-check-v2/snapshot/route-snapshot.bin` | 1 | 41,384 | `01570caa93d3874bd18df1e631f385d82d26fbae6f06969e701283b1a35e038c` |

For the placement replay, let each map partition the same ordered IDs
into host and resident work. Verify conservation of expert/row pairs,
including each destination in the weighted combine. Keep the production
quantizers, CPU-pool publish callback and resident graph, and retire the
layer 18 combine before reading its distinct output. The continuation of
the real graph also runs layer 19 attention and routing. Time the CPU pool,
resident graph and final combine using separate completion boundaries.
Report critical-path wall time and account for overlap before interpreting
those intervals. Time initial weight placement separately from replay. The
capture and replay require their own committed fixtures. Refuse a path with
an active layer-18 drafter tap, control vector, different width or an
unfinished event.

The fixed layer-18 replay at `b3a2698a9` uses the captured activations,
ordered router weights and all 37 real packed experts. It validates both
placements against tier-specific all-CPU and all-GPU reference rows and
checks the weighted combine and output guards. The replay sets the common
shared-expert contribution to zero and prepares the device activation
before timing. It uses the production CPU dispatcher, five-worker pool,
resident projection and mapped combine. The original weight source and
adjacent model layers are outside this component.

| Median per replay from 12 clean batch pairs | Stock | Half-budget |
| --- | ---: | ---: |
| Routed rows on CPU | 26 | 32 |
| Distinct CPU experts | 25 | 30 |
| CPU pool-run time (ms) | 1.971 | 2.383 |
| Dispatch to pool return (ms) | 2.031 | 2.442 |
| End-to-end wall time (ms) | 2.235 | 2.692 |
| Resident graph ready at pool return | 384 / 384 | 384 / 384 |

The half-budget placement takes 1.098–1.457 times the stock wall time in
the matched pairs, with a geometric mean of 1.213. The measured CPU
pool-run increase accounts for most of the wall increase. One logical visit
per distinct CPU expert accounts for 54.40 and 65.28 MB, or about 27.6 and
27.4 GB/s when divided by those median times. These quotients count the
weight footprint once. Physical DDR traffic, cache reuse and arithmetic
utilization remain unmeasured.

The first device-clock process misses the original clean wall bracket.
The first adjacent-control attempt at `004e411ab` stops after its first
clean control because the launcher overwrites the case directory variable.
The corrected same-binary experiment at `83ffe5ba0` completes all five
processes without new Xe faults. Its second profile has wall ratios
0.946/0.974 against the preceding control and 0.980/0.953 against the
following control, in stock/half-budget order. The first profile misses
the bound against its preceding stock control at 0.875. In the accepted
profile, median resident graph service is 0.573/0.351 ms, combine service
is 0.085/0.101 ms, and the intervening device-clock gap is 1.220/1.882 ms.
The gap includes both host-side progress and submission latency. Keep the
local conclusion and use fresh held-out requests and more layer shapes to
test a placement policy that reduces distinct CPU jobs. Whole-request
throughput, quality, prefill preservation and physical context still need
their matched comparisons.

After verifying the pushed source, build inputs and all three timing
receipts, retired the closed replay's temporary build and raw output.
The exact timing receipts are recoverable from `b3a2698a9`, `004e411ab`
and `83ffe5ba0`. Keep the sealed build `record.json` and the original
layer-18 payload for a held-out replay comparison. All 23 phase-reference
executables matched after retirement.

| Removed scope | Entries | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-expert-replay-native-v1` except sealed `record.json` | 2,381 | 294,477,026 | `cc66a3e9b5132aa5b35e3d7188eaf7d16f78b448bb4a9ea641a89a8ce0e41c88` |

The coarse service-weighted placement screen at `60b3e2e59` fails on
prose. The finer search at `e06f37e74` selects the 73% code mixture from
the two training bodies. It exchanges 492 experts under the same slot
and byte limits. Estimated CPU leaf service falls by 0.93% for training
code, 1.21% for training prose and 0.67% in the reserved prose interval
against the prior half-budget placement. The first independent capture
preparation at `1eb86f2c1` stops before launching a model because it
compares the recomputed weight tuple directly with its stored JSON array.
Compare the full receipts in canonical JSON form. The pinned map, holdout
workloads and decision criteria are unchanged. The independent code process
at `db36affdc` reads 96,204 fresh tokens and generates 3,195 at 15.8 tok/s
with route tracing enabled. It closes normally without a fresh Xe fault.
On the same ordered route, the new map reduces the estimated CPU leaf cost
from 502.080 s under stock placement and 442.421 s under the previous
half-budget placement to 438.432 s. The job counts are 1,133,707,
1,008,491 and 1,000,473, respectively. The prose process at `a9698bc8f`
reads 96,274 fresh tokens and generates 9,171 at 11.4 tok/s with tracing.
It closes without a fresh Xe fault. The estimated CPU leaf cost is
1,629.539 s stock, 1,514.784 s with half-budget and 1,496.281 s with
the new map. The new map improves the estimate against half-budget by
0.90% on code and 1.22% on prose. Both fixed-route gates allow a native
placement trial. Neither process installs the new map.

The [residency calculation](../bench/dflash2_decode_residency_oracle.py)
at `a9698bc8f` checks the original captures and prices each fixed route
using the same CPU leaf costs. Its copy-limited case permits fractional
swaps within layers under the existing 1,004,236,800-byte one-way limit.
Its global cases allow fractional experts, redistribute the 2,575,206,400
resident bytes across layers, and ignore copy time. Each case knows all
future expert routes. It does not supply a deployable map.

| Projected CPU leaf ms per emitted token | Code | Prose |
| --- | ---: | ---: |
| Stock | 157.15 | 177.68 |
| Service-ranked map | 137.22 | 163.15 |
| Ideal under the existing copy limit | 133.16 | 129.52 |
| Ideal per-layer slots, no copy limit | 122.92 | 112.68 |
| Ideal global bytes, current capacity | 121.41 | 109.54 |
| Ideal global bytes, 256 MiB more | 117.63 | 105.01 |
| Ideal global bytes, 512 MiB more | 114.04 | 100.80 |
| Ideal global bytes, 768 MiB more | 110.61 | 96.82 |
| Budget at 70 tok/s on six fully available cores | 85.71 | 85.71 |

Even the best relaxed budgets exceed the full CPU leaf budget on both
routes. The 768 MiB case is a hypothetical capacity and assumes stock
cost per job. Admission, device work, actual DDR traffic, overlap and any
new routing are outside this calculation. Prioritize the delayed top-five
admission and speed comparison, which can omit CPU operations directly.
The selected service-ranked map remains available for independent native
comparison. Retain the existing stock serving reference.

The closed capture table and bound result preserve the useful rows and
identities in Git. The native placement plan consumes the frozen map and
committed comparison. Under the measurement lock, retired the raw cases,
frontend probes and duplicate bound output after verifying closed owners
and the published evidence. All 23 reference executables match before and
after retirement, and the sealed `record.json` stays available. Removed
288 entries and 90,695,531 regular bytes. The inventory hashes ordered
relative paths, types, regular-file sizes and digests or symlink targets.

| Path under `dflash2-decode-service-rank-capture-v1` | Entries | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `0` | 141 | 29,580,139 | `8b773bbc8dacfe5f9b3755f5b09b1ff5b6ef2a538f3776293baf2b80781a5bf8` |
| `1` | 141 | 61,090,490 | `aef208d441376baf49f74e7a96a4d0c81d28bb6c30b49d48592ea6cc3aa895a7` |
| `host` | 5 | 22,098 | `9d60ca76db384b600ba10ee22488d91c41793c93e0a047e16a8953081c7630e3` |
| `independent-service-bound.json` | 1 | 2,804 | `de416d3e56db87f300b879968eb5e0a3b8f2c2bc6a527955e65e70d6b9e8d864` |

The candidate at `e92ed21c0` keeps the existing normalization, FP32
per-row dot order and up projection. It shares BF16 down and injection
weight loads across four verifier rows and reduces the call from 12 to 9
kernel submissions. It also checks cross-row buffer overlap before
submitting any work. The upper bound is 19,906,560 fewer logical weight
bytes per injected call. Actual VRAM traffic, register use, submission
cost and graph service are open measurements.

The traced Arc fixture passes all four pending-write and injection
combinations on the coherent 12-target build. The candidate's residual,
normalization, down values, gates, injection and mixed output match the
per-row path bitwise. The cross-row output alias is rejected. The owner
closes normally with quiet parameter validation and no fresh Xe fault.
See `dflash2_decode_gr_down_check_v1` for the exact fixture and result.
After verifying the pushed result and fixture hash, retired `down4` under
`dflash2-decode-gr-down-check-v1`. Its 24 entries hold 1,173,676 regular
bytes with inventory SHA-256
`c6395c22804663ea93407d5a91ea72d552dc3e5296c7eadbd4470c9a65388ce4`.
The compact result and original receipt remain. The coherent build
supplied the verified archives for the component comparison below.

For the component comparison, keep the actual four-row geometry, baseline
dispatch and checked completion, and charge validation and recording
separately from replay. Rotate distinct down/up weight allocations to
avoid measuring a single hot matrix. Check each layer's exact output
outside the timed region. Separate the first replay, warmed completion
time and instrumented graph service. Advance to a long model comparison
only after a repeated component gain. Keep the up projection independent.

The ordinary-graph comparison rotates 12 disjoint BF16 weight spans and
checks every layer bitwise. Across three independent processes, the five
paired 64-sweep batches each improve. The process median ratios are 0.778,
0.784 and 0.785. The median across processes is 2.360 ms per stock sweep
and 1.846 ms per batched-down sweep. In the separate profiled process,
the median sum of the 12 graph envelopes moves from 2.299 to 1.553 ms.
Normal owner closure, quiet validation and zero fresh Xe faults apply to
both cohorts. The separate first replay and capture samples remain in
`dflash2_decode_gr_down_graph_v1`. These stages qualify a model comparison.

The coherent fixture and graph scopes are closed. Recovered the original
1,327 native files, build recipe, 1,476 compiler inputs, 30 link inputs,
140 objects and twelve executables. The linked graph fixture matches its
690 compile inputs and 27 link inputs. Retired the paths below after the
evidence was pushed. All 23 phase-reference executables match after cleanup.

| Removed scope | Entries | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-gr-down-native-v1/{build,cache,owned,ownership.json,source,tmp}` | 2,095 | 224,539,200 | `ca834662e0b0bc0a9267e0f2765a9d30f19f5d4e36731bdabb4c9f933883f204` |
| `dflash2-decode-gr-down-graph-v1/{fixture-build,smoke,0,1,2,profile}` | 101 | 1,271,170 | `c546942aa6ea98761ae5bcd9e75a7b5e4cb413933dd98b3ef59f00f0560dc72a` |

The opt-in model candidate at `ead063aac` uses only decode graphs with
four rows. The same-image short comparison at `1cd751f74` reads 82 inputs
and emits 128 tokens in each arm, including thinking, with matching output
hashes, an identical verifier sequence and 62 of 73 drafts accepted.
Capture receipts confirm zero batched reads out of 96 in stock and all 96
in the candidate. Both processes close normally with zero new Xe faults.
Retired the short comparison's `stock` and `batched` directories under
`dflash2-decode-gr-down-model-check-v1` after verifying the pushed result,
engine hash and long plan's receipt dependency. Its 204 entries held
23,099,774 bytes with inventory SHA-256
`af7ccc2a3e6161586dd80664375492b82f672b28e025bbd036a745860b024cde`.
The long comparison uses the retained result receipt.
The next comparison holds the pinned 96K code body and setup fixed.
Charge model setup and TTFT separately from sustained generation. Prose,
agent sessions, physical context and RESTORE require separate evidence.

The 96K counterbalanced comparison at `9dcc2e8fd` matches generation,
expert work and prefill dispatch in all four processes. Each emits 3,195
tokens and accepts 2,173 of 2,248 drafts. The candidate improves decode
throughput by 0.13% and 1.04% in the two pairs (geometric mean 0.58%).
Median paired prefill-time and TTFT ratios are 1.000488 and 1.000541.
The predeclared phase-preservation gate requires both ratios at most one.
The candidate closes without promotion. A conditional follow-up can use
matched ordinary segment envelopes on a rebuilt image. The immediate
placement work proceeds with the independent layer-18 capture plan.

The four closed requests match the pushed comparison result. Recovered the
original candidate source, compiler and linker inputs, recipe and executable
identities before deleting the comparison build and raw output under the
measurement lock. Both sealed `record.json` files and all 23 executables in
the retained phase references match after cleanup. The directory digests
cover sorted relative paths, types, file sizes, hashes and symlink targets.

| Removed scope | Entries | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-gr-down-model-native-v1/{build,cache,owned,ownership.json,source,tmp}` | 2,095 | 224,583,053 | `1d3649261c109a2c44ca8877d30d7d81413a92f75798373359e5e71ce3934c1a` |
| `dflash2-decode-gr-down-model-speed-v1/{0,1,2,3,host}` | 561 | 60,296,895 | `16121014ba4e88a7291825529ce1adc5f81b87a118c9881c213b3ef8a3d98a07` |

The measured executable's compatibility adapter rebinds captured event
aliases to the outer replay event. The guarded graph-envelope fixture
checks that its timestamp reader rejects these aliases, and the legacy
`gpu_stamp` implementation throws on SYCL. The ordinary SYCL recording
contract also rejects profiling queries on events returned during capture.
Intel's example for profiling enabled reusable events inside a graph
uses native recording, which would change the path under measurement.
Use the existing guarded ordinary-graph fixture to qualify any proposed
observer on that adapter. Verify output, graph or replay identity and
timestamp order, then bracket its effect before using it on a model.
[SYCL graph recording contract and external events](https://github.com/intel/llvm/blob/sycl/sycl/doc/extensions/experimental/sycl_ext_oneapi_graph.asciidoc#8101-event-limitations) ·
[Intel graph-region timing example](https://github.com/intel/llvm/blob/sycl/sycl/doc/syclgraph/SYCLGraphUsageGuide.md#timing-a-region-of-a-graph).

The Intel extension specifies graph-owned native handles for implicit queue
recording as well as explicit nodes. The installed oneAPI 2026.2 headers
expose that API, and the selected model recipe uses the Level Zero v2
adapter. In the inspected Intel LLVM source at `fbccb466cc`, Level Zero
reports no subgraph support. SYCL passes the parent command buffer into
the callback. The v2 append call holds that buffer's command-list mutex
through the callback, and retrieving the native graph handle locks the
same mutex again. This source path implies a self-deadlock with normal
locking. Intel excludes the matching ordinary-recording test on v2.
The inspected source is a reference for this inference. The installed
runtime was identified from the retained recipe, and the callback was
left unexecuted on it.
[Native-command contract](https://github.com/intel/llvm/blob/fbccb466cc122c294a6c746dcf0d37e45ff70f3c/sycl/doc/extensions/experimental/sycl_ext_codeplay_enqueue_native_command.asciidoc#sycl-graph-interaction) ·
[SYCL command-buffer path](https://github.com/intel/llvm/blob/fbccb466cc122c294a6c746dcf0d37e45ff70f3c/sycl/source/detail/scheduler/commands.cpp#L3185-L3260) ·
[Level Zero v2 locks](https://github.com/intel/llvm/blob/fbccb466cc122c294a6c746dcf0d37e45ff70f3c/unified-runtime/source/adapters/level_zero/v2/command_buffer.cpp#L795-L833) ·
[Excluded upstream test](https://github.com/intel/llvm/blob/fbccb466cc122c294a6c746dcf0d37e45ff70f3c/sycl/test-e2e/Graph/NativeCommand/level-zero_usm_D2H_copy.cpp#L1-L15).

For the width-four GDN-to-QSA breakdown, use the ordinary adapter's
active-from-exec collector control above as the next capability check.
Its earlier small fixture executable has been retired. Recover the fixture
source and recipe from Git and requalify the new build before a model run.
Collect a bounded trace that includes graph
construction, then restrict attribution to predeclared warmed windows.
Join the GDN and QSA kernel instances within their existing replay
envelope and include quiet bracketing runs with the same model work.
The existing full-model collector failed its decode overhead bound.
Preserve that outcome and require a fresh bound before interpreting the
new intervals as representative of quiet execution.

For the device-only fixture arm, use `UNITRACE_ChromeDeviceLogging=1`
with host timing and both Chrome call and kernel logging unset. The
retained indexed collector pins Intel PTI `4b6d74294c` and its recorded
`tracer.h` hash matches that source. Chrome kernel logging enables the
host callback on its own. Chrome device logging selects the device
callback alone under these settings. The callback records the device
interval and kernel ID. The existing reader requires host flow joins,
so the new fixture must instead bind the timed instances to disjoint
replay bounds. Compare the eight kernel instances and five copies against
the prior fixture. Reject duplicate IDs, missing instances, a foreign
device or a boundary crossing before using this mode on a model.
[The device trace reader](../tools/sycl/compat_device_trace.py) uses the
fixture's drained RAW gates and the in-order produce, consume and readback
sequence. All six host controls pass at `acb33706d` with the pinned Python
and `-B -m unittest -v tools.test_compat_device_trace`. They cover the exact
inventory, barriers and the rejection of duplicate instances, crossed gates,
reordered kernels, host calls and foreign devices. The fresh device fixture
and its collector overhead remain pending a serialized slot.
[The fixture recovery controller](../tools/sycl/recover_compat_profile.py)
reconstructs the original project and dependency inventories and checks the
original build-environment digest from the retained recipe. It selects the
same four translation units and isolates the historical checkout and output.
It records a fresh compiler/link census and executable identity before any
device run. The prior model binaries are unnecessary for this fixture rebuild.
[The device-only controller](../tools/sycl/profile_compat_device.py) reuses
the existing active-from-exec ownership and validation checks. It commits
the rebuilt fixture, collector, runtime and controller inputs before launch.
The five drained gates and closed native receipt are required before the
reader checks the device timeline. At `950f32237`, all 13 serialized host
controls pass, including the environment check that host, call and kernel
logging are absent, the six device reader cases and four compile-census
selection cases. The restored source matches the original 755-file manifest.
The new plan also pins three vendored configure inputs.

The isolated recovery builds the same `5046a535…` fixture as the original,
with 711 compiler inputs, 24 external link inputs and zero uncovered inputs.
The first device-plan preparation refuses the later `generation_engine.py`
revision before creating a plan or launching a GPU process. The source review
from `7b8f50629` through `484d16291` finds host request-mode, accounting and
warm-up/length validation changes. The audit recovers the collector's 31
source inputs and proves all 460 compiler inputs, three generated native
files, build command and both collector/launcher files still match. Keep the
first refusal and admit only the reviewed new host hash. When qualifying the
rebuilt fixture, recover its closed-build Python inputs from Git and check
the actual compiler and linker inputs. The fresh device plan pins its own
current host inputs separately. At `0a4b6bca8`, all 13 startup, lifecycle and
device-reader host controls pass, and the device-only plan prepares without
loading the GPU.

The committed device plan at `1e3c188d8` passes on the rebuilt fixture.
All five drained RAW gates close normally. The active-from-exec trace
contains 13 unique instances: eight kernels and five copies in the expected
order, with three inner replays and one final replay. The trace has zero host
calls. Numerical and guard checks pass, the process and collector session
close, the boot is unchanged, and no fresh Xe fault appears. Keep this as a
device-only capability result. Before attributing model time, bracket one
bounded decode capture with clean runs and match the request, result, actual
dispatch and verifier work. The old host/call model overhead failure remains
in force for that configuration.

[The device-only model bracket](../bench/dflash2_decode_device_observer.py)
uses the retained dual-image executable in its existing JIT setting. The
three independent processes each run four ordinary warmups and the exact
96,204-input thinking-on code request. Only the middle process loads the
collector. The controller checks source, executable, runtime and actual
route, then compares output, reasoning, draft work and expert counts. Check
both observed/clean decode time ratios within a factor of 1.10 before using
the guarded client decode interval. Retain the prompt and TTFT ratios for
context. A failed overhead gate leaves the original fixture capability
unchanged and prevents model attribution from the new trace.
At controller source `157bf1bcd`, the 15 lifecycle, startup and reader tests
pass. Three separate decision checks cover matched work, excess decode
overhead and changed output. The generated 96K plan binds native source
`8daac5da9` and executable SHA-256 `f77b3b66…`. Its benchmark and server
frontend probes also pass before launch.

[The offline window reducer](../bench/sycl/dflash2_device_window.py) requires
the original committed comparison to admit attribution and rechecks the
saved trace's size and digest. It keeps observed kernel and copy interval
unions, their overlap, and the largest named kernel services. Commands
crossing the guarded client window contribute clipped time and separately
reported full requested payload. Foreign device lanes, duplicate instances
and host callbacks fail reduction. The reducer and its host controls are
independent of the running capture's pinned inputs.

The first clean request finishes at `6ba10f168` with 96,204 inputs,
3,195 outputs, 2,173 of 2,248 accepted drafts and 16.039 tok/s. The device-only
process at `f3153bf8a` reaches the declared 805,306,368-byte file limit
and exits by `SIGXFSZ` after 365 streamed tokens. All owners close and no
new Xe fault appears. Preserve the failed comparison. The third process
does not run and no overhead ratio or model attribution is eligible.
All four offline reducer host tests pass on `284d736c5` after that closure.
The truncated `1/trace/strata.834039.json` has SHA-256
`7daa483093365a7eed70d205f550726753c179d32ef0a01306b76848a9b56257`.
The compact receipt, exact file extent and native exit evidence preserve
the failure. The unfinished timeline was removed under the measurement lock
after checking owner closure, signal, file extent and digest.
The next collector experiment needs a smaller capture. Qualify a name-filtered
device mode on a guarded graph fixture before using it to estimate the selected
kernel service on the model. A filtered mode cannot reconstruct total GPU
coverage or copy traffic for the request.
[Pinned Level Zero kernel-name filter](https://github.com/intel/pti-gpu/blob/4b6d74294cdc72766c00a9211fe2e4261ee94244/tools/unitrace/src/levelzero/ze_collector.h#L5975-L6000).
[Callback selection in the pinned collector](https://github.com/intel/pti-gpu/blob/4b6d74294cdc72766c00a9211fe2e4261ee94244/tools/unitrace/src/tracer.h#L101-L134) ·
[Device record fields](https://github.com/intel/pti-gpu/blob/4b6d74294cdc72766c00a9211fe2e4261ee94244/tools/unitrace/src/chromelogger.h#L2118-L2137).

The [filtered fixture result](https://github.com/yqYo1/Strata/commit/a0d3d9610)
uses the same executable as the unfiltered control. The collector starts
before graph capture with `UNITRACE_IncludeKernels=StrataCompatWindowProduce`.
Eight host controls pass. The 4,582-byte device trace contains exactly four
produce intervals and five copies across the five drained gates. There are
zero host API events. Numerical and guard checks pass, the provider and boot
match, and all owners close with no fresh Xe fault.

The first [short-model pilot](../bench/dflash2_decode_filtered_pilot.py)
closed its reference normally, but its controller required a route log the
launch had not enabled. The failed receipt stays at `b1c4a5dcb`. V2 enables
the same route logging in both processes. Both consume 82 inputs, generate
the same 32 tokens, accept 23 of 23 drafts, and exercise the width-four
verifier. Both exit normally with no fresh Xe fault.

The filtered model trace is 21,243,697 bytes. Between the first native
token and DONE it records 648 recurrence, 108 QSA block-score and 432
intervals with the `QsaAttnPools` type in their name. The latter include KV
resolution and attention. The three clipped service sums are 22.889, 9.621 and
24.339 ms at this short shape. The same window still records 9,287 copy and
864 fill events. A compact re-encoding of the events gives 1,683,519 bytes
for copy and fill versus 545,266 for selected kernels. Size the retained
copy/fill output before the 96K bracket and qualify the observer cost on
matched requests. The short request supplies capture sizing and kernel
identification. Its compact result remains available after the sizing review.

The bounded 96K bracket reconstructs the original 96,204-input `bench.sh`
body from its calibration and checks its digest before rendering. Three fresh
native processes run the same 128-output cap without standard warmups. They
match the emitted IDs, 72 of 87 accepted drafts and 53,458 CPU expert entries.
All exit normally, with no fresh Xe fault. The 42,425,197-byte filtered trace
fits the budget. Observed/clean native decode ratios are 1.07260 and 1.06392.
The corresponding first-output-through-DONE RAW ratios are 1.10129 and
1.10028. Both exceed the frozen 1.10 bound. Preserve the failed attribution
decision and use the names and timings below only as diagnostic observations.

Within the observed window, the 672 calls to the scalar resolver's
`single_task` sum to 855.880 ms. The 672 resolver copy kernels sum to
80.529 ms. The two actual K8V8 attention kernels sum to 76.717 ms.
The `QsaAttnPools` type filter catches all four kernels. The 672
QSA block-score calls sum to 93.737 ms and the 4,032 recurrent calls to
130.558 ms. The resolver uses one work-item to walk selected cell IDs,
mark resident slots and place misses before its separate copy kernel.
This observation and the independent cooperative resolver component and
96K comparisons support prioritizing the serial planner. Bus utilization,
memory service and critical-path share still require separate evidence.

The first compact-miss component should compare with both the scalar
baseline and the existing decode-owned cooperative planner. For valid
tiles, count consecutive block runs in parallel and compact only the runs
that might change the map, in original query and cell order. Keep the
ordered scan for invalid IDs and preserve duplicate handling across tile
boundaries. This addresses the mixed-residency case that defeated the earlier
all-resident tile variant. Keep the current copy launch and CLOCK replacement
fixed. Use the same exact map, counters, payload and guard oracle for width
four and the final physical cell. Include 0, 16, 64 and 384 misses plus mixed
runs around tile boundaries. A clean component win must include mixed misses
before a model comparison with prefill and decode independently checked.

The compact planner at `fdfaf0628` adds one decode-owned component entry.
It leaves the serving selector on the existing implementation. Its valid
tiles compact candidate misses and skip the leader scan on all-hit tiles.
A group barrier orders table reads before miss publication and hit marks
before eviction. Invalid tiles and tiles beginning after invalid IDs use
the original ordered scan. The CLOCK hand and copy dispatch are unchanged.

The first fixture used a 17-slot shape with the existing graph generator's
513-cell row. The unguarded host fixture copy overflowed the selection
vector and the child exited by SIGABRT (`156d0ab28`). The next fixture
enlarged its allocation and rejected oversized input rows before copying.
It produced all 20 exact replay records, but the controller expected only
the final marker and terminated that child (`1a7cca677`). Both native PIDs
were confirmed gone, and neither receipt records a fresh Xe fault. The final
trial reuses the exact resized build and checks each replay record. All 20
small Arc graph replays and the five large map/extent cases through cell
262143 pass, including rollover and invalid inputs. The four interleaved
miss cases each pass two exact replays. Maps, counters, K/V payloads and
guards agree with the oracle.

All nine timed processes close normally with quiet validation and no new
Xe fault. Each uses width four, 2,051 cells per query, the same K8V8
layout and the same 5,120-slot residency. Timing includes graph launch and
completion. Every compact arm beats both controls at every density in all
three counterbalanced triples.

| Missing pages | Scalar median (ms) | Cooperative median (ms) | Compact median (ms) | Compact / cooperative paired geometric ratio |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 1.867117 | 0.693983 | 0.095120 | 0.136954 |
| 16 | 3.354212 | 2.249863 | 1.655382 | 0.735691 |
| 64 | 3.425175 | 2.315801 | 1.730375 | 0.746910 |
| 384 | 4.059515 | 2.982224 | 2.394745 | 0.803210 |

[Closed component comparison](https://github.com/yqYo1/Strata/commit/ec02b08706cc8cd34d7dd199fd92e18dc6368e03).
Advance to opt-in model dispatch at width four only, using the existing
DFlash2 decode, streamed K8V8 and shape predicates. Keep the same prefill
and other verifier widths in both arms. Verify actual graph dispatch,
output and cache state first, then use matched thinking-enabled 96K code
and prose requests. Preserve independent prefill/TTFT measurements and
repeat the physical-context and RESTORE cases before selecting a default.
Measure model throughput and physical bus traffic separately. Retain the
compact fixture through model dispatch qualification.

The short serving check at `df21a7211` observes seven width-four decode
windows in both arms with matching 32 outputs and 23 of 23 drafts accepted.
Only the compact arm's width-four decode captures select the new resolver.
Both processes close normally with quiet validation and no fresh Xe faults.

The first sustained control at `92c692b35` generates all 3,195 tokens and
executes 645 width-four windows. The controller rejects the completed run
because its whole-log lookup finds two additional width-four captures in
the warmups. The V1 comparison remains failed. The
[V2 controller](../bench/dflash2_decode_kv_compact_speed.py) checks every
capture and binds the timed graph to the sustained request's own footer
and replay count. Offline replay of the original log passes and rejects
missing or duplicate in-request captures, missing or duplicate replay
counts, and zero width-four replays. V2 retains the exact native executable,
short admission, workload, order and speed-preservation criteria. It starts
with four fresh processes under a new plan.

The [four-process comparison](https://github.com/yqYo1/Strata/commit/a9a8174af09bced999484c4103661515a6e7cf54)
closes with matched prefill and decode work. All four read 96,204 fresh
tokens, generate the same 3,195 tokens including thinking, accept 2,173 of
2,248 drafts, and replay 645 width-four windows. The compact planner runs
in all 12 QSA layers of those windows. All processes exit normally with
quiet validation and no fresh Xe faults. Final checks match all 15 assets.

| Pair and arm | Prefill (tok/s) | Prefill (s) | Client TTFT (s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| 1 scalar | 939.88 | 102.3579 | 102.550 | 16.0107 |
| 1 compact | 918.03 | 104.7940 | 104.977 | 16.6943 |
| 2 compact | 939.55 | 102.3934 | 102.580 | 17.1103 |
| 2 scalar | 939.65 | 102.3826 | 102.566 | 16.0168 |

Paired geometric decode throughput improves 5.54%. Paired median prefill
time and TTFT rise 1.195% and 1.190%. Almost all of that increase comes
from the first compact process. The frozen preservation rule fails.
Keep the scalar default and leave wider qualification pending. This
comparison establishes the decode gain at 96K with matched work. It
leaves the cause of the first pair's prefill delta unresolved. Use the
four existing request records to isolate first-use variation and prior
warmup effects before choosing a phase-separation comparison.

Both V2 arms replay seven width-four windows in the chat warmup and one
in the prompt warmup. Their KV planner therefore differs before the long
request even though the warmup outputs and draft counts match. The
[phase diagnostic](../bench/dflash2_decode_kv_compact_phase.py) uses the
same serving executable, one thinking-enabled 82-token warmup capped at
one output, then the original 96,204-token code body capped at 128
outputs. Require zero width-four warmup replays, the same fully resident
BF16 prefill, and matched outputs and expert work in both orders. The
controller reports the native input-to-first-token interval separately
from prefill and decode. Adoption still requires the standard serving
comparison, its client TTFT gate, and the wider correctness cases.

The [closed phase diagnostic](https://github.com/yqYo1/Strata/commit/c88c4748579318d02dd02605bd43c29406c1dbf2)
observes zero width-four warmup replays and 21 width-four long-request
replays in every process. All four match output IDs, expert work and
72 of 87 accepted drafts, with normal exits and no fresh Xe faults.

| Pair and arm | Native prefill (s) | Native first token (s) | 128-token decode (s) |
| --- | ---: | ---: | ---: |
| 1 scalar | 104.2699 | 104.4043 | 10.3063 |
| 1 compact | 104.2068 | 104.3847 | 10.2130 |
| 2 compact | 104.9534 | 105.0926 | 10.0611 |
| 2 scalar | 105.3022 | 105.4442 | 10.4776 |

Both pairs show lower prefill and native first-token times with the
compact planner. Their paired median reductions are 0.196% and 0.176%,
and the paired geometric decode throughput gain is 2.51%. The 2.4%
prefill difference from the first standard pair did not recur in this
diagnostic. The different warmup history and bounded native-only client
prevent attributing that difference to warmup alone. Keep the earlier
standard comparison failed. The next serving comparison needs identical
prior decode work in the two arms, the standard 96K request with sustained
thinking output and client TTFT, and matched prefill and decode routes.

The prospective `STRATA_SYCL_DECODE_KV_COMPACT=long` policy selects the
compact width-four decode planner starting at absolute position 20,480,
the resident-cell capacity of the measured K8V8 layout. The per-layer
geometry guard still applies. Short requests use scalar. A change of
planner reuses the existing graph slot only after the pending commit and
both stream owners drain, then retires that slot before recording the
replacement. Prompt graphs and the shared session storage retain their
owners. The `0` default and the original `1` experiment keep their behavior.

The [build controller](../bench/dflash2_decode_kv_compact_long_build.py)
requires the previous phase result and checks the five native source
changes against the previous manifest. Keep the validated dual-image
fallback. Rebuild the entire candidate after the verifier layout change.
The previous compact executable served the closed phase comparison.
Retirement recovered all 1,367 source files and checked the original
recipe, 1,484 compiler inputs, 30 link inputs, 142 objects and all 13
executables. All 12 fallback executables retain their hashes. The
previous compact build receipt remains a provenance input for the
successor.

The [next comparison](../bench/dflash2_decode_kv_compact_long_trial.py)
first checks same-build host policy and native short, long, short
requests. Require matching outputs and expert work and actual graph
retirement in both directions. For the sustained screen, use three
counterbalanced pairs of fresh official `bench.sh` processes and keep
all four warmups in both arms. The actual compact replay count must be
zero in every warmup and match the width-four count for the long request.
Check the matched prefill work, decode gains and median paired PP/TTFT
preservation before proceeding to wider model qualification.

The [same-build admission](https://github.com/yqYo1/Strata/commit/c35320c07)
passes host policy and both native processes. The three actual inputs
are 82, 96,204 and 82 tokens. All 192 output IDs, draft totals and expert
work match. Width-four replay counts are 7, 21 and 7 in both arms.
The long-context arm uses compact for 0, 21 and 0 replays and records
one checked compact-to-scalar graph replacement on the final request.
Both native owners close normally with quiet validation and no fresh
Xe faults.

The [six-process comparison](https://github.com/yqYo1/Strata/commit/ec73f43afc7176391e5b8c3c9260b4041e0d08a9)
uses that same executable. All four warmups use scalar planning in each
process. The timed request reads 96,204 fresh tokens, emits the same 3,195
tokens with thinking enabled, and accepts 2,173 of 2,248 drafts in every
process. It replays 645 width-four windows. All six processes exit normally
with no fresh Xe faults, and the final checks match all 15 assets.

| Median of three independent processes | Prefill (tok/s) | Client TTFT (s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Scalar | 938.87 | 102.663 | 16.01 |
| Long-context compact | 939.29 | 102.608 | 17.26 |

Decode improves in all three pairs, with a paired geometric throughput
gain of 7.84%. The median paired prefill time and TTFT changes are −0.049%
and −0.054%. The frozen speed gates pass. Keep the current compact image
for agent and weak-draft qualification and the validated dual-image
fallback for rollback. Keep compact opt-in.

The [same-build context comparison](https://github.com/yqYo1/Strata/commit/4f4abfa16)
closes all three processes. Each consumes all 262,144 physical slots with
zero output and checked retirement. Both parked cases verify the same
RAM snapshot, restore 253,918 tokens, and read three new tokens. Their 16
output tokens, active state, expert work and two width-four windows match.
The long arm runs both of those windows through the compact resolver.
Each arm returns to scalar for the 82-token reset. All owners close
normally with no new Xe faults, and the final 15 asset hashes match.
The [standard agent comparison](https://github.com/yqYo1/Strata/commit/56fa37bf660a0c17e2d6fcfd1e0385a4557c91fe)
closes three same-build pairs. All six processes match output, reasoning,
live reuse and expert work. The follow-up phase gate passes with paired
prefill time, client TTFT and decode throughput ratios of 0.99149, 0.98944
and 1.02521. Pair three has a 1.00709 TTFT ratio. The largest agent prompt
is 14,391 tokens, so the six turns use scalar KV in both arms. The separate
32,089-fresh prompt exercises all six compact width-four windows in each new
arm. That extent is below the 32,768-token long-prefill gate. Every owner
closes cleanly, with matching final model assets and no new Xe faults.
The standard agent suite passes short-context preservation. Keep compact
opt-in while qualifying sustained low-acceptance generation and compact
replay during live reuse on a long agent session.

The [untruncated-draft screen](https://github.com/yqYo1/Strata/commit/65df2ade2ae82e44ee190cb8e6fd5b4dbcf63351)
uses the original sampled 96,274-token prose body, the four standard warmups
and confidence zero. It emits 8,839 tokens with thinking and an answer at
8.679 tok/s. Prefill is 936.8 tok/s and client TTFT is 102.958 seconds.
It accepts 3,566 of 15,816 offered drafts (22.55%) and qualifies the
single-process low-acceptance screen. All 5,272 width-four windows in the
long request use compact resolution. The process closes cleanly with
matching assets and no new Xe fault. At the measured 1.675–1.676 outputs
per verifier window, 70 tok/s gives about 24 ms per window for the entire
decode path. The measured interval is about 193 ms per window. Set confidence
to zero in both arms of the next matched low-acceptance comparison. Keep
the production confidence and adoption decision separate. Use a request with
observed width-two windows for the width-two model comparison.

The width-two compact KV component comparison closes at `74dc41a9d`.
The exact two-query payload map and guards pass, including rollover and the
physical 262,144-cell tail. Each of three independent scalar/cooperative/compact
triples wins against both controls at 0, 16, 64 and 384 misses. Compared with
cooperative planning, compact takes 0.070 versus 0.369 ms on all hits, and
reduces the geometric mean interval by 10.4–14.4% on mixed misses. The
[performance CSV](../bench/performance-records.csv) indexes the four cells.
The fixture, recipe and individual samples recover from the original commits.
The width-two model build reads the committed component result. Retire the
closed component build and process captures under `decode-kv-compact-width2-v1`,
retaining its root `record.json`. The deletion set is 99 files and 3,559,726
bytes, with inventory SHA-256
`e66ac0915986dee7258a9db2dee73b149d7c9e106f35273c8ccace701df55faf`
over sorted relative paths, sizes and file hashes. The audit matches the
Git source, four original commands, 672 compiler inputs, 25 link inputs and
the exact fixture at `6ee073717` before removal.

The archived 33,287-input prose request at `b28a9372b` executed 1,987 width-two
windows out of 6,485. Compare adding long-context width two to the opt-in
width-four policy above 20,480 cells. Use one coherent build and preserve
the same prefill, placement, confidence and width-four route in both arms.
Confirm actual width-two replay and matched work on the bounded recovered
prompt before running the repeated thinking-enabled `bench.sh` workload.
The component comparison establishes eligibility for this model test.

The archived prose request generated 11,783 tokens in 1,151.62 seconds of
decode. Applying the observed scalar-to-compact interval difference at each
miss count to 1,987 windows and 12 QSA layers gives 18.39–21.14 seconds of
unoverlapped savings if every call has that fixture geometry and exposes the
whole interval. This is 1.60–1.84% of the archived decode time. The same output
count at 70 tok/s allows 168.33 seconds in total. Measure the improvement on
the whole request, including graph dispatch and dependencies, before choosing
another KV-only candidate. CPU expert work and the GPU critical path remain
the priorities for reducing the larger gap.

The checked V3 width-four control at `6afec1f03` closes the same 33,287-input
request with 11,783 outputs, 4,668,262 CPU jobs and 5,982,938 CPU rows. Its
decode takes 943.20 s, leaving 774.87 s to remove to reach 70 tok/s at that
output count. Use the archived route's 9.529 TB of logical packed weight
visits as a sensitivity estimate. Even if all 168.33 target seconds were
available to expert reads, the 33.72 and 42.27 GB/s read calibrations would
supply 5.676 and 7.115 TB. This would require avoiding or serving elsewhere
40.4% and 25.3% of the logical visits respectively. The current control
matches the archived aggregate counts, and the per-layer traffic and
physical DRAM bytes of the current request remain unmeasured. Use the budget
to prioritize changes to packed expert work and verifier scheduling.

The first matched width-two candidate at `3cfa0cac6` uses 1,987 compact
width-two replays with the same output, reasoning and expert work. Decode
improves from 12.493 to 12.846 tok/s in that pair. Prefill time and client
TTFT increase 0.80% and 0.77%. The second candidate process, index 2, stops
advancing at 11,648 outputs. Across 43 seconds of that stall, the same Xe
client's CCS busy counter advances by 826,265,409 ticks against 826,265,699
total ticks. This shows near-continuous engine occupancy and provides no
kernel-completion or forward-progress evidence. The native log confirms
the compact width-two capture; the stalled layer and kernel are unknown.

After 150 seconds of repeated output count in the log, Main interrupted
the exact measurement supervisor. Its owner reaped the benchmark and
recorded an empty session without survivors. At 10:49:45 JST on December 5,
the kernel logged a CCS engine reset at `0000:05:00.0`, in the same second
as the owner's recorded close. A later journal check found this reset while
the controller's fault list is empty. Preserve the original failed receipt
at `1d2be6d04`, including its incomplete ownership/postcondition gate,
alongside the physical closure and journal evidence. The PCI function is
still bound to `xe` on the same boot. Driver binding alone does not qualify
a GPU workload.
Hold this width-two route and this cohort. Before another model run on the
candidate, inspect compact planner/copy ordering and graph retirement and
establish the last completed segment with a separate bounded diagnostic
plan. The temporal association does not locate a fault in the planner.

All three long processes reported 93.7 MiB free at the initial width-two
capture. That observation cannot resolve the late stall. The stalled process
had a 480-second native watchdog and was stopped sooner, so its native
stall report did not run. For separate bounded diagnostics, choose the
pre-exec watchdog from the measured cold or already warmed startup scope
and let it emit the verifier's position, width and stage. Keep failure logs
and clean timing separate. Audit same-queue planner/copy ordering and the
uniform reduction/scan branches before a small candidate check.
[SYCL in-order queues](https://github.khronos.org/SYCL_Reference/iface/queue.html#sycl-property-queue-in-order) ·
[SYCL group participation](https://github.khronos.org/SYCL_Reference/iface/group-functions.html)

The original width-two history is reachable from pushed `feature/sycl`
at `5bce39b13`; its implementation stays quarantined. The exact build at
`3b618de22` and recipe at `7cd0d72eb` recover all 1,372 source and
controller files, 1,484 compiler inputs, 30 external link inputs, 142
objects and 13 final executables. The failed run has exited. The listed
paths and two empty directories were removed from
`dflash2-decode-kv-compact-width2-native-v1` under the measurement lock.
All 36 final executables across the primary, dual-image and width-four
generations still match their receipts. The remaining build
and ownership receipts and the single original interrupted-run capture
support the graph-lifetime audit. Review them when the small diagnostic
has a committed plan. No current test needs the old executables.

| Path | Files and links | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `build` | 198 | 207,676,450 | `731dc811f44c3c77e2e8d7b98392906538c2ff8052b752f634f50afb22656763` |
| `source` | 1,372 | 19,394,143 | `6f0352c767ffe289e0f0dc09bdd2bc578c5a384e8e6068633081173c0ebbe4b6` |
| `owned` | 4 | 2,729,781 | `1ce1744c5e6bc14f11a3c37af647315cd981f4cbee4297e064833fa930cecf98` |

The closed [lossless size screen](https://github.com/yqYo1/Strata/blob/127b9d1faa8a781401e976fc26a527fa88af1bfc/bench/dflash2_packed_expert_compression.py)
sampled expert IDs 64, 192, 320 and 448 from all 48 layers of the matched
IQ3_S pack. The shapes, quantization types, offsets and blob sizes match the
retained model. The 576 projections contain 392,908,800 bytes with SHA-256
`abc0cd60fb5d04cfe6f8dc5b74ac9a987d6703f5ea0331574a9cf7677faf5e55`.
All 257,568 LZ4 and Zstd round trips and the inverse transpose checks pass.
Independent restarts are capped at 8, 32 and 128 KiB, including the four-byte
restart flag/length and eight-byte projection index. The pinned libraries
report LZ4 1.9.4 and Zstd 1.5.5 at level 1. [LZ4 API](https://github.com/lz4/lz4/blob/v1.9.4/lib/lz4.h),
[Zstd API](https://github.com/facebook/zstd/blob/v1.5.5/lib/zstd.h).

The best whole-sample configuration is Zstd on original packed bytes at
128 KiB, with 388,680,826 stored bytes, a 1.076% reduction. The best LZ4
configuration adds 13,826 bytes. Q2_0 Down saves 8.342% with Zstd and
transpose, covering 16,588,800 sample bytes. IQ4_NL Down saves 1.950% and
IQ4_XS Gate/Up saves 0.986%. The other three Gate/Up classes gain no space
after indexing. Choosing the best mode or keeping the bytes raw independently
per class saves 1.083% on this sample. That magnitude puts these generic
codecs behind changes that remove expert work or overlap it with verification.
The result measures sampled storage size. Route-weighted traffic, runtime
decompression and speed remain unmeasured.

Retire the standalone probe (9,524 source bytes, recoverable at `127b9d1fa`)
and its two closed local outputs under `dflash2-packed-expert-compression-v1`.
`result.json` is 17,866 bytes with SHA-256
`5b3c321e91574d0a398e53cfe5395b2fc931b590a8f9707327cc2c7d3083d67a`.
`stderr` is empty. The figures above preserve the decision and there is no
runtime consumer of the raw output.

The controllers consume committed outcomes and sealed root receipts.
The per-process captures of these four closed campaigns have no remaining
consumer. The long live-reuse controller uses the original standard
agent result at `56fa37bf6`. The inventories hash sorted paths, types,
sizes and digests or link targets. Keep each root `record.json`,
the compact executable and the validated dual-image fallback.

| State root and selected children | Files and links | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-kv-compact-long-admission-v1/{host,scalar,compact}` | 122 | 25,670,939 | `a75d762bf7ad920566473af09b4b2713d08d8e3228bef2cb267cdbe31c66bf5a` |
| `dflash2-decode-kv-compact-long-speed-v1/{0,1,2,3,4,5,host}` | 439 | 91,207,229 | `3950768c0df8a20e9f434ce199a6ce1bb95f8cf0bf355519c11c8fd3465e2350` |
| `dflash2-decode-kv-compact-long-context-v1/{fresh-compact,parked-scalar,parked-compact}` | 178 | 39,324,337 | `edb106d737bd31c4f98890f4ae5c8e6738346042dce048bb6258204f57289f5b` |
| `dflash2-decode-kv-compact-long-agent-v1/{0,1,2,3,4,5,host}` | 439 | 91,727,784 | `8f327db92ff823911fbd593c461afb9ab51730e5b9f9e79f3848f040068d72a7` |

The raw admission, timing and phase directories below are retired.
Their local compact receipts match the original commits on pushed
`feature/sycl`. The V2 reference consumes the short receipt and
executable identities. The corrected reader already replayed the V1
failure. The V2 logs supplied the phase diagnosis and a pinned excerpt
for its independent review. The phase receipt keeps the individual
clocks, work counters and route checks. The hashes cover sorted child
and relative paths, file kinds, sizes, and digests or link targets.
The coherent successor and validated fallback serve the next comparison.

The failed V1 serving build at `7722c6460` produced six host fixtures.
The retirement check recovered all 1,367 source files, matched the
configured recipe and compiler, and checked 750 actual dependencies
across those fixtures. Their build commands match the retained build
after rebasing the paths, and Ninja confirms their recorded outputs.
The V1 serving executable was never linked. Fourteen retained
executables match before and after retirement. Keep the failure receipt.

| State root and selected children | Files and links | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-kv-compact-speed-v1/{0,1,2,3,host}` | 82 | 15,175,226 | `8a5d4ad7a6bdf4a35392823589f5b311c1d888ec642b8a49220fe8c8fe0edc18` |
| `dflash2-decode-kv-compact-admission-v1/{host,scalar,compact}` | 96 | 23,355,983 | `a8732e431e6a6c6d44d837c2ebf63a824f42a9503e635bba417f41f87c632dfa` |
| `dflash2-decode-kv-compact-native-v1/{build,cache,owned,source,tmp}` | 1,476 | 33,819,647 | `3eaeaba9d8f56cc62b57b6f6a44f2080bbcc2db2c642970113fda58fd1d2ac84` |
| `dflash2-decode-kv-compact-speed-v2/{0,1,2,3,host}` | 294 | 60,811,145 | `d41e4fcff0cb07851a2881fe6e2409920fa9d96e23e486980daf58aed3128b2a` |
| `dflash2-decode-kv-compact-phase-v1/{0,1,2,3}` | 238 | 51,304,116 | `a4f0c17062ee8535ee867e7a865fa74e0c6119d7b5701644b857ff0996622db2` |
| `dflash2-decode-kv-compact-native-v2/{build,cache,owned,source,tmp}` | 1,569 | 229,681,160 | `6d1141115f0e4ba093622e800a827996b51eb0354dc7b35774a67030374db601` |

The two filtered traces supplied the kernel identities, sizes and guarded
intervals now available in `54264fd41` and `f599982d7`. The sole V1 compact
build consumer was the failed smoke at `156d0ab28`; the compiled inputs,
recipe and executable were matched to the original committed source and
build receipts. Retained both compact failure receipts and verified the V2
executable hash after retiring these 22 files and 65,120,169 bytes. The
directory digest hashes sorted state-relative paths, sizes and file SHA-256
values.

| Scope under the tuning state root | Files | Bytes | SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-filtered-pilot-v2/filtered/trace/strata.1077262.json` | 1 | 21,243,697 | `c279532d7b55ba583af3b18bf00f07ca1f2e41099324d431c2d19e2ffcf3ef99` |
| `dflash2-decode-filtered-96k-v1/filtered/trace/strata.1108140.json` | 1 | 42,425,197 | `9d40ef4ce820f2a59b9cdfec80a51696451993cce6f7d7b90839c8e03884a8b6` |
| `decode-kv-compact-misses-v1/fixture-build` | 20 | 1,451,275 | `d91550eccde49adc5a45dc287dc1d18625251556eb8cf8383af11b6ae9a0ea99` |

Retired the closed V1 raw case directories below. The audit matches their
local receipts to the committed outcomes, verifies each exit and confirms
that the V2 baseline consumes only the compact speed evidence and the
retained executable. Keep both original root receipts. The inventory hashes
cover sorted relative file names, sizes and SHA-256 values.

| Scope under tuning state | Files | Bytes | Inventory SHA-256 | Retained `record.json` SHA-256 |
| --- | ---: | ---: | --- | --- |
| `dflash2-decode-placement-budget-speed-v1/{0,1,2,3,4,5,host}` | 436 | 90,752,464 | `9b779fd1554bb70af870901f5ed89feca78b611051a2ae1c041c6a4e6879cc56` | `3037799e7868aa8f8c98e3ecc24812eb47058d1d9fd5b5f6cc7a8a5d60104dbb` |
| `dflash2-decode-placement-window-clocks-v1/{0,1,2,3,host}` | 82 | 15,084,587 | `f0451698b839303a17063ae84f2264c74b0085ef32dfa135d0dd865ac2c54977` | `d7788439456f4f95831b8432ba768bc04427a77f3f3ae774e891e9b8d82d04fb` |

After verifying both trace hashes and the terminal result against
`d82a92370`, retired the capture's `0`, `1` and `host` directories. The
287-entry inventory totals 91,699,876 regular bytes and hashes to
`be975e2957203ebc51c24cf35eee39232856a76cba04a9ec5cbb916b866bf350`.
The capture's original `record.json` remains byte-identical.

The placement build and raw timing outputs have no remaining measurement
consumer. The recovery check matched all 1,338 original source files and
the build recipe, 1,478 compiler inputs, 30 link inputs, 136 objects and
10 executables. All six terminal timing receipts match the committed
result. Retire the following owned descendants, keeping each original
`record.json` for provenance and the subsequent KV fixture's closure check.
Inventory hashes cover sorted paths relative to each root, byte counts and
file hashes. The primary and independent expert-service builds remain
selected for their existing measurements.

| Scope under tuning state | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-phase-placement-native-v2/{build,cache,owned,ownership.json,source,tmp}` | 1,530 | 217,734,669 | `e2cef1e3c3d2a672dfd8d42fe80c5851502df008f17c8d67a4855796a61e32f2` |
| `dflash2-decode-phase-placement-speed-v1/{0,1,2,3,4,5,host}` | 436 | 90,912,271 | `c42b5c451d17c8a2289d4711511535112781453bf56684fcb3cd478dd73a053e` |

The closed comparison at `a57499a15` is reachable on `feature/sycl`.
The recovery audit matched 1,327 original source files, 520 committed
build-control inputs, the compiler and link inputs, 141 fresh objects and
13 executable identities. All six terminal process receipts match their
committed outcomes. Retired the descendants below and verified both
original `record.json` receipts and all 23 retained phase-reference
executable identities. The inventory hashes include sorted state-relative
paths, byte counts and file hashes. Removed the failed opt-in, its native
fixture additions and the closed model runners. Recover them from
`a57499a15`. The shared build-input reader remains in use by the smaller-KV
trial.

| Scope under tuning state | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-ranked-refill-build-v1` | 1,527 | 248,016,088 | `65c426b434623d3344bc2f531d7d8dca3b7c49ee94941030cae58219db5c336a` |
| `dflash2-decode-ranked-refill-speed-v1` | 436 | 90,756,554 | `693fdc4db0b6f43491f8a74c46207ea169db2c5aed808025d9c47bc078fdbb4a` |

In the first pair, each completed verification window commits one token
plus its accepted drafts. The last window can emit up to three fewer
tokens at spec4. The verifier window count is between emitted minus
accepted and that count plus three. Dividing the measured decode time and
output count by those bounds, the refill arm's average window takes
11.15–11.63% less time for code and 3.98–4.08% less for prose. Output per
window also falls 4.16–4.67% and 3.75–3.86%, respectively. The lower output
per window offsets most of the prose timing gain in this pair.

The first two closed blend processes also bound the benefit of draft yield
at the current decode time. Let `e` be emitted tokens and `a` and `d`
be accepted and offered drafts. In these completed spec4 requests, the
number of verifier windows is at most `e - a + 3`, allowing up to three
accepted positions after the last emitted token. Giving every existing
offer acceptance would therefore yield at most `e - a + 3 + d` tokens for
the recorded decode interval.

| Workload | All existing offers accepted at fixed time | Four emitted tokens per window at fixed time | Observed window time |
| --- | ---: | ---: | ---: |
| Code | 17.73–17.98 tok/s | 23.17–23.49 tok/s | 170.31–173.07 ms |
| Prose | 13.78–13.89 tok/s | 29.16–29.40 tok/s | 136.06–137.26 ms |

The second column of rates additionally assumes every existing window can
emit four tokens at unchanged cost. This gives a 57.14 ms whole-window
budget for 70 tok/s even with perfect yield at width four. Improving draft
yield can complement reducing verifier service time. A wider verifier or
changed acceptance affects its output trajectory, expert work, GPU work and
duration, so evaluate those changes in a matched model trial.

The identical 33,283-token prose request exposes a change in which drafts
are offered. The older six-process cache-loan comparison explicitly used
`--draft-conf 0`. The primary-engine screen uses `--draft-conf 0.6`, which
truncates each offer at the first draft where cumulative confidence fails
the threshold. The offer-acceptance denominator therefore changes with the
setting. Compare accepted drafts, offered capacity, yield and wall time
separately when selecting a weak-draft workload or tuning verifier width.

| 33,283-token prose request | Draft confidence | Accepted / offered | Offered share of width-four capacity | Outputs per verifier window |
| --- | ---: | ---: | ---: | ---: |
| Older 256-slot owned placement | 0 | 4,871 / 14,994 (32.49%) | 99.92–100% | 1.973–1.974 |
| Older 1,536-slot borrowed placement | 0 | 4,119 / 12,933 (31.85%) | 99.93–100% | 1.954–1.955 |
| Current primary-engine screen | 0.6 | 3,334 / 4,459 (74.77%) | 30.48–30.50% | 1.683–1.684 |

For `e` emitted, `a` accepted and `d` offered, bound the verifier windows
between `max(e - a, 1 + ceil(d / 3))` and `e - a + 4`. The upper bound allows
up to four unreported final positions. Divide `d` by `3 * (windows - 1)` to
exclude the first window, which offers no drafts. A same-executable bracket
must isolate the threshold from prefill, expert placement and engine changes.
If the candidate clocks indicate low effective yield, compare the existing
0.6 threshold against uncapped offers and charge the extra verifier work.
Classify every arm under its actual settings.
[Earlier confidence-off results](https://github.com/yqYo1/Strata/commit/f6e5e5a08b6a3bea10db8c8a6e9990f217eb762c) ·
[Primary-engine screen](https://github.com/yqYo1/Strata/commit/d808419b4).

On the exact 33K request bodies for the confidence comparison, the earlier
primary-engine `0.6` samples give the following window bounds. Divide the
native decode time by the window-count bounds above. Holding that time per
window fixed, grant four outputs in every window to price improved yield.

| Workload | Prior ms/window | Prior outputs/window | TG with four outputs at prior cost | ms/window required for 70 TG at prior yield |
| --- | ---: | ---: | ---: | ---: |
| Code | 211.39–212.33 | 3.315–3.330 | 18.84–18.92 | 47.36–47.57 |
| Prose | 150.95–151.07 | 1.683–1.684 | 26.48–26.50 | 24.04–24.06 |

Use actual outputs per window alongside offered-draft acceptance. At the
historical cost, wider offers alone have more headroom on prose than code.
Recompute both the yield and the cost on each arm of the retained JIT
comparison. Even four outputs per window give only 57.14 ms of total budget
at 70 tok/s, so shorter verification is a separate requirement.

The first 233,600-input padded Q8 continuation process gives the same
budget at near-capacity context. Its two sustained requests at `bd717e5e0`
use width four, confidence 0.6 and no suffix drafting. Apply the verifier
window bounds above to the native counters and the summed native decode
clock. Both requests complete with a visible answer and no fresh Xe fault.

| Request | Window wall time (ms) | Outputs per window | Accept every existing offer at unchanged wall time (tok/s, upper bound) | Four outputs per window at unchanged wall time (tok/s, upper bound) | Window budget at observed yield for 70 tok/s (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Code | 213.49–214.48 | 3.286–3.301 | 15.70 | 18.74 | 46.94–47.16 |
| Prose | 155.99–156.10 | 1.758–1.759 | 12.64 | 25.64 | 25.11–25.13 |

Even with four outputs in every window, the full window must shorten by
at least 73.2% for code and 63.4% for prose to reach 70 tok/s. At 70 tok/s,
the observed 362.9 and 386.1 CPU expert misses per output would need at
least 38.37 and 40.82 GB/s if uploading a separate full expert for each
miss, using the 1,510,400-byte minimum packed size. The independent PCIe
copy reference is 6.29–6.49 GB/s. Compare reuse of GPU-resident Gate/Up
weights and local CPU service before testing per-miss uploads. These are
limits for the counted work and one process. Different placement, proposal
policy or verifier width changes the work and requires its own comparison.

The first matched-input compact process at `7d3e96480` passes route and
post-run checks. Both arms have the same native executable and DFlash2
handoff extent. Their output and expert counters differ. Applying the
same window bounds gives the following diagnostic ranges.

| Request | Padded → compact mean decode wall (ms/window) | Padded → compact outputs/window |
| --- | ---: | ---: |
| Code | 213.49–214.48 → 213.89–214.85 | 3.286–3.301 → 3.260–3.275 |
| Varied prose | 155.99–156.10 → 155.90–156.09 | 1.758–1.759 → 1.553–1.555 |

The prose rates of 11.268 and 9.959 tok/s coincide with similar mean
window costs and lower output yield in the compact process. Its CPU expert
misses per output rise from 386.09 to 406.01. This normalization is scoped
to one pair with different work. Retain both raw rates and the original
matched-work preservation gate.

The default `0.6` Arc threshold is documented in the launcher against an
A750 with IQ3_XXS, 298 expert slots and suffix drafting. The current B570
uses IQ3_S, 1,256 expert slots and no suffix drafting. After the active
speed campaign closes, the [confidence comparison](../bench/dflash2_confidence_speed.py)
tests `0.6` and `0.35` in two counterbalanced process pairs on the retained
JIT engine. Keep all ten experts and the original 33K code and prose
requests. Verify the actual command line, prefill geometry, output yield,
per-token decode speed and client completion before selecting either
threshold for further qualification. The host check resolves all four
launches and verifies that only the confidence value changes.

All four processes close normally with unchanged model assets and no fresh Xe
fault. Each pair uses the same executable, exact request bodies and checked
prefill dispatch. Code reads 33,213 fresh tokens and prose reads 33,283.

| Pair order | Workload | `0.6` → `0.35` TG (tok/s) | Client completion (s) | Output tokens |
| --- | --- | ---: | ---: | ---: |
| `0.6`, `0.35` | Code | 16.624 → 16.497 | 229.066 → 226.548 | 3,000 → 2,935 |
| `0.6`, `0.35` | Prose | 9.278 → 10.834 | 967.325 → 684.230 | 8,613 → 6,991 |
| `0.35`, `0.6` | Code | 16.850 → 16.475 | 226.579 → 226.838 | 3,000 → 2,935 |
| `0.35`, `0.6` | Prose | 11.842 → 10.896 | 732.101 → 680.583 | 8,208 → 6,991 |

Both workloads miss the requirement for faster TG in both pairs. Code loses
0.77% and 2.23%, and prose changes by +16.77% and −7.99%. Keep `0.6`.
In prose, `0.35` narrows the repeated window cost to 164.05–165.16 ms and
yields 1.788–1.789 outputs per window. The two `0.6` processes have matching
reasoning hashes, with different answer lengths and inferred window costs
of 182.17–182.31 and 142.09–142.21 ms. Client progress reaches 1,000 prose
tokens at about 126–127 s in both, and 6,000 at about 736 and 537 s.
These differences make the two stock prose rates separate observations.
TTFT across all arms is 48.692–48.817 s for code and 39.055–39.122 s for
prose. The comparison records all samples under `dflash2_confidence_speed_v1`.

The four confidence process receipts match their terminal outcomes at
`742ed244a`. The PLE observer reads the original committed `0.6` reference
and the retained dual-image executable. The CPU top-five candidate at
`ca77fa713` misses its speed gate, and its context and caller-clock stages
require that gate. No remaining planned run needs its binary. Recovery
matches the original build controller at `dae1a8da8`, 1,328 project files,
1,477 compiler inputs, 142 fresh objects and all 13 executables. The original
host artifact-cap refusal has a reaped child, an empty session and no survivors.
The serialized cleanup retires the listed artifacts. Both root receipts
and the executable hashes for the validated primary prefill and dual-image
JIT references match after removal. The PLE observer is the named temporary
third build; review retirement at clock bracket closure or a failed gate.

| Closure scope under tuning state | Files retired | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-confidence-speed-v1/{0,1,2,3,host}` | 292 | 60,451,659 | `c43adbac8996e1c92a852dbda5629094b787306f1a4ea2fc965895a2ab443e44` |
| `dflash2-decode-cpu-top5-native-v1/{build,cache,host,host_ownership.json,owned,ownership.json,source,tmp}` | 1,534 | 243,202,361 | `b618396cc67ce065a7dcdb4f4ae70eda989aa085c7db813d67b4cd38ca83d0d6` |

The inventory includes sorted relative paths, file lengths and digests,
directory entries and literal symlink targets.

During prose generation in the first retained-JIT `0.6` process on December
3, two passive reads of the same process's Linux accounting, 82 seconds
apart, found that `read_bytes` grew from 84,847,167,488 to 86,593,177,600.
Major faults stayed at 10, minor faults increased by one and `VmSwap`
was zero at both endpoints. The OS accounted about 21.3 MB/s of reads to
the process during that generating interval. The counter has process scope.
This sample leaves file attribution and elapsed wait unresolved.
During a separate 58.441 s prose interval at `0.35`, the process counter grew
by 1,661,075,456 bytes, with both fault counts unchanged and `VmSwap` zero.
That interval accounts for 649 additional output tokens. The samples cover
different response segments and establish process-accounted reads in both arms.

The reverse-order `0.35` process holds the 28,800,138,432-byte PLE shard open
with `O_DIRECT` on the home ZFS dataset. Its configured recordsize is 128 KiB,
with compression off and `primarycache=metadata`. The forward-pair draft and
output counters bound the verified rows. Charging 8 KiB for each of the 16
PLE heads per row allows about 1.29 GB of logical PLE data reads across each
*entire* prose decode, before cache hits and excluding the 4 KiB keep-alives.
Each observed partial process-counter delta is larger than that logical bound.
An uncached direct read can issue a full ZFS record for a smaller slice, so
the two counters do not establish the same volume. In a 34.945 s reverse-arm
prose interval with 359 new outputs, the native process adds 25,067,520 `rchar`
and 1,095,368,704 `read_bytes`. The home dataset adds 49,503,790 `nread`
over the same interval, including activity from other processes. Use those
values as separate counters. The live host sample has 25.49 GiB available
and a 15.71 GiB locked-memory limit. Reuse the
existing bounded PLE residence evidence for candidate sizing. Compare returned
read bytes and exposed wait first, then isolate storage amplification or a
bounded RAM policy if those clocks justify the work.
[OpenZFS 2.4 direct I/O properties](https://openzfs.github.io/openzfs-docs/man/v2.4/7/zfsprops.7.html) ·
[OpenZFS 2.4.1 direct-read implementation](https://github.com/openzfs/zfs/blob/zfs-2.4.1/module/zfs/dmu_direct.c#L273-L318).

The final `0.6` control narrows the attribution. In both live intervals,
the same 16 native threads account for the entire process read-counter
increase. The worker count and page-sized reads match `DirectFile`'s POSIX
pread pool, and the only regular input file open is the PLE shard. The
amount charged by the OS averages 62.80 and 47.07 times the returned bytes.

| Decode interval | Outputs in interval | Read calls | Returned bytes (`rchar`) | OS-accounted read bytes |
| --- | ---: | ---: | ---: | ---: |
| Code, 35.482 s | 613 | 1,205 | 5,038,080 | 316,407,808 |
| Prose, 27.299 s | 303 | 4,143 | 17,342,464 | 816,316,416 |

The two intervals locate the incremental reads in the PLE worker pool.
They establish neither time blocked on PLE nor per-device traffic. The prose
interval averages 13.67 read calls per output. At unchanged I/O work per
output, 70 tok/s would issue about 957 calls/s. Use measured collect times
and request latency to judge the scheduling candidate before choosing a
storage placement change.
[POSIX PLE read workers](../src/platform/direct_file.cpp).

A separate 50.878 s sample late in the final prose response adds 561
outputs. The process counts 6,516 read calls, 27,299,840 returned bytes and
1,288,830,976 `read_bytes`. Over the same interval the ZFS pool counts 6,521
direct reads and 854,720,512 direct-read bytes, exactly 128 KiB per counted
read. The pool's NVMe partition completes 2,260,720 512-byte read sectors,
or 1,157,488,640 bytes across users of that partition. These counters describe
different scopes. The similar direct-read counts and observed amplification
support measuring PLE collect latency before changing placement or scheduling.
The partition completes 16,160 read requests and adds 7.034 s of aggregate
read ticks. As a sensitivity calculation, crediting the entire tick delta
as removable elapsed time in the 50.878 s interval takes the segment from
11.03 to 12.80 outputs/s. Read ticks sum concurrent requests from all users
of the partition and leave application waits outside their scope. This is
an accounting scenario for the storage component. Price overlap from the
direct reader's exposed wait in the model.
In a 63.206 s prose interval on the separate diagnostic build with clocks
disabled, 699 outputs correspond to 9,833 native read calls and 41,140,224
returned bytes. The pool reports 9,843 direct reads and 1,290,141,696 bytes,
again 128 KiB per read. The NVMe partition reports 1,506,082,816 read bytes
and 8.538 s of aggregate read ticks. The second sample reproduces the record
geometry with separate boundaries and the same counter-scope limits.
[Linux block-layer counters](https://docs.kernel.org/block/stat.html) ·
[OpenZFS direct-read I/O accounting](https://github.com/openzfs/zfs/blob/zfs-2.4.1/module/zfs/dmu_direct.c#L300-L318).

The measured launch holds expert weights in its anonymous RAM arena and
uses direct I/O for PLE. `Verifier::run` prepares the n-gram rows and calls
`PleTable::gather_batch` before the first layer is submitted. The direct
gather waits for its ticket and expands the rows on the host before returning.
Count PLE tickets, requested bytes, cache hits and the disjoint host wait
inside verifier staging in a separate decode observer. Keep those figures
separate from the process counter and from wall time elsewhere in the
verifier. If the measured wait is material, the next anchor token and its
two committed predecessors are available before DFlash2 drafts the remaining
rows. `Verifier::commit` advances host `ple_prev` before it returns, while
`df2_after_window` receives the next anchor after the current output loop.
Issue the next anchor read only when another decode window is eligible.
Keep its host storage separate until the next verifier consumes it. The
public one-token `PleTable::issue` leaves a pending flag that blocks the normal
batch gather. A split implementation needs explicit anchor and tail ticket
ownership. Associate the prefetched rows with their next context position and
check the actual row IDs before using them. Issue the tail before collecting
either ticket, then retire both even if one reports an I/O error. Keep their
raw buffers live until retirement. Drain an unused anchor before publishing
STOP, EOS or terminal context completion, and before accepting another
request or RESTORE. The early path stages only host bytes during drafting;
publish the verifier input at its existing staging boundary.

Price the split with the original combined ticket, two tickets issued together
at verifier staging, and the same two tickets with the anchor issued during
drafting. The first comparison isolates the extra I/O and submission work;
the second isolates scheduling. Validate a one-row window, a multi-row
window, a cancelled unused anchor, and the physical final slot before model
timing. PowerInfer-2 uses a similar separation of data readiness and compute
for neuron-cluster weights. Strata can derive the next anchor rows from
already committed tokens and preserve the current PLE values.
[PowerInfer-2 inference pipeline](https://arxiv.org/html/2406.06282v1#S3).

Local controller commit `d5b27103d` pins the projection of the `94e75098b`
source onto the measured build. The seven projected files reverse to their
original source hashes. The overlay adds the observer to the existing caller-clock
mode for DFlash2 with a direct PLE reader. It reports one record per request.
PLE gather time is contained in verifier staging. The reader's collect time
is contained in the gather, with request rows, cache hits, shared pages,
completed read bytes and keep-alive reads kept separately. The reader checks
request IDs, staging containment and verifier row conservation. Build the
isolated diagnostic after the confidence series and run the same-build host
fixture. Run clean, observed, clean at `0.6` with matched warm-up work, measured
output and routing work. The two completed `0.35` repeats match warm-up work,
and the forward confidence pair changes warm-up draft offers. Require complete
PLE records and the existing 1.10 observer limit before
using the PLE share to size an early-anchor comparison. The isolated build
pins 1,328 project files at `d064dca2e`. Configuration at `c81170a0c` verifies
the retained compile commands and the added host-only fixture target.
The coherent build at `cb832279e` verifies 142 fresh objects with no uncovered
input. The same-build host fixture passes seven accounting controls at
`1a3b65d66`. The clean, observed, clean 33K plan is pinned at `383c4a5cb`
and passes the frontend checks at `1124e2ac9`. The first clean native process
starts with the verified diagnostic executable, DFlash2 confidence `0.6`,
and both observers disabled. Both workloads finish and the benchmark owner
closes with no fresh Xe fault. The post-run checker rejects the ranking line
because it expects an absolute path in the diagnostic worktree. The executable
uses the sealed ranking path from the primary worktree. Preserve the failed
receipt at local `ac74ecd95`. The corrected reader at `7a56ace84` checks the
planned absolute path and ranking hash, alongside the original capacity and
route checks. It passes offline on the archived log and rejects a different
path or slot count. That replay matches the original `0.6` control's output,
reasoning, draft work and routes for both workloads, with 16.786 and 11.842
tok/s on the diagnostic clean process. These are diagnostic observations.
The corrected three-process plan at `68e2a0dda` uses the same executable.
All three processes close normally, with no fresh Xe faults and matching
warmups and prefill dispatch. The full [archived outcome](https://github.com/yqYo1/Strata/blob/c9c10d307127e8aaccc07cb755199ab53b185bd7/bench/results/2026-10-15-pr6-recovery-audit/fused-moe-service-current.json)
is under `dflash2_decode_ple_clocks_v2`.

| Workload | Clean / observed / clean TG (tok/s) | Output tokens | Attribution |
| --- | --- | --- | --- |
| 33,213-input code | 16.814 / 16.803 / 16.784 | 3,000 / 3,000 / 3,000 | Matched work. Observer/clean decode-time ratios 1.00066 and 0.99890. |
| 33,283-input prose | 11.832 / 11.633 / 11.848 | 8,208 / 6,827 / 8,208 | Observed output and draft work differ. Keep its PLE times as single-process diagnostics. |

Code PLE gather takes 1.732 s in 178.543 s of decode, or 1.918 ms per
window. The overlap bound for the anchor is 1.899 ms per window. Removing
the entire gather would give 16.97 tok/s and leave 148.34 ms per window to
remove at the observed yield to reach 70 tok/s. The expert pool and caller
GPU layer wait take 94.65 and 78.06 ms per window. The observed prose gather
takes 9.494 s of 586.877 s. Removing all observed prose gather time at
fixed work would raise its rate from 11.63 to 11.82 tok/s. The native
96K placement image still gathers before the first verifier layer and
defaults to a 1,048,576-row cache. That cache already serves repeated raw
row IDs, including rows from rejected candidates. A raw-record cache
needs evidence of repeated record touches among remaining row misses and
material exposed wait on the target workload. Defer the [anchor implementation](https://github.com/yqYo1/Strata/commit/5e1ae0767b4ffb562a55d2c4cd3451e377a807d8)
until a workload establishes a larger exposed wait. Use the released build
slot for the independent DFlash2 weighted CPU-tail trial and check the
zero and full weight-budget endpoints before testing task quality.

The retirement audit matched the archived diagnostic recipe to 1,328 source
files, 1,477 compiled inputs, 142 fresh objects and all 13 final executables.
Both comparison records matched the archived process outcomes. Under the
measurement lock, the following directories and ownership files were
retired from the tuning state. The three root receipts and both validated
reference executables retained their verified hashes.

| Scope | Files and links | Regular bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-ple-native-v1/{build,cache,host,owned,ownership.json,source,tmp}` | 1,534 | 227,339,708 | `3bbf8c6df83dc2483fae8e39cac639d5b32c31d5b69071ffa83efb581ae35501` |
| `dflash2-decode-ple-clocks-v1/{0,1,2,host}` | 80 | 15,135,191 | `8307d05c946d9c63ecae371c7aea769bca751fa7da8cf760b53ed37f23b10011` |
| `dflash2-decode-ple-clocks-v2/{0,1,2,host}` | 220 | 45,363,911 | `63f5d391e2367c25c784f4a88838e69d05c081f02319b8972e4486d794db0c86` |

The inventory hashes sorted relative paths, entry kinds, regular file sizes,
file hashes and literal link targets.

Charging a full packed expert upload for each remaining CPU job would
require at least 31.24 GB/s for code and 38.18 GB/s for prose at 70 tok/s.
This lower bound uses the measured candidate's CPU jobs per output and the
smallest packed expert in the model, 1,510,400 bytes. The separate large
host-USM copy reference is 6.29–6.49 GB/s. At that copy rate, the entire
budget could carry about 59.5–61.3 minimum-size jobs per output. The
measured candidate has 295.48 and 361.11 remaining CPU jobs per output.
Prioritize removing misses through reuse or reducing work per miss. Revisit
streaming as a bounded subset with measured amortized bytes, GPU execution
and transfer overlap. These are estimates for one full upload per miss.

For selective transfer, reuse the two qualified CPU leaf logs at
`6bbd3e3e1`. Group all 1,449,976 jobs by their actual token count,
multiplying each format pair by its verified packed blob size. The table
shows CPU work per job and the time to copy its mean blob at the measured
bulk reference of 6.291 GB/s.

| Tokens per CPU job | Jobs | CPU leaf work per job (μs) | Full-blob copy at reference rate (μs) |
| ---: | ---: | ---: | ---: |
| 1 | 1,154,781 | 422.57–422.64 | 324.44 |
| 2 | 237,631 | 502.37–503.64 | 322.43 |
| 3 | 47,629 | 581.47–583.25 | 324.04 |
| 4 | 9,935 | 679.12–682.82 | 324.90 |

In the four-token bin the ideal per-job share with six busy cores is
113.19–113.80 μs. Matching it would require hiding about 65% of the copy
even before GPU execution. This comparison uses summed CPU work and bulk
copy time. Measure the real CPU tail and exposed copy interval on the same
layer slice before moving a missed expert. Keep resident reuse and early
publication ahead of an unconditional upload rule.

Apex places high-token-load misses using the completion time of the slower
branch. Apto claims work as each processor advances and tries backup
execution at the final expert. For the captured T4 layer slices, first
measure exact static assignment with a bounded copy budget and one result
per expert. Measure reuse and publication separately so a gain can be
attributed to the right mechanism. A dynamic claim or backup race needs
an observed residual tail after that comparison. [Apex](https://arxiv.org/html/2610.23006v1)
· [Apto](https://arxiv.org/html/2611.01859v1).

The [residency bound replay](../bench/dflash2_decode_residency_oracle.py)
uses the retained prose trace from `b28a9372b`. First reproduce its native
job, routed-row, format-width and logical byte counts. Compare the actual
stock placement and a first-half-trained rank with two idealized alternatives
on the held-out half. One profile sees the entire held-out route in advance.
The other can replace any unprotected slot every 256 windows at zero cost.
Both maintain the original 1,256 slots, the first 132 experts and each
remaining slot size. Also compute a looser static bound at the original
byte budget and at 256, 512 and 768 MiB above it by allowing fractional
experts and selecting by benefit per byte. Prove that loosening the geometry
cannot worsen the static bound and that extra budget cannot increase misses.
Use any gap above the trained rank to decide whether improved ranking or
shorter adaptation is worth testing. The replay keeps target routes fixed and
does not claim transfer feasibility, numerical quality or decode throughput.

The CPU replay at source `44bb81e4b` closes normally and reproduces all
4,668,262 CPU jobs in the original capture. The trace SHA-256 is
`08dce3920dea2de8752b16cbbbaddc07e9486515dfde39264c92fa116b27926f`.
Of 6,485 verifier windows, 3,242 train the simple rank and the remaining
3,243 form the evaluation. That rank is specific to this capture.

| Held-out placement | CPU jobs | Logical CPU weight visits (bytes) |
| --- | ---: | ---: |
| Observed stock | 2,581,636 | 5,266,123,776,000 |
| First-half-trained rank | 1,967,341 | 3,999,896,140,800 |
| One ideal profile within the current geometry | 1,775,920 | 3,601,085,465,600 |
| Ideal free replacement in each of 13 periods | 1,509,439 | 3,051,459,174,400 |

The ideal static profile removes at most 9.73% more jobs than the trained
rank. Free replacement every 256 windows removes 23.28% more. Under the
looser static budget, the remaining job lower bounds are 1,757,758,
1,700,255, 1,646,221 and 1,595,032 at base, +256, +512 and +768 MiB.
The corresponding logical byte bounds are 3,589,259,827,200,
3,471,425,587,200, 3,361,804,380,160 and 3,258,911,867,904 bytes.
Pursue lower CPU service per miss and lower GPU verifier cost alongside
placement. The ideal adaptive result assumes unrestricted swaps, zero transfer
cost and future routes already known. Use it to judge how much space remains
above realistic replacement policies, with their actual transfer and restore
cost charged in a separate comparison.

The same 33,287-input prose trace bounds work spent on drafts that do not
advance the verifier. Run [the committed reader](../bench/dflash2_decode_residency_oracle.py)
at `e7b95fa1d` with `--accepted-prefix` and the pinned interpreter. It matches
the original 4,668,262 CPU jobs and keeps the final window intact. Keeping
each observed advancing prefix reduces 13,387 verified rows to 11,783
across 6,485 windows. It removes 387,421 distinct CPU jobs (8.30%),
730,279 CPU expert rows (12.21%) and 787,649,177,600 logical packed weight
bytes (8.27%). At 70 output tok/s the remaining logical visits are 51.93 GB/s,
above the separately measured 42.27 GB/s continuous RAM read if each job
fetches its whole blob once. Actual DRAM traffic and attainable speed remain
unmeasured. The replay uses hindsight and fixed routes. Test residence and
verifier service reductions first. Revisit cost-aware depth with a predictor
whose inputs are available before verification and assess its cost at equal
or better useful yield. EcoSpec discusses expert union in tree verification.
[EcoSpec paper](https://arxiv.org/abs/2607.12696).

Retired `dflash2-blend-independent-capture-v3` under the tuning state
directory after verifying its absence. The exact scoring source and compact closed
results remain in Git at `53f824443` and `a7c068890`. Both captured traces match
their committed lengths and hashes, and both process owners are closed. The
native RESTORE and generation plans consume the committed result, the original
training evidence and the generated candidate profile. Their inputs do not
include this capture directory. The verified inventory has 151 files and
88,069,211 bytes with SHA-256
`3cbef7b879a2d12d1b72e5793192e0cf4e3e83f35ff3a5ae5732b3fca3143719`
over the compact JSON list of sorted paths relative to that directory, file
sizes and file hashes.

The [adaptive cost replay](../bench/dflash2_decode_adapt_cost_replay.py) extends
that same 256-window cut. Keep the protected first 132 slots and the same
96-swap and 197,913,600-byte caps. Compare early distinct jobs, routed rows
and format/width-weighted leaf cost. Calibrate each job's Gate/Up, quantization
and Down weights from the two closed code-request CPU leaf observations at
`6bbd3e3e1`. The replay reuses the prose suffix and verifies the original
routed-row result. It keeps every method's cumulative work and copy-only
crossover in output-token coordinates. For that sensitivity estimate divide
modeled thread CPU time by six and charge both upload and restoration at
the lower large-copy reference. The estimate excludes GPU cost, publication
and memory contention and does not establish real break-even latency.

At `4dc04715f`, the replay reproduces the previous routed-row result and all
4,668,262 original CPU jobs. The 256-window cut follows 408 emitted tokens.

| Rank input | Swaps | Requested H2D bytes per upload or restore | Suffix CPU jobs removed | Modeled leaf CPU seconds removed | Copy-only crossover after swap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Distinct jobs | 96 | 197,811,200 | 131,382 | 61.537 | 33 outputs |
| Routed rows | 96 | 197,913,600 | 147,795 | 69.456 | 29 outputs |
| Format/width leaf time | 92 | 197,248,000 | 131,773 | 64.247 | 33 outputs |

Routed rows also lead at the 99-, 394- and 1,589-output checks, removing
2,449, 9,915 and 36,846 CPU jobs. On the complete held-out suffix it removes
3.274% of jobs and 3.456% of modeled leaf work, with 303,143,424,000 logical
CPU weight bytes avoided. The 29-output estimate charges roughly 63 ms
for two requested full payloads at the reference rate. It is a copy-only
sensitivity calculation. Retain the simpler routed-row score for the next
bounded trial. A new model rate requires an independently reserved workload
and direct timing of expert publication, GPU service, upload and restoration.

The request-local counter fixture at `62e7cc2fc` summarizes every routed
row in those first 256 verification windows, including computed draft rows.
They contain 463 verified input rows, 4,630 expert entries per layer and
222,240 entries across 48 layers. A second raw-route unpack matches the
98,304-byte layer-major little-endian uint32 count array's SHA-256
`746a3da65686fbfde34d06df14d1e377fd7211bc8f0921a52d32cd0b58215d05`.
Compare this exact map in the captured request and check fresh per-request
counts across prompt, cancellation and RESTORE boundaries before enabling
any placement change.

The retained decode source `96832af6f` allocates the existing routed-row
counter only when both adaptive arguments are positive. Its serve loop
submits adaptive work only when the process-wide window count reaches a
multiple of `--adapt-every`. For the counting control, hold this interval
at 1,000,000 and compare `--adapt-swaps 0` with `--adapt-swaps 1` on the
file-backed expert route. Bound the sum of requested outputs across the
process below the interval, and require zero adaptive submissions or
commits and identical native work. Keep the same startup trace flag in
both arms to measure the existing counting path across the whole process.
A later 256-window implementation must explicitly start after
prefill and stop after the selected decode window.

The first count-only controller at `395aee434` stopped before model launch.
It compared the checked generated program against the unprojected
`96832af6f` Git tree. The retained build recipe applies the DFlash2 tap
overlay to that translation unit. The corrected controller at `7aaa9f423`
requires the reconstructed source, build receipt and actual compiler input
to agree. The unchanged executable remains the candidate for the
configuration-only comparison. Preparation passes at `ce94cc031` with the
no-refill plan and effective arguments frozen in the verification worktree.
Benchmark and server host admission pass at `ebcdbcc0b`. The first
counting-off process at `c4ddf9dde` closes normally with no fresh Xe fault.
The 33,217-input code request generates 4,111 tokens in 247.0915 seconds
of native decode time, or 16.638 tok/s, with 2,767 of 2,863 drafts accepted.
Prefill takes 48.3305 seconds and client TTFT is 49.663 seconds. The on arm
at `02b17d4ce` closes normally without a fresh Xe fault and matches the
workload, output, draft counts and recorded routes. It measures 16.764 tok/s
over 245.2332 seconds of native decode with zero adaptive refills. This
pair has 0.752% lower decode time with the counter on. The reverse pair's on process
at `b43bfaf88` repeats the same work and output at 16.767 tok/s over
245.1802 seconds. The final off process at `c6c2aa0ab` measures 16.527 tok/s
over 248.7465 seconds. All four match the original work and output, complete
owner and asset verification, and report zero refills and no fresh Xe faults.
The on/off latency ratios are 0.99248 and 0.98566, both inside the planned
factor of 1.05. This qualifies the existing counter's cost envelope. The
next comparison isolates a request-local count prefix and checks that it
does not accumulate prefill or prior-request routes. The complete original
configuration and process records are retained in `c6c2aa0ab`.

Read-only enumeration on the Ryzen 5 5600X (family 19h, model 21h), kernel
`7.0.0-38-generic`, exposes `cpu`, `ibs_op` and `ibs_fetch` in
`/sys/bus/event_source/devices`. The data-fabric and memory-controller PMUs
`amd_df` and `amd_umc` are absent from that list. `perf_event_paranoid` is
4. On 2026-11-26 the unprivileged user-mode cycles and instructions probe
also reports no supported events. Leave IBS activation, IPC and physical
DRAM bytes unknown. Use the earlier matched worker replay for its measured
scan and expert scaling only.

The first caller-observed process at `7340714a9` matches the clean work and
emits 4,111 tokens at 16.649 tok/s. The 1,345 windows average 83.67 ms in the
CPU expert-pool wrapper, 82.26 ms in layer and final GPU completion intervals,
and 17.66 ms elsewhere. Native waits account for 46.36% of caller thread CPU
time. Replacing the sum of the first two intervals with their maximum at
fixed work gives a sensitivity estimate of 30.17 tok/s. Dependency limits
and additional overlap work affect what can actually be achieved.

For a fixed-work test of earlier CPU result publication, the original
`cd60b5041` replay has four T4 layer slices with committed route-derived
expert job lists. Splitting the four tokens into two consecutive pairs
gives the following job dependencies.

| Window / layer | First pair only | Both pairs | Second pair only | Resident routed rows |
| --- | ---: | ---: | ---: | ---: |
| 2769 / 0 | 16 | 3 | 17 | 1 |
| 2769 / 17 | 18 | 2 | 15 | 0 |
| 5799 / 0 | 15 | 3 | 17 | 1 |
| 5799 / 17 | 15 | 2 | 14 | 2 |

Preserve the 137 original CPU jobs and publish each token pair only after
its complete set of contributions is ready. Independently running the two
pairs would duplicate ten jobs and charge 22,374,400 extra bytes against
308,249,600 bytes of logical packed work unless the shared jobs are kept
grouped. Use these slices with the existing mapped-combine parity fixture
to validate the barrier control. Their data establish routing dependencies.
Actual GPU completion and the benefit of early publication need measurement.

The pinned replay at `a213dd223` checks all 47,280 width-four layer calls
from the 33,287-input prose capture at `b28a9372b`. It reconciles all
4,668,262 CPU jobs and 5,982,938 CPU routed rows across verifier widths.
The first-pair dependencies form the first-seen CPU job prefix in every
width-four layer call.

| Width-four dependency | CPU jobs | Routed CPU rows | Logical packed bytes |
| --- | ---: | ---: | ---: |
| First pair only | 480,669 | 538,531 | 978,405,990,400 |
| Both pairs | 250,854 | 684,476 | 515,667,072,000 |
| Second pair only | 477,450 | 537,283 | 970,470,630,400 |

The first publication depends on 60.5% of jobs in aggregate. Second-only
work exists in 47,241 calls. The first pair needs at most half the CPU jobs
in 5,030 calls, and every call has at least one first-pair CPU dependency.
Use these counts to keep shared work single-copy and to select typical
and short-prefix cases for the integrated handoff comparison. Measure the
time from first-pair readiness through GPU completion alongside the whole
layer. Logical packed bytes and job counts describe the captured dependency
graph. The achievable overlap and its cost remain open.
[Publication census](../bench/dflash2_decode_combine_hits.py).

The [combine fixture](../tests/sycl/decode_moe_combine.cpp) exposes a
correctness-only `validate --check-publication` mode. A stock four-token
graph and two stock two-token graphs use the same weighted-reduction order,
with rebased hit metadata for each half. The two halves use distinct Host-USM
allocations. In the staggered check, complete the first graph while the second
half still contains poison and verify that the second output stays untouched.
In the queued check, submit the first graph, write the separate second
allocation, and submit the second graph on the same in-order stream. Its
completion retires both publications before reuse. The Arc check at
`d7c710d12` passes the stock, staggered and queued cases for all nine
resident-row counts and both input seeds. Outputs match the FP32 oracle
bitwise, including the output guards and untouched half in the staggered
case. The expected Level Zero providers load, parameter validation is
quiet and the process closes without a fresh Xe fault.
The [component controller](../bench/dflash2_decode_result_copy.py) uses
`--publication prepare`, `--publication build` and `--publication validate`,
committing each transition. This qualifies the buffer and queue contract with
generated inputs. A real CPU-worker prototype also needs independent result
readiness, fixed routed work, and timed stock, two-half-wait and early-enqueue
comparisons before claiming an overlap benefit.
[SYCL Host USM](https://github.khronos.org/SYCL_Reference/iface/usm_basic_concept.html).

The [fixed expert replay](../bench/sycl/cpu_roofline/fixed_replay.py) exposes
`--publication prepare`, `--publication build` and `--publication check`.
It reuses the original eight captured batches and qualifies the four T4 layers
above. Five pinned workers retain the full one-claim-per-expert arithmetic.
The reserved caller observes the original first-pair prefix via one completion
counter on its own cache line. Each worker increments it after writing all of
that expert's rows, with acquire-release ordering. Check each captured prefix,
an empty prefix, a full prefix and a repeated captured prefix in both
early and after-all modes. The callback compares only completed CPU outputs
with the serial-checked reference. The pool retires all claims before buffer
reuse, including when the early group has zero dependencies. This is a
CPU-only readiness check for the isolated build. The Arc fixture checks
host-to-device visibility and ordered completion with seeded host inputs.
[C++ atomic ordering](https://eel.is/c++draft/atomics.order).

The CPU check at `62d23a297` passes all 32 bitwise cases across the four
captured slices with 137 expert jobs and 308,249,600 logical packed bytes.
The pinned five workers execute the CPU jobs while the reserved caller
observes readiness. The process exits normally. Coupling the actual CPU
workers and next-layer GPU graph remains pending.
[CPU check record](../bench/results/2026-10-15-pr6-recovery-audit/cpu-fixed-expert-publication-current.json).

The selected verifier at `968e71988` can split a decode window into two
groups for `T >= 2`. In its SYCL path the host synchronizes the current
segment, calls the expert pool, retires copies and then submits the next
segment. Plan publication can launch that group's shared and resident work
while the CPU callback runs. `--spec-split` changes the 48 host completion
steps to 96 and leaves next-segment submission after each group callback.
On the fixed width-four capture, visiting each shared CPU expert in both
callbacks would raise the job count from 1,208,973 to 1,459,827 and logical
packed work by 515,667,072,000 bytes, or 20.92%. The actual CPU traffic and
executed routes can vary when switching the verifier.

Use one four-token dispatch and publish the two halves independently
while keeping the shared experts in the same jobs. Timing needs to include
the first half's combine and next-layer pre-mixer. The standalone combine
covers only about 0.15–0.18 ms for the measured width-four shapes, while
the observed 82.26 ms of whole-window GPU completion averages 1.71 ms per
layer over 48 layers. Keep stock segment and two-half-after-all controls
to charge extra dispatch, event and synchronization costs. The measured
production control uses five expert workers with caller participation.
The eight-batch stock replay at `cd60b5041` measures that same worker
topology both ways. Caller participation gives 17.598, 17.592 and 17.685
ms per pass. Reserving the caller gives 19.750, 19.405 and 20.051 ms,
a paired penalty of 10.31–13.38%. Both arms retain 201 CPU jobs,
226 routed rows and 452,275,200 logical packed bytes per pass. Keep this
comparison in the integrated trial to price the opportunity cost of
submitting the first graph early. Keep the existing shared/resident
overlap enabled in all arms.
[Verifier](../src/core/verify.cpp).

The production pre-mixer ends by publishing its routing in mapped host
buffers. The current CPU dispatcher still reads those IDs after pool
retirement to clear the job map and record the route census. The server
trace reads them again after dispatch returns. In the integrated trial,
complete the first half's next-layer pre-mixer before waiting for the
second half and defer its mapped publication until those consumers
retire, or use a separately owned destination. Verify the next-layer
IDs and the preceding layer's job map and trace as distinct payloads.
The current GDN replay loops from token zero in both half graphs and
suppresses earlier outputs in the second half. A width-four split
therefore executes two extra GDN recurrence steps per applicable layer.
The selected stock build also uses the width-four Q6 DPAS dense kernels.
The two-token pre-mixers use their own supported projection shapes. The
stock versus after-CPU comparison captures that loss of the four-column
kernel and weight reuse, and the after-CPU versus early comparison uses
the same two half graphs to isolate submission timing.
The existing unsplit segment observer excludes split windows. Count the
actual graph and recurrent work and time the two-half control through
its own completion events.
[CPU dispatcher](../src/core/expert_source.cpp) and
[server trace](../src/program/generate.cpp).

For the first coupled replay, keep one width-four CPU dispatch and one
resident plan per layer. Queue the first combine and first-half
next-layer math from the readiness callback, then queue the second
combine and next-layer math at pool retirement. Publish both halves'
next-layer IDs after the old layer's CPU dispatch and routing trace
return. Use disjoint host result allocations and preserve ordered
completion through the second graph. Compare with the same pair of
graphs submitted after retirement and with the stock four-token graph.
Charge capture/submit counts and the reduction in shared weight reuse.
Carry the decode-only selection with the captured graph family. The
legacy `groups_[T]` slot is shared by prompt and decode graph captures
at a given width, so a decode-only change in its value would also
change the prompt-side replay's expected geometry.
[Graph selection](../include/strata/core/verify_window_policy.hpp).

The model candidate exposes the three schedules via
`STRATA_SYCL_DECODE_T4_SCHEDULE=stock|after-cpu|early`. The stock setting
is the default. The opt-in arms require a full DFlash2 verifier, a single
local resident plan and no PCIe expert share. They retain one plan and
CPU dispatch per layer. Graphs read separate pinned host halves, with a
CPU copy from the original dispatcher output into each half. Include both
copies in the integrated comparison. The early callback runs synchronously
on the caller while the workers complete the second half. The second
graph publishes next-layer routing only after the old dispatch and trace
return. Prompt verification and other decode widths retain their original
graph families. `STRATA_SYCL_DECODE_T4_AUDIT=1` records the actual
by-expert readiness and early submission counts for each width-four
decode window. Request admission rejects a positive PCIe expert share
in these opt-in modes before changing state or starting GPU work.

The same-build shared-plan fixture compares the stock four-token
copy/add/reduce graph with two half kernels using the same resident IDs.
At `674402992` it passes the poisoned unpublished half and queued
handoff checks, with bitwise outputs and untouched guards at nine hit
counts and two input seeds. The same-build host graph-policy test also
passes. The expected Level Zero providers load, parameter validation is
quiet and both processes close without a fresh Xe fault. The traced
82-input/32-output model comparison checks the three schedules before
integrated timing. It pins zero PCIe share and sends the original
request body without overrides. Run sustained generation and full-context
checks after parity.
[T4 build controller](../bench/dflash2_decode_t4_build.py).

The model observation at `e36f293d5` closes all three independent
processes without a fresh Xe fault and with all model hashes verified.
All arms emit the same 32 token IDs, offer and accept the same 23
DFlash2 drafts and reproduce the five prompt tap digests. The stock arm
also matches the previously selected stock model's short-request state.
Both split arms enter the same seven width-four windows. Each has
23 compatible CPU pool layers out of 48. The deferred arm records
zero early submissions; the early arm records 161 in total.

The early and deferred arms match the full checked target-state digest
set. Against stock, the split geometry changes the GDN, QSA tail, pooled
index and KV digests. The matched control at `697559569` disables the
width-four dense DPAS route in both stock and deferred arms on that same
executable. All 32 output IDs, draft counts, tap digests, widths and
checked target-state digests match with DPAS off. Toggling DPAS changes
GDN, PLE, QSA tail, pooled index and KV digests within both arms.
Both processes exit normally with no fresh Xe fault. This resolves the
checked short-sample difference under matched arithmetic. Production
DPAS-on inference and sustained throughput still need separate checks.

The selective capture chooses the split from the CPU pool's supported-format
predicate. The model manifest has 14
IQ3_XXS/IQ4_NL and nine IQ3_S/IQ4_NL layers eligible for the current pool
contract. The other 25 steps retain the original four-column post and
next-layer pre-mixer. V3 at `2dac4cbf2` builds 141 fresh objects and 13
executables with zero uncovered inputs. Its host policy and Arc same-plan
numerical, buffer-guard and completion checks close at `460628c2a`.

The 82-input, 32-output model comparison closes at `4a36122ad`. With
dense DPAS disabled in all three arms, output IDs, active state digests,
prompt tap payloads, draft counts and width trajectories agree. Each of
seven width-four windows uses exactly 23 split steps; the early arm
submits 161 halves before full CPU retirement and the deferred arm submits
none early. All three processes exit normally with no fresh Xe fault.
The clocks in this observed short test are diagnostic only.

The same-executable production-DPAS comparison closes at `4c324029d`.
Stock reproduces its original short control and captures 81 non-head C4
dense DPAS calls across four shapes. Both split schedules retain 46 calls
across those shapes and match each other in output, active state, prompt
taps and width trajectory. Stock and split agree in output, prompt taps
and widths. Their GDN, QSA tail, pooled index and KV digests differ under
the different arithmetic paths. The two split schedules exercise all seven
width-four windows with 23 split steps. Early submits 161 times before
CPU retirement, while deferred submits none early. All three processes
exit normally with quiet validation and no fresh Xe fault.

The [long-code T4 controller](../bench/dflash2_decode_t4_speed.py)
compares stock, deferred and early in three counterbalanced blocks. It
pins the verified 96,204-input thinking-on body and uses the current
`bench.sh` server route with production DPAS. Each process has one sustained
generation after warm-up. The per-window T4 audit checks actual split
steps and charges its cost. Report logical prefill work and first-long
TTFT independently, and match early/deferred decode work before
attributing a time difference to that ordering. A positive speed screen
selects a separate clean comparison; clean performance, weak-draft and
agent checks, physical-context and RESTORE qualification remain open.

All nine processes of `dflash2_decode_t4_speed_v1` close normally with
quiet validation, no fresh Xe faults and all 15 model assets verified.
Each block matches checked prefill work across its three schedules.
Each sample reads 96,204 fresh tokens. Client TTFT spans 103.542–104.397 s.

| Block | Stock TG (tok/s) | Deferred TG (tok/s) | Early TG (tok/s) |
| --- | ---: | ---: | ---: |
| 1 | 16.139 | 14.902 | 15.788 |
| 2 | 16.194 | 14.917 | 15.794 |
| 3 | 16.313 | 14.844 | 15.798 |

The split schedules match output and reasoning hashes, 3,440 generated
tokens, 2,268 of 2,376 drafts accepted and recorded expert work in all
three blocks. Each exercises 23 split steps in each of 680 T4 windows.
Early publishes 15,640 halves and saves 12.795–13.997 seconds against
deferred. The paired geometric rate gain is 6.081%. Stock emits 3,195
tokens and accepts 2,173 of 2,248 drafts in all three repeats. Under the
final-window emission bound, early averages 185.32–185.92 ms per
verifier window and stock 191.08–193.70 ms. Early emits fewer tokens per
window and its geometric rate is 2.603% below stock. The predeclared speed
screen fails. Keep stock selected. Continue with the isolated arithmetic
check before considering another model trial.

The existing Q6 DPAS tile shares integer dot and per-column FP32
accumulation code across repeat counts. Check two canonical C2 launches
against the corresponding columns of one C4 launch at the four actual
dense shapes. Require bitwise output and guards with the original Q8
column pitch. Measure the two C2 launches against the current two-column
kernel pair and against C4 to price repeated weight traversal. If this
passes, scope C2 to the eligible split decode steps and recheck long
draft yield. This is a new candidate; restored yield and model speed
remain unmeasured.

The isolated component source is `88c34b4a5` with build and Arc checks at
`f910436e5` and the timing controller at `b79dd7ee3` on the local
`verify/t4-c2-dpas` worktree. It adds canonical
C2 to the existing Q6 fixture and uses two independent, one-node graph
submissions for split arms. The isolation control at `c96980b21` runs
each half with the other half's Q8 blocks zeroed. It requires C4 bits
for the active columns, an untouched canary in the inactive output and
unchanged inputs. The ten numerical cases include 20 isolated launches
and an unpadded output shape. The standalone component build and Arc
verification follow closure of the frozen 96K cohort. The controller recovers
the T4 build recipe and prior checked Arc safety environment. The six
timing processes alternate between C4 and the existing two-column pair,
with five eligible batches per arm and shape. Use the paired C4 times to
price the split and the existing pair to screen shapes for a follow-up.
The host reader accepts all six synthetic sample orders and rejects the
wrong graph count, short batch and C4 arithmetic mismatch.

The first fixture builds 14 translation units with 801 compiler inputs
and 24 external linker inputs at `1e640f30e`. Its host check ends before
recording stdout because the 8 MiB observer limit counts the entire build
directory. The child exits zero and its session closes, but the observation
fails at `cfca0c801` before any Arc execution. At `23022cd8a` each host or
Arc check gets its own measured output directory. The corrected build at
`21945b65a` reproduces the first executable's SHA-256 with 14 translation
units, 801 compiler inputs and 24 external link inputs. All 46 host controls
pass at `b9a302b33`. At `d3d5970b7` the Arc fixture passes all ten bitwise
C4 comparisons and 20 isolated-half launches with intact inputs and
canaries, quiet validation, verified providers and no fresh Xe faults.
The timing plan admits six fresh standalone processes on that same build.

The first build has no remaining execution consumer. Retire it after
recovering its source and recipe from the pushed primary with the original
executable inputs verified. The closed 96K cohort's nine terminal outcomes
match the pushed `2071d7722` evidence. The C2 plan reads that evidence.
Retired `dflash2-decode-t4-speed-v1/{0–8,host}` after checking those outcomes.
The inventory covers 652
files and 136,089,477 bytes. The SHA-256 of sorted relative paths, sizes and
file hashes is `b45a1e765c4a71cb8e4962eeac573402994b35c82b979b19562f724d653ab28b`.
The retained record and V3 executable match their original SHA-256 values.

The controller at `00b3bde32` weights the four shape timing deltas using
the original same-build capture at `4c324029d`. In fixture order,
6144×2560, 2560×6144, 2560×10240 and 2560×12288 lose 19, 6, 7 and 3 C4
calls. At one canonical payload per call these 35 calls total 550,502,400
bytes. Keep the shape gates unchanged. The weighted deltas describe
isolated matrix replays using the short capture counts. Actual VRAM
traffic, long-request reuse and overlapped time must be measured separately.

All six timing processes close at `a5b13036e` with 240 eligible batches,
quiet validation and no fresh Xe faults. The table gives geometric means of
paired process-median times per completed four-column replay.

| Matrix | C2 pair / C4 | C2 pair / existing column pair |
| --- | ---: | ---: |
| 6144×2560 | 1.613 | 0.867 |
| 2560×6144 | 1.420 | 0.531 |
| 2560×10240 | 1.559 | 0.442 |
| 2560×12288 | 1.655 | 0.481 |

All four shapes beat the existing split kernels in all three process pairs.
The static capture weighting gives +3.920 to +3.993 ms against C4 and
−6.208 to −6.203 ms against the existing split kernels. These are sums of
fixture times at the captured shape counts. Measure actual model wall time
and draft yield with the new route.

The median projected saving of 6.203 ms per split window would remove
4.218 s over the original 680 T4 windows. With the same 3,440 generated
tokens and all other work held fixed, that gives 16.106 tok/s. Matching the
stock median of 16.194 tok/s at that output count would need 5.379 s off
the original early median. The 1.161 s difference makes the long trial's
actual window counts, draft yield and overlap material to the decision.

The canonical C4 high-plane reuse candidate keeps all four activations ready
at submission. Each group of four 32-element units reads a common 32-byte
high plane and extracts a different two-bit field from each packed byte.
Load that plane once in each work-item while retaining the original 210-byte
row layout, two K16 DPAS operations per unit, scale application and
accumulation order. Keep the canonical allocation, tail predicates and
explicit queue contract. This change is derived from the existing owned
C4 kernel. It introduces neither shared device state nor new weight storage.

For each 256-element block, a 16-row tile requests 64 high-plane words through
the original gather expressions and 16 with reuse. Each word takes two
16-lane halfword gathers in the source. Including low-plane and scale
gathers, the source count falls from 265 to 169 per tile and block. The
512-byte work-item live range can offset that reduction through register
pressure. The counts exclude activations and do not establish emitted
instructions, physical memory traffic or achieved bandwidth.

The fixture compares two one-node completion graphs on the same canonical
weights and Q8_1 input. Require bitwise equality for every output, the
independent oracle, unchanged inputs and intact canaries. Exercise output
tails of 1, 17 and 33 as well as the four measured dense decode C4 shapes
6144×2560, 2560×6144, 2560×10240 and 2560×12288. Run the small parameter-traced
check and full numerical check before timing. Collect five eligible
completed batches per arm and shape in each of three processes, in
reference/candidate, candidate/reference and reference/candidate order.
Advance each shape only if its candidate process median wins in all three.
Review resource evidence separately if any shape fails. Prompt, narrow
decode and the selected packed output head retain their production kernels.
Use only the standalone fixture until this component comparison closes.

The [closed component comparison](https://github.com/yqYo1/Strata/commit/8cd694dd268433fa57c4cb32165af3199d69d797)
verifies exact outputs and guards for four tail cases and four decode shapes,
each with two input seeds. All three clean timing processes close normally
with no fresh Xe fault. Across the production-shaped cells, paired
candidate/reference geometric time ratios are 0.8510, 0.7878, 0.7796 and
0.7733 respectively. Each shape wins in every process. Weighting the
component medians by the earlier 40/14/22/5 capture counts gives
2.972 ms removed per width-four window if every call exposes the full
fixture interval. Repeated access to a single matrix and graph completion
timing provide a component result. The real model's cache behavior and
critical-path savings remain open.

Advance the four cells to an opt-in decode-only route against canonical C4.
Check the actual dispatcher, compare matching long generation with no other
kernel changes, and preserve prefill, TTFT and full-context behavior.
The compact individual timing evidence is in the original comparison
commit. The [performance CSV](../bench/performance-records.csv) indexes
the measured medians and pair ratios.

Select canonical C4 with `STRATA_SYCL_DECODE_Q6_DPAS_DENSE=1` or reuse of the
high plane with `STRATA_SYCL_DECODE_Q6_DPAS_DENSE=reuse-high`. The existing
phase, column count, exact Q8_1 layout and shape checks apply before either
launch. Use the existing Q6 route audit for bounded route and state checks.
The clean capture log identifies the selected C4 kernel and the number of
captured calls for each of the four shapes. Join those counts to completed
width-four replays in the timed request and verify equal expert work before
attributing a difference to the high-plane kernel. The full output head uses
its own dispatcher.

The [build controller](../bench/dflash2_decode_q6_high_plane_build.py) recovers
the historical native source at `efb905fd6` and checks its input hashes against
the retained width-four reference `784e7eeb5`. Only the eight C4 component,
dispatcher and fixture files differ. The two current controller files are
pinned separately. The compiler and recipe are pinned to the retained build.
The [comparison controller](../bench/dflash2_decode_q6_high_plane.py) compares both
kernels on one executable. Run the host policy and guarded short, long, short
admission before three independent 96K `bench.sh` pairs. Record a failed
admission if output, draft or replay work changes across those three requests.
Keep the prefill path,
compact KV selection and DFlash2 settings fixed. Wider agent, low-acceptance,
full-context and RAM restore checks follow an eligible speed result.

The build at `c3adb1aaf` closes with 13 verified executables, 1,484
compiler inputs, 30 link inputs and 142 fresh objects. The first admission
preparation stops before native launch because its input reconstruction
expects the retired dual-image executable. Keep that refusal. Recover the
original configuration and prompt from the verified receipts, retain the
live-image check for the older launchers, and verify this trial's separate
retained fallback and complete native build. The corrected launch inputs
are pinned in a new admission plan. The original build receipt and
materialized sources remain the evidence for the native executable.

Both admission arms complete the 82 / 96,204 / 82-token sequence and
produce the same 192 output IDs, expert work and draft counts. Both
capture the expected four dense shapes once per request and replay 7,
21 and 7 width-four windows. The long request uses compact KV for all
21 windows. All owners close normally and no fresh Xe fault is reported.
The observed long decode clocks are 9.5620 and 9.2119 seconds with
validation enabled and 128 outputs. Use the predeclared six-process
clean comparison for the speed decision.

Speed V1 at `26b0f0feb` refuses the host preflight before creating an
owner. It inherits the compact KV comparison's environment check, which
excludes only the KV selector and therefore rejects the intended C4
setting difference. The V2 controller passes the C4 selector as the
single comparison axis to that check. Compact KV and all other settings
must still match across arms. Keep V1 and its empty sample list in Git.
V2 retains the native build, completed admission, order, workload and
acceptance criteria and pins the corrected launch inputs separately.

The six-process comparison at `064caeb14` passes all three matched pairs.
For 96,204 fresh input tokens and 3,195 generated tokens with thinking,
median decode rises from 17.122 to 17.383 tok/s. The paired geometric
mean gain is 1.32%. Median prefill is 934.831 and 939.130 tok/s and median
client TTFT is 103.090 and 102.629 seconds. Each long request replays 645
compact C4 windows, accepts 2,173 of 2,248 drafts, and has identical
reasoning, output and expert work. All owners close without a fresh Xe
fault. The high-plane route remains opt-in. Rebuild it from the pinned
recipe for wider model qualification with observed low draft acceptance,
agent sessions, physical 262,144-token fill and RAM RESTORE.

Retired the speed-only generation before the Q8 V prefill fixture build.
Verified the original source and controller revisions from pushed Git,
the recipe at `c3adb1aaf`, 1,372 materialized sources, 1,484 compiler
inputs, 30 link inputs, 142 objects and 13 final executables. Under the
measurement lock, removed `build`, `cache`, `source`, `owned`, `tmp`
and `ownership.json` from `dflash2-decode-q6-high-plane-native-v1`.
The ordered path/count/byte/hash manifest covers 1,575 regular files and
230,000,013 bytes at SHA-256
`348debe8c5baabd2e58e88ada7a6fb6cfc567793f49b4c65a8fc471665925824`.
The original `record.json` remains for exact reconstruction. The 24
prefill and compact-KV reference executable hashes match after retirement.

The scoped dispatcher at `d5589d27f` uses the verified C2 implementation for
these four shapes only in half-width projections of an opt-in split T4
decode graph. Its width-two counts are separate from the width-four count.
The build and short-model plan at `1000f7a42` require the original stock and
early controls with C2 disabled, followed by deferred and early C2. The
same-build host and Arc checks precede replay. The short-model diagnostic
checks the 46 retained C4 calls and the 70 C2 calls from the displaced
projections, prompt taps and matched C2 scheduling. Stock-to-C2 state and
draft differences inform the later long-input trial. The coherent engine
and fixture build pins all 1,338 inputs at `6f17a3302` in the same worktree.

The build at `bb12fe362` covers 141 fresh objects and 13 executables with
zero uncovered inputs. The same-build CPU policy and traced Arc shared-plan
checks pass at `a3a0fcce9`, with quiet validation and no fresh Xe fault.
The first model preparation stops before native launch. The C2 harness
selects dense C4 off while the original production controls select it on.
The archived environments and token bodies agree after correcting that
single selector. The launcher correction at `4ab1d0806` verifies the
original materialized sources, actual compiler and link inputs, and all
executable identities. The two corrected Python controllers have separate
launch provenance. The corrected four-arm plan is committed at
`898b236e2`. The stock control at `18aed6534` reproduces the original
request and state hashes, prompt taps, width sequence and 81 dense C4
calls. The original early control at `99f33c66d` reproduces its own state,
46 C4 calls and seven split windows. At `65197cb93` both C2 arms close
with 46 C4 calls and 70 C2 calls. The four processes match output tokens,
prompt taps and width sequences. Both C2 schedules match the stock active
state, including the GDN, tail, pooled and KV digests that differed on the
original early arm. All four owners close normally with no fresh Xe fault.
The final run verifies all 15 model assets.

The long-code controller at `cd14a3bdc` compares stock, original early and
early C2 in three counterbalanced blocks on this same image. All arms use
96,204 fresh tokens with thinking enabled, and check the actual width-four
replay delta and static C4/C2 call counts. The observer runs in all arms.
Require equal logical prefill work and repeated speed gains against both
references before a separate clean comparison. The first preparation
rejects an expert-profile path inherited from the primary worktree. The
fix at `e70438a35` verifies the profile and launcher bytes and uses the
isolated worktree's paths for all arms. The nine plans are fixed at
`41af84337`.
The nine independent processes close at `b0511aac7` with matching prompt
bodies and prefill work, normal exits, verified model assets and no fresh
Xe faults. Decode rates are as follows, in the original block order.

| Arm | Decode in each block (tok/s) | Median (tok/s) |
| --- | --- | ---: |
| Stock | 16.301 / 16.256 / 16.195 | 16.256 |
| Early | 15.710 / 15.705 / 15.842 | 15.710 |
| Early C2 | 16.290 / 16.362 / 16.359 | 16.359 |

C2 passes the observed screen with two of three wins and a geometric
mean gain of 0.533% versus stock. The stock and C2 processes match output
and reasoning, 3,195 emitted tokens, 2,173/2,248 accepted drafts and 645
width-four replays. C2 captures 46 C4 and 70 C2 calls. C2 wins all three
comparisons with early (geometric mean gain 3.712%). Early emits 3,440,
3,440 and 3,300 tokens, with 2,268/2,376, 2,268/2,376 and 2,213/2,337
accepted drafts. Its comparison includes the different decode work.

Relative to stock, C2 TTFT moves by +1.553, +2.140 and −0.549 seconds;
the native prompt clock moves by +1.515, +2.114 and −0.560 seconds.
Prefill rows, attention pieces, KV pages and requested H2D bytes match.
The C2 dispatch checks decode phase and two-column split geometry. Keep
the stock route selected. A separate comparison needs the two observers
disabled, a matched long-code control and evidence for the timed route.
Confirm prefill and TTFT preservation before considering sustained prose,
agent-session and capacity/RESTORE qualification.
[Original model result](../bench/results/2026-10-15-pr6-recovery-audit/fused-moe-service-current.json).

The results merge preserves `b0511aac7` and its original native source
`1000f7a42`. The main result keeps the exact long-code decision and
individual samples. The original component, build and short-model records
remain in that commit. A source merge would change eleven inputs pinned
by the configured caller-help build. Keep that source fixed through the
caller-help comparison and defer the C2 code to its own model gates.

The next engine test uses the configured caller-help build. The closed C2
generation has no executable consumer during that comparison. The original
build audit recovers 1,338 project inputs and matches 1,481 compiler inputs,
30 link inputs, 141 objects and 13 executables. Each standalone C2 fixture
recovers 935 project inputs, 801 compiler inputs and 24 link inputs with its
original configure arguments and inherited environment. The archive records
all six results and the original source is reachable from the pushed primary
at `139436647`. Under the measurement lock, retired 2,548 files totaling
515,751,447 bytes and rechecked each receipt and the validated fallback.
Removed the finished local worktree and branch. Reopen C2 from the original
commits with a new measurement plan. The inventory excludes `record.json`;
hashes cover sorted relative paths, sizes and hashes.

| Root | Files | Bytes | Inventory SHA-256 |
| --- | ---: | ---: | --- |
| `dflash2-decode-t4-c2-native-v1` | 1,538 | 236,862,121 | `4e5e90e2957ce66b001c118d5105c6db5e813acab7fcd9e541720c6aa5a5aa74` |
| `dflash2-decode-t4-c2-shared-plan-v1` | 11 | 524,810 | `a4cfca0c9207cb187040b6d7bfce8e925d4d3327550b5f1ef788bcb62ba3a51d` |
| `dflash2-decode-t4-c2-model-v1` | 184 | 46,219,991 | `38c1a801ac4390df01648f7c146dcebe469a7143b6a702b671506bf0f1c9aa38` |
| `dflash2-decode-t4-c2-speed-v1` | 652 | 136,492,064 | `921d83c29c3d37a56b0fd3e2fee2e0289de2d085c9ed18d6e8379c5d237dcda6` |
| `q6-t4-c2-component-v1` | 57 | 40,962,430 | `c1ac7a99136e9626c4b848e09eb3d2f7f26c2aef51c8f637314e8e36baffc49e` |
| `q6-t4-c2-component-v2` | 106 | 54,690,031 | `1550ba01cc28595ff4aec5d43965f3d95dbdc8fcf9ba6c4db5505b944e248fb5` |

The first build at `8bd19a9b9` compiles and links all three named targets.
Its build audit fails because that plan omitted the existing fixture
translation units needed by the shared Gemm and MoE class-definition
census. It has no runtime evidence. The revised plan includes the
complete primary fixture target set and the T4 policy and combine tests.
The revised build at `032690088` completes 141 fresh objects and 13
executables with zero uncovered inputs. The three-way model comparison
uses this single executable with each schedule selected before startup.

The original V1 result remains recoverable at `8bd19a9b9`. Its retirement
audit matches all 1,334 materialized project files to Git and verifies
127 objects, 1,470 compiled inputs, the generated header and 39 link
inputs against the original recipe. The closed V1 root has no next
consumer. Its build, source and logs account for 1,510 files and
147,318,485 bytes, excluding `record.json`, with inventory SHA-256
`b31f90d3e58815ac2646479212d28f788ab448d700c883ed147bdbec9eb6763f`.
The V2 comparison and matched DPAS diagnostic are now closed. Its rebuild
audit matches 1,334 original project files, 141 objects, 13 executables,
1,481 compiled inputs and 30 external link inputs against the source and
recipe at `032690088`. The V3 candidate uses the same component proof and
build target set. V2 has no further execution consumer. Its 1,534
retired files totaled 236,458,958 bytes with inventory SHA-256
`2ccf8cb8df3968f50857c40eac247978b1434b6799d1c0df95e1b673d6849e0f`,
excluding the retained `record.json`. The exact V2 build, source, cache,
temporary and ownership files were retired under the measurement lock after
verifying reachability on the pushed primary, closure and matching inventory.
The original receipt and measured DFlash2 fallback were reverified afterward.

The closed V3 comparison at `2071d7722` and build at `2dac4cbf2` match the
original 1,334 source files, configuration, 1,481 compiled inputs, 30 link
inputs, 141 fresh objects and all 13 final executables. The live C2 and
caller-help campaigns and retained phase builds use other executable paths.
Retired 1,534 V3 files totaling 236,461,552 bytes under the measurement lock.
The inventory SHA-256 is
`55e322981a28dec5d06b356bd1a0edb114fea9669219bb41126c09ac31c7413b`
over sorted relative paths, sizes and hashes. The original V3 `record.json`
remains with SHA-256
`64eff76e8ea0cf1bb82c768201e6a627aba3fb2c4e44529613ebe820116ae795`.

For a copy-once control, the full CPU result slab at `T=4`, `K=10` and
`N=2560` is 409,600 bytes per layer, or 19,660,800 across 48 layers. The
6.292–6.485 GB/s large host-USM copy reference would move that payload in
3.03–3.13 ms if it sustained the same rate. At 3.057 outputs per window,
70 tok/s would request about 450 MB/s for those slabs. These calculations
cover useful result bytes. The mapped load path, small-copy throughput,
readiness waits and actual bus transactions need separate measurements.

The existing combine fixture adds a `--compare-copy` mode. Both graphs run
the same fused reduction. The control reads the mapped host rows. The
candidate first queues one 409,600-byte copy to device storage on the
ordered stream. Time the copy and synchronized graph together and keep the
existing scalar oracle, poisoned source and output-guard checks. This tests
the copy-once boundary before changing publication order. Source `c4bf3b970`
passes the SYCL fixture's C++20 `-fsyntax-only` check with oneAPI 2026.2
`icpx` and its verified CMake compiler arguments. The compiler command
database SHA-256 is `30db253a89e4ddb66374934fcec2f79d3df27ce63fb5150c83998184b9546e67`.
The component controller compiles one fixture source file and verifies the
three unchanged archives from the retained serving build against the actual
link inputs. Run traced validation first, then three independent timing
processes with alternating pairs at 4, 10 and 20 resident hits. Advance a
shape only when both launch-to-completion and publication-to-completion
medians improve in every process. The controller keeps the serving executable
unchanged. The fixture links the three verified archives and passes the traced
scalar-oracle, input-poison, invalid-list and guard checks on Arc. All three
timing processes close normally, with quiet validation and no fresh Xe fault.
The table reports candidate time divided by mapped-control time, using each
independent process's median from four alternating pairs of 512 replays.

| Resident hits per 40 rows | Launch through completion | CPU publication through completion | Component gate |
| --- | --- | --- | --- |
| 4 | 0.868 / 0.860 / 0.864 | 0.874 / 0.866 / 0.870 | Pass |
| 10 | 0.962 / 0.959 / 0.972 | 0.964 / 0.959 / 0.974 | Pass |
| 20 | 1.165 / 1.160 / 1.182 | 1.159 / 1.153 / 1.175 | Fail |

Copying 409,600 bytes on the ordered stream helps at the two tested lower hit
counts. The fixture baseline uses the opt-in fused mapped path. Count the
actual resident rows in eligible unsplit width-four verifier layers before
choosing shapes for comparison with the stock combine path. Check production
handoff dependencies and workspace cost in that comparison. Keep the mapped
arm for the tested 20-hit shape. The fixture times exclude variable token
widths and CPU expert work. Model throughput remains unmeasured.
[Original fixture](https://github.com/yqYo1/Strata/blob/4a3526351/tests/sycl/decode_moe_combine.cpp) ·
[Original controller](https://github.com/yqYo1/Strata/blob/4a3526351/bench/dflash2_decode_result_copy.py).

At `4a3526351`, the committed samples preserve all 72 timed batches. Verified
the source recipe, actual compiler and linker inputs, and executable before
retiring `dflash2-decode-result-copy-v1/{0,1,2,3,fixture-build}`. The root
receipt is unchanged. The 38 retired files occupy 12,751,098 bytes and hash
to `c5c71ca26f6af02ca27009b708c793fcdcccfb40f18ca22876c7805c639e2512`
with the sorted state-relative inventory format above.

The [resident-row census](../bench/dflash2_decode_combine_hits.py) replays the
closed 33,287-input, 11,783-output prose capture at `b28a9372b`. Verify the
captured executable, unsplit width-four setting, zero PCIe expert fraction,
zero adaptive swaps and original route/profile hashes before counting.
Reconcile CPU jobs and routed CPU rows across all widths with the captured
native totals. Count individual resident rows, including repeated expert IDs
at different token positions, once per layer of each observed width-four
window. Record only measured-shape coverage, broad bands and common shapes.
Use those counts to select a comparison against the stock combine. Rows
between the tested hit counts need their own timing evidence. The replay
covers one captured placement and workload and collects no new GPU timing.

The census at source `8bb39c78c` reconciles all 4,668,262 CPU jobs and
5,982,938 CPU routed rows. Of 6,485 windows, 985 use width four, giving
47,280 layer calls. The route payload remains pinned by SHA-256
`08dce3920dea2de8752b16cbbbaddc07e9486515dfde39264c92fa116b27926f`.

| GPU resident rows | Width-four layer calls | Share |
| --- | ---: | ---: |
| 0–3 | 33,266 | 70.360% |
| 4–10 | 12,597 | 26.643% |
| 11–19 | 1,372 | 2.902% |
| 20–40 | 45 | 0.095% |

The previous copy comparison advances the exact 4-hit and 10-hit shapes.
They cover 4,051 and 528 layer calls respectively, or 9.685% together. The
0, 1, 2, 3, 4, 5 and 10-hit shapes cover 40,594 calls (85.859%). Use these
seven shapes for matched component comparisons of the stock sequence, fused
mapped reduction and the same fused reduction after an ordered copy. Keep the
20-hit result as a measured regression boundary for copying. The census does
not establish coverage for other workloads or verifier widths.

The [stock combine comparison](../bench/dflash2_decode_result_copy.py) keeps
the prior production archives and rebuilds only the changed fixture source.
Validate all three arms with the same FP32 oracle, two CPU publications and
poisoned unused rows. Include 39 and 40 hits in correctness and invalid hit
lists for both fused arms. Under the pinned Arc settings, collect three
independent timing processes at the seven census shapes. Each process covers
all six arm orders with 512 completions per arm and order. Charge the 409,600
byte copy only to the copy-and-fuse arm. Compare the three pairs separately on
launch and CPU-publication completion time. A candidate advances at a hit
count only when it beats stock on both clocks in all three processes. The
copy-versus-mapped contrast measures the incremental copy effect. The fixture
and raw logs have one consumer through comparison closure.

All three arms pass the traced oracle and buffer checks. The three timing
processes each supply 126 valid batches and close with quiet validation and
no fresh Xe fault. Median time from CPU publication to completion is shown
per replay, aggregated across the three process medians. The last column is
the range of the three process-level ratios.

| Hits | Stock (µs) | Fused mapped (µs) | Copy and fuse (µs) | Copy and fuse / stock |
| --- | ---: | ---: | ---: | ---: |
| 0 | 178.919 | 174.259 | 143.045 | 0.799–0.805 |
| 1 | 176.211 | 171.785 | 143.112 | 0.811–0.818 |
| 2 | 173.812 | 168.862 | 143.240 | 0.821–0.824 |
| 3 | 171.345 | 166.486 | 142.347 | 0.831–0.840 |
| 4 | 168.383 | 163.930 | 142.596 | 0.841–0.861 |
| 5 | 166.168 | 160.967 | 141.876 | 0.852–0.870 |
| 10 | 152.442 | 147.781 | 141.474 | 0.926–0.935 |

Both candidates beat stock at all seven exact shapes on both clocks in each
process. Copy and fuse also beats fused mapped in all those pairs. Admit a
scoped decode candidate for the tested hit counts. The production path needs
an existing host publication boundary that can select the post operation
without extra synchronization. Check reuse of the ordinary assembled slab,
copy and completion ordering, and actual dispatch in a native run before
comparing model throughput. Component results cover only these width-four
shapes. The prior copy regression at 20 hits remains a separate result.

Weighting the fixture median differences by the seven exact census counts
gives 1.271 seconds, or 0.108 ms per emitted token for that 11,783-token
request. This is an arithmetic projection without production selection or
launch overhead. Keep CPU expert service and the GPU verifier dependency
chain as the larger optimization targets. The existing verifier loop joins
the CPU callback and outstanding expert copies before its next layer graph
launch. Use that boundary to test the copy without adding a wait. Preserve
the stock route for all other widths, placements and unmeasured hit counts.

The comparison closes at `d3f81b99a`. Verified the Git source and recipe,
691 compiler inputs, 27 linker inputs and fixture hash before retiring
`dflash2-decode-combine-stock-v1/{0,1,2,3,fixture-build}`. The 50 retired
files occupy 13,902,658 bytes. Their sorted inventory hashes to
`837f2d7f7dbeb531b37ba959b07bddc9f8e493468357a3ac88595d7a6fa6a502`.
The root receipt is unchanged.

The `--host-reduction` component in the same controller isolates an
alternative for width-four decode with an empty GPU expert plan. The stock
combine starts with one multiply, processes the other nine expert terms
with ordered FP32 FMA, then adds the shared expert on the GPU. The fixture
keeps that order with four independent AVX2 column vectors on the host. It
copies the 40,960-byte row sum and adds shared on the normal ordered queue.
Compare this path with stock and the accepted 409,600-byte full-copy/fused
arm at zero hits. The smaller copy is 368,640 bytes less per replay. At the
separate 6.29 GB/s bulk reference those bytes correspond to about 59 µs;
the actual small-copy cost, CPU read/compute cost and overlap can change
the result.

The two input publications must match the original bitwise oracle, with
host and device guard checks. Measure three process orders using 2,048
replays per batch; charge the host reduction and copy to its own arm.
Advance only if both completion clocks beat both controls in all three
processes. This is an independently authored fixture. A model route would
also need exact mapped router weights, the original rounded arithmetic,
zero resident and staged entries, and a checked completion before reuse.
Model-facing GPU branch selection and mixed-hit reduction remain separate.
The pending fixture uses the retained unchanged serving archives.

The event-query process at `65f0f927c` repeats the same work at 16.443 tok/s.
The two resident wrappers each run 64,560 times without query or clock
errors. Their wall times are 224.99 and 314.64 ms, totaling 0.216% of the
250.02-second decode. The pool-return wrapper alone accounts for 0.126%.
The second clean control at `e0cb8fc25` closes the bracket at 16.666 tok/s.
All four processes match the original work, including 4,111 emitted tokens
and 2,767 accepted drafts out of 2,863 offered, and close without fresh Xe
faults. The two clean controls have a median of 16.681 tok/s. Caller-ledger
latency increases by 0.10–0.28% and event-query latency by 1.36–1.54% against
those controls. Both observations pass their 10% overhead gate. Prioritize
the CPU expert work and the GPU dependency chain over the resident query
wrappers. The measured intervals still leave physical memory traffic and
GPU resource saturation unresolved.

The opt-in resident epilogue candidate at `c15d9f05a` combines the SwiGLU
and Q8_1 packing submissions only in native width-four decode resident
segments. The current resident-row census puts 70.36% of one captured
prose workload's width-four layers at zero to three resident rows. The
candidate keeps scratch size, allocation ownership, group sizes and the
stock prompt and PCIe selections. It reuses the existing Q8_1 block
encoding and rounds in the same expression order. Separate compilation
and fusion can still affect the numerical result.

The source review led to `c9f371f71`, which preserves the existing generic
quantizer body byte-for-byte and restricts the opt-in decode call to IQ2_S
Gate/Up, IQ4_NL Down and FF=640, the graph fixture's actual shape. The research
report's FF=768 proposal remains outside this comparison. The implementation
and fixture use this fork's own kernel and scratch contract.

The [component controller](https://github.com/yqYo1/Strata/blob/c53555f8c/bench/dflash2_resident_swiglu_q81.py) recovers
the exact retained primary sources and recipe. It overlays the matching
header, kernel and fixture preimages and adds only the explicit SYCL test
target from `d7830d745`. The model dispatcher stays at the original primary
source. A coherent build regenerates all header-dependent objects and
preserves the existing validated fallback.

First run 133 eager bitwise cases with parameter validation and tracing.
They check packed bytes, Down outputs and scratch/output guards across seven
format pairs, sparse and full 40-row plans, two-to-four rows per expert and
a zero activation. Replayed graph parity checks 48 distinct layer weight
addresses with the intended quantized format pair at zero to five and ten
resident rows. Three independent timing processes compare five pairs of
completed host-observed graph replays per shape with equal repeat counts.
Each batch must reach 10 ms and the empty host clock plus idle wait must
cost at most 1% of the measured batch. For advancement require a lower
median fused/separate ratio at each positive row count and preservation
at zero in every process. Actual dispatch and model clocks have separate
gates.

The component at source `c9f371f71` passes all 133 eager bitwise cases and
all seven graph parity cases. Three independent timing processes provide all
105 eligible pairs, and all five fixture processes close normally with
quiet validation and no fresh Xe fault. These are completed graph replay
times for the isolated epilogue fixture on Arc B570.

| Resident rows | Fused/separate median-time ratio range across processes |
| ---: | ---: |
| 0 | 0.98945–0.99704 |
| 1 | 0.99166–1.00296 |
| 2 | 0.99358–1.00374 |
| 3 | 0.99386–0.99464 |
| 4 | 0.99521–0.99675 |
| 5 | 0.99587–0.99598 |
| 10 | 0.99741–0.99832 |

One process is slower at one and two resident rows. The declared performance
gate fails and this version closes at the component stage. Keep the exact
source projection, five process identities and 105 paired samples in the
Git record. The separate `dflash2_resident_swiglu_q81_component_v1` result
provides the individual timings and original decision.

After committing the closed result at `0c4643811`, verify the 1,327 Git
sources, original recipe, 1,476 compiler inputs, 30 linker inputs and final
executables. The five closed process records and all 105 paired timings
match the original captures. Retired `build,cache,component,owned,
ownership.json,source,tmp` under `dflash2-resident-swiglu-q81-native-v1`
with the measurement lock held. The 1,566 files total 265,727,078 bytes.
The sorted file inventory SHA-256 is
`843400a6d59a542f4d82f36cbf5af029e16f74d8e6d5e3276be91afbcd331fd3`.
The root receipt remains at SHA-256
`c9d0625094a802a91ed21b158a682f60fad8954ee8c706f33b485452c1e4136b`.

### Resident decode Gate/Up launch grid

For the IQ2_S/IQ4_NL width-four resident shape, the Gate/Up SPMD kernel
launches one 128-item workgroup for each of 1,280 output rows and each of
40 group slots. The device count exits unused workgroups after launch.
The ESIMD Gate/Up shortcut rejects entry capacities above 16. The earlier
zero-row epilogue control takes about 3.0–3.2 ms for 48 completed graph
calls even with no routed expert arithmetic. The clock covers the complete
fixture, including Down, and does not attribute time to individual kernels.

The isolated source at `0cf646c97` adds a resident-decode-only Gate/Up
entry with grids of 2, 4 and 8 groups. Each workgroup traverses its assigned
expert groups in strides, preserving the per-expert reduction order and
the local-memory barrier before reuse. The corresponding Gate/Up launch
counts are 2,560, 5,120 and 10,240 workgroups. The IQ3_S pack has 15 of its
48 layers in this exact format pair. Keep the original dispatcher selected
while checking the component on the recovered primary build.

First check the new entry in 54 eager and 21 graph parity comparisons.
Compare all live scratch bytes, Down outputs and allocation canaries,
including empty and sparse plans, mixed group sizes and 39/40 groups.
The replay cases change the published plan within a single capture.
For each grid, measure three independent processes against the original
40-slot launch at 0, 1, 2, 3, 4, 5 and 10 rows. Use the same 48 layer
addresses, five alternating pairs per shape and an equal repeat count
within each pair. Require at least 10 ms per batch and at most 1% idle
timer overhead. To advance a fixed grid, require a lower median for each
0–5-row shape and preservation at 10 in every process. Preserve each
grid's outcome. Actual dispatch coverage, larger-shape throughput,
graph startup cost and model performance need their own checks.

Replay the sealed prose route at `b28a9372b` using the original
resident mask and expert manifest. In its 985 width-four windows, the
15 IQ2_S/IQ4_NL layers contribute 14,775 calls. There are 4,429 zero-group
calls, 5,774 calls with multiple rows for one expert, and only five with
more than ten distinct resident groups. A further distinction matters
for the actual dispatch: 533 calls have more than ten resident rows.
The singleton and empty timing shapes cover 8,964 exact calls. Among
multi-row calls the most frequent shapes are group sizes `[2,1]`, `[2]`
and `[2,1,1]` with 856, 776 and 453 calls. If a bounded grid advances,
time those shapes before using singleton replay measurements to price
the model path. These counts describe one captured route.

The closed `dflash2_resident_gate_grid_component_v1` comparison uses
`0cf646c97` on the coherent primary fixture build. All 54 eager and 21
capture-replay comparisons match exactly. All nine timing processes
close with 315 eligible pairs and no fresh Xe fault. All three grids
pass the predeclared gate. Each range below covers the three independent
process medians for that grid and shape, as bounded/stock wall time.

| Grid | Empty | 1 row | 5 rows | 10 rows |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.439–0.440 | 0.655–0.663 | 0.805–0.805 | 0.842–0.857 |
| 4 | 0.467–0.484 | 0.657–0.672 | 0.833–0.833 | 0.861–0.867 |
| 8 | 0.527–0.538 | 0.677–0.703 | 0.848–0.848 | 0.896–0.901 |

The trace has 4,429/2,582/1,201/494/190/68/0 calls at the seven measured
row counts (0/1/2/3/4/5/10), with at most one row per expert.
For each process, divide the median paired saved batch time by replay count
and 48 layer calls, then weight by those counts. The sums are 307–309 ms
for grid 2, 297–303 ms for grid 4 and 265–278 ms for grid 8 over the 985
captured width-four windows. This is a fixture-work estimate before
whole-model scheduling, CPU overlap and bank contention. Multi-row calls
are unpriced. The next comparison should include the common multi-row
shapes and the observed tail at 12 groups or 27 rows. Keep the production
dispatch unchanged through that comparison.

At the `52bbe459a` result boundary, the original fixture source is reachable
from the pushed primary branch through `ed8ccbce8`. The retirement check
recovers recipe source `d7c750461`, verifies 1,476 compiler inputs, the linked
files and executables, and reconciles every raw timing and owner receipt with
the committed comparison. Retired `build`, `cache`, `component`, `owned`,
`ownership.json`, `source` and `tmp` under `dflash2-resident-gate-grid-native-v1`
with the measurement lock held. The 1,605 files occupied 288,989,706 bytes
with sorted inventory
SHA-256 `9a975a8734ac02a99b7b1bdbb993aeb1a396450dfd2dfd9b47ab9929fd95cd17`.
Retain the compact root receipt at SHA-256
`2df9e9a6da5a71268b16b3947eb04d13638e7daba95043ee128a42fba9b61dee`.

The mixed-row fixture at `7882d70a4` adds six frequently observed plans
and two tail plans from the same immutable route. Each expert receives
distinct token indices within a group. It preserves the tested kernel
source, 48 independent layer addresses and the active model dispatcher.
Require 54 eager and 24 capture-replay exact comparisons, then run three
independent processes per grid with five alternating pairs per shape and
the same timing floor and idle-overhead cap. Require a strictly lower
paired median at each of the six frequent shapes and preservation at the
12-group and 27-row tails in each process. This component runs before any
model routing change. Confirm decode separately from the dedicated prefill
path during a subsequent model comparison.

The first mixed-row comparison closes `dflash2_resident_gate_grid_shapes_component_v1`
with 54 eager and 24 replay exact matches. The first timing process stops
on grid 4, shape `[2,1]`, pair 0 with four replays. Completed batches are
25.802200 ms stock and 19.370440 ms bounded. The seven empty checks have a
maximum of 0.251914 ms, or 1.3005% of the shorter batch. The 1% limit
rejects the pair and no timing result is eligible. Both process sessions
close and the fault checks report no fresh Xe fault. Retain this outcome.
For a new comparison, raise the completed-batch floor and leave the
paired plan, workgroup candidates and 1% overhead limit in place.

The first mixed-row source is recoverable from pushed `feature/sycl` at
`6b826bcf7`. Retirement verified recipe `b3d8e9c04`, 1,476 compiler inputs,
the linked files and executable, both process receipts and the failed timing
line. The SHA-256 of the failed process's stdout is
`360b03614440f462f001864f1bc0f1804f407a90b0192a80c9dbc470e5923514`.
Retired `build`, `cache`, `component`, `owned`, `ownership.json`, `source`
and `tmp` under `dflash2-resident-gate-grid-shapes-native-v1`. The 1,541 files
occupied 250,787,878 bytes with sorted inventory SHA-256
`253f386fa811d76211f7617cdffa3f8c75c76379d1ef8e83619c718b4fd6f133`.
Retain `record.json` at SHA-256
`6bdcfeb2ab00a7320fc71dc912cecda94ee5f718465ae9a463e36e3bcb12f41b`.

The retry at fixture source `0ebf5dce1` takes a 100 ms batch floor in
its committed command. Calibrate completed batches to 125 ms to allow for
clock recovery within the same process. Each measured pair still has to
clear 100 ms and its seven empty checks stay subject to the 1% cap. Repeat
all 78 parity checks and keep the same eight shapes, five alternating
pairs and independent process order. Preserve the first ineligible timing
line on any new clock failure. The production implementation and speed
selection criteria are identical to the original mixed-row plan.

The longer-batch comparison at `dflash2_resident_gate_grid_shapes_component_v2`
passes 54 eager and 24 replay exact checks. All nine timing processes
close normally with 360 eligible pairs, a shortest measured batch of
136.111014 ms, at most 0.004912% relative idle-clock cost and no fresh Xe
faults. All three grids meet the predeclared speed criteria. Ranges are
the paired bounded/stock medians across three independent processes.

| Grid | `[2,1]` | `[2]` | 12-group tail | 27-row tail |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 0.750–0.752 | 0.698–0.702 | 0.903–0.903 | 0.925–0.925 |
| 4 | 0.750–0.752 | 0.698–0.711 | 0.896–0.897 | 0.915–0.917 |
| 8 | 0.777–0.778 | 0.725–0.745 | 0.917–0.919 | 0.934–0.934 |

Weighting paired deltas by the 2,803 matching multi-row calls adds about
94/91/83 ms of isolated savings for grids 2/4/8 to the corresponding
empty and singleton estimates. Across the 985 captured width-four windows,
the combined ranges are about 401–403, 387–395 and 347–361 ms. The estimate
covers 11,767 of 14,775 calls for IQ2_S/IQ4_NL and prices fixture work before
overlap. Select grid 2 for one model comparison, including measured
dispatch, capture cost and exposed caller time. Keep the existing prompt,
single-token and PCIe projection paths. No model speed is inferred from
these fixture intervals.

The model selector at `4d70f1229` is a separate diff in `Verifier::record_window`.
Applying and reversing that diff on exact source `968e71988` preserves its
other verifier code byte for byte. Use one executable with
`STRATA_SYCL_DFLASH2_RESIDENT_GATE_GRID=0` or `2` set at process launch.
Compare captured eligible and bounded call counts. Selection is restricted
to the unsplit four-token DFlash2 decode resident graph with IQ2_S/IQ4_NL,
2560 input and 640 intermediate dimensions. The selector remains a model
comparison candidate until native route, teardown and sustained timing
checks pass.

The model build at `278e1a27b` verifies 1,476 compiler inputs and the
engine SHA-256 `80b1737097011722a8c05ce11681cf454b690d6a5b3c8590f7878f37a0e0dfa7`.
The short comparison uses the same 82 thinking-enabled inputs and 32
outputs in both processes. The output-ID hashes match, and both accept
23 of 23 drafts. The finalized width-four decode graph reports 15 eligible
layers with zero bounded calls in the stock arm and 15 in the candidate.
Prompt widths one and four and decode widths one and two stay on their
existing paths. Both owners close normally with quiet parameter validation
and no fresh Xe fault. See `dflash2_resident_gate_grid_admission_v1`.

The closed short checks have no raw-output consumer after reconciliation
against `25d5e48a0`. Retired `0` and `2` under
`dflash2-resident-gate-grid-admission-v1`. The 92 files totaled 23,132,596 bytes
with sorted inventory SHA-256
`e6aed6c570f2240ea890642b21e2f8a71fa80c99f548df1aacc4f21ffcac1dda`.
Keep `record.json` at SHA-256
`2e97cd7f433d1b96c608e7215c1776698e2e32ab4d30c9907c1e04a17627ec8a`.

The clean model diagnostic uses the pinned 96,204-input regular-code body
from the split-prefill continuation suite and two independent process
pairs in the order `0,2,2,0`. Require the same executable and the actual
finalized dispatch in both arms. Record first long-request prefill, client
TTFT, graph capture times and sustained decode independently. Assess the
relative decode times with matched input, route, draft and expert work.
Any repeated gain leaves the broader adoption gates open.

The four-process comparison closes at `f3dc50a9e`. Each process reads
96,204 fresh tokens and emits 3,195 including thinking, with 2,173 of 2,248
drafts accepted. Output and reasoning hashes, expert work and the prefill
route match across both pairs. All four owners close normally with no fresh
Xe fault. Rates are stock followed by the two-group candidate.

| Process pair | Prefill (tok/s) | Client TTFT (s) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Stock then candidate | 912.099 / 909.393 | 106.948 / 107.136 | 14.949 / 15.034 |
| Candidate then stock | 911.959 / 913.567 | 107.079 / 106.647 | 14.861 / 15.013 |

Decode-time ratios are 0.994406 and 0.989929, with a geometric mean of
0.992165. The diagnostic repeatability gate passes. The prefill and TTFT
changes have mixed directions. Keep the exact grid executable for the next
matched serving check with the pinned agent session and a separate sustained
workload targeting weak draft acceptance. Complete the physical-context and
live RESTORE checks before the separate prefill preservation check. Review
this generation at the next failed gate or the adoption decision before
building the empty-resident variant. The default route remains stock.

The [same-build qualification controller](https://github.com/yqYo1/Strata/blob/4034b06d6/bench/dflash2_resident_gate_grid_qualification.py)
binds the successful diagnostic to the existing physical-context and live
RESTORE fixtures. The host transfer and extent checks, 16 Arc DFlash2 tap
cases and 113 Arc snapshot checks pass at `ea8c5c70b`. The standalone
16,385-input handoff at `51cc61361` batches 16,384 rows, matches all four
reference output IDs and closes without a fresh Xe fault. The full test
at `da4f4c414` consumes all 262,144 tokens with zero output. It batches
122,880 rows in VRAM and 139,263 in host RAM in mode 2, then commits the
last slot with checked wait and drain. Native ownership and final model
hashes pass with no fresh Xe fault.

Live RESTORE closes on the same executable at `99042eadb`. After a switch
to an unrelated 33-token conversation, the two processes restore 32,769
or 253,919 cached tokens and read 8,209 fresh tokens. The final extents are
40,978 and 262,128. Both cases match the pinned snapshot and state
checks, generate one output token, close normally without a fresh Xe
fault, and match the final model asset hashes. These are correctness
checks with validation enabled.

The [same-binary agent comparison](https://github.com/yqYo1/Strata/commit/4034b06d6)
closes all six independent processes with matched work, normal exits and zero
fresh Xe faults. Stock and two-group follow-up medians are 12.656 / 12.052,
12.483 / 12.262 and 12.517 / 12.358 tok/s in the three planned pairs. The
paired geometric candidate-to-stock ratios are 0.973841 for follow-up decode,
1.001504 for agent prefill time and 1.001065 for follow-up TTFT. The candidate
fails the agent preservation gate. Keep the stock route. The nominal 32K
prompt reads 32,089 tokens in each process and remains a shorter diagnostic.
The 96K diagnostic improvement, the full physical fill and both live RESTORE
checks remain valid at their original scopes. The original candidate source
is preserved in the primary history at `3570b9d5b`.

The retirement audit on pushed `3570b9d5b` recovered 1,327 original native
files and the exact projected recipe, matched 1,476 compiler inputs and all
12 targets, and compared the six closed process receipts with `4034b06d6`.
The resolved comparison has no next binary or raw-output consumer. Keep the
primary fallback and both compact root records. The inventoried paths below
were hash-checked again, removed and verified absent. The six closed experiment
controllers are recoverable from `4034b06d6`.

| Root | Paths | Files | Bytes | Sorted inventory SHA-256 | Retained record SHA-256 |
| --- | --- | ---: | ---: | --- | --- |
| `dflash2-resident-gate-grid-model-native-v1` | `build`, `cache`, `owned`, `ownership.json`, `source`, `tmp` | 1525 | 235696789 | `d0efffaa696f21703a6968f43dd7a3d2d34c71fe93d91b25225524923721ee15` | `0687e9f2b67b7b8c4ba8af0f889dfd8a84cf8fedc6220b720a971cf6517cb1a3` |
| `dflash2-resident-gate-grid-agent-v1` | `0` through `5`, `host` | 436 | 91055786 | `83a7353da6f9a61830b9d53d623119a46b1ebd21bb9403a5ad47b3a0bc1c490a` | `60b1ba48fc2cc370215afc50260c225768e5872a313499dc006f92907e956ab6` |

Reconciled the four native and client receipts with `f3dc50a9e` and checked
terminal ownership. The next qualification consumes the exact build and the
committed result. Retired `0`, `1`, `2`, `3` and `host` under
`dflash2-resident-gate-grid-continuation-v1`. The 292 files totaled 60,387,275
bytes with sorted inventory SHA-256
`75043658e42cef03701e0175a3d1fce4b4fb12d0e4825ebdf510b144f7e43552`.
Retain `record.json` at SHA-256
`211941f99adf233c0ec854bb9e87aae636cfc5616a92ae6d202a26f691efa008`.

The mixed-row fixture at `5c1311d72` has ended. Its original source is
reachable from pushed `feature/sycl` at `5b8233b75`. Recover recipe
`d89c348ad` and verify the 1,476 compiler inputs, linked files, executable
and all 360 eligible pairs against the original receipts. Retired `build`,
`cache`, `component`, `owned`, `ownership.json`, `source` and `tmp` under
`dflash2-resident-gate-grid-shapes-native-v2`. The 1,605 files occupied
289,211,373 bytes with sorted inventory SHA-256
`3937f00e229ed0cdf9a5b33fe06782857719af301c185c65559e59d650a5507d`.
Preserve `record.json` at SHA-256
`5c07ab4a7021384ec410df570d2cfd7425ea7b00d28b8ad1755b35c5f9b0b68f`.

On retained model source `968e71988`, the CPU expert planner writes the
resident group and entry counts before calling `Verifier::publish_plan`.
That callback directly enters `Verifier::launch_work` on the publishing
host thread for the SYCL overlap route. The no-callback path fills both
counts with zero before its fallback call. This resolves the availability
of the count for an independent empty-plan experiment without a new device
readback. A separate capture could omit the expert projection when both
counts are zero while preserving the shared expert, device plan copy, and
existing completion event. Compare total capture/setup cost, graph memory,
and caller-wall time after CPU overlap before preferring that approach to
the fixed grid. Keep the normal graph for nonempty plans and verify every
graph is retired before changing the published storage generation.

Replay the same sealed prose route and unchanged stock resident masks over
all 6,485 windows. Count each target layer once per window. Empty/all
resident plans in the earlier and later halves are shown separately.

| Verifier width | Earlier half | Later half |
| ---: | ---: | ---: |
| 1 | 38,570 / 74,976 | 30,840 / 46,608 |
| 2 | 20,849 / 46,800 | 26,103 / 48,576 |
| 3 | 5,715 / 18,288 | 12,097 / 28,752 |
| 4 | 3,681 / 15,552 | 8,427 / 31,728 |

Across formats, 146,282 of 311,280 plans are empty in this request. Width
four alone contributes 12,108 empty plans, including the 4,429 in the
IQ2_S/IQ4_NL slice. The count supports evaluating a format-independent
empty branch separately from the fixed-grid kernel. It measures routing
incidence. Capture cost, CPU overlap and saved model time remain open.
On this captured request, emitting the observed 11,783 tokens at 70 tok/s
would take 168.33 seconds versus the observed 1,151.62 seconds. With all
other work fixed, the first width-four trial's 4,429 empty calls would need
to save 222.0 ms of elapsed time apiece to close that gap. Even extending
to all 146,282 empty plans would require 6.72 ms per call. Widths one and
two account for 116,362 empty plans and would need 8.45 ms each if they
alone covered the gap. These are required savings for this observed trace;
the capture time includes its observer and the counts cover a single route.
Use the isolated width-four trial to decide whether the bypass gives a
repeatable decode gain. Use the width clocks and graph spans to decide
which narrow verifier work and waits to attack next. Those graph gaps can
include the resident and shared graphs plus CPU work. Price the bypass from
its own matched comparison before attributing a gap to empty resident work.

The retained-source audit resolves the event-wrapper gap for a separate
empty-plan trial. `Verifier::launch_work` binds `work_done_` to the chosen
graph's submission event. The compatibility submitter tracks prior work per
executable, while both graph variants and the following layer use the same
explicit in-order queue. An unsuccessful launch is checked before the next
layer. `cudaGraphExecDestroy` waits for the handle's last event, and verifier
head detach drains its owner queues before clearing graph families. A new
family would need to participate in both normal and partial-capture cleanup.

The planner publishes the resident group count in `counts[0]`, total GPU
entries in `counts[1]`, and staged groups in `counts[2]`. Require all three
zero for the first trial. With a zero GPU-entry count, the mapped combine
reads only CPU parts and shared output, and the ordinary add exits before
reading the resident output. Keep the plan copy and shared expert execution.
Use an empty–nonempty–empty replay sequence on the same allocation to test
stale-row exclusion and checked retirement before timing. Direct wall-clock
evidence and graph-memory charges remain required.

Run the first empty-plan comparison on the retained width-four decode
path, restricted to the 15 IQ2_S/IQ4_NL layers used by the grid trial.
The control submits the existing resident graph. The candidate captures
an additional shared-and-plan-copy graph and selects it only for the
three zero counts. Keep the stock graph for all other plans. Use the same
host publication, completion event and combine in both arms. Alternate
empty, nonempty and empty plans on the same storage, including a nonempty
plan with staged work. Compare checked outputs after completion, test
partial-capture cleanup, and measure both the completed replay interval
and the extra capture time and allocation. The primary long route has
reported zero free MiB at width-four capture, so verify actual allocation
and replay headroom before any model trial. Charge extra capture against
the savings across the 4,429 observed empty calls, with overlap measured
separately. Any trial combining the empty graph with the bounded grid
depends on the two isolated results.

The candidate's first checks use stock projections on nonempty plans.
The exact retained-engine source is `1fbd9f250`, with the build and initial
fixture recipe at `e6976df47` in the `feature/sycl` history. Selection,
publication and real-queue retirement are the first gates. Short real-model
admission compares outputs and verifies completed width-four graph submissions
and bypass counts with the audit enabled in both arms. The short-admission
controller is pinned at `aa24f0229`. Start building after the sweep's last
named executable consumer closes and the extra build slot is available.
The sustained controller on the same branch compares two clean and two
audited pairs on the pinned 96,204-token thinking-on code workload. Bound
the audit's warmup contribution by the completed warmup outputs and the
15 eligible layers before crediting bypasses to sustained decode. Compare
audit-on and audit-off for each selector, check matched work, and retain
prefill, TTFT, graph setup and decode clocks separately. Confirm a repeated
clean decode gain before broader model qualification.
[Sustained comparison controller](https://github.com/yqYo1/Strata/commit/c8f8fed7e).

### Decode worker instrumentation on the a347 build

The current a347 engine, built from `221e95e9ad890383deb418d0a865ee32c99168b6`,
already has `STRATA_CPU_SERVICE_PROFILE:BOOL=ON`. Its compiled `pool.cpp` and
`pool.hpp` match the producers in `verify_window_cpu_service_overhead_v1`.
The existing `STRATA_CPU_SERVICE=1` startup setting can therefore expose the
CPU pool's GU/Down and other leaf wall/thread-CPU clocks without a new native
build. The fresh current-engine collection below now qualifies its observer cost.
The older overhead result bounds only its original incremental observer cost;
it does not transfer that bound to a347 or establish RAM/arithmetic saturation.
The dense-DPAS official comparison is now closed. The source-prepared
`tools/sycl/profile_q6_cpu_leaves.py` defines six fresh observer-off/on,
on/off, off/on processes on its dense1/head2/backing0 decode candidate. It uses
the official four warmups and unchanged full thinking-enabled long-code task,
with at least32K fresh input,1K generated tokens and an answer; it does not
replace answer eligibility with a truncated thinking prefix. Only the startup
leaf flag differs. Current reader/controller controls and frontend probes must
pass before model execution. Matching work/output hashes and all three
per-token latency ratios within1.05 qualify the incremental observer cost only.
The new admission verifies the original native inputs, five ELFs and complete
compiler/link census, separately from this noncompiled observer. It consumes
the closed comparison evidence, without rerunning its historical V1 raw reader
or changing the original failure or adoption status. V3 is closed with all six
processes normally0, quiet validation, closed owners, no fresh fault and all15
final model-asset hashes. Each long request has33208fresh/4923generated tokens,
4419offered/3451accepted drafts and identical aggregate work/output hashes.
The three on/off per-token decode-latency ratios are
1.009036828/1.007815412/1.007968429 (geometric mean1.008273410), passing the
predeclared1.05cost limit in every pair. This qualifies the incremental leaf
observer cost, not clean speed or inference adoption.

The three observed long requests each execute1254500CPU expert jobs and
1450668CPU entries on six threads. GU occupies67.78..67.88% of concurrent
leaf CPU time, Down31.93..32.03%, and hidden quantization about0.19%.
NT1 accounts for86.7825% of CPU job count. The repeated top GU CPU bins are
GU18/Down20/NT1, GU21/Down20/NT1 and GU22/Down20/NT1; their ordering below
the leading bin varies. Concurrent leaf CPU totals span515.93..517.17s;
they include memory stalls and are not additive wall critical path or a
measurement of physical RAM/PCIe traffic. These results prioritize the GU
working set and a smaller-resident-KV/larger-expert-cache comparison, while
actual hardware saturation remains unknown. Follow `q6_dense_cpu_leaves_v3`
in the compact result for every sample and the selected operation/bin totals.
V1's prelaunch
artifact-reader lookup and V2's end-gate/client-journal ordering failures remain
failed in their original records. The end gate precedes client result append:
bind four warmups before begin, and all five client/native leaf records after
normal exit. Source4353b487f passes15CPU controls, including this ordering, and
the actual failed-V2 long window passes the unchanged BF16/head/IQ3 route checks
and new dense-C4 reader offline. The prospective fresh cohort is V3; no failed
sample is relabeled as eligible speed. Keep
leaf CPU time separate from completion polling and nested pool/wait intervals.
Test physical counter collection separately before making a RAM-bandwidth claim.

### KV and expert-cache capacity candidate

The current1256-slot per-layer cache requests2,575,206,400device-arena bytes
(2.39835GiB), including256-byte slot alignment. This is source-derived capacity,
consistent with the startup's rounded2.40GiB, not physical VRAM traffic or the
allocator's internal overhead. The frozen `native_experts.txt` has SHA256
`d9ac2dfa3ee63c55c9c6a6db26f72da0cec0ee41733f007e5cbbbba71617aa5d`.
All48layer payload sizes are multiples of256; their sum is98,227,200bytes,
and the final layer uses2,662,400bytes per slot. For N slots, the existing
`per_layer_slot_sizes` gives every layer floor(N/48) slots and gives the entire
remainder to the last layer. The arena therefore requests
`floor(N/48)*98227200 + (N%48)*2662400` bytes.

| Slots | Requested device-arena bytes | GiB |
| --- | ---: | ---: |
|1256|2,575,206,400|2.39835|
|1488|3,045,043,200|2.83592|
|1536|3,143,270,400|2.92740|
|1632|3,339,724,800|3.11036|

For this model's12QSA layers, INT8 K/V payload is12,672bytes per logical cell.
131072/65536/49152resident cells reserve1,660,944,384/830,472,192/622,854,144
payload bytes. A smaller resident window also needs full-context host backing,
residency maps and a full-logical-range prefill staging pool; indexer/RoPE and
other session buffers still depend on logical context. Payload savings alone
do not establish net headroom or allocation admission. Keep262144logical
capacity and its full-fill/tail/RESTORE/handoff requirements in the proposed
residency experiment; do not reduce logical capacity to manufacture headroom.

The compiled native221e QSA16 preflight rejects mode1 main KV before request
submission. The new source adds an opt-in `STRATA_SYCL_PREFILL_QSA_STREAM=1`
route alongside the existing
native16/QSA selectors. Default mode0 retains its original producer. The new
producer quantizes BF16 K/V once on the GPU, publishing the same INT8 codes
and FP16 scales to registered Host storage, full-logical-range Device staging
and valid resident slots. Missing/invalid resident pages do not suppress the
two complete mirrors. Each writable view, input and page table is checked for
extent, domain and aliases before submission. Stage attention uses
`{n_pages,n_pages}`; resident attention keeps `{n_pages,n_slots}`. All ten
typed attention selections use the actual owner extent. Every QSA layer is
preflighted before the request submits work. Decode kernels and dispatch stay
unchanged; the shared Allocation lifetime changes need regression qualification.

The Host registry is distinct from the existing Device-only registry, retaining
the owning Runtime across Allocation moves. Runtime device selection requires
`usm_host_allocations`; `malloc_host` and the consuming queue share its context
and device. This matches the [SYCL USM accessibility contract](https://registry.khronos.org/SYCL/specs/sycl-2020/html/sycl-2020.html#_unified_shared_memory_usm).
Inputs/maps/owners must live through completion; CPU access waits for checked
completion. Production mode1 backing in `layer.cpp` comes from the registered
Host allocator through `cudaHostAlloc`/`cudaHostGetDevicePointer`, rather than
ordinary pageable memory. No foreign pointer is admitted merely by its USM kind.

The tests in `tests/sycl/qsa_native16.cpp` add Host-domain/move/retirement
refusals, three-store dyadic numerical and nonfinite/underflow/overflow checks,
missing/invalid resident maps, page tails, padding, aliases and short owners.
The default small screen preserves the resident tests. Separate
`sycl_native16_qsa_test --streamed-full-extent` fills all262144logical cells in
32chunks, overwrites the final cell and compares both full mirrors and the
first/last resident pages against an independent component oracle. The test
reads Host data directly only after checked completion. Its CMake target links
the actual producer TU and Runtime with the production strict arithmetic flags,
without building the entire engine. This is not an attention/model/RESTORE or
performance qualification, nor an identical-generated-text requirement.

At native source `7067084897574ad727bae6d93ca3a4726ea6e00c`,the supervised
five-TU component build passes24host compiler-census controls and records
724compiler inputs/24external links/zero uncovered inputs. Its executable
SHA256 is `dcc3097facc58b9603f5662709e97176746a13ac0e0a8ab0f1378a257f974cf2`.
The small traced/parameter-validated fixture and the separate262144-cell
producer fixture both pass on this Arc B570:normal0,closed owners,quiet
parameter warnings,unchanged boot and no fresh driver faults. Both use the
qualified runtime safety environment and pre-main loader probe;ordinary
provider teardown remains unqualified. Follow `qsa16_stream_components_v1`
in the compact committed results. No model or speed is measured by these tests.
Preserve the552b prefill fallback and a347 current decode reference. Retire
the temporary component build before a fresh engine generation after exact
source/recipe recovery;keep only the compact evidence required by that build.
Typed staged attention,whole-model physical262144/RESTORE/handoff and matched
PP/TG/TTFT are separate remaining gates before a cache-residency choice. No
resident size/cache count is selected from payload arithmetic alone. The
current full-engine source basis remains native221e95e9ad890383deb418d0a865ee32c99168b6;
The unchanged `expert_slot_sizes.hpp`, `expert_cache.cpp`, `layer.cpp` and
`session.cpp` supply the capacity arithmetic above. The new QSA16 prefill route
does not alone qualify attention/model execution;the bounded model result below
now supplies that separate route evidence.
Source and component evidence are merged into the pushed permanent
`feature/sycl` at `340ea79f9fe0914383643efaf0148da4fd5e4b19`. Every original
measured child commit remains reachable there;the completed
`experiment/qsa16-streamed-prefill` remote/local branch and worktree are removed.
The prospective `check_qsa16_stream.py engine-*` build reuses the a347
compiler/SDK recipe,requires exact original producer/Runtime/fixture bytes
and a complete full-engine census,and inherits no model qualification.
That full candidate now builds at source
`b9aa9c4dea9ca512ed20731fc81d805a1a695c2c`,engine SHA256
`1e598e8e6f04c4bf2e65fb295fb7c9fea9d66406084d612c7d7cda8744ddf391`.
Its closed `qsa16_stream_model_native_v2` build records128TUs,
1462compiler inputs,one generated input,29external links and zero uncovered
inputs,plus four same-build ownership/submission/retirement/policy fixtures.
V1 closed after successful configuration,before native compilation,to replace
full public parser arrays with a count/hash summary;its temporary configuration
is retired. V2 retains the exact original producer/Runtime/test bytes.
`qsa16_stream_model_device_v1` now closes all five prerequisite stages:
50CPU controls,11native refusals,the phase/shape policy,unchanged selected
head-module structure,10submission cases,16phase-cache windows,and fresh real
head0/head2 processes with backing0. Both head modes pass four numerical cases,
two retire/overwrite/restore cycles and12graph replays;head2 also passes eight
partial-column cases. All native processes exit0with closed owners,quiet
validation,unchanged boot and no fresh fault. At the closed four-stage boundary,
controller source`54e1f9ffaff3fbf54d1fa240db3e00aae5381981`adds exact seed-recipe
equality and12CPU controls before head2. The actual recipe matches;the original
observer's missing equality predicate and original results remain recorded.
No engine/fixture is rebuilt or relabelled. These prerequisites alone do not
qualify an actual typed-attention model route,whole-model physical262144/
RESTORE,task behavior or matched PP/TG/TTFT.
The first actual`qsa16_stream_model_entry_v1`is **failed**,with normal native
exit0,closed owners and no fresh fault. All32769/82/32769thinking requests
produce32tokens,but the planner selects4096chunks despite the8192argument;
the frozen actual-route predicate rejects that result. READY reports262144
logical cells,20480resident cells,1256expert slots and1206MiB free. Each long
entry borrows704slots,keeps all32768BF16residual rows on GPU(671088640bytes)
and allocates1363148800bytes for the layer cache. The full logical INT8 stage
adds276824064bytes to the shared scratch loan. Existing`STRATA_KV_STAGE_OWN=1`
allocates that stage separately. Do not
relax V1's predicate or label its4096execution a successful8192admission.
Final full model hashes were not reached after that rejection. Physical full
context,RESTORE,numerical/task and clean speed remain separate gates.

The separate`qsa16_stream_model_entry_v2`at controller source
`48e4a5e02f15b48b5f75a91e341bca4dc3dc53f9`now **passes** with that own-stage
setting and the same native source/five ELFs. The full20-field INFO reader
passes two valid and13corrupt host cases,including duplicates and extra fields.
Actual READY retains262144logical/20480resident cells,1256expert slots and
reports942MiB free. Both32769-token thinking prompts run8192chunks,borrowing
1124slots while retaining132,with all32768BF16residual rows on GPU and the
same1363148800-byte layer cache. The intervening82-token prompt still uses
decode placement. All three produce32tokens;two head retire/restore cycles
and33live decode-C4replays pass. Native exit is0,all owners close,validation
is quiet,boot unchanged,no fresh fault,and all15final model hashes match.
This qualifies the bounded actual mode1route/handoff. Numerical/task quality
and physical262144fill/tails/RESTORE remain open.

The separate clean`qsa16_stream_prefill_baseline_v2`now closes at controller
source`5e9c1f85715b862ac76f1ab8ca216d847ba6f67f`,using the same b9aa/1e598
native generation. Four thinking-on`bench.sh`exact32769-input requests each
produce24tokens with zero reuse. First measured PP is443.791tok/s and client
TTFT74.122s;subsequent prompt times are63872.0/63655.9/63720.7ms,with median
**514.2599tok/s**,63.7207s prompt time and63.863s client TTFT. All four actual
8192chunk/BF16QSA/head-handoff/residual-conservation checks pass;all32768HC4
residual rows stay on GPU. Native/benchmark exit0,owners close,validation is
quiet,no fresh fault occurs,and all15final model hashes match. Evidence is
`55f4a341ffcb4a8849c1056f3bd4bb4e5dd4985a`;the CSV keeps first and subsequent
scope separate. This is one process at one length,not an input-length curve,
independent-process repeatability,a matched gain,the>=64K throughput target,
sustained decode,model quality,physical full context or adoption.

The clean admission baseline deliberately disables nine settings from the
faster552b117Kreference. Their composition now passes the separately committed
`qsa16_stream_fast_entry_v1` diagnostic:release-MTP-experts,MoE window10,
score GEMM,mixed scratch,packed384-slot expert bank,cache scratch lease,
MTP FP16batch and split accumulator(counting bank size and packed mode
separately). Controller source is`3d2a9d4224dd82ba10e129b7ffb81a00670315f9`;
native b9aa/1e598 and independent head2/dense1 decode remain unchanged.
Thinking32769/82/32769inputs each produce32tokens. Both long requests use
8192chunks and typed BF16QSA;96packed layer entries have384..512slots,
both675MiB MTP expert restores complete,and four uncoupled round recaptures
and27decode-C4replays succeed. Eight8192-row mode2draft callbacks select
the pinned FP16batch branch. Checked cache bindings/final drains,normal0,
closed owners,quiet validation,no fresh faults and all15final model hashes
pass. These token-tiled diagnostics include observers and are not clean speed,
sustained decode,task quality,physical262144/RESTORE or adoption evidence.
The first clean fast-setting point now closes under
`qsa16_stream_fast_prefill_v1`,controller`ec9bbe3c4dca857ea7afb673c9ae962229e96da3`,
with the same native build. Four thinking-on`bench.sh`32769-input requests
produce24tokens each with zero reuse. First prompt time is51.2348s and
client TTFT51.374s(639.5848PP). Subsequent prompt times are41.5926/41.2262/
41.5664s,with median**788.3531PP**and client TTFT41.738s. All four actual
window10/staged384/ordinary-accumulator routes keep all32768BF16 residual
rows on GPU and restore the675MiB MTP expert bank. Native/benchmark exit0,
closed owners,quiet validation,no fresh fault and all15final hashes pass.
The earlier514.2599PPbaseline and this point are one process each,not a
prospective repeated pair. Keep first/subsequent scopes separate;24outputs
do not qualify sustained decode. Record evidence is`3863ba3ef`and the CSV.
In this native server path,`generate.cpp`starts`r0`before request-state and
prefill preparation and closes`prompt_ms`after the prompt wrapper restores
MTP experts,joint dense/head owners and cache slots. Lazy MTP round-graph
capture occurs later in decode/client TTFT. This source check defines the
clock scope;it does not measure any restoration's individual cost. The last
prompt token enters the first verify window,while reported PP uses the
native read-token count. Client TTFT includes the first nonempty thinking
or content output,after the recorded count-only preflight.
Observed MoE bank copy requests are35.343..35.493GB/request,plus62,914,560
bytes reported by the dequant source counter;these are requested operations,
not measured wire bytes or copy time. Job/copy counts vary across nonce
requests while placement stays all-GPU/staged384;whole route-record
inequality is not a placement change. Next repeat promising points and
characterize length/route before adoption or a>=64Ktarget claim. Preserve
the validated552b fallback. The reviewed runtime split gate is
actual prefill rows>90112and<=117488,with additional admission checks;its
accepted replan requests128slots. Do not assume the32K384-slot geometry
at117489input tokens. Actual hardware saturation remains unknown.
The closed `qsa16_stream_fast_curve_v1` campaign measured32/48/64/80/96K
actual inputs in that order,with four thinking-on24-output requests per fresh
process. All20requests pass with zero reuse,actual8192chunks,all residual rows
on GPU,675MiB MTP expert restoration,quiet validation,normal0,closed owners,
unchanged boot/driver and no fresh fault. All15model assets pass full hashing
after the fifth process. Original controller source set is
`131ce053b106df631037355fe62b0cd9eb1da79c`,native remains b9aa/1e598,and
closed evidence is`616562a28f009a2e7be2404cb3119861aea6acc2`.

| Actual input tokens | First PP (tok/s) | Subsequent-three median PP (tok/s) | Median prompt (s) | First client TTFT (s) | Subsequent median client TTFT (s) |
| --- | --- | --- | --- | --- | --- |
|32769 |636.9282 |794.9319 |41.2224 |51.583 |41.357 |
|49153 |742.0116 |876.5926 |56.0728 |66.392 |56.218 |
|57345 (added) |784.8137 |911.2347 |62.9311 |73.226 |63.084 |
|65537 |805.4761 |916.5706 |71.5024 |81.517 |71.662 |
|81921 |838.3281 |934.2008 |87.6910 |97.881 |87.866 |
|98305 |866.0715 |946.8245 |103.8260 |113.717 |104.007 |

First means the first measured long request after standard bench warmups and
count-only preflight,not cold server startup. All32..80Kpoints share the
ordinary384-slot route;96K uses the separately checked128-slot split route.
The latter splits the accumulator across GPU allocations,not CPU accumulation;
its256-byte tail guard and final drain pass. Useful samples/source limits and
both first/subsequent scopes are indexed in the performance CSV. This is one
process per length,not a repeated paired gain,sustained decode,task quality,
physical262144/RESTORE,ordinary-provider teardown or inference adoption.

The separately added `qsa16_stream_fast_fit_point_v1` closes all four57345-input
requests with the same native binary,configuration,nine FAST values,boot and
driver. All57344BF16 residual rows stay on GPU with384staged slots;quiet
validation,normal0,closed owners,no fresh fault and15final full model hashes
pass. Only controller source`6e51f04b114a9939bbfe632d8e3e937cb502a9e8`
differs;the other688measurement input hashes match. Its committed evidence is
`f48954c35eff79dff47a045a4bbd3dcdd98fbaf8`,with both scopes in the CSV.

Five distinct ordinary-route lengths now support whole-length held-out
comparison of the existing three hypotheses. Keep96Ksplit separate;it has
one point and no fit. The retained result separates first/warmed prompt and
client-TTFT series and all individual subsequent samples.

| Prompt-time hypothesis | First mean / maximum held-out error | Warmed mean / maximum held-out error |
| --- | --- | --- |
|Affine |1.438% /3.165% |1.618% /3.908% |
|Quadratic |0.972% /2.584% |0.956% /1.780% |
|n-log-n |1.272% /3.754% |1.133% /3.013% |

With`x=actual_read_tokens/65536`,the warmed quadratic description is
`T_seconds=15.1106322+48.4445914*x+7.70819048*x*x`;
the first-use description is`25.8472962+47.2465768*x+8.18681905*x*x`.
Warmed client-TTFT quadratic held-out error is0.952%mean/1.766%maximum.
Quadratic has the smallest observed prediction errors here,not a proved
universal law. Its worst warmed prompt error still exceeds the within-process
sample ranges;one process per length does not measure independent-process
variance. The56Kpoint also reveals a local slope change,so this is only an
interpolation aid within measured32..80Kand this route. Do not extrapolate or
attribute any fitted intercept to physical fixed work. Keep all three models
and their residuals/held-out errors;no hardware-bottleneck conclusion follows.
The original collector V1 remains failed before native launch because its
parent already carried the target preload. V2,implemented in the existing
benchmark observer at`9cc9711af4b6d1b36cf32cbf0a98b14ba588bec8`with plan
`ed03edb82bebdb4dd0b36d297a94e9dd19085651`,now passes under
`qsa16_stream_collector_active_v2`. All five original b9aa native ELFs,recipe,
runtime and existing owned Sysman0 UnitTrace launcher/collector remain exact.
Only the exact qualified inherited private preload/expected-loader fields are
detached before the native wrapper attaches them;runtime safety is preserved.
Six valid CPU inventories pass and six corrupt inventories are rejected,
including a same-total wrong-class case. The no-argument compatibility fixture
then records1direct,37producer and24consumer kernels,with exact type identity,
62unique native host-flow joins,249GPU events and770host events. The274453-byte
timeline is flushed with finite contained clocks. Original numerical/copy/
event/graph/lifetime checks,pre-main validation and normal0pass;owners are
closed,the named session is removed,and boot/driver remain unchanged with no
fresh fault. This qualifies current-build small-fixture collection only.

The representative `qsa16_stream_fast_profile_v2` model bracket now closes at
evidence`c2984a6d1`,with controller source`1a907b77a427ce92ad9185d988b22c4c7c7638ef`
and plan`917d3ca3682f8cb6cd1472567ea53b32523cba62`. Native b9aa/1e598 and
all five original ELFs remain unchanged. Three fresh clean/profile/clean
processes each ran two identical32769-input,thinking-on24-output requests.
Both clean second requests are785.6389/788.3740PP and41.924/41.702s client
TTFT;their first requests are633.9598/634.6437PP and51.833/51.770s TTFT.
The profile's prompt/TTFT ratios against both brackets are1.071..1.092,
passing the prospective1.2observer screen. All six requests,unique native
host-flow joins,CPU/status conservation,normal0,quiet validation,closed owners,
unchanged boot/driver,no fresh fault and15final model hashes pass. This
qualifies bounded attribution,not a speedup or precise process variance.

The second profiled request has45.2316s prompt time and45.5320s client TTFT.
Its event window ends at the first nonempty output and includes handoff/first
token work. These intervals and CPU regions overlap and must not be added.

| Measured scope | Second profiled request |
| --- | ---: |
| Union of observed GPU kernel intervals,excluding copies |29.7750s |
| Memory-copy M2D service sum;API-requested payload |10.1518s;46.505GB |
| QSA prefix kernel service sum |6.7955s |
| Streamed Q8 KV append kernel service sum |2.2177s |
| GDN recurrence kernel service sum |2.1996s |
| Main-thread CPU inside observed waits |21.9770s |
| Main-thread CPU outside observed waits |20.3037s |
| Outside-wait CPU:upload / GEMM submission / row grouping |4.5490 /3.6367 /0.0744s |
| CPU outside classified waits/host regions |3.0221s |

For this window,all observed GPU service sums total40.6446594s;their union is
`window_seconds-observed_gpu_gap_total_s=40.6340712s`. The0.0105882s excess
is an upper bound on cross-family overlap:the observed copy and compute
intervals have negligible overlap here. The4.8979411s outside that union
means gaps in observation,not established hardware idle or CPU causality.
`M2D` is the collector's memory classification;its payload and service quotient
are not physical PCIe traffic/bandwidth. GPU host-memory stores are also absent
from copy-API payload totals. Arithmetic utilization,VRAM/RAM/PCIe saturation
and the limiting hardware resource remain unknown. A busy main CPU thread
includes substantial completion waiting;row grouping alone is small.

Next assess expert-copy preparation/submission and the streamed append's
direct Host-USM mirror stores independently. The existing optional Host-USM
expert staging and GPU-local quantization followed by bounded bulk mirror
copies are candidates,not adopted improvements. Preserve exact KV codes/scales,
partial-page/tail writes,authoritative host state,checked lifetime and decode
handoff. Each candidate needs its own committed plan and clean phase comparison.
The bulk-mirror candidate is implemented in`src/prefill/sycl/qsa_native16.cpp`,
default off under`STRATA_SYCL_PREFILL_QSA_BULK_HOST_MIRROR=1`. The quantizer
keeps resident/Device-stage writes and publishes the Host mirror through
same-queue copies. Whole pages use one contiguous span;each partial page uses
an exact per-head span. Existing owner/domain/alias checks precede every
submission,and completion observation includes the copies. The five-TU
component at`a4162bf1a396c8633bcc0f34f743b1c772b2fdb5`passes all four fresh
small/full off/on processes,including all page-offset cases,physical262144
producer fill and final-cell overwrite. Full-on observes33calls,136copies and
276825120requested bytes;normal0,closed owners,quiet validation and no fresh
fault pass. This qualifies the producer,not full-model context or RESTORE.
The full candidate is compiled from`611a0fd6fecc4593e17160c294103cd4464a292b`
(engine`56cad9eb45f8f5fc…`):128TUs,1462compiler inputs,one generated file,
29external links and zero uncovered inputs. Its five native host/submission/
phase/head checks close at`65cff97e1`,with original decode-head IR preserved.
Its fresh thinking-enabled32769/82/32769input model handoff closes at
`f79a5cd2145efb91ff85445710bbb31f62f00e61`:32outputs each,normal0,closed
owners,quiet validation,no fresh fault and15final model hashes. Actual long
prefills publish96bulk calls,384copy commands and830472192requested bytes;
packed-bank/cache binding,MTP expert restoration and independent decode
recapture pass. This diagnostic charges validation/logging. A separate clean
`bench.sh`cohort at`f0b08ded893c9ed253322b330fd825c96234357c`now closes:
eight fresh processes,ABBA at32769and65537inputs,three requests each.
All24original requests have exactly24outputs and zero reuse;normal0,closed
owners,quiet validation,unchanged boot/driver,no fresh fault and15final
asset hashes pass. Subsequent-two process-median aggregates(off/on)are
790.5512/827.4974PP(+4.6735%)at32Kand914.7170/970.5080(+6.0993%)at64K;
clientTTFT is41.5905/39.74375and71.811/67.687seconds. Both independent
pairs favor bulk at each length. First-use,individual and process spread
remain separate in the compact result and eight CSV points. This is clean
software-dispatch evidence,not observed bulk-command counts or physical
traffic. Exact24is checked from every retained original sample because the
shared runner accepts1..24;fix that gate before another cohort.
This improvement does not locate physical saturation. The older2.217678s
append service is not a post-bulk arithmetic cost;the current measured cost
is recorded below before selecting another quantizer. Source-view mode1is already observed in all24
requests,so crosswalk its earlier4.5512%gain before repeating it. The two-point
adjacent slopes0.9215233/0.8523079ms pertoken(off/on)are local only. The flag
stays default off;1000PP,sustained decode,task/agent,full262144model/RESTORE,
ordinary-provider teardown and adoption remain open.
The prospective reader at source07eed6e6a now passes the current native,
recipe,all five same-build ELFs,complete compiler inputs and original closed
device/model/runtime evidence without reading historical comparator ELFs.
Its18host refusal cases preserve native-source/current-fixture/count gates;
exact24is selected by the new policy while legacy range defaults remain.
Original measurement source93d908and all24samples/outcomes remain unchanged.
The actual b9aa1132project inputs and two dependency revisions,128TUs/1462
compiler inputs,recipe and generated header are recovered in the compact
generation review,including52GGML headers absent from the old prefix list.
The superseded b9aa root is now retired:188files/151969592bytes,with the
current five-ELF/device/model/runtime and byte-identical collector-fixture
admission passing before and after deletion. Three named generations remain:
current56cad9,552bfor faster117Kprefill revalidation,and a347for independent
sustained decode. The completed same-binary bulk bracket is recorded below.
This is not an expanded build quota or a new native/GPU validation.
The post-bulk32Kclean/profile/clean bracket closes at3d5857f99:all6
thinking-on exact24-output requests pass,normal0,closed owners,quiet
validation,no fresh fault and15final model hashes. Observer prompt/TTFT
ratios1.086..1.170pass the prospective1.2screen. Clean second requests are
825.1807/826.3940PP and39.856/39.797s clientTTFT;these are controls,not a new
paired speedup or sustainedTG. The second observed request has27.6665s
kernel union,10.9801s copy union and only0.006408s observed overlap. M2D
service is10.2080s for46.505GB API-request bytes;prefix attention is6.7960s.
The maintained interval reducer identifies48append kernels totaling0.08380s
and192D2Hcopy commands totaling0.07404s/415236096requested bytes. Thus the
old2.2177s append cost no longer selects a quantizer optimization. Main CPU
has19.9011s in known waits and20.5176s outside,including4.6777s upload-submit,
3.6695s GEMM-submit,0.07558s grouping and0.000046s source copying. These
CPU categories overlap GPU work;source-view copying is already eliminated.
The cached-Q/vector-KV subgroup component now passes11numerical/boundary
cases and108paired timings across3fresh processes at5dcdec7e0. Whole-entry
ordered/candidate medians are8.7367185/8.683248ms(cap33gather),
224.2698465/223.068008ms(cap2051gather),and139.9996785/138.6366405ms
(cap2051clustered);geomean time ratio0.99292646. All process medians improve.
This re-evaluates the existing bba952e33 algorithm,whose original0.993646
ratio failed its<=0.95gate;that result remains failed. Main verified identical
template/admission source bodies. The new precommitted reproducibility gate
has no minimum gain and passes;model PP,TG,quality and adoption remain unrun.
Keep this choice for a combined prefill trial;prioritize actual upload
registration/submission or selector-locality evidence instead of another
isolated sum experiment. Keep physical-context and independent decode gates. Hardware saturation and the limiting physical resource remain
unknown;observed GPU copy services are not wire traffic.
The original model profile V1 remains failed:SIGXFSZ at its exact256MiB file
limit. Its original ownership result stays false;the four captured executors
are gone and its exact named collector session is separately removed. V2 used
a prospective1GiB/file,1.5GiB/job,2GiBwhole budget and a581101981-byte flushed
trace. After committing the compact evidence and resource decision,336closed
raw/log/JIT files totaling914207701bytes are physically retired with a hashed
deletion manifest. The33thin records/runtime/plans/ownership receipts remain
for the next candidate admission;all original outcomes and native builds are
unchanged. Task/agent quality,sustained TG,physical262144/RESTORE,
ordinary provider teardown and overall model adoption remain open.

## Numerical reference for replacement kernels

Use the reached SGLang/vLLM path for the same model as the preferred algorithm
and precision reference. Record input/output storage, matrix accumulation,
reductions, conversion/rounding points, normalization constants, routing and
persistent-state updates at an immutable source revision. Related-model paths
need an explicit semantic mapping. A framework's enabled flag or a BF16 tensor
declaration alone does not prove the complete numerical contract.

The user accepts the validated SGLang/vLLM contract, including its lower
precision relative to llama.cpp. Do not require extra precision or identical
outputs merely to match the old ggml/FP32 route. Keep that route and FP64 small
oracles for finding implementation errors; explain their expected numerical
differences instead of treating every difference as model degradation. Preserve
input/lifetime/fault checks, state continuity and physical262144 boundaries.

Apply changed acceptance criteria to new named comparisons. Preserve original
failures and their criteria. Source agreement is useful evidence, but does not
by itself prove the new kernel implemented the contract correctly. A precision
change and a corrupted state or incorrect operation still require separate
diagnosis. Speed adoption requires repeated clean long-input measurements.
