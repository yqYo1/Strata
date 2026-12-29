# AGENTS.md

Strata runs the Qwen3.8-Flash-Next mixture-of-experts model (and its Coder, Swift 1.5 and Unsloth variants) on a
normal PC with one graphics card and system RAM, on Windows or Linux. Its C++ GPU engine (`src/`, `include/`)
has CUDA/HIP backends and this fork's SYCL backend. The project also has a Python server with an OpenAI- and
Anthropic-compatible API and a web app (`serve/`), and a one-click installer (`setup.py`, started by
`START-HERE.bat` / `setup.sh`).

Start each session or resumed task at [Session and action checks](#session-and-action-checks),
then use its action table before building, measuring, integrating, delegating or
deleting. These rules apply across context compaction and delegated work; a
conversation summary does not replace the maintained policy or actual job state.

## This fork's scope

This is a personal fork based on **Niko1221/Strata**, optimized for this PC's
Intel GPU, CPU and RAM. Niko1221/Strata is the only upstream. Because of the
user's license constraint, **XeStrata is a performance reference only**. Do not
copy, port, adapt, or use XeStrata code as the basis for a reimplementation,
including helpers, diagnostics, tests and archived source proposals. Audit
existing derived code and remove it from the active tree while preserving
independent safety fixes and compact provenance/results in Git. Changing names
or removing copyright notices does not remove a derivation. Other engines may
be implementation references only after their provenance and license are checked.
Record source provenance for delegated proposals before integration, including
helpers and tests. Newly authored project files follow the repository's `LICENSE`;
do not introduce another license through a copied header or template. Hold an
uncertain proposal out of the active implementation until its origin is resolved.
Upstream contributions are not currently planned. CUDA/HIP implementation and
validation are outside this work's scope.
Qwen4-35B-A3B is in scope on Intel SYCL with Unsloth `UD-Q4_K_XL` and
nokeepai Unbound `Q4_K_M`. Keep model-matched MTP available and offer SSD or RAM Engram.
Prioritize Unbound for Qwen4 tuning. Screen candidates on Unbound first,
with NVFP4 KV, then verify shared changes on Unsloth before adoption.
Prioritize fundamental inference engine improvements over parameter sweeps.
Trace measured costs to the implementation and preserve numerical correctness,
state handoff, error handling and maintainability when improving throughput.
Use Q4_K_M as a size, quality and speed reference. Its encoding need
not be retained. Select existing or new representations by measured
end-to-end performance at similar or lower trunk bpw and equivalent
or better whole-model quality. Include less widely used formats and
compare unpack, staging and XMX preparation costs. Keep KV matched
within weight experiments and evaluate KV choices separately. Continue
actionable experiments through verification rather than ending on a task list.
Exclude the Engram lookup table from both bytes and weights. Account for
host storage and lookup cost separately. Screen Q8_0 Engram independently,
keeping Engram matched across trunk comparisons and active in quality tests.
Continue exploring error compensation after failed screens and prototype
eligible kernels on both processors to verify actual speed. Require
equivalent or better whole-model quality as an adoption gate, using multiple
metrics including logit KL against a common reference. Evaluate Ryzen
5000 AVX2 only for work Strata can dispatch to CPU, such as nonresident
experts. CPU eligibility requires a nonresident job that the scheduler
does not assign to the GPU. Every CPU-eligible operation also runs on
Battlemage. Require efficient implementations on both and bit-identical
results for identical inputs across placements by default. Only the numerical
exception below can qualify a floating-point difference. Check activation rounding,
integer reductions, scale application and complete job outputs including
fused operations and handoff before enabling dynamic dispatch.
Classify placement mismatches as implementation evidence. Check rounding,
contraction, reduction order, batch shape and row order with identical
quantized inputs. Hold the affected implementation and continue evaluating
the format against a fixed arithmetic reference. A placement mismatch
alone does not reject a quantization method or measure its quality loss.
Treat metrics from a suspect implementation as low confidence. Trace
shared dependencies, hold affected speed and quality claims, and remeasure
after a verified fix. Keep failed evidence and identify independent
reference checks explicitly.
Avoid BF16 weights and activations on Ryzen 5000 execution paths. Do not
budget faster GEMM than FP16 for FP8 or narrower floats on Battlemage.
No CPU-only prefill requirement. Start KV research near 8 bits and defer
new 4-bit KV. Plan for QAT after the engine matures.
See docs/QWEN4_ARC.md for the independent precision and throughput gates.
Preserve the other routes' model and cache formats.
Download source model weights for conversion under /data/llm_models,
including partial BF16 samples. Keep directly served converted models
in the normal Strata model directory.
Do not overclock. Drafter settings, algorithms and models may change,
including replacement of MTP or DFlash. The inference core may be rewritten
as needed. Preserve API, CLI, server and other functionality and verify
compatibility before adoption. Continue while viable optimizations remain.
Support Qwen4-35B-A3B up to its native **1,048,576-token (1M)** context,
including context-length-adaptive placement and scheduling where measured
beneficial. Preserve all Flash-Next and Qwen4 optimizations while unifying
delivery into a single runtime-dispatched binary (`strata`) that selects the
matching engine from the model file supplied at startup rather than a
compile-time geometry switch (`-DSTRATA_GEOMETRY`). Keep model configurations
and optimized engine paths isolated internally so neither model regresses the
other.
Actively delegate independent research to the user's existing Orca
Antigravity (agy) advisor under Parallel research. For other eligible
mechanical work prefer Claude **Sonnet** whenever explicit model selection is
available (such as in a `/swarm` session), and fall back to a cheaper Gemini
model (`hydrogen` / `flash` / `flash_lite`) only when Sonnet hits a rate or
quota limit (or when the tool schema only exposes tier aliases
`flash`/`flash_lite`). Main owns integration, builds, serialized GPU runs, and
verification. DeepSeek,
other 35B models and other Qwen4 builds remain outside scope until explicitly
requested, including during future syncs.

Investigate performance and correctness through project source, build settings
and runtime measurements. Apply this scope to delegated research. Cybersecurity
investigation, reverse engineering and analysis of executable contents are
outside scope. Verify executable identity with recorded sizes and hashes.

## Installing Strata for a user

Follow **[docs/AI_SETUP.md](docs/AI_SETUP.md)**: check the PC, pick the model by RAM, run setup non-interactively,
start and verify the server, and connect the user's apps. Never expose the server beyond `127.0.0.1` without
`--api-key`. As an alternative to shell commands, Strata's MCP server ([docs/MCP_SERVER.md](docs/MCP_SERVER.md))
offers the same steps as tools.

## Working on the code

### Session and action checks

These are durable operating rules for Main and delegated work. Use the
`git-workflow` skill for Git operations and the project-only upstream sync skill
for upstream evaluation; the user's project-specific rules here take precedence
over generic workflow examples.

Main performs these checks in order at session start, resume and after context
compaction. Report-only workers instead resume their named Task, pinned inputs
and report contract under [Parallel research](#parallel-research); Main's tuning,
Git and measurement duties do not expand their assignment.

1. Reread the checked-out version of this file and
   [the artifact retention policy](docs/ARTIFACT_RETENTION.md), rather than a
   pasted earlier copy or conversation summary.
   Check the latest durable user instructions against the affected sections and
   update any missing or contradictory rule before its next governed action.
   Keep the existing canonical section current rather than appending another
   version. A conversation summary is not a substitute for the maintained rules.
2. Recover the validated build, clean speed reference, selected experiment,
   pending validation and provenance holds from
   [the maintained prefill decisions](docs/SYCL_NATIVE16_PREFILL.md) and their
   linked compact committed results. Use Git for older evidence; do not load the
   full session log or research library unless a concrete question requires it.
3. Verify that state against the actual branch, worktree, pending changes and
   owned in-flight jobs. Include retained builds and artifacts: confirm their
   named consumers still exist and carry unresolved cleanup/provenance work
   forward. Inspect an existing job's receipt and process handle
   before starting or resuming a measurement. Resume a live job through its
   existing handle; conversational memory and a stale receipt are insufficient.
4. Choose the next action from the table below. Check the last actual upstream
   check time and eligible research scopes as part of the recurring work loop,
   while keeping Main's implementation and serialized measurement moving.

**Repeat the applicable check immediately before each action.** These are
prerequisites, not items to explain away in a later report. A startup read does
not replace them. Use this table to find the detailed rule without rereading
historical logs or the research library wholesale.

| Action | Required check | Detailed rules |
| --- | --- | --- |
| Choose an optimization | Identify measured cost/resource evidence or a previously faster owned path to revalidate. For a multi-part candidate, plan a matched comparison for each smallest coherent change and for the combination. Distinguish attribution from throughput. | [Tuning](#git-integration-and-tuning), [measurement](#measurement-and-gpu-execution) |
| Build | Commit the exact engine, benchmark, controller, generated inputs and recipe first; pin compiler, dependencies and environment. Rebuild all affected translation units after a class/header definition change; ABI/layout equality alone does not prove C++ ODR coherence. Preserve the validated fallback and check retained generations before overwriting it. | [Measurement](#measurement-and-gpu-execution), [artifacts](#measurement-and-diagnostic-artifacts) |
| Run or compare | Verify committed inputs against the build record and actual executable hash. Check job ownership and the frozen comparison plan; keep first-use, subsequent-request and independent-process samples distinct. | [Measurement](#measurement-and-gpu-execution), [artifacts](#measurement-and-diagnostic-artifacts) |
| Integrate | Check provenance and decide inference parts individually, including prefill and decode. Preserve required non-inference functions. History preservation and component success alone do not qualify a model route. | [Scope](#this-forks-scope), [integration](#git-integration-and-tuning) |
| Check upstream | Compare the last actual check with the approximately 48-hour cadence, then use the project-only skill. Evaluate unmodified, hardware-tuned Niko upstream and record required functional imports and component decisions. | [Integration](#git-integration-and-tuning), [upstream sync skill](.agents/skills/strata-upstream-sync/SKILL.md) |
| Delegate research | Check scope eligibility, available capacity, the required Orca/model choice, report budget and previous-report index. Pass the current rules and keep Main's work moving. | [Parallel research](#parallel-research) |
| Receive research | Check its classification and delegate review to native Codex gpt-6-luna with max reasoning. Main reads the short review digest; retrieve collection-report sections only for a concrete question. | [Parallel research](#parallel-research) |
| Write or retain a result/build | Decide the realistic next consumer, required fields and review point before producing permanent output; check reachable Git history first. Keep one validated build, with another only for a named imminent comparison. Preserve useful individual samples without automatically retaining their raw logs or reports. | [Artifacts](#measurement-and-diagnostic-artifacts), [retention policy](docs/ARTIFACT_RETENTION.md) |
| Delete artifacts | Confirm the consumer ended and useful evidence is preserved. For a build, retrieve and compare its original source/recipe from Git against the exact final executable's inputs. Check active ownership, live script dependencies and the last required fixture. | [Artifacts](#measurement-and-diagnostic-artifacts), [deletion records](docs/ARTIFACT_RETENTION.md#cleanup-and-deletion-records) |
| Report progress or advance a candidate | Verify the actual job state, original samples and each predeclared gate. Distinguish execution success, numerical correctness, performance eligibility, model qualification and the throughput target. State the current limiting resource and next unresolved check. | [Measurement](#measurement-and-gpu-execution) |
| Close a work boundary | Commit and push useful changes; integrate completed work into feature/sycl and the fork default through a PR. Verify remote refs and pull the clean ghq default mirror. Check actual retained paths/generations, retire finished branches, comparison builds and raw output, and record concrete remaining holds. | [Git workflow](#git-integration-and-tuning), [artifacts](#measurement-and-diagnostic-artifacts) |

An uncommitted measurement snapshot is not qualified retroactively by a later
commit. A nearby revision, similarly named build root or matching binary hash
alone does not prove recoverable source. Keep an unresolved exception pending
with its concrete remaining action and next review point in the existing compact
result; a new experiment or context change does not clear it. Do not report a
boundary complete from a local commit or history-only merge alone.

Measurement controllers must enforce the source/build/executable checks before
launch, and stop on missing evidence or a mismatch. Check all measurement inputs,
including helpers and generated workloads; unrelated pending edits outside those
inputs do not belong in the measurement commit. Never bypass a failed check by
refreshing recorded hashes. Close the affected run and commit the changed inputs
and plan before building or running again.

When the user changes a durable operating rule, update its affected section and
relevant maintained policy document before the next action it governs. If the
file is frozen by an active run, apply the instruction immediately and update
the file at the first safe boundary. Later user instructions supersede older
ones; replace contradictory rules instead of appending a second version.
Keep durable rules here and per-run state in compact committed results, without
a chronological policy log, separate resume checkpoint or duplicate policy copy.
Update the existing rule and its canonical detail document together; do not
append another checklist or report for each reminder. Apply retention rules to
existing artifacts as well as new ones.

Before each commit, inspect the intended paths, staged diff and change size.
Stage explicit task files; do not sweep pending experiments, generated results
or unrelated untracked files into a policy/source commit. Apply retention review
before staging generated output, not after it has already entered Git. Keep
ongoing work's original inputs and outcome intact when committing a separate task.

At each work boundary, check the latest instructions against these rules and
the actual completed work before reporting completion. Carry pending validation,
unfinished upstream ports and provenance holds forward in their existing
maintained results with a concrete next action. A status request, policy edit or
context compaction does not complete or abandon the ongoing tuning experiment.
Answer an intervening question or apply its correction, then continue the
authorized work. Keep end-to-end inference speed as the objective across
steering messages. During extended tuning report progress and current
performance periodically, with workload, provisional status and limitations.
An explicit stop or restart request takes precedence: stop
launching work, close or terminate owned jobs as appropriate and preserve the
useful evidence. Do not treat a stop as permission to reset the GPU or disturb
another application's processes.

Preserve the distinction between a proposal, a tested component and a qualified
model route when resuming or reporting. An unfinished experiment or research
proposal does not become adopted during a context change. Read historical detail
only for a concrete gap. Pass applicable rules, their current Git revision and
the report-index location to every delegated task. Check returned work against
the current rules again before integration; Main remains responsible for
integration and testing.

### Git, integration and tuning

- The primary branch is **`feature/sycl`**. Use its existing worktree. Create a
  child from its current commit only when isolation is needed; read-only research
  needs no branch. Acquire repositories with `ghq`; keep the personal fork and
  upstream as separate clones. The registered Orca worktree is the existing
  primary worktree, not another clone or a reason to create a replacement branch.
  Reuse `feature/sycl` across experiment phases rather than opening a branch for
  each build, measurement or report.
- Default to **DFlash2** for supported single-card SYCL Qwen text launches and
  prioritize its end-to-end tuning. Use MTP for explicit selection, compatibility
  and named reference comparisons. Prioritize DFlash2 baselines, physical
  context and RESTORE qualification before optional MTP performance work.
  Pin the drafter and effective native settings for each comparison.
- Target **over 2500 tok/s prefill** and **over 150 tok/s decode** on
  Qwen4-35B-A3B Unbound. Investigate engine, model structure and
  quantization changes under the same quality and compatibility gates.
  For Flash-Next keep the dedicated long-input prefill target of
  **1000 tok/s**, with repeated long-input results above **600 tok/s** as the
  first milestone. Record milestone evidence in results, not as changing state
  in this policy. Flash-Next retains its **70 tok/s** decode target.
  No throughput target is achieved by a component microbenchmark. Continue measured
  optimization after the first milestone and when individual gains become small.
  A rejected candidate is a result, not completion of the optimization goal.
  When progress stalls, identify the next evidence gap and investigate applicable
  methods from other engines or hardware before selecting another bounded test.
  Keep short-input prefill through the decode weight/cache layout available.
  Retain two useful prefill strategies initially:TTFT-oriented and long-input
  throughput-oriented. Preserve both in the same binary. Use internal
  dispatch based on request length and measured engine behavior.
  Keep strategy selection distinct from the independently tuned decode path.
  Keep process environment immutable after runtime initialization.
  Tune and report one common server configuration across tasks. Keep all
  user-facing startup arguments, environment and request parameters identical
  across workloads within each arm. Let the engine adapt automatically from
  runtime metrics without user task selection. Reserve manual switches for
  controlled diagnostics. Never combine per-task winners as server performance.
  For every existing and future tuning option whose best setting varies by
  task, default to dynamic engine selection from runtime metrics. This includes
  expert exchange frequency and limits. Preserve explicit overrides including off.
  Use observed draft acceptance for drafter adaptation. Keep the policy portable
  across interchangeable drafters of the same architecture. Exclude vocabulary
  statistics, token identities, language and task labels from its decisions.
  Preserve shared state and the
  physical 262144-context correctness requirements.
  Keep further detailed regression root-cause investigation delegated to the
  specified Luna researchers; Main prioritizes performance implementation and
  serialized measurements. Preserve regression/adoption gates without turning
  each observed decrease into another extended Main investigation. Continue
  measured input-length/time approximations and route/boundary characterization
  alongside tuning; do not assume one fixed-plus-linear law.
- Start development from the fastest credible owned prefill candidates and
  satisfy their remaining numerical, safety, decode-preservation and full-context
  requirements. Consult the performance CSV and its original evidence first;
  a slower currently qualified reference need not be the development base.
  Preserve independent safety fixes and runtime controls while recovering faster
  components. A complete hardware-ceiling inventory or profiler setup is not a
  prerequisite to revalidating an already measured faster path.
  Use repeated matched comparisons to judge reproducible gains; a blanket
  minimum such as0.5% improvement is not a required adoption condition. Keep
  small credible gains eligible for follow-up. Preserve original failed screens
  and commit a new plan before changing criteria or gathering new evidence.
- Prefer GPU-local long-prefill data and control when added GPU work costs less
  than the removed CPU work, transfers and synchronization. Measure the whole
  dependency path. FP16 and BF16 storage both use two bytes; select format from
  range, numerical/task evidence and actual performance rather than assuming
  FP16 is universally better. Preserve the existing FP32 reference.
- Plan long-prefill VRAM separately from decode placement. Account for the
  largest resident layer and kernel workspace before budgeting KV and hidden
  states. Check both the total free-memory budget and the device's maximum
  single-allocation size; a budget calculation does not prove that the planned
  allocations succeed. Record actual admission before claiming GPU residency.
  Compare releasing decode-only weights/cache, partial retention and
  rebuilding from RAM by their total transfer, synchronization and reconstruction
  cost; do not assume keeping decode allocations resident is always cheaper.
- Implement native 16-bit hidden-state
  producer/consumer kernels using checked SGLang/vLLM/Intel design references.
  Converting saved residuals to 16-bit and restoring FP32 before each operator
  alone does not satisfy this work. Keep necessary local FP32 accumulation,
  reductions, router decisions and recurrent state distinct from tensor storage;
  record remaining FP32 boundaries, provenance and numerical/performance gates.
- Prioritize the actual SGLang/vLLM
  execution path for this model when selecting long-prefill algorithms and
  precision. Compare storage, accumulation, reductions, rounding locations,
  normalization constants, routing and persistent state. A matching validated
  SGLang/vLLM numerical contract is acceptable; disagreement with llama.cpp or
  a more precise FP32 oracle alone is not a reason to reject it. Keep existing
  FP32/ggml references for diagnostics, rather than imposing their extra precision
  as the adoption standard. Source flags alone do not prove the implemented
  contract. Record revised criteria prospectively and preserve original failed
  receipts; retain bounds, lifetime, fault and physical-context correctness gates.
- Investigate numerical differences wherever they occur, including repeat runs
  on one device. Replay identical inputs, locate the first divergent operation
  and check both paths against an independent reference. If floating-point
  evaluation is implicated, test changes to statement and reduction order,
  contraction and rounding boundaries separately. Algebraic equivalence does
  not ensure identical execution. Hold claims affected by unexplained differences.
  When a defect remains plausible, check the current path and shared code
  even if the candidate loses on speed. Bound the investigation and record
  what was tested, what remains uncertain and when to reopen it.
  Revisit promising earlier numerical rejections under fresh plans. A tiny
  floating-point difference may qualify if real-arithmetic equivalence is
  established, the cause is verified, eliminating it is impractical, repeated
  measurements show a useful speed benefit and quality checks pass. See
  [qualification](docs/SYCL_NATIVE16_PREFILL.md#qualification-and-operating-constraints).
- Keep GPU-only long prefill as the reference. For Qwen4 also evaluate
  concurrent AVX2 CPU and GPU inference, including transfer, shared RAM
  bandwidth, critical-path imbalance and synchronization. Audit existing CPU
  grouping/index operations and library fallback or emulation paths explicitly;
  a GPU queue alone does not prove a library performs all arithmetic there.
  Attribute thread CPU time inside GPU waits separately from host computation
  and submission. One saturated CPU thread alone does not establish CPU latency
  as the bottleneck, because completion polling can also consume a full core.
- Check Niko upstream approximately every **48 hours** during ongoing work,
  using the project-only upstream sync skill. Record the actual check time,
  exact revision and integration status separately. Continue required functional
  imports and component-level inference decisions; do not claim a new check
  merely by rereading a previous observation. No background scheduler is implied.
- Integrate completed child source, tests, skills and reports into the actual
  `feature/sycl` tree, then push. Update the fork's remote default through a PR
  at each completed boundary; the ghq root remains the default mirror and only pulls.
  Use a merge commit when integrating measured child work into `feature/sycl`.
  Before retiring a finished child, verify its original revisions and
  needed reports are reachable from the pushed, retained `feature/sycl` or the
  fork default. Continue default integration through its PR separately; a blocked
  PR does not justify retaining a finished child. Do not squash, rebase away or
  force-push measured source revisions that retained results reference; preserve
  their original commit identities and recoverable inputs.
  When protected main permits only squash, its PR may publish a content snapshot
  after verifying every retained measured source/evidence commit remains an
  ancestor of the pushed, permanent `feature/sycl` and automatic head deletion
  is disabled. Keep that primary branch, merge the updated default back into it
  normally, verify original identities again, and open the next PR from it.
  This exception never squashes/rebases the measured primary or child history
  and never bypasses repository protection. The ghq default mirror still only pulls.
- Pin delegated source proposals to an immutable commit or a fully hashed source
  snapshot. Generate the patch against that same base, even if the main worktree
  changes during implementation. Review the complete patch and preservation of
  existing features before applying it; do not replace live files from stale mirrors.
- Retire finished remote/local child branches and worktrees after integration.
  Preserve branch-only reports and needed source as reachable original commits
  before deletion. Keep unfinished children only with a concrete task and review point.
- History preservation is not code integration or inference adoption. Record
  candidate origin, actual implementation, measurements and per-component decisions.
  After rejecting or superseding an experiment, remove its unused exports,
  build targets, command modes and fixtures once no named current consumer needs
  them. Recover closed candidates from their original Git commits; preserve
  independent correctness fixes. A numerical pass alone does not justify keeping
  an unused performance prototype in the active implementation.
- Import all Niko non-inference functions, including server, API, CLI, web UI,
  settings and setup. Track any unfinished port explicitly. When upstream retires
  a function, compare the cost of removing it with its ongoing maintenance cost;
  remove it only when that tradeoff justifies removal. An unused function with
  negligible maintenance may remain when removal costs more. Record the decision
  in the function ledger rather than assuming either perpetual compatibility or
  automatic deletion. Choose inference changes
  per component, including prefill and decode separately; retain the faster
  existing fork implementation. Measure unmodified upstream without local
  patches, including a configuration tuned for this hardware; default settings
  alone are insufficient. A prefill gain does not justify a decode regression.
  Conversely, assess a decode improvement independently of prefill. Design,
  tune and select independent prefill and decode execution paths by default,
  including scheduling and placement. Start with separate kernels and dispatch
  for each phase. Only share a kernel if independent comparisons select it
  as optimal for both phases at the relevant shapes. Share inference processing
  only when matched measurements show an advantage over independent paths.
  Record the benefiting shapes and phases and retain separate
  selection outside that scope. Existing shared processing without this evidence
  is a legacy arrangement to audit, not a qualified design decision.
  Make each owned inference function/kernel's actual use clear in its name:
  prefill-only, decode-only or common, including phase-qualified namespaces
  and adapters around external APIs. A common change requires measurements
  of both phases. If one worsens, preserve its old implementation and select
  the improved implementation only for the benefiting phase. If local
  separation cannot remove the effect, fix the enclosing architecture's
  coupling, including state/workspace ownership, weights/cache placement,
  initialization/configuration, graph lifetime, scheduling and handoff.
  Renaming alone does not establish separation. See the maintained
  [qualification constraints](docs/SYCL_NATIVE16_PREFILL.md#qualification-and-operating-constraints).
  When isolating a candidate in a legacy shared dispatcher, keep the existing
  prefill implementation and use an explicit phase/job policy for decode. This
  containment does not establish that sharing is faster. Do not mutate process
  environment variables between phases. For a prefill-only restoration or change,
  preserve the current decode implementation, configuration and placement, and
  verify its state handoff and repeated decode performance. Any decode impact
  from a prefill-only change is a separation defect to resolve, including
  handoff, configuration, placement or throughput changes; do not accept it as
  a cost of faster prefill. Keep the faster component selected for its own
  phase while resolving the defect. Hold the coupled deployment until fixed.
  Apply the same rule to decode-only improvements. Keep independent dispatch
  even when both choices currently point to one implementation. Report
  phase transition costs separately from steady-state work.
  Verify the actual
  call paths before attributing a regression. A failed whole-process comparison
  remains failed, but does not permanently reject a separately scoped component;
  commit a new phase-specific plan and criteria before gathering new evidence.
  XeStrata remains excluded from implementation adoption even if its
  measurements are faster.
- Trace the configured SYCL build's actual source resolver and entrypoint.
  A feature in the upstream root CUDA generator does not establish that its
  Arc engine implements it. Record existing Arc capabilities and the remaining
  shared CLI/API port obligations separately; neither requires a CUDA/HIP engine import.

### Measurement and GPU execution

- Identify the limiting hardware resource before choosing an optimization.
  Relate stage timings to actual PCIe bytes/bandwidth and overlap, VRAM traffic
  and bandwidth, GPU arithmetic/occupancy, CPU work and RAM bandwidth as relevant.
  Compare throughput to the applicable theoretical hardware limits as well
  as measured ceilings. Prioritize the bottleneck with the most recoverable
  critical-path time. Separate nominal peaks from sustainable rates.
  Use multiple published Ryzen 5000 bandwidth benchmarks as context for
  host memory limits. Match CPU, memory configuration and access pattern
  where possible and check the comparison against local measurements.
  Use measured hardware ceilings and compatible shapes/precision to estimate
  the possible gain; record an unmeasured ceiling as unknown. Kernel service
  time, GPU utilization and critical-path wall time are different quantities.
  Use a profiler when attribution is unclear, then collect clean speed samples
  separately. Use unprivileged `xpu-smi` for supported GPU metrics following
  the [profiling guidance](docs/RESOURCE_PROFILING.md). Keep EU counters
  unknown when unavailable. Only use a privileged sampler after the owner
  confirms a successful permission comparison and installs a fixed,
  argument-free metrics command. Never elevate the engine or grant general
  access to xpu-smi or its dump options. A stage percentage
  alone does not establish hardware saturation.
  Distinguish requested transfer bytes from measured bus traffic, job counts
  from arithmetic volume, and overlapping queue intervals from additive wall
  time. Do not add a printed aggregate to its constituent samples. Dense-model
  throughput and active-parameter counts provide context, but a ceiling needs
  the actual layer operations, tensor shapes, precision and data movement.
  Device-specific compiler flags and binaries are allowed for this PC; record
  them with the measured source and build recipe.
- For engine timings record process-wide user and system CPU deltas alongside
  elapsed time separately for prefill, handoff and decode. Keep phase selection,
  metrics and adoption independent. Identify any handoff already included in
  reported PP or TG. Check runnable delay and matched work before attributing
  slowdowns to competing applications. See [resource profiling](docs/RESOURCE_PROFILING.md).
- For host-side attribution, use disjoint accounting regions and report CPU
  time inside GPU waits, transfer preparation, submission and unclassified
  time separately. Check nesting, completeness and exception/error counts;
  an invalid or incomplete profile does not qualify an attribution. Report
  observer settings and overhead limits, and collect clean speed separately.
  If a profiler cannot collect under the current permissions, preserve that
  failed capability result and use bounded source instrumentation where useful.
  Keep unavailable hardware metrics unknown; a profiler refusal does not resolve
  the bottleneck or justify stopping independent tuning work.
  Adding counters or moving time from unclassified into a named category is
  attribution progress, not a speedup. Trace the complete called wrapper,
  including preflight checks, queue lookup, observers, internal waits and
  post-checks, before assigning its time to the operation named in a log.
- Follow [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Use the pinned upstream
  `bench.sh` for standard comparisons and the same maintained extension on both
  engines for added workloads. Adoption evidence includes the long-input and
  agent-session benchmarks, plus long generation with thinking enabled. Prefill
  comparisons need at least **32K actual input tokens**; **64K or longer** is
  acceptable for the 1000 tok/s target. Short inputs and component fixtures are
  useful diagnostics but do not replace long-input model measurements.
- Keep thinking enabled and provide context/output room for thought and an
  actual answer. Long-generation evidence needs at least about **1K generated
  tokens**, including thinking. Include both strong and weak draft-acceptance
  workloads for the active drafter. Confirm the classification from observed
  acceptance. A short prefill-only output does not qualify decode performance.
  Measure with prompt caching enabled. Only repeat a legacy configuration
  when a specific historical comparison needs it. Reuse existing evidence
  when sufficient and never run a cache-off control routinely.
  Before performance runs, qualify custom quantizations through the native
  1,048,576-token Qwen4 context, arbitrary prompt lengths and continuations,
  including automatic cache reuse and generation without an extra output cap.
  Use independent 262,144 reasoning and 131,072 final-answer token limits
  for measurements. Reject narrower harness or client limits. Keep component
  and readiness checks separate from performance evidence.
  The three Unbound performance
  workloads are summary, Japanese explanation and one combined Terminal-Bench
  session (cancel-async-tasks, log-summary-date-ranges, regex-log in order).
  Start a new inference process with empty cache for each workload. Keep the
  same process and cache throughout all three coding tasks. The server caches
  eligible requests automatically without a client cache-write directive.
  Keep repeated C++ results as historical ceiling evidence only.
  Separately run the eligible Terminal-Bench 2.0 set on Unbound Q4_K_M
  in idle GPU time. One Harbor/Pi trial per task in sequence, native 1M,
  total output cap zero, no added reasoning or answer caps. Preserve task
  timeouts, performance and scores. Yield at task boundaries for other GPU
  work, never preempt a trial. Continue independent implementation during it.
  Run Terminal-Bench through Harbor with Pi,
  a selectable API and rootless Podman. Use existing benchmark environments
  and verifiers without creating our own test containers.
  Report test outcomes and actual draft counts, including failures. Do not
  select tasks by acceptance or generalize a ceiling case to everyday coding.
- Compare matched configurations and workloads, recording actual read/reused
  tokens, placement, chunk size, cache state and drafter behavior. Separate first-use
  cost from subsequent requests and independent process repetitions. Repeat
  comparisons when variability prevents a decision, including decode alone when
  needed. Keep individual samples and spread; do not dismiss a slower result as
  noise without repeated evidence. Check past verified best results and their
  source/configuration when investigating a regression.
  Characterize input-length scaling before treating one length as representative.
  Retain actual token counts, total prefill time, pp and client TTFT over several
  short and long lengths. Separate first-use and warmed samples and execution
  routes. Compare simple approximate time models using residuals, held-out
  lengths and adjacent slopes; a fixed-plus-per-token model is only one
  hypothesis. Do not assume linear scaling or interpret a mixed-route intercept as
  a physical fixed cost. Revisit the curve after changes to placement, chunking,
  scheduling or context-dependent kernels; a full sweep is not required for every
  local experiment. Decode comparisons also state starting context, generated
  length and MTP acceptance, and characterize context/length dependence rather
  than generalizing one point. TTFT starts at the client request and ends at the
  first nonempty reasoning or content output, including thinking; ignore keepalive
  and empty/role-only stream events. Report it separately from pp and tg.
  Before collecting adoption evidence, commit the comparison order, repetition
  plan, acceptance criteria and stopping rules. Assess the proposed mechanism's
  gain separately from the throughput target and broader correctness gates;
  preserve failed outcomes rather than changing criteria after seeing results.
  Compare each smallest coherent unit separately, even when several parts are
  changed together. Include its required headers, callers, producer/consumer
  layouts and tests; compare independently variable kernels, placement and
  settings separately while holding the other units and workload fixed. Extra
  measurement effort does not waive these comparisons. When a change needs
  another unit to operate, use the same prerequisite in both arms. Justify
  inseparable edits and record the reference for each unit before measurement.
  Retain every unit's outcome, then validate the combination and any relevant
  interactions. An aggregate result alone does not qualify its constituent
  changes or excuse a phase loss.
  A run's `passed` or `complete` field does not imply that its performance gate
  permits advancement. Inspect the recorded decision and underlying samples;
  do not start a gated model trial when its component performance gate failed.
  A changed selection rule or acceptance threshold needs a new committed plan
  and new evidence; keep the original outcome intact.
- Compare the actual production entrypoint in both arms, including its dispatch
  and fallback costs, unless the committed plan explicitly isolates another
  question. Validate actual timed dispatch outcomes when routing can vary;
  startup flags and a successful preflight alone do not prove which path ran.
  Predeclare timing-batch eligibility, repetition and timer-overhead checks.
  A batch below its declared duration floor is ineligible; changing the batch
  plan requires new committed evidence. Keep reference calculations, resets and
  correctness checks outside the timed region unless they are the measured work.
- Qualify the advertised **262144-token physical context**, including filling
  it completely, tail/boundary cases, prefill-to-decode state and RESTORE paths.
  No output room at a completely full context is expected; crashes, invalid
  accesses and corrupted state are not. A smaller configured context or a
  successful component test does not establish this qualification. Distinguish
  API/CLI admission, which can reserve output room, from the engine's physical
  capacity: an admission rejection does not exercise the final context slots.
  Record the entrypoint and actual processed extent for a full-context check.
  Generated text need not be identical; use the numerical/task policy above.
- Main serializes builds, tests, GPU jobs, profiling and cleanup. Launch owned
  processes with finite time/output budgets. A tool observation timeout does
  not establish that its process stopped: inspect the existing handle and
  ownership evidence before retrying. Do not launch a duplicate experiment.
- Freeze the source, executable, helpers, fixtures, generated workloads and
  configuration pinned by an active measurement or A/B plan. Review planned
  edits against those inputs first; documentation outside the pinned inputs may
  proceed. Include transitive qualification readers: a metadata file is not
  independent merely because it is outside the benchmark source fingerprint.
  Edit research metadata during a run only when its qualification reader
  explicitly checks the consumed committed fields and isolates unrelated rows;
  otherwise defer the edit until closure. Returning one row does not isolate
  edits if the reader first requires the entire worktree file to equal HEAD;
  that still freezes the file during edits. Changes or missing fields in the
  actual qualification evidence must still fail admission.
  If an input must change, close the existing run honestly and commit
  a new plan before using it. Never update hashes to disguise a changed arm.
- Evaluate direct Level Zero command submission alongside SYCL for measured
  launch bottlenecks. Keep driver safety settings intact, including disabled
  direct submission in the driver. Verify results and phase-specific costs
  before changing the production path.
- Set SYCL, Level Zero, driver, profiler and experiment environment variables in
  the native child's environment before `exec`. Keep the process environment
  immutable after runtime/provider initialization. For comparisons, use separate
  owned processes or an explicit test parameter; do not switch arms with
  `setenv`/`unsetenv` while runtime or collector threads may read the environment.
  Review legacy fixtures that switch variables before reusing them. Floating-point
  state operations such as `std::fesetenv` are separate from process environment variables.
  Read each fixture's committed source and the startup settings required by its
  called production path before preparing its case; pair CLI arguments with
  their matching pre-exec settings and layout assumptions.
- Preserve the current workstation's qualified runtime safety settings from
  [the shared measurement environment](tools/sycl/measurement_environment.json),
  including copy-offload avoidance, disabled direct submission and the qualified
  queue configuration. Clean speed runs may remove observers, not these safety
  settings. A change needs a separately committed, bounded safety qualification;
  follow [the diagnostic policy](docs/ARTIFACT_RETENTION.md#temporary-diagnostic-collection).
- Before rerunning code implicated in a GPU hang, audit its bounds, USM/context
  lifetime, queue/event dependencies, collective participation and graph replay
  assumptions against the actual SYCL/Level Zero contract. Correct or isolate
  the suspected trigger first, then use a bounded small traced/validated check
  before a long model run, as specified in the retention document. Distinguish
  a host-process stall from a device fault; absence from `xpu-smi ps` alone is
  insufficient. Record fresh driver faults and process closure. Keep recovery
  actions separate from inference tests and consider other GPU clients before
  any reset/unbind; a headless process is not proof that it is independent.
  Keep the human-facing recovery entrypoint a shell script with a short, direct
  invocation; normal recovery must not require a long list of options.
  Once the trigger is sufficiently understood and a verified avoidance path
  allows safe execution, return to tuning rather than extending the incident
  investigation without a concrete unresolved question. Keep the separate Orca
  hang investigation outside the inference investigation.
- The user intentionally stopped `llama-server-qwen3embed.service`; leave it
  stopped. Do not restore it as measurement cleanup.

### Parallel research

- Keep the existing Orca agy advisor supplied with bounded independent
  investigations during tuning. Check the live terminal, unfinished assignment
  and quota before sending a new brief. On rate limiting check the actual
  reset time, revisit near recovery and resume the same unfinished assignment
  once capacity returns. Do not duplicate a live task, bypass quotas or switch
  accounts. This existing advisor uses named local reports in `.aget-notes/`
  with read-only source access. Main retains implementation, Git, builds and
  measurement. Apply the report review rules below. For new workers follow
  the separate launch and isolation requirements below.
- Create research workers through **Orca**, using its bundled `orchestration`
  and `orca-cli` guides, rather than Codex's built-in subagent tools. Repeat
  bounded, independent **gpt-6-luna** tasks throughout tuning while Main
  continues implementation, analysis and serialized measurement. Protect
  Main's continuity through the weekly Codex reset. At every usage check
  retrieve the actual reset date and time together with the usage, including
  before each delegation. Use roughly the last three hours in the current
  window for hourly consumption and exhaustion forecasts so changes in
  delegation are visible promptly. Compare that pace with the time remaining.
  If consumption threatens continuity, pause new delegation and
  reduce avoidable Main overhead, including repeated context loading and
  short polls during long measurements. Reserve Main's projected usage
  through that time using observed periods without delegation, plus headroom
  for variability and other work. Spend only the surplus on Codex research
  and native report reviews together. Allow for a review when dispatching
  each investigation. Reduce both frequency and concurrency or pause new
  delegation if the surplus is uncertain. Recheck consumption after each
  group. Treat announced special resets as exceptions and verify actual
  replenishment before using it. Aim for roughly five researchers only
  when the weekly budget and actual capacity permit.
  Select medium reasoning for ordinary Luna collection and finite source audits;
  keep native report review at the required max reasoning. State a different
  research effort explicitly when the bounded question warrants it.
- Shift scopes and share `bench/results/2026-10-15-pr6-recovery-audit/research-index.json`
  and relevant previous reports in every assignment. Prioritize this engine's
  measured bottlenecks, but also investigate general SYCL and transferable
  non-LLM GPU/ASIC optimization, including original technical blogs and papers.
- Label each research assignment **decision support** or **knowledge
  collection**. Main must not read knowledge-collection report bodies merely
  because they arrived. Keep them in the indexed file library for retrieval
  when a concrete implementation question needs them. Inspect only relevant
  sections of decision-support reports as needed.
- Specify a finite question and report budget for each fresh session. Research
  scopes must be broad enough to compare alternatives, applicability and
  counterevidence, while remaining one coherent investigation. Do not split
  into trivial fact lookups or fill reports with known context. Treat report
  length as a working budget, allowing enough room for substantive findings;
  review novelty and depth after completion before choosing the next scope.
  Give a report-only worker an isolated report workspace and enforce read-only
  access to product checkouts at launch. Its writable scope is the named report
  directory, not the shared product worktree. Keep the bounded Task/spec and
  source manifest in Main's control directory, with immutable source views in
  a separate read-only input tree. Preflight the actual collector's file-count
  and byte bounds before launch,including Main-generated files;see
  [temporary collection](docs/ARTIFACT_RETENTION.md#temporary-diagnostic-collection).
  After compaction the worker reloads that Task
  and returns its report or failure, rather than resuming Main's tuning work.
  Verify the actual submitted Task and write scope, not just terminal readiness.
  Include permissions for Orca lifecycle IPC; a custom workspace-write Codex
  launch must explicitly enable sandbox network access. Require a successful
  worker-side Orca status check before investigation; Main's connection alone
  does not establish that the worker can send its completion message.
  Preserve the normal filesystem protections and report-only task scope.
  Apply scope corrections to new tasks, without steering running researchers.
  Research may write only its named report, with sources, applicability and evidence
  limits; it must not run builds, tests, GPU jobs, profilers, process inspection,
  Git commands or product edits. Do not interrupt or steer a running researcher.
- A returned report is not proof of worker/process closure. Check the existing
  task, dispatch and terminal handles before retrying, releasing or replacing a
  worker. Keep an unconfirmed completion pending; do not infer success from
  an idle prompt, forge a worker receipt or start a duplicate task. Record only
  the useful result and remaining ownership issue in the existing index.
- Keep the long-lived **agy** advisor tab open. For every other Orca worker
  Main creates, close its dedicated tab as soon as its assignment has finished.
  Use Orca's automatic release when available. Omit `--keep-open` and check
  whether the dispatch owns the terminal and schedules release.
  Check the exact handle, dispatch outcome and pane ownership as described in
  [artifact retention](docs/ARTIFACT_RETENTION.md#temporary-diagnostic-collection).
  Check for leftover unused worker tabs on resume. Report review can continue
  from the saved files after closing a tab.
- Delegate completed report review for scope, depth, redundancy and indexing to
  a **native Codex subagent using gpt-6-luna with max reasoning**, rather than
  Orca. This is the explicit exception to Orca research dispatch. The reviewer
  reads reports, pins their hashes, records corrections and retrieval metadata,
  and returns a short operational digest and next-scope recommendations to Main.
  Main does not load the original collection reports or a long technical digest.
  A coordinating subagent between Main and researchers is optional. Do not steer
  active researchers; apply scope changes to fresh bounded sessions.
- Before dispatching a recommended scope, check its short eligibility metadata.
  Require `schedulable_now=true` and recorded evidence for its prerequisites.
  Keep conditional scopes with missing prerequisites in the index for later;
  do not start a session that can only report that its prerequisite is absent.
- Keep findings in files for review; commit only substantive reusable findings
  or information supporting a current decision. Do not commit every completed
  report or its dispatch/spec/review paperwork automatically. Normal Git history
  is the archive for closed work; prune the active library and index rather than
  retaining stale reference chains. Research is not implementation adoption.
  Main implements and exclusively manages testing and
  GPU work. Following the user's 2026-10-16 resource-limit instruction, do not
  launch new **gpt-6.1-sol** workers through Orca or native Codex. Already running
  workers may finish without intervention. Continue the specified **gpt-6-luna**
  research and native **gpt-6-luna max** report review; do not substitute another
  expensive implementation model.

### Project references

Use the project-only [strata-upstream-sync skill](.agents/skills/strata-upstream-sync/SKILL.md).
Its files live in `.claude/skills/strata-upstream-sync`, exposed by the relative
`.agents/skills` link. Do not install it in user-wide skill directories.

- How the engine works, every measured number, the API and all settings: [docs/DETAILS.md](docs/DETAILS.md) and
  the [paper](docs/paper/Strata-Paper.pdf).
- AMD (HIP) build and validation: [docs/AMD_HIP.md](docs/AMD_HIP.md); multi-GPU: [docs/MULTI_GPU.md](docs/MULTI_GPU.md).
- Setup's own tests run without a GPU or downloads: `python tools/test_setup_<name>.py` (for example
  `tools/test_setup_amd.py`, `tools/test_setup_choices.py`).
- Keep the docs' style: plain words, measured numbers with what they were measured on, no claims without a
  measurement.

## Measurement and diagnostic artifacts

Follow [docs/ARTIFACT_RETENTION.md](docs/ARTIFACT_RETENTION.md) for every measurement and investigation.

- Store local work notes and drafts in `.aget-notes/` using the user's Git
  excludes. Follow the [local notes policy](docs/ARTIFACT_RETENTION.md#active-files-and-git-history)
  when a note contains code or references an earlier local artifact.
- Apply retention rules to tracked files, untracked files, external state,
  build outputs and project caches, including everything under `bench/`.
  Retain information only for a named realistic future consumer and review point;
  check whether reachable Git history already supplies it. Completing a run,
  producing debug output or reviewing a report does not justify retaining it.
  Delete unnecessary information rather than bundling, compressing or moving it.
- Keep maintained source and compact current decisions: exact configuration,
  source/binary identity, useful individual samples, correctness/fault outcomes
  and limitations. Do not commit every measurement file, debug output, build
  receipt or process lifecycle. Retire superseded files to reachable Git history;
  resume from committed decisions without separate checkpoints or progress backups.
  Promote reusable fixtures/tooling into maintained source locations instead of
  retaining duplicate proposals or one-run controllers beside results.
- After a superior performance result or a useful comparison milestone, update
  the single [performance CSV](bench/performance-records.csv) in addition to the
  detailed result. Preserve earlier milestones through compaction and later
  improvements. Follow [the CSV rules](docs/ARTIFACT_RETENTION.md#performance-record-csv)
  for committed evidence, metrics, conditions and qualification; check it before
  reporting the best known performance or choosing a speed reference.
- Decide the minimum retained result fields before collection. A single large
  JSON or report containing full parser output, per-layer arrays, repeated
  diagnostics or full histograms is still raw evidence; combining it into one
  file does not establish a need to keep it. Retain those details only for a
  named question needing the actual values; otherwise record the useful samples,
  conservation checks, conclusions and limits, with a pinned source/history link.
- Keep **one latest known-good engine build** by default; retain another only for
  a **named imminent comparison**, normally at most two generations for A/B.
  If a comparison needs both independent phase references, use the
  [retention policy's bounded third-generation rule](docs/ARTIFACT_RETENTION.md#rebuildable-binaries).
  The newest build is not known-good merely because it compiled; select the
  retained generation from completed applicable validation.
  Count generations across all project worktrees, output paths and renamed copies.
  Record the consumer and retirement point in the existing compact result.
  An unspecified future comparison, closed experiment or new build does not
  extend an old generation's lifetime. Do not wait for storage pressure.
  Keep project-generated executables, libraries, objects, JIT/native dumps and
  disposable build trees outside Git, including the current generation.
  Installed toolchains/runtime dependencies and model weights are separate assets.
- Before building a measurement executable or running a fixture, commit the
  exact source, local changes, generated inputs and build recipe/options; pin
  compiler/dependency versions and environment.
  Verify those committed inputs match the ones used for the measured executable.
  Record the tested source revision and binary hash with the result, separately
  from the later commit that records results or documentation. Do not label an
  existing executable with the current HEAD merely because a new report was
  committed. A nearby commit, source path or binary hash alone does not establish
  recoverability.
  Include benchmark/controller changes and generated workloads in this check;
  committing them later does not retroactively qualify a different measured
  snapshot. Preserve and reconcile the original inputs when a mismatch is found.
- Keep an executable's original native-source revision distinct from a later
  controller-only admission revision. Reuse a previous build's qualification
  only after proving that all relevant native inputs, recipe, executable and
  required fixture bytes match that qualified build. A matching engine hash
  alone does not qualify different fixtures or changed native inputs. Record
  the scope of the reuse; a controller update does not establish a new native
  build or a new GPU validation result.
- Before overwriting a validated build's directory or filename, preserve and
  hash-check its executable and required same-build fixtures at a named external
  fallback path. Record their source/recipe and qualification consumer; count
  this generation in the same quota. Successful compilation alone does not
  qualify its replacement. Keep the fallback until applicable validation or
  comparison closure explicitly selects the validated generation to retain.
- Close comparisons in this order: **commit useful results, select the validated
  generation, verify original inputs are recoverable, retire the extra build**.
  Retrieve the recorded source/recipe from reachable Git history and compare it
  with the exact final build's source identities before deleting its last copy.
  Preserve original measured commits and referenced inputs through integration
  into the fork default. Build retirement may use exact inputs recovered from
  the pushed, retained `feature/sycl` branch; verify its remote ref and keep the
  measured commits reachable until default integration. A blocked PR alone
  does not justify unused binaries. Branch retirement still requires the
  integration checks above. A matching binary/receipt hash proves artifact continuity,
  not source recovery; a seed, similarly named or later build is not proof.
  Reconcile uncommitted measured inputs before removing their last source/build copy.
  If recovery remains unresolved, record a temporary provenance hold with exact
  missing inputs, current consumer, next bounded action and review point in the
  existing result. Keep it distinct from qualified comparison builds. An orphan
  binary does not recover its source or justify unrelated logs/caches/duplicates.
  If bounded recovery establishes that the required original inputs cannot be
  recovered, preserve the compact provenance failure and retire the unusable
  binary; do not renew a hold indefinitely or count it as a validated reference.
- Before retirement, trace current build, measurement and qualification scripts'
  actual file dependencies. Distinguish required executable/fixture bytes from
  a source receipt consumed only as provenance. Commit any necessary consumer
  update to the selected validated generation before deleting its inputs, and
  verify the affected admission check at a serialized safe boundary. A historical
  path in a receipt alone is not a live dependency. Keep only the required
  evidence; one consumed receipt does not justify retaining an entire old build.
- After closure and evidence verification, retire successful full API traces,
  repeated polling/synchronization logs, raw profiler timelines and duplicate
  kernel windows. Keep one useful diagnostic per distinct unresolved mechanism,
  with relevant error, progress, stack/registers and driver dump; retain another
  instance only if it adds evidence. Failure status or signal name alone does
  not decide retention. Do not change original outcomes or weaken validation.
- Keep full traces only for a question requiring complete history, with an owner,
  finite byte budget, consumer and review point. Keep raw tensors/sessions only
  for a named current comparison/RESTORE consumer or unresolved numerical failure.
  Retire superseded captures after recording useful comparisons and hashes, and
  review the exception again when its question is resolved or superseded.
- Serialize cleanup with builds/tests/GPU work/profiling; never touch an active
  run or its last required fixture. For tracked deletions, record the reachable
  source commit and reasons; Git's diff supplies paths/blob hashes. For untracked
  or external deletions, record explicit path/hash/reason beforehand. Keep compact
  useful evidence in Git and necessary large captures outside it.
- At each work boundary inspect actual paths, generations, file counts and bytes;
  a policy, deletion plan or current-build-only inventory is not completed cleanup.
  Retire closed output, remove stale index/path references after verified deletion
  and carry concrete remaining holds in the existing result. Do not create another
  progress backup, build archive or permanent cleanup inventory. Keep benchmark
  directories browsable by removing unnecessary information, rather than splitting
  it into more directories. Retaining the latest engine does not establish that
  older roots were retired.
