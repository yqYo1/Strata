# Personal fork: upstream integration

This personal fork uses **Niko1221/Strata** as its only upstream and targets this
PC's Intel Arc B570, Ryzen 5 5600X and 128 GB RAM. CUDA/HIP inference work and
upstream contribution are outside this task. XeStrata is a performance reference
only; its code, helpers, tests and design must not be copied or adapted.

Use the project-only [upstream sync skill](../.agents/skills/strata-upstream-sync/SKILL.md)
and [AGENTS.md](../AGENTS.md). Work remains on `feature/sycl`; promote completed
work through the fork's PR while preserving measured source commit identities.

## Current checked state

The [upstream status](../bench/results/2026-10-15-pr6-recovery-audit/upstream-status.json)
records actual fetch and remote-ref observations, separately from integration.

| Item | Recorded state |
| --- | --- |
| Last actual check | 2027-01-02 05:38:17 UTC / January 2 14:38:17 JST. Fetched main and two annotated releases in the independent ghq clone and the fork. Remote HEAD, main, published release and peeled tag agree. |
| Observed upstream | `3a78c82f1db91b6caccec3d5a8b0a4a284372aa0` |
| Published release at that check | v0.2.49 at the observed main commit |
| Next check at the approximate 48-hour cadence | 2027-01-04 05:38 UTC / January 4 14:38 JST |
| Current upstream Python/setup/control/server/API/CLI/Web import | Partial import from `146df3c4` plus individually tested ports, including GPU-list ordering, server/Web fixes, offline DFlash2 pack readiness and Responses tool history. Service and app changes remain open. |
| Complete native function ledger and required-function port | Incomplete |
| Unmodified, hardware-tuned upstream performance evaluation | Incomplete |
| New inference adoption from this check | None |

From v0.2.47 (`03bfd7fa6b43`) through v0.2.48 (`0ad1f3d24c20`)
and v0.2.49 the two intervals contain 277 and 251 commits.
The full diff without rename detection has 467 added, 858 modified
and zero deleted paths. The MIT SYCL tree
`226d0e56c1a8bcbbbd8f1dc7f2f3b4b22ddf3ef2` changed in 30 commits.
Feature retirements still require individual review.

| Slice | Disposition and next check |
| --- | --- |
| Terminal (234), including serve (81) | Ported the Responses input ordering fix below. Still check custom-call constraints, SSE, caller metrics and opt-in process lookup, replay and images, multi-chat KV sizing and opt-in spill persistence (#12619), settings, CLI, setup, control, tools, tests and Web history. Keep model restrictions. |
| App (353), tools (16), docs (192), workflows (8), root (3) | Pending. Follow settings registration through host and desktop, launch plans, localization, packaging gates and user instructions. |
| Engine (519), including SYCL (81) | Inspect native CLI and API behavior, including the KV help floor, PSTAT and Linux Sysman memory reporting. Check per-context cache lifetime and request-scoped adaptive placement. The fork kernel in src/kernels/sycl/elementwise.cpp already iterates tokens times heads with a 3 by 5 test. Keep the b699dafc77 fix open for the separate historical G25 generator, whose helper stops at one token. No change to that pinned build. |
| Qwen4 PP | Compare route publication, staging, prompt panel reuse, long QSA selection, HC workspace and partial residency separately. The tuned B70 and Lunar Lake defaults do not qualify B570. Preserve Flash-Next dispatch and the fitted PP route. |
| Qwen4 TG | At v0.2.49 engine/sycl/src/core/verify.cpp lines 874–888 require all-resident planar type 14 for the bounded greedy head. Our Unbound type 8 layout fails that guard. Follow DFlash2 independently, including q4s_prompt_ and SG16 gating in dflash2.cpp lines 244–247, target scoring, batched projections and commit. No transplant or speed claim. |

Responses #11839 reproduces when text follows calls before reversed
results. Adapted only the assistant branch from Niko MIT
`a27265a6ddacdd383e41b3d6a0d76a4b8fde21ce`
(`terminal/serve/responses.py`). New fork tests cover both
item orders, template equivalence, blank text, custom calls, reasoning
and separate turns. The three failing cases pass after the change.
Run `python -B -m unittest serve.test_responses` with the existing
upstream-host-tests-146df3c4 environment and uv's temporary
jsonschema 4.26.0 overlay. All 48 pass with mock inference.
The GPU experiment uses a separate pinned service. Unmodified
default and B570-tuned Niko comparisons and older holds remain open.

Since v0.2.44 (`464a7bde8c67`), v0.2.45 (`233fe3b3d560`),
v0.2.46 (`d339af10f773`) and v0.2.47 add 453, 18 and 177
commits. The interval has 3322 changed paths without rename
detection. Engine accounts for 1288, app 1611, terminal 318,
tools 60, docs 34, CI 7 and root 4. The MIT SYCL tree
`0c640d83e0c23ab1c37f2058a6433895f9ac1771` has 108 changed
paths across 36 commits. Both the existing independent ghq
clone and the fork's upstream remote have the target. Neither
working tree was switched.

| Slice | Status at this check |
| --- | --- |
| Launch, settings, host, desktop and cards | Pending. Check launch-plan resolution, caller detail persistence and Flash-Next capability limits including b0b453b272. |
| Terminal service, control, installer, CLI, tools and tests | Pending. Check Intel free-memory selection (441332ec2b), API parity and configuration propagation before importing. Keep excluded models disabled. |
| SYCL slot offsets | Inspect the regrow and retained-graph fix 30cc510d85 for applicable ownership transitions. The current serial experiment uses fixed slots. Test expansion separately before enabling elastic behavior. |
| Qwen4 TG | At the pinned target, engine/sycl/src/core/native_head.cpp:189-195 opts only 14/13/12 into Wave-4 host prewarm. Type 8 (Unbound Q8_0) skips it. verify.cpp:2912-2924 prioritizes a ready bitplane head. Evaluate that actual Q8 path separately, including draft and sampling. Do not assume 561c4db04d accelerates this model. |
| Qwen4 PP and Flash-Next | Check slot lifetimes, prompt staging extents and geometry dispatch independently in the unmodified SYCL build. Keep the previously measured fork routes. |

Full function and retirement review, provenance checks for imports,
unmodified default and hardware-tuned measurements, and all previous
holds remain open. The G25 component and fitted worker results measure
the fork only. No source from this interval in those comparisons.

From v0.2.42 to v0.2.44, 48 commits changed 256 paths without
rename detection. The 159 engine paths concern other model trees
and the engine version. The supported `engine/sycl` stayed at
`4e2adf155a2b`, with zero commits there. No kernel replacement.
Keep the earlier BMG component, provenance and unmodified tuned
evaluation items open. The other paths comprise terminal (50),
app (18), docs (18), tools (9) and two root files.

* Port the shared history option aliases (1fc7ca502) and
  context memory error translation (e88329f1a) from the Niko
  MIT terminal service into the fork's serve tree. Adapted
  Chat and Anthropic handling plus explicit history choice on
  Responses so all three entry points agree. Only the history
  flags change. Unspecified requests keep the template default.
  Translation follows the fatal-GPU check on the two existing
  request paths. Test preserved history, the prompt-key change,
  error detail and native pipe recovery before integration.
  Keep the pinned G25 service unchanged for measured comparisons.
  Commit 804ae57b97 passed the new tests, but an existing
  incremental prompt test could not import its fixture. Restored
  the Niko conversation generator from the same tag (blob
  17b5a92eeb51) with the fork pack loader at 07015cc5ce.
  All 60 focused tests passed using the installed IQ3_S
  Flash-Next tokenizer and the byte fixture, Jinja 3.1.6 and
  MarkupSafe 3.0.3. Reproduce using the pack tokenizer directory
  as STRATA_TOKENIZER and python -m unittest with
  serve.test_frontend, serve.test_fatal_recovery,
  serve.test_responses.Parsing, serve.test_server.ConfigReasoningEffort
  and serve.test_server.IncrementalPrompts. No GPU or packaging
  qualification from this test.
* The new parallel flag and zero floor are used only in the
  excluded Hy4 route. Leave Qwen's launch defaults alone.
  Carry the optional threshold into the outstanding generic
  cache budget helper port. Model deletion needs shared inode
  as well as normalized path checks during its control port.
* Check shared discovery, download accounting and model removal
  in setup, terminal and MCP, plus selector, config validation
  and package updates in the app. Keep model-specific converters,
  settings, availability and launcher routes for Hy4.1-Flash,
  NemoChonk and DeepSeek outside scope. This inspection does
  not qualify a service port or a model benchmark.

Since v0.2.40, 170 commits changed 420 paths without rename
detection, including 180 engine (21 SYCL), 149 terminal and 51 app.
SYCL tree 4e2adf155a2b. Review borrowed staging tracking (4e8b80807)
for Flash-Next and Alchemist compatibility (29bc7cd2e). Check
lineage before evaluating packed expert and projection changes
(8708b59b1, a6a17df05) and Wave-2 (0dbc5b13d). Keep the earlier
community provenance hold. Test unmodified tuned upstream separately
from the G25 work. Pending service and app review includes SSE framing
and abort drain, XML tool argument preservation, reasoning boundaries,
pinned package detection, proxy and long answer timeouts and chat
deletion. No port, benchmark or inference adoption in this check.

From 69332f62 to v0.2.40, 121 commits changed 1209 paths
without rename detection. Of these, 804 are engine paths (101 SYCL),
257 terminal and 70 app. SYCL tree c3ac888e5806 includes new BMG
direct expert and parity paths. Hold the 642d27b6a community imports
for provenance review, then evaluate PP and TG independently on
unmodified tuned upstream. Check local GGUF offers, Qwen4 vision
disable and cache controls, trained context, VRAM reserve, SSE recovery
and Web settings. No model expansion, port or benchmark in this check.

At the previous check, since v0.2.34, 671 commits changed 424 paths without rename detection,
including 181 engine, 103 terminal and 82 app paths. The v0.2.36.1
tag peels to 5e99cab09dee, one commit behind main. The release API
still returned v0.2.36. The engine/sycl tree remains 95cf0dd6b181.
Keep NemoChonk outside scope. Review terminal service tier validation
and standard usage reporting, prompt_cache_key routing removal,
cancellation and memory notifications, settings and app changes.
No ports or speed comparison in this check.

The v0.2.33 to v0.2.34 interval has 247 commits and 382 paths
without rename detection, including 124 engine, 139 terminal
and 65 app paths. The 37 SYCL files include indirect batch
graphs, a shared KV pool, wide INT8 XMX kernels and HV32 GDN.
The MIT source in `engine/sycl/include/strata/kqp_b70.hpp`
rejects G21 and requires at least 28 GiB. The launcher in
`terminal/serve/kqp_default.py` restricts the B70 default to
Windows. Keep the Linux B570 dispatch unchanged. Check explicit
variants 7 and 8 in the upstream `gdn_parity` prefill fixture
for the 128/16/32 geometry independently of automatic selection.
These upstream IDs do not identify the local G25 implementations.
The signed plane interaction at f1cffaeb5c used the G25 build.

Review parallel launch limits, package markers, card selection,
first-run UI and Qwen4 server changes in the outstanding function
ledger. Check shared KV ownership and PLE history before evaluating
any batch changes. The prior unsupported SYCL pool decision below
applies to the earlier revision. Neither upstream performance nor
component parity on B570 has been established for v0.2.34.

The interval from `a88dd186` through v0.2.33 contains 316 commits
and 375 paths with rename detection off, including 156 engine,
110 terminal and 68 app paths. The nine SYCL changes include
grouped XMX prefill for selected low-bit expert layouts. Check
`engine/include/strata/prefill/kq_group.hpp` before benchmarking.
The Q2_K/Q3_K or eligible Q2_0 gate excludes the current Unbound
Q4_K_M layout. The local v0229 native expert manifest has 27 layers
with GU/down types 12/12, two 12/14, five 8/12, five 8/14 and one
8/8. None use type 10, 11 or 42. The automatic route also requires a build without
oneMKL. No prefill or decode adoption. The DFlash2 signature change
rejects the new nonzero convolution block length on SYCL.

Track terminal launcher and control settings, the calibrated
profile switch, host configuration validation, vision and browser
changes in the outstanding function review. The three new
`terminal/serve/server.py` child environment calls target NVIDIA
main-route settings. Keep Intel defaults unchanged. Verify the
actual Arc allocation sizes before evaluating any dense weight
pooling. The upstream NVIDIA allocation result cannot establish
the corresponding saving on Arc. No checkout or measurement change.

The 170 commits from `7db50583` to `a88dd186` touch 310 paths with rename
detection off. The five changed SYCL files cover shared KV argument guards,
null RoPE table checks and disabled timing switches. Keep the SYCL pool
unsupported. Review the guards with the shared declarations and test the
timing controls separately for prefill and decode. No throughput change
has been established. The pinned Unbound comparison stays on 0178.

Pending terminal work includes ModelScope selection, parallel downloads,
updates, draft tap selection and Qwen4 chat cache replay (`40d051b82`).
The Arc launcher uses the selected engine's terminal directory. Check
replay there with the matching server and web history tests. Preserve
the supported model list and keep incomplete and edited replies excluded.

The 156 commits from v0.2.29 through `7db50583` touch 482 paths with rename detection off.
Review terminal setup, CLI and monitor behavior, web attachments, translations,
settings and MTP packaging. Compare Q4S expert loading, grouped prefill and
verification separately on compatible assets. The 16 SYCL paths changed since
the pinned 0178 source include no changes to the ESIMD prompt attention file.

The December 2–4 interval contains 1,052 commits and 2,260 changed
paths with rename detection off. The engine, app and terminal account for
1,630, 279 and 233 paths. The initial Qwen Arc review identifies the default
Battlemage ESIMD dense GEMM tile change at `1109ad7b3`, the no-drafter
spec-2 and VRAM-reserve settings at `2258fe543`, and the platform-specific
DFlash2 fast-mode selection at `f875ea080`. Check which paths Linux B570
actually selects. Evaluate GEMM and drafting width independently, keeping
the current fork's qualified speed reference. Review shared server,
setup, app and CLI behavior separately from new model-family launch support.
The exact tagged unmodified comparison and full function ledger remain
pending while the fork's 96K comparison runs.
[v0.2.25 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.25).

At that tag, the Linux release recipe compiles `engine/sycl` with
`STRATA_SYCL_PARITY=OFF`, `STRATA_SYCL_IQ_DECODE_FAST=ON` and no AOT device.
The Linux dense GEMM dispatcher chooses oneMKL by default. Selecting the
engine's own GEMM takes `STRATA_DENSE_XMX=1` in this build. The ESIMD tile
also requires the `STRATA_XMX_SG16` compile definition that CMake enables
for Battlemage AOT. For the B570 comparison, build the same tagged sources
first with release-style JIT, then with `STRATA_SYCL_AOT=bmg-g21`. Compare
the default dense dispatcher in both and isolate the own GEMM and ESIMD
choices on the latter executable with the same drafter. Verify actual
`T >= 32`, aligned operand/leading-dimension and K-multiple-of-16 dispatch
before attributing any change to the ESIMD tile. Preserve the qualified
workstation runtime settings and measure with the tagged `tools/bench.sh`
after the serialized build and admission checks.
[Tagged Linux build recipe](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/tools/packaging/build_sycl_linux.sh) ·
[Tagged dense GEMM dispatcher](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/src/prefill/gemm.dp.cpp#L826).

The tagged Intel server applies its width policy after it resolves the
drafter arguments. The single-Battlemage branch rewrites setup's `--spec 4`
to `2` when `--mtp` is absent and the user has no explicit width. The separate
two-card branch covers its MTP pipeline. The default SYCL DFlash2 launch
prepares `--spec 6`, so the single-card rewrite leaves that width intact.
The legacy draft vocabulary form can also supply `--mtp DIR` without loading
an MTP layer. Verify the final native arguments and selected runtime width in
the tagged benchmark. The reviewed shared-launch map supplies the custom Qwen
discovery, configuration, API and UI items for the pending function ledger.
[Tagged server hook](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/serve/server_intel.py#L329) ·
[Tagged Intel width policy](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/terminal/strata_control/intel_spec.py#L81) ·
[Tagged drafter arguments](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/terminal/strata_control/drafting.py#L1822).

The tagged Linux SYCL DFlash2 path requests width six and confidence 0.6.
The engine saves the draft vocabulary path and clears the MTP layer
argument before loading. Suffix drafting is on by default in the engine.
When enabled with `--spec 6` and no explicit `--mtp-max-t`, it reserves
eight verifier rows and leaves the DFlash2 window maximum at six.
With suffix drafting and lookup chaining disabled, the same DFlash2
setting reserves six verifier rows. The head proposes up to five
tokens, subject to `--draft-cap` and `--mtp-max-t`. Confidence and the
first-window rule can further limit executed width. Keep the first
unmodified setting intact. For a separate four-versus-six comparison,
hold the draft sources, pack, confidence, KV, expert placement, prefill
and compiler mode fixed. Record the allocated capacity, executed widths
and drafts per window. The fork's width-five test with 33,217 fresh inputs
and draft confidence zero gave 14.29 tok/s versus 15.81 at width four.
The widths generated different outputs. The upstream width-six result
remains open and the fork keeps width four selected.
[Tagged suffix capacity rule](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/src/program/generate.cpp#L2588) ·
[Tagged drafter initialization](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/src/program/generate.cpp#L4533) ·
[Tagged verifier and drafter capacity](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/src/program/generate.cpp#L7934) ·
[Fork width comparison](RESOURCE_PROFILING.md#dflash2-expert-service-and-placement).

For the unmodified comparison, the existing Niko ghq clone has the peeled
release at `origin/main`; its checked-out legacy `main` is a different source.
Materialize an isolated view at `781d7d55abe30e99eb9394a8601f68536cf99f6c`.
Use a direct `engine/sycl` CMake Release/Ninja build of `strata`, with the
release's parity-off, fast-IQ and `-Wl,--build-id=sha1` settings. Pin the
oneAPI 2026.2 compiler, MKL, runtime/provider, build dependencies and commands
before the serialized build. Use a fresh build root for each device-code
configuration. The native launch uses the tagged
`engine/sycl/serve/server_intel.py --engine strata --config <config> --host 127.0.0.1`
with the matching local Qwen assets and the measured executable. Record both
the requested and final native arguments, including pack, draft vocabulary,
effective draft width, context, KV placement and chunk size. Preserve the
workstation safety settings, then admit each executable with a bounded check
before collecting speed. AOT versus JIT measures a build configuration change;
oneMKL versus XMX is a separate comparison on the same AOT executable.

The local upstream `origin/main` resolves to the recorded release commit
and tree `96400300b94b1f309160ae0845baf5e8f36643f7`. Its release build uses
Strata's CPU quantization and does not link ggml with parity tests disabled.
The tag has no Git submodules or vendored `engine/third_party/sycl-tla` tree.
Keep the first JIT and AOT builds on the release dependency defaults. Adding
an external TLA checkout would enable another expert-kernel build option.
Compare that separately if its actual execution path is relevant. Record
the resolved oneMKL headers and libraries. The retained fork reference uses
MKL 2026.1, while this host's `mkl/latest` now points to 2026.2.
[Tagged SYCL build and dependency selection](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/CMakeLists.txt#L205).

The tagged native parser recognizes the fork's measured arguments except
`--prefill-strategy throughput`. For a settings-matched run, use the
tagged engine's own prefill path with `--prefill 8192`, and verify the actual
chunk, KV and expert placement before comparing timings. Keep this arm
separate from the tagged defaults. The tag also supports `--prefill auto:N`
with maxima of 8192, 16384 or 32768. A larger chunk is a separate prefill
comparison, gated on memory admission and unchanged decode placement.
Keep the same Qwen pack and observed native DFlash2 configuration for that
comparison. Parser recognition does not establish model-asset compatibility.
[Tagged native argument parser](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/src/program/generate.cpp#L2058).

The tagged container wrapper forwards `UR_*`, `NEOReadDebugKeys` and
`STRATA_COPY_ENGINE`, while bare `EnableDirectSubmission` needs explicit
forwarding. Use the direct native launch above and verify the actual child
receives `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1`, `NEOReadDebugKeys=1` and
`EnableDirectSubmission=0` before native runtime initialization. Set
`STRATA_COPY_ENGINE=0` in the bounded admission to disable upstream's native
Level Zero copy engine. This still leaves the upstream prefill copy helper's
separate in-order SYCL queue. The source audit found no equivalent to this
fork's same-queue policy. Before the 32K suite, allow up to five minutes
for one pinned startup and a short transfer/compute check of the actual
queue dependency and normal owner teardown. Treat these controls as a
common safety envelope across the unmodified default and tuned settings.
The source audit has no runtime qualification.
[Tagged wrapper](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/serve/strata-sycl.sh#L29) ·
[Tagged native copy selector](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/src/core/copy_queue.cpp#L75) ·
[Tagged prefill copy queue](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/engine/sycl/include/strata/prefill_copy_queue.hpp#L9).

The tagged `tools/bench.sh` changes into `terminal` and requires
`terminal/.venv/bin/python`. The tag contains `terminal/tools/strata_bench.py`
and its three local imports `ab_engine.py`, `agent_turns_bench.py` and
`serve_load.py`. These files belong to the same source view as the shell
entrypoint. Use that same client against both separately owned localhost
servers with `--long --think --runs 3`. This includes the agent suite by
default. Record actual fresh 32K input counts and separate startup from request
TTFT. The tagged long prompt caps generation at 24 tokens and the agent caps
each turn at 64. Use one identical revision of the fork's maintained
`--long-generation` extension against both servers for sustained generation,
including thinking and observed drafter agreement. Keep these long-generation
samples distinct from the tagged suite's short continuation clocks.
[Tagged shell entrypoint](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/tools/bench.sh) ·
[Tagged benchmark client](https://github.com/Niko1221/Strata/blob/781d7d55abe30e99eb9394a8601f68536cf99f6c/terminal/tools/strata_bench.py).

The import record covers 630 changed paths in its named scope, including the
current setup/model catalog, Python control and server/API/Web code, CLI
integrations, packing/tokenizer helpers and upstream host tests. It preserves
the local owned-file console shutdown repair and existing setup/benchmark
adaptations. Focused configuration, streaming, API and CLI changes have their
own host evidence; that does not complete the native function ledger or full
host validation. The interval's changed source and partial status are recorded
under `current_sync.functional_import` in the status file.

The November 26 check adds 321 commits and 482 changed paths after
`6a6db7ff5`. Initial Qwen-facing scopes cover agent-session prefix reuse,
the custom Responses tool keep-alive, update resume, and chat working-folder
preservation. The custom Responses keep-alive from `e83de74d7` is ported in
`26b95ce99` at the assembler's output boundary. The scripted HTTP regression
at `630fd80d3` reproduces zero keep-alives during held custom input before
the fix. Afterward, the three new cases pass, including the complete custom
argument and ordinary function streaming. Responses and write-timeout
validation records 49 passes and one optional `jsonschema` skip. The
broader run that includes the stream-ownership module reaches its 130-second
deadline and remains open for separate verification.

The retained Arc verifier uses completed GPU events and its
host expert callback. The compiled SYCL path at `968e71988` sets the
all-resident device planner to false. Keep this host fallback. Revisit the
upstream `a7eb7c6c8` admission guard if an explicit no-host mode is added. The
normalization change in `ed5bff88c` is in the root GPU source. Niko Arc
selects `kernels.dp.cpp`, and this fork's compiler census contains its own
`prefill/sycl/postops.cpp` implementation. Their numerical and runtime
comparisons are separate work. The reviewed reports are indexed in the status
file.
The release publishes Qwen SYCL engine 0.1.69 and main adds libgomp packaging.
Track the selected unmodified build and measure both default and tuned
configurations on this B570. The required-function ledger and model
performance evaluation remain open. [v0.2.21](https://github.com/Niko1221/Strata/releases/tag/v0.2.21) · [v0.2.22](https://github.com/Niko1221/Strata/releases/tag/v0.2.22).

The prior 152-commit wave through `6a6db7ff5` changed 835 paths.
Its Qwen-facing feature review covered model discovery and API schema, setup and
installer changes, conversation branching, and SYCL device-loss propagation.
Evaluate the Battlemage grouped expert path, GDN pairing and tiling, Unsloth
multi-row SYCL formats, and cold-expert CPU SIMD as individual components.
The upstream benchmark uses the unmodified source under `engine/sycl/` and
the matching `tools/bench.sh`. Its execution and hardware-tuned comparison
remain pending. The exact prior decisions and model-discovery and admission
host checks are recoverable from `8db0078e3` in the status file.
[Niko1221's v0.2.20 release](https://github.com/Niko1221/Strata/releases/tag/v0.2.20).

The Arc BMG direct kernels accept the weight formats of five of this Qwen
pack's 48 layers. They also cap each grouped expert at 32 rows and apply separate
layout and launch guards. Check those actual row groups before testing the
direct kernels. Broad grouped scheduling and GDN pairing have their own
shape and correctness checks. The next host unit covers model list and
individual retrieval, stable `created` and `owned_by`, and all three
context size fields, including loaded-state and alias coverage.

The v0.2.18 decisions remain linked under `new_interval.prior_pending_component_review`
in the status record. Canonical Q6_K gathering stays selected for this fork's
head layout. The outstanding model metadata and recovery-counter ports still
need the matching API and engine log contracts.

The weighted expert-profile builder and its 45-prompt collector come from
the checked `58ee32277` tree. The collector uses this fork's routing
callback and thinking-enabled prompt by default. Its original closed-thinking
template and device-usage mode remain selectable. All ten profile builder
and collector host tests passed at `d3f092fb9`, including both capture modes
with a mock engine. Full live corpus collection is still open.
The bundled Intel profile already matches Niko's original `8cb26e609` blob.
Its inference effect on this B570 is a separate comparison.

The November 18 JST check fetched 45 additional commits affecting 121 paths
from `baf16363` to `c7757280`. At that point the pending interval from
`146df3c4` covered 1166 commits and 2849 changed paths. That interval changes serving,App,
Control,CLI and packaging functions;its native C++changes are tests only.
The boolean tool coercion,stop-drain admission and MTP/About display fixes are
now ported with their original Niko tests after the bank comparison closed.
All33CPU/mock/JavaScript checks pass without skips,including26existing frontend
cases. The stop test lives under`serve/`for the
maintained host harness,with unchanged contents. Their exact commits and
per-function states are in`current_sync.functional_import.incremental_function_ports`.
Persisted drafting settings and the other App/Control/CLI/packaging changes
remain required ports;the full function ledger is incomplete.
No production inference change or performance adoption follows from this check.
The legacy ghq checkout remains divergent and untouched;fetch/ref observation
is complete,its default-mirror reconciliation remains a separate hold.

The November16JST check fetches742additional commits/2086changed paths from
`13eedf55` to`baf16363`. The cumulative unintegrated interval beyond the partial
`146df3c4` import is1121commits/2816changed paths. This is an actual ghq-clone
fetch and matching remote-main observation;the legacy checkout and native
engines are unchanged. Root LICENSE bytes match the previous observation;
individual component provenance still needs review. Two bounded source scopes
are reviewed and their useful findings are below;they do not complete the
742commit ledger or establish imports,tests or performance. Both original
research samplers refused because Main put source views inside capture trees,
exceeding256files;one also exceeds8MiB. Preserve those failures. The corrected
future layout keeps immutable inputs outside report/control captures.
DeepSeek/35B and CUDA/HIP execution remain excluded.

| Reviewed source unit | Required action and qualification |
| --- | --- |
| One Off/MTP/DFlash2 decision through plan/fetch, setup, config, launch and visible status | Required functional port. Carry the fork's DFlash2-first Auto rule for supported single-card SYCL Qwen text through these entrypoints. Preserve explicit MTP and Off choices and the existing compatibility fallback. The 12 GB IQ3_S example is at runner336-339/modelstate86-95. [Launch plan and arguments](https://github.com/Niko1221/Strata/blob/baf16363b4403ef0ed4f538f5d5ed11c43fb9535/strata_cli/launch/runner.py#L1506), [CLI drafting](https://github.com/Niko1221/Strata/blob/baf16363b4403ef0ed4f538f5d5ed11c43fb9535/strata_cli/drafting_cmd.py#L117), [draft selection](https://github.com/Niko1221/Strata/blob/baf16363b4403ef0ed4f538f5d5ed11c43fb9535/strata_control/drafting.py#L467). |
| Arc prepared-file/pack/config adaptation | Required and unqualified. Verify the native setup entrypoint,accepted engine arguments and direct config writers before porting [the launch adaptation](https://github.com/Niko1221/Strata/blob/baf16363b4403ef0ed4f538f5d5ed11c43fb9535/strata_cli/launch/runner.py#L1364). Preserve existing config and avoid unsupported layer/vision/draft downloads. The existing Arc source map below remains the adapter consumer. |
| CPU IQ3_S weights with Q8_K activations | Conditional decode candidate,not long GPU prefill. [The mapping](https://github.com/Niko1221/Strata/blob/baf16363b4403ef0ed4f538f5d5ed11c43fb9535/src/quant/types.cpp#L32) uses the AVX2 quant path. [SYCL CMake](https://github.com/Niko1221/Strata/blob/baf16363b4403ef0ed4f538f5d5ed11c43fb9535/sycl/CMakeLists.txt#L130) includes root pool/native-expert sources but does not wire that quant layer. Native-expert checks use ggml-cpu in the SYCL branch and Strata quant with STRATA_OWN_CPU_QUANT;quant parity is a separate gate. Prove local route,compiler/ISA/activation packing,parity and decode-sized performance before adoption. Reviewed quant provenance is MIT ggml/llama.cpp;retain per-component provenance checks before import. |
| Nested cgroup quota discovery | Conditional pool-capacity candidate. [The helper](https://github.com/Niko1221/Strata/blob/baf16363b4403ef0ed4f538f5d5ed11c43fb9535/include/strata/kernels/cpu/cgroup_cpu.hpp) changes quota discovery,not row math. A real local quota and performance evidence are prerequisites. |

These four pointers are the retained result of the scopes,not coverage of all
245/732available source-view files or all2086changed paths. The original
report/capture identities and refusals remain in the research index;Main read
only the short review and the corrections needed for this map. Reopen a source
scope for a concrete port/component evidence gap or a new upstream interval.

Earlier router/control/server source reviews remain partial. Required candidates
include vision context-retry and portable serve-stop bounds;dense MMQ row-id
padding still needs an actual SYCL-path safety review. The plain `--gpu`fix from
Niko`2b9df3fe71cb24cef3052c332e032ea681729abe`clears stale ordering when replacing
a saved selection,preserving explicit roles and unchanged selections. Its four
regressions and14existing GPU-role tests pass without skips. The existing
`current_sync.functional_import.incremental_function_ports.plain_gpu_order`
record remains the evidence;the new fetch does not complete its broader ports.

The Control/App Intel Arc setup fix and expert-arena shortfall/warning changes
remain required-function candidates. Fixed-order skinny BF16 GEMMs and compiled
model geometry need component-level decisions; upstream A750 timings and
default-build checksum claims are not measurements or qualification on this
B570. No new inference component from the observed interval is adopted. The
remaining source and pending review are recorded under `new_interval`; older
unfinished scopes remain open.

The [Arc setup source map](research/upstream-arc-control-setup.md) identified
that the broad import lost this fork's native setup routing. Source `b8f0a5bbf`
restores the Linux checkout entry to `tools/setup_intel.py` and sends installed/
previous native configurations through it before upstream update/migration.
All10focused CPU/mock entry/config-preservation tests pass with zero skips,
normal0and closed ownership;source/interpreter checks pass before and after.
No actual installation is qualified. Control/App/MCP setup and the CLI launcher's direct `adopt.plan` /
`adopt.write` config replacement still need their native adapters. Control cannot
invoke the source builder while its component route is pending. The
[unmodified Arc benchmark source map](research/upstream-arc-benchmark-readiness.md)
records B570 build/workload prerequisites; its helper dependency closure,
target configuration, runtime qualification and actual measurement remain open.
These source reviews did not perform another upstream fetch or import.

At `c6facfbe3`, an offline installation can use the verified standalone
340 MB DFlash2 pack when the selected executable supports its selector.
Ten focused host tests passed, including explicit old/new executable selection
and CLI error text in both human and JSON output. Clean Git snapshots of
the parent and port ran 266 and 276 drafting tests with the same Python 3.12.3.
Both had the same 8 failures and 11 errors, matched by test ID, exception
class and source function. Remaining issues include absent App/Metal fixtures,
terminal dependencies and existing launch/default/notice assertions.

The current Unsloth v3.1 catalog/pinned metadata and stock DFlash2 pack are
present. The focused v3.1 setup/pins/shard-discovery and DFlash2 packing tests
passed 77 host cases with one skip. Native v3.1 model execution still needs
qualification. Server Auto prefers DFlash2 for supported single-card SYCL Qwen
text launches with a ready pack. Use DFlash2 for new prefill and decode tuning
and MTP for explicit use, compatibility and named comparisons. The 32,769-token
route check and a corrected clean `bench.sh` process with sustained thinking
generation have passed. Two more suite processes, task quality and physical
262144 fill and RESTORE are pending. The separate six-process cache-loan
comparison used observers and the loan is still opt-in. See the [maintained SYCL
results](SYCL_NATIVE16_PREFILL.md) and `current_sync` in the status file for
scope and evidence.

### Qwen4 chat template generation regions

The pinned MIT Niko `terminal/serve/frontend.py` at
`7db50583baa0cb355bcb156cd51651260c771546` supports Jinja
generation regions. The Arc terminal server already had this
behavior. The shared Python renderer raised TemplateSyntaxError
at line 207 of the Unbound chat template in the real-tokenizer
test at `5cdf031e000704b1ec92b52e525aed988ddf4ddf` (one error in
94 host tests). Ported the extension and added independent
tests for exact whitespace, message content, history and
missing end tags at `c6a4d947cfa28b69ec66c3c5d14d047983e00c3c`.

Ran `tools.test_strata_bench`, `tools.test_benchmark_evidence`,
`tools.test_strata_bench_failfast` and `serve.test_frontend`
with the pinned Unbound Q4_K_M v0229 tokenizer, five-file
test identity
`35d7400cb69f21bcb05e20b1076fb1ea44b590efd16826767cdc85bf8f76271b`.
All 122 passed. The count-only mock server rendered 73729,
73730, 81921, 81922 and 253919 tokens exactly. The regular
code and varied prose requests both rendered 249857 tokens
with the counted payload passed to the streaming boundary.
This covers rendering and request accounting only. The
remaining Qwen4 dialect and server ports, unmodified
hardware-tuned comparison and native checks stay open.
No new upstream observation or inference change.

PR #347 at `4f91d87d82970ce8c5df2ee748bcc5388cf9a8dd`
also passed all 122 tests before publication. Retire the
eight local CPython 3.12 test caches (377678 bytes) under
`.worktree/publish-q4-sweeps-qsa/tools/{,sycl/}__pycache__/`
with the merged worktree. Sorted digest and relative path SHA-256
`7c7512ab1874be80a625716164d1d1f79e9f72839eb21477106a2ce25e6834ea`.
Sources verified against that commit. No test cache is
needed by the shared renderer or Arc runtime.

## Remaining integration work

The status file's `function_review`, `latest_interval_review`,
`new_interval_function_slices`, `pending_interval` and `new_interval` retain the reviewed scopes,
source identities, feature decisions and unfinished deltas. They are partial
reviews, not a certified complete feature ledger. Preserve the original ported
and tested records without converting pending functions into completed imports.

Outstanding work includes the new Control/App Arc setup fix, the complete native
function ledger and actual Arc entrypoint review; disk-session, BGEN/capability, tracking/recovery/alias and
remaining API/CLI behaviors; complete host validation; and the unmodified
upstream's hardware-tuned comparison. Reconcile each applicable function
through the observed target. Required server/API/CLI/UI/setup functions must be
preserved or adapted to this SYCL engine even when inference components are
retained locally. [The two Qwen4-35B-A3B GGUF routes](QWEN4_ARC.md) are in scope on
Intel SYCL; DeepSeek and other 35B models remain excluded.

Evaluate unmodified upstream with hardware-tuned settings and the maintained
`bench.sh` workloads: long input, agent session, and thinking-enabled long
generation with observed strong and weak MTP acceptance. Choose inference
changes per component and separately for prefill/decode; an overall gain does
not justify replacing a faster local part. Do not substitute ancestry or a
history-only merge for implementation and validation.

Current engine selection, performance and open correctness gates are maintained
in [SYCL_NATIVE16_PREFILL.md](SYCL_NATIVE16_PREFILL.md) and the single
[performance CSV](../bench/performance-records.csv). The October 14 source audit
and its old speed figures remain in [their original document revision](https://github.com/yqYo1/Strata/blob/0820688a4ff14947b659d96bff112ed293559ca8/docs/UPSTREAM_INTEGRATION.md);
they do not describe the current selected engines.

The fork's verified default is `758f226a3`: [PR 311](https://github.com/yqYo1/Strata/pull/311)
extends the isolated [Qwen4 Arc route](QWEN4_ARC.md) from PR 310 with
Unbound Q4_K_M, MTP, and the RAM Engram option. The ghq mirror is updated,
the default is merged into `feature/sycl`, and the Qwen4 publication branch
is retired. Its tested source and evidence remain reachable on the primary.
The full upstream integration is still pending.
[PR 309](https://github.com/yqYo1/Strata/pull/309) remains open for the separate
four-process placement timing boundary; its earlier squash attempt was
rejected. Reconcile its older snapshot against the new default before
publishing the placement results; do not remove the Qwen4 route.
