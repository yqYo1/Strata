# Measurement and diagnostic artifact retention

Keep information because a named consumer is likely to use it. A completed
debugging step, a successful command, a report review, or an unresolved question
alone does not justify another permanent file. Apply this policy to Git, the
working tree and local state directories at each experiment boundary.

Decide the minimum permanent result fields before collection and review them
again before staging. Full parser output, repeated diagnostic strings, per-layer
arrays and complete histograms remain raw evidence even when placed in a single
JSON file or report. Keep the original values only when a named question needs
them; otherwise retain useful individual comparison samples, conservation
checks, conclusions, limitations and pinned source/history references. A larger
file is not a substitute for deciding which information has a realistic use.

## Active files and Git history

The working tree is for maintained code, current decisions and reusable
references. **Normal Git history is the archive for completed work.** Once a
report, rejected patch or old fixture is superseded, remove it from the active
tree if restoring its original commit is sufficient. Do not retain a second
source snapshot, progress backup, compressed copy, archive directory or bundle.
Another obsolete file linking to it is not a current consumer.

Keep local work notes, document drafts and research notes under `.aget-notes/`
at the worktree root. Confirm the directory is excluded by the user's Git
ignore file with `git check-ignore -v`. Keep maintained code and runnable
tools in their normal project paths. If an untracked code proposal is only
useful as a note, keep the snippet in a fenced code block in a Markdown file.
Apply the existing retention rules to build outputs and raw diagnostics.
For retained local research notes, older references starting with `.cache/`
resolve under `.aget-notes/.cache/` in this worktree. Raw captures and source
snapshots from that migration are in
`~/.local/state/strata-sycl/local-artifacts-20261210/` with their `.cache/` paths.

This also applies to rejected or superseded experiment code. Remove unused
exports, build targets, command modes and fixtures when no named current
consumer needs them, preserving independent correctness fixes. Keep their
original source commits reachable so the experiment can be restored together
with its recipe and results. A numerical pass alone does not make an unused
performance prototype maintained production code.

Before retaining a file, identify the decision, regression test, fault mechanism
or concrete upcoming comparison that will use its information, and when to
review that need again. Remove an obsolete index row instead of preserving an
entire chain of stale references. Link historical evidence to a pinned Git
revision. Keep the archive commit reachable; do not rewrite shared history.

Preserve the original source commits referenced by retained measurements when
integrating child branches into the permanent `feature/sycl`; use a merge commit.
Before deleting a
finished child, verify its needed original source/report commits are reachable
from the pushed, retained `feature/sycl` or the fork default. Continue default
integration through its PR separately; a blocked PR does not justify retaining
the finished child. A squash or rebase with equivalent files does not preserve
the recorded commit identities.

A squash-only protected default may receive a PR content snapshot while the
original measured commits remain ancestors of the pushed, permanent
`feature/sycl`. Verify those references and disabled automatic head deletion
before merging, retain that primary branch, then merge the updated default back
into it normally and verify the same original identities again. This publishes
the actual implementation without rewriting its measured history. Do not use
this exception to squash/rebase a measured child or the primary, delete the
retained primary, bypass protection, or claim unperformed validation/adoption.

Build retirement does not need to wait for default-branch integration when the
exact original source and recipe are recoverable from the pushed, retained
`feature/sycl` branch. Verify that remote ref and the original input identities
before deletion; keep the measured commits reachable until default integration.
A blocked PR is not a reason to retain unused binaries or duplicate receipts.
This does not relax source recovery, consumer checks or branch-retirement rules.

Useful active content is normally:

- The current comparison's individual samples, including rejected/failed speed
  samples, exact configuration, source/binary identity and decision limits.
  One compact result is sufficient; the original per-process receipts need not
  also remain checked out when Git holds them.
- Maintained benchmark/test source used by current build targets or an explicit
  near-term implementation. Put it in `bench/sycl`, `tests` or `tools`, rather
  than keeping duplicate proposals under dated results directories.
- The smallest useful reproducer and diagnostic for each **current** unresolved
  failure. Retain a tensor/session capture only if a named current consumer
  needs those actual bytes. Retire superseded-version captures when that
  consumer ends; an old failure remains a failure after its payload is retired.
- A research reference with substantive, nonduplicated findings and a realistic
  retrieval use. Keep essential source/license corrections and a short topic
  index. Completed specs, dispatch/ready/heartbeat/ack/retry/release records and
  full review append proposals are transaction history, not a reference library.

Record enough provenance to assess the result: source, command, effective
environment, hardware/runtime, actual workload, individual measurements,
correctness/fault outcome and limitations. Refer to shared maintained setup
instead of embedding the same full environment, loaded-library maps, compiler
headers and process bookkeeping in every result. Do not commit every successful
health probe, build transcript or debugging output. Worthless transient output
does not need to be committed merely so it can subsequently be deleted.

Keep current state in maintained documentation and committed decisions. Resume
from those and Git; do not create external resume checkpoints.

## Performance record CSV

Maintain [bench/performance-records.csv](../bench/performance-records.csv) as the
user-requested cumulative index of superior results and useful comparison
milestones, in addition to detailed measurement reports. Update it at a result
boundary when a best or materially better result appears; every routine run
does not need a row. Keep earlier recorded milestones when they are superseded.
This compact historical index is an explicit retention requirement, not a raw
log or separate resume checkpoint.

Use one physical CSV row per workload/configuration/result point, with the full
commit hash containing its measurement evidence and the tested native source
commit separately. Several points may refer to the same evidence commit. Commit
the measurement result first, then its CSV row; the row never needs its own
future commit hash. Verify values with `git show <record_commit>:<evidence_path>`
and a precise evidence key before recording them.

Keep input/context/output lengths, thinking, sample scope/counts, PP and its
spread, prefill time, client TTFT, sustained TG and MTP behavior when measured,
plus configuration including the explicit prefill strategy when present,and
qualification/decision. The CSV header defines the
units. Leave an unavailable metric blank; a24-token prefill check does not
qualify sustained TG. Component-only milestones use the explicitly named
component interval/reference/geometric-mean-ratio columns; leave model PP,
TTFT and TG blank rather than converting a partial kernel time into model speed. Separate first use, individual peaks, warmed-request
medians and independent-process aggregates. Keep different models, workloads,
runtime/observer envelopes and execution routes distinguishable. A rejected
candidate can hold the highest measured speed without being adopted or proving
the target; preserve that qualification. If later evidence invalidates a row,
mark it explicitly with the correcting evidence rather than silently losing
the original observation. Keep detailed samples and formulas in the linked
committed report; the CSV is the cross-commit lookup.

## Rebuildable binaries

Keep one current known-good engine build by default. Retain an additional
baseline/candidate generation only for a named, imminent comparison; normally
this means at most two generations. Record their consumer and remove the extra
build when the comparison closes, rather than waiting for storage pressure.
If one immediate comparison needs both independently retained phase references
and a new coherent candidate, declare that temporary third generation and its
closure/retirement point before building. Preserve both references through its
applicable validation; select and retire the superseded generation before
creating the next candidate. This does not renew ended generations or unresolved
provenance holds.
Known-good means that the applicable validation completed; the newest build or
a successful compilation alone does not establish that qualification.
Close in this order:

1. Commit the useful results and their individual comparison samples.
2. Select the validated generation to retain.
3. Retrieve the old build's original source and recipe from reachable Git
   history and compare them with its recorded build inputs.
4. Record the deletion decision, retire the extra build and remove stale active
   references. If recovery is unresolved, carry the explicit hold described below.

A separate latest build for every old experiment is not a retention policy.
Count retained generations across project worktrees and local output directories;
copying or renaming a binary does not
create a separate allowance. This applies to project executables,
static libraries, object files, JIT/native dumps and their disposable build trees;
installed toolchains, runtime dependencies and model weights are separate assets.
Keep these project-generated binaries and dumps outside Git, including the
retained current generation. Commit the required source, recipe and useful
measurement evidence instead.

Before retirement, inspect the actual file dependencies of maintained build,
measurement and qualification scripts. An executable, a same-build fixture and
a source receipt used only for provenance have different consumers. Commit any
necessary update to use the selected validated generation before removing its
inputs, and verify the affected admission check at a serialized safe boundary.
Preserve a still-consumed receipt without retaining unrelated old executables.
A historical path recorded in a receipt alone does not establish a live
dependency or justify keeping a whole generation.

Before creating another build generation, identify the current known-good build
and the named comparison that needs the extra one across all project worktrees.
When the comparison closes, select the validated build to retain and retire the
extra after verifying provenance. Record this in the existing compact result;
do not create a separate build archive or progress backup. An unresolved source
recovery problem remains an explicit provenance hold until reconciled.

A rebuild that reuses the current output path must not overwrite the last
validated build before a fallback is preserved. Hash-check the retained
executable and required same-build fixtures at a named external path, record
their source/recipe and next qualification consumer in the current result, and
count that generation in the same retention quota. A successful compilation
alone does not qualify the replacement. At qualification or comparison closure,
explicitly select the validated generation to keep and retire the extra.

**Commit the measured code before treating a binary as disposable.** Before
building a measurement executable or running a fixture, pin a reachable source
commit, all local changes and generated source inputs, compiler/dependency
versions, build command/options and relevant environment. Check that the
committed inputs actually match those used to build
the measured executable, and record its hash. A nearby commit or a source path
alone is insufficient. If a measurement used an uncommitted snapshot, reconcile
and commit its necessary original inputs before deleting its last build/source
copy. Do not claim reproducibility from a binary hash alone.
Record the tested source revision separately from later result/documentation
commits. A newly committed report or the current HEAD does not change the source
identity of an existing executable.
Include benchmark/controller changes and generated workloads among the pinned
inputs. A later commit does not qualify a different snapshot retroactively;
preserve the original inputs and resolve any mismatch explicitly.
Controllers must check the pinned inputs, build record and actual executable
before launch, and stop if evidence is missing or inconsistent. Scope this check
to the complete measurement inputs; unrelated worktree edits need not be added
to that commit. Do not update hashes to make an inconsistent run pass admission.
Trace transitive qualification reads as well as the source fingerprint. A
research index used for one committed qualification record must not silently
make unrelated dispatch rows part of that record. A scoped reader must return
only the verified subtree and reject changed, missing or type-altered evidence.
Defer metadata edits until process closure when its reader still requires the
whole file,including a whole-file worktree-versus-HEAD check before returning
one row. A scoped return alone does not make edits independent. Preserve a run
already rejected by the old gate as failed.

Keep the original native-source revision separate from a later controller-only
admission revision. Reusing qualification requires proof that the relevant
native inputs, recipe, executable and every required fixture match the
qualified build. Preserve that proof in the existing compact build/result
record; matching the engine alone does not qualify changed fixture bytes.
A controller-only update does not establish a new native build or new GPU
validation, and it does not reset the retained generation's consumer or quota.

For partial object/archive reuse, keep class definitions and their preprocessing
conditions consistent across every linked translation unit. Adding a member
declaration requires rebuilding all affected callers and library objects even
when the class size, layout and existing symbols are unchanged. Check the actual
header dependency closure; use a coherent full build when that closure is not
established. Preserve partial-relink timings as observations with an explicit
qualification hold until the consistent build is tested.

Before removing an old build, verify that its measured source and recipe can be
retrieved from the recorded commits and that no current comparison needs the
executable. Match the exact final binary and all required build inputs. A
matching binary/receipt hash proves artifact continuity, not recoverable source;
a seed build, similar root name, later build or review eligibility label cannot
substitute for that check. Record a review's missing recovery steps in the
current compact result, keeping unresolved legacy holds distinct from qualified
comparison generations. Do not claim global retirement from a current-build-only
inventory. Preserve original evidence and source provenance without retaining
duplicate source snapshots. Build reproducibility means recovering the correct
inputs and recipe; byte-identical binaries may additionally require the original
toolchain. Do not retain an unusable orphan binary as a substitute for source.

For each temporary provenance hold, record the exact missing inputs, current
consumer, next bounded recovery action and review point in the existing compact
result. Preserve unique unreconciled source/recipe evidence; a hold does not
justify retaining unrelated logs, caches or duplicate build outputs.
If bounded recovery establishes that the required original inputs cannot be
recovered, retain the compact provenance failure and retire the unusable binary.
Do not renew the hold indefinitely or treat that executable as a validated
comparison reference.

## Temporary diagnostic collection

Before launch, use a private output directory, finite process deadline and a
supervised size budget. The default total raw text budget is **64 MiB per job**;
record any finite replacement and the question requiring it before launch.
A budget-triggered stop is incomplete. Keep all speed samples used by a
comparison, but extract them from routine logs and discard the logs after
verification. A different extension does not make generated output source.

For report-only research, place immutable Git source views outside both the
report directory and Main's control directory. Keep their pinned manifest and
location in the Task. The research collector counts every file in both capture
trees, including Main-generated inputs; preflight its actual file-count and
byte bounds before launch. Keep source views under their own named consumer
and retire them after review. Preserve a failed collection receipt when a
layout exceeds its envelope; a useful source report does not make that envelope
pass retroactively.

For local Codex pacing, keep a bounded history outside the repository.
Record observation time, reported weekly reset time and percentage used
together. Estimate the hourly pace and exhaustion time from observations
about three hours apart in the current uninterrupted window. Report the
actual interval. When recent samples are insufficient, defer the estimate
and extra delegation. Never count a possible early reset as replenishment
before it is observed. Keep
credentials, account identifiers, raw service replies and transcripts out
of this history. Missing usage or reset information leaves capacity unknown.

Keep the shared agy session. Close each other Orca worker tab when its work
ends. Match the creation receipt to the worktree, terminal handle and current
tab layout. Confirm the dispatch finished, preserve any report and check for
follow-up work or a reassigned pane. Use Orca's default automatic release
for managed workers without `--keep-open`. Check `autoReleaseAt` and the
release receipt. Use `worker-release` for early release and follow its
recovery instructions on a pending or unknown result. A separate terminal
created by Main for isolation may be recorded as `external_terminal`.
Close that dedicated tab with `orca terminal close --terminal <handle> --tab`
when the worker finishes. If the tab now contains unrelated panes, close
only the finished worker's pane.
Verify removal in the live layout. Keep active or uncertain work open and
check it again on resume. Review and retire the files separately.

Set SYCL, Level Zero, driver, profiler and experiment variables before native
`exec`. Keep them immutable after runtime initialization. Use the pinned
[shared measurement environment](../tools/sycl/measurement_environment.json)
as this workstation's qualified baseline, checking its runtime identities before
reuse. Preserve `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1`,
`NEOReadDebugKeys=1`, `EnableDirectSubmission=0` and the qualified queue settings
when removing observers for clean timing. A changed runtime, driver or proposed
safety-setting change needs its own committed, bounded qualification before
long model execution. For a small first check use the qualified tracing and
validation settings:

```sh
UR_ENABLE_LAYERS=UR_LAYER_TRACING,UR_LAYER_PARAMETER_VALIDATION
UR_LOG_TRACING='level:info;flush:info;output:stderr'
```

The layer list uses commas; logger options use semicolons. For a long model
check prefer parameter validation, warning/error logging and `STRATA_TRACE=1`
without the full API trace. Obtain speed samples from separate clean processes.
Model initialization and decode polling can fill an API trace even when the
token request is tiny. If that reaches the budget, preserve the incomplete
outcome and compact evidence of the cause. Commit a new model-check plan using
parameter validation and stage progress; collect a complete API trace with a
small device fixture instead. Do not qualify a budget-stopped model or retain
its repeated polling history merely to obtain a complete trace.

After closure, retire successful API/synchronization logs, repeated profiler
windows, raw timelines, duplicate kernel dumps and normal build output once
their relevant evidence is verified. Keep a complete trace only for a named
question requiring its history, with an owner, finite byte budget and next
review point. Failure excerpts normally fit within **256 KiB per distinct
mechanism**. The same signal name alone does not establish the same cause.

## Cleanup and deletion records

Main serializes cleanup with builds, tests, GPU work and profiling. Do not touch
an active run or remove a current consumer's last required fixture. Preserve
original success/failure status and numerical criteria. Retirement is not a
new validation result.

At each work boundary, reconcile the actual retained paths and build generations
with their named consumers. A written policy, deletion plan or eligibility label
does not establish completed cleanup. Keep any remaining consumer, missing
recovery evidence, next bounded action and review point in the existing compact
result. After verified deletion, remove stale active index/path references;
do not create a separate resume checkpoint or permanent inventory for this check.

For tracked files, record the original reachable commit, selection/reason rules,
exceptions and counts/bytes. **Git's deletion diff already records each path and
blob hash; do not duplicate thousands of those rows in another permanent
manifest.** Restore a particular file with
`git show <original-commit>:<path>`. Never rewrite a pinned historical receipt
into a success or silently replace its contents.

For untracked files or large external captures, record explicit paths, hashes
and reasons before deletion because Git cannot recover them. Verify no active
consumer needs them. Keep only the compact deletion decision in Git; retire
the audit's temporary inventories and verbose review output after reconciliation.

The benchmark results directory must remain browsable. A directory approaching
GitHub's listing limit is a review alarm, not a reason to split or bundle the
same unnecessary information into more directories or larger files.
