"""Qualify rolling expert upload in the exact long-context server route."""

import fcntl
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_owned_kv_stage_context as reference
import dflash2_prefill_rolling_upload_build as build


bank, basis, require = reference.bank, reference.basis, reference.require
KEY = 'dflash2_prefill_rolling_upload_context_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
SELECTOR = 'STRATA_SYCL_PREFILL_ROLLING_UPLOAD'
PREFIX = 'strata MoE rolling expert upload: '
MARKER = re.compile(re.escape(PREFIX) + r'copies=([1-9]\d*) queue=copy-only final_drain=checked')


def experiment():
    ctx = reference.experiment()
    runtime_reference, reference_environment, reference_inspect = ctx.runtime, ctx.environment, ctx.inspect
    closed = basis.validation.committed(bank.RESULT, (reference.KEY,))
    require(reference.physical.overlay.reference.closed(closed, 'closed')
            and ctx.compact(bank.previous.read(reference.ROOT / 'record.json')) == closed
            and tuple(closed['outcomes']) == reference.ORDER
            and all(p['passed'] and not p['fresh_faults'] for p in closed['outcomes'].values()),
            'require the closed repaired JIT boundary reference')

    def runtime():
        jit, donor, identity = runtime_reference()
        require(closed['build_sha256'] == identity and closed['binary'] == jit['binaries']['strata'],
                'the context controls differ from the retained JIT')
        candidate = bank.previous.read(build.ROOT / 'record.json')
        require(reference.physical.overlay.reference.closed(candidate, 'built')
                and candidate['native_deltas'] == [*jit['native_deltas'], build.PATCH]
                and candidate['driver'] == jit['driver'], 'require the exact rolling upload candidate')
        build.context().check(candidate)
        proof = candidate['device_result']
        require(proof['passed'] and proof['ownership_closed'] and not proof['fresh_faults']
                and proof['binary'] == candidate['binaries'][build.TARGET]
                and proof['checks'] == candidate['device_plan']['tiers'],
                'pass the same-build reader, cancellation and exception fixture first')
        return candidate, dict(donor, rolling_context_control=bank.signature(closed),
                               rolling_device_evidence=bank.signature(proof)), bank.signature(bank.builder.compact(candidate))

    def environment(row, case):
        inherited = reference_environment(row, case)
        require(SELECTOR not in inherited, 'the repaired JIT reference already sets the selector')
        return dict(inherited, **{SELECTOR: '1'})

    def inspect(log, arm, responses, previous, pid, probe):
        outcome = reference_inspect(log, arm, responses, previous, pid, probe)
        control = closed['outcomes'][arm]
        require(reference.physical.parity_fields(outcome) == reference.physical.parity_fields(control)
                and outcome['attention_input'] == control['attention_input'],
                'the rolling upload changed the checked context, recovery or handoff')
        markers = [MARKER.fullmatch(line) for line in log.splitlines() if line.startswith(PREFIX)]
        require(all(markers) and bool(markers) == (arm != 'ordinary'),
                'the actual short or long prefill copy route differs')
        return dict(outcome, rolling_copy_counts=[int(match[1]) for match in markers])

    ctx.KEY, ctx.ROOT = KEY, ROOT
    ctx.SCRIPTS.extend((THIS, build.THIS))
    ctx.RUNTIME_FIELDS += ('rolling_context_control', 'rolling_device_evidence')
    ctx.runtime, ctx.environment, ctx.inspect = runtime, environment, inspect
    return ctx


if __name__ == '__main__':
    action, = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and action in ('prepare', *reference.ORDER),
            'use the pinned interpreter and a declared rolling upload context stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = experiment()
        ctx.prepare() if action == 'prepare' else ctx.run(action)
