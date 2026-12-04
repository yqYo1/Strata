"""Build the opt-in model route after the isolated GR graph comparison."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gr_down_build as down
import dflash2_decode_gr_down_graph as graph
from official_model_sources import merge_delta


bank, require = down.bank, down.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_gr_down_model_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
EVIDENCE = '860558eb04f04714c5ca535e71c5fb29b9033ddd'
DISPATCH = 'ead063aacb8fed94159e3691495ec4c35e012204'
VERIFY = 'src/core/verify.cpp'
VERIFY_SHA256 = '27b43b5a945693a23788c65407b8a64d8cd6f309b4444140ca7473deeb1db802'


def context():
    ctx = down.context()
    ctx.KEY, ctx.ROOT, ctx.TREE = KEY, ROOT, ROOT / 'source'
    ctx.CONTROLLERS = (*ctx.CONTROLLERS, THIS, graph.THIS)
    original_inputs = ctx.inputs

    def inputs(revision, *, historical=False):
        proof = bank.previous.historic(EVIDENCE, graph.KEY)
        require(proof == graph.validation.committed(bank.RESULT, (graph.KEY,))
                and proof['stage'] == 'closed' and proof['passed'] and proof['complete'] and proof['ownership_closed']
                and proof['native_source_commit'] == down.PATCH and proof['decision']['eligible_for_model']
                and all(p['passed'] and not p['fresh_faults'] for p in (*proof['processes'], proof['profile'])),
                'qualify the graph comparison and separate profile first')
        fields, payload, original = original_inputs(revision, historical=historical)
        before = DISPATCH + '^'
        ref = payload[VERIFY]
        changed = merge_delta(ref, VERIFY, before, DISPATCH)
        pinned = {VERIFY: VERIFY_SHA256}
        require(bank.stage.hashed({VERIFY: changed}) == pinned and merge_delta(changed, VERIFY, DISPATCH, before) == ref,
                'the width-four decode dispatch delta must project and reverse against the reference')
        payload[VERIFY] = changed
        fields.update(native_source_commit=DISPATCH, overlays=fields['overlays'] | pinned,
                      source_files=bank.stage.hashed(payload), component_evidence=EVIDENCE)
        return fields, payload, original

    ctx.inputs = inputs
    return ctx


if __name__ == '__main__':
    require(sys.executable == bank.basis.reference.model.PYTHON and len(sys.argv) == 2
            and sys.argv[1] in ('prepare', 'configure', 'compile'), 'use the pinned Python and one build stage')
    action = sys.argv[1]
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ctx = context()
        builder = ctx.builder
        builder.guards.no_model_owners([])
        builder.ROOT, builder.KEY, builder.TARGETS = ROOT, KEY, ctx.TARGETS
        builder.check, builder.save = ctx.check, ctx.save
        if action == 'prepare':
            require(not (down.ROOT / 'build' / 'strata').exists(), 'retire the completed projection fixture image')
            ctx.prepare(scope='Stock primary with the guarded width-four down kernel and decode-only selector.',
                        retention='Keep the two phase references and this candidate through the exact model checks.')
        else:
            builder.execute(action)
