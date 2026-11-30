"""Build both DFlash2 resident Gate/Up routes in one selected engine."""

import json
from pathlib import Path
import subprocess
import sys

import dflash2_resident_gate_grid as component
from official_model_sources import merge_delta

bank, require = component.bank, component.require
KEY = 'dflash2_resident_gate_grid_model_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
SOURCE = '4d70f1229917feaeb36f4390f4747a982eccdb90'
COMPONENT_RESULT = '5c1311d72633bc3d9e30fab50dc8962cade35e32'
VERIFY = 'src/core/verify.cpp'
HERE = Path(__file__).resolve().relative_to(bank.P).as_posix()
COMPONENT_PROJECT = component.project
COMPONENT_SOURCE = component.PROJECTION
COMPONENT_ROOT = component.ROOT
COMPONENT_KEY = component.RESULT_KEY
PLAN = dict(
    shapes=component.PLAN['shapes'],
    component_result=COMPONENT_RESULT,
    env_key='STRATA_SYCL_DFLASH2_RESIDENT_GATE_GRID',
    arms=['0', '2'],
    scope='Only the unsplit width-four DFlash2 decode resident graph at IQ2_S/IQ4_NL and 2560 by 640.',
    admission='Confirm 15 eligible layers on the retained model. Stock selects zero bounded layers. '
              'The candidate selects the bounded grid for all 15. Check actual route and matching work.',
    preservation='Prompt warm-up, long prefill, other decode widths and staged PCIe stay on the current path.',
    retention='Retain the qualified fallback and one model comparison generation through its next decision.',
)


def project():
    require(not (COMPONENT_ROOT / 'build').exists(), 'retire the ended fixture generation before a model build')
    evidence_path = bank.RESULT.relative_to(bank.P).as_posix()
    evidence = json.loads(subprocess.check_output(
        ['git', 'show', COMPONENT_RESULT + ':' + evidence_path], cwd=bank.P, timeout=30))[COMPONENT_KEY]
    require(evidence['native_source_commit'] == COMPONENT_SOURCE and evidence['complete'] and evidence['passed']
            and evidence['ownership_closed'] and 2 in evidence['eligible_grids']
            and all(not p['fresh_faults'] for p in evidence['processes']), 'qualify the exact component first')
    delta = subprocess.check_output(['git', 'diff', '--name-only', COMPONENT_SOURCE, SOURCE],
                                    cwd=bank.P, text=True, timeout=30).splitlines()
    require(delta == [VERIFY], 'the model projection must change only the verifier')
    fields, payload, native = COMPONENT_PROJECT()
    original = payload[VERIFY]
    updated = merge_delta(original, VERIFY, COMPONENT_SOURCE, SOURCE)
    require(updated != original and merge_delta(updated, VERIFY, SOURCE, COMPONENT_SOURCE) == original,
            'the verifier patch must be reversible on the retained base')
    payload[VERIFY] = updated
    hashes = bank.stage.hashed(payload)
    require({p for p, sha in hashes.items() if fields['source_files'][p] != sha} == {VERIFY},
            'an unrelated source changed')
    projection = fields['projection']
    projection['overlays'][VERIFY] = hashes[VERIFY]
    projection.update(model_dispatch_changed=True, dispatcher_commit=SOURCE, component_result=COMPONENT_RESULT)
    fields.update(native_source_commit=SOURCE, source_files=hashes)
    return fields, payload, native


def main(action):
    require(action in ('prepare', 'configure', 'compile'), 'choose a model build stage')
    component.ROOT, component.KEY, component.PLAN = ROOT, KEY, PLAN
    component.project = project
    component.CONTROLLERS = tuple(dict.fromkeys((*component.CONTROLLERS, HERE)))
    component.REQUIRED_INPUTS = (*component.REQUIRED_INPUTS, VERIFY)
    component.main(action)


if __name__ == '__main__':
    main(*sys.argv[1:])
