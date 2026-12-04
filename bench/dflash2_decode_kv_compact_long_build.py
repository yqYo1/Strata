"""Build the long-context KV policy with the proven B570 source and recipe."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_build as original

bank, require = original.bank, original.require
KEY = 'dflash2_decode_kv_compact_native_v3'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PHASE = 'c88c4748579318d02dd02605bd43c29406c1dbf2'
PHASE_KEY = 'dflash2_decode_kv_compact_phase_v1'
CHANGED = {'include/strata/core/verify.hpp', 'include/strata/core/verify_window_policy.hpp',
           'src/core/verify.cpp', 'src/program/generate.cpp', 'tests/core/verify_window_policy_test.cpp'}
CONTROLLERS = (THIS, 'bench/dflash2_decode_kv_compact_long_trial.py',
               'bench/dflash2_decode_kv_compact_phase.py')


def context():
    build = bank.basis.core.source.device.load_module('dflash2_compact_long_builder', original.__file__)
    build.KEY, build.ROOT, build.TREE = KEY, ROOT, ROOT / 'source'
    build.CONTROLLERS = (*build.CONTROLLERS, *CONTROLLERS)
    original_inputs = build.inputs

    def inputs(revision):
        prior = bank.previous.read(original.ROOT / 'record.json')
        phase = bank.previous.historic(PHASE, PHASE_KEY)
        require(original.legacy.retained.closed(prior, 'built')
                and original.validation.committed(bank.RESULT, (original.KEY,)) == build.builder.compact(prior)
                and phase['complete'] and phase['passed'] and phase['ownership_closed'] and not phase['active']
                and phase['decision']['matched_work'] and phase['decision']['repeated_decode_gain']
                and phase['binary'] == prior['binaries']['strata']
                and phase['native_source_commit'] == prior['native_source_commit']
                and all(p['passed'] and not p['fresh_faults'] for p in phase['outcomes']),
                'require the closed matched phase diagnostic and its exact previous build')
        fields, payload, native, donor = original_inputs(revision)
        pins = fields['source_files']
        old_pins = prior['source_files']
        require(set(pins) - set(old_pins) == set(CONTROLLERS)
                and not set(old_pins) - set(pins)
                and {name for name, digest in old_pins.items() if pins[name] != digest} == CHANGED,
                'isolate the coherent long-context policy and its host control')
        fields['projection'].update(previous_native_source=prior['native_source_commit'],
                                    phase_evidence=PHASE, phase_sha256=bank.signature(phase))
        return fields, payload, native, donor

    build.inputs = inputs
    return build


if __name__ == '__main__':
    context().main(*sys.argv[1:])
