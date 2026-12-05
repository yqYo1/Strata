"""Build the compact-Q8 startup scheduler after measured module reuse."""

import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_jit_build as jit
import dflash2_prefill_q8_jit_fixture as fixture
from dflash2_primary_retained import closed


retained, bank, require = jit.retained, jit.bank, jit.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_q8_jit_startup_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
PATCH = '7c2d77d24bac244290fcf698c676cfacc3fcb3ce'
GENERATOR = 'src/program/generate.cpp'
CHANGES = (*jit.CHANGES[:3], 'src/prefill/layer_major.inc', GENERATOR, jit.FIXTURE)
FLAGS = (*jit.CONFIGURE_FLAGS, '-DSTRATA_SYCL_QSA_PREFILL_STARTUP_JIT:BOOL=ON')
GENERATOR_FLAGS = {'-DSTRATA_QSA_PREFILL_STARTUP_JIT=1', '-DSTRATA_QSA_PREFILL_JIT_PREPARE_TEST=1'}


def component_proof():
    keys = [fixture.key(index) for index in range(len(fixture.ORDER))]
    receipts = [fixture.probe.validation.committed(fixture.probe.pti.RESULT, (key,)) for key in keys]
    parent = retained.reference.validation.committed(bank.RESULT, (jit.KEY,))
    require(closed(parent, 'built') and parent['native_source_commit'] == jit.PATCH,
            'require the committed direct Q8 fixture build')
    image = parent['binaries'][fixture.TARGET]
    identity = bank.signature(parent)
    outcomes = []
    for index, receipt in enumerate(receipts):
        outcome, = receipt['outcomes']
        require(closed(receipt, 'closed') and receipt['index'] == index and receipt['order'] == list(fixture.ORDER)
                and receipt['native_source_commit'] == jit.PATCH and receipt['build_sha256'] == identity
                and receipt['fixture'] == image and receipt['prior_sha256'] == [bank.signature(o) for o in outcomes]
                and outcome['passed'] and outcome['ownership_closed'] and outcome['native_exit_code'] == 0
                and not outcome['fresh_faults'], 'require the four ordered same-image Q8 fixture outcomes')
        outcomes.append(outcome)
    traces = [outcome['trace'] for outcome in outcomes]
    decision = traces[-1]['decision']
    require(decision == fixture.summarize(traces) and decision['repeatable_reuse'],
            'complete a repeatable direct-Q8 module reuse pair before model startup tuning')
    return dict(build_sha256=identity, receipt_sha256=dict(zip(keys, map(bank.signature, receipts), strict=True)))


def experiment():
    candidate = retained.derive(KEY, PATCH, CHANGES, THIS, configure_flags=FLAGS)
    inputs, check, save = candidate.inputs, candidate.check, candidate.save

    def pinned_inputs(revision, *, historical=False):
        proof = component_proof()
        fields, payload, original = inputs(revision, historical=historical)
        return dict(fields, component_proof=proof), payload, original

    def checked(row, committed=True, *, historical=False):
        original = check(row, committed=committed, historical=historical)
        if row['stage'] in ('configured', 'built'):
            database = json.loads((candidate.ROOT / 'build/compile_commands.json').read_text())
            generators = [item for item in database if item['file'] == str(candidate.TREE / GENERATOR)]
            require(len(generators) == 2 and all(GENERATOR_FLAGS <= set(shlex.split(item['command']))
                                                 for item in generators),
                    'serving and physical-context executables must both compile the opt-in JIT startup hook')
        return original

    def publish(row):
        if row['stage'] == 'prepared':
            row['scope'] = 'Compare no preparation, serial preparation and overlapping Q8 JIT with the buffered GGUF load.'
            row['retention'] = 'Keep through the imminent startup timing and route-preservation comparison.'
        save(row)

    candidate.inputs, candidate.check, candidate.save = pinned_inputs, checked, publish
    return candidate


if __name__ == '__main__':
    experiment().main(*sys.argv[1:])
