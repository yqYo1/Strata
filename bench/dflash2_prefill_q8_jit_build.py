"""Build the direct-Q8 JIT preparation fixture on the qualified Arc recipe."""

import json
from pathlib import Path
import shlex
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_aligned_cut_build as retained


bank, require = retained.bank, retained.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_q8_jit_native_v1'
ROOT = bank.B / KEY.replace('_', '-')
PATCH = '67b57ea75343a1736beb2eaea35c23ca26810ac5'
KERNEL = 'src/kernels/sycl/qsa_bf16_prefix.cpp'
FIXTURE = 'tests/sycl/qsa_bf16_prefix_layout_bench.cpp'
CHANGES = ('cmake/sycl_backend.cmake', 'include/strata/kernels/qsa_bf16_prefix.hpp', KERNEL, FIXTURE)
CONFIGURE_FLAGS = ('-DSTRATA_SYCL_QSA_PREFILL_PREFIX_AOT:BOOL=OFF',
                   '-DSTRATA_SYCL_QSA_PREFILL_JIT_PREPARE_TEST:BOOL=ON')
REQUIRED_FLAGS = {'-DSTRATA_QSA_PREFILL_JIT_PREPARE_TEST=1', '-fno-fast-math', '-ffp-contract=off'}


def experiment():
    candidate = retained.derive(KEY, PATCH, CHANGES, THIS, configure_flags=CONFIGURE_FLAGS)
    check, save = candidate.check, candidate.save

    def checked(row, committed=True, *, historical=False):
        original = check(row, committed=committed, historical=historical)
        if row['stage'] in ('configured', 'built'):
            database = json.loads((ROOT / 'build' / 'compile_commands.json').read_text())
            for name, target in ((KERNEL, 'strata_kernels'), (FIXTURE, 'sycl_qsa_q8_value_bench')):
                unit, = [item for item in database if item['file'] == str(candidate.TREE / name)
                          and item['output'] == f'CMakeFiles/{target}.dir/{name}.o']
                flags = set(shlex.split(unit['command']))
                require(REQUIRED_FLAGS <= flags and not any('STRATA_QSA_ORDERED_EXP_EXTERNAL' in flag
                                                           or 'spir64_gen' in flag for flag in flags),
                        'the direct-Q8 fixture needs JIT kernel IDs and the measured FP contract')
        if row['stage'] == 'built':
            require(not row['actual_inputs'].get('additional_AOT_finalizations'),
                    'the build unexpectedly produced an AOT QSA image')
        return original

    def publish(row):
        if row['stage'] == 'prepared':
            row['scope'] = 'Compare preparation and first dispatch of direct-Q8 prefill kernels on one JIT image.'
            row['retention'] = 'Retain through the bounded Q8 module reuse and smoke comparison, then review.'
        save(row)

    candidate.check, candidate.save = checked, publish
    return candidate


if __name__ == '__main__':
    experiment().main(*sys.argv[1:])
