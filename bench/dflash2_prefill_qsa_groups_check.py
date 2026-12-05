"""Qualify grouped QSA selection and the retained suffix on the measured JIT recipe."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_qsa_groups_build as build
import dflash2_primary_checks as checks


bank, basis, require = build.bank, build.basis, build.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
TARGET = 'sycl_qsa_bf16_prefix_ordered_exp_test'
CASES = {'small': ('--grouped-suffix', 71), 'boundary': ('--grouped-boundary', 262144)}


def key(case):
    return f'dflash2_prefill_qsa_groups_{case}_v1'


def native():
    row = bank.previous.read(build.ROOT / 'record.json')
    require(row['stage'] == 'built' and row['passed'] and row['complete'] and row['ownership_closed']
            and not row['active'], 'require the exact closed grouped-ID build')
    toolchain = build.check(row)
    return row, toolchain['native_validation_probe']


def coverage(case, output):
    _, cells = CASES[case]
    footer = f'grouped_suffix=PASS page_size=4 live_cells={cells} transitions=14 invalid_extents=4'
    lines = output.splitlines()
    require([line for line in lines if line.startswith('grouped_suffix=')] == [footer]
            and lines[-1] == ('fixture_status=PASS model_quality=UNRUN model_PP=UNRUN '
                              'physical262144_model=UNRUN faults=EXTERNAL_REQUIRED'),
            'grouped selector, exact output or suffix coverage differs')
    return dict(live_cells=cells, page_size=4, selector_slices=2, suffix_transitions=14, invalid_extents=4,
                checked_selected_ids=True, checked_output_bits=True, checked_guards=True)


def parameters(native_row, probe, case):
    envelope = checks.parameters(native_row, probe)
    envelope['environment'].update(STRATA_SYCL_SELECT_RADIX4='1', STRATA_SYCL_SELECT_CYCLIC='0')
    helpers = (checks.THIS, build.THIS, 'tools/sycl/prefill_window_device.py', 'tools/sycl/ur_validation.py',
               'tools/sycl/measurement_owner.py', 'tools/sycl/measurement_guards.py')
    envelope['helper_sha256'] = bank.stage.source.pin(bank.P, helpers)['aggregate_sha256']
    if case == 'boundary':
        small = basis.validation.committed(bank.RESULT, (key('small'),))
        result, = small['results']
        item, = result['fixtures']
        command, = small['plans'][0]['commands']
        require(small['stage'] == 'small_passed' and small['passed'] and small['complete']
                and small['ownership_closed'] and not small['active']
                and all(small[k] == envelope[k] for k in ('boot', 'driver', 'runtime_manifest',
                         'native_validation_probe', 'native_source_commit', 'build_sha256', 'helper_sha256'))
                and result['passed'] and not result['fresh_faults']
                and item['live_cells'] == CASES['small'][1] and item['ownership_closed']
                and command['target'] == TARGET and command['binary'] == native_row['binaries'][TARGET],
                'close the small grouped case on this exact binary and runtime before the boundary')
        envelope['small_check_sha256'] = bank.signature(small)
    return envelope


def fixture(case):
    ctx = basis.core.source.device.load_module('grouped_qsa_checks', Path(checks.__file__))
    ctx.KEY, ctx.ROOT, ctx.THIS = key(case), bank.B / key(case).replace('_', '-'), THIS
    ctx.ORDER = (case,)
    ctx.COMMANDS = {case: ((TARGET, (CASES[case][0],)),)}
    ctx.BUDGETS = {case: ctx.device.SMALL}
    ctx.build = native
    ctx.parameters = lambda row, probe: parameters(row, probe, case)

    def checked_coverage(target, output):
        require(target == TARGET, 'wrong grouped-ID fixture')
        return coverage(case, output)

    ctx.coverage = checked_coverage
    return ctx


if __name__ == '__main__':
    case, action = sys.argv[1:]
    require(sys.executable == basis.reference.model.PYTHON and case in CASES and action in ('prepare', 'run'),
            'use the pinned Python and select one grouped-ID fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = fixture(case)
        if action == 'prepare':
            ctx.prepare(scope='Grouped and explicit selection IDs and BF16 output must match across selector slices '
                        'and retained-page transitions. Record device validation and checked owner closure.')
        else:
            ctx.execute(case)
