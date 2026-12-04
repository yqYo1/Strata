"""Run the traced width-four down-projection parity fixture."""

import fcntl
import math
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_gr_down_build as build
import dflash2_primary_checks as checks


bank, require = build.bank, build.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_decode_gr_down_check_v1'
ROOT = bank.B / KEY.replace('_', '-')


def fixture():
    ctx = bank.basis.core.source.device.load_module('dflash2_decode_gr_down_checks', Path(checks.__file__))
    ctx.KEY, ctx.ROOT, ctx.THIS = KEY, ROOT, THIS
    ctx.ORDER = ('down4',)
    ctx.COMMANDS = {'down4': ((build.TARGET, ('--decode-down4',)),)}
    ctx.BUDGETS = {'down4': ctx.device.SMALL}
    parameters = ctx.parameters

    def native():
        row = bank.previous.read(build.ROOT / 'record.json')
        require(row['stage'] == 'built' and row['passed'] and row['complete'] and not row['active']
                and row['ownership_closed'], 'require the complete, committed decode projection build')
        original = build.context().check(row)
        return row, original['native_validation_probe']

    def pinned_parameters(row, probe):
        envelope = parameters(row, probe)
        envelope['checks_sha256'] = bank.stage.source.pin(bank.P, (checks.THIS,))['source_sha256'][checks.THIS]
        envelope['binary_build_scope'] = 'Width-four packed BF16 weights and exact outputs versus independent dispatch.'
        return envelope

    def coverage(name, output):
        require(name == build.TARGET, 'unexpected projection fixture')
        value, = re.findall(r'^SYCL fused GR: CPU/native composed parity at 2560/4/320, pending write, '
                            r'final mixer and 4-token batch passed, max composed difference (\S+)$', output, re.M)
        maximum = float(value)
        require(math.isfinite(maximum) and maximum >= 0, 'invalid composed difference')
        return dict(rows=4, pending_and_inject_combinations=4, max_composed_difference=maximum,
                    bit_exact_candidate=True, cross_row_alias_rejected=True)

    ctx.build, ctx.parameters, ctx.coverage = native, pinned_parameters, coverage
    return ctx


if __name__ == '__main__':
    require(sys.executable == bank.basis.reference.model.PYTHON and len(sys.argv) == 2
            and sys.argv[1] in ('prepare', 'down4'), 'use the pinned Python and one fixture stage')
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        ctx = fixture()
        if sys.argv[1] == 'prepare':
            ctx.prepare(scope='Traced four-row SYCL down projection. Check exact outputs and cross-row alias rejection.')
        else:
            ctx.execute('down4')
