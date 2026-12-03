"""Rebuild the measured JIT engine with direct PLE decode accounting."""

import fcntl
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rank_build as build


bank, builder, legacy, require = build.bank, build.builder, build.legacy, build.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
HOST = 'tests/core/decode_service_profile_test.cpp'
OVERLAYS = {
    'cmake/sycl_backend.cmake': 'a30ec441fa795ff749903fed76e37d7e628c88d79e57767e6ff84ece64ba4482',
    'include/strata/kernels/ngram.hpp': '67e4c07c04850779233ff941c2ab2cbadcefb7b8921f6e17808263604e0a2a72',
    'include/strata/sycl/decode_service_profile.hpp': 'cf852c69991f802823aee090b3d976b2ef08085eb1244d59dd9501af3c83867e',
    'src/core/verify.cpp': 'bd2c34f5b5576d28d3f0868fa1705eab415b7543f8e66548cfb3d7a3cc4c2d24',
    'src/kernels/ngram.cpp': '71d5b6e3364fa0852a18e1887159964bb901aa72ef710a2008e38b384601cf1f',
    'src/program/generate.cpp': 'deb28869779476313c44ad4bab15680433bdc2b75058fa26065a759b8fd2d54e',
    HOST: 'f102d74d185c81f7da5d56674c914e4b439fdee6f5bbbce628397537dd6551c8',
}
PLE = build.OverlayBuild(
    'dflash2_decode_ple_native_v1',
    'ba39dd309577ec6df6dcc0786f98f16c93e64ddf',
    '94e75098bfbff0fde68f125fc4aca1228ffe656e',
    OVERLAYS, HOST, 'sycl_decode_service_profile_host_test', 'decode_ple_host',
    'decode service profile: 7 host-only accounting cases passed\n', 'decode_ple_overlays',
    'Measure PLE gather and collect inside DFlash2 verifier staging on the measured JIT route.',
    'Keep the original JIT fallback and this overlay through the clean, observed, clean bracket.', (THIS,))


def checked_native():
    row = bank.previous.read(PLE.root / 'record.json')
    require(legacy.retained.closed(row, 'built'), 'require the closed PLE overlay build')
    build.check(row, variant=PLE)
    return row


def host():
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        builder.guards.no_model_owners([])
        row = checked_native()
        require(PLE.host_label not in row, 'the PLE host fixture has a receipt already')
        case = PLE.root / 'host'
        case.mkdir(mode=0o700)
        tmp = case / 'tmp'
        tmp.mkdir(mode=0o700)
        owner = builder.ownership.Owner(case / 'owned', lambda: bank.stage.write(case / 'execution.json', owner.commands))
        binary = row['binaries'][PLE.host_target]
        report = dict(passed=False, binary=binary)
        try:
            env = dict(row['recipe']['environment'], TMPDIR=str(tmp), XDG_CACHE_HOME=str(case / 'cache'))
            entry, out, err = owner.run('decode-ple-host', [binary['path']], env, case,
                                        wall=30, cpu=30, rss_cap=1 << 30, text_cap=256 << 10,
                                        file_cap=1 << 20, total_cap=2 << 20)
            require(builder.ownership.closed(entry) and entry['exit_code'] == 0 and not err.read_bytes()
                    and out.read_text() == PLE.host_success and bank.sha(binary['path']) == binary['sha256'],
                    'the same-build PLE host fixture failed')
            report.update(passed=True, exit_code=0, stdout_sha256=bank.sha(out))
        except BaseException as error:
            report['error'] = repr(error)
            raise
        finally:
            row[PLE.host_label] = report
            row['commands'] += owner.commands
            row['active'] = owner.active is not None
            row['ownership_closed'] = not row['active'] and all(builder.ownership.closed(e) for e in row['commands'])
            legacy.KEY, legacy.ROOT = PLE.key, PLE.root
            builder.KEY, builder.ROOT = PLE.key, PLE.root
            legacy.save(row)


if __name__ == '__main__':
    if sys.argv[1:] == ['host']:
        require(sys.executable == bank.basis.reference.model.PYTHON, 'select the pinned Python')
        host()
    else:
        build.main(PLE)
