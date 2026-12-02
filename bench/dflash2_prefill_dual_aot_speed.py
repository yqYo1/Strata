"""Measure JIT and B570 AOT ordered-exp prefill within one executable."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_dual_aot_build as build
import dflash2_prefill_dual_aot_fixture as fixture
import dflash2_prefill_two_pass_aot_speed as paired


bank, require = paired.bank, paired.require
KEY = 'dflash2_prefill_dual_aot_speed_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PAIRED_ENV_SELECTOR = fixture.SELECTOR
EXTRA_SOURCES = (build.THIS, fixture.THIS, fixture.TRACE_READER)
IMAGES = {'control': 'jit', 'aot': 'bmg-aot'}
PLAN = dict(paired.PLAN,
    scope='Use one executable for all processes. Change only STRATA_SYCL_PREFILL_QSA_AOT before launch. '
          'Require committed exact-state, retained-page and launched-module checks for both images. '
          'Confirm the prefill image and ordered-exp route during each completed model pass. '
          'Charge setup and warmups to launch-to-first-output.')


def baseline():
    reference = paired.speed.baseline(paired.sweep)
    native = bank.previous.read(build.ROOT / 'record.json')
    require(build.legacy.retained.closed(native, 'built'), 'build the exact dual-image engine')
    build.context().check(native)
    digest = bank.signature(build.builder.compact(native))
    workload, trace = paired.workload_reference(reference, native)

    proofs = {}
    for image, module_format in (('jit', 'spirv'), ('aot', 'native')):
        for case in ('smoke', 'suffix'):
            key = fixture.key(image, case)
            row = fixture.probe.validation.committed(fixture.probe.pti.RESULT, (key,))
            outcome, = row['outcomes']
            selected = outcome['trace']
            require(build.legacy.retained.closed(row, 'closed') and row['build_sha256'] == digest
                    and row['fixture'] == native['binaries'][fixture.legacy.TARGET]
                    and row['native_source_commit'] == native['native_source_commit']
                    and row['reference_build_sha256'] == reference['native_build_sha256']
                    and row['selected_image'] == selected['selected_image'] == image
                    and row['fixture_case'] == case and row['tools'] == trace['collector_proof']['tools']
                    and all(row[k] == reference[k] for k in ('boot', 'driver', 'runtime_manifest', 'native_validation_probe'))
                    and outcome['passed'] and outcome['ownership_closed'] and outcome['native_exit_code'] == 0
                    and not outcome['fresh_faults'], 'require the closed same-build prefix smoke and suffix fixtures')
            expected = fixture.reference.EXPECTED if case == 'smoke' else fixture.reference.EXPECTED_SUFFIX
            launches = selected['selected_launches']
            require(row['expected_prefix_kernels'] == list(expected) and len(launches) == len(expected)
                    and all(count > 0 for count in launches.values())
                    and selected['formats'] == dict.fromkeys(launches, [module_format]),
                    'require actual launches from the expected image')
            if case == 'smoke':
                require(outcome['coverage']['exact_FP32_state'] and outcome['coverage']['exact_prefix33_bits'],
                        'require exact arithmetic and output')
            else:
                require(row['smoke_evidence_sha256'] == proofs[fixture.key(image, 'smoke')]
                        and outcome['coverage'] == dict(cases=1, transitions=14, rejected_extents=4),
                        'require the linked retained-page and bounds checks')
            proofs[key] = bank.signature(row)

    image = dict(binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                 native_build_sha256=digest)
    return dict(reference, **workload, arms={arm: dict(image) for arm in IMAGES}, fixture_sha256=proofs)


def environment(row, plan):
    env = paired.environment(row, plan)
    require(PAIRED_ENV_SELECTOR not in env and row['arms']['control'] == row['arms']['aot'],
            'keep both arms on the same engine with one explicit selector')
    return dict(env, **{PAIRED_ENV_SELECTOR: str(int(IMAGES[plan['arm']] == 'bmg-aot'))})


def check_image(text, arm, passes):
    prefix = 'strata prefill: QSA ordered_exp selected_image='
    actual = [line.removeprefix(prefix) for line in text.splitlines() if line.startswith(prefix)]
    require(actual == [IMAGES[arm]] * passes and text.count('softmax=parallel-exp-ascending-sum') == passes,
            'each completed prefill pass must use the selected ordered-exp image')


def request_route(text, plan):
    route = paired.bracket.request_route(paired.sweep, text, plan)
    check_image(text, plan['arm'], len(route['passes']))
    return route


def measured_receipts():
    result = paired.basis.validation.committed(bank.RESULT, (KEY,))
    local = bank.previous.read(ROOT / 'record.json')
    require(paired.basis.compact(local) == result and build.legacy.retained.closed(result, 'closed')
            and result['decision'] == paired.decision(result['processes'])
            and result['decision']['candidate_eligible'], 'close and pass the same-executable speed comparison')
    native = bank.previous.read(build.ROOT / 'record.json')
    receipt = build.builder.compact(native)
    require(build.legacy.retained.closed(native, 'built')
            and receipt == paired.basis.validation.committed(bank.RESULT, (build.KEY,)),
            'require the committed timed dual-image build')
    digest = bank.signature(receipt)
    image = dict(binary=native['binaries']['strata'], native_source_commit=native['native_source_commit'],
                 native_build_sha256=digest)
    require(result['arms'] == dict.fromkeys(IMAGES, image) and all(
        process['binary'] == image['binary'] and process['native_source_commit'] == image['native_source_commit']
        for process in result['processes']), 'the timed arms differ from the retained dual-image build')
    return native, local, digest, bank.signature(result)


def measured_build():
    result = measured_receipts()
    build.context().check(result[0])
    return result


if __name__ == '__main__':
    action, = sys.argv[1:]
    paired.main(action, sys.modules[__name__])
