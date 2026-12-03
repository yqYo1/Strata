"""Build the DFlash2 weighted CPU-tail trial on the measured dual image."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
from dflash2_decode_cpu_top5_build import HOST, TOP5, qualified_replay
from dflash2_prefill_rank_build import OverlayBuild, bank, main, require


THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
TOP5_SPEED_COMMIT = 'ef07b407e1e6c29d14ce5b2c062fdfd5d5c8a017'
TOP5_SPEED = 'dflash2_decode_cpu_top5_speed_v1'
PLE_BUILD = bank.B / 'dflash2-decode-ple-native-v1' / 'build'


def candidate_evidence(base_binary, base_sha256):
    fixed = bank.previous.historic(TOP5_SPEED_COMMIT, TOP5_SPEED)
    decision = fixed['decision']
    require(fixed['stage'] == 'closed' and fixed['complete'] and fixed['passed'] and fixed['ownership_closed']
            and len(fixed['processes']) == 6 and len(decision['workload_screens']) == 2
            and all(w['wins'] == 3 and w['tg_geomean'] > 1 for w in decision['workload_screens'].values())
            and not decision['eligible_for_qualification'] and not decision['adopted']
            and all(p['native_exit_code'] == 0 and not p['fresh_faults'] for p in fixed['processes']),
            'require the original closed fixed-rank result and preserve its failed qualification')
    return dict(qualified_replay(base_binary, base_sha256), fixed_cpu_tail_speed_sha256=bank.signature(fixed))


MASS = OverlayBuild(
    'dflash2_decode_cpu_tail_mass_native_v1',
    TOP5.before,
    '381aa5038f4c1fb04b49f96ab20244f398badfc2',
    {'include/strata/core/expert_source.hpp': 'e531f36b76c4cf68b9f5153f3cdffddefcee970cf5283be99c8622c6b586e31f',
     'include/strata/core/verify.hpp': 'c2bb9e4fc1f3a5756f4c6551c0dc838711aa1467829ed7592738248bfa3a0a7b',
     'src/core/expert_source.cpp': '349e54be60b8481f758f49bf63f893629eff8907be7ddab2666ce084440d8f0a',
     'src/core/verify.cpp': 'a334b0c337ad9faf26e02d6ab407851f1b30b7fbdbdf2f8f789f80d3e0190b72',
     'src/program/generate.cpp': 'd6c28ef7835226ec421b10c236ee0cc7e8195aba98adfe3614fb491590a53f70',
     HOST: 'a6437ac6cec26d2baee840a128ebd0666f68cc2442b6758c8ca5546de4bd423a'},
    HOST, TOP5.host_target, 'decode_cpu_tail_mass_bounds',
    TOP5.host_success + 'expert-dispatch-bounds: passed weighted CPU tail cases=5\n',
    'decode_cpu_tail_mass_overlays',
    'Build stock, fixed rank and weight-budgeted CPU decode selections in the same native image.',
    'Use the comparison slot after the PLE observer retires. Preserve the primary prefill and dual-image JIT '
    'references through the host, route and held-out checks.',
    (THIS, 'bench/dflash2_decode_cpu_top5_admission.py', 'bench/dflash2_decode_cpu_top5_quality.py'),
    candidate_evidence)


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        require(not PLE_BUILD.exists(), 'retire the closed PLE observer build before opening the comparison slot')
    main(MASS)
