"""Build the DFlash2 CPU top-five trial on the retained dual-image engine."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
from dflash2_prefill_rank_build import OverlayBuild, RANK, bank, main, require, validation


THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
HOST = 'tests/core/expert_dispatch_bounds.cpp'
CAPTURE = 'c623bcc557dc80a87452a13e1cf77fcf75219977'
REPLAY = 'dflash2_decode_fixed_topk_replay_v1'


def qualified_replay(_base_binary, _base_sha256):
    row = validation.committed(bank.RESULT, (REPLAY,))
    require(row['source_commit'] == CAPTURE and row['workloads'].keys() == {'regular-code', 'varied-prose'} and all(
        w['matched_work'] and w['eligible'] and w['points']['5']['modeled_cpu_ms_per_output'] <= 6000 / 70
        for w in row['workloads'].values()), 'require the completed two-workload CPU top-five replay')
    return dict(cpu_top5_replay_sha256=bank.signature(row))


TOP5 = OverlayBuild(
    'dflash2_decode_cpu_top5_native_v1',
    '8d4dc9ddfc514e74371f5ccb63af7aac660402a3',
    'ca77fa71328dcd60da3c254010255c07407f734f',
    {'include/strata/core/expert_source.hpp': '29849f927c37652b1d9c1939bd6d11cda6cb600d7af36c957a117934340d7a89',
     'src/core/expert_source.cpp': '495e5b35014a71aa1fe09ddab43cff1e8132bdff91876187c6c74716dcd97a9e',
     'src/program/generate.cpp': 'da8ea3cc0fadd971dc100b8064275e3baad9d55888456daff63e024ea0560a45',
     HOST: 'c36e54a0985de8207f72a3e4f2ec1ac6ce7427547d9dc6dadcb6e676e6de9e15'},
    HOST, 'sycl_expert_dispatch_bounds_test', 'decode_cpu_top5_bounds',
    'expert-dispatch-bounds: passed cases=10 phase=2 GPU_executed=0\n', 'decode_cpu_top5_overlays',
    'Check the DFlash2 CPU tail omission against the same-binary stock verifier.',
    'Retire the completed rank-observer generation before building. Preserve both serving references through the trial.',
    (THIS,), qualified_replay)


if __name__ == '__main__':
    require(not (RANK.root / 'build').exists(), 'retire the completed rank-observer build before the next generation')
    main(TOP5)
