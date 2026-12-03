"""Build only the request-local decode PCIe omission on the measured engine."""

from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_rank_build as build
from sycl import decode_empty_pcie as screen


THIS = Path(__file__).resolve().relative_to(build.bank.P).as_posix()
HOST_SOURCE = 'tests/core/verify_window_policy_test.cpp'
HOST_TARGET = 'sycl_verify_window_policy_test'


def evidence(binary, build_digest):
    row = build.validation.committed(build.bank.RESULT, (screen.KEY,))
    build.require(build.legacy.retained.closed(row, 'closed')
                  and row['decision'] == screen.decision(row['processes'])
                  and row['decision']['eligible_for_decode_only_trial']
                  and row['binary'] == binary
                  and row['native_build_sha256'] == build_digest,
                  'require the closed same-image decode screen and a matched repeated gain')
    return {'empty_pcie_screen_sha256': build.bank.signature(row)}


VARIANT = build.OverlayBuild(
    key='dflash2_decode_omit_empty_pcie_native_v1',
    before='91baea9e6',
    patch='8efc65112289976ef7dfb7ca550484c9386079e7',
    overlays={
        'include/strata/core/verify.hpp': '7b01efa4de990b089e5a2c1d941b099ea5849e454cb0b065dffffde9613d0c46',
        'include/strata/core/verify_window_policy.hpp': '2aef4985733a5596cd24b52f7b7e8bb3647604047c561d0141118f5f62ae8a97',
        'src/core/verify.cpp': '076fd6a5ea0c584264eff735d1ca07025e2a2e525df7d37bc810ee548fc5ac8c',
        'src/program/generate.cpp': 'd738a78d23f0e3e43d9ec992d81ff75b049cac73f84f3408e67c196e52f1de62',
        HOST_SOURCE: '80a56ffbb845e6080a4674b0357281e64221eaa2748698cdb92f14d76bd4f4ff',
    },
    host_source=HOST_SOURCE,
    host_target=HOST_TARGET,
    host_label='empty_pcie_host',
    host_success='verify-window-policy: passed ',
    projection_key='decode_empty_pcie_overlays',
    scope='Validate request-local zero/positive/zero PCIe shares without changing prompt capture.',
    retention='Keep this build through the transition check and any admitted speed comparison. '
              'Preserve both reference builds and review this candidate at the first failed gate or trial closure.',
    extra_controllers=(THIS, screen.THIS),
    evidence=evidence,
)


if __name__ == '__main__':
    build.main(VARIANT)
