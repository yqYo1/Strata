"""Bind the standard agent comparison to all executed prefill routes offline."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True

import dflash2_seeded_qsa_agent as agent


bank, basis, require = agent.bank, agent.basis, agent.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_seeded_qsa_agent_routes_v1'
MODE = 'strata MoE window configuration: '
GEOMETRY = 'strata prefill: layer-major candidate, '
BANK = 'strata MoE expert bank complete: '
WINDOW = 'strata MoE accumulator window: '
COMPACT = r'^strata prefill: FP16 MoE compact requested=\d+ effective=(\d+), chunk=(\d+), scratch rows=(\d+),'
DRAFT = r'^strata DFlash2: eager, prompt_tail_rows=(\d+) cold_prefix=([01]) vram_bytes=\d+$'
workspace = agent.pair.prior.primary.speed.workspace


def signature(frame, sample):
    compact, = re.findall(COMPACT, frame, re.M)
    draft_markers = re.findall(DRAFT, frame, re.M)
    require(len(draft_markers) == frame.count('strata DFlash2: eager,') == 1,
            'one actual DFlash2 request-start marker required')
    tap_rows, cold_prefix = map(int, draft_markers[0])
    require(tap_rows > 0, 'require the actual retained tap extent')
    draft = dict(tap_rows=tap_rows, cold_prefix=bool(cold_prefix))
    if not workspace.records(frame, MODE):
        require(not any(workspace.records(frame, marker) for marker in (GEOMETRY, BANK, WINDOW)),
                'layer-major work without an effective mode')
        return dict(prefill=dict(route='chunked', compact=list(map(int, compact))), drafter=draft)
    mode, residual = (workspace.one(frame, marker) for marker in (MODE, GEOMETRY))
    bank_work, window = (workspace.one(frame, marker) for marker in (BANK, WINDOW))
    direct = workspace.one(frame, 'strata prefill attention bank: ')
    rows = sample['read_tokens'] - 1
    require(mode['requested_mode'] == '16' and mode['effective_mode'] in ('10', '16')
            and str(rows) == mode['maximum_rows'] == residual['tokens'] == residual['residual_gpu_rows']
            == window['maximum_rows'] and residual['residual_dtype'] == 'bf16'
            and residual['residual_host'] == residual['residual_staging'] == '0'
            and bank_work['final_drain'] == 'checked' and window['windows'] == '48'
            and direct['pieces'] == direct['direct'], 'mode, residency, bank drain or attention path differs')
    return dict(prefill=dict(route='layer-major', effective_mode=int(mode['effective_mode']), rows=rows,
                            chunk=int(residual['chunk']), bank=bank_work, accumulator=window, attention=direct),
                drafter=draft)


def audit_case(row, number):
    process = row['processes'][number]
    root = Path(row['plans'][number]['root'])
    execution = bank.previous.read(root / 'execution.json')
    require(not execution['active'] and execution['outcome'] == process
            and process['passed'] and process['complete'] and process['ownership_closed']
            and process['native_exit_code'] == 0 and not process['fresh_faults'],
            'require the exact sealed native process outcome')
    raw = (root / 'engine.stderr').read_bytes()
    text = raw.decode()
    samples = process['evidence']['samples']
    require(agent.routes(text, samples, process['arm']) == process['routes'],
            'native log no longer matches the committed route and work receipts')
    footer = agent.pair.clock.footer
    headers = list(re.finditer(footer.HEADER, text, re.M))
    copies = list(re.finditer(footer.COPY, text, re.M))
    requests = {}
    for i, (header, sample) in enumerate(zip(headers, samples, strict=True)):
        if sample['phase'] in (*agent.PHASES, 'prompt/16K'):
            start = copies[i - 1].end() if i else 0
            key = '16K' if sample['phase'] == 'prompt/16K' else agent.route_key(sample)
            requests[key] = signature(text[start:header.start()], sample)
    require(len(requests) == 8, 'missing a selected mode or draft observation')
    return dict(native_pid=process['native_identity']['pid'], start_ticks=process['native_identity']['start_ticks'],
                log_sha256=hashlib.sha256(raw).hexdigest(), requests=requests)


def main(action):
    revision = basis.validation.git('rev-parse', 'HEAD').decode().strip()
    require((bank.P / THIS).read_bytes() == basis.validation.git('show', f'{revision}:{THIS}'),
            'commit the independent audit reader first')
    results = basis.validation.committed(bank.RESULT)
    contexts = {arm: agent.experiment(arm) for arm in agent.ARMS}
    rows = {arm: results[ctx.KEY] for arm, ctx in contexts.items()}
    places = [(arm, agent.ORDER[:i].count(arm)) for i, arm in enumerate(agent.ORDER)]
    if action != 'summarize':
        index = int(action)
        require(0 <= index < len(places), 'select a planned process')
        arm, number = places[index]
        print(json.dumps(audit_case(rows[arm], number), indent=2))
        return
    with (bank.B / 'owned-v0141-measurement.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        bank.builder.guards.no_model_owners([])
        original = results[agent.KEY]['decision']
        require(KEY not in results and original == agent.decision(rows), 'finish and commit the original decision')
        observations = [audit_case(rows[arm], number) for arm, number in places]
        matches = []
        for x, y in zip(observations[::2], observations[1::2], strict=True):
            a, b = x['requests'], y['requests']
            matches.append({key: dict(prefill=a[key]['prefill'] == b[key]['prefill'],
                                      drafter=a[key]['drafter'] == b[key]['drafter']) for key in a})
        results[KEY] = dict(source_commit=revision, original_decision_sha256=bank.signature(original),
                            original_gate_unchanged=True, observations=observations, matched_routes=matches,
                            adopted=False)
        bank.stage.write(bank.RESULT, results)


if __name__ == '__main__':
    main(*sys.argv[1:])
