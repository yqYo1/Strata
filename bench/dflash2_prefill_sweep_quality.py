"""Score the same near-capacity task through both DFlash2 prefill schedules."""

import json
from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_sweep_resume_logits as resume
import dflash2_prefill_sweep_speed as speed
import dflash2_reconciliation_model as model
import dflash2_sweep_quality_fixture as fixture
from dflash2_reconciliation_client import Workload


bank, basis, require = model.bank, model.basis, model.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
CASE = Workload('sweep-quality', 240205,
                '4eca8ea2a1e3e2a8d96a48621449b5d7260b180fdf251f26cc9b5b8294177ee4',
                'bench/dflash2_sweep_quality_fixture.py', fixture.build, fixture.validate_answer)
ORDER = ('copy', 'split')
SPLIT_ROWS = (98304, 98304, 43596)
PLAN = dict(model.PLAN, order=list(ORDER), input_tokens=CASE.input_tokens, wire_sha256=CASE.wire_sha256,
            scope='One fresh server and one thinking-on request per schedule on the retained sweep executable. '
                  'Change only the sweep selector. Keep the same DFlash2 pack, KV and decode expert placement.',
            acceptance='Check both exact fresh input extents, admitted passes and mode, KV and DFlash2 tail, '
                       'native/API work and client TTFT. Score visible answers from the ledger independently. '
                       'Task preservation requires two correct answers. Retain incorrect or truncated answers as outcomes.',
            limits='One workload and one fresh server per arm. Keep draft acceptance and generated length as observations. '
                   'This is a task screen. Sustained generation, clean timing and agent sessions have separate plans.',
            stop='Stop after source, build, route, ownership, runtime or fresh Xe fault failure.')


def baseline():
    row = speed.baseline()
    receipt = bank.previous.read(resume.ROOT / 'record.json')
    require(speed.closed(receipt) and receipt == basis.validation.committed(bank.RESULT, (resume.KEY,))
            and all(receipt['plan'][k] == row[k] for k in ('native_source_commit', 'native_build_sha256', 'binary')),
            'complete all same-build active and restored continuation diagnostics first')
    return dict(row, resume_sha256=bank.signature(receipt))


def command(plan):
    return [*model.command(plan, source=THIS), str(plan['index'])]


def matched(current, original):
    a, = current
    b, = original
    for field in ('request_sha256', 'prompt_tokens', 'read_tokens', 'reused_tokens'):
        require(a[field] == b[field], 'compared requests differ: ' + field)


def routes(log, samples, arm):
    result = model.routes(log, samples, 'dflash2')
    sample, = samples
    first, *_ = sample['native_segments']
    require((first['prompt'], first['reused'], first['read']) == (CASE.input_tokens, 0, CASE.input_tokens),
            'quality prompt did not reach the planned native extent')
    header = re.search(model.footer.HEADER, log, re.M)
    require(header is not None and arm in ORDER, 'missing native workload or unknown schedule')
    frame = log[:header.start()]
    require(re.findall(r'^strata DFlash2: eager, prompt_tail_rows=(\d+) cold_prefix=(\d+) '
                       r'vram_bytes=[1-9]\d*$', frame, re.M) == [('2046', '0')],
            'the first draft did not use the expected live DFlash2 tail')
    split = arm == 'split'
    extents = SPLIT_ROWS if split else (CASE.input_tokens - 1,)
    require(sum(extents) + 1 == CASE.input_tokens, 'unexpected quality sweep extents')
    return dict(result, prefill=speed.prefill_passes(frame, split, extents))


def decision(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and
            len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == len(ORDER)
            and all(p['passed'] and p['complete'] and p['ownership_closed']
                    and p['native_exit_code'] == 0 and not p['fresh_faults'] for p in processes),
            'need two independent closed owners')
    answers = {p['arm']: p['evidence']['observation']['answer_correct'] for p in processes}
    return dict(correct_answers=answers, task_preservation=all(answers.values()))


def experiment():
    ctx = model.experiment(CASE, source=THIS, protocol=PLAN, decide=decision)
    ctx.ORDER, ctx.baseline, ctx.command = ORDER, baseline, command
    ctx.configuration, ctx.environment = speed.configuration, speed.environment
    ctx.match_samples, ctx.routes = matched, routes
    ctx.budgets = dict(ctx.budgets, wall=3600)
    ctx.pins = speed.sweep.adapters.pin_reader(ctx.pins, (resume.THIS, speed.THIS,
        speed.restored.THIS, speed.stop.THIS, speed.logits.THIS, speed.primary.THIS,
        speed.generation.THIS, 'data/expert-profile.bin'))
    previous_current = ctx.current

    def current(row):
        launch = []
        for plan in row['plans']:
            env = ctx.environment(row, plan)
            configuration = ctx.configuration(row, plan)
            selector = speed.sweep.SELECTOR
            require(env.pop(selector) == str(int(plan['arm'] == 'split')), 'unexpected sweep selector')
            launch.append(json.dumps(dict(environment=env, configuration=configuration), sort_keys=True)
                          .replace(plan['root'], '<process>'))
        require(len(launch) == len(ORDER) and launch[0] == launch[1], 'another launch setting changes between schedules')
        return previous_current(row)

    ctx.current = current
    return ctx


if __name__ == '__main__':
    if sys.argv[1:2] == ['client']:
        _, root, port, index = sys.argv[1:]
        index = int(index)
        require(0 <= index < len(ORDER), 'unknown owned quality process')
        model.collect(Path(root), int(port), case=CASE, index=index)
    else:
        model.clock.main(experiment())
