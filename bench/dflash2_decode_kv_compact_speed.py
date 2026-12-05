"""Compare the verified compact KV routes on the sustained DFlash2 request."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_decode_kv_compact_trial as trial

bank, primary, require = trial.bank, trial.primary, trial.require
KEY = 'dflash2_decode_kv_compact_speed_v2'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
PREVIOUS_FAILURE = '92c692b35c37afd47da3dd04a4eae003e4339384'
PLAN = dict(trial.SPEED_PLAN, previous_failure=PREVIOUS_FAILURE,
            route_evidence='Check every finalized capture. Bind the timed width-four '
                           'capture and replay count to the sustained request footer.')


def width4_replays(text, samples, arm):
    headers = list(re.finditer(primary.footer.HEADER, text, re.M))
    require(text.count('strata serve: KV_COMPACT_WINDOWS') == len(headers) == len(samples),
            'one width-four replay count per request')
    captures = list(zip(trial.CAPTURE.finditer(text),
                        trial.capture_routes(text, arm == 'compact'), strict=True))
    begin = 0
    sustained = []
    for index, (header, sample) in enumerate(zip(headers, samples, strict=True)):
        end = headers[index + 1].start() if index + 1 < len(headers) else len(text)
        counts = trial.WINDOWS.findall(text, header.end(), end)
        require(len(counts) == 1, 'width-four replay count escaped its request footer')
        if sample.get('workload') == trial.WORKLOAD:
            count = int(counts[0])
            require(count > 0, 'the sustained request did not execute width-four decode')
            selected = [route for marker, route in captures if begin <= marker.start() < header.start()
                        and route['phase'] == 'decode' and route['width'] == 4]
            require(len(selected) == 1, 'expected one finalized width-four decode capture in the sustained request')
            sustained.append(dict(width4_windows=count, compact_calls_per_window=selected[0]['compact_calls']))
        begin = header.end()
    require(len(sustained) == 1, 'expected one measured sustained request')
    return sustained[0]


def routes(text, samples, arm):
    frozen = bank.previous.read(ROOT / 'record.json')
    checked = trial.reference.jit_routes(text, samples, (trial.WORKLOAD,), frozen['expert_ranking'])
    checked[trial.WORKLOAD].update(width4_replays(text, samples, arm))
    return checked


def experiment(*, comparison_axis=trial.FLAG):
    ctx = trial.experiment(comparison_axis=comparison_axis)
    ctx.KEY, ctx.ROOT, ctx.THIS = KEY, ROOT, THIS
    ctx.protocol, ctx.routes = PLAN, routes
    ctx.pins = trial.reference.previous.context.pin_reader(ctx.pins, (THIS,))
    return ctx


if __name__ == '__main__':
    primary.clock.main(experiment())
