"""Compare the driver and application allocation readings on the exact Q8 handoff."""

from pathlib import Path
import re
import sys

sys.dont_write_bytecode = True
import dflash2_prefill_q8_value_continuation as clean
from prefill_workspace_admission import records


bank, basis, clock, require = clean.bank, clean.basis, clean.clock, clean.require
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
KEY = 'dflash2_prefill_q8_handoff_memory_v1'
ROOT = bank.B / KEY.replace('_', '-')
ORDER = ('padded', 'compact')
WORKLOAD = 'regular-code'
PHASE = 'long-generation/' + WORKLOAD
OBSERVERS = ('STRATA_SYCL_DECODE_HANDOFF_MEMORY', 'STRATA_SYCL_DFLASH2_ALLOCATION_FOOTPRINT')
DRIVER = 'strata DFlash2 handoff memory: '
REGISTERED = 'strata DFlash2 allocation footprint: '
DRIVER_PHASES = ('before-prefill', 'after-refill', 'after-draft-activation', 'after-decode')
OWNER_PHASES = ('before-reset', 'after-reset', 'after-activation', 'after-decode')
CAPTURE_WIDTHS = (1, 4, 2, 3)
CAPTURE = re.compile(
    r'^strata verify: capture ([1-4]) tokens [0-9]+\.[0-9]+ ms, free VRAM ([0-9]+\.[0-9]) MiB$', re.M)
WORK = (*clean.COUNTS, 'request_sha256', 'output_sha256', 'reasoning_sha256')
PLAN = dict(order=list(ORDER), read=clean.timing.READ, workload=WORKLOAD, context=clean.PLAN['context'],
    scope='Two fresh processes on the original qualified binary. Replay the first long code request '
          'after the same four standard warmups. Turn on the two existing memory observers in both arms.',
    gates='Require the closed clean cohort, the exact count and wire, all original prefill and handoff '
          'checks, ordered allocation snapshots, capture widths 1,4,2,3, normal owner exit and no Xe fault.',
    decision='Compare driver used bytes and registered device payload at the paired activation and decode '
             'checkpoints, plus driver free memory around refill and graph capture. Match each diagnostic '
             'against clean work in its own arm before attributing a paired delta. Keep unmatched observations. '
             'The snapshots do not establish physical residency, allocation admission or a speed result.')


def clean_reference():
    result = basis.validation.committed(bank.RESULT, (clean.KEY,))
    require(result['stage'] == 'closed' and result['complete'] and result['passed']
            and result['ownership_closed'] and not result['active'] and result['plan'] == clean.PLAN
            and result['decision'] == clean.decision(result['processes']),
            'close and commit all six original clean processes first')
    return result


def code_trial(process):
    samples = process['evidence']['samples'][:5]
    require(len(samples) == 5 and samples[-1]['phase'] == PHASE, 'expected four warmups followed by code')
    return tuple(tuple(sample[key] for key in WORK) for sample in samples), process['routes'][WORKLOAD]['decode_cpu']


def read_values(frame, prefix, phases, fields, tokens):
    rows = records(frame, prefix)
    require(tuple(row.get('phase') for row in rows) == phases, 'missing, duplicate or reordered ' + prefix)
    parsed = {}
    for phase, row in zip(phases, rows, strict=True):
        require(set(row) == {'phase', 'prompt', 'read_from', *fields}
                and all(re.fullmatch(r'[0-9]+', row[key]) for key in ('prompt', 'read_from', *fields))
                and (int(row['prompt']), int(row['read_from'])) == (tokens, 0),
                'malformed or wrong-request ' + prefix)
        parsed[phase] = {key: int(row[key]) for key in fields}
    return parsed


def memory_receipt(frame, tokens):
    memory = read_values(frame, DRIVER, DRIVER_PHASES,
                         ('free_bytes', 'total_bytes', 'expert_slots', 'expert_bytes'), tokens)
    owners = read_values(frame, REGISTERED, OWNER_PHASES,
                         ('device_allocations', 'requested_device_bytes'), tokens)
    require(len({(row['total_bytes'], row['expert_slots'], row['expert_bytes']) for row in memory.values()}) == 1
            and all(0 <= row['free_bytes'] <= row['total_bytes']
                    and 0 < row['expert_bytes'] <= row['total_bytes']
                    and row['expert_slots'] > 0 for row in memory.values())
            and all(0 < row['device_allocations'] <= row['requested_device_bytes'] for row in owners.values()),
            'invalid free-memory or allocation footprint, or expert cache changed')
    ordered = (REGISTERED + 'phase=before-reset ', REGISTERED + 'phase=after-reset ',
               DRIVER + 'phase=before-prefill ', 'strata prefill Q8 V pair: ',
               DRIVER + 'phase=after-refill ', 'strata DFlash2: eager, ',
               REGISTERED + 'phase=after-activation ', DRIVER + 'phase=after-draft-activation ',
               DRIVER + 'phase=after-decode ', REGISTERED + 'phase=after-decode ')
    offsets = [frame.index(marker) for marker in ordered]
    require(offsets == sorted(offsets), 'the memory observations escaped their handoff phases')
    windows = list(CAPTURE.finditer(frame))
    require(tuple(int(match[1]) for match in windows) == CAPTURE_WIDTHS
            and all(offsets[-3] < match.start() < offsets[-2] for match in windows),
            'verifier capture widths or memory checkpoints differ')
    return dict(driver=memory, registered=owners,
                capture_free_tenths_mib={match[1]: int(match[2].replace('.', '')) for match in windows})


def code_route(text, samples, arm):
    startup = ('strata native head DPAS: ready=1 columns=4 layout=canonical')
    require(text.count(startup) == 1
            and not re.search(r'(?m)^strata (?:mtp: .*loaded|loan audit:|DFlash2 tap payload:|trace:|decode timing:)', text),
            'unexpected decode provider or observer')
    headers = list(re.finditer(clock.footer.HEADER, text, re.M))
    copies = list(re.finditer(clock.footer.COPY, text, re.M))
    start, checked = 0, None
    for head, copy, sample in zip(headers, copies, samples, strict=True):
        require(start <= head.start() < head.end() <= copy.start()
                and tuple(map(int, head.groups())) == tuple(sample[key] for key in clean.COUNTS),
                'native and API request work differs')
        frame, start = text[start:copy.end()], copy.end()
        if sample['phase'] == PHASE:
            require(checked is None and sample['read_tokens'] == sample['prompt_tokens'] == clean.timing.READ
                    and sample['reused_tokens'] == 0, 'wrong observed code request')
            checked = clean.timing.request_route(frame, dict(arm=arm)), frame
    require(checked is not None, 'missing verified Q8 code request')
    return checked


def routes(text, samples, arm):
    route, frame = code_route(text, samples, arm)
    return {WORKLOAD: dict(route, memory=memory_receipt(frame, clean.timing.READ))}


def require_closed_pair(processes):
    require(tuple(p['arm'] for p in processes) == ORDER and all(
        p['passed'] and p['complete'] and p['ownership_closed'] and p['native_exit_code'] == 0
        and not p['fresh_faults'] for p in processes)
        and len({(p['native_identity']['pid'], p['native_identity']['start_ticks']) for p in processes}) == 2,
        'require two completed independent observation processes')


def matching_clean_code(process, original):
    work = code_trial(process)
    return [candidate for candidate in original['processes']
            if candidate['arm'] == process['arm'] and code_trial(candidate) == work]


def decision(processes, original):
    require_closed_pair(processes)
    observations = [p['routes'][WORKLOAD]['memory'] for p in processes]
    padded, compact = observations
    require(padded['driver']['before-prefill']['total_bytes'] == compact['driver']['before-prefill']['total_bytes']
            and all((compact['driver'][phase]['expert_slots'], compact['driver'][phase]['expert_bytes']) ==
                    (padded['driver'][phase]['expert_slots'], padded['driver'][phase]['expert_bytes'])
                    for phase in DRIVER_PHASES), 'the device or decode arena changed between arms')
    matched = {p['arm']: [q['index'] for q in matching_clean_code(p, original)] for p in processes}
    used_delta = {phase: padded['driver'][phase]['free_bytes'] - compact['driver'][phase]['free_bytes']
                  for phase in DRIVER_PHASES}
    registered_delta = {
        phase: compact['registered'][phase]['requested_device_bytes']
        - padded['registered'][phase]['requested_device_bytes'] for phase in OWNER_PHASES}
    shared = {'after-draft-activation': 'after-activation', 'after-decode': 'after-decode'}
    return dict(matched_clean_code_processes=matched, matched_clean_work=all(matched.values()),
                compact_minus_padded_driver_used_bytes=used_delta,
                compact_minus_padded_requested_device_bytes=registered_delta,
                driver_minus_requested_delta_bytes={
                    driver: used_delta[driver] - registered_delta[registered]
                    for driver, registered in shared.items()},
                diagnostic_only=True, clean_speed_qualified=False, allocation_verified=False, adopted=False)


def code_experiment():
    original = clean_reference()
    wires = original['request_hashes']
    ctx = clean.experiment(wires)
    base, command, pins = ctx.baseline, ctx.command, ctx.pins

    def baseline():
        row = base()
        fixed = ('boot', 'driver', 'binary', 'native_build_sha256', 'native_source_commit',
                 'dflash2_assets', 'configuration', 'runtime_manifest', 'native_validation_probe')
        require(all(row[key] == original[key] for key in fixed)
                and all(bank.signature(row[key]) == original[key + '_sha256']
                        for key in ('model_assets', 'environment_template')),
                'the observed launch must use the sealed clean cohort inputs')
        return dict(row, clean_continuation_sha256=bank.signature(original))

    def code_command(plan):
        argv = command(plan)
        flag = '--long-generation-body-sha256'
        first_proof = argv.index(flag)
        require(argv[first_proof:] == [item for name in clean.WORKLOADS for item in (flag, wires[name])],
                'original exact body arguments changed')
        return [*argv[:first_proof], '--long-generation-workload', WORKLOAD, flag, wires[WORKLOAD]]

    def evidence(root, workload_id):
        result = clean.continuation.read_complete_suite(root, workload_id, workloads=(WORKLOAD,),
            input_case=clean.INPUT_CASE, maximum_output=clean.MAX_OUTPUT, standard_warmup=True)
        sample, = [row for row in result['samples'] if row.get('workload') == WORKLOAD]
        require(sample['request_sha256'] == wires[WORKLOAD], 'the observed code body differs')
        return result

    ctx.baseline, ctx.command = baseline, code_command
    ctx.pins = clean.timing.legacy.sweep.adapters.pin_reader(pins, (THIS,))
    ctx.evidence_reader.read_complete_suite = evidence
    return ctx, original


def experiment():
    ctx, original = code_experiment()
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER = ROOT, KEY, THIS, ORDER
    ctx.protocol, ctx.routes = PLAN, routes
    environment = ctx.environment

    def observe_environment(row, plan):
        env = environment(row, plan)
        require(all(name not in env for name in OBSERVERS), 'the clean reference already has a memory observer')
        return dict(env, **dict.fromkeys(OBSERVERS, '1'))

    ctx.environment = observe_environment
    ctx.evidence_reader.decide = lambda processes: decision(processes, original)
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
