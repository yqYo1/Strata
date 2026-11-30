"""Screen draft agreement on a counted dossier while keeping the retained DFlash2 settings."""

from functools import partial
import hashlib
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
import dflash2_primary_33k_generation as standard


bank, basis, clock, require = standard.bank, standard.basis, standard.clock, standard.require
gen, client, primary = standard.gen, standard.client, standard.primary
lg = client.long_generation
KEY = 'dflash2_primary_methods_dossier_v1'
ROOT = bank.B / KEY.replace('_', '-')
THIS = Path(__file__).resolve().relative_to(bank.P).as_posix()
ORDER = ('dflash2',)
WORKLOAD, CASE = 'varied-prose', lg.DOSSIER_INPUT_CASE
WORKLOAD_ID = 'methods-dossier-20261130'
PHASE = 'long-generation/' + WORKLOAD
READ = 33390
BODY_SHA = '8feaa4bbce8bb023956da41bbfee370d4ca18afd8f35161a3d9884bc55ad7c80'
MAX_OUTPUT = 16384
PLAN = dict(order=list(ORDER), input_case=CASE, workload_id=WORKLOAD_ID,
    body_sha256=BODY_SHA, count_only_host_tokens=READ, host_client_tests='0b9942a72, 55 pass, 1 optional skip',
    provenance=dict(scope='dflash2-weak-sustained-method-20261124',
        report_sha256='4ebc487e3b932895a195d18bf9dbaf319207bdaf5d3820e5b3b29cb7f583c15d',
        review_sha256='6353a3bb6ad91f3eeb7c7e3325c824ebb726049ce1c18c9e7834ee3f9f2f3a0b'),
    scope='One independent process with the same retained engine, serving configuration, DFlash2 pack, '
          'width, confidence and safety settings as the closed 33K screen. Keep the four warmups, then '
          'one counted synthetic evidence synthesis with thinking on and 16384 output tokens available.',
    admission='Require matching count, body and native read with zero reuse, mode10 all-GPU residuals, '
              'at least 1024 usage-counted outputs, a visible answer and at least 256 draft offers.',
    decision='Record all clocks and counts. The 40% bound is a workload screen. Confirm independently '
             'before using a weak case for adoption. Agent sessions and sustained 70 tok/s remain separate.')


def baseline():
    body = client.chat_body(lg.methods_dossier_messages(0, WORKLOAD_ID), MAX_OUTPUT, True,
        request_overrides={'chat_template_kwargs': {'enable_thinking': True}, 'reasoning_budget_tokens': 0})
    require(hashlib.sha256(json.dumps(body).encode()).hexdigest() == BODY_SHA, 'the host-counted request body changed')
    row = primary.retained.baseline()
    previous = basis.validation.committed(bank.RESULT, (standard.KEY,))
    require(primary.retained.closed(previous, 'closed') and not previous['decision']['weak_band_screen']
            and all(row[k] == previous[k] for k in ('binary', 'native_source_commit', 'native_build_sha256',
                                                   'validated_dflash2_args', 'dflash2_assets', 'runtime_manifest')),
            'recover the same retained 33K engine, drafter and configuration')
    return row


def command(plan):
    root = Path(plan['root'])
    return ['/bin/sh', str(bank.P / 'bench.sh'), '--config', str(root / 'config.json'),
            '--port', str(plan['port']), '--long-generation-only', '--long-generation-input-case', CASE,
            '--long-generation-workload', WORKLOAD, '--long-generation-max-tokens', str(MAX_OUTPUT),
            '--think', '--runs', '1', '--workload-id', WORKLOAD_ID, '--fail-fast-engine-error',
            '--ready-timeout', '600', '--out', str(root / 'bench')]


def read_suite(root, workload_id):
    path, = (root / 'bench').glob('*/results.json')
    result = bank.previous.read(path)
    output, params, identity = (result[k] for k in ('results', 'params', 'comparison_identity'))
    journal = client.verify_request_journal(path.parent)
    cohort = output['long_generation']
    geometry = cohort['long_generation_input']
    workload = dict(workload_id=workload_id, nonce=workload_id, nonce_policy='fixed-id')
    require(result['complete'] and not output['failures'] and not output['skipped']
            and params['runs'] == 1 and params['think'] and params['long_generation_only']
            and params['workload'] == identity['workload'] == workload
            and identity['client'] == client.client_fingerprint()
            and identity['context'] == result['machine']['context'] == 262144
            and journal['valid'] and journal['complete'] and not journal['pending']
            and cohort['complete'] and cohort['diagnostic_subset'] and not cohort['speed_only']
            and cohort['selected_workloads'] == [WORKLOAD] and cohort['workload_version'] == 'methods-v1'
            and cohort['thinking'] and cohort['reasoning_budget_tokens'] == 0 and cohort['max_tokens'] == MAX_OUTPUT
            and cohort['sampling'] == lg.sampling_plan()
            and geometry == params['long_generation_input'] == identity['long_generation_input']
            and geometry['case'] == CASE, 'incomplete methods dossier or changed benchmark identity')
    events = [json.loads(line) for line in (path.parent / 'requests.jsonl').read_text().splitlines()]
    preflight, = (event for event in events if event['kind'] == 'count-preflight')
    gen.warmup_reconciliation([event for event in events if event['kind'] != 'count-preflight'], (WORKLOAD,), MAX_OUTPUT)
    samples = [dict(event['sample'], phase=event['phase'], run=event['run'], turn=event['turn'])
               for event in events if event['kind'] == 'result']
    row, = gen.collect_samples(cohort, MAX_OUTPUT)
    sample = samples[-1]
    require((row['workload'], row['run'], row['order']) == (WORKLOAD, 0, 0) and row['controller_eligible']
            and preflight['phase'] == sample['phase'] == PHASE and preflight['run'] == 0
            and preflight['proof'] == dict(input_case=CASE, body_sha256=BODY_SHA, counted_input_tokens=READ)
            and row['input_case'] == CASE and row['read_tokens'] == row['counted_input_tokens'] == READ
            and row['request_sha256'] == row['count_preflight_body_sha256'] == BODY_SHA
            and row['prompt_tps_source'] == 'engine' and row['timing_frontend_state'] == 'post-count-preflight'
            and all(row[k] == sample[k] for k in (*standard.COUNTS, 'request_sha256', 'prompt_ms', 'decode_ms', 'ttft_s')),
            'counted body, measured request or timing differs')
    basis.comparison.require_valid_client_ttft(sample)
    sample.update(row)
    return dict(samples=samples, journal=journal, decode_rates={WORKLOAD: 1000 * row['generated_tokens'] / row['decode_ms']})


def decision(processes):
    process, = processes
    require(process['complete'] and process['passed'] and process['ownership_closed']
            and process['native_exit_code'] == 0 and not process['fresh_faults'], 'require the closed methods process')
    sample, = (s for s in process['evidence']['samples'] if s.get('workload') == WORKLOAD)
    accepted, offered = sample['drafts_accepted'], sample['drafts_offered']
    return dict(read_tokens=READ, generated_tokens=sample['generated_tokens'], accepted=accepted, offered=offered,
                draft_acceptance=accepted / offered, weak_band_screen=5 * accepted <= 2 * offered,
                weak_case_confirmed=False, decode_tps=process['evidence']['decode_rates'][WORKLOAD], adopted=False)


def experiment():
    ctx = primary.experiment()
    original_pins = ctx.pins
    ctx.ROOT, ctx.KEY, ctx.THIS, ctx.ORDER, ctx.WORKLOAD_ID = ROOT, KEY, THIS, ORDER, WORKLOAD_ID
    ctx.baseline, ctx.command, ctx.protocol = baseline, command, PLAN
    ctx.routes = partial(standard.routes, workloads=(WORKLOAD,))
    ctx.evidence_reader.read_complete_suite, ctx.evidence_reader.decide = read_suite, decision

    def pins(revision):
        values = original_pins(revision)
        for name in (THIS, standard.THIS):
            file = bank.P / name
            require(file.read_bytes() == basis.validation.git('show', revision + ':' + name),
                    'commit the exact dossier and route reader')
            values[name] = bank.sha(file)
        return values

    ctx.pins = pins
    return ctx


if __name__ == '__main__':
    clock.main(experiment())
