"""P5.5a.4: deterministic DEV-only remote pilot planning and read-only audit.

Uses P5.4's pinned, bounded runner unchanged. No external requests or provider
instantiation happen in this module. Remote run requires an explicit separate
P5.4 CLI command with --allow-api and cumulative --max-logical-calls.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path

from src.experiments import p5_main_runner as runner
from src.experiments import p5_development_screening as screening

SCHEMA = 'p5_controlled_vlm_pilot_v1_0'
FAMILIES = ('game', 'maze', 'random', 'slam')
EXPERIMENTS = ('E6', 'E7')


def _source_offline(repo: Path, source) -> tuple[Path, dict]:
    path = runner.safe(repo, source)
    plan = runner.check_plan(repo, path)
    st = runner.status(path, plan)
    if plan['config']['mode'] != 'off' or plan['config']['split'] != 'development':
        raise ValueError('Source must be a development/offline P5.4 plan')
    if plan.get('scientific_independence_certified') is not False:
        raise ValueError('Unrecognized independent-test status')
    if set(plan['config']['experiments']) != set(EXPERIMENTS):
        raise ValueError('Expected paired E6 and E7 offline source')
    if st['counts'].get('completed', 0) != len(plan['jobs']) or st['problem_jobs'] or st['counts'].get('uncertain_or_failed'):
        raise ValueError('Offline source must have every job completed and verified')
    return path, plan


def _select(source_plan: dict, *, families=('game', 'maze'), cases_per_family=1, seed=42) -> list[dict]:
    if type(seed) is not int or seed < 0:
        raise ValueError('Seed must be a nonnegative integer')
    if type(cases_per_family) is not int or cases_per_family not in (1, 2):
        raise ValueError('Safety cap: cases_per_family must be 1 or 2')
    if not families or len(set(families)) != len(families) or any(f not in FAMILIES for f in families):
        raise ValueError('Invalid or repeated map family')
    cases = {}
    arm_coverage = defaultdict(set)
    for job in source_plan['jobs']:
        exp = job['identity']['experiment']; c = job['case']
        key = c['scenario_sha256']
        if key in cases and cases[key] != c:
            raise ValueError('Scenario hash collision with inconsistent metadata')
        cases[key] = c
        arm_coverage[key].add(exp)
    buckets = defaultdict(list)
    for key, case in cases.items():
        if arm_coverage[key] != set(EXPERIMENTS):
            raise ValueError('Offline source lacks matched E6/E7 cases')
        buckets[case['map_family']].append(case)
    selected = []
    for family in families:
        options = buckets.get(family, [])
        if len(options) < cases_per_family:
            raise ValueError('Insufficient offline scenarios for family ' + family)
        # Only identity fields, never success/quality/failure, influence sampling.
        options = sorted(options, key=lambda c: hashlib.sha256(
            f"{seed}|{family}|{c['map_sha256']}|{c['scenario_sha256']}".encode('utf8')).hexdigest())
        selected.extend(options[:cases_per_family])
    if len({c['scenario_sha256'] for c in selected}) != len(selected):
        raise ValueError('Duplicate selected scenario')
    return selected


def prepare(repo: Path, offline_dir, *, model_alias='gemini_31_flash_lite',
            families=('game','maze'), cases_per_family=1, seed=42):
    repo = repo.resolve()
    offline_path, offline_plan = _source_offline(repo, offline_dir)
    chosen = _select(offline_plan, families=families, cases_per_family=cases_per_family, seed=seed)
    config = offline_plan['config']
    p53_dir = offline_plan['source']['design_dir']
    # Validate the live registry/model, candidate P5.3 integrity, source pins,
    # and original P5.4 runner contract. This does NOT call an external API.
    remote = runner.make_plan(repo, p53_dir, split='development', experiments=EXPERIMENTS,
        cases_per_experiment=100000, mode='remote', model_alias=model_alias,
        planner_seeds=(42,), vlm_repeats=1,
        sensor_range=config['sensor_range_cells'],sensor_fov=config['sensor_fov_deg'],
        max_calls_per_job=1)
    hashes = {c['scenario_sha256'] for c in chosen}
    remote['jobs'] = [j for j in remote['jobs'] if j['case']['scenario_sha256'] in hashes]
    if len(remote['jobs']) != 2 * len(chosen):
        raise ValueError('Remote plan does not contain all offline source scenarios')
    for exp in EXPERIMENTS:
        got = {j['case']['scenario_sha256'] for j in remote['jobs'] if j['identity']['experiment'] == exp}
        if got != hashes:
            raise ValueError('Remote E6/E7 arms are not paired')
    # Same sensor and fixed fallback/one-shot adapter as source; pin source plan bytes.
    remote['pilot'] = {
        'schema': SCHEMA, 'phase': 'P5.5a.4', 'scope': 'DEVELOPMENT_ONLY_NOT_MAIN',
        'offline_plan': runner.rel(repo,offline_path),
        'offline_plan_sha256':offline_plan['plan_sha256'],
        'offline_plan_file_sha256':runner.sha(offline_path/'plan.json'),
        'selection_method':'deterministic_identity_hash_outcome_blind',
        'selection_seed':seed,'families':list(families),
        'cases_per_family':cases_per_family,
        'selected_scenario_sha256':[c['scenario_sha256'] for c in chosen],
        'no_automatic_retries':True,
        'cost_note':'Only logical reservations are capped. HTTP attempts/tokens/USD may differ.'
    }
    remote.pop('plan_sha256')
    remote['plan_sha256'] = runner.digest(remote)
    return remote, {
        'schema':SCHEMA,'plan_sha256':remote['plan_sha256'],'split':'development',
        'mode':'remote','model_alias':model_alias,'selected_cases':len(chosen),
        'planned_jobs':len(remote['jobs']), 'logical_reservations':sum(j['logical_api_reservation'] for j in remote['jobs']),
        'selected_families':list(families),'selected_scenarios':[
            {'case_id':c['case_id'],'family':c['map_family'],'map_id':c['map_id']} for c in chosen],
        'api_requests_made':0,'main_ready':False,
        'warning':'Explicit P5.4 --allow-api is required for execution; no automatic retry or USD spending cap.'
    }


def save_plan(repo: Path, output_dir, plan: dict):
    directory = runner.safe(repo,output_dir)
    if directory.exists():raise FileExistsError('Refuse to overwrite an existing pilot')
    directory.mkdir(parents=True,exist_ok=False)
    runner.write_new(directory/'plan.json',plan)
    runner.check_plan(repo,directory)
    return runner.rel(repo,directory)


def inspect(repo: Path, plan_dir, *, check_key_env=False):
    directory = runner.safe(repo,plan_dir)
    plan = runner.check_plan(repo,directory)
    if plan['config']['mode'] != 'remote' or plan['config']['split'] != 'development':
        raise ValueError('Not a remote development plan')
    pilot = plan.get('pilot',{})
    if pilot.get('schema') != SCHEMA:
        raise ValueError('P5.5a.4 pilot provenance missing')
    old, old_plan = _source_offline(repo,pilot['offline_plan'])
    if runner.sha(old/'plan.json') != pilot['offline_plan_file_sha256'] or old_plan['plan_sha256'] != pilot['offline_plan_sha256']:
        raise ValueError('Offline comparison plan changed')
    if set(j['case']['scenario_sha256'] for j in plan['jobs']) != set(pilot['selected_scenario_sha256']):
        raise ValueError('Pilot selection provenance mismatch')
    from src.vlm.api_client import ModelRegistry
    spec = ModelRegistry(repo/'configs/models.yaml').models.get(plan['config']['model_alias'])
    if not isinstance(spec,dict) or not spec.get('enabled') or not spec.get('vision') or spec.get('provider')=='mock':
        raise ValueError('Disabled, mock, or nonvision model alias')
    env_name = spec.get('api_key_env')
    key_present = bool(os.environ.get(env_name)) if isinstance(env_name,str) and env_name else None
    if check_key_env and key_present is False:
        raise PermissionError('Required API credential environment variable not set (value never printed)')
    st = runner.status(directory,plan)
    reserved=sum(j['logical_api_reservation'] for j in plan['jobs'] if (directory/'jobs'/j['job_id']/'STARTED.json').exists())
    return {'schema':SCHEMA,'plan_sha256':plan['plan_sha256'], 'mode':'remote',
        'split':'development','model_alias':plan['config']['model_alias'],
        'model_enabled_vision':True,'credential_env_configured':bool(env_name),
        'credential_present':key_present,'jobs':st,'reserved_logical_calls':reserved,
        'max_planned_logical_calls':sum(j['logical_api_reservation'] for j in plan['jobs']),
        'main_ready':False,'api_requests_made_by_inspect':0,
        'warning':'Reservations are not guaranteed USD/HTTP limits. NEVER auto-retry uncertain remote jobs.'}


def _job_keys(plan):
    return {(j['identity']['experiment'],j['case']['scenario_sha256']):j for j in plan['jobs']}


def _job_observation(job,plan,dir):
    folder=dir/'jobs'/job['job_id']
    return screening._job_record(job,plan,folder,dir)


def review(repo:Path, plan_dir):
    directory = runner.safe(repo,plan_dir)
    state=inspect(repo,directory)
    plan=runner.check_plan(repo,directory)
    oldpath,oldplan=_source_offline(repo,plan['pilot']['offline_plan'])
    offline_by=_job_keys(oldplan)
    rows=[]; inputs=[]; pending=0
    plans=[directory/'plan.json',oldpath/'plan.json']
    for job in plan['jobs']:
        remote_dir=directory/'jobs'/job['job_id']
        completed=remote_dir/'COMPLETED.json'
        if not completed.is_file():
            pending+=1;continue
        pair_key=(job['identity']['experiment'],job['case']['scenario_sha256'])
        if pair_key not in offline_by:raise ValueError('Remote scenario absent in offline plan')
        offline_job=offline_by[pair_key]
        remote_row,_,_= _job_observation(job,plan,directory)
        offline_row,_,_= _job_observation(offline_job,oldplan,oldpath)
        if any(remote_row[k]!=offline_row[k] for k in ('experiment','scenario_sha256','map_id','map_family')):
            raise ValueError('Mismatched paired scientific identity')
        # Paired distance comparison only when both successfully reach the goal.
        both=remote_row['success'] and offline_row['success']
        rq=remote_row['quality_value']; oq=offline_row['quality_value']
        delta=round(rq-oq,6) if both and rq is not None and oq is not None else None
        rows.append({'experiment':remote_row['experiment'], 'case_id':remote_row['case_id'],
            'map_family':remote_row['map_family'],'map_id':remote_row['map_id'],
            'remote_job_id':job['job_id'],'offline_job_id':offline_job['job_id'],
            'mode':'remote','model_alias':remote_row['model_alias'],
            'actual_vlm_used':remote_row['actual_vlm_used'],
            'provider_responses':remote_row['provider_responses'],
            'logical_calls':remote_row['logical_calls'],
            'fallback_used':remote_row['fallback_used'],
            'remote_success':remote_row['success'],'offline_success':offline_row['success'],
            'remote_distance':rq if remote_row['success'] else None,
            'offline_distance':oq if offline_row['success'] else None,
            'distance_delta_both_success_only':delta,
            'remote_failure_reason':remote_row['failure_reason'],
            'comparison_scope':'DEVELOPMENT_ONLY'})
        for d,j in ((directory,job),(oldpath,offline_job)):
            f=d/'jobs'/j['job_id']
            for n in ('STARTED.json','COMPLETED.json','record.json','details.json'):
                p=f/n
                if not p.is_file():raise FileNotFoundError(p)
                plans.append(p)
    for file in plans:
        inputs.append({'path':runner.rel(repo,file),'sha256':runner.sha(file)})
    return {'schema':SCHEMA,'scope':'DEVELOPMENT_GEMINI_PILOT_NOT_MAIN',
        'model_alias':plan['config']['model_alias'],'remote_plan_sha256':plan['plan_sha256'],
        'offline_plan_sha256':oldplan['plan_sha256'],
        'jobs_planned':len(plan['jobs']),'jobs_completed':len(rows),'jobs_pending_or_problem':pending,
        'real_vlm_used_jobs':sum(r['actual_vlm_used'] is True for r in rows),
        'provider_response_jobs':sum(r['provider_responses']>0 for r in rows),
        'remote_successes':sum(r['remote_success'] is True for r in rows),
        'offline_paired_successes':sum(r['offline_success'] is True for r in rows),
        'paired_distance_eligible':sum(r['distance_delta_both_success_only'] is not None for r in rows),
        'rows':rows,'inputs':inputs,'job_status':state['jobs'],
        'scientific_cautions':[
            'A remote-mode job does not imply real VLM guidance; require actual_vlm_used=true.',
            'A received provider response is not necessarily accepted/applied guidance.',
            'Offline fallback and remote interventions are compared only on matched cases.',
            'Completed jobs can still be unsuccessful navigation episodes.',
            'No causal/statistical claim from this tiny development pilot.',
            'Logical call reservations do not guarantee maximum HTTP attempts, tokens, or USD spend.',
            'No independent E9 holdout or E1-E4/E8 integrated execution.',
            'Existing P5.4 record pins are insufficient to prove details.json was unchanged since original completion.'
        ],'main_ready':False}


def _csv(data):
    f=io.StringIO(newline=''); cols=list(data[0]) if data else []
    if cols:
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader()
        for row in data:w.writerow(row)
    return f.getvalue().encode('utf-8-sig')


def _save_immutable(repo, output_dir, artifacts):
    directory=runner.safe(repo,output_dir)
    if directory.exists():raise FileExistsError('Refusing to overwrite existing review')
    directory.mkdir(parents=True,exist_ok=False)
    for name,contents in artifacts.items():
        with (directory/name).open('xb') as f:
            f.write(contents);f.flush();os.fsync(f.fileno())
    runner.write_new(directory/'OUTPUT_HASHES.json',{'schema':SCHEMA,
        'outputs':{name:runner.sha(directory/name) for name in artifacts}})
    return runner.rel(repo,directory)


def save_review(repo,output_dir,data):
    if not data['rows']:
        raise ValueError('No completed remote jobs to review')
    report=['# P5.5a.4 Controlled VLM development pilot','','**NOT independent main-test evidence.**','',
        f"Remote jobs completed: **{data['jobs_completed']}/{data['jobs_planned']}**.",
        f"Provider-response jobs: **{data['provider_response_jobs']}**; actual VLM-guided jobs: **{data['real_vlm_used_jobs']}**.",
        f"Navigation success remote/offline matched: **{data['remote_successes']}/{data['offline_paired_successes']}**.",
        '', '| Exp | Family | Scenario | Real VLM | Remote success | Offline success | Distance delta (both success only) |',
        '|---|---|---|---|---|---|---:|']
    for r in data['rows']:
        report.append(f"| {r['experiment']} | {r['map_family']} | {r['case_id']} | {r['actual_vlm_used']} | {r['remote_success']} | {r['offline_success']} | {r['distance_delta_both_success_only'] if r['distance_delta_both_success_only'] is not None else 'N/A'} |")
    report+=['','## Interpretation limits','']+['- '+x for x in data['scientific_cautions']]
    files={'pilot_review.json':(json.dumps({**data,'generated_at_utc':datetime.now(timezone.utc).isoformat()},indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8'),
        'pilot_jobs.csv':_csv(data['rows']),
        'INPUT_HASHES.json':(json.dumps({'inputs':data['inputs']},indent=2,ensure_ascii=False)+'\n').encode('utf8'),
        'REPORT.md':('\n'.join(report)+'\n').encode('utf8')}
    return _save_immutable(repo,output_dir,files)


def verify_review(repo,output_dir):
    directory=runner.safe(repo,output_dir)
    m=runner.read(directory/'OUTPUT_HASHES.json')
    issues=[]
    if m.get('schema')!=SCHEMA or set(m.get('outputs',{}))!={'pilot_review.json','pilot_jobs.csv','INPUT_HASHES.json','REPORT.md'}:
        issues.append('Output manifest unexpected')
    for name,digest in m.get('outputs',{}).items():
        file=(directory/name).resolve()
        if file.parent!=directory.resolve() or not file.is_file() or runner.sha(file)!=digest:
            issues.append('Missing/modified review output: '+name)
    if (directory/'INPUT_HASHES.json').is_file():
        for item in runner.read(directory/'INPUT_HASHES.json')['inputs']:
            file=runner.safe(repo,item['path'])
            if not file.is_file() or runner.sha(file)!=item['sha256']:
                issues.append('Missing/modified input: '+item['path'])
    return {'schema':SCHEMA,'pass':not issues,'issues':issues,
        'output_files_checked':len(m.get('outputs',{})),
        'main_ready':False}
