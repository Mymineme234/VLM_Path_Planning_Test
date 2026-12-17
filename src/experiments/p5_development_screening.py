"""P5.5a: read-only development screening on authenticated P5.4 E5-E7 artifacts.

No APIs, no main-test inference, no alteration of P5.4 plans/records/results.
Per-job paired comparisons only. Never count an unsuccessful distance as a path-quality win.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA='p5_development_screening_v1_0'
BASELINES={'E5':('fixed_best_dev','rule_based'),
           'E6':('nearest','information_gain'),
           'E7':('standard_replanning','deterministic_repair')}


def read_json(path:Path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path:Path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):
            h.update(b)
    return h.hexdigest()


def observed(record:dict,name:str):
    entry=record['measurements'].get(name, {})
    return entry.get('value') if entry.get('state')=='observed' else None


def bool_required(value,field):
    if type(value) is not bool:raise ValueError(field+' must be measured boolean')
    return value


def number_or_none(v):
    if type(v) not in (int,float) or not math.isfinite(v):return None
    return float(v)


def _e5_quality(metrics,task):
    if task=='shortest':return number_or_none((metrics or {}).get('length'))
    if task=='safest':return number_or_none(((metrics or {}).get('clearance') or {}).get('minimum'))
    if task=='smoothest':return number_or_none(((metrics or {}).get('turning') or {}).get('total_turn'))
    raise ValueError('Invalid E5 task')


def _baseline_fields(experiment, raw, task='shortest'):
    if experiment=='E5':
        return bool_required(raw.get('success'),'E5 baseline success'), _e5_quality(raw.get('metrics'),task)
    return bool_required(raw.get('success'),experiment+' baseline success'), number_or_none(raw.get('distance',raw.get('travel_distance')))


def _job_record(job,plan,folder,run_dir):
    from src.experiments.main_benchmark_records import audit_record
    record_path=folder/'record.json';details_path=folder/'details.json'
    record=read_json(record_path);details=read_json(details_path)
    audit=audit_record(record)
    if not audit['pass']:raise ValueError('record audit failed')
    ident=job['identity'];case=job['case'];exp=ident['experiment']
    meta=record['metadata']
    for k,expect in [('experiment_id',exp),('case_id',job['job_id']),('protocol_id',plan['plan_sha256']),
                     ('scenario_id',case['case_id']),('map_sha256',case['map_sha256']),
                     ('scenario_sha256',case['scenario_sha256']),('split','development')]:
        if meta.get(k)!=expect:raise ValueError('record metadata mismatch: '+k)
    if details.get('details',{}).get('scientific_input_split')!='development':
        raise ValueError('child input not development')
    if details.get('mode')!=plan['config']['mode']:
        raise ValueError('child mode differs from plan')
    measured_success=bool_required(observed(record,'success'),'success')
    used=bool_required(observed(record,'actual_vlm_used'),'actual_vlm_used')
    if plan['config']['mode']=='off' and used:
        raise ValueError('Offline job falsely claims actual VLM')
    logical=observed(record,'logical_calls')
    if type(logical) is not int or logical<0:raise ValueError('Missing/invalid logical_calls')
    if plan['config']['mode']=='off' and logical:raise ValueError('Offline job claims calls')
    native=details.get('details',{})
    guided=native.get('guided',{})
    if exp!='E5' and guided.get('success') is not measured_success:
        raise ValueError('Native guided outcome mismatch')
    if exp=='E5':
        task=plan['config'].get('task','shortest')
        baselines=native.get('arms',{})
        if 'e5_hybrid' not in baselines:raise ValueError('E5 hybrid missing')
        if baselines['e5_hybrid'].get('success') is not measured_success:
            raise ValueError('E5 hybrid outcome mismatch')
        # E5 length comes from full-map selected-planner arm, not path execution.
        quality=_e5_quality(baselines['e5_hybrid'].get('metrics'),task)
    else:
        task='navigation_distance'
        safety=native.get('safety_audit',{})
        if safety.get('pass') is not True or safety.get('unsafe_executed_edges')!=0:
            raise ValueError('Navigation safety audit not passed')
        if observed(record,'independent_replay_pass') is not True:
            raise ValueError('Independent belief replay missing/not passed')
        if observed(record,'unsafe_executed_edges')!=0:
            raise ValueError('Unsafe edges recorded')
        baselines=native.get('baselines',{})
        quality=number_or_none(observed(record,'executed_distance'))
    for b in BASELINES[exp]:
        if b not in baselines:raise ValueError('Baseline missing: '+b)
    provider_responses=observed(record,'provider_responses')
    if type(provider_responses) is not int or provider_responses<0:raise ValueError('Missing provider_responses')
    raw_metrics=details.get('metrics',{})
    if bool(raw_metrics.get('success'))!=measured_success:raise ValueError('Raw metric success mismatch')
    key=(exp,case['scenario_sha256'],ident['planner_seed'],ident['vlm_repeat'],
         ident['model_alias'],ident['prompt_id'],plan['config']['mode'],
         plan['config'].get('sensor_range_cells') if exp!='E5' else None,
         plan['config'].get('sensor_fov_deg') if exp!='E5' else None)
    row={'run_dir':run_dir.as_posix(),'plan_sha256':plan['plan_sha256'],'job_id':job['job_id'],
         'experiment':exp,'case_id':case['case_id'],'scenario_sha256':case['scenario_sha256'],
         'map_id':case['map_id'],'map_family':case['map_family'],'split':'development',
         'planner_seed':ident['planner_seed'],'vlm_repeat':ident['vlm_repeat'],
         'mode':plan['config']['mode'],'task':task,'model_alias':ident['model_alias'],
         'prompt_id':ident['prompt_id'],'success':measured_success,
         'failure_reason':observed(record,'failure_reason'),
         'quality_value':quality,'actual_vlm_used':used,'logical_calls':logical,
         'provider_responses':provider_responses,
         'fallback_used':observed(record,'fallback_used'),
         'moves':observed(record,'moves'),'scans':observed(record,'scans'),
         'replans':observed(record,'replans'),
         'unsafe_executed_edges':observed(record,'unsafe_executed_edges'),
         'independent_replay_pass':observed(record,'independent_replay_pass'),
         'metric_missing':sum(x.get('state')=='missing' for x in record['measurements'].values()),
         'metric_total':len(record['measurements']),
         'api_cost_status':record['measurements'].get('api_cost_usd',{}).get('state'),
         'http_attempts_status':record['measurements'].get('http_attempts',{}).get('state'),
         'token_status':record['measurements'].get('input_tokens',{}).get('state'),
         'record_sha256':sha(record_path),'details_sha256':sha(details_path),
         'record_path':(record_path.relative_to(run_dir)).as_posix(),
         'details_path':(details_path.relative_to(run_dir)).as_posix(),
         '_identity':key}
    pairs=[]
    for name in BASELINES[exp]:
        base_success,base_quality=_baseline_fields(exp,baselines[name],task)
        pairs.append({'job_id':job['job_id'],'experiment':exp,'case_id':case['case_id'],
            'map_id':case['map_id'],'map_family':case['map_family'],
            'mode':row['mode'],'task':task,'actual_vlm_used':used,'baseline':name,
            'guided_success':measured_success,'baseline_success':base_success,
            'outcome':('guided_only' if measured_success and not base_success else
                       'baseline_only' if base_success and not measured_success else
                       'both_success' if measured_success else 'both_fail'),
            'guided_quality':quality if measured_success else None,
            'baseline_quality':base_quality if base_success else None,
            'paired_quality_delta':(quality-base_quality if measured_success and base_success
                                    and quality is not None and base_quality is not None else None)})
    diagnostic=_diagnostic(exp,details,job['job_id'])
    return row,pairs,diagnostic


def _diagnostic(exp,details,job_id):
    m=details.get('metrics',{});d=details.get('details',{});g=d.get('guided',{})
    start=g.get('start_xy');goal=g.get('goal_xy');final=g.get('final_xy')
    def manhattan(a,b):
        if not isinstance(a,(list,tuple)) or not isinstance(b,(list,tuple)) or len(a)!=2 or len(b)!=2:return None
        if not all(type(v) in (int,float) and math.isfinite(v) for v in [*a,*b]):return None
        return round(sum(abs(x-y) for x,y in zip(a,b)),5)
    trail=g.get('executed_path_xy')
    unique=None
    if isinstance(trail,list) and trail:
        unique=len(set(tuple(x) for x in trail if isinstance(x,(list,tuple)) and len(x)==2))
    baseline_outcomes={}
    for name,data in d.get('baselines',{}).items():
        if isinstance(data,dict):baseline_outcomes[name]=data.get('success')
    return {'job_id':job_id,'experiment':exp,'reason':m.get('failure_reason'),
       'move_budget_exhausted':m.get('failure_reason')=='move_budget_exhausted',
       'moves':m.get('moves'),'executed_distance':m.get('executed_distance'),
       'start_to_goal_manhattan_lower_bound':manhattan(start,goal) if exp!='E5' else None,
       'final_to_goal_manhattan_lower_bound':manhattan(final,goal) if exp!='E5' else None,
       'unique_positions_in_saved_path':unique,
       'baseline_success':baseline_outcomes,
       'all_listed_baselines_failed':bool(baseline_outcomes) and all(v is False for v in baseline_outcomes.values()),
       'safety_audit_pass':(d.get('safety_audit') or {}).get('pass'),
       'actual_vlm_used':details.get('actual_vlm_used')}


def wilson(success,n):
    if n==0:return None
    z=1.959963984540054
    p=success/n; den=1+z*z/n
    c=(p+z*z/(2*n))/den
    r=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return [round(max(0,c-r),6),round(min(1,c+r),6)]


def sign_pvalue(guided_only,baseline_only):
    # Exact 2-sided binomial sign test for discordant *paired binary outcomes*.
    n=guided_only+baseline_only
    if n==0:return None
    k=min(guided_only,baseline_only)
    return min(1.,2*sum(math.comb(n,j) for j in range(k+1))/(2**n))


def aggregate(rows,pairs,diagnostics):
    grouped=defaultdict(list)
    for r in rows:
        k=(r['experiment'],r['mode'],r['map_family'],r['model_alias'],r['prompt_id'],r['task'])
        grouped[k].append(r)
    groups=[]
    for key,rs in sorted(grouped.items(),key=lambda t:repr(t[0])):
        n=len(rs);wins=sum(r['success'] for r in rs)
        groups.append({'experiment':key[0],'mode':key[1],'map_family':key[2],
            'model_alias':key[3],'prompt_id':key[4],'task':key[5],'jobs':n,'unique_maps':len({r['map_id'] for r in rs}),
            'successes':wins,'success_rate':round(wins/n,6),'wilson_95_episode_descriptive':wilson(wins,n),
            'actual_vlm_used_cases':sum(r['actual_vlm_used'] for r in rs),
            'logical_calls':sum(r['logical_calls'] for r in rs),
            'move_budget_exhausted':sum(r['failure_reason']=='move_budget_exhausted' for r in rs)})
    pairgroups=defaultdict(list)
    for p in pairs:pairgroups[(p['experiment'],p['mode'],p['map_family'],p['baseline'],p['task'])].append(p)
    paired=[]
    for key,ps in sorted(pairgroups.items(),key=lambda t:repr(t[0])):
        c=Counter(p['outcome'] for p in ps)
        diff=[p['paired_quality_delta'] for p in ps if p['paired_quality_delta'] is not None]
        paired.append({'experiment':key[0],'mode':key[1],'map_family':key[2],'baseline':key[3],'task':key[4],
            'pairs':len(ps),'both_success':c['both_success'],'both_fail':c['both_fail'],
            'guided_only':c['guided_only'],'baseline_only':c['baseline_only'],
            'paired_success_difference':round((c['guided_only']-c['baseline_only'])/len(ps),6),
            'exact_sign_p_discordant_descriptive':sign_pvalue(c['guided_only'],c['baseline_only']),
            'paired_quality_n':len(diff),'mean_quality_delta_both_success_only':(round(sum(diff)/len(diff),6) if diff else None),
            'quality_direction':('higher_is_better' if key[4]=='safest' else 'lower_is_better')})
    missing={'api_cost_usd':sum(r['api_cost_status']!='observed' for r in rows),
             'http_attempts':sum(r['http_attempts_status']!='observed' for r in rows),
             'input_tokens':sum(r['token_status']!='observed' for r in rows)}
    cautions=['DEVELOPMENT ONLY: results are not independent main-test outcomes.',
       'Episode-level Wilson intervals and sign tests are descriptive; maps may share structure and are not independent clusters.',
       'No cross-model or prompt effect can be inferred from offline VLM-absent runs.',
       'Distances are compared only when BOTH paired arms succeed; budget failures are not assigned a quality delta.',
       'Logical calls are not billed HTTP attempts, tokens or USD.',
       'P5.4 did not cryptographically pin details.json at job completion: this analysis snapshots its current bytes but cannot prove earlier baseline fields were unchanged.',
       'P5.4 integrates E5-E7 only; E1-E4/E8/E9 require additional implementation and E9 independent certification.']
    if rows and not any(r['actual_vlm_used'] for r in rows):
        cautions.append('ZERO actual VLM-used cases: this screening measures offline baseline/fallback behavior, not VLM benefit.')
    if any(d['move_budget_exhausted'] for d in diagnostics):
        cautions.append('Movement-budget exhaustion observed. Diagnose navigation trajectories/case difficulty; do not simply raise budget and compare across inconsistent caps.')
    return groups,paired,missing,cautions


def collect(repo:Path, run_dirs):
    from src.experiments import p5_main_runner as runner
    root=repo.resolve();rows=[];pairs=[];diagnostics=[];sources=[]
    seen=set();input_files=[];pending=[]
    for path in run_dirs:
        previous_count=len(rows)
        run=runner.safe(root,path)
        if not run.is_dir():raise FileNotFoundError(run)
        plan=runner.check_plan(root,run,check_live=True)
        if plan['config']['split']!='development':raise ValueError('P5.5a refuses non-development split')
        if plan.get('scientific_independence_certified') is not False:
            raise ValueError('Unexpected scientific status; manual review required')
        st=runner.status(run,plan)
        if st['problem_jobs'] or st['counts'].get('corrupt') or st['counts'].get('uncertain_or_failed'):
            raise ValueError('P5.4 jobs have corrupt/uncertain state: '+str(st))
        if st['counts'].get('pending'):pending.append({'plan_dir':str(run),'pending':st['counts']['pending']})
        input_files.append(run/'plan.json')
        sources.append({'path':runner.rel(root,run),'plan_sha256':plan['plan_sha256'],'status':st})
        for job in plan['jobs']:
            folder=run/'jobs'/job['job_id']
            if not (folder/'COMPLETED.json').is_file():continue
            r,pr,d=_job_record(job,plan,folder,run)
            if r['_identity'] in seen:raise ValueError('Duplicate scientific identity across plans: '+str(r['_identity']))
            seen.add(r['_identity']);r.pop('_identity')
            rows.append(r);pairs.extend(pr);diagnostics.append(d)
            input_files.extend([folder/'STARTED.json',folder/'COMPLETED.json',folder/'record.json',folder/'details.json'])
        if st['counts'].get('completed')!=len(rows)-previous_count:
            raise ValueError('Completed-job count mismatch')
    groups,comparison,missing,cautions=aggregate(rows,pairs,diagnostics)
    return {'rows':rows,'pairs':pairs,'diagnostics':diagnostics,
        'groups':groups,'paired_comparisons':comparison,'missing_cost_fields':missing,
        'cautions':cautions,'sources':sources,'pending_plans':pending,
        'inputs':[{'path':runner.rel(root,p),'sha256':sha(p)} for p in input_files],
        'pass':True,'main_ready':False,'development_screening_ready':bool(rows)}


def report_text(data):
    rows=data['rows']; lines=['# P5.5a — Development Screening & Analysis','',
       '> Engineering/development evidence only. **NOT** independent main benchmark results.','',
       f"Completed audited jobs: **{len(rows)}**; plans: **{len(data['sources'])}**; actual VLM-used jobs: **{sum(r['actual_vlm_used'] for r in rows)}**.",
       '', '## Per-experiment, mode, map-family summary','',
       '| Experiment | Mode | Family | Jobs | Success | Distinct maps | Used VLM |','|---|---|---|---:|---:|---:|---:|']
    for g in data['groups']:
        lines.append(f"| {g['experiment']} | {g['mode']} | {g['map_family']} | {g['jobs']} | {g['successes']} | {g['unique_maps']} | {g['actual_vlm_used_cases']} |")
    lines+=['','## Within-case paired binary success comparisons','',
            '| Experiment | Baseline | Pairs | Both success | Both fail | Guided only | Baseline only |',
            '|---|---|---:|---:|---:|---:|---:|']
    for p in data['paired_comparisons']:
        lines.append(f"| {p['experiment']} | {p['baseline']} | {p['pairs']} | {p['both_success']} | {p['both_fail']} | {p['guided_only']} | {p['baseline_only']} |")
    lines+=['','## Failure diagnostics','']
    for d in data['diagnostics']:
        if d['reason']:
            lines.append(f"- `{d['job_id']}`: **{d['reason']}**; moves={d['moves']}; saved start→goal Manhattan lower bound={d['start_to_goal_manhattan_lower_bound']}; final→goal={d['final_to_goal_manhattan_lower_bound']}; all baselines failed={d['all_listed_baselines_failed']}.")
    lines+=['','## Measurement completeness','']
    for k,v in data['missing_cost_fields'].items():lines.append(f'- {k}: missing/not observed for {v}/{len(rows)} jobs')
    lines+=['','## Cautions','']+['- '+s for s in data['cautions']]
    lines+=['','Files: `screening.json`, `jobs.csv`, `pairs.csv`, `diagnostics.json`, `input_hashes.json`, `REPORT.md`.','']
    return '\n'.join(lines)


def _csv_bytes(rows):
    import io
    buff=io.StringIO(newline='')
    if rows:
        w=csv.DictWriter(buff,fieldnames=list(rows[0]),extrasaction='raise')
        w.writeheader();w.writerows(rows)
    return buff.getvalue().encode('utf-8-sig')


def write_analysis(repo,output_dir,data):
    from src.experiments.p5_main_runner import safe
    target=safe(repo.resolve(),output_dir)
    if target.exists():raise FileExistsError('Refuse to overwrite output: '+str(target))
    target.mkdir(parents=True,exist_ok=False)
    result={k:v for k,v in data.items() if k not in ('rows','pairs','diagnostics','inputs')}
    result.update({'schema':SCHEMA,'generated_at_utc':datetime.now(timezone.utc).isoformat(),
                   'job_count':len(data['rows']),'pair_count':len(data['pairs']),
                   'actual_vlm_used_jobs':sum(r['actual_vlm_used'] for r in data['rows'])})
    files={'screening.json':json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False).encode('utf8')+b'\n',
           'jobs.csv':_csv_bytes(data['rows']), 'pairs.csv':_csv_bytes(data['pairs']),
           'diagnostics.json':(json.dumps(data['diagnostics'],ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode(),
           'input_hashes.json':(json.dumps({'inputs':data['inputs']},indent=2,ensure_ascii=False)+'\n').encode(),
           'REPORT.md':report_text(data).encode('utf8')}
    for name,blob in files.items():
        with (target/name).open('xb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
    manifest={'schema':SCHEMA,'outputs':{k:sha(target/k) for k in files},'main_ready':False}
    with (target/'OUTPUT_HASHES.json').open('x',encoding='utf8') as f:
        json.dump(manifest,f,indent=2);f.write('\n')
    return result


def verify_analysis(repo,output_dir):
    from src.experiments.p5_main_runner import safe
    directory=safe(repo,output_dir)
    manifest=read_json(directory/'OUTPUT_HASHES.json');issues=[]
    if manifest.get('schema')!=SCHEMA:issues.append('Wrong output schema')
    for fname,hash_value in manifest.get('outputs',{}).items():
        p=directory/fname
        if p.parent.resolve()!=directory.resolve() or not p.is_file() or sha(p)!=hash_value:
            issues.append('Output changed/missing: '+fname)
    input_info=read_json(directory/'input_hashes.json')
    for entry in input_info['inputs']:
        p=safe(repo,entry['path'])
        if not p.is_file() or sha(p)!=entry['sha256']:issues.append('Input changed/missing: '+entry['path'])
    return {'schema':SCHEMA,'pass':not issues,'issues':issues,
            'outputs_checked':len(manifest.get('outputs',{})),
            'inputs_checked':len(input_info['inputs']),'main_ready':False}


def diagnose_details(e6:Path,e7:Path):
    summaries=[]
    for exp,p in [('E6',e6),('E7',e7)]:
        details=read_json(p)
        if details.get('mode')!='off':raise ValueError('Expecting offline details only')
        summaries.append(_diagnostic(exp,details,p.name))
    return {'schema':SCHEMA,'scope':'UNPAIRED_RAW_DETAILS_DIAGNOSTIC_NOT_P5_4_VERIFIED',
         'main_ready':False,'diagnostics':summaries,
         'caution':'Pass an authenticated P5.4 plan to analyze for scientific identity, input checksum and paired result screening.'}
