"""Unified *development* control over frozen E1-E4, E5-E7 and E8 plans.

Never changes native plans or authenticated job results. E9 technical draft is
read/verified as SEALED only; no final-test invocation is implemented here.
One job at a time is delegated to the existing native, resumable runner.
"""
from __future__ import annotations
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 'p5_unified_control_v1'
E14 = 'p5_e1e4_development_gateway_v1'
E57 = 'p5_main_runner_v1_0'
LABEL = re.compile(r'^[a-z][a-z0-9_]{0,30}$')


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def canonical(obj):
    return json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode('utf-8')


def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def safe(repo,part,*,file=False):
    repo=Path(repo).resolve(); p=Path(part)
    out=(p if p.is_absolute() else repo/p).resolve()
    if not out.is_relative_to(repo):raise ValueError('Path outside repository: '+str(part))
    if file and not out.is_file():raise FileNotFoundError(out)
    return out


def rel(repo,p):return Path(p).resolve().relative_to(Path(repo).resolve()).as_posix()


def write_new(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False).encode('utf-8')+b'\n'
    with path.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())


def _native(repo,folder):
    from src.experiments import p5_dev_e1e4_runner as a, p5_main_runner as b
    root=Path(folder);header=read(root/'plan.json');schema=header.get('schema')
    if schema==E14:
        plan=a.check_plan(repo,root)
        status=a.status(root,plan)
    elif schema==E57:
        plan=b.check_plan(repo,root)
        status=b.status(root,plan)
    else:raise ValueError('Unknown native plan schema: '+str(schema))
    return plan,status


def _counts_problem(status):
    return bool(status.get('problem_jobs')) or any(status['counts'].get(k,0)>0 for k in
        ('corrupt','uncertain_or_failed','failed','error'))


def _native_reserved(folder,plan):
    return sum(int(j.get('logical_api_reservation',0)) for j in plan['jobs'] if
        (Path(folder)/'jobs'/j['job_id']/'STARTED.json').is_file())


def _e8_coverage(jobs):
    # Two different versioned prompts on the EXACT same sample/model/seed/repeat.
    keys=defaultdict(set)
    for j in jobs:
        k=j['identity'];exp=k['experiment']
        if exp not in ('E1','E2','E3','E4'):continue
        identity=(exp,k['sample_id'],k.get('scenario_sha256'),k.get('model_alias'),
                  k.get('planner_seed'),k.get('vlm_repeat'))
        keys[identity].add(k['prompt_id'])
    return {e:sum(k[0]==e and len(v)>=2 for k,v in keys.items()) for e in ('E1','E2','E3','E4')}


def prepare(repo,bindings,technical_draft=None):
    repo=Path(repo).resolve();found=[];seen=set();physical=set();coverage=set();e8=[]
    for label,dirname in bindings:
        if not LABEL.fullmatch(label) or label in seen:raise ValueError('Duplicate/invalid plan label')
        seen.add(label)
        root=safe(repo,dirname);p,st=_native(repo,root)
        if root in physical:raise ValueError('Same native plan attached twice')
        physical.add(root)
        if p['schema']==E14:
            if p.get('scope')!='DEVELOPMENT_ONLY_NOT_APPROVED_MAIN' or p['config'].get('split')!='development':
                raise ValueError('Unapproved E1-E4 scope')
            e8+=p['jobs']
        else:
            if p['config']['split'] not in ('development','validation'):
                raise ValueError('Test split prohibited')
            if p['config']['mode'] not in ('off','remote'):
                raise ValueError('Invalid P5 mode')
        coverage.update(j['identity']['experiment'] for j in p['jobs'])
        found.append({'label':label,'path':rel(repo,root), 'schema':p['schema'],
                      'plan_sha256':p['plan_sha256'],'plan_file_sha256':sha(root/'plan.json'),
                      'jobs_planned':len(p['jobs']),'initial_completed':st['counts'].get('completed',0)})
    if not found:raise ValueError('At least one existing native plan is required')
    e9=None
    if technical_draft is not None:
        from tools.p5_e9_street_bridge import verify_draft
        path=safe(repo,technical_draft)
        if not (path/'TECHNICAL_DRAFT.json').is_file():raise FileNotFoundError(path/'TECHNICAL_DRAFT.json')
        v=verify_draft(repo,path)
        if not v['pass']:raise ValueError('E9 technical draft invalid: '+str(v['issues']))
        e9={'path':rel(repo,path),'file_sha256':sha(path/'TECHNICAL_DRAFT.json'),
            'draft_sha256':read(path/'TECHNICAL_DRAFT.json')['draft_sha256'],
            'scientifically_certified':False,'test_executed':False}
    result={'schema':SCHEMA,'scope':'DEVELOPMENT_CONTROL_NOT_OFFICIAL_MAIN',
            'native_plans':found,'e9_sealed_draft':e9,
            'coverage':{'experiments_with_runner':sorted(coverage),
                        'e8_matched_prompt_groups':_e8_coverage(e8),
                        'e9_holdout_executed':False},
            'main_ready':False,'independent_test_certified':False,
            'rules':['Only existing native CLI may execute jobs',
                     'E9 holdout execution is prohibited in this controller',
                     'No auto-retry of uncertain remote attempts',
                     'Do not treat fallback success as guided/VLM success',
                     'Developer results are not independent test inference']}
    result['control_sha256']=digest(result)
    return result


def check(repo,folder,*,live=True):
    repo=Path(repo).resolve();folder=safe(repo,folder)
    manifest=read(folder/'CONTROL.json')
    if manifest.get('schema')!=SCHEMA:raise ValueError('Wrong control schema')
    chk=manifest.get('control_sha256')
    if chk!=digest({k:v for k,v in manifest.items() if k!='control_sha256'}):
        raise ValueError('Control manifest modified')
    if manifest.get('main_ready') is not False or manifest.get('independent_test_certified') is not False:
        raise ValueError('Unsafe control release status')
    if live:
        for item in manifest['native_plans']:
            root=safe(repo,item['path'])
            if sha(root/'plan.json')!=item['plan_file_sha256']:
                raise ValueError('Native plan bytes changed: '+item['label'])
            p,_=_native(repo,root)
            if p['plan_sha256']!=item['plan_sha256'] or p['schema']!=item['schema']:
                raise ValueError('Native plan changed')
        if manifest['e9_sealed_draft']:
            from tools.p5_e9_street_bridge import verify_draft
            e=manifest['e9_sealed_draft'];root=safe(repo,e['path'])
            if sha(root/'TECHNICAL_DRAFT.json')!=e['file_sha256']:
                raise ValueError('E9 technical draft bytes changed')
            v=verify_draft(repo,root)
            if not v['pass']:raise ValueError('E9 technical holdout integrity broken')
    return manifest


def status(repo,folder):
    p=check(repo,folder)
    rows=[];all_issues=[];totals=Counter()
    for item in p['native_plans']:
        base=safe(repo,item['path']);native,s=_native(repo,base)
        reserved=_native_reserved(base,native)
        state={'label':item['label'],'schema':item['schema'],'path':item['path'],
               'total':s['total'],'counts':s['counts'],'reserved_logical_calls':reserved,
               'problem_jobs':s.get('problem_jobs',[])}
        if _counts_problem(s):
            all_issues.append({'label':item['label'],'issue':'uncertain/corrupt/failed native jobs'})
        totals.update(s['counts'])
        rows.append(state)
    return {'schema':SCHEMA,'scope':p['scope'],'sources':rows,
            'all_counts':dict(totals),'issues':all_issues,
            'all_native_jobs_completed':not bool(all_issues) and totals.get('pending',0)==0,
            'e9_technical_draft_verified':bool(p['e9_sealed_draft']),
            'e9_holdout_executed':False,'main_ready':False}


def _row_from_native(folder,job,schema):
    base=Path(folder)/'jobs'/job['job_id'];doc=base/'COMPLETED.json'
    if not doc.is_file():return None
    r=read(base/'record.json');k=job['identity'];exp=k['experiment']
    if schema==E14:
        out={**r, 'dataset':job['case'].get('dataset','patheval'),
             'map_family':job['case'].get('map_family'), 'native_status':r.get('status')}
        nativefile=base/'child'/'records.jsonl'
        if exp in ('E2','E4') and nativefile.is_file():
            lines=[json.loads(t) for t in nativefile.read_text(encoding='utf-8').splitlines() if t.strip()]
            if len(lines)!=1:raise ValueError('Unexpected native record count')
            n=lines[0]
            if exp=='E2':
                vlm=n.get('vlm') or {};baseline=n.get('baseline') or {}
                selected=n.get('selected');choice=vlm.get('parsed_choice')
                # Preserve original (known wrong) gateway attribution and publish sidecar attribution.
                applied=(n.get('status')=='success' and vlm.get('valid_response') is True
                         and selected is not None and choice is not None and selected==choice
                         and (vlm.get('calls') or 0)>0)
                out.update(vlm_selection_applied=bool(applied),
                    attribution_disagrees_with_gateway=(applied != bool(r.get('actual_vlm_used'))),
                    oracle_correct=baseline.get('oracle_correct'),oracle_regret=baseline.get('oracle_regret'),
                    oracle_selected=baseline.get('oracle_selected'))
            else:
                stats=n.get('stats') or {}
                out.update(vlm_guided_success=(n.get('status')=='success' and
                            stats.get('vlm_contribution_accepted') is True and not stats.get('fallback_used',False)),
                           baseline_fallback=(n.get('status')=='fallback' or stats.get('fallback_used') is True),
                           guided_attempt_diagnostics_present=bool(stats.get('guided_attempt')))
        return out
    from src.experiments.p5_unified_dev_analysis import observed
    meta=r['metadata']; m=r['measurements']
    out={'job_id':job['job_id'],'experiment':exp,'model_alias':meta.get('model_alias'),
         'prompt_id':meta.get('prompt_id'),'sample_id':meta.get('scenario_id'),
         'map_id':meta.get('map_id'),'map_family':meta.get('map_family'),
         'dataset':meta.get('dataset'),'split':meta.get('split'),'planner_seed':k.get('planner_seed'),
         'vlm_repeat':k.get('vlm_repeat'),'success':observed(r,'success'),
         'actual_vlm_used':observed(r,'actual_vlm_used'), 'fallback_used':observed(r,'fallback_used'),
         'logical_calls':observed(r,'logical_calls'),'http_attempts':observed(r,'http_attempts'),
         'input_tokens':observed(r,'input_tokens'),'output_tokens':observed(r,'output_tokens'),
         'latency_s':observed(r,'vlm_latency_s'),'end_to_end_time_s':observed(r,'end_to_end_time_s'),
         'path_length':observed(r,'path_length'),'executed_distance':observed(r,'executed_distance')}
    return out


def report_data(repo,folder):
    p=check(repo,folder);st=status(repo,folder)
    records=[];e8groups=defaultdict(list); scientific_keys=defaultdict(list)
    for item in p['native_plans']:
        base=safe(repo,item['path']);native,_=_native(repo,base)
        for j in native['jobs']:
            r=_row_from_native(base,j,item['schema'])
            if r is None:continue
            r['source_label']=item['label']
            records.append(r)
            ident=j['identity']
            scientific_identity={key:ident.get(key) for key in sorted(ident)}
            scientific_identity['source_split']=r.get('split') or native['config'].get('split')
            scientific_keys[digest(scientific_identity)].append(r)
            if item['schema']==E14:
                ident=j['identity'];key=(item['label'],ident['experiment'],ident['sample_id'],
                      ident.get('scenario_sha256'),ident.get('model_alias'),
                      ident.get('planner_seed'),ident.get('vlm_repeat'))
                e8groups[key].append(r)
    # No per-episode claim of independence; two prompts on same fixed case are exploratory.
    pairs=[]
    for key,rows in e8groups.items():
        if len({r.get('prompt_id') for r in rows})<2:continue
        ordered=sorted(rows,key=lambda x:x.get('prompt_id',''))
        for i in range(len(ordered)):
            for j in range(i+1,len(ordered)):
                a,b=ordered[i],ordered[j]
                cell={'source_label':key[0],'experiment':key[1],
                      'sample_id':key[2],'prompt_a':a['prompt_id'],'prompt_b':b['prompt_id'],
                      'a_success':a.get('success'),'b_success':b.get('success')}
                for field in ('path_length','oracle_regret','vlm_guided_success','baseline_fallback'):
                    cell['a_'+field]=a.get(field);cell['b_'+field]=b.get(field)
                pairs.append(cell)
    duplicates=[{'scientific_identity_hash':key,'source_labels':[x['source_label'] for x in rows],
                 'job_ids':[x['job_id'] for x in rows]}
                for key,rows in scientific_keys.items() if len(rows)>1]
    # E1-E4 qualification and E8 may repeat the SAME identity; do not inflate N.
    unique_records=[rows[0] for rows in scientific_keys.values()]
    by_exp=defaultdict(list)
    for row in unique_records:by_exp[row['experiment']].append(row)
    metrics={}
    for exp,rows in sorted(by_exp.items()):
        v={'jobs_completed':len(rows),'actual_vlm_used_native_count':sum(x.get('actual_vlm_used') is True for x in rows),
           'successes':sum(x.get('success') is True for x in rows),
           'fallback_jobs':sum(x.get('fallback_used') is True for x in rows),
           'missing_attempts':sum(x.get('http_attempts') is None for x in rows),
           'missing_tokens':sum(x.get('input_tokens') is None or x.get('output_tokens') is None for x in rows)}
        if exp=='E1':v.update(correct=sum(x.get('native_status')=='CORRECT' for x in rows),
                scorable=sum(x.get('accuracy_denominator') is True for x in rows))
        if exp=='E2':v.update(vlm_selection_applied=sum(x.get('vlm_selection_applied') is True for x in rows),
                oracle_correct=sum(x.get('oracle_correct') is True for x in rows),
                oracle_scorable=sum(isinstance(x.get('oracle_correct'),bool) for x in rows),
                oracle_regret=[x['oracle_regret'] for x in rows if isinstance(x.get('oracle_regret'),(int,float))])
        if exp=='E4':v.update(guided_successes=sum(x.get('vlm_guided_success') is True for x in rows),
                baseline_fallbacks=sum(x.get('baseline_fallback') is True for x in rows))
        metrics[exp]=v
    missing=[x for x in ['E1','E2','E3','E4','E5','E6','E7'] if x not in metrics]
    return {'schema':SCHEMA,'scope':'DEVELOPMENT_DESCRIPTIVE_ONLY',
        'control_sha256':p['control_sha256'],'jobs_completed':len(records),
        'scientific_unique_records':len(unique_records),
        'duplicate_scientific_identities':duplicates,
        'by_experiment':metrics,'missing_experiments':missing,
        'e8_executed_prompt_pairs':pairs,
        'e9_status':'SEALED_TECHNICAL_DRAFT_NOT_TESTED' if p['e9_sealed_draft'] else 'NO_DRAFT_ATTACHED',
        'native_plan_status':st,'records':records,'main_ready':False,
        'scientific_blockers':['E9 independent-test attestation/approval absent',
          'No approved official test dispatcher',
          'E2 attribution is corrected in this derived view only',
          'E5-E7 provider HTTP/token/USD accounting incomplete',
          'No map-cluster statistical inference in this development report',
          'Duplicate scientific identities across plans are retained as artifacts but counted only once']}


def save_report(repo,folder):
    folder=safe(repo,folder);data=report_data(repo,folder)
    (folder/'report.json').write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    (folder/'REPORT.md').write_text('\n'.join([
        '# Phase 5 unified development evidence — not official main', '',
        f"Completed jobs: **{data['jobs_completed']}**; unique scientific identities: **{data['scientific_unique_records']}**.",
        f"Duplicate identity groups excluded from per-experiment denominator: {len(data['duplicate_scientific_identities'])}.",
        f"Missing E1–E7: {', '.join(data['missing_experiments']) or 'none'}.",
        f"E8 executed prompt pairs: {len(data['e8_executed_prompt_pairs'])}.",
        f"E9 status: {data['e9_status']}.", '',
        '## By experiment',
        *[f"- **{name}**: {x['jobs_completed']} completed, {x['successes']} native successes, "
          f"{x['actual_vlm_used_native_count']} native VLM-used, {x['missing_tokens']} missing token records"
          for name,x in data['by_experiment'].items()], '',
        '## Scientific blockers',
        *['- '+s for s in data['scientific_blockers']], '',
        'E2 correction does not mutate prior authenticated records. E4 baseline fallback is not guided success.',''
    ]),encoding='utf-8')
    # Report is a derived snapshot, overwrite is allowed; no experiment artifacts change.
    fields=['source_label','job_id','experiment','sample_id','map_id','map_family','model_alias','prompt_id',
            'planner_seed','vlm_repeat','success','actual_vlm_used','vlm_selection_applied',
            'oracle_correct','oracle_regret','vlm_guided_success','baseline_fallback',
            'logical_calls','http_attempts','input_tokens','output_tokens','latency_s',
            'end_to_end_time_s','path_length','executed_distance']
    with (folder/'records.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(data['records'])
    return {k:v for k,v in data.items() if k!='records'}


def run_one(repo,folder,label,*,allow_api=False,max_logical_calls=0,global_max_reservations=0,
            timeout_s=900):
    repo=Path(repo).resolve();folder=safe(repo,folder)
    p=check(repo,folder);named={x['label']:x for x in p['native_plans']}
    if label not in named:raise ValueError('Unknown plan label')
    all_status=status(repo,folder)
    if all_status['issues']:raise RuntimeError('Uncertain/corrupt native jobs; do not continue')
    item=named[label];target=safe(repo,item['path']);n,st=_native(repo,target)
    if (target/'RUNNING.lock').exists():raise RuntimeError('Native runner already running/uncertain')
    pending=[j for j in n['jobs'] if not (target/'jobs'/j['job_id']/'COMPLETED.json').exists()]
    if not pending:return {'no_pending_jobs':True,'label':label,'status':st}
    if max_logical_calls<0 or global_max_reservations<0 or timeout_s<1:raise ValueError('Bad caps')
    required=int(pending[0]['logical_api_reservation'])
    total=sum(s['reserved_logical_calls'] for s in all_status['sources'])
    # Offline native mode may be run without API; E1-E4 are always remote.
    if item['schema']==E14 or n['config']['mode']=='remote':
        if not allow_api or max_logical_calls<1 or global_max_reservations<total+required:
            raise PermissionError('Remote needs opt-in + per-plan cumulative and GLOBAL reservations')
    if item['schema']==E14:
        cli='tools/p5_dev_main_gateway.py'
    else:cli='tools/p5_main_benchmark.py'
    args=[sys.executable,'-B',str(repo/cli),'--repo',str(repo),'run','--plan-dir',str(target),
          '--max-logical-calls',str(max_logical_calls),'--max-jobs','1','--timeout-s',str(timeout_s)]
    if allow_api:args.append('--allow-api')
    lock=folder/'RUNNING.lock'
    with lock.open('x',encoding='utf-8') as f:f.write(label+'\n')
    try:
        completed_before=st['counts'].get('completed',0)
        proc=subprocess.run(args,cwd=repo,check=False)
        if proc.returncode!=0:
            raise RuntimeError('Native runner failed or was interrupted; inspect its job artifacts, NEVER auto-retry')
        _,after=_native(repo,target)
        return {'label':label,'native_exit':0,'completed_before':completed_before,
                'completed_after':after['counts'].get('completed',0),'source_status':after,
                'main_ready':False}
    finally:lock.unlink(missing_ok=True)
