"""Balanced MovingAI/SLAM non-holdout cohort for native E2--E7 research.

Only unseen scenario rows from maps already assigned to development are eligible.
Never promotes a P5.3 validation/candidate-test map into an independent test.
A separate, sealed E9 Street cohort remains the independent generalization set.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys

SCHEMA = 'p5_main_movingai_slam_cohort_v1'
EXPS = ('E2','E3','E4','E5','E6','E7')
PROMPTS = {'E2':'ranking_v1','E3':'subgoal_v1','E4':'guided_sampling_v1',
           'E5':'planner_selection_direct_v1','E6':'p4_frontier_event_driven',
           'E7':'p4_repair_event_driven'}
PINS = ('src/experiments/p5_main_cohort.py','tools/p5_main_cohort.py',
        'tools/p5_main_cohort_job.py','src/experiments/fullmap_benchmark.py',
        'src/experiments/e5_planner_selection.py','src/experiments/p5_fullmap_native_qualification.py',
        'src/experiments/main_benchmark_protocol.py','tools/p4_e6_frontier_pilot.py',
        'tools/p4_e7_feedback_pilot.py','configs/planners.yaml','configs/models.yaml',
        'configs/vlm_fullmap.yaml','configs/integration_prompts.yaml','configs/e5_planner_prompts.yaml')


def canonical(v):
    return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()


def digest(v):return hashlib.sha256(canonical(v)).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()


def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))


def within(repo,path,exist=False):
    repo=Path(repo).resolve();p=Path(path)
    p=(p if p.is_absolute() else repo/p).resolve()
    if not p.is_relative_to(repo):raise ValueError('Path escapes repository: '+str(path))
    if exist and not p.is_file():raise FileNotFoundError(p)
    return p


def rel(repo,path):return Path(path).resolve().relative_to(Path(repo).resolve()).as_posix()


def write_new(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False).encode()+b'\n')
        f.flush();os.fsync(f.fileno())


def _rank(seed,map_id,row):return digest([seed,map_id,row['scenario_index']])


def movingai_cases(repo,known,cases_per_map,seed,denied_maps,allowed_maps=None):
    from src.experiments.main_benchmark_protocol import read_movingai_map,read_scenarios,classify_map
    root=repo/'data/external/movingai';result=[]
    # Map family development-only; no room/warehouse/street, no calibration maps.
    for mp in sorted(root.glob('*.map')):
        family=classify_map(mp.name,'movingai')
        if family in ('room','warehouse') or 'street' in mp.stem.lower() or mp.stem in denied_maps:continue
        if allowed_maps is not None and mp.stem not in allowed_maps:continue
        if family not in ('maze','random','game'):continue
        grid,w,h=read_movingai_map(mp)
        if any('W' in line for line in grid):
            raise ValueError('Incompatible MovingAI W terrain in '+mp.name)
        scen_files=sorted((root/'scen-random').glob(mp.stem+'-random-*.scen'))
        if not scen_files:continue
        # Select a single existing raw scenario source, not a generated pose.
        scen=scen_files[0]
        candidates=read_scenarios(scen,map_width=w,map_height=h,map_name=mp.name,free_grid=grid)
        used={(x.get('map_id'),x.get('source_row_index')) for x in known}
        candidates=[x for x in candidates if (mp.stem,x['scenario_index']) not in used]
        candidates.sort(key=lambda x:(_rank(seed,mp.stem,x),x['scenario_index']))
        if len(candidates)<cases_per_map:
            raise ValueError(f'{mp.stem} only has {len(candidates)} fresh rows; requested {cases_per_map}')
        mp_sha=sha(mp);sc_sha=sha(scen)
        for row in candidates[:cases_per_map]:
            idx=row['scenario_index']
            c={'dataset':'movingai','map_family':family,'map_id':mp.stem,'map_path':rel(repo,mp),
               'map_sha256':mp_sha,'scenario_source':rel(repo,scen),'scenario_file_sha256':sc_sha,
               'source_row_index':idx,'start_xy':row['start_xy'],'goal_xy':row['goal_xy'],
               'official_distance':row['official_distance'],
               'split':'non_holdout_main_seen_family_new_scenarios','source_protocol':'MOVINGAI_REAL_SOURCE_ROW'}
            c['case_id']=f'{mp.stem}__main{idx:06d}__s{seed}'
            c['scenario_sha256']=digest([mp_sha,sc_sha,idx,c['start_xy'],c['goal_xy']])
            result.append(c)
    if not result:raise ValueError('No eligible MovingAI main maps with raw .scen files')
    return result


def slam_cases(repo,known,per_slam,seed,denied_maps):
    if not per_slam:return []
    import numpy as np
    from tools.p4_e6_make_manifest import select_scenarios
    result=[]
    cache=repo/'results/benchmark_v01/cache'
    for mp in sorted(cache.glob('*_free*_ds*.npy')):
        seq=mp.stem.split('_free')[0]
        if seq!='fr079' or mp.stem in denied_maps:continue
        grid=np.load(mp,allow_pickle=False)
        if grid.ndim!=2 or grid.dtype!=np.dtype('bool') or not 0<grid.size<=1000000:
            raise ValueError('SLAM map must be bool 2D grid: '+mp.name)
        used={(tuple(x['start_xy']),tuple(x['goal_xy'])) for x in known if x.get('map_id')==mp.stem}
        # Oversample; select only poses absent from the P5.3 development pilots.
        sampled=select_scenarios(grid,seed+111731,min(per_slam+len(used)+12,25),10,40)
        mp_sha=sha(mp);j=0
        for a,b,distance in sampled:
            start=[a[0]+.5,a[1]+.5];goal=[b[0]+.5,b[1]+.5]
            if (tuple(start),tuple(goal)) in used:continue
            j+=1
            c={'dataset':'slam','map_family':'slam','map_id':mp.stem,'sequence':seq,
               'map_path':rel(repo,mp),'map_sha256':mp_sha,'start_xy':start,'goal_xy':goal,
               'offline_shortest_steps':int(distance),'split':'non_holdout_main_seen_family_new_scenarios',
               'source_protocol':'SLAM_GENERATED_FIXED_SEED','generation':{'seed':seed+111731,'min_path':10,'max_path':40}}
            c['case_id']=f'{seq}__main{j:03d}__s{seed}'
            c['scenario_sha256']=digest([mp_sha,start,goal,c['generation']]);result.append(c)
            if j==per_slam:break
        if j<per_slam:raise ValueError('Insufficient fresh SLAM poses')
    if not result:raise ValueError('fr079 development SLAM grid not found')
    return result


def make_plan(repo,p53_dir,fixed_policy,*,per_movingai_map=24,per_slam_map=8,
              experiments=EXPS,model='gemini_31_flash_lite',mode='remote',
              seed=42,planner_seeds=(42,),vlm_repeats=1,sensor_range=4.,sensor_fov=120.,
              max_limited_calls=2):
    repo=Path(repo).resolve()
    if mode not in ('off','remote') or not experiments or any(e not in EXPS for e in experiments) or len(set(experiments))!=len(experiments):
        raise ValueError('Invalid mode or experiment list')
    if (not 1<=per_movingai_map<=200 or not 0<=per_slam_map<=20 or not 1<=vlm_repeats<=5
        or not planner_seeds or any(type(s)!=int or s<0 for s in planner_seeds)
        or not 1<=max_limited_calls<=5 or not 0<sensor_range<=100 or not 0<sensor_fov<=360):
        raise ValueError('Invalid cohort dimension')
    if mode=='off' and vlm_repeats!=1:raise ValueError('Identical deterministic offline repeats are not independent')
    if mode=='remote':
        from src.vlm.api_client import ModelRegistry
        spec=ModelRegistry(repo/'configs/models.yaml').models.get(model)
        if not spec or not spec.get('enabled') or not spec.get('vision') or spec.get('provider')=='mock':
            raise ValueError('Remote model not enabled and vision capable')
    source=within(repo,p53_dir)
    from src.experiments.p5_split_ablation import verify_output
    check=verify_output(repo,Path(rel(repo,source)))
    if not check['pass']:raise ValueError('P5.3 source validation failed: '+str(check.get('issues')))
    original=load(source/'split_manifest.json')
    if original.get('independent_test_certified') is not False:
        raise ValueError('Unexpected P5.3 approval state')
    known=original['cases']
    policy_path=within(repo,fixed_policy,exist=True);policy=load(policy_path)
    if policy.get('calibration_split')!='development' or policy.get('task')!='shortest':
        raise ValueError('E5 fixed-best development policy required')
    denied=set(policy.get('calibration_map_ids') or [])
    # Explicitly reserve *all* P5.3 validation/candidate-test maps, not just families.
    denied.update(c['map_id'] for c in known if c['split']!='development')
    allowed={x['map_id'] for x in known if x.get('dataset')=='movingai' and x.get('split')=='development'}
    cases=movingai_cases(repo,known,per_movingai_map,seed,denied,allowed_maps=allowed)
    cases+=slam_cases(repo,known,per_slam_map,seed,denied)
    if {c['map_id'] for c in cases} & denied:raise ValueError('Main maps overlap calibration/validation/candidate maps')
    if len({c['case_id'] for c in cases})!=len(cases):raise ValueError('Duplicate case IDs')
    code={p:sha(within(repo,p,exist=True)) for p in PINS}
    code[rel(repo,source/'split_manifest.json')]=sha(source/'split_manifest.json')
    code[rel(repo,policy_path)]=sha(policy_path)
    for c in cases:
        code[c['map_path']]=c['map_sha256']
        if c.get('scenario_source'):code[c['scenario_source']]=c['scenario_file_sha256']
    jobs=[]
    for e in experiments:
        for c in cases:
            # Only E4 sampling and E5 planner portfolio consume extra planner seeds.
            seeds=planner_seeds if e in ('E4','E5') else planner_seeds[:1]
            for s in seeds:
                for r in range(vlm_repeats):
                    ident={'experiment':e,'case_id':c['case_id'],'map_sha256':c['map_sha256'],
                           'scenario_sha256':c['scenario_sha256'],'model_alias':model if mode=='remote' else None,
                           'prompt_id':PROMPTS[e],'planner_seed':s if e in ('E4','E5') else None,
                           'vlm_repeat':r,'mode':mode}
                    calls=(max_limited_calls if e in ('E6','E7') else 1) if mode=='remote' else 0
                    jobs.append({'job_id':e.lower()+'_'+digest(ident)[:20],'identity':ident,
                                 'case':c,'logical_reservation':calls})
    if len({x['job_id'] for x in jobs})!=len(jobs):raise ValueError('Duplicate job IDs')
    doc={'schema':SCHEMA,'scope':'MAIN_NON_HOLDOUT_MOVINGAI_SLAM_SEEN_FAMILIES',
         'scientific_independent_test':False,'street_e9_included':False,
         'config':{'mode':mode,'model_alias':model if mode=='remote' else None,
                   'experiments':list(experiments),'seed':seed,'planner_seeds':list(planner_seeds),
                   'vlm_repeats':vlm_repeats,'range':sensor_range,'fov':sensor_fov,
                   'max_limited_calls':max_limited_calls,'per_movingai_map':per_movingai_map,
                   'per_slam_map':per_slam_map,'fixed_policy':rel(repo,policy_path)},
         'cases':cases,'jobs':jobs,'source_sha256':code,
         'science_note':'Maps already used for method development; new .scen rows are not independent MAP heldout tests. E9 Street remains sealed.'}
    doc['plan_sha256']=digest(doc)
    return doc


def check(repo,folder):
    repo=Path(repo).resolve();folder=within(repo,folder)
    p=load(folder/'plan.json')
    if p.get('schema')!=SCHEMA or p.get('plan_sha256')!=digest({k:v for k,v in p.items() if k!='plan_sha256'}):
        raise ValueError('Cohort plan was modified')
    for relpath,h in p['source_sha256'].items():
        if sha(within(repo,relpath,exist=True))!=h:raise ValueError('Source changed: '+relpath)
    return p


def status(repo,folder):
    folder=within(repo,folder);plan=check(repo,folder)
    cnt=Counter();problems=[];reserved=0
    for j in plan['jobs']:
        d=folder/'jobs'/j['job_id'];started=d/'STARTED.json';done=d/'COMPLETED.json';err=d/'ERROR.json'
        if started.exists():reserved+=j['logical_reservation']
        if done.exists():
            try:
                if not started.is_file() or err.is_file():raise ValueError('Invalid completion state')
                meta=load(done)
                if meta['job_id']!=j['job_id'] or meta['plan_sha256']!=plan['plan_sha256']:
                    raise ValueError('Completion identity mismatch')
                for name,h in meta['sha256'].items():
                    p=(d/name).resolve()
                    if not p.is_relative_to(d.resolve()) or sha(p)!=h:raise ValueError('Output changed')
                cnt['completed']+=1
            except Exception:cnt['corrupt']+=1;problems.append(j['job_id'])
        elif started.exists() or err.exists() or d.exists():cnt['uncertain_or_failed']+=1;problems.append(j['job_id'])
        else:cnt['pending']+=1
    return {'schema':SCHEMA,'jobs':len(plan['jobs']),'counts':dict(cnt),'problems':problems,
            'reserved_logical_calls':reserved,'plan_sha256':plan['plan_sha256'],
            'provider_cost_usd_guaranteed':False,'independent_test':False}


def run_batch(repo,folder,*,experiment=None,max_jobs=1,max_total_logical=0,allow_api=False,
              researcher_ack=False,timeout=1200,runner=None):
    repo=Path(repo).resolve();folder=within(repo,folder);plan=check(repo,folder)
    mode=plan['config']['mode']
    if experiment is not None and experiment not in plan['config']['experiments']:
        raise ValueError('Requested experiment absent from plan')
    if max_jobs<1 or max_total_logical<0 or timeout<1:raise ValueError('Invalid runtime limits')
    if mode=='remote':
        if not allow_api or not researcher_ack or max_total_logical<1:
            raise PermissionError('Explicit API, researcher budget approval and logical cap required')
        from src.vlm.api_client import ModelRegistry
        spec=ModelRegistry(repo/'configs/models.yaml').models[plan['config']['model_alias']]
        key=spec.get('api_key_env')
        if key and not os.getenv(key):raise PermissionError('API credential missing')
    elif allow_api:raise ValueError('Offline plan must not enable remote API')
    state=status(repo,folder)
    if state['problems']:raise RuntimeError('Uncertain/error job: manual reconciliation required; no auto retry')
    lock=folder/'RUNNING.lock'
    with lock.open('x') as f:f.write('Exclusive main cohort execution; check for live runner before removing.\n')
    completed=0;reserved=state['reserved_logical_calls']
    try:
        for j in plan['jobs']:
            if completed>=max_jobs:break
            if experiment is not None and j['identity']['experiment']!=experiment:continue
            d=folder/'jobs'/j['job_id']
            if (d/'COMPLETED.json').is_file():continue
            if reserved+j['logical_reservation']>max_total_logical:break
            d.mkdir(parents=True,exist_ok=False)
            write_new(d/'STARTED.json',{'job_id':j['job_id'],'plan_sha256':plan['plan_sha256'],
                       'logical_reservation':j['logical_reservation'],'billing_state':'unknown'})
            reserved+=j['logical_reservation']
            cmd=[sys.executable,'-B',str(repo/'tools/p5_main_cohort_job.py'),
                 '--repo',str(repo),'--plan-dir',str(folder),'--job-id',j['job_id'],
                 '--output-dir',str(d/'native')]
            try:
                if runner:
                    r=runner(cmd,repo,d)
                elif mode=='remote':
                    from tools.p5_guarded_python import launch
                    r=launch(repo,'tools/p5_main_cohort_job.py',cmd[3:],cap=j['logical_reservation'],
                              audit_dir='results/phase5/p5_main_cohort_http_audit_v1',timeout=timeout)
                else:
                    r=subprocess.run(cmd,cwd=repo,check=False,timeout=timeout)
                if r.returncode:raise RuntimeError('Native worker failed; HTTP billing could be uncertain')
                summary=load(d/'native'/'summary.json')
                if summary['job_id']!=j['job_id'] or summary['experiment']!=j['identity']['experiment']:
                    raise ValueError('Worker output identity mismatch')
                if summary.get('logical_calls',0)>j['logical_reservation']:
                    raise ValueError('Worker exceeded logical reservation')
                files={p.relative_to(d).as_posix():sha(p) for p in (d/'native').rglob('*') if p.is_file()}
                if not files or 'native/record.json' not in files:raise ValueError('Missing record')
                write_new(d/'COMPLETED.json',{'job_id':j['job_id'],'plan_sha256':plan['plan_sha256'],
                          'sha256':files,'success':summary.get('success'),
                          'actual_vlm_used':summary.get('actual_vlm_used')})
                completed+=1
            except Exception as exc:
                write_new(d/'ERROR.json',{'job_id':j['job_id'],'error_class':type(exc).__name__,
                           'automatic_retry_allowed':False,'billing_state':'unknown'})
                raise
    finally:lock.unlink(missing_ok=True)
    return {'executed_this_batch':completed,**status(repo,folder)}


def export_records(repo,folder):
    folder=within(repo,folder);p=check(repo,folder);rows=[]
    for j in p['jobs']:
        f=folder/'jobs'/j['job_id']/'native'/'record.json'
        if (folder/'jobs'/j['job_id']/'COMPLETED.json').is_file() and f.is_file():
            r=load(f);r['job_id']=j['job_id'];r['experiment']=j['identity']['experiment']
            rows.append(r)
    return rows


def export_tables(repo,folder):
    """Read-only native records -> detailed CSV + per-map summary for Notebook 06.

    Writing these derived exports never modifies job evidence or job states.
    Missing provider/token/USD fields stay empty rather than 0.
    """
    import csv
    folder=within(repo,folder);rows=export_records(repo,folder)
    fields=['job_id','experiment','split','dataset','map_family','map_id','case_id',
            'source_row_index','observation_mode','model_alias','prompt_id','planner',
            'planner_seed','vlm_repeat','status','success','actual_vlm_used','fallback_used',
            'path_length','travel_distance','replans','oracle_regret','logical_calls',
            'http_attempts','input_tokens','output_tokens','verified_usd_cost']
    dst=folder/'records_detailed.csv';tmp=folder/'records_detailed.csv.tmp'
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore')
        writer.writeheader();writer.writerows({k:r.get(k) for k in fields} for r in rows)
    os.replace(tmp,dst)
    groups={}
    for r in rows:
        key=(r['experiment'],r['dataset'],r['map_family'],r['map_id'],r['map_sha256'],
             r.get('model_alias'),r.get('prompt_id'),r.get('planner'))
        g=groups.setdefault(key,{'trials':0,'successes':0,'vlm_applied':0,'fallback_jobs':0,'missing_usd':0})
        g['trials']+=1;g['successes']+=r.get('success') is True
        g['vlm_applied']+=r.get('actual_vlm_used') is True
        g['fallback_jobs']+=r.get('fallback_used') is True
        g['missing_usd']+=r.get('verified_usd_cost') is None
    summary=[]
    for k,counts in sorted(groups.items(),key=lambda v:repr(v[0])):
        summary.append(dict(zip(('experiment','dataset','map_family','map_id',
                                 'map_sha256','model_alias','prompt_id','planner'),k),**counts))
    field2=['experiment','dataset','map_family','map_id','map_sha256','model_alias',
            'prompt_id','planner','trials','successes','vlm_applied','fallback_jobs','missing_usd']
    tmp2=folder/'records_by_map.csv.tmp';dst2=folder/'records_by_map.csv'
    with tmp2.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=field2);writer.writeheader();writer.writerows(summary)
    os.replace(tmp2,dst2)
    return {'detailed_csv':rel(repo,dst),'by_map_csv':rel(repo,dst2),
            'completed_records':len(rows),'map_groups':len(groups)}
