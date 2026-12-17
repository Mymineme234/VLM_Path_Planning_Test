"""E5 development pilot: paired pre-solve VLM planner selection/portfolio baselines.

No main-claim, no automatic HTTP. Uses P5.1 draft cases, immutable map hashes,
explicit dev calibration, full-map, point robot, same candidate configurations.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

from src.integration.planner_selector import (canonical_hash, public_features,
    rule_based_choice, select_planner, validate_pool, TASKS)

VERSION='p5_e5_selector_v1_0'


def sha_file(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def _json(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def relative(repo,p):
    repo=Path(repo).resolve();p=(repo/p).resolve()
    if not p.is_relative_to(repo):raise ValueError('Path must stay inside repository')
    return p


def read_manifest(repo, manifest_path, split, max_cases):
    """Validate EITHER P5.1 draft or the existing P4.2 MovingAI/SLAM dev manifest.

    P4 manifests are always development and never promoted to held-out test.
    """
    repo=Path(repo).resolve();p=relative(repo,manifest_path)
    data=_json(p)
    if data.get('schema')=='e6_paired_development_v1':
        # Reuse the existing P4 map hash, cell validity, connectivity verifier.
        from tools.p4_e6_paired_batch import read_manifest as check_p4
        checked=check_p4(repo,p)
        from src.experiments.main_benchmark_protocol import classify_map
        cases=[]
        for r in checked:
            mp=Path(r['map'])
            source=r['source']
            family='slam' if source=='slam' else classify_map(mp.name,'movingai')
            core={'case_id':r['scenario_id'], 'dataset':source,
                  'map_id':mp.stem,'map_family':family,'map_path':r['map'],
                  'map_sha256':r['map_sha256'],'start_xy':r['start'],
                  'goal_xy':r['goal'],'proposed_split':'development',
                  'case_source':'phase4_development','source_row_index':None,
                  'scenario_source':None,'planner_seed':int((data.get('generation') or {}).get('seed',42)),
                  'vlm_repeat':0}
            core['scenario_sha256']=canonical_hash({k:core[k] for k in (
                'map_sha256','start_xy','goal_xy','case_id')})
            cases.append(core)
    else:
        from src.experiments.main_benchmark_protocol import validate_protocol
        validation=validate_protocol(repo,data)
        if not validation['pass']:
            raise ValueError('P5.1 protocol validation failed: '+str(validation['issues'][:5]))
        if data.get('approval_status')=='APPROVED_LOCKED_MAIN':
            raise ValueError('This E5 P5.2 pilot does not execute approved main protocols')
        cases=[x for x in data['cases'] if x.get('dataset')=='movingai']
    if split not in ('development','candidate_holdout'):
        raise ValueError('Invalid split')
    cases=[c for c in cases if c.get('proposed_split')==split]
    if max_cases is not None:
        if max_cases<=0:raise ValueError('max-cases must be positive')
        cases=cases[:max_cases]
    if not cases:raise ValueError(f'No supported cases in split {split}')
    return data,cases,sha_file(p)


def build_scenario(repo,case):
    """Build exact P5.1 MovingAI row or P4 development map/pose (incl. SLAM)."""
    from src.datasets.adapters.movingai import MovingAIDataset
    from src.datasets.schema import Scenario, Pose, Robot, Environment, Bounds
    from src.integration.common import point_robot
    repo=Path(repo).resolve()
    mp=relative(repo,case['map_path'])
    if not mp.is_file() or sha_file(mp)!=case['map_sha256']:
        raise ValueError('Map SHA mismatch before solve')
    if case.get('case_source')=='phase4_development':
        # P4 manifest was already checked for valid free endpoints and connectivity.
        if case['dataset']=='slam':
            import numpy as np
            grid=np.load(mp,allow_pickle=False)
            if grid.ndim!=2 or grid.dtype!=np.dtype('bool'):
                raise ValueError('SLAM E5 requires preprocessed boolean planning grid')
            h,w=grid.shape
            environment=Environment(id=case['map_id'],dimension=2,
                bounds=Bounds([0.,0.],[float(w),float(h)]),obstacles=[],metadata={
                'source':'freiburg_slam','map_type':'occupancy_grid',
                'planning_grid_path':str(mp),'planning_ready':True,
                'unit':'downsampled_grid_cell','meters_per_unit':None})
            source='freiburg_slam'
        elif case['dataset']=='movingai':
            from src.experiments.main_benchmark_protocol import read_movingai_map
            grid,_,_=read_movingai_map(mp)
            if any('W' in row for row in grid):
                raise ValueError('MovingAI W cells have incompatible adapter/P5.1 occupancy policy')
            root=repo/'data/external/movingai'
            sc=root/'scen-random'/(mp.stem+'-random-1.scen')
            if not sc.is_file():raise FileNotFoundError('Missing MovingAI scenario source for map adapter: '+str(sc))
            ds=MovingAIDataset(root=root,map_file=mp.name,scenario_file=sc.name,auto_download=False)
            if ds.map_path.resolve()!=mp:raise ValueError('MovingAI source mismatch')
            environment=ds.environment
            source='movingai'
        else:raise ValueError('Unknown dataset type')
        s=Scenario(scenario_id=case['case_id'],environment=environment,
            start=Pose(list(case['start_xy'])),goal=Pose(list(case['goal_xy'])),
            robot=Robot(type='point'),source_type='external',source_dataset=source,
            metadata={'planning_ready':True,'case_source':'phase4_development'})
        return point_robot(s)
    if case['dataset']!='movingai':raise ValueError('P5.1 E5 draft currently supports MovingAI only')
    from src.experiments.main_benchmark_protocol import read_movingai_map
    grid,_,_=read_movingai_map(mp)
    if any('W' in row for row in grid):
        raise ValueError('MovingAI terrain W present: adapter/P5.1 blocked-cell policy differs; resolve before evaluation')
    sc=relative(repo,case['scenario_source'])
    dataset=MovingAIDataset(root=repo/'data/external/movingai',map_file=mp.name,
                            scenario_file=sc.name,auto_download=False)
    if dataset.map_path.resolve()!=mp or dataset.scenario_path.resolve()!=sc:
        raise ValueError('Dataset resolved a different source')
    xy=tuple(case['start_xy']);goal=tuple(case['goal_xy'])
    matching=[i for i,r in enumerate(dataset.records)
             if (r.start_x+.5,r.start_y+.5)==xy and (r.goal_x+.5,r.goal_y+.5)==goal]
    if len(matching)!=1:
        raise ValueError('Scenario source ambiguous or missing for '+case['case_id'])
    s=point_robot(dataset.get(matching[0]))
    s.scenario_id=case['case_id']
    s.metadata={**s.metadata,'planning_ready':True,
        'p5_case_id':case['case_id'],'source_row_index':case['source_row_index']}
    return s


def task_score(metrics,task):
    if not metrics:return None
    if task=='shortest':v=metrics.get('length');direction=-1
    elif task=='safest':v=(metrics.get('clearance') or {}).get('minimum');direction=1
    elif task=='smoothest':v=(metrics.get('turning') or {}).get('total_turn');direction=-1
    else:raise ValueError('Unknown task')
    if v is None or not math.isfinite(float(v)):return None
    return direction*float(v)


def solve_one(scenario,name,config,seed):
    """Use existing planner unchanged and existing independent verifier."""
    from src.planners import create_planner
    from src.integration.common import verify_and_measure
    t0=time.perf_counter()
    try:
        result=create_planner(name,config).solve(scenario,seed=seed)
        if result.success:
            path,metrics,_=verify_and_measure(scenario,result.path)
            return {'success':True,'path':path,'metrics':metrics,'stats':result.stats,
                    'message':result.message,'wall_time_s':time.perf_counter()-t0}
        return {'success':False,'path':[],'metrics':{},'stats':result.stats,
                'message':result.message,'wall_time_s':time.perf_counter()-t0}
    except Exception as exc:
        return {'success':False,'path':[],'metrics':{},'stats':{},
                'message':'solve_exception','error_class':type(exc).__name__,
                'wall_time_s':time.perf_counter()-t0}


def portfolio_solve(scenario,pool,configs,seed,solver=None):
    from src.integration.common import stable_seed
    solver = solver or solve_one
    out={}
    for p in pool:
        out[p]=solver(scenario,p,configs.get(p,{}),stable_seed(seed,scenario.scenario_id,p,'e5'))
        if 'success' not in out[p] or 'wall_time_s' not in out[p]:
            raise ValueError('Invalid planner solve record')
    return out


def oracle_choice(results,task,pool):
    scored=[]
    for name in pool:
        r=results[name]
        score=task_score(r.get('metrics') or {},task) if r.get('success') else None
        if score is not None:scored.append((score,name))
    return sorted(scored,key=lambda x:(-x[0],pool.index(x[1])))[0][1] if scored else None


def arm_summary(choice,results,oracle,task):
    r=results[choice]
    score=task_score(r.get('metrics') or {},task) if r.get('success') else None
    best=task_score(results[oracle]['metrics'],task) if oracle else None
    return {'planner':choice,'success':bool(r['success']),'path':r.get('path') or [],
            'metrics':r.get('metrics') or {},'stats':r.get('stats') or {},
            'message':r.get('message'),'planner_wall_time_s':r['wall_time_s'],
            'score':score,'oracle_regret':best-score if best is not None and score is not None else None,
            'oracle_correct':choice==oracle if oracle is not None else None}


def run_case(scenario, *,case,pool,configs,seed,task,fixed_choice,mode='off',
             client=None,alias=None,prompt_file=None,prompt_id='planner_selection_direct_v1',
             artifact_dir=None,scripted_choice=None,solver=None):
    """Decide first, then evaluate all 8 (or chosen subset) for retrospective oracle.

    Solver results NEVER enter select_planner: no evaluation-set oracle leakage.
    """
    pool=validate_pool(pool)
    if fixed_choice not in pool:raise ValueError('Fixed policy outside pool')
    started=time.perf_counter()
    decision=select_planner(scenario,pool=pool,task=task,mode=mode,client=client,alias=alias,
                            prompt_file=prompt_file,prompt_id=prompt_id,
                            artifact_dir=artifact_dir,scripted_choice=scripted_choice)
    decision_wall=time.perf_counter()-started
    results=portfolio_solve(scenario,pool,configs,seed,solver=solver)
    oracle=oracle_choice(results,task,pool)
    arms={'fixed_best_dev':arm_summary(fixed_choice,results,oracle,task),
          'rule_based':arm_summary(decision['rule_choice'],results,oracle,task),
          'e5_hybrid':arm_summary(decision['selected_planner'],results,oracle,task)}
    return {'schema':VERSION,'experiment':'E5','case_id':case['case_id'],'scenario_id':scenario.scenario_id,
            'dataset':case['dataset'],'map_id':case['map_id'],'map_family':case['map_family'],
            'map_sha256':case['map_sha256'],'scenario_sha256':case['scenario_sha256'],
            'split':case['proposed_split'],'start_xy':case['start_xy'],'goal_xy':case['goal_xy'],
            'task':task,'planner_seed':seed,'planner_pool':pool,'selection_decision':decision,
            'decision_wall_time_s':decision_wall,'oracle':oracle,
            'arms':arms,'portfolio_results':results,'portfolio_evaluation_wall_time_s':sum(r['wall_time_s'] for r in results.values()),
            'timing_scope':'decision_wall + selected_planner_wall approximates policy runtime; portfolio evaluation excluded',
            'unit':'grid_cell','scientific_status':'development_evidence_not_main'}


def choose_fixed_dev(rows,task,pool):
    """Select single portfolio member from DEV rows only (no evaluation leakage)."""
    if not rows:raise ValueError('Empty calibration')
    detail={}
    for name in pool:
        successful=[r[name] for r in rows if r[name]['success']]
        total_regret=0.
        for outcomes in rows:
            oracle=oracle_choice(outcomes,task,pool)
            if oracle is None:continue
            a=task_score(outcomes[name].get('metrics') or {},task) if outcomes[name]['success'] else None
            b=task_score(outcomes[oracle]['metrics'],task)
            total_regret+= max(0.,b-a) if a is not None else 1e6
        detail[name]={'success_count':len(successful),'cases':len(rows),
                      'sum_regret_penalizing_failures':total_regret,
                      'total_planner_wall_s':sum(float(r[name]['wall_time_s']) for r in rows)}
    winner=min(pool,key=lambda p:(-detail[p]['success_count'],
                                 detail[p]['sum_regret_penalizing_failures'],
                                 detail[p]['total_planner_wall_s'],pool.index(p)))
    return winner, detail


def preflight_fixed(policy,pool,configs,task,eval_cases):
    if policy.get('schema')!=VERSION or policy.get('task')!=task:
        raise ValueError('Fixed policy version/task mismatch')
    if policy.get('planner_pool')!=list(pool):
        raise ValueError('Fixed policy planner pool mismatch')
    if policy.get('planner_configs_sha256')!=canonical_hash({p:configs.get(p,{}) for p in pool}):
        raise ValueError('Planner configurations changed since calibration')
    if policy.get('fixed_planner') not in pool or policy.get('calibration_split')!='development':
        raise ValueError('Invalid or non-development fixed policy')
    if not policy.get('calibration_case_ids'):
        raise ValueError('Missing calibration provenance')
    overlap=set(policy.get('calibration_case_ids',[])).intersection(c['case_id'] for c in eval_cases)
    maps=set(policy.get('calibration_map_ids',[])).intersection(c.get('map_id') for c in eval_cases)
    return {'overlap_case_ids':sorted(overlap),'overlap_map_ids':sorted(maps),
            'is_independent_of_calibration':not bool(overlap or maps)}


def make_fixed_policy(*,task,pool,configs,case_ids,map_ids,manifest_sha,winner,detail):
    return {'schema':VERSION,'calibration_split':'development','task':task,
            'planner_pool':list(pool),'planner_configs_sha256':canonical_hash({p:configs.get(p,{}) for p in pool}),
            'fixed_planner':winner,'calibration_case_ids':list(case_ids),
            'calibration_map_ids':sorted(set(map_ids)), 'calibration_manifest_sha256':manifest_sha,
            'selection_criterion':'max success count, min summed per-case regret (failure penalty), min solver wall time',
            'details':detail,'scientific_status':'development_calibration_not_test'}


def _write(path,doc):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(doc,indent=2,ensure_ascii=False,default=str),encoding='utf-8')
    tmp.replace(path)


def output_report(records, *, mode,manifest_sha,fixed_policy,task):
    def mean_if(xs):return statistics.mean(xs) if xs else None
    rows=[]
    for record in records:
        for arm,arm_data in record['arms'].items():
            decision=record['selection_decision'];selected = arm=='e5_hybrid'
            rows.append({'case_id':record['case_id'],'dataset':record['dataset'],'map_id':record['map_id'],
              'map_family':record['map_family'],'split':record['split'],'task':task,
              'arm':arm,'planner':arm_data['planner'],'success':arm_data['success'],
              'length':arm_data['metrics'].get('length'),'clearance_min':(arm_data['metrics'].get('clearance') or {}).get('minimum'),
              'total_turn_rad':(arm_data['metrics'].get('turning') or {}).get('total_turn'),
              'oracle_regret':arm_data['oracle_regret'],'planner_wall_time_s':arm_data['planner_wall_time_s'],
              'decision_wall_time_s':record['decision_wall_time_s'] if selected else 0.,
              'used_actual_vlm':decision['used_actual_vlm'] if selected else False,
              'fallback_used':decision['fallback_used'] if selected else False,
              'response_status':decision['response_status'] if selected else None,
              'logical_calls':decision['logical_calls'] if selected else 0,
              'provider_responses':decision['provider_responses'] if selected else 0,
              'model_alias':decision.get('vlm',{}).get('model_alias') if selected else None,
              'prompt_id':decision.get('prompt_id') if selected else None,
              'prompt_sha256':decision.get('prompt_sha256') if selected else None})
    totals={a:{'n':sum(row['arm']==a for row in rows),
               'success':sum(row['arm']==a and row['success'] for row in rows),
               'mean_length_success_only':mean_if([float(row['length']) for row in rows if row['arm']==a and row['success'] and row['length'] is not None]),
               'mean_oracle_regret_success_only':mean_if([float(row['oracle_regret']) for row in rows if row['arm']==a and row['oracle_regret'] is not None])} for a in ('fixed_best_dev','rule_based','e5_hybrid')}
    counts={'logical_calls':sum(r['selection_decision']['logical_calls'] for r in records),
            'provider_responses':sum(r['selection_decision']['provider_responses'] for r in records),
            'accepted_real_vlm_decisions':sum(r['selection_decision']['used_actual_vlm'] for r in records),
            'fallback_decisions':sum(r['selection_decision']['fallback_used'] for r in records)}
    summary={'schema':VERSION,'experiment':'E5','mode':mode,'task':task,'cases':len(records),
      'manifest_sha256':manifest_sha,'fixed_policy_sha256':canonical_hash(fixed_policy),
      'arms':totals,'vlm_counts':counts,
      'gate':{'paired_complete':bool(records) and all(len(r['arms'])==3 for r in records),
              'has_accepted_real_vlm':counts['accepted_real_vlm_decisions']>0,
              'is_main_scientific_test':False},
      'cautions':['Development pilot only; calibrated fixed baseline cannot train on evaluation/test cases',
       'Oracle portfolio is post-decision diagnostic; its compute is excluded from policy runtime',
       'Successful response and accepted planner choice do not prove VLM outperforms baselines',
       'No transport-level monetary budget or resumable campaign ledger in P5.2']}
    return rows, summary


def save_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)


def save_report(path,summary):
    lines=['# E5 Planner Selection — development pilot','',
       f"- Cases: {summary['cases']}; task: {summary['task']}; mode: {summary['mode']}",
       f"- Real accepted VLM decisions: {summary['vlm_counts']['accepted_real_vlm_decisions']}",
       f"- Logical requests: {summary['vlm_counts']['logical_calls']}",'',
       '| Arm | Success / N | Mean successful length | Mean regret on successes |','|---|---:|---:|---:|']
    for name,detail in summary['arms'].items():
        lines.append(f"| {name} | {detail['success']}/{detail['n']} | {detail['mean_length_success_only']} | {detail['mean_oracle_regret_success_only']} |")
    lines+=['','## Interpretation','',*['- '+v for v in summary['cautions']],
        '- See each cases/*.json for full path/metrics/statistics and artifacts/* for actual VLM image/prompt/response.']
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
