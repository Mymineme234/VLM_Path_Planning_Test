"""Phase 2: reproducible FULL-MAP VLM+classical planner experiments.

Run from project root:
  python -m src.experiments.fullmap_benchmark --repo . --dry-run
  python -m src.experiments.fullmap_benchmark --repo . --allow-api --max-api-calls 1

Important: no remote call is ever made without explicit --allow-api.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Any
import yaml
from src.datasets.schema import robot_from_config
from src.integration.common import StrategyResult, point_robot, scalar_metrics, stable_seed, classify_vlm_failure
from src.integration.prompts import IntegrationPrompts
from src.integration.candidate_ranker import run_ranking
from src.integration.subgoal_guidance import run_subgoals
from src.integration.sampling_guidance import run_guided_sampling
from src.vlm.api_client import ModelRegistry
from src.evaluation.metric_schema import METRICS_VERSION


def stable_json(obj):
    return json.dumps(obj,ensure_ascii=False,sort_keys=True,default=str,separators=(',',':'))


def identifier(*parts):
    return hashlib.sha256(stable_json(parts).encode('utf8')).hexdigest()[:24]


def _read_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding='utf8')) or {}


def _parse_config(root, path):
    path=Path(path) if path is not None else root/'configs/vlm_fullmap.yaml'
    if not path.is_absolute(): path=(root/path).resolve()
    config=_read_yaml(path)['phase2']
    if config.get('allow_model_fallback'):
        raise ValueError('Automatic model fallback is prohibited in official benchmark')
    if config['strategy'] not in ('candidate_ranking','subgoal_guidance','guided_sampling'):
        raise ValueError('Unknown Phase 2 strategy')
    if config['strategy']=='candidate_ranking' and config.get('task') not in ('shortest','safest','smoothest'):
        raise ValueError('Ranking task must be shortest/safest/smoothest')
    return config, path


def iter_scenarios(root, cfg, robot):
    """Never fetch data silently; generator adapters already handle paths/coordinates."""
    sources=cfg.get('datasets',{})
    seed=int(cfg.get('seed',42))
    moving=sources.get('movingai',{})
    if moving.get('enabled'):
        from src.scenarios.generator import movingai_pool
        for name,scenario in movingai_pool(root,int(moving.get('scenarios_per_map',2)),seed,
              robot,list(moving.get('map_names',[])),download_missing=bool(moving.get('auto_download',False))):
            yield 'movingai',name,scenario
    slam=sources.get('freiburg_slam',{})
    if slam.get('enabled'):
        from src.scenarios.generator import slam_pool
        for name,scenario in slam_pool(root,int(slam.get('scenarios_per_map',1)),seed,robot,
               list(slam.get('sequences',[])),free_max=float(slam.get('free_max',.25)),
               downsample=int(slam.get('downsample',3)),
               min_goal_distance=float(slam.get('min_goal_distance',12)),
               max_goal_distance=float(slam.get('max_goal_distance',65)), use_cuda=False):
            yield 'freiburg_slam',name,scenario


def _flatten(result:dict) -> dict:
    m=scalar_metrics(result.get('metrics') or {})
    b=result.get('baseline') or {}
    vm=result.get('vlm') or {}
    st=result.get('stats') or {}
    row={k:result.get(k) for k in ('run_id','scenario_id','dataset','map_id','strategy','model_alias','model_id',
                                    'prompt_id','task','planner','seed','status','success','message','run_time_s')}
    row.update(m)
    row.update({'vlm_calls':vm.get('calls',0),'vlm_latency_s':vm.get('latency_s'),
        'input_tokens':vm.get('input_tokens'),'output_tokens':vm.get('output_tokens'),
        'http_attempts':vm.get('http_attempts'),'http_status':vm.get('http_status'),
        'vlm_accepted':st.get('vlm_contribution_accepted'), 'fallback_used':st.get('fallback_used'),
        'oracle_correct':b.get('oracle_correct'),'oracle_regret':b.get('oracle_regret'),
        'baseline_success':b.get('success'),'baseline_length':(b.get('metrics') or {}).get('length'),
        'heuristic_baseline_success':(b.get('heuristic_subgoal') or b.get('heuristic_sampling') or {}).get('success'),
        'heuristic_baseline_length':(b.get('heuristic_subgoal') or b.get('heuristic_sampling') or {}).get('length',
            ((b.get('heuristic_subgoal') or b.get('heuristic_sampling') or {}).get('metrics') or {}).get('length')), 
        'selected_path':result.get('selected')})
    return row


def _existing_records(path:Path):
    records={}
    if path.exists():
        for line in path.read_text(encoding='utf8').splitlines():
            if not line.strip(): continue
            try:
                rec=json.loads(line)
                if rec.get('run_id'): records[rec['run_id']]=rec
            except (ValueError,TypeError):
                continue
    return records


def _write_outputs(out, existing):
    out.mkdir(parents=True,exist_ok=True)
    rows=[_flatten(r) for r in existing.values()]
    if rows:
        columns=list(dict.fromkeys(k for row in rows for k in row))
        tmp=out/'results.tmp.csv'
        with tmp.open('w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,columns);writer.writeheader();writer.writerows(rows)
        tmp.replace(out/'results.csv')
    summary={
      'total_records':len(existing),'success':sum(r.get('success',False) for r in existing.values()),
      'vlm_accepted':sum(bool(r.get('stats',{}).get('vlm_contribution_accepted')) for r in existing.values()),
      'fallbacks':sum(bool(r.get('stats',{}).get('fallback_used')) for r in existing.values()),
      'oracle_correct':sum(r.get('baseline',{}).get('oracle_correct') is True for r in existing.values()),
      'api_failures':sum(r.get('status')=='api_error' for r in existing.values()),
    }
    (out/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False),encoding='utf8')
    return summary


def _classify_record_status(result) -> str:
    """Keep provider errors separate from E4 guidance/planner outcomes.

    `http_attempts` can be 1 on *successful* API calls. Do not infer an
    API failure from it if the request returned usable VLM output.
    """
    if result.success:
        return 'fallback' if result.stats.get('fallback_used') else 'success'
    if result.strategy == 'guided_sampling':
        if result.message == 'baseline_fallback:guided_planner_failed':
            # The VLM response was parsed and validated; the guided planner
            # could not produce an accepted path. This is NOT an API failure.
            return 'planner_exception' if result.vlm.get('error_class') else 'planner_failure'
        if result.message == 'baseline_fallback:invalid_or_failed_sampling_proposal':
            meta=result.vlm or {}
            if classify_vlm_failure(meta,result.message) == 'api_error':
                return 'api_error'
            # Includes syntactically wrong outputs and geometrically invalid
            # region centers; both are proposal failures, not provider faults.
            return 'invalid_proposal'
    return classify_vlm_failure(result.vlm,result.message)


def run(root:Path,*,config_path=None,allow_api=False,max_api_calls=None,dry_run=False,
        rerun_failures=False, scenario_override=None,client_override=None):
    root=Path(root).resolve()
    cfg, config_path = _parse_config(root,config_path)
    pcfg=_read_yaml(root/'configs/planners.yaml').get('planners',{})
    rcfg=_read_yaml(root/'configs/robot.yaml')
    robot=robot_from_config(rcfg)
    robot.type='point';robot.radius=0.;robot.width=0.;robot.length=0.
    robot.allow_reverse=False;robot.perception_mode='full_map'
    model_registry=ModelRegistry(root/'configs/models.yaml')
    alias=cfg['model_alias']
    spec=model_registry.models[alias]
    if not spec.get('enabled'):
        raise ValueError(f'Model {alias!r} is disabled in models.yaml')
    if not dry_run and not allow_api and spec['provider']!='mock':
        raise PermissionError('Remote API disabled. Specify --allow-api explicitly.')
    prompts=IntegrationPrompts(root/'configs/integration_prompts.yaml')
    if client_override is None and not dry_run:
        client=model_registry.create(alias)
    else: client=client_override
    out=Path(cfg.get('output_dir','results/vlm_benchmark/phase2_fullmap'))
    if not out.is_absolute(): out=root/out
    existing=_existing_records(out/'records.jsonl')
    api_budget=int(cfg.get('max_api_calls',3))
    if max_api_calls is not None: api_budget=min(api_budget,int(max_api_calls))
    if api_budget<0: raise ValueError('api budget must be >=0')
    max_scenarios=int(cfg.get('max_scenarios',3))
    if max_scenarios<0:raise ValueError('max_scenarios must be >=0')
    count=0;attempted=0;planned=[]
    pool=scenario_override if scenario_override is not None else iter_scenarios(root,cfg,robot)
    for dataset,map_name,s in pool:
        if count>=max_scenarios: break
        if isinstance(s,dict):
            planned.append({'dataset':dataset,'map_id':map_name,'error':s.get('error')})
            continue
        s=point_robot(s)
        if s.metadata.get('planning_ready') is False or s.environment.metadata.get('planning_ready') is False:
            planned.append({'scenario_id':s.scenario_id,'error':'planning_not_ready'});continue
        count+=1
        # Hash full experiment parameters, model ID, map source metadata (safe non-secret).
        mapmeta=s.environment.metadata
        scene_token=(s.scenario_id,s.start.position,s.goal.position,
           mapmeta.get('planning_grid_path'),mapmeta.get('map_file'))
        # Runtime budgets/output paths do not change scientific experiment identity.
        strategy_prompt={'candidate_ranking':cfg.get('ranking_prompt_id','ranking_v1'),
                         'subgoal_guidance':cfg.get('subgoal_prompt_id','subgoal_v1'),
                         'guided_sampling':cfg.get('sampling_prompt_id','guided_sampling_v1')}[cfg['strategy']]
        scientific_config={k:cfg.get(k) for k in ('version','seed','model_alias','strategy',
             'task','planner','ranking_planners','min_candidate_diversity',
             'bias_probability','image_size','compare_heuristic_baselines')}
        run_id=identifier(scene_token,scientific_config,pcfg,rcfg,
                          (spec.get('provider'),spec.get('base_url'),spec.get('model_id'),spec.get('model_revision')),
                          strategy_prompt,prompts.prompts.get(strategy_prompt))
        if run_id in existing and (not rerun_failures or existing[run_id].get('success')):
            planned.append({'scenario_id':s.scenario_id,'skip':'already_recorded'});continue
        if dry_run:
            planned.append({'scenario_id':s.scenario_id,'dataset':dataset,'map_id':map_name,
               'strategy':cfg['strategy'],'run_id':run_id});continue
        if attempted>=api_budget:
            planned.append({'scenario_id':s.scenario_id,'skip':'api_budget_exhausted'});continue
        t0=time.perf_counter();strategy=cfg['strategy']
        image_artifact_path = (out/'artifacts'/run_id/'vlm_input.png') if cfg.get('save_vlm_inputs',True) else None
        try:
            if strategy=='candidate_ranking':
                result=run_ranking(s,vlm=client,alias=alias,prompts=prompts,
                    planner_configs=pcfg,planners=cfg.get('ranking_planners',[]),
                    task=cfg.get('task','shortest'),seed=int(cfg.get('seed',42)),
                    min_diversity=float(cfg.get('min_candidate_diversity',.25)),
                    image_size=int(cfg.get('image_size',768)),prompt_id=strategy_prompt,
                    image_artifact_path=image_artifact_path)
            elif strategy=='subgoal_guidance':
                result=run_subgoals(s,vlm=client,alias=alias,prompts=prompts,
                    planner_configs=pcfg,planner=cfg.get('planner','theta_star'),
                    task=cfg.get('task','Reach the goal safely.'),seed=int(cfg.get('seed',42)),
                    image_size=int(cfg.get('image_size',768)),prompt_id=strategy_prompt,
                    image_artifact_path=image_artifact_path,
                    compare_heuristic_baseline=bool(cfg.get('compare_heuristic_baselines',True)))
            else:
                result=run_guided_sampling(s,vlm=client,alias=alias,prompts=prompts,
                    planner_configs=pcfg,planner=cfg.get('planner','rrt_star'),
                    task=cfg.get('task','Find a collision-free path.'),seed=int(cfg.get('seed',42)),
                    bias_probability=float(cfg.get('bias_probability',.35)),
                    image_size=int(cfg.get('image_size',768)),prompt_id=strategy_prompt,
                    image_artifact_path=image_artifact_path,
                    compare_heuristic_baseline=bool(cfg.get('compare_heuristic_baselines',True)))
        except Exception as exc:
            from src.integration.common import exception_meta
            result=StrategyResult(strategy,False,vlm=exception_meta(exc),message='integration_exception')
        # Count logical VLM attempts, including server errors, not only successful responses.
        used=1 if result.vlm.get('calls',0) or (result.vlm.get('http_attempts') or 0)>0 else 0
        attempted+=used
        status=_classify_record_status(result)
        outcome_cause=classify_vlm_failure(result.vlm,result.message) if result.vlm.get('failure_stage') else None
        record={**result.to_dict(),'outcome_cause':outcome_cause,'run_id':run_id,'scenario_id':s.scenario_id,
            'dataset':dataset,'map_id':map_name,'model_alias':alias,
            'model_id':spec.get('model_id'),'prompt_id':{
               'candidate_ranking':cfg.get('ranking_prompt_id','ranking_v1'),
               'subgoal_guidance':cfg.get('subgoal_prompt_id','subgoal_v1'),
               'guided_sampling':cfg.get('sampling_prompt_id','guided_sampling_v1')}[strategy],
            'task':cfg.get('task'),'planner':cfg.get('planner') if strategy!='candidate_ranking' else 'portfolio',
            'seed':int(cfg.get('seed',42)),'status':status,
            'run_time_s':time.perf_counter()-t0,
            'units':s.environment.metadata.get('unit','map_unit'),
            'metrics_version':METRICS_VERSION, 'metrics_patch':'2.1',
            'observation_mode':'full_map', 'robot_profile':'point',
            'vlm_image_file':str(image_artifact_path.relative_to(out)) if image_artifact_path and image_artifact_path.exists() else None,
            'experiment_config_sha256':hashlib.sha256(config_path.read_bytes()).hexdigest(),
            'prompt_template_sha256':hashlib.sha256(stable_json(prompts.prompts[strategy_prompt]).encode('utf8')).hexdigest(),
            'planner_configs_sha256':hashlib.sha256(stable_json(pcfg).encode('utf8')).hexdigest(),
            'map_provenance':{k:mapmeta.get(k) for k in ('source','map_file','sequence','unit',
                          'planning_grid_path','occupancy_assumption','downsample') if k in mapmeta}}
        if not cfg.get('save_paths',True):
            record['path']=[]
            if record.get('baseline',{}).get('shown_paths'):
                record['baseline']['shown_paths']=[]
        out.mkdir(parents=True,exist_ok=True)
        if image_artifact_path is not None and result.vlm.get('response_text') is not None:
            image_artifact_path.parent.mkdir(parents=True,exist_ok=True)
            (image_artifact_path.parent/'vlm_response.txt').write_text(
                str(result.vlm['response_text']),encoding='utf8')
        # Resume is append-friendly, no need to rerun earlier API requests.
        with (out/'records.jsonl').open('a',encoding='utf8') as file:
            file.write(stable_json(record)+'\n')
        existing[run_id]=record
        planned.append({'scenario_id':s.scenario_id,'status':status,'success':record['success'],
                        'vlm_calls':used,'run_id':run_id})
    if dry_run:
        return {'dry_run':True,'planned':planned,'scenario_count':count,'api_requests':0}
    summary=_write_outputs(out,existing)
    return {'dry_run':False,'planned':planned,'api_requests':attempted,'output_dir':str(out),
            'summary':summary}


def main(argv=None):
    p=argparse.ArgumentParser(description='Phase 2 full-map VLM planning benchmark')
    p.add_argument('--repo',default='.')
    p.add_argument('--config',default=None)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--allow-api',action='store_true')
    p.add_argument('--max-api-calls',type=int,default=None)
    p.add_argument('--rerun-failures',action='store_true')
    args=p.parse_args(argv)
    info=run(Path(args.repo),config_path=args.config,allow_api=args.allow_api,
             max_api_calls=args.max_api_calls,dry_run=args.dry_run,
             rerun_failures=args.rerun_failures)
    print(json.dumps(info,indent=2,ensure_ascii=False))

if __name__=='__main__': main()
