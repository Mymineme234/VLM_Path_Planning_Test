"""Multi-source factorial planner benchmark with append-only/resumable CSV."""
from __future__ import annotations

import copy
import csv
import hashlib
import json
import platform
from datetime import datetime, timezone
import math
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.datasets.schema import robot_from_config
from src.datasets.generators.dynamics import apply_dynamics
from src.evaluation.metrics import result_row
from src.evaluation.metric_schema import METRICS_VERSION
from src.evaluation.robustness import online_run
from src.evaluation.statistics import summarize, summarize_long
from src.planners import create_planner, PLANNERS
from src.planners.base import PlanResult
from src.scenarios.generator import generated_pool, movingai_pool, slam_pool, load_yaml

STOCHASTIC={'rrt','rrt_star','informed_rrt_star','prm','prm_star'}


def _seed(*parts):
    s='::'.join(map(str,parts)).encode('utf8')
    return int.from_bytes(hashlib.blake2b(s,digest_size=4).digest(),'little')


def _profile(base_robot:dict, spec:dict):
    cfg=copy.deepcopy(base_robot)
    f=cfg['robot']['footprint']; k=cfg['robot']['kinematics']
    for field in ('shape','radius','width','length'):
        if field in spec:
            f[field]=spec[field]
    for field in ('allow_forward','allow_reverse','max_forward_speed','max_reverse_speed','min_turning_radius'):
        if field in spec:
            k[field]=spec[field]
    return robot_from_config(cfg)


def _append_csv(path, row):
    existed=path.exists() and path.stat().st_size>0
    with path.open('a',newline='',encoding='utf8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(row))
        if not existed:
            writer.writeheader()
        writer.writerow(row)


def run_benchmark(root: str|Path, preset: str|None=None, *, max_runs: int|None=None,
                  progress_every: int=20):
    """Execute configured matrix. Re-running resumes via run_id in CSV.

    Return (raw_dataframe, summary_dataframe, output_directory).
    """
    root=Path(root).resolve()
    config=load_yaml(root/'configs'/'benchmark_v01.yaml')
    pcfg=load_yaml(root/'configs'/'planners.yaml')
    robot_cfg=load_yaml(root/'configs'/'robot.yaml')
    exp=config['experiments']; preset=preset or exp['selected_preset']
    if preset not in exp['presets']:
        raise ValueError(f'Unknown preset: {preset}')
    scale=exp['presets'][preset]
    limit=max_runs if max_runs is not None else int(scale.get('max_runs',0))
    seed=int(config['benchmark']['seed'])
    # Config hash isolates independent runs when settings/algorithms change.
    fingerprint=hashlib.sha256(json.dumps({'benchmark':config, 'planners':pcfg,
                    'robot':robot_cfg,'metrics_version':METRICS_VERSION},sort_keys=True,default=str).encode()).hexdigest()[:12]
    out=root/config['output']['directory']/preset/fingerprint
    out.mkdir(parents=True,exist_ok=True)
    manifest_path=out/'manifest.json'
    if not manifest_path.exists():
        hw={'python':platform.python_version(),'platform':platform.platform()}
        try:
            import torch
            hw.update(torch_version=torch.__version__,cuda_available=torch.cuda.is_available(),
                      cuda_device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        except ImportError:
            hw['torch_version']=None
        manifest_path.write_text(json.dumps({'created_at_utc':datetime.now(timezone.utc).isoformat(),
            'preset':preset,'config_sha256_prefix':fingerprint,
            'configs':{'benchmark_v01.yaml':config,'planners.yaml':pcfg,'robot.yaml':robot_cfg},
            'hardware':hw},ensure_ascii=False,indent=2,default=str),encoding='utf8')
    raw_file=out/'raw_runs.csv';summary_file=out/'summary.csv';errors_file=out/'data_warnings.txt'
    path_dir=out/'paths'
    if config['output'].get('save_paths',False): path_dir.mkdir(parents=True,exist_ok=True)
    if not config['output'].get('resume',True) and raw_file.exists():
        raw_file.unlink()
    already=set()
    if raw_file.exists():
        try:
            existing=pd.read_csv(raw_file)
            if 'metrics_version' not in existing or not existing.empty and not existing['metrics_version'].astype(str).eq(METRICS_VERSION).all():
                raise RuntimeError('Existing raw_runs.csv uses another metric schema: choose a new output directory')
            already=set(existing['run_id'].astype(str))
        except (ValueError, pd.errors.EmptyDataError):
            raise RuntimeError('Existing raw_runs.csv is invalid; keep backup before deleting it')
    count=0; new=0; warnings=[]
    profiles=exp['robot_profiles']
    enabled=[name for name in config['planners'] if pcfg['planners'].get(name,{}).get('enabled',False)]

    def register_data_warning(dataset, family, message):
        warnings.append(f'{dataset}/{family}: {message}')
        print('[DATA SKIP]',warnings[-1])

    def run_one(scenario,dataset,family,prof_name,mode,alg,rep):
        nonlocal count,new
        pl_seed=_seed(seed,scenario.scenario_id,prof_name,mode,alg,rep)
        unique=f'{dataset}|{family}|{scenario.scenario_id}|{prof_name}|{mode}|{alg}|{rep}'
        run_id=hashlib.sha1(unique.encode()).hexdigest()[:20]
        if run_id in already:
            return
        planner_params=dict(pcfg['planners'][alg])
        planner_params['metric_clearance_step']=float(config.get('evaluation',{}).get('clearance_sampling_step',.25))
        planner_params['metric_validity_step']=float(config.get('evaluation',{}).get('validation_sampling_step',.10))
        planner=create_planner(alg,planner_params,pcfg['collision']['sample_step'])
        start=time.perf_counter()
        try:
            if mode=='offline_static':
                result=planner.solve(scenario,seed=pl_seed)
            else:
                ocfg=exp['online']
                result=online_run(planner,scenario,seed=pl_seed,
                      dt=float(ocfg['dt']),max_steps=int(ocfg['max_steps']),
                      replan_interval=int(ocfg['replan_interval']),
                      max_replans=int(ocfg['max_replans']))
        except Exception as exc:
            result=PlanResult(alg,scenario.scenario_id,message=f'{type(exc).__name__}: {exc}')
            result.stats={'planning_time_s':time.perf_counter()-start,'task_success':0}
        row=result_row(result,run_id=run_id,dataset=dataset,family=family,
              scenario_id=scenario.scenario_id,robot_profile=prof_name,mode=mode,
              planner=alg,repeat=rep,seed=pl_seed,footprint_radius=scenario.robot.collision_radius(),
              path_units=scenario.environment.metadata.get('unit',
                         scenario.metadata.get('unit','map_unit')))
        # Path sidecars are content-addressed by run_id; CSV stays compact.
        if config['output'].get('save_paths',False) and result.path:
            payload={'run_id':run_id,'scenario_id':scenario.scenario_id,
                'dataset':dataset,'planner':alg,'success':bool(result.success),
                'path':result.path,'trajectory':[asdict(state) for state in result.trajectory],
                'metrics_version':METRICS_VERSION}
            (path_dir/f'{run_id}.json').write_text(json.dumps(payload,ensure_ascii=False),encoding='utf8')
        # Keep raw failures for fair success rate; never skip a planner failure.
        _append_csv(raw_file,row)
        already.add(run_id);count+=1;new+=1
        if progress_every and new%progress_every==0:
            print(f'[{preset}] {new} new / {count} considered | latest: {dataset}/{family}/{alg} success={result.success}')

    stop=False
    for prof_name,spec in profiles.items():
        robot=_profile(robot_cfg,spec)
        source_sets=[
            ('generated_v01',generated_pool(root,int(scale['generated_per_family']),seed,robot)),
            ('movingai',movingai_pool(root,int(scale['movingai_per_map']),seed,robot,
                    exp['movingai_maps'])),
            ('freiburg_slam',slam_pool(root,int(scale['slam_per_map']),seed,robot,
                    exp['slam_sequences'],use_cuda=bool(config['runtime']['cuda_preprocess']),
                    **exp['slam_processing'])),
        ]
        for dataset,pool in source_sets:
            for family,entry in pool:
                if isinstance(entry,dict):
                    register_data_warning(dataset,family,entry['error']);continue
                s=entry
                # For each geometry and robot profile, same data go to all planners.
                if spec.get('goal_yaw'):
                    s.start.yaw=0.0
                    s.goal.yaw=math.pi/2 if _seed(s.scenario_id)%2==0 else -math.pi/2
                for alg in enabled:
                    n=int(scale['stochastic_repeats']) if alg in STOCHASTIC else 1
                    for repeat in range(n):
                        run_one(s,dataset,family,prof_name,'offline_static',alg,repeat)
                        if limit and new>=limit:
                            stop=True;break
                    if stop:break
                if stop:break
            if stop:break
        if stop:break
    if not stop and exp['online']['enabled']:
        ocfg=exp['online']
        for prof_name in ocfg['profiles']:
            robot=_profile(robot_cfg,profiles[prof_name]);robot.max_forward_speed=max(robot.max_forward_speed,2.0)
            for family in ocfg['families']:
                cfg=load_yaml(root/'configs'/'generation'/f'{family}.yaml')
                from src.scenarios.generator import GENERATORS
                for i in range(int(scale['online_per_family'])):
                    try:
                        s=GENERATORS[family](cfg,seed=seed+379*i,
                                            scenario_id=f'{family}_online_{i}_{seed}',robot=copy.deepcopy(robot))
                    except Exception as exc:
                        register_data_warning('generated_dynamic',family,str(exc));continue
                    for mode in ocfg['modes']:
                        s1=copy.copy(s);s1.environment=copy.copy(s.environment)
                        s1.robot=copy.copy(robot)
                        s1.robot.perception_mode='limited' if 'limited' in mode or 'combined' in mode else 'full_map'
                        s1.environment.obstacles=list(s.environment.obstacles)
                        if mode in ('reactive_dynamic','reactive_combined'):
                            dyn={'dynamics':{'enabled':True,'count':ocfg['actor_count'],
                                'actor_radius':ocfg['actor_radius'],'seed_offset':10000,
                                'motion_types':{'linear':.5,'waypoint':.5},
                                'velocity':{'min':.4,'max':1.2}}}
                            s1.environment=apply_dynamics(s1.environment,dyn,seed+i,
                                protected_points=[s1.start.position,s1.goal.position])
                        for alg in ocfg['planners']:
                            if alg in enabled:
                                run_one(s1,'generated_v01',family,prof_name,mode,alg,0)
                                if limit and new>=limit:
                                    stop=True;break
                        if stop:break
                    if stop:break
                if stop:break
            if stop:break
    errors_file.write_text('\n'.join(warnings),encoding='utf8')
    if not raw_file.exists():
        raise RuntimeError('No planner runs were executed. Check dataset paths and preset.')
    raw=pd.read_csv(raw_file)
    summary=summarize(raw)
    summary.to_csv(summary_file,index=False)
    # Normalized detailed metrics table: one row per group x metric x scope.
    summary_long_file=out/'summary_metrics_long.csv'
    summarize_long(raw,summary).to_csv(summary_long_file,index=False)
    if summary['mixed_path_units'].any():
        print('[METRIC WARNING] A summary group contains mixed path_units; distance-based statistics may not be comparable.')
    print(f'FINISHED {preset}: {new} new, {len(raw)} total | {raw_file}')
    print(f'Summary: {summary_file}; detailed summary: {summary_long_file}; data warnings: {errors_file}')
    return raw,summary,out
