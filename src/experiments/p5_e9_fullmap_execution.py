"""Sealed E9 Street Full-map E2–E5: immutable plan and release-gated execution.

PREPARE/VERIFY only parse the frozen manifest, no solver/remote API and no holdout
outcomes. `run_one` requires a separate cross-E1–E9 global approval artifact,
which this tool deliberately cannot create. No silent promotion of development.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter

from src.experiments import p5_e9_main_execution as base

SCHEMA = 'p5_e9_fullmap_street_v1'
EXPS = ('E2','E3','E4','E5')
PROMPTS = {'E2':'ranking_v1','E3':'subgoal_v1','E4':'guided_sampling_v1',
           'E5':'planner_selection_direct_v1'}
CODE_PINS = tuple(dict.fromkeys(base.SOURCE_FILES + (
    'src/experiments/p5_e9_fullmap_execution.py','tools/p5_e9_fullmap.py',
    'src/experiments/fullmap_benchmark.py', 'src/experiments/e5_planner_selection.py',
    'src/integration/candidate_ranker.py','src/integration/subgoal_guidance.py',
    'src/integration/sampling_guidance.py','src/integration/planner_selector.py',
    'src/integration/prompts.py','src/integration/common.py',
    'src/datasets/adapters/movingai.py','src/datasets/schema.py',
    'src/experiments/main_benchmark_records.py',
    'configs/planners.yaml','configs/robot.yaml','configs/vlm_fullmap.yaml',
    'configs/integration_prompts.yaml','configs/e5_planner_prompts.yaml',
)))


def _validate_policy(repo, policy_path, cases, pool, task):
    import yaml
    from src.experiments.e5_planner_selection import preflight_fixed
    cfg = (yaml.safe_load((repo/'configs/planners.yaml').read_text(encoding='utf-8')) or {})['planners']
    for p in pool:
        if p not in cfg or cfg[p].get('enabled') is False:
            raise ValueError('E5 pool planner absent or disabled: '+p)
    policy = base.load(base.resolve(repo,policy_path,True))
    outcome = preflight_fixed(policy,list(pool),cfg,task,cases)
    if not outcome['is_independent_of_calibration']:
        raise ValueError('E9 street maps overlap E5 development calibration')
    return policy, outcome


def prepare(repo,draft_dir,*,model_alias='gemini_31_flash_lite',
            experiments=EXPS,planner_seed=42,vlm_repeats=1,
            fixed_policy='results/phase5/p5_e5_calibration_control_v1/fixed_best_dev.json',
            planner_pool=('astar','theta_star','prm'),task='shortest'):
    """Preview/plan only. NEVER run planners, read evaluation outcomes, or call API."""
    repo=Path(repo).resolve()
    if not experiments or len(set(experiments))!=len(experiments) or set(experiments)-set(EXPS):
        raise ValueError('Only distinct E2,E3,E4,E5 allowed')
    if type(planner_seed)!=int or planner_seed<0 or type(vlm_repeats)!=int or not 1<=vlm_repeats<=5:
        raise ValueError('Invalid seed/repeat range')
    from src.integration.planner_selector import validate_pool
    pool=validate_pool(list(planner_pool))
    if not pool or task not in ('shortest','safest','smoothest'):
        raise ValueError('Invalid fixed E5 planner pool or task')
    from src.vlm.api_client import ModelRegistry
    spec=ModelRegistry(repo/'configs/models.yaml').models.get(model_alias)
    if not isinstance(spec,dict) or not spec.get('enabled') or not spec.get('vision') or spec.get('provider')=='mock':
        raise ValueError('Remote vision model not enabled')
    from tools.p5_e9_street_bridge import verify_draft
    draft_dir=base.resolve(repo,draft_dir)
    if not verify_draft(repo,draft_dir)['pass']:
        raise ValueError('Street technical draft invalid')
    draft_path=draft_dir/'TECHNICAL_DRAFT.json'; draft=base.load(draft_path)
    manifest_path=base.resolve(repo,draft['source_manifest_path'],True)
    data=base.load(manifest_path)
    cases=data.get('cases',[])
    if (len(cases)!=24 or len({c['case_id'] for c in cases})!=24
            or data.get('map_family')!='street' or any(c.get('map_family')!='street' for c in cases)):
        raise ValueError('Invalid sealed Street case inventory')
    # Check hash & filenames, no parsing/solving on holdout.
    pins={}
    for path in CODE_PINS:
        p=base.resolve(repo,path,True);pins[base.relative(repo,p)]=base.sha(p)
    for path in (draft_path,manifest_path):
        pins[base.relative(repo,path)]=base.sha(path)
    for case in cases:
        for key,expect in (('map_path','map_sha256'),('scenario_source','scenario_file_sha256')):
            p=base.resolve(repo,case[key],True)
            if base.sha(p)!=case[expect]:raise ValueError('Holdout source hash mismatch: '+case[key])
            pins[base.relative(repo,p)]=case[expect]
    policy_check=None
    if 'E5' in experiments:
        policy,policy_check=_validate_policy(repo,fixed_policy,cases,pool,task)
        p=base.resolve(repo,fixed_policy,True)
        pins[base.relative(repo,p)]=base.sha(p)
    # Validate prompts are executable, not just design rows.
    from src.integration.prompts import IntegrationPrompts
    prompts=IntegrationPrompts(repo/'configs/integration_prompts.yaml')
    from src.integration.planner_selector import render_prompts
    for exp in experiments:
        if exp=='E5':
            render_prompts(repo/'configs/e5_planner_prompts.yaml',PROMPTS[exp],pool,task,
                {'start_xy':[0,0],'goal_xy':[1,1], 'width':4,'height':4,
                 'straight_line_distance':1,'distance_fraction':.1,'obstacle_density':.1,
                 'density_available':True})
        else:
            key={'E2':'candidate_ranking','E3':'subgoal_guidance','E4':'guided_sampling'}[exp]
            if PROMPTS[exp] not in prompts.prompts:
                raise ValueError('Prompt missing: '+PROMPTS[exp])
    jobs=[]
    for exp in experiments:
        for case in cases:
            for repeat in range(vlm_repeats):
                identity={'experiment':exp,'case_id':case['case_id'],
                          'map_sha256':case['map_sha256'],
                          'scenario_sha256':case['scenario_sha256'],
                          'planner_seed':planner_seed,'vlm_repeat':repeat,
                          'model_alias':model_alias,'model_definition_sha256':base.digest(spec),
                          'prompt_id':PROMPTS[exp], 'task':task,
                          'planner_pool':pool if exp=='E5' else None}
                jobs.append({'job_id':exp.lower()+'_'+base.digest(identity)[:20],
                             'identity':identity,'case':case,'logical_reservation':1})
    if len({j['job_id'] for j in jobs})!=len(jobs):raise ValueError('Duplicate scientific identity')
    core={'schema':SCHEMA,'scope':'E9_STREET_FULLMAP_SEALED_NOT_APPROVED',
          'approved':False,'independent_test_certified':False,'main_ready':False,
          'technical_draft':base.relative(repo,draft_path),
          'source_sha256':pins,
          'config':{'model_alias':model_alias,'experiments':list(experiments),
                    'planner_seed':planner_seed,'vlm_repeats':vlm_repeats,
                    'prompt_ids':{x:PROMPTS[x] for x in experiments},
                    'planner_pool':pool,'task':task,
                    'fixed_policy':base.relative(repo,base.resolve(repo,fixed_policy,True)) if 'E5' in experiments else None,
                    'max_logical_calls_per_job':1},
          'e5_calibration_independence':policy_check,
          'jobs':jobs,
          'release_gate':'GLOBAL_E1_E9_PROTOCOL_APPROVAL_NOT_IMPLEMENTED',
          'notes':['E9 held-out evaluation, do not execute or tune before global method freeze',
                   'All experiments use exact source-row geometry, never generated random cases',
                   'Map family is Street; 24 cases are nested in 6 independent map clusters',
                   'E1 PathEval independent test requires a different dataset/protocol',
                   'E5 uses frozen development fixed-best; no holdout recalibration',
                   'Provider retries and unverified USD costs remain blockers']}
    core['plan_sha256']=base.digest(core)
    return core


def check(repo,folder):
    repo=Path(repo).resolve();folder=base.resolve(repo,folder)
    plan=base.load(folder/'plan.json')
    if (plan.get('schema')!=SCHEMA or plan.get('approved') is not False
            or plan.get('independent_test_certified') is not False
            or plan.get('plan_sha256')!=base.digest({k:v for k,v in plan.items() if k!='plan_sha256'})):
        raise ValueError('Invalid / modified E9 Full-map plan')
    for rel,expected in plan['source_sha256'].items():
        if base.sha(base.resolve(repo,rel,True))!=expected:
            raise ValueError('Frozen source changed: '+rel)
    from tools.p5_e9_street_bridge import verify_draft
    if not verify_draft(repo,base.resolve(repo,plan['technical_draft']).parent)['pass']:
        raise ValueError('E9 technical draft invalid')
    return plan


def status(repo,folder):
    plan=check(repo,folder)
    return {'schema':SCHEMA,'jobs':len(plan['jobs']),
            'by_experiment':{e:sum(j['identity']['experiment']==e for j in plan['jobs']) for e in plan['config']['experiments']},
            'technical_pass':True,'sealed':True,'holdout_test_executed':False,
            'independent_test_certified':False,'main_ready':False,
            'execution_available':False,
            'blocker':'Global E1–E9 approved protocol not finalized; holdout evaluation deliberately disabled'}


def verify_source_row(repo,case):
    """Used only with SYNTHETIC fixture, or after global release. Never by prepare/status."""
    from src.experiments.main_benchmark_protocol import read_movingai_map,read_scenarios
    repo=Path(repo).resolve();mp=base.resolve(repo,case['map_path'],True)
    sc=base.resolve(repo,case['scenario_source'],True)
    grid,w,h=read_movingai_map(mp)
    records=read_scenarios(sc,map_width=w,map_height=h,map_name=mp.name,free_grid=grid)
    matches=[r for r in records if r['scenario_index']==case['source_row_index']]
    if len(matches)!=1:raise ValueError('Missing or duplicate fixed source row')
    r=matches[0]
    if (r['start_xy']!=case['start_xy'] or r['goal_xy']!=case['goal_xy']
            or abs(r['official_distance']-case['official_distance'])>1e-5):
        raise ValueError('Scenario source row changed')
    return r


def build_scenario(repo,case):
    """Exact source-row selection; NO generator/random scenario selection."""
    from src.datasets.adapters.movingai import MovingAIDataset
    from src.integration.common import point_robot
    repo=Path(repo).resolve()
    if base.sha(base.resolve(repo,case['map_path'],True))!=case['map_sha256']:
        raise ValueError('Map content changed')
    if base.sha(base.resolve(repo,case['scenario_source'],True))!=case['scenario_file_sha256']:
        raise ValueError('Scenario content changed')
    verify_source_row(repo,case)
    repo=Path(repo).resolve();mp=base.resolve(repo,case['map_path'],True)
    sc=base.resolve(repo,case['scenario_source'],True)
    if mp.parent!=sc.parent:raise ValueError('Map/scenario require same frozen asset directory')
    ds=MovingAIDataset(root=mp.parent,map_file=mp.name,scenario_file=sc.name,auto_download=False)
    if ds.map_path.resolve()!=mp or ds.scenario_path.resolve()!=sc:
        raise ValueError('Dataset resolved different asset source')
    # Source line index references physical .scen line, not a zero-based array index.
    lines=sc.read_text(encoding='utf-8-sig').splitlines()
    idx=case['source_row_index']-1
    if idx<1 or idx>=len(lines) or lines[0].strip().lower()[:7]!='version':
        raise ValueError('Invalid physical source row index')
    adapter_idx=sum(bool(line.strip()) for line in lines[1:idx])
    scenario=point_robot(ds.get(adapter_idx))
    if list(scenario.start.position)!=case['start_xy'] or list(scenario.goal.position)!=case['goal_xy']:
        raise ValueError('Adapter/source geometry mismatch')
    scenario.scenario_id=case['case_id']
    scenario.metadata={**(scenario.metadata or {}),'planning_ready':True,'p5_case_id':case['case_id'],
                      'map_family':'street','source_row_index':case['source_row_index']}
    scenario.environment.metadata={**scenario.environment.metadata,'planning_ready':True,
                                   'map_family':'street','unit':'grid_cell'}
    return scenario
