"""Execute real existing E2-E5 engines on synthetic Street-format data ONLY.

No holdout files, no credentials, no remote calls, no approval or E9 result generation.
Checks that the E2-E5 sealed case adapter can produce native records, not merely
prepare a job matrix. Future official dispatcher may reuse the same engines.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_fixture(root: Path) -> dict:
    """Only locally constructed fake map, never downloaded test assets."""
    root = Path(root)
    assets = root / 'synthetic_street'
    assets.mkdir(parents=True, exist_ok=False)
    map_path = assets / 'SyntheticStreet_NOT_HOLDOUT.map'
    scen_path = assets / 'SyntheticStreet_NOT_HOLDOUT.map.scen'
    lines=[]
    for y in range(40):
        row=['.']*40
        if 9<=y<=30:
            for x in range(14,26):row[x]='@'
        lines.append(''.join(row))
    map_path.write_text('type octile\nheight 40\nwidth 40\nmap\n'+'\n'.join(lines)+'\n', encoding='utf-8')
    scen_path.write_text('version 1\n0 SyntheticStreet_NOT_HOLDOUT.map 40 40 4 20 35 20 55\n',encoding='utf-8')
    from src.experiments import p5_e9_main_execution as base
    return {'case_id':'synthetic_street_execution_fixture', 'map_id':'SyntheticStreet_NOT_HOLDOUT',
            'dataset':'movingai','map_family':'street',
            'map_path':map_path.relative_to(root).as_posix(),
            'map_sha256':base.sha(map_path),'scenario_source':scen_path.relative_to(root).as_posix(),
            'scenario_file_sha256':base.sha(scen_path), 'source_row_index':2,
            'official_distance':55.0, 'start_xy':[4.5,20.5], 'goal_xy':[35.5,20.5],
            'scenario_sha256':base.digest(['synthetic',1]),'proposed_split':'synthetic_fixture'}


class ScriptedNoNetworkClient:
    """Static replies, never provider-backed; no actual-VLM claims."""
    def __init__(self,exp):
        self.experiment=exp
        self.requests=0
    def generate(self,request):
        from src.vlm.schemas import VLMResponse
        self.requests+=1
        msg={
            'E2':'{"selected_path":1,"explanation":"synthetic stub"}',
            'E3':'{"waypoints":[[0.25,0.6]]}',
            'E4':'{"region_center":[0.5,0.5],"region_radius":0.1}',
        }[self.experiment]
        return VLMResponse(msg,'synthetic_no_network','synthetic_stub',0.0,
                           input_tokens=1, output_tokens=1, attempts=1)


def native_phase2_config(repo:Path, exp:str, output_dir:Path, *, model_alias='gemini_31_flash_lite', seed=42):
    """Reusable method mapping for the future final dispatcher.

    E4 must use an RRT-family method, never inherit the E2/E3 default.
    Does not read any held-out map, invoke VLM, or run a solver.
    """
    if exp not in ('E2','E3','E4'):
        raise ValueError('Full-map strategy must be E2, E3, or E4')
    import yaml
    repo=Path(repo).resolve()
    cfg=yaml.safe_load((repo/'configs/vlm_fullmap.yaml').read_text(encoding='utf-8'))
    phase=cfg['phase2']
    phase.update({'strategy':{'E2':'candidate_ranking','E3':'subgoal_guidance','E4':'guided_sampling'}[exp],
        'seed':seed,'model_alias':model_alias,'max_api_calls':1,'max_scenarios':1,
        'output_dir':str(output_dir),'allow_model_fallback':False})
    if exp=='E2':
        phase.update({'task':'shortest','ranking_planners':['astar','theta_star','rrt','rrt_star','prm'],
                      'ranking_prompt_id':'ranking_v1'})
    elif exp=='E3':
        phase.update({'planner':'theta_star','task':'Reach the goal safely.',
                      'subgoal_prompt_id':'subgoal_v1'})
    else:
        phase.update({'planner':'rrt_star','task':'Find a collision-free path.',
                      'sampling_prompt_id':'guided_sampling_v1'})
    return cfg

def execute_fixture(repo:Path, fixture_root:Path,exp:str,case:dict) ->dict:
    """Run *native* strategy code with a sealed source-row-bound synthetic scenario."""
    if exp not in ('E2','E3','E4','E5'):
        raise ValueError('Only E2-E5 synthetic qualification supported')
    repo=Path(repo).resolve()
    fixture_root=Path(fixture_root).resolve()
    expected_map=fixture_root/'synthetic_street'/'SyntheticStreet_NOT_HOLDOUT.map'
    expected_scen=fixture_root/'synthetic_street'/'SyntheticStreet_NOT_HOLDOUT.map.scen'
    asset_map=(fixture_root/case['map_path']).resolve()
    asset_scen=(fixture_root/case['scenario_source']).resolve()
    if (case.get('map_id')!='SyntheticStreet_NOT_HOLDOUT'
        or asset_map!=expected_map or asset_scen!=expected_scen
        or not expected_map.is_file() or not expected_scen.is_file()
        or expected_map.is_symlink() or expected_scen.is_symlink()):
        raise PermissionError('Fixture-only engine; real E9 holdout execution forbidden')
    from src.experiments.p5_e9_fullmap_execution import build_scenario
    scenario=build_scenario(fixture_root,case)
    if scenario.scenario_id!=case['case_id']:
        raise ValueError('Source row scenario identity mismatch')
    import yaml
    from src.experiments import fullmap_benchmark as native
    from src.experiments import e5_planner_selection as e5
    if exp in ('E2','E3','E4'):
        cfg=native_phase2_config(repo,exp,fixture_root/'native_outputs'/exp)
        phase=cfg['phase2']
        phase.update({'save_vlm_inputs':False,'save_paths':False})
        # Fixture's compact geometry is not evidence of real E9 performance.
        cfg_file=fixture_root/f'{exp}_synthetic_only.yaml'
        cfg_file.write_text(yaml.safe_dump(cfg,sort_keys=False),encoding='utf-8')
        client=ScriptedNoNetworkClient(exp)
        info=native.run(repo,config_path=cfg_file,allow_api=True,max_api_calls=1,
                        scenario_override=[('movingai',case['map_id'],scenario)],client_override=client)
        records_file=Path(info['output_dir'])/'records.jsonl'
        records=[json.loads(x) for x in records_file.read_text(encoding='utf-8').splitlines() if x.strip()]
        if len(records)!=1:raise AssertionError(f'{exp}: expected exactly one native record')
        record=records[0]
        if record['scenario_id']!=case['case_id'] or record['strategy']!=phase['strategy']:
            raise AssertionError('Wrong scientific case or strategy')
        return {'experiment':exp,'native_engine':'fullmap_benchmark.run',
                'case_id':case['case_id'],'native_record_written':True,
                'native_status':record['status'],'success':bool(record['success']),
                'stub_generate_calls':client.requests,'actual_vlm_used':False,
                'provider_requests':0,'record_sha256':file_sha(records_file),
                'baseline_fallback':bool((record.get('stats') or {}).get('fallback_used')),
                'oracle_correct':(record.get('baseline') or {}).get('oracle_correct') if exp=='E2' else None}
    configs=yaml.safe_load((repo/'configs/planners.yaml').read_text(encoding='utf-8'))['planners']
    pool=['astar','theta_star','prm']
    p=e5.make_fixed_policy(task='shortest',pool=pool,configs=configs,
             case_ids=['synthetic_dev_calibration'],map_ids=['NOT_E9_OR_FIXTURE'],
             manifest_sha='synthetic',winner='astar',detail={})
    pre=e5.preflight_fixed(p,pool,configs,'shortest',[case])
    if not pre['is_independent_of_calibration']:
        raise AssertionError('Fixture E5 calibration independence failed')
    record=e5.run_case(scenario,case=case,pool=pool,configs=configs,seed=42,
             task='shortest',fixed_choice=p['fixed_planner'],mode='scripted',
             scripted_choice='theta_star',artifact_dir=fixture_root/'native_outputs'/'E5')
    required={'fixed_best_dev','rule_based','e5_hybrid'}
    if not required.issubset(record['arms']):
        raise AssertionError('E5 three comparison arms missing')
    out=fixture_root/'native_outputs'/'E5_record.json'
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(record,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
    return {'experiment':exp,'native_engine':'e5_planner_selection.run_case',
            'case_id':case['case_id'],'native_record_written':True,
            'native_status':'completed','success':bool(record['arms']['e5_hybrid']['success']),
            'stub_generate_calls':0,'actual_vlm_used':False,'provider_requests':0,
            'record_sha256':file_sha(out),
            'e5_arms':sorted(record['arms']),
            'e5_calibration_independent':True}


def fixture_smoke(repo:Path,*,experiments=('E2','E3','E4','E5')):
    if not experiments or any(exp not in ('E2','E3','E4','E5') for exp in experiments):
        raise ValueError('Invalid native fixture experiment selection')
    with tempfile.TemporaryDirectory(prefix='p5_native_street_fixture_') as temp:
        root=Path(temp)
        case=make_fixture(root)
        rows=[execute_fixture(repo,root,exp,case) for exp in experiments]
    return {'schema':'p5_fullmap_native_qualification_v1','scope':'SYNTHETIC_ONLY',
            'fixture_only':True,'uses_e9_holdout':False,'remote_http_requests':0,
            'jobs':{r['experiment']:r for r in rows},
            'all_native_records_written':all(r['native_record_written'] for r in rows),
            'pass':len(rows)==len(experiments) and all(r['native_record_written'] for r in rows),
            'scientific_main_ready':False}
