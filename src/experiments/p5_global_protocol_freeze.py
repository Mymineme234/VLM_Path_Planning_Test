"""Global E1-E9 technical freeze: *not* scientific approval, no holdout execution.

Attaches existing completed development evidence and independently previewed E9
matrices, pins native code/config, records missing evidence. It NEVER issues a
release token and can never silently set official main_ready=True.
"""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from src.experiments import p5_e9_main_execution as base

SCHEMA='p5_global_protocol_technical_draft_v1'
PIN_FILES=(
  'src/experiments/p5_global_protocol_freeze.py',
  'tools/p5_global_protocol.py',
  'src/experiments/p5_fullmap_official_dispatch.py',
  'tools/p5_fullmap_official_job.py','tools/p5_fullmap_official.py',
  'src/experiments/p5_e9_fullmap_execution.py',
  'src/experiments/p5_e9_main_execution.py',
  'src/experiments/p5_fullmap_native_qualification.py',
  'src/experiments/p5_unified_control.py','src/experiments/fullmap_benchmark.py',
  'src/experiments/e5_planner_selection.py',
  'src/integration/candidate_ranker.py',
  'src/integration/subgoal_guidance.py','src/integration/sampling_guidance.py',
  'src/integration/planner_selector.py',
  'src/vlm/api_client.py','src/vlm/backends/http_api.py',
  'configs/vlm_fullmap.yaml','configs/planners.yaml',
  'configs/models.yaml','configs/robot.yaml',
  'configs/integration_prompts.yaml','configs/e5_planner_prompts.yaml'
)


def build(repo,unified_dir,draft_dir,*,fixed_policy,
          model_alias='gemini_31_flash_lite',planner_seed=42,vlm_repeats=1,
          sensor_range=4.0,fov=120.0):
    from src.experiments import p5_unified_control as u
    from src.experiments import p5_e9_fullmap_execution as fm
    from src.experiments import p5_e9_main_execution as lf
    repo=Path(repo).resolve();unified=base.resolve(repo,unified_dir)
    ctl=u.check(repo,unified)
    evidence=u.report_data(repo,unified)
    if evidence['missing_experiments']:
        raise ValueError('E1-E7 development evidence incomplete: '+','.join(evidence['missing_experiments']))
    if not evidence['native_plan_status']['all_native_jobs_completed']:
        raise ValueError('Cannot freeze global draft over unfinished development plans')
    if evidence['native_plan_status']['issues']:
        raise ValueError('Development status contains uncertain jobs')
    if not ctl['e9_sealed_draft']:
        raise ValueError('E9 technical draft must be attached to unified control')
    draft=base.resolve(repo,draft_dir)
    if base.relative(repo,draft)!=ctl['e9_sealed_draft']['path']:
        raise ValueError('Global E9 draft differs from unified control')
    full=fm.prepare(repo,draft,model_alias=model_alias,
         planner_seed=planner_seed,vlm_repeats=vlm_repeats,fixed_policy=fixed_policy)
    limited=lf.prepare(repo,draft,mode='remote',model_alias=model_alias,
         sensor_range=sensor_range,fov=fov,vlm_repeats=vlm_repeats)
    if len(full['jobs'])!=96*vlm_repeats or len(limited['jobs'])!=48*vlm_repeats:
        raise ValueError('E9 expected 96 Full-map plus 48 Limited-FOV trials per repeat')
    def unique_inventory(jobs):
        seen={}
        for job in jobs:
            case=job['case'];key=case['case_id']
            fingerprint=(case['scenario_sha256'],case['map_sha256'])
            if key in seen and seen[key]!=fingerprint:
                raise ValueError('Same E9 case has inconsistent frozen source across repeats')
            seen[key]=fingerprint
        return seen
    full_cases=unique_inventory(full['jobs'])
    limited_cases=unique_inventory(limited['jobs'])
    if full_cases!=limited_cases or len(full_cases)!=24:
        raise ValueError('E9 full and limited use different holdout inventory')
    map_clusters={j['case']['map_sha256'] for j in full['jobs']}
    if len(map_clusters)!=6:raise ValueError('E9 does not contain exactly six map clusters')
    if not full['e5_calibration_independence']['is_independent_of_calibration']:
        raise ValueError('E5 fixed policy calibration leakage')
    # Snapshot pins cover newly integrated dispatcher, which the older sealed
    # E9 plan cannot pin retroactively. No file mutations in prepare().
    pins={rel:base.sha(base.resolve(repo,rel,True)) for rel in PIN_FILES}
    pins[base.relative(repo,unified/'CONTROL.json')]=base.sha(unified/'CONTROL.json')
    pins[base.relative(repo,draft/'TECHNICAL_DRAFT.json')]=base.sha(draft/'TECHNICAL_DRAFT.json')
    pins[base.relative(repo,base.resolve(repo,fixed_policy,True))]=base.sha(base.resolve(repo,fixed_policy,True))
    # The E1 independent PathEval test snapshot is NOT the existing train_0
    # development qualification. We refuse to silently promote it.
    blockers=['E1 independent PathEval test manifest and test protocol not frozen',
              'E8 E5-E7 prompt/model ablations not yet evidenced in the attached development plans',
              'E9 researcher independence and method-freeze approval absent',
              'Native E9 Full-map release not issued; never treat this draft as permission to evaluate',
              'Provider hard USD ceiling and retry policy not established']
    byexp=evidence['by_experiment']
    missing_usage={e:{'missing_http_attempts':x.get('missing_attempts'),
                      'missing_token_usage':x.get('missing_tokens')} for e,x in byexp.items()
                   if x.get('missing_attempts') or x.get('missing_tokens')}
    if missing_usage:
        blockers.append('Existing E5-E7 historical HTTP/token records have missing fields; do not impute zero')
    core={'schema':SCHEMA,'scope':'GLOBAL_METHOD_FREEZE_CANDIDATE_NO_RELEASE',
          'scientific_independence_certified':False,'official_main_ready':False,
          'holdout_evaluated':False,'provider_calls':0,
          'reference_paths':{'unified_dev_control':base.relative(repo,unified),
             'e9_technical_draft':base.relative(repo,draft),
             'fixed_policy':base.relative(repo,base.resolve(repo,fixed_policy,True))},
          'frozen_source_sha256':pins,
          'evidence':{'development_control_sha256':ctl['control_sha256'],
             'completed_jobs':evidence['jobs_completed'],
             'unique_scientific_records':evidence['scientific_unique_records'],
             'experiment_coverage':sorted(byexp),
             'matched_e8_prompt_pairs':len(evidence['e8_executed_prompt_pairs']),
             'historical_missing_accounting':missing_usage},
          'e9_plan_previews':{'fullmap_plan_sha256':full['plan_sha256'],
             'limited_fov_plan_sha256':limited['plan_sha256'],
             'fullmap_jobs':len(full['jobs']),'limited_fov_jobs':len(limited['jobs']),
             'unique_scenarios':24,'unique_map_clusters':6,
             'experiments_fullmap':['E2','E3','E4','E5'],
             'experiments_limited_fov':['E6','E7']},
          'method_settings':{'model_alias':model_alias,'planner_seed':planner_seed,
                            'vlm_repeats':vlm_repeats,'sensor_range':sensor_range,'fov':fov},
          'scientific_blockers':blockers,
          'reporting_requirements':['Cluster-level uncertainty by map, not episode',
                                    'Preserve E2 attribution correction without rewriting old artifact',
                                    'E4 fallback success must never count as guided success',
                                    'Provider tokens/http/USD cost must remain null when unknown'],
          'release_prohibited':True}
    core['protocol_sha256']=base.digest(core)
    return core


def verify(repo,folder):
    repo=Path(repo).resolve();folder=base.resolve(repo,folder)
    p=base.load(folder/'GLOBAL_PROTOCOL_DRAFT.json')
    if (p.get('schema')!=SCHEMA or p.get('official_main_ready') is not False or
        p.get('release_prohibited') is not True or
        p.get('protocol_sha256')!=base.digest({k:v for k,v in p.items() if k!='protocol_sha256'})):
        raise ValueError('Global protocol draft malformed or modified')
    for rel,expected in p['frozen_source_sha256'].items():
        if base.sha(base.resolve(repo,rel,True))!=expected:
            raise ValueError('Frozen code/config/evidence changed: '+rel)
    # Importantly, verify live E9 draft, not just a fixed field in protocol.
    from tools.p5_e9_street_bridge import verify_draft
    if not verify_draft(repo,base.resolve(repo,p['reference_paths']['e9_technical_draft']))['pass']:
        raise ValueError('Holdout technical draft no longer passes verification')
    return {'schema':SCHEMA,'technical_pass':True,'protocol_sha256':p['protocol_sha256'],
            'e9_preview_total':p['e9_plan_previews']['fullmap_jobs']+p['e9_plan_previews']['limited_fov_jobs'],
            'independent_test_certified':False,'official_main_ready':False,
            'holdout_test_executed':False,'scientific_blockers':p['scientific_blockers']}
