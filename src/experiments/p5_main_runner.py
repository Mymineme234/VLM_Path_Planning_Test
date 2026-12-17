"""Phase 5 P5.4 bounded, resumable, evidence-first E5/E6/E7 orchestration.

Reuses existing P5.2 and P4 single-case runners; NEVER reimplements planners.
P5.3 manifests are candidate-only. E1-E4/E8/E9 intentionally not labeled executed.
No API is called by import, prepare, verify or report. Never resume a started job
without an authenticated result: an interrupted remote request may have been billed.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, timezone

SCHEMA='p5_main_runner_v1_0'
ALLOWED_EXPERIMENTS=('E5','E6','E7')
ID_RE=re.compile(r'^[A-Za-z0-9_-]{1,90}$')
SOURCE_FILES=('src/experiments/p5_main_runner.py',
 'src/experiments/p5_split_ablation.py',
 'src/experiments/main_benchmark_records.py',
 'src/experiments/main_benchmark_protocol.py',
 'src/experiments/e5_planner_selection.py',
 'src/integration/planner_selector.py',
 'src/integration/frontier_guidance.py',
 'src/integration/feedback_repair.py',
 'tools/p4_e6_frontier_pilot.py',
 'tools/p4_e7_feedback_pilot.py',
 'tools/p5_e5_planner_selection.py',
 'tools/p4_e6_paired_batch.py',
 'tools/p4_e6_make_manifest.py',
 'tools/p3_observation_smoke.py',
 'tools/p3_belief_smoke.py',
 'configs/planners.yaml',
 'configs/models.yaml',
 'configs/e5_planner_prompts.yaml',
 'configs/integration_prompts.yaml',
 'configs/prompts.yaml')


def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open('rb') as fp:
        for chunk in iter(lambda:fp.read(1048576),b''):h.update(chunk)
    return h.hexdigest()


def digest(obj)->str:
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def write_new(path:Path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode()
    with path.open('xb') as fp:
        fp.write(data);fp.flush();os.fsync(fp.fileno())


def safe(repo:Path,thing,*,must_exist=False)->Path:
    repo=repo.resolve();p=Path(thing)
    result=(p if p.is_absolute() else repo/p).resolve()
    if result!=repo and repo not in result.parents:
        raise ValueError('Path escapes repository')
    if must_exist and not result.is_file():raise FileNotFoundError(result)
    return result


def rel(repo:Path,p:Path)->str:return p.resolve().relative_to(repo.resolve()).as_posix()


def source_pins(repo:Path)->dict:
    # Missing optional legacy code is marked missing; never claims full implementation.
    return {name:(sha(repo/name) if (repo/name).is_file() else None) for name in SOURCE_FILES}


def chosen_cases(repo,design_dir,split,case_limit):
    from src.experiments.p5_split_ablation import verify_output
    design=safe(repo,design_dir)
    check=verify_output(repo,Path(rel(repo,design)))
    if not check['pass']:raise ValueError('P5.3 integrity failed: '+str(check['issues'][:4]))
    manifest=read(design/'split_manifest.json')
    if manifest.get('independent_test_certified') is not False:
        raise ValueError('Unexpected scientific protocol: review new split schema')
    cases=[c for c in manifest['cases'] if c.get('split')==split]
    if case_limit is not None:cases=cases[:case_limit]
    if not cases:raise ValueError('No selected cases')
    return check,cases


def make_plan(repo:Path,design_dir,*,split='development',experiments=('E5','E6','E7'),
              cases_per_experiment=2,mode='off',model_alias='gemini_31_flash_lite',
              fixed_policy=None,planner_pool='astar,theta_star,prm',task='shortest',
              prompt_id='planner_selection_direct_v1',planner_seeds=(42,),vlm_repeats=1,
              sensor_range=4.,sensor_fov=120.,max_calls_per_job=1):
    repo=repo.resolve()
    if mode not in ('off','remote'):raise ValueError('Supported modes: off/remote')
    if split not in ('development','validation','candidate_test'):raise ValueError('Invalid split')
    if split=='candidate_test':raise ValueError('Uncertified candidate_test must remain sealed until independent test approval')
    if not experiments or set(experiments)-set(ALLOWED_EXPERIMENTS):
        raise ValueError('Only tested E5/E6/E7 adapters supported; E1-E4 and E8/E9 not yet integrated')
    if cases_per_experiment<1 or vlm_repeats<1 or not planner_seeds or max_calls_per_job!=1:
        raise ValueError('Positive cases, seeds, repeats and one logical call/job required')
    if sensor_range<=0 or sensor_fov<=0 or sensor_fov>360:raise ValueError('Invalid sensor')
    if not all(isinstance(s,int) and s>=0 for s in planner_seeds):raise ValueError('Bad planner seeds')
    # The Phase 4 single-case interface has no repeat/seed injection. Identical
    # repeated sensor jobs are not independent planner random-seed trials.
    if any(x in experiments for x in ('E6','E7')) and len(planner_seeds)>1:
        raise ValueError('E6/E7 P4 core does not consume planner seeds; refuse fake repetitions')
    if 'E5' in experiments and not fixed_policy:raise ValueError('E5 requires DEV-calibrated fixed-best policy')
    if 'E5' in experiments:
        fix=safe(repo,fixed_policy,must_exist=True)
        p=read(fix)
        if p.get('calibration_split')!='development':raise ValueError('Invalid E5 fixed policy')
        if split!='development' and any(p.get('calibration_map_ids',[])):
            # E5 preflight enforces overlapping maps on candidate split; check further below.
            pass
    if mode=='remote':
        from src.vlm.api_client import ModelRegistry
        model=ModelRegistry(repo/'configs/models.yaml').models.get(model_alias)
        if not isinstance(model,dict) or not model.get('enabled') or not model.get('vision') or model.get('provider')=='mock':
            raise ValueError('Remote alias not enabled/vision-capable')
    if mode=='remote' and 'E5' in experiments:
        from src.integration.planner_selector import render_prompts
        import yaml
        allowed=(yaml.safe_load((repo/'configs/planners.yaml').read_text(encoding='utf-8')) or {}).get('planners',{})
        names=[p.strip() for p in planner_pool.split(',') if p.strip()]
        if not names or any(p not in allowed or allowed[p].get('enabled') is False for p in names):
            raise ValueError('Invalid or disabled planner pool')
        render_prompts(repo/'configs/e5_planner_prompts.yaml',prompt_id,names,task,{
            'start_xy':[0,0],'goal_xy':[1,1],'width':1,'height':1,
            'straight_line_distance':1,'distance_fraction':.7,
            'obstacle_density':.1,'density_available':True})
    check,cases=chosen_cases(repo,design_dir,split,None)
    cases=cases[:cases_per_experiment]
    if split!='development' and 'E5' in experiments:
        fixed_maps=set(read(safe(repo,fixed_policy))['calibration_map_ids'])
        if fixed_maps.intersection(c['map_id'] for c in cases):
            raise ValueError('E5 calibration map overlaps validation/candidate split')
    jobs=[]
    for exp in experiments:
        for case in cases:
            if not ID_RE.fullmatch(case['case_id']):raise ValueError('Unsafe case_id')
            if case['dataset'] not in ('movingai','slam'):raise ValueError('Unsupported map')
            for seed in (planner_seeds if exp=='E5' else planner_seeds[:1]):
                for repeat in range(vlm_repeats):
                    key={'experiment':exp,'case_id':case['case_id'],'scenario_sha256':case['scenario_sha256'],
                         'map_sha256':case['map_sha256'],'planner_seed':seed,'vlm_repeat':repeat,
                         'model_alias':model_alias if mode=='remote' else None,
                         'mode':mode,'prompt_id':prompt_id if exp=='E5' else 'inline_p4_original',
                         'sensor_range':sensor_range if exp!='E5' else None,
                         'sensor_fov':sensor_fov if exp!='E5' else None}
                    job={'job_id':f'{exp.lower()}_{digest(key)[:20]}','identity':key,'case':case,
                         'logical_api_reservation':max_calls_per_job if mode=='remote' else 0}
                    jobs.append(job)
    if len({j['job_id'] for j in jobs})!=len(jobs):raise ValueError('Job identity collision')
    design=safe(repo,design_dir)
    source={'design_dir':rel(repo,design),'split_manifest_sha256':sha(design/'split_manifest.json'),
            'artifact_hashes_sha256':sha(design/'ARTIFACT_HASHES.json'),
            'fixed_policy':(rel(repo,safe(repo,fixed_policy)) if fixed_policy else None),
            'fixed_policy_sha256':sha(safe(repo,fixed_policy)) if fixed_policy else None,
            'code_and_config_sha256':source_pins(repo)}
    config={'experiments':list(experiments),'split':split,'mode':mode,'model_alias':model_alias if mode=='remote' else None,
       'planner_pool':planner_pool,'task':task,'prompt_id':prompt_id,'sensor_range_cells':sensor_range,
       'sensor_fov_deg':sensor_fov,'max_calls_per_job':max_calls_per_job,
       'vlm_repeats':vlm_repeats,'planner_seeds':list(planner_seeds)}
    core={'schema':SCHEMA,'scope':'candidate_protocol_executable_not_approved_main',
      'source':source,'config':config,'jobs':jobs,
      'coverage':{'executed_adapters':list(experiments),
        'not_integrated':['E1','E2','E3','E4','E8','E9'],
        'E8':'design_matrix_only','E9':'candidate_split_only'},
      'scientific_independence_certified':False}
    core['plan_sha256']=digest(core)
    return core


def check_plan(repo:Path,plan_dir:Path,*,check_live=True):
    plan=read(plan_dir/'plan.json')
    if plan.get('schema')!=SCHEMA:raise ValueError('Wrong P5.4 plan schema')
    if digest({k:v for k,v in plan.items() if k!='plan_sha256'})!=plan.get('plan_sha256'):
        raise ValueError('Plan mutated after preparation')
    if check_live:
        from src.experiments.p5_split_ablation import verify_output
        src=plan['source']; design=safe(repo,src['design_dir'])
        v=verify_output(repo,Path(src['design_dir']))
        if not v['pass']:raise ValueError('P5.3 source changed: '+str(v['issues'][:3]))
        for path,key in (('split_manifest.json','split_manifest_sha256'),('ARTIFACT_HASHES.json','artifact_hashes_sha256')):
            if sha(design/path)!=src[key]:raise ValueError('Frozen P5.3 source changed')
        if src['fixed_policy'] and sha(safe(repo,src['fixed_policy'],must_exist=True))!=src['fixed_policy_sha256']:
            raise ValueError('Fixed-best policy changed')
        if source_pins(repo)!=src['code_and_config_sha256']:
            raise ValueError('Code/configuration changed since prepare; create new plan version')
    return plan


def _job_dirs(plan_dir,job):
    folder=plan_dir/'jobs'/job['job_id']
    return folder,folder/'STARTED.json',folder/'COMPLETED.json',folder/'ERROR.json'


def status(plan_dir:Path,plan)->dict:
    counts=Counter();bad=[]
    for job in plan['jobs']:
        folder,started,finished,failed=_job_dirs(plan_dir,job)
        if finished.is_file():
            try:
                done=read(finished)
                if done.get('job_id')!=job['job_id']:raise ValueError('Job mismatch')
                record=folder/'record.json'
                if not record.is_file() or sha(record)!=done['record_file_sha256']:
                    raise ValueError('Missing/modified record')
                from src.experiments.main_benchmark_records import audit_record
                record_doc=read(record)
                check=audit_record(record_doc)
                if not check['pass']:raise ValueError('Metrics audit failed')
                evidence=record_doc.get('provenance',{}).get('prompt_and_image_evidence',{})
                for asset in evidence.values():
                    asset_path=(folder/asset['path']).resolve()
                    if not asset_path.is_relative_to(folder.resolve()) or not asset_path.is_file():
                        raise ValueError('Missing/outside VLM evidence artifact')
                    if sha(asset_path)!=asset['sha256']:
                        raise ValueError('VLM prompt/image/response modified after execution')
                counts['completed']+=1
            except (ValueError,KeyError,FileNotFoundError,json.JSONDecodeError) as exc:
                counts['corrupt']+=1;bad.append({'job_id':job['job_id'],'error_class':type(exc).__name__})
        elif failed.exists() or started.exists():counts['uncertain_or_failed']+=1
        else:counts['pending']+=1
    return {'total':len(plan['jobs']),'counts':dict(counts),'problem_jobs':bad}


def _child_manifest(job,repo:Path)->dict:
    c=job['case'];return {'schema':'e6_paired_development_v1','phase':'P5.4_compat_adapter',
     'purpose':'Scientific candidate split adapter. Not certified independent main test.',
     'generation':{'seed':job['identity']['planner_seed']},
     'cases':[{'scenario_id':c['case_id'],'source':c['dataset'],'map':c['map_path'],
       'map_sha256':c['map_sha256'],'start':c['start_xy'],'goal':c['goal_xy'],
       'offline_shortest_steps':c.get('offline_shortest_steps')}]}


def command_for_job(repo:Path,plan_dir:Path,job:dict,config:dict)->list[str]:
    c=job['case'];exp=job['identity']['experiment'];folder=plan_dir/'jobs'/job['job_id']
    mode=config['mode'];out=folder/'child'
    if exp in ('E6','E7'):
        script='p4_e6_frontier_pilot.py' if exp=='E6' else 'p4_e7_feedback_pilot.py'
        cmd=[sys.executable,str(repo/'tools'/script),'--repo',str(repo),
          '--source',c['dataset'],'--map',c['map_path'],
          '--start',','.join(map(str,c['start_xy'])),'--goal',','.join(map(str,c['goal_xy'])),
          '--range',str(config['sensor_range_cells']),'--fov',str(config['sensor_fov_deg']),
          '--output-dir',str(out)]
        if exp=='E6':cmd+=['--vlm-mode',mode,'--max-vlm-calls',str(config['max_calls_per_job']),
                           '--call-policy','one_shot','--fallback-policy','nearest']
        else:cmd+=['--mode',mode,'--max-repair-calls',str(config['max_calls_per_job']),
                    '--fallback-policy','information_gain']
    elif exp=='E5':
        cm=folder/'one_case_compat_manifest.json'
        # The child adapter expects a P4 compatible development manifest. The
        # P5.4 scientific record preserves original P5.3 split (not relabeled).
        write_new(cm,_child_manifest(job,repo))
        cmd=[sys.executable,str(repo/'tools/p5_e5_planner_selection.py'),'--repo',str(repo),
          '--action','run','--manifest',str(cm),'--split','development',
          '--task',config['task'],'--pool',config['planner_pool'],
          '--fixed-policy',str(safe(repo,read(plan_dir/'plan.json')['source']['fixed_policy'])),
          '--max-cases','1','--seed',str(job['identity']['planner_seed']),
          '--mode',mode,'--prompt-id',config['prompt_id'],'--output-dir',str(out)]
        if mode=='remote':cmd+=['--max-api-calls','1']
    else:raise ValueError('Unsupported job')
    if mode=='remote':cmd+=['--model-alias',config['model_alias'],'--allow-api']
    return cmd


def inspect_child(job:dict,folder:Path,mode:str)->dict:
    exp=job['identity']['experiment'];c=job['case'];child=folder/'child'
    summary=read(child/'summary.json')
    if exp=='E5':
        item=read(child/'cases'/(c['case_id']+'.json'))
        if item.get('case_id')!=c['case_id'] or item.get('map_sha256')!=c['map_sha256']:
            raise ValueError('E5 child case/map mismatch')
        dec=item['selection_decision'];arm=item['arms']['e5_hybrid']
        logical=int(dec.get('logical_calls',0));responses=int(dec.get('provider_responses',0))
        used=bool(dec.get('used_actual_vlm'))
        if mode=='off' and (used or logical or responses):raise ValueError('False offline VLM')
        measures={'success':bool(arm['success']),
          'failure_reason':arm.get('message') if not arm['success'] else None,
          'path_length':(arm.get('metrics') or {}).get('length'),
          'clearance_min':((arm.get('metrics') or {}).get('clearance') or {}).get('minimum'),
          'total_turn_rad':((arm.get('metrics') or {}).get('turning') or {}).get('total_turn'),
          'planning_time_s':arm.get('planner_wall_time_s'),
          'end_to_end_time_s':float(item.get('decision_wall_time_s',0)) + float(arm.get('planner_wall_time_s',0)),
          'logical_calls':logical,'provider_responses':responses,'vlm_response_received':responses>0,
          'vlm_guidance_accepted':bool(used),'vlm_guidance_applied':bool(used),
          'actual_vlm_used':used,'fallback_used':bool(dec.get('fallback_used')),
          'planner':arm.get('planner'),'response_status':dec.get('response_status')}
        details={'arms':item['arms'],'portfolio_results':item['portfolio_results'],
         'decision':dec,'oracle':item.get('oracle'), 'scientific_input_split':c['split'],
         'child_runner_scope':item.get('scientific_status')}
        art=child/'artifacts'/c['case_id']
    else:
        if summary.get('source')!=c['dataset']:
            raise ValueError('Child source mismatch')
        compared=summary['comparisons']; key=exp.lower();guided=compared[key]
        audit=guided.get('audit') or {}
        if not audit.get('pass') or audit.get('unsafe_executed_edges')!=0:
            raise ValueError('Navigation independent safety audit failed')
        logical=int(guided['vlm_calls'] if exp=='E6' else guided['repair_calls'])
        responses=int(guided['provider_responses']);used=bool(guided['used_actual_vlm'])
        if mode=='off' and (used or logical or responses):raise ValueError('False offline attribution')
        measures={'success':bool(guided['success']),
          'failure_reason':guided.get('status') if not guided['success'] else None,
          'collision_free':True,
          'executed_distance':guided.get('travel_distance'),
          'moves':guided.get('moves'),'scans':guided.get('scans'),
          'replans':guided.get('replans'),'rotations':guided.get('rotations'),
          'frontier_selections':guided.get('frontier_selections'),
          'unknown_cells_final':(guided.get('final_belief_counts') or {}).get('unknown'),
          'unsafe_executed_edges':0,'independent_replay_pass':True,
          'logical_calls':logical,'provider_responses':responses,
          'vlm_response_received':responses>0,'actual_vlm_used':used,
          'vlm_guidance_accepted':bool(guided.get('accepted_guidance',0)) if exp=='E6' else bool(guided.get('accepted_repairs',0)),
          'vlm_guidance_applied':bool(used),
          'fallback_used':bool(guided.get('fallback_decisions',0)) if exp=='E6' else bool(guided.get('fallback_repair_events',0)),
          'sensor_range_cells':(guided.get('sensor') or {}).get('range_cells') if exp=='E6' else None,
          'sensor_fov_deg':(guided.get('sensor') or {}).get('field_of_view_deg') if exp=='E6' else None}
        if exp=='E7':measures['feedback_triggers']=guided.get('feedback_triggers')
        details={'baselines':{k:v for k,v in compared.items() if k!=key},
         'guided':guided,'safety_audit':audit,'scientific_input_split':c['split']}
        art=child
    if logical>job['logical_api_reservation'] or responses>logical or (used and (not responses or mode!='remote')):
        raise ValueError('API accounting/real-VLM provenance mismatch')
    # Observed request latency is available in P4 trace; successful transport
    # token/attempt usage often is not. Never conflate provider replies with HTTP attempts.
    if exp in ('E6','E7'):
        trace_name='e6_trace.json' if exp=='E6' else 'e7_trace.json'
        trace_file=child/trace_name
        if trace_file.is_file():
            steps=read(trace_file).get('steps',[])
            key='vlm_decision' if exp=='E6' else 'repair_feedback'
            events=[step[key] for step in steps if isinstance(step,dict) and key in step and step[key].get('requested')]
            if len(events)!=logical:raise ValueError('Trace and API call count mismatch')
            if events:
                measures['vlm_latency_s']=round(sum(float(event.get('latency_s') or 0.) for event in events),6)
    evidence={}
    for file in sorted(art.glob('vlm_input*.png'))+sorted(art.glob('vlm_prompt*.json'))+sorted(art.glob('vlm_response*.txt'))+sorted(art.glob('selector_request*.json')):
        evidence[file.name]={'path':file.relative_to(folder).as_posix(),'sha256':sha(file)}
    # Reference exact transmitted images, prompt JSON and reply. Inline E6/E7
    # prompt versions are source-code-pinned, not falsely labeled YAML variants.
    images=[v for k,v in evidence.items() if k.startswith('vlm_input')]
    prompts=[v for k,v in evidence.items() if k.startswith('vlm_prompt')]
    replies=[v for k,v in evidence.items() if k.startswith('vlm_response')]
    if images:measures['vlm_image_artifact']=images[0]['path'];measures['vlm_image_sha256']=images[0]['sha256']
    if prompts:measures['prompt_text_artifact']=prompts[0]['path'];measures['prompt_sha256']=prompts[0]['sha256']
    if replies:measures['vlm_response_artifact']=replies[0]['path']
    if mode=='remote' and logical>0 and (not images or not prompts):
        raise ValueError('Remote call lacks stored exact image/prompt input artifacts')
    if mode=='remote' and responses>0 and not replies:
        raise ValueError('Remote provider reply lacks stored response artifact')
    if used and (not images or not prompts or not replies):
        raise ValueError('Claimed real VLM decision without complete evidence artifacts')
    for image in images:
        if not (folder/image['path']).read_bytes().startswith(b'\x89PNG\r\n\x1a\n'):
            raise ValueError('Invalid saved PNG artifact')
    return {'metrics':{k:v for k,v in measures.items() if v is not None},
            'details':details,'evidence':evidence,'mode':mode,
            'logical_calls':logical,'provider_responses':responses,'actual_vlm_used':used}


def build_metric_record(job,observations,plan,folder):
    from src.experiments.main_benchmark_records import new_record,audit_record
    c=job['case'];exp=job['identity']['experiment'];id=job['identity'];plan_id=plan['plan_sha256']
    metrics_info={'metric_schema_version':'P5.1_complete_field_envelope',
                  'recorded_at_utc':datetime.now(timezone.utc).isoformat()}
    meta={'experiment_id':exp,'case_id':job['job_id'],'protocol_id':plan_id,'split':c['split'],
          'dataset':c['dataset'],'map_id':c['map_id'],'map_family':c['map_family'],
          'map_sha256':c['map_sha256'],'scenario_id':c['case_id'],
          'scenario_sha256':c['scenario_sha256'],'seed':id['planner_seed'],
          'observation_mode':'full_map' if exp=='E5' else 'limited_fov',
          'robot_profile':'static_point','planner_seed':id['planner_seed'],
          'vlm_repeat':id['vlm_repeat'],'model_alias':id['model_alias'],
          'prompt_id':id['prompt_id'],'is_main_scientific_test':False}
    metrics={k:v for k,v in observations['metrics'].items() if v is not None}
    metrics.update(metrics_info)
    if exp in ('E6','E7'):
        metrics['sensor_range_cells']=plan['config']['sensor_range_cells']
        metrics['sensor_fov_deg']=plan['config']['sensor_fov_deg']
        metrics['unknown_policy']='conservative'
        metrics['calling_policy']='one_shot' if exp=='E6' else 'event_driven'
        metrics['fallback_policy']='nearest' if exp=='E6' else 'information_gain'
        metrics['planner']='known_free_4neighbor_bfs'
    # Numeric API cost/tokens/attempts not reliably surfaced from existing P4
    # successful responses; preserve missing state instead of fake zero.
    provenance={'case':c,'plan_sha256':plan_id,'child_output_relative_to_job':'child',
                'prompt_and_image_evidence':observations['evidence'],
                'source_pins':plan['source']['code_and_config_sha256'],
                'details_file':'details.json','scope':'development_or_uncertified_candidate_only'}
    record=new_record(meta,metrics=metrics,provenance=provenance)
    if not audit_record(record)['pass']:raise ValueError('Internal metric record audit failed')
    return record


def generate_report(plan_dir:Path,plan:dict):
    rows=[];issue=[];evidence_index=[]
    for job in plan['jobs']:
        folder,started,finished,failed=_job_dirs(plan_dir,job)
        if not finished.is_file():continue
        try:
            record=read(folder/'record.json');details=read(folder/'details.json')
            obs=record['measurements'];c=job['case'];exp=job['identity']['experiment']
            value=lambda k:obs.get(k,{}).get('value') if obs.get(k,{}).get('state')=='observed' else None
            rows.append({'job_id':job['job_id'],'experiment':exp,'case_id':c['case_id'],
                 'split':c['split'],'dataset':c['dataset'],'map_id':c['map_id'],
                 'map_family':c['map_family'],'map_sha256':c['map_sha256'],
                 'scenario_sha256':c['scenario_sha256'],
                 'planner_seed':job['identity']['planner_seed'],'vlm_repeat':job['identity']['vlm_repeat'],
                 'mode':plan['config']['mode'],'model_alias':job['identity']['model_alias'],
                 'prompt_id':job['identity']['prompt_id'],
                 'success':value('success'), 'path_length':value('path_length'),
                 'executed_distance':value('executed_distance'),
                 'logical_calls':value('logical_calls'),
                 'provider_responses':value('provider_responses'),
                 'actual_vlm_used':value('actual_vlm_used'),'fallback_used':value('fallback_used'),
                 'record_path':(folder/'record.json').relative_to(plan_dir).as_posix()})
            evidence_index.append({'job_id':job['job_id'],'map_id':c['map_id'],
                 'prompt_id':job['identity']['prompt_id'],'artifacts':details.get('evidence',{}),
                 'folder':folder.relative_to(plan_dir).as_posix()})
        except (ValueError,KeyError,FileNotFoundError,json.JSONDecodeError) as exc:
            issue.append({'job_id':job['job_id'],'error_class':type(exc).__name__})
    counter=status(plan_dir,plan)
    summary={'schema':SCHEMA,'plan_sha256':plan['plan_sha256'],'scope':'ENGINEERING_OR_DEVELOPMENT_NOT_MAIN',
        'phase':'P5.4','completed':len(rows),'scheduled':len(plan['jobs']),
        'jobs_by_experiment':dict(Counter(r['experiment'] for r in rows)),
        'completed_scenario_successes':sum(x['success'] is True for x in rows),
        'logical_calls_measured':sum(x['logical_calls'] or 0 for x in rows),
        'actual_vlm_used_cases':sum(x['actual_vlm_used'] is True for x in rows),
        'status':counter,'issues':issue+counter['problem_jobs'],
        'main_ready':False,'e9_holdout_certified':False,
        'notes':['E1-E4 not yet orchestrated','E8 is only a proposed ablation matrix','E9 independent test unavailable',
                 'Remote calls are reserved pessimistically and may involve provider retries',
                 'API token and USD cost are missing unless actual provider usage is instrumented']}
    write_replace(plan_dir/'summary.json',summary)
    write_csv(plan_dir/'results.csv',rows)
    write_replace(plan_dir/'examples_index.json',{'examples':evidence_index[:24]})
    md=['# P5.4 Resumable Benchmark Runner — current development execution','',
        f"Completed: {len(rows)}/{len(plan['jobs'])} jobs. Main science ready: **False**.",
        f"Measured logical calls: {summary['logical_calls_measured']}; actual VLM-used cases: {summary['actual_vlm_used_cases']}.",
        '', 'Results: `results.csv`, `summary.json`, `examples_index.json`, `jobs/*/record.json`.','',
        '## Important blockers',*('- '+x for x in summary['notes'])]
    (plan_dir/'REPORT.md').write_text('\n'.join(md)+'\n',encoding='utf-8')
    return summary


def write_replace(path:Path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(tmp,path)


def write_csv(path:Path,rows):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['job_id','experiment','case_id','split','dataset','map_id','map_family','map_sha256','scenario_sha256','planner_seed','vlm_repeat','mode','model_alias','prompt_id','success','path_length','executed_distance','logical_calls','provider_responses','actual_vlm_used','fallback_used','record_path'])
        writer.writeheader();writer.writerows(rows)
    os.replace(tmp,path)


def run_jobs(repo:Path,plan_dir:Path,*,allow_api=False,max_logical_calls=0,max_jobs=1,timeout_s=900,executor=None):
    plan=check_plan(repo,plan_dir)
    mode=plan['config']['mode']
    if max_jobs<1 or max_logical_calls<0 or timeout_s<1:raise ValueError('Invalid runtime budgets')
    if mode=='remote':
        if not allow_api or max_logical_calls<1:raise PermissionError('Remote requires explicit --allow-api and positive --max-logical-calls')
        from src.vlm.api_client import ModelRegistry
        spec=ModelRegistry(repo/'configs/models.yaml').models.get(plan['config']['model_alias'])
        if not isinstance(spec,dict) or not spec.get('enabled'):raise ValueError('Model disabled')
        if spec.get('api_key_env') and not os.getenv(spec['api_key_env']):raise PermissionError('API key not set')
    elif allow_api:raise ValueError('Cannot enable API for offline plan')
    cur=status(plan_dir,plan)
    if cur['counts'].get('corrupt'):raise ValueError('Corrupt completed job; do not continue')
    # Refuse ANY ambiguous prior remote attempt until reconciled manually.
    if mode=='remote' and cur['counts'].get('uncertain_or_failed'):
        raise RuntimeError('Previous remote attempt uncertain/failed: do not auto-retry potentially billed calls')
    # Pessimistic reservations are durable. Every started remote job consumes its
    # full declared logical-call allowance even if it eventually calls zero APIs.
    reserved=sum(j['logical_api_reservation'] for j in plan['jobs']
                 if _job_dirs(plan_dir,j)[1].exists())
    ran=0
    for job in plan['jobs']:
        folder,started,finished,failed=_job_dirs(plan_dir,job)
        if finished.exists() or started.exists():continue
        if ran>=max_jobs:break
        if mode=='remote' and reserved+job['logical_api_reservation']>max_logical_calls:break
        folder.mkdir(parents=True,exist_ok=True)
        # Persist reservation BEFORE starting child process.
        write_new(started,{'job_id':job['job_id'],'reserved_logical_calls':job['logical_api_reservation'],
                           'started_utc':datetime.now(timezone.utc).isoformat(),
                           'plan_sha256':plan['plan_sha256']})
        reserved+=job['logical_api_reservation']
        try:
            cmd=command_for_job(repo,plan_dir,job,plan['config'])
            started_at=time.perf_counter()
            r=(executor(cmd,repo,timeout_s) if executor else
               subprocess.run(cmd,cwd=repo,capture_output=True,text=True,timeout=timeout_s,check=False))
            child_elapsed_s=time.perf_counter()-started_at
            rc=r.returncode if hasattr(r,'returncode') else r['returncode']
            if rc!=0:raise RuntimeError('Child process exited nonzero: '+str(rc))
            observed=inspect_child(job,folder,mode)
            observed['child_process_wall_time_s']=round(child_elapsed_s,6)
            record=build_metric_record(job,observed,plan,folder)
            write_new(folder/'details.json',observed)
            write_new(folder/'record.json',record)
            write_new(finished,{'job_id':job['job_id'],'record_file_sha256':sha(folder/'record.json'),
                 'completed_utc':datetime.now(timezone.utc).isoformat()})
        except Exception as exc:
            write_new(failed,{'job_id':job['job_id'],'error_class':type(exc).__name__,
                   'remote_attempt_uncertain':mode=='remote','do_not_auto_retry':True})
            generate_report(plan_dir,plan)
            raise RuntimeError('P5.4 job failed; inspect ERROR.json and child artifacts. No automatic retry.') from exc
        ran+=1
        print(f"[{ran}] {job['identity']['experiment']} {job['case']['case_id']} COMPLETED",flush=True)
    return generate_report(plan_dir,plan)
