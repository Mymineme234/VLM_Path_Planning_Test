"""Development-only, resumable E1-E4 native-runner gateway.

Zero provider calls during prepare/status/verify/report. One isolated native
run per job; P5.3 exact map/scenario pins for E2-E4; E1 uses specified
PathEval TRAIN indices and keeps test rows sealed. Never certifies E9.
All subprocesses are API gated, pessimistically reserved, and never retried.
"""
from __future__ import annotations
import csv
import hashlib
import itertools
import json
import os
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCHEMA='p5_e1e4_development_gateway_v1'
ALLOWED={'E1','E2','E3','E4'}
PROMPT_FILE={'E1':'configs/prompts.yaml','E2':'configs/integration_prompts.yaml',
             'E3':'configs/integration_prompts.yaml','E4':'configs/integration_prompts.yaml'}
STRATEGY={'E2':'candidate_ranking','E3':'subgoal_guidance','E4':'guided_sampling'}
PROMPT_KEY={'E2':'ranking_prompt_id','E3':'subgoal_prompt_id','E4':'sampling_prompt_id'}
ALLOWED_PROMPTS={
 'E1':{'patheval_zero_shot_v1','structured_zero_shot_v1','criteria_guided_v1'},
 'E2':{'ranking_v1','ranking_criteria_v1'},
 'E3':{'subgoal_v1','subgoal_minimal_v1','subgoal_free_space_v2'},
 'E4':{'guided_sampling_v1','guided_sampling_minimal_v1'},
}
CODE_PINS=(
 'src/experiments/p5_dev_e1e4_runner.py',
 'tools/p5_dev_main_gateway.py',
 'src/experiments/patheval_pilot.py',
 'src/experiments/fullmap_benchmark.py',
 'src/experiments/e5_planner_selection.py',
 'src/experiments/p5_split_ablation.py',
 'src/experiments/main_benchmark_protocol.py',
 'src/integration/common.py',
 'src/integration/candidate_ranker.py',
 'src/integration/subgoal_guidance.py',
 'src/integration/sampling_guidance.py',
 'src/integration/prompts.py',
 'src/vlm/api_client.py',
 'src/vlm/backends/http_api.py',
 'src/vlm/parser.py',
 'src/vlm/prompt_manager.py',
 'src/datasets/adapters/patheval.py',
 'src/datasets/adapters/movingai.py',
 'src/evaluation/metric_schema.py',
 'configs/planners.yaml', 'configs/robot.yaml',
 'configs/models.yaml','configs/prompts.yaml','configs/integration_prompts.yaml',
 'configs/vlm_benchmark.yaml','configs/vlm_fullmap.yaml')


def jbytes(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf-8')


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode('utf-8')).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def safe(repo, relative, *, file=False):
    root=Path(repo).resolve(); p=Path(relative)
    result=(p if p.is_absolute() else root/p).resolve()
    if root != result and root not in result.parents: raise ValueError('Path escapes repository')
    if file and not result.is_file():raise FileNotFoundError(result)
    return result


def relative(repo,p):
    return Path(p).resolve().relative_to(Path(repo).resolve()).as_posix()


def write_new(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write(jbytes(obj));f.flush();os.fsync(f.fileno())


def pins(repo, files):
    result={}
    for rel in files:
        path=safe(repo,rel,file=True)
        result[relative(repo,path)]=sha(path)
    return result


def validate_matrix(repo,config):
    import yaml
    if config.get('schema')!='p5_e1e4_dev_matrix_v1':raise ValueError('Unknown matrix schema')
    if config.get('split')!='development' or config.get('e1_split')!='train':
        raise ValueError('Development E1 train only; E9/test/validation not authorized here')
    exps=config.get('experiments')
    if not isinstance(exps,list) or not exps or len(exps)!=len(set(exps)) or set(exps)-ALLOWED:
        raise ValueError('Experiments must be distinct E1-E4')
    aliases=config.get('model_aliases')
    if not isinstance(aliases,list) or not aliases or len(set(aliases))!=len(aliases):
        raise ValueError('Invalid model aliases')
    models=(yaml.safe_load(safe(repo,'configs/models.yaml',file=True).read_text(encoding='utf-8')) or {}).get('models',{})
    for name in aliases:
        spec=models.get(name)
        if not isinstance(spec,dict) or not spec.get('enabled') or not spec.get('vision') or spec.get('provider')=='mock':
            raise ValueError('Model is disabled or not remote vision: '+str(name))
    pp=config.get('prompts',{})
    for exp in exps:
        opts=pp.get(exp)
        if not isinstance(opts,list) or not opts or len(opts)!=len(set(opts)) or set(opts)-ALLOWED_PROMPTS[exp]:
            raise ValueError('Nonexecutable/unsupported prompt variant '+exp)
        f=PROMPT_FILE[exp]; catalog=(yaml.safe_load(safe(repo,f,file=True).read_text(encoding='utf-8')) or {}).get('prompts',{})
        for prompt in opts:
            if prompt not in catalog: raise ValueError('Missing prompt definition: '+prompt)
    seeds=config.get('planner_seeds')
    if not isinstance(seeds,list) or not seeds or len(set(seeds))!=len(seeds) or any(type(x)!=int or x<0 for x in seeds):
        raise ValueError('Invalid planner seeds')
    repeats=config.get('vlm_repeats')
    if type(repeats)!=int or not 1<=repeats<=10:raise ValueError('Repeat range 1..10')
    e1=config.get('e1_indices')
    if 'E1' in exps and (not isinstance(e1,list) or not e1 or len(set(e1))!=len(e1) or any(type(x)!=int or x<0 for x in e1)):
        raise ValueError('E1 indices must be unique nonnegative train indices')
    if any(x in exps for x in ('E2','E3','E4')):
        if type(config.get('cases_per_experiment'))!=int or not 1<=config['cases_per_experiment']<=20:
            raise ValueError('cases_per_experiment range 1..20')
        fams=config.get('families')
        if not isinstance(fams,list) or not fams or len(set(fams))!=len(fams):
            raise ValueError('Nonempty distinct map families needed')
    if type(config.get('max_jobs'))!=int or not 1<=config['max_jobs']<=100:
        raise ValueError('Prevent accidental huge matrix; max_jobs must be 1..100')
    return models


def plan(repo,config,*,verify_cases=True):
    repo=Path(repo).resolve();models=validate_matrix(repo,config)
    exps=config['experiments']; cases=[]; design=None
    if any(x in exps for x in ('E2','E3','E4')):
        design=safe(repo,config['p53_dir'])
        if verify_cases:
            from src.experiments.p5_split_ablation import verify_output
            checked=verify_output(repo,Path(relative(repo,design)))
            if not checked['pass']:raise ValueError('P5.3 verify failed')
        manifest=load(design/'split_manifest.json')
        if manifest.get('independent_test_certified') is not False or manifest.get('ready_for_main') is not False:
            raise ValueError('Unexpected P5.3 scientific schema')
        available=[x for x in manifest['cases'] if x.get('split')=='development' and x.get('map_family') in config['families']]
        # Choose cases deterministically, selecting at most N per experiment.
        available.sort(key=lambda c:(c['map_family'],c['map_id'],c['case_id']))
        cases=available[:config['cases_per_experiment']]
        if not cases:raise ValueError('No allowed development cases')
        for case in cases:
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,90}',case['case_id']):raise ValueError('Invalid case_id')
            if case['dataset'] not in ('movingai','slam'):raise ValueError('Unsupported source')
            if sha(safe(repo,case['map_path'],file=True))!=case['map_sha256']:
                raise ValueError('Map hash mismatch')
            # Scenario generation/provenance is pinned in the verified P5.3 manifest.
    jobs=[]
    for exp in exps:
        samples=[{'sample_index':i,'e1_split':'train','dataset':'patheval'} for i in config['e1_indices']] if exp=='E1' else cases
        for c,model,prompt,repeat in itertools.product(samples,config['model_aliases'],config['prompts'][exp],range(config['vlm_repeats'])):
            for seed in ([None] if exp=='E1' else config['planner_seeds']):
                key={'experiment':exp,'sample_id':c.get('case_id',f"train_{c.get('sample_index')}"),
                     'scenario_sha256':c.get('scenario_sha256'),
                     'model_alias':model,'model_definition_sha256':digest(models[model]),
                     'prompt_id':prompt,'planner_seed':seed,'vlm_repeat':repeat,
                     'source':'frozen_P5.3_development' if exp!='E1' else 'PathEval_train_index_NOT_image_pinned'}
                jobs.append({'job_id':exp.lower()+'_'+digest(key)[:20], 'identity':key, 'case':c, 'logical_api_reservation':1})
    if len(jobs)>config['max_jobs']:raise ValueError(f'Matrix has {len(jobs)} jobs; reduce to max_jobs={config["max_jobs"]}')
    if len({j['job_id'] for j in jobs})!=len(jobs):raise ValueError('Hash collision')
    # Strict source pins: no silent source mutation while a plan is in flight.
    source_files=list(CODE_PINS)+[relative(repo,safe(repo,config['config_path'],file=True))]
    if design is not None:
        source_files+= [relative(repo,design/'split_manifest.json'),relative(repo,design/'ARTIFACT_HASHES.json')]
        for case in cases:
            source_files.append(case['map_path'])
            if case.get('scenario_source') and safe(repo,case['scenario_source']).is_file():source_files.append(case['scenario_source'])
    src={'file_sha256':pins(repo,sorted(set(source_files))),
         'p53_dir':relative(repo,design) if design is not None else None,
         'matrix_path':relative(repo,safe(repo,config['config_path']))}
    cfg={k:v for k,v in config.items() if k!='config_path'}
    payload={'schema':SCHEMA,'scope':'DEVELOPMENT_ONLY_NOT_APPROVED_MAIN',
             'scientific_independence_certified':False, 'e9_executable':False,
             'config':cfg,'source':src,'jobs':jobs,
             'notes':['E1 train-index image bytes are not pinned until native execution; no main claim',
                      'E8 comprises selected executable E1-E4 prompt/model combinations only',
                      'E5-E7 continue under existing P5.4 runner; do not combine unlike metrics',
                      'One reserved logical call per job; provider retries/tokens/USD not capped']}
    payload['plan_sha256']=digest(payload)
    return payload


def check_plan(repo,folder,*,source_check=True):
    folder=Path(folder);p=load(folder/'plan.json')
    if p.get('schema')!=SCHEMA or digest({k:v for k,v in p.items() if k!='plan_sha256'})!=p.get('plan_sha256'):
        raise ValueError('Plan schema/digest mismatch')
    if source_check:
        for name,expected in p['source']['file_sha256'].items():
            if sha(safe(repo,name,file=True))!=expected:
                raise ValueError('Source pin mismatch: '+name)
    return p


def job_paths(folder,j):
    base=Path(folder)/'jobs'/j['job_id'];return base,base/'STARTED.json',base/'COMPLETED.json',base/'ERROR.json'


def status(folder,p):
    counts=Counter();issues=[];reserved=0
    for j in p['jobs']:
        base,start,done,error=job_paths(folder,j)
        if start.exists():reserved+=j['logical_api_reservation']
        if done.exists():
            try:
                if not start.is_file() or error.is_file():raise ValueError('Completed job lacks start reservation or has error')
                meta=load(done)
                for file,expected in meta['file_sha256'].items():
                    target=base/file
                    if not target.is_file() or sha(target)!=expected:raise ValueError('Artifact changed: '+file)
                counts['completed']+=1
            except Exception:
                counts['corrupt']+=1;issues.append(j['job_id'])
        elif error.exists() or start.exists():
            counts['uncertain_or_failed']+=1;issues.append(j['job_id'])
        else: counts['pending']+=1
    return {'total':len(p['jobs']),'counts':dict(counts),'reserved_logical_calls':reserved,
            'problem_jobs':issues}


def child_run(repo,plan_dir,job_id):
    """Executed in one isolated child process; never called by prepare/verify."""
    repo=Path(repo).resolve();p=check_plan(repo,plan_dir)
    j=next(x for x in p['jobs'] if x['job_id']==job_id)
    if p['config']['split']!='development':raise PermissionError('Not development')
    import yaml
    base,_,_,_=job_paths(plan_dir,j);child=base/'child'
    exp=j['identity']['experiment'];ident=j['identity'];case=j['case']
    if exp=='E1':
        from src.experiments.patheval_pilot import run_pilot
        cfg=yaml.safe_load((repo/'configs/vlm_benchmark.yaml').read_text(encoding='utf-8'))
        ecfg=cfg['experiment'];ecfg.update({'split':'train','subset':p['config'].get('e1_subset','2D'),
          'indices':[case['sample_index']], 'models':[ident['model_alias']],
          'prompts':[ident['prompt_id']], 'max_requests':1, 'request_cache':False,
          'save_input_images':True,'save_raw_responses':False,'revision_tag':'',
          'allow_descriptor_assisted':False,'output_dir':relative(repo,child)})
        cfg_path=base/'native_config.yaml';cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=True),encoding='utf-8')
        result=run_pilot(repo,config_path=cfg_path,allow_api=True,max_requests=1)
    else:
        from src.experiments.fullmap_benchmark import run
        from src.experiments.e5_planner_selection import build_scenario
        cfg=yaml.safe_load((repo/'configs/vlm_fullmap.yaml').read_text(encoding='utf-8'))
        c=cfg['phase2'];c.update({'version':'p5_development_gateway_v1','model_alias':ident['model_alias'],
          'strategy':STRATEGY[exp],PROMPT_KEY[exp]:ident['prompt_id'],
          'seed':ident['planner_seed'],'max_scenarios':1,'max_api_calls':1,
          'output_dir':relative(repo,child),'save_vlm_inputs':True,'save_paths':True,
          'allow_model_fallback':False})
        if exp=='E2':c['task']='shortest'
        elif exp=='E3':c['planner']='theta_star';c['task']='Reach the goal safely.'
        elif exp=='E4':c['planner']='rrt_star';c['task']='Find a collision-free path.'
        # This E5 adapter builds the EXACT same map/start/goal from P5.3, while
        # P5.3's own integrity verifier has already checked this scenario.
        view={**case,'case_source':'phase4_development'}
        scen=build_scenario(repo,view)
        if scen.scenario_id!=case['case_id']:
            raise ValueError('Scenario adapter changed identity')
        cfg_path=base/'native_config.yaml';cfg_path.write_text(yaml.safe_dump(cfg,sort_keys=True),encoding='utf-8')
        result=run(repo,config_path=cfg_path,allow_api=True,max_api_calls=1,
                   scenario_override=[('freiburg_slam' if case['dataset']=='slam' else 'movingai',case['map_id'],scen)])
    (base/'native_result.json').write_bytes(jbytes(result))


def inspect_job(folder,job):
    base,_,_,_=job_paths(folder,job)
    exp=job['identity']['experiment'];expected=job['identity'];path=base/'child'/'records.jsonl'
    if not path.is_file():raise ValueError('Native runner did not save records.jsonl')
    rows=[json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    if len(rows)!=1:raise ValueError('Expected exactly one native record, got '+str(len(rows)))
    row=rows[0];native=load(base/'native_result.json')
    if row.get('model_alias')!=expected['model_alias'] or row.get('prompt_id')!=expected['prompt_id']:
        raise ValueError('Model/prompt mismatch')
    if exp=='E1':
        if row.get('sample_index')!=job['case']['sample_index'] or row.get('split')!='train':raise ValueError('Wrong PathEval train sample')
        result={'status':row.get('status'),'success':row.get('status')=='CORRECT',
                'response_valid':row.get('status') in ('CORRECT','WRONG'),
                'actual_vlm_used':row.get('status') in ('CORRECT','WRONG','INVALID_RESPONSE'),
                'logical_calls':native['run']['api_requests'],
                'http_attempts':row.get('attempts') if row.get('attempts') is not None else row.get('http_attempts'),
                'input_tokens':row.get('tokens_in'),'output_tokens':row.get('tokens_out'),
                'latency_s':row.get('latency_s'), 'image_sha256':row.get('image_sha256'),
                'accuracy_denominator':row.get('status') in ('CORRECT','WRONG','INVALID_RESPONSE')}
    else:
        if row.get('scenario_id')!=job['case']['case_id'] or row.get('dataset') not in ('movingai','freiburg_slam'):
            raise ValueError('Native scenario mismatch')
        vlm=row.get('vlm') or {};stats=row.get('stats') or {};m=row.get('metrics') or {}
        result={'status':row.get('status'),'success':bool(row.get('success')),
                'actual_vlm_used':bool(stats.get('vlm_contribution_accepted')),
                'vlm_contribution_accepted':stats.get('vlm_contribution_accepted'),
                'fallback_used':stats.get('fallback_used'),
                'logical_calls':vlm.get('calls'),
                'http_attempts':vlm.get('http_attempts'),
                'input_tokens':vlm.get('input_tokens'),'output_tokens':vlm.get('output_tokens'),
                'latency_s':vlm.get('latency_s'),'end_to_end_time_s':row.get('run_time_s'),
                'path_length':m.get('length'),
                'baseline_success':(row.get('baseline') or {}).get('success'),
                'baseline_path_length':((row.get('baseline') or {}).get('metrics') or {}).get('length')}
    # If the native runner was unable to reach the provider or load data,
    # capture the failure as data, not a fabricated scientific measurement.
    if (result.get('logical_calls') or 0)>1:raise ValueError('Native exceeded one logical request')
    if result.get('actual_vlm_used') and not (result.get('logical_calls') or result.get('accuracy_denominator')):
        raise ValueError('VLM attribution without request')
    result['job_id']=job['job_id'];result['experiment']=exp
    result['model_alias']=expected['model_alias'];result['prompt_id']=expected['prompt_id']
    result['planner_seed']=expected['planner_seed'];result['vlm_repeat']=expected['vlm_repeat']
    result['map_id']=job['case'].get('map_id');result['sample_id']=expected['sample_id']
    result['split']='development';result['scientific_main_result']=False
    return result


def report(repo,folder,p):
    records=[]
    for job in p['jobs']:
        base,_,done,_=job_paths(folder,job)
        if done.is_file() and status_one(base,done):records.append(load(base/'record.json'))
    st=status(folder,p)
    data={'schema':SCHEMA,'scope':'DEVELOPMENT_ONLY_NOT_APPROVED_MAIN','plan_sha256':p['plan_sha256'],
          'jobs_completed':len(records),'jobs_planned':len(p['jobs']),
          'jobs_by_experiment':dict(Counter(x['experiment'] for x in records)),
          'actual_vlm_used_cases':sum(x.get('actual_vlm_used') is True for x in records),
          'status':st, 'main_ready':False,'e9_independent_test_certified':False}
    (Path(folder)/'summary.json').write_bytes(jbytes(data))
    cols=['job_id','experiment','sample_id','map_id','split','model_alias','prompt_id',
      'planner_seed','vlm_repeat','status','success','actual_vlm_used','fallback_used',
      'logical_calls','http_attempts','input_tokens','output_tokens','latency_s','end_to_end_time_s',
      'path_length','baseline_success','baseline_path_length','scientific_main_result']
    with (Path(folder)/'results.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=cols,extrasaction='ignore');writer.writeheader();writer.writerows(records)
    return data


def status_one(base,done):
    try:
        checks=load(done).get('file_sha256',{})
        return bool(checks) and all(sha(base/name)==value for name,value in checks.items())
    except Exception:return False


def preflight(repo,folder,*,scenario_builder=None):
    """No provider calls, no writes. Check E2-E4 scenario construction before billing."""
    repo=Path(repo).resolve();p=check_plan(repo,folder)
    checked=set();errors=[]
    if scenario_builder is None:
        from src.experiments.e5_planner_selection import build_scenario as scenario_builder
    for job in p['jobs']:
        if job['identity']['experiment']=='E1':continue
        c=job['case'];identifier=c['case_id']
        if identifier in checked:continue
        checked.add(identifier)
        try:
            scenario=scenario_builder(repo,{**c,'case_source':'phase4_development'})
            if scenario.scenario_id!=identifier:raise ValueError('Scenario ID mismatch')
        except Exception as exc:
            errors.append({'case_id':identifier,'error_class':type(exc).__name__})
    return {'schema':SCHEMA,'pass':not errors,'checked_map_scenarios':len(checked),
       'problems':errors,'provider_api_requests':0,
       'patheval_train_images':'NOT_CHECKED_TO_AVOID_UNINTENDED_DATASET_NETWORK',
       'main_ready':False}


def execute(repo,folder,*,allow_api=False,max_logical_calls=0,max_jobs=1,timeout_s=900):
    repo=Path(repo).resolve();folder=Path(folder).resolve();p=check_plan(repo,folder)
    if not allow_api or max_logical_calls<1:raise PermissionError('Remote requires --allow-api and positive cumulative call cap')
    if type(max_jobs)!=int or max_jobs<1 or type(max_logical_calls)!=int or max_logical_calls<1 or timeout_s<1:
        raise ValueError('Invalid limits')
    import yaml
    registry=(yaml.safe_load((repo/'configs/models.yaml').read_text(encoding='utf-8')) or {}).get('models',{})
    for j in p['jobs']:
        spec=registry[j['identity']['model_alias']]
        if not os.getenv(spec.get('api_key_env','')):raise PermissionError('Credential env missing for selected model')
    st=status(folder,p)
    if st['problem_jobs']:raise RuntimeError('Corrupt/uncertain/failed jobs require manual review, NEVER auto-retry')
    readiness=preflight(repo,folder)
    if not readiness['pass']:
        raise RuntimeError('No-API scenario preflight failed; DO NOT start remote jobs')
    lock=folder/'RUNNING.lock'
    with lock.open('xb') as fd:fd.write(b'P5 E1-E4 gateway exclusive lock\n')
    try:
        reserved=st['reserved_logical_calls'];count=0
        for j in p['jobs']:
            base,start,done,_=job_paths(folder,j)
            if done.exists():continue
            if count>=max_jobs or reserved+j['logical_api_reservation']>max_logical_calls:break
            base.mkdir(parents=True,exist_ok=True)
            write_new(start,{'job_id':j['job_id'],'plan_sha256':p['plan_sha256'],
                             'reserved_logical_calls':1,'started_utc':datetime.now(timezone.utc).isoformat()})
            reserved+=1
            cmd=[sys.executable,str(repo/'tools/p5_dev_main_gateway.py'),'--repo',str(repo),
                 'child','--plan-dir',str(folder),'--job-id',j['job_id']]
            try:
                outcome=subprocess.run(cmd,cwd=repo,text=True,capture_output=True,check=False,timeout=timeout_s)
                if outcome.returncode!=0:raise RuntimeError('Child subprocess failed; stdout/stderr withheld to avoid leaking credentials')
                normalized=inspect_job(folder,j)
                write_new(base/'record.json',normalized)
                meta={'job_id':j['job_id'],'plan_sha256':p['plan_sha256'],
                      'file_sha256':{rel:sha(base/rel) for rel in ('record.json','native_result.json','native_config.yaml',
                        'child/records.jsonl','child/summary.json')},
                      'completed_utc':datetime.now(timezone.utc).isoformat()}
                write_new(done,meta)
                count+=1
                print(f'[{count}] {j["identity"]["experiment"]} {j["identity"]["sample_id"]} COMPLETED',flush=True)
            except Exception as ex:
                write_new(base/'ERROR.json',{'job_id':j['job_id'],'error_class':type(ex).__name__,
                          'remote_attempt_uncertain':True,'do_not_auto_retry':True})
                report(repo,folder,p)
                raise RuntimeError('Failed remote job: inspect artifacts; do not automatically retry') from ex
        return report(repo,folder,p)
    finally:
        lock.unlink()


def verify(repo,folder):
    p=check_plan(repo,folder);st=status(folder,p)
    return {'schema':SCHEMA,'source_and_plan_pins':'PASS', 'jobs':st,
            'pass':not st['problem_jobs'] and st['counts'].get('pending',0)==0,
            'development_only':True,'main_ready':False,'e9_independent_test_certified':False}
