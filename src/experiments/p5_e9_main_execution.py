"""Release-gated, resumable E9 Street E6/E7 subset runner.

Never touches held-out evaluation during prepare/verify. Not a replacement for
E1-E8, nor a claim that all Full-map E9 methods have been implemented.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter

SCHEMA = 'p5_e9_street_execution_v1'
RELEASE_SCHEMA = 'p5_e9_human_release_v1'
SOURCE_FILES = (
    'tools/p5_e9_street_bridge.py', 'tools/p5_e9_holdout_assets.py',
    'tools/p4_e6_frontier_pilot.py', 'tools/p4_e7_feedback_pilot.py',
    'src/experiments/main_benchmark_protocol.py',
    'src/integration/frontier_guidance.py', 'src/integration/feedback_repair.py',
    'src/environments/online_navigation.py', 'src/environments/observation_raycast.py',
    'src/vlm/api_client.py', 'src/vlm/backends/http_api.py', 'configs/models.yaml',
    'src/experiments/p5_e9_main_execution.py', 'tools/p5_e9_main.py',
)

def canonical(d):
    return json.dumps(d,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()

def digest(d):
    return hashlib.sha256(canonical(d)).hexdigest()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for x in iter(lambda:f.read(1024*1024),b''):h.update(x)
    return h.hexdigest()

def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def new_file(path,doc):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as f:
        f.write(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False).encode()+b'\n')
        f.flush();os.fsync(f.fileno())

def resolve(repo,value,exists=False):
    repo=Path(repo).resolve()
    p=Path(value)
    p=(p if p.is_absolute() else repo/p).resolve()
    if not p.is_relative_to(repo):raise ValueError('Path escapes repository')
    if exists and not p.is_file():raise FileNotFoundError(p)
    return p

def relative(repo,p):return p.resolve().relative_to(repo.resolve()).as_posix()

def prepare(repo,draft_dir,*,mode='off',model_alias='gemini_31_flash_lite',experiments=('E6','E7'),sensor_range=4.0,fov=120.0,vlm_repeats=1):
    """Read E9 sealed metadata; construct hashed jobs, NEVER evaluate a map."""
    repo=Path(repo).resolve()
    if mode not in ('off','remote'):raise ValueError('mode must be off/remote')
    if not experiments or len(set(experiments))!=len(experiments) or set(experiments)-{'E6','E7'}:
        raise ValueError('E9 subset runner only supports E6/E7')
    if not (0<sensor_range<=100 and 0<fov<=360 and type(vlm_repeats)==int and 1<=vlm_repeats<=5):
        raise ValueError('Invalid sensor or repeats')
    # Repeat is only a label for separate provider decisions, not independent maps.
    if mode=='off' and vlm_repeats!=1:
        raise ValueError('Do not simulate independent off-mode repeats on deterministic navigation')
    if mode=='remote':
        from src.vlm.api_client import ModelRegistry
        s=ModelRegistry(repo/'configs/models.yaml').models.get(model_alias)
        if not isinstance(s,dict) or not s.get('enabled') or not s.get('vision') or s.get('provider')=='mock':
            raise ValueError('Model is not an enabled remote vision model')
    from tools.p5_e9_street_bridge import verify_draft
    folder=resolve(repo,draft_dir)
    checked=verify_draft(repo,folder)
    if not checked['pass']:raise ValueError('E9 technical draft is invalid')
    draft_path=folder/'TECHNICAL_DRAFT.json';draft=load(draft_path)
    source_manifest=resolve(repo,draft['source_manifest_path'],True)
    data=load(source_manifest)
    cases=data['cases']
    if len(cases)!=24 or len({c['case_id'] for c in cases})!=24 or data.get('map_family')!='street':
        raise ValueError('Unexpected E9 case inventory')
    if any(c.get('map_family')!='street' for c in cases):raise ValueError('Case is not Street')
    source={}
    for rel in SOURCE_FILES:
        file=resolve(repo,rel,True)
        source[rel]=sha(file)
    source[relative(repo,draft_path)]=sha(draft_path)
    source[relative(repo,source_manifest)]=sha(source_manifest)
    for c in cases:
        for rel,expected in ((c['map_path'],c['map_sha256']),
                             (c['scenario_source'],c['scenario_file_sha256'])):
            p=resolve(repo,rel,True)
            if sha(p)!=expected:raise ValueError('E9 source changed')
            source[relative(repo,p)]=expected
    jobs=[]
    for exp in experiments:
        for c in cases:
            for r in range(vlm_repeats):
                key={'experiment':exp,'case_id':c['case_id'],'map_sha256':c['map_sha256'],
                     'scenario_sha256':c['scenario_sha256'],'model_alias':model_alias if mode=='remote' else None,
                     'mode':mode,'sensor_range':sensor_range,'fov':fov,'vlm_repeat':r}
                jobs.append({'job_id':exp.lower()+'_'+digest(key)[:20],'identity':key,
                             'case':c,'logical_reservation':int(mode=='remote')})
    if len({j['job_id'] for j in jobs})!=len(jobs):raise ValueError('Duplicate job identities')
    core={'schema':SCHEMA,'scope':'E9_STREET_CANDIDATE_SEALED',
          'approved':False,'independent_test_certified':False,
          'main_ready':False,'technical_draft':relative(repo,draft_path),
          'source_sha256':source,
          'config':{'mode':mode,'model_alias':model_alias if mode=='remote' else None,
                    'experiments':list(experiments),'sensor_range':sensor_range,'fov':fov,
                    'vlm_repeats':vlm_repeats,'max_calls_per_job':int(mode=='remote')},
          'jobs':jobs,
          'limitations':['Subset E9 E6/E7 only: E2-E5 Full-map held-out dispatch not yet integrated',
                         'No hard USD/token/HTTP cap; provider may retry network calls',
                         'Do not tune methods on these held-out cases',
                         '24 cases across 6 maps; map cluster, not episode, is independence unit']}
    core['plan_sha256']=digest(core)
    return core

def check(repo,folder,*,live=True):
    repo=Path(repo).resolve();folder=resolve(repo,folder)
    p=load(folder/'plan.json')
    if p.get('schema')!=SCHEMA or p.get('approved') is not False or p.get('independent_test_certified') is not False:
        raise ValueError('Unsafe or invalid E9 plan schema')
    chk=p.get('plan_sha256')
    if chk!=digest({k:v for k,v in p.items() if k!='plan_sha256'}):raise ValueError('E9 plan changed')
    if live:
        for rel,h in p['source_sha256'].items():
            if sha(resolve(repo,rel,True))!=h:raise ValueError('Frozen source changed: '+rel)
        from tools.p5_e9_street_bridge import verify_draft
        draft=resolve(repo,p['technical_draft'])
        if not verify_draft(repo,draft.parent)['pass']:raise ValueError('E9 technical draft verification failed')
    return p

def release_file(folder):return Path(folder)/'RELEASE.json'

def is_released(folder,p):
    f=release_file(folder)
    if not f.is_file():return False
    d=load(f)
    if (d.get('schema')!=RELEASE_SCHEMA or d.get('plan_sha256')!=p['plan_sha256']
        or d.get('release_sha256')!=digest({k:v for k,v in d.items() if k!='release_sha256'})
        or d.get('no_prior_holdout_tuning') is not True or d.get('all_methods_frozen') is not True
        or d.get('scientific_approval')!='researcher_attested'):
        raise ValueError('Release attestation invalid or modified')
    return True

def status(repo,folder):
    p=check(repo,folder);folder=resolve(repo,folder)
    counts=Counter();issues=[];reservations=0
    for job in p['jobs']:
        base=folder/'jobs'/job['job_id'];started=base/'STARTED.json';completed=base/'COMPLETED.json';err=base/'ERROR.json'
        if started.is_file():reservations+=job['logical_reservation']
        if completed.is_file():
            try:
                if not started.is_file() or err.exists():raise ValueError('Completion without start / with error')
                cert=load(completed)
                for rel,h in cert['sha256'].items():
                    if sha(resolve(base,rel,True))!=h:raise ValueError('Completed artifact changed')
                counts['completed']+=1
            except (OSError,ValueError,KeyError,TypeError):
                counts['corrupt']+=1;issues.append(job['job_id'])
        elif started.exists() or err.exists():
            counts['uncertain_or_failed']+=1;issues.append(job['job_id'])
        else:counts['pending']+=1
    released=is_released(folder,p)
    return {'schema':SCHEMA,'total':len(p['jobs']),'counts':dict(counts),
            'reserved_logical_calls':reservations,'problem_jobs':issues,
            'released_by_researcher':released,'e9_test_executed':counts['completed']>0,
            'main_ready':False,'independent_test_certified':released}

def attest(repo,folder,*,no_prior_tuning=False,methods_frozen=False,approval_phrase=''):
    """A manual action; tool cannot independently certify offline/outside-repo history."""
    p=check(repo,folder);folder=resolve(repo,folder)
    st=status(repo,folder)
    if st['reserved_logical_calls'] or st['problem_jobs'] or st['counts'].get('completed',0):
        raise ValueError('Cannot attest after started jobs')
    if not no_prior_tuning or not methods_frozen or approval_phrase!='APPROVE_E9_HELDOUT_ONCE':
        raise PermissionError('Researcher attestation and explicit approval phrase required')
    d={'schema':RELEASE_SCHEMA,'plan_sha256':p['plan_sha256'],
       'scientific_approval':'researcher_attested','no_prior_holdout_tuning':True,
       'all_methods_frozen':True,
       'statement':'I personally attest these Street cases were not used for tuning or selection outside the scanned repository. All E9 methods are frozen; inspecting results must not drive further changes.'}
    d['release_sha256']=digest(d)
    new_file(release_file(folder),d)
    return {'attested':True,'jobs_released':len(p['jobs']),
            'attestation_is_researcher_claim_not_external_proof':True,
            'official_complete_E1_E9':False}

def command(repo,folder,job,p):
    exp=job['identity']['experiment'];c=job['case'];mode=p['config']['mode'];spec=p['config']
    args=[sys.executable,'-B',str(repo/'tools'/('p4_e6_frontier_pilot.py' if exp=='E6' else 'p4_e7_feedback_pilot.py')),
          '--repo',str(repo),'--source','movingai','--map',str(resolve(repo,c['map_path'],True)),
          '--start',','.join(map(str,c['start_xy'])),'--goal',','.join(map(str,c['goal_xy'])),
          '--range',str(spec['sensor_range']),'--fov',str(spec['fov']),
          '--output-dir',str(folder/'jobs'/job['job_id']/'child')]
    if exp=='E6':args+=['--vlm-mode',mode,'--max-vlm-calls',str(job['logical_reservation']),
                       '--call-policy','one_shot','--fallback-policy','nearest']
    else:args+=['--mode',mode,'--max-repair-calls',str(job['logical_reservation']),
                '--fallback-policy','information_gain']
    if mode=='remote':args+=['--model-alias',spec['model_alias'],'--allow-api']
    return args

def run_one(repo,folder,*,allow_api=False,ack_no_usd_cap=False,max_logical_calls=0,timeout_s=900,executor=None):
    repo=Path(repo).resolve();folder=resolve(repo,folder)
    p=check(repo,folder)
    s=status(repo,folder)
    if not s['released_by_researcher']:raise PermissionError('E9 sealed: attestation required')
    if s['problem_jobs']:raise ValueError('Uncertain/corrupt state; manual reconciliation required')
    if type(max_logical_calls)!=int or max_logical_calls<0:raise ValueError('Invalid logical call cap')
    mode=p['config']['mode']
    if mode=='remote' and (not allow_api or not ack_no_usd_cap):
        raise PermissionError('Explicit API opt-in and acknowledgement of missing USD cap required')
    todo=[j for j in p['jobs'] if not (folder/'jobs'/j['job_id']/'COMPLETED.json').is_file()]
    if not todo:return {'completed_this_call':0,**s}
    job=todo[0]
    if s['reserved_logical_calls']+job['logical_reservation']>max_logical_calls:
        raise PermissionError('Cumulative logical budget would be exceeded')
    base=folder/'jobs'/job['job_id']
    if base.exists():raise ValueError('Job output already exists; uncertain/foreign state')
    base.mkdir(parents=True,exist_ok=False)
    new_file(base/'STARTED.json',{'job_id':job['job_id'],'plan_sha256':p['plan_sha256'],
             'logical_api_reservation':job['logical_reservation'],'possible_provider_retries':True})
    cmd=command(repo,folder,job,p)
    try:
        if executor is None:
            proc=subprocess.run(cmd,cwd=repo,capture_output=True,text=True,timeout=timeout_s,check=False)
        else:
            proc=executor(cmd,repo,base)
        if proc.returncode:
            raise RuntimeError(f'Child exit={proc.returncode}; no automatic remote retry')
        summary_path=base/'child'/'summary.json'
        data=load(summary_path)
        ex=job['identity']['experiment'];out=(data['comparisons'][ex.lower()])
        if data.get('source')!='movingai' or not out['audit']['pass'] or out['audit']['unsafe_executed_edges']!=0:
            raise ValueError('Safety/source audit failed')
        logical=int(out['vlm_calls'] if ex=='E6' else out['repair_calls'])
        responses=int(out['provider_responses']);used=bool(out['used_actual_vlm'])
        if (logical>job['logical_reservation'] or responses>logical or
            (used and (responses<1 or mode!='remote')) or
            (mode=='off' and (logical or responses or used))):
            raise ValueError('VLM provenance/count mismatch')
        files={relative(base,f):sha(f) for f in (base/'child').rglob('*') if f.is_file()}
        if not files:raise ValueError('Missing child artifacts')
        new_file(base/'COMPLETED.json',{'job_id':job['job_id'],'plan_sha256':p['plan_sha256'],
                 'sha256':files,'outcome':{'success':bool(out['success']),
                 'status':out.get('status'),'logical_calls':logical,'provider_responses':responses,
                 'actual_vlm_used':used}})
    except Exception as exc:
        # Log only class, never raw HTTP exception/payload/secrets.
        new_file(base/'ERROR.json',{'job_id':job['job_id'],'error_class':type(exc).__name__,
                          'retries_permitted':False,'request_billing_state':'unknown'})
        raise
    return {'completed_this_call':1,'job_id':job['job_id'],**status(repo,folder)}
