"""E1 independent PathEval test input execution: sealed, label-blind, release-gated.

No PathEval reference/ground_truth in plan or inference worker. Grade only after
completed remote evaluation, using independently hash-verified original refs.
No automatic retry of uncertain requests. Historical API billing is not inferred.
"""
from __future__ import annotations
import json, hashlib, os, subprocess, sys
from pathlib import Path
from collections import Counter
from src.experiments import p5_e9_main_execution as base
from src.experiments import p5_e1_independent_snapshot as snap

SCHEMA='p5_e1_independent_official_v1'
RELEASE_SCHEMA='p5_global_method_release_v1'
PINS=('src/experiments/p5_e1_official_execution.py','tools/p5_e1_official.py',
      'tools/p5_e1_official_job.py','src/experiments/p5_e1_independent_snapshot.py',
      'src/vlm/api_client.py','src/vlm/backends/http_api.py','src/vlm/prompt_manager.py',
      'src/vlm/parser.py','src/vlm/schemas.py','configs/models.yaml','configs/prompts.yaml')


def prepare(repo,snapshot_dir,global_dir,*,model_alias='gemini_31_flash_lite',
            prompt_id='patheval_zero_shot_v1',vlm_repeats=1):
    repo=Path(repo).resolve();folder=base.resolve(repo,snapshot_dir)
    good=snap.verify_snapshot(repo,folder)
    manifest=base.load(folder/'MANIFEST.json')
    if good['samples']!=40 or manifest.get('split')!='test':
        raise ValueError('E1 independent test expects the frozen 40-image test snapshot')
    global_dir=base.resolve(repo,global_dir)
    g=base.load(global_dir/'GLOBAL_PROTOCOL_DRAFT.json')
    from src.experiments.p5_global_protocol_freeze import verify as global_verify
    if global_verify(repo,global_dir)['technical_pass'] is not True:
        raise ValueError('Global technical protocol not verified')
    if type(vlm_repeats)!=int or not 1<=vlm_repeats<=5:
        raise ValueError('Invalid VLM repeats')
    from src.vlm.api_client import ModelRegistry
    from src.vlm.prompt_manager import PromptManager
    models=ModelRegistry(repo/'configs/models.yaml')
    spec=models.models.get(model_alias)
    if not isinstance(spec,dict) or not spec.get('enabled') or not spec.get('vision') or spec.get('provider')=='mock':
        raise ValueError('E1 requires an enabled remote vision model')
    prompts=PromptManager(repo/'configs/prompts.yaml')
    if prompt_id not in prompts.prompts or prompts.prompts[prompt_id].get('requires_descriptors'):
        raise ValueError('E1 official prompt must be label-blind')
    pins={f:base.sha(base.resolve(repo,f,True)) for f in PINS}
    gp=global_dir/'GLOBAL_PROTOCOL_DRAFT.json';pins[base.relative(repo,gp)]=base.sha(gp)
    sp=folder/'MANIFEST.json';pins[base.relative(repo,sp)]=base.sha(sp)
    jobs=[]
    for row in manifest['samples']:
        # Explicit allowlist prevents private_reference_sha256 and source labels
        # from being sent to model as input data.
        public={'sample_index':row['sample_index'],'sample_id':row['sample_id'],
                'scenario':row['scenario'],'image_file':row['image_file'],
                'image_file_sha256':row['image_file_sha256']}
        for repeat in range(vlm_repeats):
            ident={'experiment':'E1','sample_id':row['sample_id'],'index':row['sample_index'],
                   'image_sha256':row['image_file_sha256'],'model_alias':model_alias,
                   'prompt_id':prompt_id,'vlm_repeat':repeat,'split':'test',
                   'global_protocol_sha256':g['protocol_sha256']}
            jobs.append({'job_id':'e1_'+base.digest(ident)[:20],'identity':ident,
                         'public_input':public,'logical_reservation':1})
    if len({j['job_id'] for j in jobs})!=len(jobs):raise ValueError('Duplicate E1 identities')
    core={'schema':SCHEMA,'scope':'E1_INDEPENDENT_TEST_SEALED',
          'scientific_test_certified':False,'main_ready':False,
          'snapshot':base.relative(repo,folder),'manifest_sha256':manifest['manifest_sha256'],
          'global_protocol':base.relative(repo,gp),'global_protocol_sha256':g['protocol_sha256'],
          'source_sha256':pins,
          'config':{'model_alias':model_alias,'prompt_id':prompt_id,'vlm_repeats':vlm_repeats,
                    'http_retries_required':0,'one_logical_call_per_job':True},
          'jobs':jobs,'release_required':True,
          'notes':['Snapshot test images only, without answer leakage',
                   'No model inference without separate global E1-E9 approval',
                   'One remote request max per E1 job; unknown USD cost is not a hard spending cap',
                   'No retry for failed/uncertain remote jobs; manual reconciliation required',
                   'Grading must verify private reference hashes after evaluation, not during inference']}
    core['plan_sha256']=base.digest(core)
    return core


def check(repo,plan_dir):
    repo=Path(repo).resolve();root=base.resolve(repo,plan_dir)
    p=base.load(root/'plan.json')
    if p.get('schema')!=SCHEMA or p.get('main_ready') is not False or p.get('release_required') is not True:
        raise ValueError('Invalid sealed E1 plan')
    if p.get('plan_sha256')!=base.digest({k:v for k,v in p.items() if k!='plan_sha256'}):
        raise ValueError('E1 plan modified')
    for rel,sha in p['source_sha256'].items():
        if base.sha(base.resolve(repo,rel,True))!=sha:raise ValueError('Source changed: '+rel)
    good=snap.verify_snapshot(repo,p['snapshot'])
    if good['manifest_sha256']!=p['manifest_sha256']:
        raise ValueError('E1 snapshot mismatch')
    from src.experiments.p5_global_protocol_freeze import verify
    global_dir=base.resolve(repo,p['global_protocol']).parent
    if verify(repo,global_dir)['protocol_sha256']!=p['global_protocol_sha256']:
        raise ValueError('Global draft changed')
    return p


def status(repo,plan_dir):
    repo=Path(repo).resolve();root=base.resolve(repo,plan_dir);p=check(repo,root)
    c=Counter();problems=[];reservations=0
    for j in p['jobs']:
        d=root/'jobs'/j['job_id'];started=d/'STARTED.json';done=d/'COMPLETED.json';err=d/'ERROR.json'
        if not d.exists():c['pending']+=1;continue
        try:
            if not started.is_file():raise ValueError('job dir without reservation')
            s=base.load(started)
            if s.get('job_id')!=j['job_id'] or s.get('plan_sha256')!=p['plan_sha256']:
                raise ValueError('STARTED identity mismatch')
            reservations+=1
            if done.is_file() and not err.exists():
                x=base.load(done)
                if x.get('job_id')!=j['job_id'] or x.get('plan_sha256')!=p['plan_sha256']:
                    raise ValueError('COMPLETED identity mismatch')
                artifacts=x.get('sha256')
                if not isinstance(artifacts,dict) or not artifacts:raise ValueError('No artifact pins')
                for rel,h in artifacts.items():
                    if base.sha(base.resolve(d,rel,True))!=h:raise ValueError('Artifact changed')
                c['completed']+=1
            else:
                c['uncertain_or_failed']+=1;problems.append(j['job_id'])
        except Exception:
            c['corrupt']+=1;problems.append(j['job_id'])
    return {'schema':SCHEMA,'plan_sha256':p['plan_sha256'],
            'jobs':len(p['jobs']),'counts':dict(c),'problems':problems,
            'reserved_logical_calls':reservations,'test_evaluated':c['completed']>0,
            'main_ready':False}


def release_valid(repo,p,release_path):
    if not release_path:raise PermissionError('E1 independent test SEALED: global approval missing')
    r=base.load(base.resolve(repo,release_path,True))
    if r.get('schema')!=RELEASE_SCHEMA or r.get('release_sha256')!=base.digest({k:v for k,v in r.items() if k!='release_sha256'}):
        raise PermissionError('Invalid global release')
    if not (r.get('scientific_independence_researcher_attested') is True
            and r.get('e1_independent_test_frozen') is True
            and r.get('e8_methods_frozen') is True
            and r.get('e9_all_methods_frozen') is True
            and r.get('e9_no_prior_holdout_tuning') is True
            and r.get('e1_plan_sha256')==p['plan_sha256']
            and r.get('e1_snapshot_manifest_sha256')==p['manifest_sha256']
            and r.get('global_protocol_sha256')==p['global_protocol_sha256']):
        raise PermissionError('Global E1–E9 release evidence/sha incomplete')
    return r


def run_one(repo,plan_dir,*,release_path=None,allow_api=False,ack_no_hard_usd_cap=False,
            max_cumulative_logical_calls=0,timeout_s=1200,executor=None):
    repo=Path(repo).resolve();root=base.resolve(repo,plan_dir);p=check(repo,root)
    release_valid(repo,p,release_path)
    if not allow_api or not ack_no_hard_usd_cap:
        raise PermissionError('Explicit API and unknown USD-cost acknowledgement required')
    if type(max_cumulative_logical_calls)!=int or max_cumulative_logical_calls<0 or timeout_s<1:
        raise ValueError('Invalid runtime budget')
    s=status(repo,root)
    if s['problems']:raise RuntimeError('Uncertain/failed job; do not automatically retry')
    todo=[j for j in p['jobs'] if not (root/'jobs'/j['job_id']/'COMPLETED.json').exists()]
    if not todo:return {'completed_this_call':0,**s}
    j=todo[0]
    if s['reserved_logical_calls']+1>max_cumulative_logical_calls:
        raise PermissionError('Cumulative E1 logical-call cap would be exceeded')
    d=root/'jobs'/j['job_id'];d.mkdir(parents=True,exist_ok=False)
    base.new_file(d/'STARTED.json',{'job_id':j['job_id'],'plan_sha256':p['plan_sha256'],
                                    'logical_api_reservation':1,'no_retry':True})
    cmd=[sys.executable,'-B',str(repo/'tools/p5_e1_official_job.py'),'--repo',str(repo),
         '--plan-dir',str(root),'--job-id',j['job_id'],'--release',str(base.resolve(repo,release_path,True)),
         '--output-dir',str(d/'native')]
    try:
        result=(subprocess.run(cmd,cwd=repo,capture_output=True,text=True,timeout=timeout_s,check=False)
                if executor is None else executor(cmd,repo,d))
        if result.returncode:raise RuntimeError('E1 worker failed, remote state uncertain')
        record=base.load(d/'native'/'record.json')
        if record.get('job_id')!=j['job_id'] or record.get('api_calls')!=1:
            raise ValueError('Native E1 response missing/mismatched')
        artifacts={base.relative(d,f):base.sha(f) for f in (d/'native').rglob('*') if f.is_file()}
        if 'native/record.json' not in artifacts:raise ValueError('Native E1 artifact missing')
        base.new_file(d/'COMPLETED.json',{'job_id':j['job_id'],'plan_sha256':p['plan_sha256'],
            'sha256':artifacts,'outcome':{'prediction':record['prediction'],'valid':record['valid'],
            'http_attempts':record['http_attempts'],'input_tokens':record['input_tokens'],
            'output_tokens':record['output_tokens'],'latency_s':record['latency_s'],
            'usd_cost':None}})
    except Exception as exc:
        base.new_file(d/'ERROR.json',{'job_id':j['job_id'],'exception_type':type(exc).__name__,
             'billing_state':'unknown','automatic_retry_allowed':False})
        raise
    return {'completed_this_call':1,'job_id':j['job_id'],**status(repo,root)}


def report(repo,plan_dir):
    repo=Path(repo).resolve();root=base.resolve(repo,plan_dir);s=status(repo,root);p=check(repo,root)
    pred=[];missing_http=0;missing_tokens=0
    for j in p['jobs']:
        done=root/'jobs'/j['job_id']/'COMPLETED.json'
        if not done.is_file():continue
        data=base.load(done)['outcome'];missing_http+=data.get('http_attempts') is None
        missing_tokens+=data.get('input_tokens') is None or data.get('output_tokens') is None
        pred.append({'job_id':j['job_id'],'sample_id':j['identity']['sample_id'],
                     'prediction':data.get('prediction'),'valid':data.get('valid')})
    return {**s,'scope':'E1_INDEPENDENT_TEST_NEVER_DEVELOPMENT','completed':len(pred),
           'missing_http_attempts':missing_http,'missing_token_usage':missing_tokens,
           'unknown_usd_cost_records':len(pred),'grading':'NOT_RUN_UNTIL_FINAL_TEST_LOCK',
           'provider_accounting_complete':False, # No verified USD cost; never call complete
           'scientific_test_certified':False}


def grade_final_test(repo,plan_dir,*,release_path,allow_final_scoring=False,dataset=None):
    """Score *only* after all sealed jobs completed, using original hash-verified refs.

    Never copies reference into prediction or model-input records. Immutable
    post-evaluation score sheet; not a development optimization feedback loop.
    """
    repo=Path(repo).resolve();root=base.resolve(repo,plan_dir)
    p=check(repo,root);release_valid(repo,p,release_path)
    if not allow_final_scoring:raise PermissionError('Explicit final test grading approval required')
    state=status(repo,root)
    if state['problems'] or state['counts'].get('completed',0)!=len(p['jobs']):
        raise RuntimeError('All E1 jobs must complete with verified artifacts before final scoring')
    if dataset is None:
        from src.datasets.adapters.patheval import PathEvalDataset
        dataset=PathEvalDataset(split='test',subset='2D',root=repo/'data/external/patheval')
    from src.vlm.parser import reference_label
    manifest=base.load(base.resolve(repo,p['snapshot'])/'MANIFEST.json')
    refs={r['sample_index']:r for r in manifest['samples']}
    outcomes=[]
    for j in p['jobs']:
        index=j['public_input']['sample_index'];original=dataset.get_evaluation_record(index)
        reference=original['reference'];public=original['prompt_input']
        if (snap.digest(reference)!=refs[index]['private_reference_sha256'] or
            str(public['sample_id'])!=j['public_input']['sample_id']):
            raise ValueError('Original PathEval ground truth or sample ID changed; abort')
        value=reference_label(reference['ground_truth'])
        outcome=base.load(root/'jobs'/j['job_id']/'COMPLETED.json')['outcome']
        valid=outcome['valid'] is True
        verdict=('CORRECT' if valid and outcome['prediction']==value else
                 'WRONG' if valid else 'INVALID_RESPONSE')
        outcomes.append({'job_id':j['job_id'],'sample_index':index,'status':verdict,
                         'prediction':outcome['prediction'] if valid else None})
    totals=Counter(x['status'] for x in outcomes)
    doc={'schema':'p5_e1_official_final_grade_v1','plan_sha256':p['plan_sha256'],
         'snapshot_manifest_sha256':p['manifest_sha256'],'split':'test',
         'n':len(outcomes),'counts':dict(totals),
         'accuracy':totals.get('CORRECT',0)/len(outcomes),
         'valid_rate':(totals.get('CORRECT',0)+totals.get('WRONG',0))/len(outcomes),
         'outcomes':outcomes,'final_evaluation_not_development':True,
         'notes':['40 samples are not 40 statistically independent map clusters',
                  'Do not use final-test feedback for prompt/model hyperparameter selection']}
    base.new_file(root/'FINAL_SCORE.json',doc)
    return {'schema':doc['schema'],'scored':True,'count':doc['n'],
            'accuracy':doc['accuracy'],'valid_rate':doc['valid_rate'],
            'file':base.relative(repo,root/'FINAL_SCORE.json')}
