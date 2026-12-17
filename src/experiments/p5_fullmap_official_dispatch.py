"""Fail-closed, real-native E9 E2-E5 dispatcher; no holdout is read by plan/status.

The experiment method and case inventory live in the immutable E9 Full-map plan.
Only a separately approved global protocol may release held-out execution.
"""
from __future__ import annotations
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from src.experiments import p5_e9_fullmap_execution as fullmap
from src.experiments import p5_e9_main_execution as base

SCHEMA = 'p5_fullmap_official_dispatch_v1'
GLOBAL_RELEASE_SCHEMA = 'p5_global_method_release_v1'


def release_valid(repo, plan, release_path):
    if not release_path:
        raise PermissionError('E9 SEALED: a separate global research approval is required')
    p=base.resolve(repo,release_path,True)
    r=base.load(p)
    if r.get('schema')!=GLOBAL_RELEASE_SCHEMA:
        raise PermissionError('Global research approval schema missing')
    expect=r.get('release_sha256')
    if expect!=base.digest({k:v for k,v in r.items() if k!='release_sha256'}):
        raise PermissionError('Global release integrity failed')
    if (r.get('fullmap_plan_sha256')!=plan['plan_sha256'] or
        r.get('scientific_independence_researcher_attested') is not True or
        r.get('e1_independent_test_frozen') is not True or
        r.get('e8_methods_frozen') is not True or
        r.get('e9_all_methods_frozen') is not True or
        r.get('e9_no_prior_holdout_tuning') is not True):
        raise PermissionError('Global E1-E9 approval incomplete')
    # Release is a *researcher attestation*, not an independent external certificate.
    return r


def _job_dir(folder,job):
    return folder/'jobs'/job['job_id']


def status(repo,folder):
    repo=Path(repo).resolve();folder=base.resolve(repo,folder)
    plan=fullmap.check(repo,folder)
    counts=Counter();problems=[];reserved=0
    for job in plan['jobs']:
        d=_job_dir(folder,job)
        started=d/'STARTED.json';done=d/'COMPLETED.json';err=d/'ERROR.json'
        if started.exists():
            try:
                data=base.load(started)
                if data.get('job_id')!=job['job_id'] or data.get('plan_sha256')!=plan['plan_sha256']:
                    raise ValueError('Started identity mismatch')
                reserved+=int(job['logical_reservation'])
            except Exception:
                counts['corrupt']+=1;problems.append(job['job_id']);continue
        if done.exists():
            try:
                if not started.is_file() or err.exists():raise ValueError('Invalid completed state')
                obj=base.load(done)
                if obj.get('job_id')!=job['job_id'] or obj.get('plan_sha256')!=plan['plan_sha256']:
                    raise ValueError('Completion identity mismatch')
                files=obj.get('sha256')
                if not isinstance(files,dict) or not files:raise ValueError('Missing artifact hashes')
                for rel,h in files.items():
                    pp=base.resolve(d,rel,True)
                    if base.sha(pp)!=h:raise ValueError('Artifact changed')
                counts['completed']+=1
            except Exception:
                counts['corrupt']+=1;problems.append(job['job_id'])
        elif started.exists() or err.exists() or d.exists():
            counts['uncertain_or_failed']+=1;problems.append(job['job_id'])
        else:counts['pending']+=1
    return {'schema':SCHEMA,'plan_sha256':plan['plan_sha256'],'jobs':len(plan['jobs']),
       'counts':dict(counts),'problems':problems,'cumulative_logical_reservations':reserved,
       'e9_test_executed':counts.get('completed',0)>0,'main_ready':False,
       'global_release_required':True,'provenance':'Holdout evaluation; outcomes are not a development tuning set'}


def run_one(repo,folder,*,release_path=None,allow_api=False,ack_no_hard_usd_cap=False,
            max_cumulative_logical_calls=0,timeout_s=1200,executor=None):
    repo=Path(repo).resolve();folder=base.resolve(repo,folder)
    plan=fullmap.check(repo,folder)
    # Approval must be checked before ANY evaluation or job output.
    release_valid(repo,plan,release_path)
    if not allow_api or not ack_no_hard_usd_cap:
        raise PermissionError('Explicit remote API and unknown retry/USD exposure acknowledgments required')
    if type(max_cumulative_logical_calls) is not int or max_cumulative_logical_calls<0 or timeout_s<1:
        raise ValueError('Invalid runtime budget')
    s=status(repo,folder)
    if s['problems']:raise ValueError('Uncertain/failed/corrupt job: reconcile manually, never auto retry')
    todo=[j for j in plan['jobs'] if not (_job_dir(folder,j)/'COMPLETED.json').exists()]
    if not todo:return {'completed_this_call':0,**s}
    j=todo[0]
    if s['cumulative_logical_reservations']+j['logical_reservation']>max_cumulative_logical_calls:
        raise PermissionError('Cumulative logical budget would be exceeded')
    dest=_job_dir(folder,j)
    if dest.exists():raise ValueError('Non-empty/foreign job directory')
    dest.mkdir(parents=True,exist_ok=False)
    base.new_file(dest/'STARTED.json',{'schema':SCHEMA,'job_id':j['job_id'],
       'plan_sha256':plan['plan_sha256'],'logical_reservation':j['logical_reservation'],
       'actual_http_attempts_may_exceed_logical_budget':True,
       'uncertain_requests_must_not_be_automatically_retried':True})
    cmd=[sys.executable,'-B',str(repo/'tools/p5_fullmap_official_job.py'),
         '--repo',str(repo),'--plan-dir',str(folder),'--job-id',j['job_id'],
         '--output-dir',str(dest/'native'), '--global-release',str(base.resolve(repo,release_path,True))]
    try:
        if executor is None:
            result=subprocess.run(cmd,cwd=repo,capture_output=True,text=True,timeout=timeout_s,check=False)
        else:result=executor(cmd,repo,dest)
        if result.returncode:
            raise RuntimeError('Native child failed; request state may be unknown')
        summary=base.load(dest/'native'/'summary.json')
        if summary.get('job_id')!=j['job_id'] or summary.get('experiment')!=j['identity']['experiment']:
            raise ValueError('Wrong child record identity')
        logical=summary.get('logical_calls')
        if not isinstance(logical,int) or not 0<=logical<=j['logical_reservation']:
            raise ValueError('Invalid child logical request count')
        if summary.get('actual_vlm_used') is True and not summary.get('provider_responses',0):
            raise ValueError('VLM acceptance without provider response')
        files={base.relative(dest,p):base.sha(p) for p in (dest/'native').rglob('*') if p.is_file()}
        if 'native/summary.json' not in files or not any(x.endswith('record.json') for x in files):
            raise ValueError('Missing native records')
        base.new_file(dest/'COMPLETED.json',{'schema':SCHEMA,'job_id':j['job_id'],
           'plan_sha256':plan['plan_sha256'],'sha256':files,
           'outcome':{'native_status':summary.get('native_status'),'success':summary.get('success'),
             'fallback_used':summary.get('fallback_used'),
             'actual_vlm_used':summary.get('actual_vlm_used'),
             'logical_calls':logical,'http_attempts':summary.get('http_attempts'),
             'input_tokens':summary.get('input_tokens'),'output_tokens':summary.get('output_tokens'),
             'usd_cost':None}})
    except Exception as exc:
        base.new_file(dest/'ERROR.json',{'schema':SCHEMA,'job_id':j['job_id'],
           'error_class':type(exc).__name__,'automatic_retry_allowed':False,
           'remote_billing_state':'unknown'})
        raise
    return {'completed_this_call':1,'job_id':j['job_id'],**status(repo,folder)}


def report(repo,folder):
    repo=Path(repo).resolve();folder=base.resolve(repo,folder)
    s=status(repo,folder);p=fullmap.check(repo,folder)
    counts=Counter();missing_tokens=0;missing_http=0;missing_cost=0
    for j in p['jobs']:
        f=_job_dir(folder,j)/'COMPLETED.json'
        if not f.is_file():continue
        o=base.load(f)['outcome'];exp=j['identity']['experiment']
        counts[exp]+=1
        missing_tokens+=o.get('input_tokens') is None or o.get('output_tokens') is None
        missing_http+=o.get('http_attempts') is None
        missing_cost+=o.get('usd_cost') is None
    return {'schema':SCHEMA,'scope':'HELDOUT_RESULTS_NOT_FOR_TUNING',
      'jobs_completed_by_experiment':dict(counts),'total_jobs':s['jobs'],
      'completed':s['counts'].get('completed',0),'problems':s['problems'],
      'missing_http_attempts':missing_http,'missing_token_usage':missing_tokens,
      'missing_verified_usd_cost':missing_cost,
      'scientific_independence_unit':'map_sha256 cluster (6 Street maps), not 24 independent maps',
      'e9_method_claims_require_global_protocol':True,'main_ready':False}
