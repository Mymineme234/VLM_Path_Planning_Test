"""Read-only descriptive analysis across P5 E1-E4 gateway + existing P5.4 E5-E7.

Does not mix PathEval accuracy with navigation success, does not certify E9,
and does not infer missing token/HTTP/USD fields as zeros.
"""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import hashlib
import json


def _json(p):return json.loads(Path(p).read_text(encoding='utf-8'))

def _sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def observed(record,key):
    cell=(record.get('measurements') or {}).get(key, {})
    return cell.get('value') if cell.get('state')=='observed' else None


def normalized_rows(folder):
    folder=Path(folder)
    plan=_json(folder/'plan.json');schema=plan.get('schema')
    if schema not in ('p5_e1e4_development_gateway_v1','p5_main_runner_v1_0'):
        raise ValueError('Unknown plan schema')
    rows=[]
    for job in plan['jobs']:
        base=folder/'jobs'/job['job_id'];done=base/'COMPLETED.json'
        if not done.is_file():continue
        d=_json(done);record=base/'record.json'
        if schema=='p5_e1e4_development_gateway_v1':
            for name,hashvalue in d.get('file_sha256',{}).items():
                p=base/name
                if not p.is_file() or _sha(p)!=hashvalue:raise ValueError('Gateway artifact mismatch')
            if not record.is_file():raise ValueError('Missing completed record')
            r=_json(record)
            row={**r,'plan_schema':schema, 'plan_dir':str(folder),
                 'map_family':job['case'].get('map_family'), 'dataset':job['case'].get('dataset','patheval')}
            rows.append(row)
        else:
            if _sha(record)!=d['record_file_sha256']:raise ValueError('P5.4 record SHA mismatch')
            r=_json(record);meta=r['metadata'];identity=job['identity']
            row={'plan_schema':schema,'plan_dir':str(folder), 'job_id':job['job_id'],
                'experiment':meta['experiment_id'],'model_alias':meta.get('model_alias'),
                'prompt_id':meta.get('prompt_id'),'sample_id':meta.get('scenario_id'),
                'map_id':meta.get('map_id'), 'map_family':meta.get('map_family'),
                'dataset':meta.get('dataset'), 'split':meta.get('split'),
                'planner_seed':identity.get('planner_seed'), 'vlm_repeat':identity.get('vlm_repeat'),
                'success':observed(r,'success'), 'status':observed(r,'failure_reason'),
                'actual_vlm_used':observed(r,'actual_vlm_used'),
                'fallback_used':observed(r,'fallback_used'),
                'logical_calls':observed(r,'logical_calls'),
                'http_attempts':observed(r,'http_attempts'),
                'input_tokens':observed(r,'input_tokens'),
                'output_tokens':observed(r,'output_tokens'),
                'latency_s':observed(r,'vlm_latency_s'),
                'end_to_end_time_s':observed(r,'end_to_end_time_s'),
                'path_length':observed(r,'path_length'), 'executed_distance':observed(r,'executed_distance'),
                'scientific_main_result':False}
            rows.append(row)
    return rows


def analyze(folders):
    rows=[];ids=set()
    for folder in folders:
        for r in normalized_rows(folder):
            key=(r['plan_dir'],r['job_id'])
            if key in ids:raise ValueError('Duplicate job: '+str(key))
            ids.add(key);rows.append(r)
    grouped=defaultdict(list)
    for r in rows:
        key=(r['experiment'],r.get('model_alias'),r.get('prompt_id'),r.get('map_family'))
        grouped[key].append(r)
    groups=[]
    for key,items in sorted(grouped.items(),key=lambda x:repr(x[0])):
        exp,model,prompt,family=key
        if exp=='E1':
            denomin=[r for r in items if r.get('accuracy_denominator') is True]
            correct=sum(r.get('status')=='CORRECT' for r in denomin)
            data={'sampled':len(items),'scorable':len(denomin),'correct':correct,
                  'accuracy':correct/len(denomin) if denomin else None,
                  'invalid_response':sum(r.get('status')=='INVALID_RESPONSE' for r in items),
                  'nonscorable':len(items)-len(denomin)}
        else:
            valid=[r for r in items if isinstance(r.get('success'),bool)]
            data={'sampled':len(items),'scorable':len(valid),
                  'successes':sum(r['success'] is True for r in valid),
                  'success_rate':sum(r['success'] is True for r in valid)/len(valid) if valid else None,
                  'actual_vlm_used_cases':sum(r.get('actual_vlm_used') is True for r in items),
                  'fallback_cases':sum(r.get('fallback_used') is True for r in items)}
        groups.append({'experiment':exp,'model_alias':model,'prompt_id':prompt,
                       'map_family':family,**data})
    missing={k:sum(r.get(k) is None for r in rows) for k in
             ('http_attempts','input_tokens','output_tokens','latency_s','end_to_end_time_s')}
    # Only compare paths within the same native record when both guided and
    # baseline succeeded AND attribution identifies an accepted VLM contribution.
    paired=[]
    for r in rows:
        if r['experiment'] not in ('E2','E3','E4'):continue
        if r.get('success') is not True or r.get('actual_vlm_used') is not True or r.get('fallback_used') is True:
            continue
        if r.get('baseline_success') is True and isinstance(r.get('path_length'),(int,float)) and isinstance(r.get('baseline_path_length'),(int,float)):
            paired.append({'job_id':r['job_id'],'experiment':r['experiment'],
                           'sample_id':r.get('sample_id'),
                           'guided_minus_baseline_path_length':r['path_length']-r['baseline_path_length']})
    return {'schema':'p5_unified_dev_analysis_v1','scope':'DEVELOPMENT_DESCRIPTIVE_ONLY',
            'job_count':len(rows),'groups':groups,'paired_both_success_and_vlm_applied':paired,
            'missing_fields':missing,'main_ready':False,
            'notes':['E1 PathEval accuracy is distinct from E2-E7 navigation success.',
              'E8 model/prompt comparisons are descriptive, not causal or held-out inference.',
              'E9 is unverified; no independent-test generalization claim is allowed.',
              'Missing HTTP attempts/tokens/cost are not treated as zero.',
              'No independent map-cluster uncertainty is calculated here.']}
