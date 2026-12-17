"""Immutable per-case Phase 5 record envelope and metric completeness validation.

Intended for future approved runners; not retroactively inferred from P3/P4 pilot JSON.
All measured fields need evidence. Absent fields are missing/not_applicable, never zero.
"""
from __future__ import annotations
import json
import math
import os
from pathlib import Path
from typing import Any
from src.experiments.main_benchmark_protocol import METRICS, METRIC_STATUS, VERSION, canonical_hash, file_sha256

REQUIRED_KEYS=('experiment_id','case_id','protocol_id','split','dataset','map_id','map_family',
  'map_sha256','scenario_id','scenario_sha256','seed','observation_mode','robot_profile')
ALL_FIELDS={f for fields in METRICS.values() for f in fields}


def new_record(metadata:dict, *, metrics:dict, not_applicable:set[str]|None=None, provenance:dict|None=None)->dict:
    """Produce explicit status for every metric; never silently coerce failures or missing as 0.

    ``metrics`` items may be raw values or {'value':..., 'state':'observed'|'missing'|...}.
    """
    if not isinstance(metadata,dict) or not isinstance(metrics,dict):raise TypeError('metadata and metrics must be dicts')
    missing=[k for k in REQUIRED_KEYS if metadata.get(k) in (None,'')]
    if missing:raise ValueError('metadata missing: '+', '.join(missing))
    na=not_applicable or set()
    if set(metrics)-ALL_FIELDS:raise ValueError('unknown metric fields: '+str(sorted(set(metrics)-ALL_FIELDS)))
    if na-ALL_FIELDS:raise ValueError('unknown not-applicable fields')
    measurements={}
    for group,fields in METRICS.items():
        for f in fields:
            if f in metrics:
                val=metrics[f]
                if isinstance(val,dict) and 'state' in val:
                    item={'state':val['state'],'value':val.get('value')}
                else:item={'state':'observed','value':val}
            elif f in metadata and metadata[f] is not None:
                item={'state':'observed','value':metadata[f]}
            elif f in na:item={'state':'not_applicable','value':None}
            else:item={'state':'missing','value':None}
            _check_metric(f,item)
            measurements[f]=item
    core={'record_schema':VERSION+'_record_v1','metadata':metadata,'measurements':measurements,
          'provenance':provenance or {}}
    core['record_hash']=canonical_hash(core)
    return core


def _check_metric(name:str,item:dict)->None:
    if item['state'] not in METRIC_STATUS:raise ValueError(f'{name} invalid state')
    value=item.get('value')
    if item['state']=='observed':
        if value is None:raise ValueError(f'{name} observed value cannot be null')
        if isinstance(value,float) and not math.isfinite(value):raise ValueError(f'{name} cannot be nonfinite')
    elif value is not None:raise ValueError(f'{name} must be null unless observed')


def audit_record(record:dict)->dict:
    issues=[]
    if record.get('record_schema')!=VERSION+'_record_v1':issues.append('wrong record schema')
    fields=record.get('measurements')
    if not isinstance(fields,dict):return {'pass':False,'issues':['measurements missing']}
    for f in ALL_FIELDS:
        if f not in fields:issues.append('missing metric entry: '+f)
        else:
            try:_check_metric(f,fields[f])
            except (ValueError,TypeError,KeyError) as ex:issues.append(str(ex))
    if set(fields)-ALL_FIELDS:issues.append('unexpected metric fields')
    expected=canonical_hash({k:v for k,v in record.items() if k!='record_hash'})
    if record.get('record_hash')!=expected:issues.append('record changed after hash')
    statuses={k:sum(v['state']==k for v in fields.values() if isinstance(v,dict)) for k in METRIC_STATUS}
    return {'pass':not issues,'issues':issues,'metric_status_counts':statuses}


def write_record_once(records_dir:Path,record:dict)->Path:
    check=audit_record(record)
    if not check['pass']:raise ValueError('record audit failed: '+'; '.join(check['issues'][:5]))
    case=str(record['metadata']['case_id'])
    if not case or any(ch not in 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_' for ch in case):
        raise ValueError('unsafe case id')
    # One file per scientific identity, atomic create/exclusive, never overwrite old results.
    dst=records_dir/(case+'__'+record['record_hash'][:16]+'.json')
    records_dir.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False).encode('utf-8')
    with dst.open('xb') as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    return dst


def inspect_records_dir(folder:Path)->dict:
    files=sorted(folder.glob('*.json')) if folder.is_dir() else []
    summary={'files':len(files),'valid':0,'invalid':[],'metric_states':{s:0 for s in METRIC_STATUS}}
    ids={}
    for p in files:
        try:
            rec=json.loads(p.read_text(encoding='utf-8'))
            check=audit_record(rec)
            if not check['pass']:raise ValueError('; '.join(check['issues'][:4]))
            key=(rec['metadata']['experiment_id'],rec['metadata']['case_id'],
                rec['metadata'].get('model_alias'),rec['metadata'].get('prompt_id'),
                rec['metadata'].get('planner_seed'),rec['metadata'].get('vlm_repeat'))
            if key in ids:raise ValueError(f'duplicate scientific identity with {ids[key]}')
            ids[key]=p.name;summary['valid']+=1
            for s,n in check['metric_status_counts'].items():summary['metric_states'][s]+=n
        except Exception as ex:
            summary['invalid'].append({'file':p.name,'error_class':type(ex).__name__,
                                       'message':str(ex)[:180]})
    summary['pass']=not summary['invalid']
    return summary
