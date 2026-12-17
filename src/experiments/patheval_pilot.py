"""Phase 1 PathEval runner: resume, request budget, no reference leakage."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import re
import sqlite3
import time
from dataclasses import asdict
from io import BytesIO
from pathlib import Path
from typing import Any
from PIL import Image
import yaml
from src.vlm.api_client import ModelRegistry
from src.vlm.backends.http_api import VLMAPIError
from src.vlm.schemas import VLMRequest, VLMResponse
from src.vlm.parser import parse_path_choice, reference_label
from src.vlm.prompt_manager import PromptManager
from src.rendering.vlm_renderer import image_to_png, synthetic_demo_image


def _dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':'))


def sha(obj):
    return hashlib.sha256(_dump(obj).encode('utf8')).hexdigest()


def open_database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('''CREATE TABLE IF NOT EXISTS responses(
         request_hash TEXT PRIMARY KEY, response_json TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
    db.execute('''CREATE TABLE IF NOT EXISTS results(
         run_id TEXT PRIMARY KEY, record_json TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
    db.commit()
    return db


def safe_public_response(response: VLMResponse, *, save_text=False):
    d = response.public_dict()
    if not save_text:
        d['text'] = None
    return d


def _safe_api_error_metadata(exc):
    """Conservative metadata extraction across Jupyter module reloads.

    A running notebook may hold a VLMAPIError class from an older module version.
    Avoid relying only on exception identity; do not persist exception str() or
    HTTP request payloads/headers. Caller must check the class name first.
    """
    reason = getattr(exc, 'reason', None)
    if not isinstance(reason, str) or not re.fullmatch(r'[a-zA-Z0-9_:-]{1,80}', reason):
        reason = 'legacy_vlm_api_error'
    status = getattr(exc, 'status_code', None)
    if type(status) is not int or not 100 <= status <= 599:
        status = None
    provider_code = getattr(exc, 'provider_code', None)
    if not isinstance(provider_code, (str, int)):
        provider_code = None
    else:
        provider_code = str(provider_code)[:60]
    provider_message = getattr(exc, 'provider_message', None)
    if isinstance(provider_message, str):
        for var in ('GEMINI_API_KEY', 'ZAI_API_KEY', 'GROQ_API_KEY', 'OPENROUTER_API_KEY', 'HF_TOKEN'):
            secret = os.environ.get(var, '')
            if secret:
                provider_message = provider_message.replace(secret, '[REDACTED]')
        provider_message = re.sub(r'(?i)bearer\s+\S+', 'Bearer [REDACTED]', provider_message)
        provider_message = re.sub(r'(?i)(api[_ -]?key|token|authorization)\s*[:=]\s*\S+', r'\1=[REDACTED]', provider_message)
        provider_message = provider_message[:240]
    else:
        provider_message = None
    attempts = getattr(exc, 'attempts', 0)
    if type(attempts) is not int or not 0 <= attempts <= 100:
        attempts = 0
    return {'error_type': reason, 'http_status': status, 'provider_error_code': provider_code,
            'provider_error_message': provider_message, 'http_attempts': attempts,
            'exception_module': type(exc).__module__}


def _record(db, run_id, obj):
    db.execute('INSERT OR REPLACE INTO results(run_id,record_json) VALUES (?,?)',
               (run_id, _dump(obj)))
    db.commit()


def load_sample(dataset, index: int, *, image_root=None, allow_adapter_remote=True):
    """Load only valid image assets. Never guess filenames from unrelated samples."""
    record = dataset.get_evaluation_record(index)
    metadata = record['prompt_input']
    image_field = metadata['image_path']
    image = None
    if isinstance(image_field, Image.Image):
        image = image_field.copy()
    elif isinstance(image_field, dict) and image_field.get('bytes'):
        image = Image.open(BytesIO(image_field['bytes']))
    elif image_root and isinstance(image_field, str):
        root = Path(image_root).resolve()
        candidate = (root / image_field).resolve()
        if candidate != root and root in candidate.parents and candidate.is_file():
            image = Image.open(candidate)
    if image is None and (allow_adapter_remote or isinstance(dataset, DemoDataset)):
        image = dataset.get_image(index, strict=True)
    if image is None:
        raise FileNotFoundError(f'PathEval image missing: {image_field!r}')
    return record, image.convert('RGB')


class DemoDataset:
    def __len__(self): return 2
    def get_evaluation_record(self, index):
        return {'prompt_input': {'sample_id':f'demo_{index}',
                'scenario':'Choose a suitable route around obstacles. [SYNTHETIC DEMO, NOT PATHEVAL]',
                'image_path':'synthetic'},
                'reference':{'ground_truth':'Path 1' if index == 0 else 'Path 2',
                             'path_1_descriptors':{},'path_2_descriptors':{}}}
    def get_image(self,index,strict=True): return synthetic_demo_image(index+1)


def run_pilot(repo_root: Path, *, config_path=None, models_path=None, prompts_path=None,
              demo=False, allow_api=False, max_requests=None) -> dict:
    repo_root = Path(repo_root).resolve()
    config_path = Path(config_path) if config_path else repo_root/'configs/vlm_benchmark.yaml'
    models_path = Path(models_path) if models_path else repo_root/'configs/models.yaml'
    prompts_path = Path(prompts_path) if prompts_path else repo_root/'configs/prompts.yaml'
    cfg = yaml.safe_load(config_path.read_text(encoding='utf8'))['experiment']
    if cfg.get('revision_tag'):
        raise ValueError('Dataset revision pin is not supported by the current PathEval adapter; leave revision_tag empty')
    registry = ModelRegistry(models_path)
    prompts = PromptManager(prompts_path)
    out = Path(cfg.get('output_dir','results/vlm_benchmark/phase1'))
    if not out.is_absolute(): out = repo_root/out
    if demo: out = out / 'synthetic_demo'
    budget = max(0, int(cfg['max_requests']))
    if max_requests is not None: budget = min(budget, max(0,int(max_requests)))
    db = open_database(out/'pilot.sqlite3')
    summary = {'completed':0,'correct':0,'wrong':0,'invalid':0,'missing_image':0,
               'api_errors':0,'cached':0,'api_requests':0,'skipped_budget':0,
               'skipped_existing':0,'missing_model':0,'http_attempts':0}
    if demo:
        dataset = DemoDataset()
        indices = range(2)
    else:
        try:
            from src.datasets.adapters.patheval import PathEvalDataset
        except ImportError as exc:
            raise RuntimeError('PathEvalDataset not importable from existing repo') from exc
        dataset = PathEvalDataset(split=cfg.get('split','test'), subset=cfg.get('subset','2D'),
                                  root=repo_root/'data/external/patheval')
        indices=cfg.get('indices', [0,1,2])
    refs=[]
    for index in indices:
        if index < 0 or index >= len(dataset):
            raise IndexError(f'Index {index} outside dataset')
    try:
        for index in indices:
            for alias in cfg['models']:
                for prompt_id in cfg['prompts']:
                    run_id=sha({'dataset':'demo' if demo else 'patheval','subset':cfg.get('subset'),
                        'split':cfg.get('split'), 'revision':cfg.get('revision_tag',''),
                        'index':index,'model':alias,'prompt_id':prompt_id,
                        'prompt_config_sha':hashlib.sha256(prompts_path.read_bytes()).hexdigest(),
                        'model_config_sha':hashlib.sha256(models_path.read_bytes()).hexdigest()})
                    existing=db.execute('SELECT record_json FROM results WHERE run_id=?',(run_id,)).fetchone()
                    if existing and json.loads(existing[0]).get('status') in ('CORRECT','WRONG','INVALID_RESPONSE'):
                        summary['skipped_existing']+=1
                        continue
                    error_stage = 'create_client'
                    try:
                        client = registry.create(alias)
                        if client.provider != 'mock' and not allow_api:
                            raise PermissionError('real_api_requires_--allow-api')
                        error_stage = 'load_image'
                        metadata, image = load_sample(dataset,index,
                            image_root=cfg.get('image_root'),allow_adapter_remote=not demo)
                        prompt_in, reference=metadata['prompt_input'],metadata['reference']
                        requires_descriptors=bool(prompts.prompts[prompt_id].get('requires_descriptors',False))
                        if requires_descriptors and not cfg.get('allow_descriptor_assisted',False):
                            raise PermissionError('descriptor_ablation_not_enabled')
                        error_stage = 'render_prompt'
                        prompt = prompts.render(prompt_id, prompt_in,
                            descriptors={'path_1_descriptors':reference.get('path_1_descriptors',{}),
                                         'path_2_descriptors':reference.get('path_2_descriptors',{})} if requires_descriptors else None,
                            allow_descriptors=bool(cfg.get('allow_descriptor_assisted',False)))
                        error_stage = 'encode_image'
                        png=image_to_png(image, max_side=int(registry.defaults.get('max_image_side',1600)))
                        image_sha=hashlib.sha256(png).hexdigest()
                        request=VLMRequest(alias,prompt.system,prompt.user,png,
                               float(registry.defaults.get('temperature',0)),
                               int(registry.defaults.get('max_output_tokens',320)))
                        error_stage = 'build_request'
                        model_spec=registry.models[alias]
                        req_hash=sha({'model_alias':alias,'provider':client.provider,
                            'model_id':client.model_id,'api_base':model_spec.get('base_url'),
                            'system':prompt.system,'user':prompt.user,'image_sha':image_sha,
                            'temperature':request.temperature,'max_output_tokens':request.max_output_tokens})
                        cached=db.execute('SELECT response_json FROM responses WHERE request_hash=?',(req_hash,)).fetchone() if cfg.get('request_cache',True) else None
                        if cached:
                            resp=VLMResponse(**json.loads(cached[0]));summary['cached']+=1
                        else:
                            if summary['api_requests'] >= budget:
                                summary['skipped_budget']+=1
                                continue
                            # Count request before network, including failed attempts.
                            summary['api_requests']+=1
                            try:
                                error_stage = 'generate_api'
                                resp=client.generate(request)
                            except VLMAPIError as exc:
                                summary['http_attempts']+=exc.attempts
                                raise
                            summary['http_attempts']+=resp.attempts
                            if cfg.get('request_cache',True):
                                db.execute('INSERT OR IGNORE INTO responses(request_hash,response_json) VALUES (?,?)',
                                           (req_hash,_dump(resp.public_dict())))
                                db.commit()
                        error_stage = 'parse_response'
                        parsed=parse_path_choice(resp.text)
                        truth=reference_label(reference['ground_truth'])
                        status='CORRECT' if parsed.valid and parsed.selected_path==truth else ('WRONG' if parsed.valid else 'INVALID_RESPONSE')
                        row={'run_id':run_id,'dataset':'synthetic_demo' if demo else 'patheval',
                             'subset':cfg.get('subset'),'split':cfg.get('split'),
                             'sample_id':prompt_in['sample_id'],'sample_index':index,
                             'model_alias':alias,'provider':resp.provider,'served_model_id':resp.model_id,
                             'prompt_id':prompt_id,'prompt_sha256':prompt.sha256,'image_sha256':image_sha,
                             'status':status,'prediction':parsed.selected_path,'reference':truth,
                             'parser_error':parsed.error,'latency_s':resp.latency_s,
                             'tokens_in':resp.input_tokens,'tokens_out':resp.output_tokens,
                             'tokens_total':resp.total_tokens,'attempts':resp.attempts,
                             'was_cached':bool(cached),
                             'response':safe_public_response(resp,save_text=bool(cfg.get('save_raw_responses',False))),
                             'experiment_version':'phase1.0'}
                        _record(db,run_id,row)
                        if cfg.get('save_input_images',False):
                            (out/'images').mkdir(parents=True,exist_ok=True)
                            (out/'images'/f'{image_sha}.png').write_bytes(png)
                        summary['completed']+=1
                        if status=='CORRECT':summary['correct']+=1
                        elif status=='WRONG':summary['wrong']+=1
                        else:summary['invalid']+=1
                    except (FileNotFoundError, OSError) as exc:
                        summary['missing_image']+=1
                        _record(db,run_id,{'run_id':run_id,'dataset':'synthetic_demo' if demo else 'patheval',
                           'subset':cfg.get('subset'),'split':cfg.get('split'),
                           'status':'IMAGE_UNAVAILABLE','sample_index':index,
                           'model_alias':alias,'prompt_id':prompt_id,'error_type':type(exc).__name__})
                    except (PermissionError, KeyError, ValueError) as exc:
                        summary['missing_model']+=1
                        _record(db,run_id,{'run_id':run_id,'dataset':'synthetic_demo' if demo else 'patheval',
                           'subset':cfg.get('subset'),'split':cfg.get('split'),
                           'status':'CONFIG_ERROR','sample_index':index,
                           'model_alias':alias,'prompt_id':prompt_id,
                           'error_type':type(exc).__name__})
                    except VLMAPIError as exc:
                        summary['api_errors']+=1
                        _record(db,run_id,{'run_id':run_id,'dataset':'synthetic_demo' if demo else 'patheval',
                           'subset':cfg.get('subset'),'split':cfg.get('split'),
                           'status':'API_ERROR','sample_index':index,
                           'model_alias':alias,'prompt_id':prompt_id,
                           'error_type':exc.reason,'http_status':exc.status_code,
                           'provider_error_code':exc.provider_code,
                           'provider_error_message':exc.provider_message,
                           'http_attempts':exc.attempts,'error_stage':error_stage,
                           'exception_module':type(exc).__module__})
                    except Exception as exc:
                        summary['api_errors']+=1
                        row = {'run_id':run_id,'dataset':'synthetic_demo' if demo else 'patheval',
                           'subset':cfg.get('subset'),'split':cfg.get('split'),
                           'status':'API_ERROR','sample_index':index,
                           'model_alias':alias,'prompt_id':prompt_id,
                           'error_stage':error_stage}
                        if type(exc).__name__ == 'VLMAPIError':
                            # Supports the old exception class held by an un-restarted notebook.
                            details = _safe_api_error_metadata(exc)
                            row.update(details)
                            summary['http_attempts'] += details['http_attempts']
                        else:
                            # Don't include arbitrary exception messages: some contain secrets.
                            row.update({'error_type':type(exc).__name__,
                                        'exception_module':type(exc).__module__})
                        _record(db,run_id,row)
        # Export results in deterministic ordering, including failures.
        import csv
        rows=[json.loads(v) for (v,) in db.execute('SELECT record_json FROM results ORDER BY run_id')]
        with (out/'records.jsonl').open('w',encoding='utf8') as fp:
            for row in rows: fp.write(_dump(row)+'\n')
        fields=['run_id','dataset','subset','split','sample_id','sample_index','model_alias',
                'provider','served_model_id','prompt_id','status','prediction','reference','latency_s',
                'tokens_in','tokens_out','tokens_total','attempts','was_cached','error_type',
                'http_status','provider_error_code','provider_error_message','http_attempts',
                'error_stage','exception_module']
        with (out/'results.csv').open('w',newline='',encoding='utf8') as fp:
            writer=csv.DictWriter(fp,fieldnames=fields,extrasaction='ignore')
            writer.writeheader()
            writer.writerows(rows)
        # Aggregate actual stored records, not only newly completed in this invocation.
        from collections import defaultdict
        agg=defaultdict(lambda:{'total':0,'valid':0,'correct':0,'invalid':0,'wrong':0})
        for row in rows:
            if row.get('status') in ('CORRECT','WRONG','INVALID_RESPONSE'):
                key=(row['model_alias'],row['prompt_id'])
                a=agg[key];a['total']+=1
                if row['status']!='INVALID_RESPONSE':a['valid']+=1
                if row['status']=='CORRECT':a['correct']+=1
                if row['status']=='WRONG':a['wrong']+=1
                if row['status']=='INVALID_RESPONSE':a['invalid']+=1
        scored=[]
        for (alias,prompt_id),a in sorted(agg.items()):
            scored.append({'model_alias':alias,'prompt_id':prompt_id,**a,
                'accuracy_all': a['correct']/a['total'],
                'accuracy_valid_only':a['correct']/a['valid'] if a['valid'] else None,
                'valid_response_rate':a['valid']/a['total']})
        (out/'summary.json').write_text(json.dumps({'run':summary,'scored':scored},indent=2,ensure_ascii=False),encoding='utf8')
        return {'run':summary,'scored':scored,'output_dir':str(out)}
    finally:
        db.close()


def main():
    parser=argparse.ArgumentParser(description='PathEval Phase-1 pilot (no real API without --allow-api)')
    parser.add_argument('--repo',type=Path,default=Path.cwd())
    parser.add_argument('--demo',action='store_true',help='Synthetic integration demo; NOT PathEval benchmark')
    parser.add_argument('--allow-api',action='store_true',help='Explicitly allow real API requests')
    parser.add_argument('--max-requests',type=int,default=None)
    args=parser.parse_args()
    print(json.dumps(run_pilot(args.repo,demo=args.demo,allow_api=args.allow_api,
                               max_requests=args.max_requests),indent=2,ensure_ascii=False))

if __name__=='__main__':main()
