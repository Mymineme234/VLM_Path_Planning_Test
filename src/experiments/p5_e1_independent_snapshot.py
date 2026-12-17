"""Build a **sealed data-only** PathEval test snapshot before official E1 evaluation.

This intentionally does not execute prompts, score models or approve a test run.
PathEval labels/descriptors are not exported; they are only fingerprinted to
catch changes in the underlying annotation during later evaluation.
"""
from __future__ import annotations
import hashlib
import io
import json
import os
from pathlib import Path
import shutil

SCHEMA = 'p5_e1_patheval_independent_snapshot_v1'


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def select_indices(dataset, *, count, seed, excluded):
    if type(count) is not int or count < 1 or type(seed) is not int or seed < 0:
        raise ValueError('Positive count and nonnegative integer seed required')
    excluded = set(excluded)
    if any(type(x) is not int or x < 0 for x in excluded):
        raise ValueError('Excluded indices must be nonnegative integers')
    # Rank using only public ID + index, NEVER reference labels, answers, image pixels.
    candidates=[]; ids=set()
    for i in range(len(dataset)):
        item=dataset.get_evaluation_record(i)['prompt_input']
        sample_id=str(item['sample_id'])
        if not sample_id or sample_id in ids:
            raise ValueError('Missing or duplicate public PathEval sample ID')
        ids.add(sample_id)
        if i not in excluded:
            rank=hashlib.sha256(f'P5-E1-TEST|{seed}|{sample_id}|{i}'.encode()).hexdigest()
            candidates.append((rank, i, sample_id))
    if count > len(candidates):
        raise ValueError('Requested more test samples than available eligible indices')
    return [(i, sample_id) for _, i, sample_id in sorted(candidates)[:count]]


def pixel_digest(image):
    image=image.convert('RGB')
    h=hashlib.sha256()
    h.update(canonical({'width':image.width,'height':image.height,'mode':'RGB'}))
    h.update(image.tobytes())
    return h.hexdigest()


def _get_image(dataset, index, *, image_root=None, allow_download=False):
    from src.experiments.patheval_pilot import load_sample
    _, image = load_sample(dataset, index, image_root=image_root,
                           allow_adapter_remote=allow_download)
    return image.convert('RGB')


def build_snapshot(dataset, repo, output_dir, *, count=40, seed=42, excluded=(0,1,2,3,4),
                   image_root=None, allow_image_download=False, image_loader=None):
    repo=Path(repo).resolve(); out=Path(output_dir)
    out=(out if out.is_absolute() else repo/out).resolve()
    if not out.is_relative_to(repo):
        raise ValueError('Snapshot path must stay inside repo')
    if out.exists():
        raise FileExistsError('Snapshot must never overwrite an existing artifact: '+str(out))
    stage=out.with_name('.'+out.name+'.partial')
    if stage.exists():
        raise FileExistsError('Staging path exists; inspect before manual cleanup: '+str(stage))
    chosen=select_indices(dataset,count=count,seed=seed,excluded=excluded)
    stage.mkdir(parents=True,exist_ok=False)
    try:
        (stage/'images').mkdir()
        samples=[]
        for index,sample_id in chosen:
            row=dataset.get_evaluation_record(index)
            public=row['prompt_input']; reference=row['reference']
            if str(public['sample_id']) != sample_id:
                raise ValueError('PathEval sample identity changed during snapshot')
            image=(image_loader(dataset,index) if image_loader else _get_image(dataset,index,
                     image_root=image_root,allow_download=allow_image_download))
            image=image.convert('RGB')
            image_path=stage/'images'/f'index_{index:06d}.png'
            image.save(image_path, format='PNG')
            source_path=public.get('image_path')
            samples.append({'sample_index':index,'sample_id':sample_id,
                            'scenario':public.get('scenario'),
                            'source_image_annotation': source_path if isinstance(source_path,str) else 'embedded_or_non_string',
                            'image_file':'images/'+image_path.name,
                            'image_file_sha256':file_sha(image_path),
                            'image_pixels_sha256':pixel_digest(image),
                            # Hash only: answers/descriptors are never put into image-only prompts or manifest.
                            'private_reference_sha256':digest(reference)})
        payload={'schema':SCHEMA,'purpose':'E1_SEALED_TEST_INPUTS_NOT_EVALUATION',
                 'dataset':'maghzal/PathEval','subset':'2D','split':'test',
                 'rows_in_test_split':len(dataset),'selection_rule':'sha256(P5-E1-TEST|seed|sample_id|index)',
                 'seed':seed,'excluded_indices':sorted(set(excluded)), 'count':count,
                 'dataset_fingerprint_unverified_revision':str(getattr(getattr(dataset,'data',None),'_fingerprint','')),
                 'builder_source_sha256':file_sha(Path(__file__)),
                 'samples':samples, 'ground_truth_exported':False,
                 'provider_calls':0,'test_evaluated':False,
                 'independence_attestation':'PENDING_RESEARCHER_REVIEW',
                 'scientific_test_certified':False,'official_main_ready':False,
                 'limitations':['Selection excludes only explicitly listed prior-use indices; check all historical test use',
                                'HuggingFace adapter has no immutable revision pin; stored image bytes and reference hashes must be checked at evaluation',
                                'Snapshot manifest does not include private labels; score with verified original annotations only',
                                'This is data acquisition, not E1 E2-E9 approval']}
        payload['manifest_sha256']=digest(payload)
        with (stage/'MANIFEST.json').open('x',encoding='utf-8') as f:
            json.dump(payload,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write('\n');f.flush();os.fsync(f.fileno())
        os.replace(stage,out)
    except BaseException:
        shutil.rmtree(stage,ignore_errors=True)
        raise
    return {'schema':SCHEMA,'created':True,'samples':count,'excluded_indices':sorted(set(excluded)),
            'manifest_sha256':payload['manifest_sha256'],'provider_calls':0,
            'test_evaluated':False,'scientific_test_certified':False,
            'output_dir':str(out)}


def verify_snapshot(repo, output_dir):
    repo=Path(repo).resolve();out=Path(output_dir)
    out=(out if out.is_absolute() else repo/out).resolve()
    if not out.is_relative_to(repo):raise ValueError('Path escapes repo')
    data=json.loads((out/'MANIFEST.json').read_text(encoding='utf-8'))
    if data.get('schema')!=SCHEMA or data.get('manifest_sha256') != digest({k:v for k,v in data.items() if k!='manifest_sha256'}):
        raise ValueError('Snapshot manifest is malformed or modified')
    if (data.get('split')!='test' or data.get('ground_truth_exported') is not False
        or data.get('scientific_test_certified') is not False or data.get('test_evaluated') is not False):
        raise ValueError('Invalid scientific/holdout status')
    if file_sha(Path(__file__))!=data.get('builder_source_sha256'):
        raise ValueError('Snapshot builder code changed since freeze')
    samples=data['samples']
    if len(samples)!=data['count'] or len({s['sample_id'] for s in samples})!=len(samples):
        raise ValueError('Inconsistent sample identity/count')
    for s in samples:
        path=(out/s['image_file']).resolve()
        if not path.is_relative_to(out) or not path.is_file() or file_sha(path)!=s['image_file_sha256']:
            raise ValueError('Missing/modified image: '+str(s['sample_index']))
        from PIL import Image
        with Image.open(path) as image:
            if pixel_digest(image)!=s['image_pixels_sha256']:
                raise ValueError('Modified image pixels: '+str(s['sample_index']))
    return {'schema':SCHEMA,'pass':True,'samples':len(samples),
            'manifest_sha256':data['manifest_sha256'],
            'provider_calls':0,'test_evaluated':False,
            'scientific_test_certified':False,'official_main_ready':False}
