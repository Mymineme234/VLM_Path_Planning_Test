"""P5.3 offline, evidence-first split / prompt ablation / E9 candidate protocol.

NO VLM/API call and NO main benchmark execution. All output is review-only.
Never promote a proposed map to an independent holdout based merely on a label.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any
import copy
import csv
import io
import hashlib
import json
import re

from src.experiments.main_benchmark_protocol import (
    canonical_hash, file_sha256, classify_map, validate_protocol, sample_evidence,
)

VERSION = 'p5_split_e8_e9_v1_0'
SPLITS = ('development','validation','candidate_test')
VALID_EXPERIMENTS = tuple(f'E{i}' for i in range(1,8))
# This is an explicit design mapping, NOT an assertion about the callable runner.
PROMPT_TASKS = {
 'E1': {'patheval_zero_shot_v1','structured_zero_shot_v1','criteria_guided_v1','descriptor_assisted_v1'},
 'E2': {'ranking_v1','ranking_criteria_v1'},
 'E3': {'subgoal_v1','subgoal_minimal_v1','subgoal_free_space_v2'},
 'E4': {'guided_sampling_v1','guided_sampling_minimal_v1'},
 'E5': {'planner_selection_direct_v1','planner_selection_criteria_v1'},
 'E6': set(),
 'E7': set(),
}
PLANNED_VARIANTS = {
 'E1': ['few_shot','two_stage'],
 'E2': ['weighted_task_criteria'],
 'E3': ['topology_guided'],
 'E4': ['feedback_guided','directional'],
 'E5': ['runtime_aware'],
 'E6': ['direct','goal_conditioned','history_aware','uncertainty_aware'],
 'E7': ['failure_feedback','constrained_revision'],
}
HISTORIC_SUSPECT_SLAM = {'fr079','intel','mit'}  # from repo audit / past Phase2 use
KNOWN_DEV_MAPS = {'maze-32-32-2','random-32-32-10'} # minimum, not exhaustive


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n').encode('utf-8')


def _relative(repo:Path,path:Path)->str:
    p=path.resolve()
    if not p.is_relative_to(repo.resolve()):
        raise ValueError('Path outside repository: '+str(path))
    return p.relative_to(repo.resolve()).as_posix()


def safe_file(repo:Path,path:Path)->Path:
    p=(repo/path).resolve()
    if not p.is_relative_to(repo.resolve()) or not p.is_file():
        raise ValueError('Missing/out-of-repo input '+str(path))
    return p


def parse_family_assignments(dev:str,val:str,test:str)->dict[str,str]:
    from src.experiments.main_benchmark_protocol import FAMILIES
    allowed=set(FAMILIES)-{'slam'}
    mapping={}
    for stage,raw in zip(SPLITS,(dev,val,test)):
        names=[x.strip() for x in raw.split(',') if x.strip()]
        if not names: raise ValueError(stage+' needs >=1 family')
        for n in names:
            if n not in allowed:raise ValueError('Unsupported family: '+n)
            if n in mapping:raise ValueError('Family assigned to multiple splits: '+n)
            mapping[n]=stage
    return mapping


def parse_slam_assignments(dev:str,val:str,test:str)->dict[str,str]:
    result={}
    for stage,raw in zip(SPLITS,(dev,val,test)):
        for seq in [x.strip() for x in raw.split(',') if x.strip()]:
            if not re.fullmatch('[A-Za-z0-9_-]+',seq): raise ValueError('Invalid SLAM sequence')
            if seq in result:raise ValueError('SLAM sequence in multiple splits')
            result[seq]=stage
    return result


def validate_candidates(repo:Path,cases:list[dict])->list[str]:
    problems=[];ids=set();split_by_map=defaultdict(set);split_by_family=defaultdict(set)
    moving_grid_cache={};slam_grid_cache={}
    for c in cases:
        cid=c.get('case_id');s=c.get('split')
        if not isinstance(cid,str) or not cid or cid in ids:problems.append('duplicate/empty case id: '+str(cid))
        ids.add(cid)
        if s not in SPLITS:problems.append('bad split: '+str(cid));continue
        split_by_map[c.get('map_sha256')].add(s)
        if c.get('dataset')=='movingai':split_by_family[c.get('map_family')].add(s)
        else:split_by_family['slam:'+str(c.get('sequence'))].add(s)
        mp=safe_file(repo,Path(c['map_path']))
        if c.get('map_sha256')!=file_sha256(mp):
            problems.append('map SHA mismatch: '+str(cid))
        if c.get('dataset')=='movingai':
            from src.experiments.main_benchmark_protocol import read_movingai_map
            if mp not in moving_grid_cache:
                moving_grid_cache[mp]=read_movingai_map(mp)
            grid,w,h=moving_grid_cache[mp]
            if c.get('map_family')!=classify_map(c['map_path'],'movingai'):
                problems.append('bad family: '+str(cid))
            want=canonical_hash({k:c[k] for k in ('map_sha256','start_xy','goal_xy','scenario_source','source_row_index')})
            if want!=c.get('scenario_sha256'):
                problems.append('scenario hash mismatch: '+str(cid))
            for k in ('start_xy','goal_xy'):
                x,y=c[k];ix,iy=int(x-.5),int(y-.5)
                if not (0<=ix<w and 0<=iy<h and [ix+.5,iy+.5]==[x,y] and grid[iy][ix] in '.GS'):
                    problems.append('invalid endpoint: '+str(cid))
        elif c.get('dataset')=='slam':
            import numpy as np
            if c.get('map_family')!='slam' or not c.get('sequence'):
                problems.append('bad SLAM metadata '+str(cid))
            if mp not in slam_grid_cache:
                grid=np.load(mp,allow_pickle=False)
                if grid.ndim!=2 or grid.dtype!=np.dtype('bool'):
                    problems.append('SLAM requires 2D boolean grid '+str(cid));continue
                slam_grid_cache[mp]=grid
            grid=slam_grid_cache[mp];h,w=grid.shape
            want=canonical_hash({k:c[k] for k in ('map_sha256','start_xy','goal_xy','generation')})
            if want!=c.get('scenario_sha256'):
                problems.append('SLAM scenario hash mismatch: '+str(cid))
            for key in ('start_xy','goal_xy'):
                x,y=c[key];ix,iy=int(x-.5),int(y-.5)
                if not (0<=ix<w and 0<=iy<h and [ix+.5,iy+.5]==[x,y] and bool(grid[iy,ix])):
                    problems.append('invalid SLAM endpoint: '+str(cid))
        else:
            problems.append('unknown dataset: '+str(cid))
    for key,val in split_by_map.items():
        if len(val)>1:problems.append('same map SHA appears in multiple splits: '+str(key))
    for key,val in split_by_family.items():
        if len(val)>1:problems.append('same family/sequence appears in multiple splits: '+str(key))
    return problems


def construct_cases(repo:Path,draft:dict,*,family_assign:dict,slam_assign:dict,
                    slam_cases_per_sequence:int,seed:int,min_slam_path:int,max_slam_path:int)->list[dict]:
    if not 0<=slam_cases_per_sequence<=25:raise ValueError('slam cases per sequence must be 0..25')
    # The P5.1 validator authenticates every input MovingAI map and scenario row.
    report=validate_protocol(repo,draft)
    if not report['pass']:raise ValueError('Invalid original P5.1 draft: '+str(report['issues'][:6]))
    cases=[]
    for raw in draft['cases']:
        fam=raw['map_family']
        if fam not in family_assign:continue
        c=copy.deepcopy(raw)
        c['split']=family_assign[fam]
        c['original_p5_1_proposed_split']=c.pop('proposed_split',None)
        c['source_protocol']='P5.1_MOVINGAI_DRAFT'
        cases.append(c)
    if slam_cases_per_sequence:
        import numpy as np
        from tools.p4_e6_make_manifest import select_scenarios
        for i,(seq,split) in enumerate(sorted(slam_assign.items())):
            matched=list((repo/'results/benchmark_v01/cache').glob(seq+'_free*_ds*.npy'))
            if len(matched)!=1:raise ValueError('Expected 1 processed bool grid for '+seq)
            mp=matched[0].resolve()
            grid=np.load(mp,allow_pickle=False)
            if grid.ndim!=2 or grid.dtype!=np.bool_:
                raise ValueError('SLAM must be processed boolean grid: '+seq)
            if grid.size>1_000_000 or grid.size==0:raise ValueError('SLAM grid size unsupported')
            positions=select_scenarios(grid,seed+1009*(i+1),slam_cases_per_sequence,min_slam_path,max_slam_path)
            rel=_relative(repo,mp);sha=file_sha256(mp)
            for idx,(a,b,dist) in enumerate(positions):
                core={'dataset':'slam','map_id':mp.stem,'map_family':'slam','sequence':seq,
                    'map_path':rel,'map_sha256':sha,'start_xy':[a[0]+.5,a[1]+.5],
                    'goal_xy':[b[0]+.5,b[1]+.5], 'offline_shortest_steps':int(dist),
                    'planner_seed':seed,'vlm_repeat':0,'split':split,'source_protocol':'P5.3_SLAM_OFFLINE_SELECTION',
                    'generation':{'seed':seed+1009*(i+1),'min_path':min_slam_path,'max_path':max_slam_path,
                                  'selection':'largest_four_connected_component_fixed_seed'}}
                core['case_id']=f'{seq}__p53_{idx+1:03d}__s{seed}'
                core['scenario_sha256']=canonical_hash({k:core[k] for k in ('map_sha256','start_xy','goal_xy','generation')})
                cases.append(core)
    problems=validate_candidates(repo,cases)
    if problems: raise ValueError('Invalid candidate split: '+str(problems[:6]))
    return cases


def _yaml(path:Path)->dict:
    try:
        import yaml
    except ImportError as e:
        raise RuntimeError('P5.3 requires PyYAML; pip install PyYAML') from e
    result=yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(result,dict):raise ValueError('Expected YAML mapping: '+str(path))
    return result


def catalog_models(repo:Path)->list[dict]:
    path=safe_file(repo,Path('configs/models.yaml'))
    cfg=_yaml(path)
    models=cfg.get('models',cfg)
    if not isinstance(models,dict):raise ValueError('models.yaml must contain models dict')
    output=[]
    for alias,info in sorted(models.items()):
        if not isinstance(info,dict):continue
        output.append({'alias':alias,'enabled':info.get('enabled') is True,
          'vision':info.get('vision') is True,'provider':info.get('provider'),
          'requested_model_id':info.get('model_id'),'endpoint_fingerprint':hashlib.sha256(
            str(info.get('base_url','')).encode()).hexdigest(),
          'model_definition_sha256':canonical_hash(info),
          'eligible_for_proposed_matrix':info.get('enabled') is True and info.get('vision') is True,
          'service_qualified_now':'UNVERIFIED','model_revision_immutable':'UNVERIFIED',
          'billing_price':'UNVERIFIED'})
    return output


def _find_prompts(node: Any,path:tuple[str,...]=())->list[tuple[tuple[str,...],dict]]:
    found=[]
    if isinstance(node,dict):
        # Preserve ALL prompt fields: system, template, output schema, other config.
        if any(k in node for k in ('system','system_prompt','user','user_template','template','prompt_template')):
            found.append((path,node))
        else:
            for name,v in node.items():
                found.extend(_find_prompts(v,path+(str(name),)))
    elif isinstance(node,list):
        for i,v in enumerate(node):found.extend(_find_prompts(v,path+(str(i),)))
    return found


def catalog_prompts(repo:Path)->tuple[list[dict],dict[str,dict]]:
    all_prompts=[];snapshots={};ids_seen=set()
    for filename in ('configs/prompts.yaml','configs/integration_prompts.yaml','configs/e5_planner_prompts.yaml'):
        path=repo/filename
        if not path.is_file():continue
        parsed=_yaml(path)
        for hierarchy,definition in _find_prompts(parsed):
            if not hierarchy:continue
            pid=hierarchy[-1]
            if pid in ids_seen:
                raise ValueError('Duplicate prompt ID across YAML: '+pid)
            ids_seen.add(pid)
            snap={'prompt_id':pid,'source_file':filename,'source_file_sha256':file_sha256(path),
                  'tree_path':list(hierarchy),'definition':definition}
            digest=canonical_hash(snap)
            snap['snapshot_sha256']=digest
            snapshots[pid]=snap
            experiments=sorted(ex for ex,allowed in PROMPT_TASKS.items() if pid in allowed)
            all_prompts.append({'prompt_id':pid,'source_file':filename,'prompt_snapshot_sha256':digest,
                 'task_experiments':experiments,'definition_available':True,
                 'status':'DEFINED_IN_REPO','runner_acceptance':'UNVERIFIED_FOR_MAIN',
                 'snapshot_path':'prompt_snapshots/'+pid+'.json'})
    # E6/E7 prompt text in Python source must not be misrepresented as a YAML version.
    for ex,source in [('E6','src/integration/frontier_guidance.py'),('E7','src/integration/feedback_repair.py')]:
        path=repo/source
        all_prompts.append({'prompt_id':ex.lower()+'_inline_current',
            'source_file':source,'prompt_snapshot_sha256':None,'source_code_sha256':file_sha256(path) if path.is_file() else None,
            'task_experiments':[ex],'definition_available':False,'status':'INLINE_NOT_VERSIONED',
            'runner_acceptance':'CURRENT_CORE_ONLY_NOT_E8_VARIANT','snapshot_path':None})
    return all_prompts,snapshots


def build_ablation_matrix(models:list[dict],prompts:list[dict],*,model_aliases:list[str],
                          planner_seeds:list[int],vlm_repeats:int,max_rows:int=10000)->tuple[list[dict],list[dict]]:
    if not model_aliases:raise ValueError('Specify at least one model alias')
    if len(model_aliases)!=len(set(model_aliases)):raise ValueError('Duplicate models')
    if not 1<=vlm_repeats<=10:raise ValueError('vlm repeat range 1..10')
    if not planner_seeds or len(planner_seeds)!=len(set(planner_seeds)):
        raise ValueError('Planner seeds absent/duplicate')
    registry={m['alias']:m for m in models}
    for alias in model_aliases:
        if alias not in registry:raise ValueError('Unknown model alias: '+alias)
        if not registry[alias]['eligible_for_proposed_matrix']:
            raise ValueError('Model not enabled+vision: '+alias)
    rows=[];missing=[]
    for e in VALID_EXPERIMENTS:
        options=[p for p in prompts if e in p['task_experiments'] and p['status']=='DEFINED_IN_REPO']
        if not options:
            missing.append({'experiment':e,'reason':'NO_VERSIONED_YAML_PROMPT','planned_variants':PLANNED_VARIANTS[e]})
        for p in options:
            for model in model_aliases:
                for seed in planner_seeds:
                    for repeat in range(vlm_repeats):
                        row={'experiment':e,'prompt_id':p['prompt_id'],
                            'prompt_snapshot_sha256':p['prompt_snapshot_sha256'],
                            'model_alias':model,'model_definition_sha256':registry[model]['model_definition_sha256'],
                            'planner_seed':seed,'vlm_repeat':repeat,'split':'development',
                            'status':'DESIGN_ONLY_NOT_EXECUTED','actual_api_calls':0,
                            'requires_runner_contract_review':True}
                        row['design_id']=canonical_hash(row)
                        rows.append(row)
                        if len(rows)>max_rows:raise ValueError('Matrix too large; reduce models/seeds/repeats')
    for e in VALID_EXPERIMENTS:
        configured={p['prompt_id'] for p in prompts if e in p['task_experiments'] and p['status']=='DEFINED_IN_REPO'}
        for planned in PLANNED_VARIANTS[e]:
            if planned not in configured:missing.append({'experiment':e,'planned_variant':planned,'status':'NOT_IMPLEMENTED_OR_NOT_VERSIONED'})
    return rows,missing


def historical_evidence(repo:Path,cases:list[dict],max_files:int=1600)->dict:
    """Conservative historic references, NOT a complete proof of held-out independence.

    Search prior experiment configs/results for map names. Strongest clear evidence is
    the known P4 development manifest, and known Phase 2 SLAM sequences.
    """
    relevant=defaultdict(list)
    # P5 drafts and P5.3 outputs are deliberately excluded: they aren't past experiments.
    roots=[repo/'results/vlm_benchmark', repo/'results/phase4',repo/'configs/experiments']
    files=[]
    for root in roots:
        if root.exists():
            for p in root.rglob('*'):
                if p.is_file() and p.suffix.lower() in ('.json','.jsonl','.yaml','.yml','.csv','.md','.txt') and p.stat().st_size<2_000_000:
                    files.append(p)
    files=sorted(files)
    truncated=len(files)>max_files
    files=files[:max_files]
    tokens=set((c['map_id'] for c in cases))
    for path in files:
        try:raw=path.read_text(encoding='utf-8',errors='replace').lower()
        except OSError:continue
        for token in tokens:
            if token.lower() in raw:
                if len(relevant[token])<6:relevant[token].append(_relative(repo,path))
    summary=[]
    for key in sorted(tokens):
        seq=key.split('_free')[0]
        prior_ref = seq in HISTORIC_SUSPECT_SLAM and any(c['map_id']==key and c['dataset']=='slam' for c in cases)
        expected_map_dev=key in KNOWN_DEV_MAPS
        matches=relevant[key]
        summary.append({'map_id':key,'evidence_files':matches,
            'known_historical_development_use':prior_ref or expected_map_dev,
            'prior_reference_found':bool(matches),
            'independent_holdout_certified':False,
            'interpretation':'Past mention not full proof of training use; absence of mention not evidence of fresh holdout'})
    return {'schema':VERSION,'files_scanned':len(files),'scan_truncated':truncated,
            'map_evidence':summary,'warning':'No static scan can prove no past model/prompt exposure; independent evaluation must be reviewed and approved.'}


def build_design(repo:Path,draft:dict,*,family_assignment:dict,slam_assignment:dict,
                 slam_cases_per_sequence:int,seed:int,min_slam_path:int,max_slam_path:int,
                 aliases:list[str],planner_seeds:list[int],vlm_repeats:int)->dict:
    cases=construct_cases(repo,draft,family_assign=family_assignment,slam_assign=slam_assignment,
                          slam_cases_per_sequence=slam_cases_per_sequence,seed=seed,
                          min_slam_path=min_slam_path,max_slam_path=max_slam_path)
    models=catalog_models(repo)
    prompts,snapshots=catalog_prompts(repo)
    matrix,missing=build_ablation_matrix(models,prompts,model_aliases=aliases,
                        planner_seeds=planner_seeds,vlm_repeats=vlm_repeats)
    history=historical_evidence(repo,cases)
    return {'cases':cases,'models':models,'prompts':prompts,'snapshots':snapshots,
            'matrix':matrix,'missing_prompt_variants':missing,'history':history,
            'family_assignment':family_assignment,'slam_assignment':slam_assignment,
            'seed':seed,'aliases':aliases,'planner_seeds':planner_seeds,'vlm_repeats':vlm_repeats}


def document_set(repo:Path,draft:dict,draft_rel:str,design:dict)->dict[str,bytes]:
    """Build all output content in-memory before creating the destination."""
    cases=design['cases']; source_hash=canonical_hash(draft)
    split_manifest={'schema':VERSION,'purpose':'SCIENTIFIC_SPLIT_CANDIDATES_NOT_APPROVED',
        'source_draft_path':draft_rel,'source_draft_sha256':file_sha256(safe_file(repo,Path(draft_rel))),
        'source_draft_semantic_sha256':source_hash,'family_assignments':design['family_assignment'],
        'slam_sequence_assignments':design['slam_assignment'],
        'independent_test_certified':False,'ready_for_main':False,
        'cases':cases,'case_count':len(cases),'case_counts_by_split':dict(Counter(c['split'] for c in cases))}
    e8={'schema':VERSION,'matrix_status':'DRAFT_ONLY_NOT_EXECUTED',
         'rows':design['matrix'],'rows_count':len(design['matrix']),
         'known_missing_variants':design['missing_prompt_variants'],
         'warnings':['Rows are combinations of existing prompt definitions, not proof runner consumes them',
          'E6/E7 prompt alternatives are unimplemented; no API request/cost or image has been produced',
          'VLM repeats must be independent provider requests with distinct identities in P5.4']}
    model_prompts={'schema':VERSION,'models':design['models'],'prompts':design['prompts'],
        'requested_model_aliases':design['aliases'], 'model_aliases_are_currently_available':'UNVERIFIED',
        'note':'Full prompt snapshots saved separately, model secret env values not included'}
    e9={'schema':VERSION,'status':'CANDIDATE_PROTOCOL_NOT_INDEPENDENT_TEST',
        'split_groups':{'movingai':design['family_assignment'],'slam_sequences':design['slam_assignment']},
        'strict_holdout_certified':False,
        'rules':['Do not tune on candidate_test or validation using test performance',
          'All prior pilot maps/SLAM sequences must be classified development-contaminated unless independently cleared',
          'Add genuinely new map families/sequences for defensible E9 generalization',
          'Do not use map name/ground truth outside evaluator when calling E6/E7 VLM',
          'P5.4 must enforce split, map bytes, scene identity, prompt/model hashes and provenance at run-time'],
        'case_counts_by_split':dict(Counter(c['split'] for c in cases))}
    sample=sample_evidence(repo,limit=12)
    readiness={'schema':VERSION,'created_no_api_requests':True,'p5_3_protocol_constructed':True,
        'split_structure_pass':True,'prompt_matrix_generated':bool(design['matrix']),
        'prompt_definitions_versioned':sum(p['status']=='DEFINED_IN_REPO' for p in design['prompts']),
        'dataset_counts':dict(Counter(c['dataset'] for c in cases)),
        'candidate_split_counts':dict(Counter(c['split'] for c in cases)),
        'e8_missing_prompt_variants':design['missing_prompt_variants'],
        'main_ready':False,'e9_test_certified':False,
        'blockers':['E9 independence unverified: known prior pilot SLAM sequences and small map families',
                    'Map-family holdout candidates require independent human review/new dataset',
                    'E8 E6/E7 prompt versioning and planned variants not implemented',
                    'E1 PathEval decoded image availability and independent test split unresolved',
                    'P5.4 execution runner, campaign cost guard, resume and full metrics not implemented',
                    'MovingAI W terrain conflict between P5.1 and E5 adapter must be audited before execution',
                    'P5.2 E5 calibrated on only 2 cases: engineering smoke, not scientific fixed-best'],
        'API_requests_made':0}
    docs={
      'split_manifest.json':json_bytes(split_manifest),
      'split_development.json':json_bytes({'schema':VERSION,'split':'development','cases':[c for c in cases if c['split']=='development']}),
      'split_validation.json':json_bytes({'schema':VERSION,'split':'validation','cases':[c for c in cases if c['split']=='validation']}),
      'split_candidate_test.json':json_bytes({'schema':VERSION,'split':'candidate_test','cases':[c for c in cases if c['split']=='candidate_test']}),
      'model_prompt_catalog.json':json_bytes(model_prompts),
      'e8_matrix_draft.json':json_bytes(e8),
      'e9_transfer_candidates.json':json_bytes(e9),
      'historical_usage_scan.json':json_bytes(design['history']),
      'examples_index.json':json_bytes(sample),
      'readiness.json':json_bytes(readiness),
    }
    # Human-readable spreadsheets are views of the canonical JSON, not sources of truth.
    def make_csv(rows,fields):
        stream=io.StringIO(newline='')
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction='ignore')
        writer.writeheader()
        for item in rows:writer.writerow(item)
        return stream.getvalue().encode('utf-8-sig')
    docs['case_inventory.csv']=make_csv(cases,[
        'case_id','dataset','split','map_family','sequence','map_id','map_path',
        'map_sha256','scenario_sha256','start_xy','goal_xy','planner_seed',
        'scenario_source','source_row_index','offline_shortest_steps'])
    docs['e8_matrix_draft.csv']=make_csv(design['matrix'],[
        'design_id','experiment','model_alias','model_definition_sha256',
        'prompt_id','prompt_snapshot_sha256','planner_seed','vlm_repeat','split','status'])
    for pid,prompt in design['snapshots'].items():
        docs['prompt_snapshots/'+pid+'.json']=json_bytes(prompt)
    lines=['# P5.3 — Dataset splits, E8 prompt/model matrix and E9 generalization candidates','',
      '**Offline protocol design only; zero API requests and zero main-benchmark observations.**','',
      f"- MovingAI + SLAM candidate cases: {len(cases)} ("+ ', '.join(f'{k}={v}' for k,v in Counter(c['dataset'] for c in cases).items())+')',
      f"- Proposed split counts: {dict(Counter(c['split'] for c in cases))}",
      f"- Versioned YAML prompt definitions: {sum(p['status']=='DEFINED_IN_REPO' for p in design['prompts'])}",
      f"- E8 design-only experiment/model/prompt/seed/repeat rows: {len(design['matrix'])}",
      f"- Saved historic image/prompt pairs: {len(sample['examples'])}",
      '', '## Warning — E9 independence','',
      'No map family or SLAM sequence was promoted to a verified independent test.',
      'Existing Phase 2 work used fr079, intel, and mit, so assigning intel/mit to a new split **does not make them held-out**.',
      'A static reference scan is only a starting point. Add truly unseen maps and review the training/tuning provenance.',
      '', '## E8 actual prompt coverage vs planned','',
      '| Experiment | YAML prompt definitions | Planned variants still missing |','|---|---|---|']
    for e in VALID_EXPERIMENTS:
        have=[p['prompt_id'] for p in design['prompts'] if e in p['task_experiments'] and p['status']=='DEFINED_IN_REPO']
        lines.append('| '+e+' | '+(', '.join(have) or 'none (inline/untested)')+' | '+', '.join(PLANNED_VARIANTS[e])+' |')
    lines.extend(['','## What is actually recorded','',
      'Map SHA256, candidate scenario source/coordinates/hash, split and family/sequence; model configuration SHA256; exact YAML prompt definition+source SHA256; planner seed and VLM repeat dimensions; planned model×prompt×seed×repeat combinations; pointers/hashes for existing real images/prompts.',
      'Future P5.4 must store the **exact rendered prompt, image bytes, served model, provider response, and full metrics per executed case**. This P5.3 protocol must not forge them.',
      '', '## Next steps','',
      '1. Review historical usage and introduce new independent E9 map families/sequences.',
      '2. Implement/version requested E8 variants, especially E6/E7; validate actual runner prompt contracts.',
      '3. Build P5.4 resumable orchestrator and safe API ledger; then run screening before main.',
      '4. Freeze selected prompts/model/metrics on development and keep untouched test for the end.',''])
    docs['REPORT.md']='\n'.join(lines).encode('utf-8')
    hashes={p:hashlib.sha256(b).hexdigest() for p,b in sorted(docs.items())}
    docs['ARTIFACT_HASHES.json']=json_bytes({'schema':VERSION,'sha256':hashes})
    return docs


def verify_output(repo:Path,output_dir:Path)->dict:
    """Check frozen file integrity, live input hashes and declared split consistency."""
    folder=(repo/output_dir).resolve()
    if not folder.is_relative_to(repo.resolve()) or not folder.is_dir():
        raise ValueError('Missing/outside output directory')
    problems=[];hashes={};cases=[];e8={'rows':[]}
    try:
        hashes=json.loads((folder/'ARTIFACT_HASHES.json').read_text(encoding='utf-8'))['sha256']
        if not isinstance(hashes,dict):raise ValueError('Bad artifact hash index')
        for name,digest in hashes.items():
            p=(folder/name).resolve()
            if not p.is_relative_to(folder) or not p.is_file() or file_sha256(p)!=digest:
                problems.append('Missing/tampered: '+name)
        split=json.loads((folder/'split_manifest.json').read_text(encoding='utf-8'))
        cases=split['cases']
        original=safe_file(repo,Path(split['source_draft_path']))
        if file_sha256(original)!=split['source_draft_sha256']:
            problems.append('Original P5.1 draft changed after freeze')
        source_doc=json.loads(original.read_text(encoding='utf-8'))
        if not validate_protocol(repo,source_doc)['pass']:
            problems.append('Original P5.1 draft is structurally invalid')
        source_cases={x['case_id']:x for x in source_doc['cases']}
        for case in cases:
            if case.get('dataset')=='movingai':
                origin=source_cases.get(case.get('case_id'))
                keys=('map_sha256','scenario_sha256','map_path','start_xy','goal_xy','scenario_source','source_row_index')
                if origin is None or any(case.get(k)!=origin.get(k) for k in keys):
                    problems.append('MovingAI case differs from frozen source draft: '+str(case.get('case_id')))
        problems+=validate_candidates(repo,cases)
        for spl in SPLITS:
            child=json.loads((folder/('split_'+spl+'.json')).read_text(encoding='utf-8'))
            expected=[c for c in cases if c['split']==spl]
            if child.get('cases')!=expected:problems.append('Split file mismatch: '+spl)
        catalog=json.loads((folder/'model_prompt_catalog.json').read_text(encoding='utf-8'))
        e8=json.loads((folder/'e8_matrix_draft.json').read_text(encoding='utf-8'))
        refs={p['prompt_id']:p for p in catalog['prompts'] if p['status']=='DEFINED_IN_REPO'}
        for pid,meta in refs.items():
            snap=json.loads((folder/meta['snapshot_path']).read_text(encoding='utf-8'))
            if canonical_hash({k:v for k,v in snap.items() if k!='snapshot_sha256'})!=meta['prompt_snapshot_sha256']:
                problems.append('Prompt snapshot changed: '+pid)
            try:
                if file_sha256(safe_file(repo,Path(snap['source_file'])))!=snap['source_file_sha256']:
                    problems.append('Source YAML changed since freeze: '+pid)
            except ValueError:problems.append('Source YAML missing since freeze: '+pid)
        for row in e8['rows']:
            p=refs.get(row['prompt_id'])
            if not p or row['prompt_snapshot_sha256']!=p['prompt_snapshot_sha256']:
                problems.append('E8 prompt ref mismatch: '+str(row['prompt_id']));break
        if not (folder/'readiness.json').is_file():problems.append('Readiness record missing')
    except (KeyError,ValueError,TypeError,IndexError,OSError, json.JSONDecodeError) as exc:
        problems.append('Corrupt/missing protocol artifact: '+type(exc).__name__)
    return {'schema':VERSION,'pass':not problems,'issues':problems,
      'files_checked':len(hashes),'cases':len(cases), 'matrix_rows':len(e8.get('rows',[])),
      'main_ready':False,'api_requests_made':0,
      'note':'Checks candidate protocol integrity only, NOT scientific independence or main readiness'}
