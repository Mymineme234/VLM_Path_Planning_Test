"""Phase 5 read-only inventory, immutable protocol draft and strict evidence accounting.

NO benchmark execution, API calls, downloads, or modification of existing artifacts.
This module intentionally does not claim to replace E1-E9 experiment runners.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

VERSION = 'p5_protocol_v1_0'
FAMILIES = ('maze', 'random', 'room', 'warehouse', 'game', 'slam')
EXPERIMENTS = {
    'E1': {'name': 'PathEval pairwise evaluation', 'mode': 'full_image', 'baselines': ['ground_truth_oracle'], 'status': 'PARTIAL'},
    'E2': {'name': 'Candidate ranking', 'mode': 'full_map', 'baselines': ['task_oracle', 'random_choice', 'maximum_clearance'], 'status': 'PARTIAL'},
    'E3': {'name': 'Subgoal guidance', 'mode': 'full_map', 'baselines': ['direct_same_planner', 'heuristic_subgoal'], 'status': 'PARTIAL'},
    'E4': {'name': 'Guided sampling', 'mode': 'full_map', 'baselines': ['uniform_sampling', 'heuristic_bias'], 'status': 'PARTIAL'},
    'E5': {'name': 'Planner selection', 'mode': 'full_map', 'baselines': ['fixed_best_dev_only', 'rule_based'], 'status': 'MISSING'},
    'E6': {'name': 'Frontier guidance', 'mode': 'limited_fov', 'baselines': ['nearest_frontier', 'information_gain_frontier'], 'status': 'PILOT'},
    'E7': {'name': 'Feedback and repair', 'mode': 'limited_fov', 'baselines': ['standard_replanning', 'deterministic_repair'], 'status': 'PILOT'},
    'E8': {'name': 'Prompt/model/sensor ablation', 'mode': 'mixed', 'baselines': ['paired_reference'], 'status': 'PROTOCOL_MISSING'},
    'E9': {'name': 'Held-out map-family generalization', 'mode': 'mixed', 'baselines': ['paired_reference'], 'status': 'PROTOCOL_MISSING'},
}
# Required scientifically interpretable fields, with task-specific metrics kept separately.
METRICS = {
 'identity': ['experiment_id','case_id','protocol_id','split','dataset','map_id','map_family','map_sha256','scenario_id','scenario_sha256','seed','planner_seed','vlm_repeat','observation_mode','robot_profile'],
 'model_prompt': ['model_alias','provider','requested_model_id','served_model_id','prompt_id','prompt_version','prompt_sha256','prompt_text_artifact','vlm_image_artifact','vlm_image_sha256','vlm_response_artifact','response_status'],
 'configuration': ['planner','planner_config_sha256','sensor_range_cells','sensor_fov_deg','unknown_policy','calling_policy','fallback_policy','code_revision','environment_fingerprint'],
 'outcome': ['success','failure_reason','path_valid','collision_free','fallback_used','vlm_response_received','vlm_guidance_accepted','vlm_guidance_applied','actual_vlm_used'],
 'geometry': ['path_length','path_length_ratio','clearance_min','clearance_mean','clearance_p05','max_turn_rad','total_turn_rad','sharp_turn_count','num_waypoints','goal_position_error','goal_yaw_error','energy_cost_proxy'],
 'performance': ['planning_time_s','search_time_s','evaluation_time_s','end_to_end_time_s','iterations','first_solution_iteration','first_solution_time_s','incumbent_curve_artifact','convergence_auc'],
 'partial_observation': ['executed_distance','moves','scans','replans','rotations','frontier_selections','feedback_triggers','recovery_success','unknown_cells_final','unsafe_executed_edges','independent_replay_pass'],
 'api_cost': ['logical_calls','provider_responses','http_attempts','input_tokens','output_tokens','vlm_latency_s','api_error_count','api_cost_usd','price_snapshot_id','cache_hit'],
 'provenance': ['record_id','record_sha256','artifact_manifest_sha256','metric_schema_version','collision_check_version','recorded_at_utc','failure_traceback_artifact']
}
# A metric cannot be reported as zero merely because it is unavailable.
METRIC_STATUS = ('observed', 'missing', 'not_applicable', 'unverified')
PROMPT_GROUPS = {
 'E1': ['patheval_original','zero_shot','few_shot','criteria_guided','descriptor_assisted','two_stage'],
 'E2': ['ranking_v1','task_oriented','criteria_guided'],
 'E3': ['subgoal_v1','direct_waypoints','region_based','topology_guided'],
 'E4': ['guided_sampling_v1','directional','region_guided','feedback_guided'],
 'E5': ['planner_selection_direct','planner_selection_descriptors'],
 'E6': ['direct','goal_conditioned','history_aware','uncertainty_aware'],
 'E7': ['failure_feedback','constrained_revision'],
}
# These are target *design families*, not claims of implemented YAML prompt IDs.


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical_hash(obj: Any) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))


def classify_map(name: str, dataset: str) -> str:
    if dataset == 'slam':
        return 'slam'
    stem = Path(name).stem.lower()
    if stem.startswith('maze-'): return 'maze'
    if stem.startswith('random-'): return 'random'
    if stem.startswith('room-'): return 'room'
    if stem.startswith('warehouse-'): return 'warehouse'
    return 'game'


def read_movingai_map(path: Path) -> tuple[list[str], int, int]:
    """Parse MovingAI map, without third-party libs; passable '.GS'."""
    lines = path.read_text(encoding='utf-8-sig').splitlines()
    head = {}
    idx = None
    for i, line in enumerate(lines):
        t = line.strip()
        if t.lower() == 'map':
            idx = i + 1
            break
        if ' ' in t:
            k, v = t.split(None, 1)
            head[k.lower()] = v
    if idx is None or 'height' not in head or 'width' not in head:
        raise ValueError(f'Invalid MovingAI header: {path}')
    height, width = int(head['height']), int(head['width'])
    grid = lines[idx:idx+height]
    if len(grid) != height or any(len(s) != width for s in grid):
        raise ValueError(f'Invalid MovingAI dimensions: {path}')
    if any(ch not in '.GS@OTW' for s in grid for ch in s):
        raise ValueError(f'Unknown MovingAI terrain: {path}')
    return grid, width, height


def read_scenarios(path: Path, *, map_width: int, map_height: int, map_name: str, free_grid: list[str]) -> list[dict]:
    rows = []
    with path.open('r', encoding='utf-8-sig') as f:
        for source_line_index, line in enumerate(f, 1):
            a = line.strip().split()
            if not a or a[0].lower() == 'version': continue
            if len(a) < 9: continue
            if Path(a[1].replace('\\','/')).name.lower() != map_name.lower():continue
            try:
                sx, sy, gx, gy = map(int, a[4:8]); distance = float(a[8])
                w, h = int(a[2]), int(a[3])
            except (ValueError, IndexError): continue
            if (w,h) != (map_width,map_height) or not math.isfinite(distance) or distance <= 0: continue
            if not all((0 <= x < map_width and 0 <= y < map_height) for x,y in ((sx,sy),(gx,gy))): continue
            if free_grid[sy][sx] not in '.GS' or free_grid[gy][gx] not in '.GS': continue
            if (sx,sy)==(gx,gy): continue
            rows.append({'start_xy':[sx+0.5,sy+0.5], 'goal_xy':[gx+0.5,gy+0.5],
                         'official_distance':distance, 'scenario_index':source_line_index})
    return rows


def _relative(repo: Path, p: Path) -> str:
    return p.relative_to(repo).as_posix()


def inventory(repo: Path) -> dict:
    repo=repo.resolve()
    ans = {'schema':VERSION,'repo':str(repo),'datasets':{},'prompts':{},'module_presence':{},'cautions':[]}
    maps = sorted((repo/'data/external/movingai').glob('*.map'))
    moving=[]
    for m in maps:
        try:
            grid,w,h=read_movingai_map(m)
            scens = sorted((repo/'data/external/movingai/scen-random').glob(m.stem+'-random-*.scen'))
            moving.append({'path':_relative(repo,m),'sha256':file_sha256(m),'family':classify_map(m.name,'movingai'),
              'shape':[h,w],'scenario_files':len(scens),'first_scenario_file':_relative(repo,scens[0]) if scens else None})
        except Exception as ex:
            moving.append({'path':_relative(repo,m),'error':type(ex).__name__})
    ans['datasets']['movingai'] = moving
    slam=[]
    for g in sorted((repo/'results/benchmark_v01/cache').glob('*_free*_ds*.npy')):
        slam.append({'path':_relative(repo,g),'sha256':file_sha256(g),'sequence':g.stem.split('_free')[0],
                     'shape':'requires numpy load', 'family':'slam'})
    ans['datasets']['slam_processed'] = slam
    root=repo/'data/external/patheval/2D/combined_images'
    pngs=list(root.rglob('*.png')) if root.exists() else []
    ans['datasets']['patheval']={'available_png_count':len(pngs),'sample_paths':[_relative(repo,p) for p in sorted(pngs)[:5]],
      'note':'HF/Arrow metadata counts are not locally verified decoded image counts'}
    for name in ('configs/prompts.yaml','configs/integration_prompts.yaml'):
        p=repo/name
        ans['prompts'][name]={'exists':p.is_file(), 'sha256':file_sha256(p) if p.is_file() else None,
                              'ids':_yaml_prompt_keys(p) if p.is_file() else []}
    for name in ('src/integration/planner_selector.py','src/experiments/main_benchmark_runner.py',
                 'src/experiments/fullmap_benchmark.py','tools/p4_e6_paired_batch.py','tools/p4_e7_paired_batch.py',
                 'notebooks/05_main_benchmark.ipynb'):
        ans['module_presence'][name]=(repo/name).is_file()
    ans['cautions']=['E5 selector missing until separately implemented and verified',
      'Only existing dataset bytes counted; this is not evidence of independent heldout families',
      'Phase4 development gate is not evidence of scientific main-test success']
    return ans


def _yaml_prompt_keys(p:Path)->list[str]:
    # Safe optional PyYAML parsing; fallback to line-based hints; never execute YAML objects.
    try:
        import yaml
        doc=yaml.safe_load(p.read_text(encoding='utf-8'))
        keys=[]
        def walk(node, depth=0):
            if depth>5:return
            if isinstance(node,dict):
                for k,v in node.items():
                    if isinstance(v,dict) and ('system' in v or 'user' in v or 'user_template' in v or 'template' in v):
                        keys.append(str(k))
                    else: walk(v,depth+1)
        walk(doc)
        return sorted(set(keys))
    except Exception:
        return sorted(set(re.findall(r'^\s{2,8}([A-Za-z0-9_\-]+):\s*$',p.read_text(encoding='utf-8'),re.M)))[:100]


def propose_protocol(repo:Path, *, scenarios_per_movingai_map:int=16, seed:int=42)->dict:
    """An UNAPPROVED protocol DRAFT. Does not create/approve a scientific test set."""
    if not 1<=scenarios_per_movingai_map<=500: raise ValueError('scenario count must be 1..500')
    inv=inventory(repo)
    import random
    rng=random.Random(seed)
    entries=[]
    for item in inv['datasets']['movingai']:
        if 'error' in item or not item['first_scenario_file']:continue
        mp=repo/item['path']; grid,w,h=read_movingai_map(mp)
        scen=repo/item['first_scenario_file']
        rows=read_scenarios(scen,map_width=w,map_height=h,map_name=mp.name,free_grid=grid)
        rng.shuffle(rows)
        for row in rows[:scenarios_per_movingai_map]:
            core={'dataset':'movingai','map_id':mp.stem,'map_family':item['family'],'map_path':item['path'],
                  'map_sha256':item['sha256'],'scenario_source':_relative(repo,scen),
                  'start_xy':row['start_xy'],'goal_xy':row['goal_xy'],'source_row_index':row['scenario_index'],
                  'official_distance':row['official_distance'],'planner_seed':seed, 'vlm_repeat':0}
            core['case_id']=f"{mp.stem}__scen{row['scenario_index']:05d}__s{seed}"
            core['scenario_sha256']=canonical_hash({k:core[k] for k in ('map_sha256','start_xy','goal_xy','scenario_source','source_row_index')})
            entries.append(core)
    # hard exclude known development family (maze/random), initially reserve room/warehouse as holdout candidates.
    for e in entries:
        e['proposed_split']='candidate_holdout' if e['map_family'] in ('room','warehouse') else 'development'
    return {'schema':VERSION,'approval_status':'DRAFT_UNVERIFIED_DO_NOT_RUN_MAIN','created_utc':datetime.now(timezone.utc).isoformat(),
            'seed':seed,'selection_policy':'seeded random from existing MovingAI random-1; first valid N per map',
            'scenario_count':len(entries),'by_family':dict(Counter(x['map_family'] for x in entries)),
            'candidate_holdout_family':['room','warehouse'],
            'slam_holdout_sequences_candidates':['intel','mit'],
            'known_development_maps':['maze-32-32-2.map','fr079_free0.25_ds3.npy'],
            'prompt_design_families':PROMPT_GROUPS,'metrics_contract':METRICS,
            'ablation_axes':{'model_aliases':'review actual configs/models.yaml',
              'prompt_ids':'verify implemented IDs and exact prompt bytes first','planner_seeds':[42,43,44,45,46],
              'vlm_repeat':[0,1,2], 'range_cells':[3,4,6,8], 'fov_deg':[120,360],
              'calling_policy':['one_shot','periodic','event_driven','uncertainty_driven']},
            'execution_gates':{'e5_implemented':False,'data_split_approved':False,'prompt_ids_verified':False,
              'cost_guard_verified':False,'resume_verified':False,'metrics_completeness_verified':False,
              'e1_e9_runner_integrated':False},'cases':entries,
            'warnings':['Not a locked main-test manifest','SLAM and PathEval not yet scheduled',
                        'Check every candidate test map against all historical experiments/configs before promotion',
                        'Official MovingAI distance not comparable to all continuous planners',
                        'Do not treat desired prompt families as implemented prompts']}


def validate_protocol(repo:Path, protocol:dict, *, require_main:bool=False)->dict:
    issues=[];warnings=[]; entries=protocol.get('cases')
    if protocol.get('schema') != VERSION:issues.append('schema mismatch')
    if not isinstance(entries,list) or not entries:issues.append('empty cases');entries=[]
    seen=set(); map_splits=defaultdict(set); family_splits=defaultdict(set); grid_cache={}; scenario_cache={}
    for i,case in enumerate(entries):
        cid=case.get('case_id')
        if not cid or cid in seen: issues.append(f'case[{i}] duplicate/empty case id')
        seen.add(cid)
        name=case.get('map_path')
        if not isinstance(name,str): issues.append(f'{cid}: map path missing'); continue
        p=(repo/name).resolve()
        if not p.is_relative_to(repo.resolve()) or not p.is_file():issues.append(f'{cid}: map missing/outside repository');continue
        if file_sha256(p) !=case.get('map_sha256'):issues.append(f'{cid}: map SHA mismatch')
        if case.get('dataset')=='movingai':
            try:
                if p not in grid_cache:grid_cache[p]=read_movingai_map(p)
                grid,w,h=grid_cache[p]
                src=(repo/case['scenario_source']).resolve()
                if not src.is_relative_to(repo.resolve()) or not src.is_file():
                    raise ValueError('scenario source missing/outside repository')
                if src not in scenario_cache:
                    scenario_cache[src]=read_scenarios(src,map_width=w,map_height=h,map_name=p.name,free_grid=grid)
                sample=next((x for x in scenario_cache[src] if x['scenario_index']==case.get('source_row_index')),None)
                if not sample or sample['start_xy'] != case.get('start_xy') or sample['goal_xy']!=case.get('goal_xy'):
                    raise ValueError('scenario row coordinates do not match source')
                if classify_map(p.name,'movingai')!=case.get('map_family'):raise ValueError('map family mismatch')
                target_hash=canonical_hash({k:case[k] for k in ('map_sha256','start_xy','goal_xy','scenario_source','source_row_index')})
                if target_hash!=case.get('scenario_sha256'):raise ValueError('scenario SHA mismatch')
            except (KeyError,ValueError,TypeError) as ex:
                issues.append(f'{cid}: {str(ex)[:120]}')
        s=case.get('proposed_split'); map_splits[name].add(s);family_splits[case.get('map_family')].add(s)
    for name,s in map_splits.items():
        if len(s)>1:issues.append(f'map in multiple splits: {name}')
    for family,s in family_splits.items():
        if len(s)>1:issues.append(f'family in multiple splits: {family}')
    if protocol.get('approval_status')!='APPROVED_LOCKED_MAIN':warnings.append('protocol unapproved; not a main experiment')
    for key,v in protocol.get('execution_gates',{}).items():
        if not v:warnings.append('gate not verified: '+key)
    if require_main:
        if protocol.get('approval_status')!='APPROVED_LOCKED_MAIN':issues.append('main execution forbidden: unapproved scientific split')
        for key,v in protocol.get('execution_gates',{}).items():
            if not v:issues.append('main execution forbidden: '+key)
        if not {'E1','E2','E3','E4','E5','E6','E7','E8','E9'}.issubset(set(protocol.get('experiment_ids',[]))):
            issues.append('main experiment matrix E1-E9 not declared')
    return {'pass':not issues, 'main_ready':not issues and not warnings and require_main,
            'issues':issues,'warnings':warnings,'case_count':len(entries),'family_counts':dict(Counter(c.get('map_family') for c in entries))}


def audit_records(repo:Path, *, limit_files:int=500)->dict:
    """Readonly record inventory; never combine incompatible results into scientific mean."""
    result=repo/'results'; records=[]; errors=[]
    if not result.is_dir():return {'record_files':[],'errors':['missing results directory']}
    found=sorted(result.rglob('records.jsonl'))[:limit_files]
    if len(found)==limit_files:errors.append('record scan truncated at limit')
    all_ids=defaultdict(list)
    for f in found:
        cnt=0
        for n,line in enumerate(f.read_text(encoding='utf-8',errors='replace').splitlines(),1):
            try:rec=json.loads(line)
            except json.JSONDecodeError:
                errors.append(f'{f.relative_to(repo)}:{n} invalid JSON');continue
            if not isinstance(rec,dict):continue
            cnt+=1
            if rec.get('run_id'):all_ids[str(rec['run_id'])].append(str(f.relative_to(repo)))
        records.append({'file':str(f.relative_to(repo)),'record_lines':cnt,'sha256':file_sha256(f)})
    duplicates={k:sorted(set(v)) for k,v in all_ids.items() if len(set(v))>1}
    return {'record_files':records,'cross_directory_duplicate_run_ids':duplicates,
            'errors':errors,'warning':'Inventory only: do NOT pool historical protocol versions or repeated run IDs as main evidence'}


def sample_evidence(repo:Path, *, limit:int=12)->dict:
    """Find actual image+prompt pairs (paths and SHA only). Read-only; no image rerendering."""
    if not 1<=limit<=100:raise ValueError('limit must be 1..100')
    artifacts=[]
    result=repo/'results'
    if not result.is_dir():return {'examples':[],'missing_results':True}
    for img in sorted(result.rglob('vlm_input*.png')):
        if len(artifacts)>=limit:break
        parent=img.parent
        candidates=[parent/'vlm_prompt.json',parent/'vlm_prompt_0001.json']
        m=re.search(r'(\d+)',img.stem)
        if m:candidates.insert(0,parent/('vlm_prompt_'+m.group(1)+'.json'))
        prom=next((p for p in candidates if p.is_file()),None)
        if prom is None:continue
        replies=sorted(parent.glob('vlm_response*.txt'))
        if not replies:replies=sorted(parent.glob('vlm_response*.json'))
        artifacts.append({'image':_relative(repo,img),'image_sha256':file_sha256(img),
          'prompt':_relative(repo,prom),'prompt_sha256':file_sha256(prom),
          'response':_relative(repo,replies[0]) if replies else None,
          'dataset_hint':'unverified; inspect case metadata', 'note':'actual saved artifact pair; not automatic scientific main sample'})
    return {'schema':VERSION,'examples':artifacts, 'note':'Never expose API keys; inspect prompts before public release.'}


def report_text(inv:dict, protocol:dict, check:dict, evidence:dict)->str:
    lines=['# Phase 5 — Main Benchmark readiness (offline protocol draft)','',
      'This document is **not** a completed E1–E9 benchmark. No API call or benchmark run was performed.','',
      '## Inventory','',
      f"- MovingAI maps found: **{len(inv['datasets']['movingai'])}**",
      f"- Processed SLAM grids found: **{len(inv['datasets']['slam_processed'])}**",
      f"- PathEval PNG found: **{inv['datasets']['patheval']['available_png_count']}**",
      f"- Draft MovingAI scenarios: **{protocol['scenario_count']}**",
      f"- Actual example image+prompt pairs: **{len(evidence['examples'])}**",'',
      '## Split and experiment gating','',
      f"- Draft status: `{protocol['approval_status']}`",
      f"- Structural validation: `{check['pass']}`",'',
      '| Experiment | Scope | Baselines | Implementation status from audit |','|---|---|---|---|']
    for key,v in EXPERIMENTS.items():lines.append(f"| {key} | {v['mode']} | {', '.join(v['baselines'])} | {v['status']} |")
    lines.extend(['','## Prompt coverage','',
       'Prompt families below are **planned diversity**, not confirmed implemented prompt IDs.','',
       '| Experiment | Requested variants |','|---|---|'])
    for key,p in PROMPT_GROUPS.items():lines.append(f"| {key} | {', '.join(p)} |")
    lines.extend(['','## Metric groups','',
      'A missing metric must be `missing` or `not_applicable`, never silently 0.',''])
    for group,fields in METRICS.items():lines.append(f"- **{group} ({len(fields)})**: {', '.join(fields)}")
    lines.extend(['','## Example records (existing, not synthesized)',''])
    for a in evidence['examples']:
        lines.append(f"- Image `{a['image']}` (SHA256 `{a['image_sha256'][:12]}...`); prompt `{a['prompt']}`; response `{a['response'] or 'unavailable'}`")
    lines.extend(['','## Outstanding gates',''])
    for w in check['warnings']:lines.append('- '+w)
    lines += ['','## Next actions',
     '1. Review historic data usage before promoting any map family to held-out main test.',
     '2. Implement E5 and its fixed-best/rule-based baselines; lock planner seeds and prompt versions.',
     '3. Build a crash-resumable E1–E9 execution layer with real API accounting, metric provenance and locked scientific IDs.',
     '4. Run full development screening, freeze model/prompt choices, then execute untouched test once.',
     '5. Publish examples from saved exact prompt/image/response artifacts and separate all-attempt vs successful-only statistics.','']
    return '\n'.join(lines)
