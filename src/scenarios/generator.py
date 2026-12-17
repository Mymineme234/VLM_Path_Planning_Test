"""Build reproducible scenario pools from existing datasets (no new adapters)."""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import yaml
from scipy.ndimage import distance_transform_edt

from src.datasets.schema import Bounds, Environment, Pose, Robot, Scenario
from src.datasets.generators.maze import generate_maze
from src.datasets.generators.room import generate_room
from src.datasets.generators.open_world import generate_open_world
from src.datasets.generators.cluttered import generate_cluttered
from src.datasets.adapters.movingai import MovingAIDataset
from src.datasets.adapters.freiburg_slam import FreiburgSLAMDataset
from src.environments.obstacles import preprocess_slam, load_binary_grid, grid_distance

GENERATORS={'maze':generate_maze,'room':generate_room,'open':generate_open_world,'cluttered':generate_cluttered}


def load_yaml(path: Path) -> dict:
    with path.open('r',encoding='utf-8') as f:
        return yaml.safe_load(f)


def generated_pool(root: Path, count_per_family: int, seed: int, robot: Robot):
    for family, gen in GENERATORS.items():
        cfg=load_yaml(root/'configs'/'generation'/f'{family}.yaml')
        for i in range(count_per_family):
            scenario_seed=seed+101*i+100000*list(GENERATORS).index(family)
            try:
                s=gen(cfg,seed=scenario_seed,scenario_id=f'{family}_{scenario_seed}',robot=copy.deepcopy(robot))
                s.source_dataset='generated_v01'
                yield family,s
            except Exception as exc:
                # Do not mask rejected samples from accounting.
                yield family, {'scenario_id':f'{family}_{scenario_seed}', 'error':f'{type(exc).__name__}: {exc}'}


def movingai_pool(root: Path, n_per_map: int, seed: int, robot: Robot, maps: list[str],
                  download_missing: bool = True):
    source_root=root/'data'/'external'/'movingai'
    for map_name in maps:
        stem=Path(map_name).stem
        try:
            dataset=MovingAIDataset(root=source_root,map_file=map_name,
                 scenario_file=f'{stem}-random-1.scen',auto_download=download_missing)
            rng=random.Random(seed+len(stem))
            indices=rng.sample(range(len(dataset)), min(len(dataset),n_per_map))
            for idx in indices:
                s=copy.copy(dataset[idx])
                s.robot=copy.deepcopy(robot)
                s.metadata={**s.metadata,'planning_ready':True}
                yield stem,s
        except Exception as exc:
            yield stem, {'scenario_id':stem,'error':f'{type(exc).__name__}: {exc}'}


def slam_pool(root: Path, n_per_map: int, seed: int, robot: Robot, sequences: list[str],
              free_max: float = 0.25, downsample: int = 3, max_goal_distance: float = 80.,
              min_goal_distance: float = 12., use_cuda: bool = False):
    source_root=root/'data'/'external'/'freiburg_slam'
    output_root=root/'results'/'benchmark_v01'/'cache'
    for seq in sequences:
        try:
            ds=FreiburgSLAMDataset(root=source_root,sequence=seq,auto_download=False)
            output=output_root/f'{seq}_free{free_max}_ds{downsample}.npy'
            if not output.exists():
                info=preprocess_slam(ds.grid_path,output,free_max=free_max,downsample=downsample,use_cuda=use_cuda)
                print('SLAM preprocess',seq,info)
            path=str(output.resolve())
            free=load_binary_grid(path)
            edt=grid_distance(path)
            margin=robot.collision_radius()+1.5  # grid-cell conservative margin
            valid=edt>margin
            indices=np.argwhere(valid)
            if len(indices)<2:
                raise ValueError('Not enough free locations with robot clearance')
            rng=np.random.default_rng(seed+sum(ord(c) for c in seq))
            h,w=free.shape
            for k in range(n_per_map):
                for _ in range(1500):
                    a,b=indices[rng.integers(len(indices),size=2)]
                    d=float(np.linalg.norm(a-b))
                    if min_goal_distance <= d <= max_goal_distance:
                        break
                else:
                    yield seq, {'scenario_id':f'slam_{seq}_{k}', 'error':'Cannot sample pair at requested distance'}
                    continue
                e=Environment(id=f'slam_{seq}',dimension=2,
                    bounds=Bounds([0.,0.],[float(w),float(h)]),obstacles=[],metadata={
                        'source':'freiburg_slam','map_type':'occupancy_grid',
                        'planning_grid_path':path,'occupancy_grid_path':str(ds.grid_path),
                        'planning_ready':True,'unit':'downsampled_grid_cell',
                        'meters_per_unit':None,'downsample':downsample,
                        'occupancy_assumption':'0 <= value <= free_max is free; unknown blocked',
                    })
                s=Scenario(scenario_id=f'slam_{seq}_{k}_{seed}',environment=e,
                    start=Pose([float(a[1])+.5,float(a[0])+.5]),
                    goal=Pose([float(b[1])+.5,float(b[0])+.5]),
                    robot=copy.deepcopy(robot),source_type='external',source_dataset='freiburg_slam',
                    metadata={'sequence':seq,'planning_ready':True})
                yield seq,s
        except Exception as exc:
            yield seq, {'scenario_id':f'slam_{seq}', 'error':f'{type(exc).__name__}: {exc}'}
