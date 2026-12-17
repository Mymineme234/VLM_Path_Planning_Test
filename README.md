# Vision-Language Models for 2D Path Planning

A Python research benchmark for measuring when vision-language models (VLMs) help classical path planning. The benchmark compares VLM-assisted decisions against classical and rule-based baselines on the same scenarios. It measures route quality, navigation success, and the time and model calls required to get there.

The project combines **eight classical planners**, **six ways to use VLM guidance**, and **nine experiment groups**. Its central design choice is to let the VLM suggest a decision and let the planning system validate it. The evaluation records whether guidance was actually applied and whether the system fell back to a classical plan.

## What the project implements

- **A common planning interface.** A*, Dijkstra, Theta*, RRT, RRT*, Informed RRT*, PRM, and PRM* share a 2D scenario schema and collision checks for geometric obstacles and occupancy grids. The classical benchmark supports point robots and conservative footprints for larger robots. [Planner implementations](src/planners/)
- **Full-map and limited-view navigation.** Full-map experiments show the VLM a rendered map. Limited-view experiments simulate raycast observations, update a belief map, and restrict VLM decisions to information observed so far. [Environment and observation code](src/environments/)
- **A configurable experiment pipeline.** Model providers, prompts, robot profiles, planners, and experiment parameters are configured separately. Research runners include resume support, source and data hash checks for selected protocols, and limits on remote calls. [Experiment code](src/experiments/) · [Configurations](configs/)

```mermaid
flowchart LR
    A["Scenario and map"] --> B["Full map or observed belief map"]
    A --> C["Matched classical baseline"]
    B --> D["VLM proposal"]
    D --> E["Validate proposal and plan or replan"]
    E --> F["Record path quality, success, and fallback"]
    C --> F
```

## Experiment design

| Experiment | What it measures |
| --- | --- |
| E1 · Pairwise path judgment | Whether a VLM selects the reference-labeled path from two alternatives in PathEval. |
| E2 · Candidate ranking | Whether the VLM selects the better feasible candidate for a shortest, safest, or smoothest route objective. |
| E3 · Subgoal guidance | Whether VLM-proposed waypoints help a classical planner produce a better route, with each segment and the final route checked for feasibility. |
| E4 · Guided sampling | Whether a suggested sampling region improves RRT* or Informed RRT* relative to uniform or heuristic sampling. |
| E5 · Planner selection | Whether the model can choose a suitable planner before solving, compared with a fixed or rule-based choice. |
| E6 · Frontier guidance | Whether a VLM can choose useful exploration frontiers under limited visibility, compared with nearest-frontier and information-gain policies. |
| E7 · Feedback and repair | Whether model-guided frontier or scan actions help a navigator recover from stagnation under limited visibility. |
| E8 · Prompt and model ablations | How decisions change when prompting or model choice changes while the underlying scenario is held fixed. |
| E9 · Map-family transfer | How methods generalize to held-out map families under a frozen protocol. This stage includes candidate holdout preparation. |

The evaluation uses synthetic maze, room, open, and cluttered environments for controlled cases, MovingAI grids and Freiburg SLAM occupancy maps for planning, and PathEval 2D for pairwise judgment. Metrics include task success, path length, clearance, turning and smoothness, planning time, and, where applicable, exploration distance, scans, replans, and model usage. Paired analyses compare route quality on cases where both methods succeed and report success rates separately. [Dataset configuration](configs/datasets.yaml) · [Evaluation code](src/evaluation/)

**Example development finding.** In one 40-case E3 safety pilot, all 40 runs reached the goal in each of the VLM-assisted, classical, and rule-based arms. The VLM-assisted arm applied the proposed waypoints in 18 cases. Against the direct planner, the safety score improved in 7 cases, tied in 24, and worsened in 9. These are descriptive results from a development cohort. The full independent E1–E9 evaluation requires the original Phase 5 launch scripts, frozen experiment inputs, and external datasets.

## Run a small example offline

From the repository root, install the dependencies for this example with Python 3.11. The example uses a scripted VLM response and needs no API key or dataset download.

```sh
python -m pip install pillow pyyaml
```

Run the following in a Python session started from the repository root. It builds a synthetic map, proposes a waypoint around an obstacle, and passes the proposal through the same subgoal integration used in E3.

```python
from src.datasets.generators.primitives import rectangle
from src.datasets.schema import Bounds, Environment, Pose, Robot, Scenario
from src.integration.prompts import IntegrationPrompts
from src.integration.subgoal_guidance import run_subgoals
from src.vlm.schemas import VLMResponse


class ScriptedVisionModel:
    def generate(self, request):
        return VLMResponse(
            text='{"waypoints": [[0.5, 0.8]]}',
            provider="mock",
            model_id="offline-demo",
            latency_s=0.0,
        )


environment = Environment(
    id="demo",
    dimension=2,
    bounds=Bounds([0, 0], [10, 10]),
    obstacles=[rectangle("wall", [5, 4], width=2, height=4)],
)
scenario = Scenario("demo", environment, Pose([1, 4]), Pose([9, 4]), Robot())
result = run_subgoals(
    scenario,
    vlm=ScriptedVisionModel(),
    alias="offline-demo",
    prompts=IntegrationPrompts("configs/integration_prompts.yaml"),
    planner_configs={},
)
print(result.message)
```

Expected output is `vlm_path_accepted`.

## Explore the benchmark

- **Classical planners and metrics.** Run the smoke preset in the benchmark notebook after installing `numpy`, `scipy`, `pandas`, `matplotlib`, and `jupyterlab` in the same Python environment. The generated-map sections can run without external datasets. [Benchmark notebook](notebooks/02_planner_benchmark_metrics_v2.ipynb)
- **Full-map VLM experiments.** The runner is available via `python -m src.experiments.fullmap_benchmark --help`. Install `numpy`, `scipy`, and `requests` alongside the demo dependencies. Prepare the configured datasets under `data/external/`, then use `--dry-run` to preview the selected cases. Remote runs require explicit `--allow-api` and the environment variable specified for the model. [Full-map settings](configs/vlm_fullmap.yaml) · [Model settings](configs/models.yaml)
- **PathEval.** The pairwise runner uses the `2D` subset of `maghzal/PathEval`, with metadata and images handled through its adapter. Real runs need Hugging Face dataset access, `datasets` and `huggingface_hub`, and an enabled model alias in the experiment configuration. [PathEval adapter](src/datasets/adapters/patheval.py) · [Pairwise settings](configs/vlm_benchmark.yaml)

This repository contains the source, experiment configurations, and the classical benchmark notebook. Raw datasets, run logs, and local Phase 5 launch scripts are stored separately.
# VLM_Path_Planning_Test
