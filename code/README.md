# Research code

This folder contains the point-selection implementation and the scripts used for the 18-scene surface refinement and evaluation.

## Contents

- `consensus/` implements dual-GMM density gating, the adaptive observation mask, cross-hypothesis consensus, the main-run driver, ablations, and parameter tuning.
- `surface_refinement/` contains the frozen-input surface repair, point-cloud evaluation, and table generation code used for the final 18-scene results.
- `requirements.txt` lists the Python packages for frozen-input replay and surface evaluation.

## Running the consensus code

The standalone fusion entry point expects an existing registered scene, the original scan, and the saved dual-GMM files. Set `POINTCLOUD_COMPLETION_ROOT` to the restored project directory before running the main or ablation drivers.

```bash
export POINTCLOUD_COMPLETION_ROOT=/path/to/pointcloud_completion
python code/consensus/run_main_ours.py start
```

The main-run driver also requires the restored TRELLIS.2, GenPC, and compiled extension environment, along with the model files. This repository does not include those assets.

The fusion checks can be run with:

```bash
python code/consensus/test_consensus_guided_fusion.py
```

## Replaying surface refinement

The refinement scripts use frozen registered candidates, accepted-point records, earlier outputs, and reference data. Pass the data directories explicitly when running outside the original project layout.

```bash
c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC \
  code/surface_refinement/exact_fps.cpp -o /tmp/fps.so

python code/surface_refinement/complete.py \
  --inputs /path/to/frozen_inputs \
  --previous /path/to/previous/clouds \
  --anchors /path/to/anchors \
  --fps /tmp/fps.so \
  --out /path/to/new_output

python code/surface_refinement/evaluate_suite.py \
  --run /path/to/new_output \
  --out /path/to/evaluation \
  --fps /tmp/fps.so \
  --release /path/to/18_scene_release \
  --reference /path/to/reference
```

The datasets, model weights, upstream model repositories, and generated point clouds are not included. The evaluation code needs the corresponding frozen inputs and references to reproduce the reported values.
