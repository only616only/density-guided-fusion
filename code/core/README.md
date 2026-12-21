# Density-guided fusion core

The core implements the paper method and its controls.

- `consensus_guided_fusion.py` implements the dual-GMM log-density ratio, adaptive observation mask, cross-hypothesis consensus and candidate admission rule.
- `run_main_ours.py` drives the 18-scene Ours run from the restored generation checkpoints.
- `run_ablation.py` evaluates Accept All, density-only, mask-only, consensus and random controls.
- `tune_consensus.py` runs the parameter sweep used for the difficult scenes.
- `test_consensus_guided_fusion.py` checks the formulas against direct pairwise calculations.

The scripts use the project root supplied by `--root` or `POINTCLOUD_COMPLETION_ROOT`.
