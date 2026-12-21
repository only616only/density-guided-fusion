# Frozen replay

`replay_paper.py` independently recomputes the 18-scene UCD/UHD table and the seven Ogre frozen-selection controls. It verifies input/output SHA-256 values before recomputing FPS and metrics.

```bash
python replay/replay_paper.py --root /path/to/pointcloud_completion
```

A successful replay means the archived intermediate files and metric calculations agree. It does not load the large generative checkpoints or rerun image and 3D generation.
