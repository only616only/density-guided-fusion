# Full generation driver

`run_vase_06127.py` is the single-scene driver used to validate the complete depth-prompting, Qwen image generation, TRELLIS.2/GenPC candidate generation, registration and dual-GMM fusion path.

The wrapper uses `environment/model_manifest.json` and the shared cache under
`ROOT/models`. It checks the required files before starting but does not
download weights. The six-repository generation profile is about 43.38 GiB.
Preview the list, then explicitly download and verify it.

```bash
python environment/download_models.py --repo-root /path/to/pointcloud_completion --dry-run
python environment/download_models.py --repo-root /path/to/pointcloud_completion --download

python generation/run_vase_06127.py \
  --background \
  --root /path/to/pointcloud_completion \
  --cache-dir /path/to/pointcloud_completion/models
```

Use the same `--cache-dir` for the download and generation commands if the
cache is stored elsewhere. `--packages` is optional and only cross-checks an
older pair of restoration manifests when available.

The full 18-scene driver is `core/run_main_ours.py`. It reuses the verified single-scene checkpoints and runs the Ours pipeline with the same frozen source records and seed policy.
