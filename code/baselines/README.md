# Baseline drivers

- `fast_repro.py` reruns the frozen A/C/R ablation and the PoinTr inference batch.
- `prepare_compc_inputs.py` validates the 18 ComPC inputs and writes a run manifest without launching inference.

Both drivers operate on the restored project tree and accept `--root`. They do not include the baseline checkpoints or upstream source repositories.

The ComPC input-preparation step checks the three required model repositories
from `environment/model_manifest.json`. Preview the 27-file download set with
`python environment/download_models.py --profile compc --dry-run`. It is about
7.64 GiB. The preparation script checks file presence and sizes without
downloading models. Use `--profile compc --download` and then `--verify-only`
to download and verify the listed files.
