# Density-Guided Fusion for Point Cloud Completion

This repository contains the implementation and experiment drivers for **Density-Guided Fusion**. The method combines two density models with cross-hypothesis agreement to decide which generated points can be added to a partial scan.

The release is organized around the complete experimental workflow used in the paper.

1. A scan density model and a generated-shape density model form a log-density ratio.
2. An adaptive observation mask protects points near sparse measurements.
3. Cross-hypothesis consensus discounts candidate points that are not supported by the other aligned predictions.
4. The accepted points are fused with the scan and evaluated with fixed-size FPS.

The public package contains the method, experiment drivers, replay checks, baseline launchers and the auxiliary analysis code. Model weights, datasets, restored upstream repositories, compiled CUDA extensions and credentials are intentionally kept outside this package.

## Reproducibility modes

| Mode | What it reproduces | Requirements |
| --- | --- | --- |
| **Frozen replay** | The reported 18-scene UCD/UHD table, the seven Ogre controls and the stored FPS/metric checks | The archived inputs, candidates, references and Python CPU dependencies |
| **Method and ablation** | Dual-GMM selection, adaptive masking, consensus, A/C/R controls and parameter sweeps | The restored project tree and frozen registrations |
| **Full generation** | Depth prompting, Qwen image generation, TRELLIS.2/GenPC candidates, registration, fusion and the Ours batch | The Linux environments, CUDA extensions, upstream source trees and all required checkpoints |
| **Baselines** | PoinTr inference and ComPC input preparation | The corresponding baseline source trees, checkpoints and CUDA builds |

Frozen replay is the recommended first check. It verifies the numerical path without downloading multi-gigabyte checkpoints. A successful frozen replay does not claim that the generative pipeline has been rerun.

## Repository layout

```text
core/                 dual-GMM fusion, consensus, Ours driver, ablation and tuning
baselines/            PoinTr batch and ComPC input preparation
generation/           single-scene full generation wrapper
replay/               independent paper-table and Ogre replay
surface_refinement/   18-scene surface repair and geometric evaluation
auxiliary/            view conditioning, LaS-Comp, chair/Off-Can, surface-quality
                      and selection-review experiments
configs/              default fusion configuration
environment/          recorded environment manifests for trellis2, ComPC and PoinTr
                      dependency provenance, model manifest and install/build helpers
requirements-*.txt    CPU replay and generation interface requirements
CODE_MANIFEST.json    release file manifest with SHA-256 values
```

## Installation

Create a fresh Python environment on Linux. For the frozen replay and metric checks, install the small CPU dependency set.

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
```

The original GPU environments are recorded in `environment/`. They are constraints and version records, not cross-platform installers. The target machine still needs its NVIDIA driver, CUDA toolkit, compiler, PyTorch build, third-party source repositories and compiled extensions.

Set the project root once for all drivers.

```bash
export POINTCLOUD_COMPLETION_ROOT=/path/to/pointcloud_completion
```

Every public entry point also accepts an explicit `--root` or `--project` argument. No script requires the original machine-specific absolute path.

## Restoring the full generation environment

The public package includes the recorded provenance and the order used to
restore the three Linux prefixes.

- [`environment/DEPENDENCY_PROVENANCE.md`](environment/DEPENDENCY_PROVENANCE.md)
  and [`environment/upstream_sources.json`](environment/upstream_sources.json)
  record confirmed upstream commits, snapshot-only sources, source hashes and
  environment versions.
- [`environment/model_manifest.json`](environment/model_manifest.json) lists
  external model files, byte counts and integrity metadata. The default
  generation profile selects the 51 files used by Vase and Ours (about
  43.38 GiB). The optional full inventory includes additional upstream
  snapshots and is about 135.96 GiB. Four archived local config backups are
  documented but never downloaded. Model weights are not part of this release.
- [`environment/INSTALL_ORDER.md`](environment/INSTALL_ORDER.md) gives the
  concise setup and CUDA extension sequence.
- [`environment/install_full.sh`](environment/install_full.sh) checks a target
  Linux/NVIDIA machine without replacing an existing environment.
- [`environment/install.py`](environment/install.py) previews or installs
  recorded Python packages into fresh, isolated prefixes.
- [`environment/install_cuda116_toolchain.sh`](environment/install_cuda116_toolchain.sh)
  previews or installs the separate CUDA 11.6 compiler prefix needed by both
  baseline environments.
- [`environment/build_extensions.sh`](environment/build_extensions.sh) prints
  and verifies the extension order for each isolated prefix.
- [`environment/download_models.py`](environment/download_models.py) previews
  by default. Pass `--download` to fetch models or `--verify-only` to audit
  the local cache without network access.

On a Linux NVIDIA server with Python 3.10, preview the environment plan first.
`--execute` creates fresh isolated prefixes under `ROOT/envs` and installs the
recorded packages. The installer stops if a prefix already exists. Use
`--resume` only for a prefix created by this installer. CUDA extensions run in
a separate step. Missing pinned public Git sources and special wheels can be
fetched with `--fetch-extensions`. Project source archives remain separate
inputs.

```bash
python environment/install.py --root "$POINTCLOUD_COMPLETION_ROOT" --dry-run
```

Set up the separate CUDA 11.6 toolchain used by ComPC and PoinTr.

```bash
bash environment/install_cuda116_toolchain.sh \
  --root "$POINTCLOUD_COMPLETION_ROOT" --dry-run
bash environment/install_cuda116_toolchain.sh \
  --root "$POINTCLOUD_COMPLETION_ROOT" --execute
```

After both CUDA toolchains are available, install the three Python environments.

```bash
python environment/install.py --root "$POINTCLOUD_COMPLETION_ROOT" --execute
python environment/install.py --root "$POINTCLOUD_COMPLETION_ROOT" \
  --env trellis2 --verify-only --with-extensions
```

The shorter CPU replay entry point is also preview-only by default.

```bash
bash environment/install_replay.sh --root "$POINTCLOUD_COMPLETION_ROOT" --execute
```

Models have a separate download step. The default profile selects the Vase and
Ours model files. The ComPC profile selects its smaller set and the inventory
profile includes all listed upstream files.

```bash
python environment/download_models.py \
  --repo-root "$POINTCLOUD_COMPLETION_ROOT" --dry-run
python environment/download_models.py \
  --repo-root "$POINTCLOUD_COMPLETION_ROOT" --download
python environment/download_models.py \
  --repo-root "$POINTCLOUD_COMPLETION_ROOT" --profile compc --download
```

Network downloads, extension source fetches, installations and the 18-scene
experiment require separate explicit commands.

The helpers do not silently download large weights, overwrite an environment or
launch the 18-scene experiment. Run the frozen replay first, then validate one
full-generation scene before starting the complete batch.

## Frozen paper replay

The replay checks SHA-256 values before reading a point cloud. It recomputes the 18-scene table and the Ogre accept-all, GMM and random controls.

```bash
python replay/replay_paper.py \
  --root "$POINTCLOUD_COMPLETION_ROOT"
```

The report is written below `restore_logs/paper_replay_<timestamp>/`. It records the number of table entries that passed, the Ogre candidate and acceptance counts and any generation models missing or the wrong size according to the public model manifest.

The formula tests can be run independently.

```bash
(cd core && python -m unittest test_consensus_guided_fusion.py)
```

## Ours, ablations and tuning

Run the 18-scene Ours driver after the restored single-scene generation checkpoint is available.

```bash
python core/run_main_ours.py start \
  --root "$POINTCLOUD_COMPLETION_ROOT"
```

Use `status`, `extend` and `approve-ogre` with the same `--root` to resume a staged batch. The entry point snapshots the exact fusion implementation into the batch directory so a resumed run remains auditable.

The component ablation uses the completed Ours batch and reports the paper controls.

```bash
python core/run_ablation.py \
  --project "$POINTCLOUD_COMPLETION_ROOT" \
  --ogre-run /path/to/completed_main_ours_batch \
  --output /path/to/ablation_output
```

The difficult-scene parameter sweep is exposed by `core/tune_consensus.py`. It accepts `--root`, `--scene`, `--workers`, `--quick`, `--fps-library` and `--ogre-run` so a sweep can be reproduced without editing source code.

## Baselines

The PoinTr and frozen A/C/R batch driver starts the two independent workers used in the restoration run.

```bash
python baselines/fast_repro.py --root "$POINTCLOUD_COMPLETION_ROOT"
```

This command needs the restored PoinTr source and checkpoint. It does not silently download a replacement model.

Before launching ComPC, validate the 18 fixed inputs and write the exact command manifest.

```bash
python baselines/prepare_compc_inputs.py \
  --root "$POINTCLOUD_COMPLETION_ROOT"
```

The preparation step deliberately stops before inference. The generated `manifest.json` records each input hash, configuration hash and expected command line.

## Full generation

The single-scene wrapper is the smallest end-to-end check. It runs depth prompting, image generation, four candidate generations, registration and GMM fusion.

```bash
python generation/run_vase_06127.py \
  --background \
  --root "$POINTCLOUD_COMPLETION_ROOT" \
  --packages /path/to/restore_packages/autodl_finish_v2
```

The wrapper may be resumed from its logged stage directory. It verifies the model inventory and disk budget before starting and writes a report with the final UCD/UHD values.

## Surface refinement and evaluation

The surface package is independent of the generative model. Compile the exact FPS helper first.

```bash
c++ -std=c++17 -O3 -ffp-contract=off -shared -fPIC \
  surface_refinement/exact_fps.cpp -o /tmp/exact_fps.so
```

Run the refinement with explicit frozen input, previous-result and anchor directories.

```bash
python surface_refinement/complete.py \
  --inputs /path/to/frozen_inputs \
  --previous /path/to/previous_clouds \
  --anchors /path/to/anchors \
  --fps /tmp/exact_fps.so \
  --out /path/to/refined_run
```

Evaluate the five methods and write paper-format CSV files.

```bash
python surface_refinement/evaluate_suite.py \
  --run /path/to/refined_run \
  --out /path/to/evaluation \
  --fps /tmp/exact_fps.so \
  --release /path/to/18_scene_release \
  --reference /path/to/reference
```

`surface_refinement/check_details.py` performs the replay, Exe-Chair and thin-structure checks. Its `--release` and `--patch` arguments are required because those archives are not bundled here.

## Data, models and upstream code

The code package does not redistribute:

- Redwood or synthetic point-cloud datasets and ground-truth shapes
- Qwen, TRELLIS.2, DINOv3, RMBG or nunchaku checkpoints
- PoinTr, ComPC, GenPC or LaS-Comp upstream repositories
- CUDA build products, compiler toolchains or generated experiment outputs
- Hugging Face, ModelScope, GitHub or SSH credentials

Use the recorded environment manifests and the provenance notes under `auxiliary/lascomp` to restore those dependencies. Keep third-party licenses with the corresponding upstream repositories.

## Output and audit files

All drivers write machine-readable JSON/CSV reports. Important files include:

- `metrics.csv` for scene-level UCD/UHD values
- `dataset_means.json` for dataset summaries
- `gate_fields.npz` for the density and consensus fields
- `protocol.json` and `record.json` for input, code and output hashes
- `REPORT_CN.md` for a human-readable run summary

The release manifest lists every source file and its SHA-256 value. Generated point clouds and model files are excluded from the ZIP.

## Citation

If this code supports your research, cite the paper using `CITATION.cff`. Please replace the anonymous author fields with the final bibliographic record before publication.

## License

The source files in this package are released under the MIT License in `LICENSE`. Third-party components remain under their original licenses. The copyright holder should confirm the final license and author attribution before public release.
