# Installation and build order

This is the short operational version of `DEPENDENCY_PROVENANCE.md`. The
release contains source and metadata. It does not contain CUDA toolkits,
compiled extensions, checkpoints or credentials.

## 1. Check the machine

Run `environment/install_full.sh --root /path/to/pointcloud_completion --check` on the
target Linux machine to check for `nvidia-smi`, `nvcc`, GCC and both CUDA
toolchains. `install.py` defaults to a read-only plan. `--execute` creates
isolated prefixes and installs pinned packages. It stops if a prefix already
exists. Use `--resume` only for an environment created by this installer.
Record the NVIDIA driver, GPU, `nvcc`, GCC and Python versions in the run
directory.

If the CUDA 11.6 toolchain is missing, preview and install it with
`install_cuda116_toolchain.sh`. The helper requires Conda and uses a separate
prefix under `ROOT/toolchains/cuda-11.6`. The host must provide CUDA 12.4 or
`CUDA_124_HOME` must point to its toolkit.

## 2. Keep three environments separate

Use the files under `environment/requirements/` as recorded version lists.

| Environment | PyTorch | CUDA toolchain | Main role |
| --- | --- | --- | --- |
| `trellis2` | `2.6.0+cu124` | 12.4 | Qwen, TRELLIS.2 and Ours |
| `compc` | `1.12.1+cu116` | 11.6 | ComPC baseline |
| `pointr` | `1.12.1+cu116` | 11.6 | PoinTr baseline |

Install the matching PyTorch wheel before the ordinary package list. Apply the
build list only after the ordinary packages are present. The installer preserves
the original constraints and applies two validated baseline compatibility
adjustments. It uses wheel 0.45.1 to satisfy the packaging 23.2 pin, and Hub
0.25.2 because Diffusers 0.21.4 imports `cached_download`, which Hub 0.36.2
removed. Both differences are recorded in the install report.

## 3. Build extensions in this order

Run `environment/build_extensions.sh --env trellis2` (or `compc`/`pointr`) to
print the sequence. The source snapshot and commit or SHA-256 must match
`DEPENDENCY_PROVENANCE.md`.

1. Check PyTorch, the CUDA toolkit and the compiler ABI.
2. Build the baseline `simple-knn` and Gaussian rasterizer extensions.
3. Build PointNet2, KNN, Chamfer3D and EMD for `compc` and `pointr`.
4. Build TRELLIS.2 `nvdiffrast`, `nvdiffrec_render`, CuMesh, FlexGEMM and
   `o_voxel` for `trellis2`.
5. Install or build PyTorch3D, Kaolin, FlashAttention, utils3d and nunchaku
   in the `trellis2` prefix.
6. Run the extension imports, plus the nvdiffrast CUDA-context initialization.
   This checks build and load compatibility. It does not replace the recorded
   functional forward/backward probes in the AutoDL restoration procedure.

Do not compile the CUDA 11.6 baseline extensions with a CUDA 12.4 compiler.
The two baseline prefixes have a separate toolchain for this reason.

## 4. Download and verify models

`model_manifest.json` lists 148 records. The generation profile selects 51
files (about 43.38 GiB). The ComPC profile selects 27 files (about 7.64 GiB).
The full upstream inventory is about 135.96 GiB. Four archived local backups
are listed for provenance and are not download targets. No weights are
redistributed. The helper previews by default and will not connect until
`--download` is passed.

```bash
python environment/download_models.py \
  --repo-root /path/to/pointcloud_completion --dry-run

python environment/download_models.py \
  --repo-root /path/to/pointcloud_completion --profile generation --download
```

Use `--dry-run` first. Hugging Face and ModelScope credentials stay in the
user's normal configuration. The two mutable ModelScope repositories are
checked file by file against the stored SHA-256 values.

## 5. Validate before running experiments

Run one scene through `generation/run_vase_06127.py`, inspect its report, and
then run `replay/replay_paper.py`. Only after those checks pass should the
18-scene Ours batch and baseline inference be launched.
