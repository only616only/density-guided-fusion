# Restored environments

The three environment manifests are recorded from the Linux AutoDL run used for the paper experiments.

- `trellis2.*` covers the TRELLIS.2, Qwen and density-fusion pipeline.
- `compc.*` covers the ComPC baseline and its CUDA build requirements.
- `pointr.*` covers the PoinTr baseline and its CUDA build requirements.

These files are version records and constraints. They are not portable installers. The CUDA toolkit, compiler, model checkpoints, upstream repositories and compiled extensions must be installed on the target Linux machine. The public wrappers accept `--root` and use `POINTCLOUD_COMPLETION_ROOT` so that no machine-specific project path is required.

## Rebuild the full environment

The short installation sequence is in [`INSTALL_ORDER.md`](INSTALL_ORDER.md).
The readable provenance summary is in
[`DEPENDENCY_PROVENANCE.md`](DEPENDENCY_PROVENANCE.md). The machine-readable
source, commit, package artifact and selected file hash records are in
[`upstream_sources.json`](upstream_sources.json). The version lists under
[`requirements/`](requirements/) are copied from the recovered Linux setup and
are kept separate for the three PyTorch/CUDA prefixes.

The helper scripts are explicit about the expensive steps. `install_full.sh`
and `install_replay.sh` delegate to `install.py`. Use the unified installer
with a specific environment name for GPU packages.

`install_cuda116_toolchain.sh` installs the separate baseline compiler prefix
under `ROOT/toolchains/cuda-11.6` using NVIDIA's CUDA 11.6.2 Conda channel.
It previews by default and never changes system CUDA. Run it before
`install.py --execute` on a fresh server if the baseline toolchain is absent.
The CUDA 12.4 `nvcc` toolchain must be supplied by the host system or selected
with `CUDA_124_HOME`.

```bash
# Check the target machine and print the recorded order.
bash environment/install_full.sh --root /path/to/pointcloud_completion --check

# Preview and then install the isolated CUDA 11.6 baseline compiler prefix.
bash environment/install_cuda116_toolchain.sh --root /path/to/pointcloud_completion --dry-run

# Build or verify one prefix at a time.
bash environment/build_extensions.sh --env trellis2 --root /path/to/pointcloud_completion

# List the model download plan before using the network.
python environment/download_models.py \
  --repo-root /path/to/pointcloud_completion --dry-run

# Preview the smaller ComPC model set.
python environment/download_models.py \
  --repo-root /path/to/pointcloud_completion --profile compc --dry-run
```

`download_models.py` is preview-only by default. Add `--download` to fetch
models or `--verify-only` to audit a local cache offline. It verifies SHA-256
where recorded and Git blob IDs for pinned Hugging Face files without raw
SHA-256 records. ModelScope revisions are mutable, so those entries require
per-file SHA-256 verification. The inventory has 148 records. Four of them are
archived local configuration backups and are never fetched. The remaining
inventory is approximately 136 GiB, while the default generation selection is
51 files and approximately 43.38 GiB.
