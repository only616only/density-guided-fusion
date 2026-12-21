# Dependency and source provenance

This record describes the Linux environments and source snapshots used for the
paper experiments. The machine specific restored prefixes are not included in
the release. Their versions are recorded in `requirements/`, and individual
source records are in [`upstream_sources.json`](upstream_sources.json).

## Recorded runtime environments

| Environment | Python | PyTorch | PyTorch CUDA build | Build toolkit |
| --- | --- | --- | --- | --- |
| `trellis2` | 3.10.21 | 2.6.0+cu124 | CUDA 12.4 | CUDA 12.4 |
| `compc` | 3.10.20 | 1.12.1+cu116 | CUDA 11.6 | CUDA 11.6 |
| `pointr` | 3.10.20 | 1.12.1+cu116 | CUDA 11.6 | CUDA 11.6 |

The recorded AutoDL validation also used GCC 11.4 and an RTX 4090. A target
machine needs its own compatible NVIDIA driver, toolkit and compiler. Keep the
three environments separate because their PyTorch and CUDA versions differ.

## Confirmed upstream revisions

The commits below were read from the recovered Git metadata or the pinned
dependency plan. The JSON manifest records their environment and source
location, along with selected source-file SHA-256 values where a local copy was
available.

| Component | Repository | Commit | Environment |
| --- | --- | --- | --- |
| GenPC | `liannuaa/GenPC` | `bac9e7b59f4fea0eaaa936f24ef60f342f349829` | trellis2 |
| ComPC | `Tianxinhuang/ComPC` | `53214fff94465797d1cd75a3a0ccc0a4ff1767aa` | compc |
| PoinTr | `yuxumin/PoinTr` | `4603257ed3db9e7dad349b712e1b2fe0da207015` | pointr |
| nvdiffrast | `NVlabs/nvdiffrast` | `253ac4fcea7de5f396371124af597e6cc957bfae` | trellis2 |
| nvdiffrec render utilities | `JeffreyXiang/nvdiffrec` | `b296927cc7fd01c2ac1087c8065c4d7248f72da4` | trellis2 |
| CuMesh | `JeffreyXiang/CuMesh` | `12289e1062f0603f2f0d0771b02e1395d247f26f` | trellis2 |
| FlexGEMM | `JeffreyXiang/FlexGEMM` | `6dd94a859c26ee8246888502eada3dd8ad85532e` | trellis2 |
| nvdiffrast | `NVlabs/nvdiffrast` | `c5caf7bdb8a2448acc491a9faa47753972edd380` | compc, pointr |
| PyTorch3D | `facebookresearch/pytorch3d` | `e73a7e7bfc580d1f9225ad9ff7d2c753c320aabd` | trellis2 |
| utils3d | `EasternJournalist/utils3d` | `9a4eb15e4021b67b12c460c7057d642626897ec8` | trellis2 |
| accelerate | `huggingface/accelerate` | `4617be37602ba39780de7939fcc8475610614488` | compc, pointr |
| kiui | `ashawkey/kiuikit` | `fa5a2058fecc1753a44bf87a5371e2b1b7a4ad94` | compc, pointr |
| MVDream | `bytedance/MVDream` | `618f84476c88e04adaf588133be2830142b9956d` | compc, pointr |
| PointNet2 | `erikwijmans/Pointnet2_PyTorch` | `b5ceb6d9ca0467ea34beb81023f96ee82228f626` | compc, pointr |
| simple-knn | `dreamgaussian/dreamgaussian` | `69a3c7065d580da124dc0bf2e9a21cd3b7973b35` | compc, pointr |
| Chamfer3D and EMD | `AllenXiangX/SnowflakeNet` | `0880ba1e1bf1c135d276aa0044f0acd38c44d94e` | compc, pointr |

The source was not always taken as a clean checkout of an upstream commit.
ComPC, GenPC and PoinTr were recovered project trees. ComPC's Git status
reported generated Python bytecode changes in the recovered checkout. The
source commits still identify the tracked project revision. Frozen generation
controls record their source files independently in `upstream_sources.json`.

## Snapshot only sources

Some source trees did not contain a trustworthy standalone Git revision.
Their commit field is explicitly `null` in the JSON manifest.

- TRELLIS.2 and its `o_voxel` component were embedded under the restored GenPC
  tree. The manifest records their project relative locations and selected
  file hashes. The TRELLIS.2 checkpoint revision is recorded separately in
  `model_manifest.json` and does not establish the code commit.
- KNN_CUDA was restored from the `unique1i/knn_cuda` master archive after the
  original PoinTr fork could not be recovered. The source note and original
  archive fingerprint are retained with the selected file hashes.
- ComPC's modified Gaussian rasterizer and the TRELLIS.2 EMD source were
  isolated from archive 09. The same selected EMD files and rasterizer source
  files also appear in archive 01. The rasterizer's 443-file build-input tree
  hash is recorded as
  `5008fd9732d97f979a0f0169e7db75e90ef86d99e2314d0d715b05952bbc05b4`.
- The four PoinTr native extension source trees are part of the pinned PoinTr
  commit. Their recorded source-file hashes come from the recovered source
  inventory and are listed separately in the JSON.

Never infer a commit for an embedded or source-only tree from a model revision,
package version, directory name or a nearby project's Git commit.

## CUDA and special package artifacts

The baseline environments use nvdiffrast 0.3.1 from the source files checked
against commit `c5caf7bdb8a2448acc491a9faa47753972edd380`. TRELLIS.2 uses
nvdiffrast 0.4.0 from the separate source tree at commit
`253ac4fcea7de5f396371124af597e6cc957bfae`.

The following distributions are recorded with their package versions, wheel
names and SHA-256 values in `upstream_sources.json`:

- Nunchaku 1.0.1+torch2.6
- FlashAttention 2.7.3
- Kaolin 0.18.0
- The compatibility Hugging Face Hub wheel used by the two baseline prefixes

The Nunchaku wheel hash is from the recovered environment's direct download
record. The FlashAttention wheel hash is from the same record. The Kaolin wheel
was downloaded and fingerprinted during restoration. Its hash confirms that
restored artifact and is not an original-machine wheel hash.

The baseline plan recorded `huggingface-hub==0.36.2`. Its diffusers 0.21.4
package imports `cached_download`, which was removed in that Hub version. The
finish procedure installed the verified `huggingface-hub==0.25.2` wheel for
both baseline prefixes. This is a recorded compatibility adjustment, not a
claim that the original pin remained active.

## Source archives and file hashes

The original recovery archive fingerprints and the selected source hashes are
captured in `upstream_sources.json`. For source-only inputs, selected files
are hashed before environment-specific build adjustments. Where a build
procedure makes an adjustment, it must preserve a patch and both original and
modified hashes in its build log.

The archive hash identifies the recovery package used to obtain files. It does
not imply that every file in that archive belongs to the project's upstream
repository. For this reason the manifest records both the archive and source
repository when the evidence supports both.

## Installation order

Use [`INSTALL_ORDER.md`](INSTALL_ORDER.md) for the operational sequence. It
describes the isolated environments, CUDA extension order, model verification
and experiment checks. The version files under `requirements/` remain the
package-level record; this document does not replace them.
