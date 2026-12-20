"""Sections 2.1–2.3, applied to the registered hypotheses and dual GMMs of GenPC."""
import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import logsumexp


REFERENCE_SEEDS = (43, 44, 45)


@dataclass(frozen=True)
class FusionConfig:
    alpha: float = 1.0
    beta: float = 1.0
    k_min: int = 4
    k_max: int = 64
    observation_neighbors: int = 8
    surface_neighbors: int = 16
    consensus_lambda: float = 1.0
    gamma: float = 0.25
    tau: float = 0.0
    log_floor: float = 1e-12

    def __post_init__(self):
        for k in (self.k_min, self.k_max, self.observation_neighbors, self.surface_neighbors):
            if type(k) is not int or k < 1:
                raise ValueError("Neighborhood sizes must be positive integers")
        if self.k_min > self.k_max:
            raise ValueError("k_min must be <= k_max")
        for weight in (self.alpha, self.beta, self.consensus_lambda, self.gamma):
            if not np.isfinite(weight) or weight < 0:
                raise ValueError("Weights must be finite and nonnegative")
        if not np.isfinite(self.tau) or not 0 < self.log_floor < 1:
            raise ValueError("Require finite tau and 0 < log_floor < 1")


def xyz(points, name):
    points = np.ascontiguousarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError(f"{name} must be a nonempty finite N x 3 array")
    return points


def surface_spacing(points, neighbors):
    """Estimate area-equivalent spacing using distinct neighboring surface sites."""
    sites, inverse = np.unique(points, axis=0, return_inverse=True)
    count = min(neighbors, len(sites) - 1)
    if count < 1:
        raise ValueError("The local surface scale requires two distinct sampling sites")
    distance = cKDTree(sites).query(sites, k=[count + 1], workers=4)[0][:, 0]
    return (distance / np.sqrt(count))[inverse.reshape(-1)]


def adaptive_observation_mask(observation, candidate_tree, generated_spacing, residual, config):
    """2.1. Union of radius-constrained, variable-k observation-to-candidate neighbors."""
    h = surface_spacing(observation, config.observation_neighbors)
    radius = config.alpha * h + config.beta * residual
    nearest = candidate_tree.query(observation, workers=4)[1]
    # For m unique neighboring sites in a disk of radius D_m, h_g = D_m / sqrt(m).
    rho = 1.0 / (np.pi * generated_spacing[nearest] ** 2)
    expected = np.pi * radius**2 * rho
    k = np.minimum(np.clip(np.ceil(expected), config.k_min, config.k_max), candidate_tree.n).astype(np.intp)
    mask = np.zeros(candidate_tree.n, dtype=bool)
    ranks = np.arange(1, int(k.max()) + 1)
    for start in range(0, len(observation), 2048):
        block = slice(start, start + 2048)
        distances, indices = candidate_tree.query(observation[block], k=ranks, workers=4)
        valid = (ranks <= k[block, None]) & (distances <= radius[block, None])
        mask[indices[valid]] = True
    return dict(observation_mask=mask, observation_local_spacing=h, observation_radius=radius,
                generated_area_density=rho, adaptive_neighbor_count=k)


def geometric_consensus(candidates, references, generated_spacing, residual, config):
    """2.2. Query each complete registered reference independently in native length units."""
    sigma_q = np.hypot(generated_spacing, residual)
    distances = np.column_stack([cKDTree(ref).query(candidates, workers=4)[0] for ref in references])
    support = np.exp(-0.5 * (distances / sigma_q[:, None]) ** 2)
    mean = support.mean(axis=1)
    # std(s) is homogeneous. Scale before squaring so tiny but representable
    # unequal supports cannot look unanimous when their variance underflows.
    peak = support.max(axis=1)
    relative = np.divide(support, peak[:, None], out=np.zeros_like(support),
                         where=peak[:, None] > 0)
    dispersion = peak * relative.std(axis=1, ddof=0)
    consensus = np.maximum(0, mean - config.consensus_lambda * dispersion)
    return dict(sigma_q=sigma_q, reference_distances=distances, reference_support=support,
                mean_support=mean, support_std=dispersion, consensus=consensus)


def density_gate(observation_mask, density_advantage, consensus, config):
    """2.3. Strict threshold. Zero support has log probability -infinity for gamma > 0."""
    score = density_advantage.copy()
    if config.gamma > 0:
        score += config.gamma * np.log(np.maximum(consensus, config.log_floor))
        score[consensus == 0] = -np.inf
    accepted = ~observation_mask & (score > config.tau)
    return score, accepted


def select_candidates(observation, candidates, references, density_advantage, config, residual=None):
    observation = xyz(observation, "observation")
    candidates = xyz(candidates, "candidates")
    references = [xyz(cloud, f"reference {seed}") for seed, cloud in zip(REFERENCE_SEEDS, references, strict=True)]
    density_advantage = np.asarray(density_advantage, dtype=np.float64)
    if density_advantage.shape != (len(candidates),) or not np.isfinite(density_advantage).all():
        raise ValueError("Each candidate requires a finite log-density difference")
    tree = cKDTree(candidates)
    if residual is None:
        residual = float(np.median(tree.query(observation, workers=4)[0]))
    if not np.isfinite(residual) or residual < 0:
        raise ValueError("Registration residual must be finite and nonnegative")
    spacing = surface_spacing(candidates, config.surface_neighbors)
    fields = adaptive_observation_mask(observation, tree, spacing, residual, config)
    fields.update(geometric_consensus(candidates, references, spacing, residual, config))
    score, accepted = density_gate(fields["observation_mask"], density_advantage, fields["consensus"], config)
    fields.update(epsilon_reg=residual, generated_local_spacing=spacing, density_log_advantage=density_advantage,
                  consensus_density_score=score, accepted_mask=accepted)
    return fields


def log_density(query, model, prefix):
    """Full-covariance log likelihood, using the archived ABCR precision-Cholesky convention."""
    components = []
    for weight, mean, chol in zip(model[prefix + "_weights_"], model[prefix + "_means_"],
                                  model[prefix + "_precisions_cholesky_"], strict=True):
        whitened = query @ chol - mean @ chol
        log_normalizer = np.log(weight) + np.log(np.diag(chol)).sum() - 1.5 * np.log(2 * np.pi)
        components.append(log_normalizer - 0.5 * np.square(whitened).sum(axis=1))
    return logsumexp(np.column_stack(components), axis=1)


def baseline_density(scene_dir, candidates, references):
    """Use the original fit and verify that its saved likelihoods belong to these four inputs."""
    with np.load(scene_dir / "spatial_models.npz") as archive:
        model = dict(archive)
    samples = []
    for seed, ref in zip(REFERENCE_SEEDS, references, strict=True):
        unique = np.unique(ref, axis=0)
        ids = np.random.default_rng(seed).choice(len(unique), 4096, replace=False)
        samples.append(unique[ids])
    np.testing.assert_array_equal(np.concatenate(samples), model["reference_samples"])
    with np.load(scene_dir / "gate_fields.npz") as old:
        ratio = old["ratio"]
        np.testing.assert_array_equal(old["mask"], ratio > 0)
    for start in range(0, len(candidates), 4096):
        block = slice(start, start + 4096)
        query = (candidates[block] - model["center"]) / model["scale"]
        reproduced = log_density(query, model, "shape") - log_density(query, model, "observed")
        np.testing.assert_allclose(ratio[block], reproduced, atol=1e-7, rtol=1e-9)
    return ratio


def read_scan(path):
    # The paper's ASCII scans declare float but serialize double-precision text.
    # Preserve the original tokens' precision, including when PLY declares float32.
    with path.open("rb") as stream:
        header = []
        for line in stream:
            header.append(line.decode("ascii").strip())
            if header[-1] == "end_header":
                break
        else:
            raise ValueError(f"Incomplete PLY header in {path}")
        if "format ascii 1.0" in header:
            start = next(i for i, line in enumerate(header) if line.startswith("element vertex "))
            count = int(header[start].split()[-1])
            names = []
            for line in header[start + 1:]:
                if line.startswith("element ") or line == "end_header":
                    break
                if line.startswith("property "):
                    names.append(line.split()[-1])
            return xyz(np.loadtxt(stream, usecols=[names.index(a) for a in "xyz"], max_rows=count, ndmin=2), path)
    from plyfile import PlyData
    vertices = PlyData.read(path)["vertex"]
    return xyz(np.column_stack([vertices[a] for a in "xyz"]), path)


def write_cloud(path, points, colors):
    from plyfile import PlyData, PlyElement
    dtype = [(n, "<f8") for n in "xyz"]
    if colors is not None:
        dtype.extend((n, "u1") for n in ("red", "green", "blue"))
    vertices = np.empty(len(points), dtype=dtype)
    for col, axis in enumerate("xyz"):
        vertices[axis] = points[:, col]
    if colors is not None:
        for col, channel in enumerate(("red", "green", "blue")):
            vertices[channel] = np.rint(255 * np.clip(colors[:, col], 0, 1))
    PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(path)


def sha256(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


def run_fusion(scene_dir, scan_path, destination, config=None, residual=None):
    """Process a baseline build or a restored scene, publishing only a complete new directory."""
    from fpsample import fps_sampling

    scene_dir, scan_path, destination = map(Path, (scene_dir, scan_path, destination))
    config = FusionConfig() if config is None else config
    if destination.exists():
        raise FileExistsError(destination)
    roles = ("source", *map(str, REFERENCE_SEEDS))
    if (scene_dir / "source.npz").is_file():  # Ogre's new-image registration protocol
        paths = [scene_dir / "source.npz", *(scene_dir / f"ref_{seed}.npz" for seed in REFERENCE_SEEDS)]
    else:
        paths = [scene_dir / f"registration_{role}/aligned.npz" for role in roles]
    with np.load(paths[0]) as source:
        registered_scan = xyz(source["source_pcd_xyz"], "registered observation")
        candidates = xyz(source["target_pcd_xyz"], "registered candidate")
        candidate_rgb = source.get("target_pcd_rgb")
        observed_rgb = source.get("source_pcd_rgb")
    observation = read_scan(scan_path)
    if len(registered_scan) != len(observation):
        raise ValueError("The raw and registered observation counts differ")
    if not np.allclose(registered_scan, observation, atol=1e-6, rtol=0):
        errors, order = cKDTree(registered_scan).query(observation)
        if errors.max() > 1e-6 or len(np.unique(order)) != len(order):
            raise ValueError("Raw scan does not match registration input")
    else:
        order = np.arange(len(observation))
    if observed_rgb is None and (scene_dir / "E_GMM_native.ply").is_file():
        from plyfile import PlyData
        native = PlyData.read(scene_dir / "E_GMM_native.ply")["vertex"]
        if "red" in native.data.dtype.names:
            observed_rgb = np.column_stack([native[n][:len(observation)] for n in ("red", "green", "blue")]) / 255

    references = []
    for path in paths[1:]:
        with np.load(path) as archive:
            np.testing.assert_allclose(archive["source_pcd_xyz"], registered_scan, atol=1e-6, rtol=0)
            references.append(xyz(archive["target_pcd_xyz"], path))
    input_hashes = {role: sha256(path) for role, path in zip(roles, paths)}
    if len(set(input_hashes.values())) != 4:
        raise ValueError("Each generation role requires an independent registration file")
    ratio = baseline_density(scene_dir, candidates, references)
    fields = select_candidates(observation, candidates, references, ratio, config, residual)
    accepted = fields["accepted_mask"]
    points = np.concatenate([observation, candidates[accepted]])
    colors = None
    if observed_rgb is not None and candidate_rgb is not None:
        colors = np.concatenate([observed_rgb[order], candidate_rgb[accepted]])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temporary:
        out = Path(temporary) / "result"
        out.mkdir()
        write_cloud(out / "native.ply", points, colors)
        # The primary fusion is valid even if its support is too small for paper FPS.
        report = dict(config=asdict(config), raw_scan_sha256=sha256(scan_path), aligned_sha256=input_hashes,
                      baseline_gmm_sha256=sha256(scene_dir / "spatial_models.npz"),
                      epsilon_reg=float(fields["epsilon_reg"]),
                      residual_source="median_scan_to_candidate_nn" if residual is None else "supplied",
                      observed=len(observation), candidates=len(candidates), reference_counts=list(map(len, references)),
                      baseline_accepted=int((ratio > 0).sum()), observation_masked=int(fields["observation_mask"].sum()),
                      accepted=int(accepted.sum()), native_count=len(points), eval_count=0)
        if len(points) >= 16384:
            ids = (np.arange(16384) if len(points) == 16384 else
                   fps_sampling(np.ascontiguousarray(points, dtype=np.float32), 16384, start_idx=0))
            fields["evaluation_indices"] = ids
            evaluated = points[ids]
            write_cloud(out / "eval16384.ply", evaluated, None if colors is None else colors[ids])
            distance = cKDTree(evaluated).query(observation, workers=4)[0]
            report.update(eval_count=len(ids), UCD_x10000=float(np.mean(distance**2) * 1e4),
                          UHD_x100=float(distance.max() * 100))
        np.savez_compressed(out / "gate_fields.npz", **fields)
        np.testing.assert_array_equal(read_scan(out / "native.ply"), points)
        (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        out.rename(destination)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene_dir", type=Path, help="Registered scene with its original dual-GMM files")
    cli.add_argument("scan", type=Path, help="Original partial scan PLY")
    cli.add_argument("output", type=Path, help="New output directory")
    cli.add_argument("--config", type=Path, help="JSON overrides for FusionConfig")
    cli.add_argument("--registration-residual", type=float, help="Residual in original scan length units")
    args = cli.parse_args()
    overrides = json.loads(args.config.read_text()) if args.config else {}
    print(json.dumps(run_fusion(args.scene_dir, args.scan, args.output, FusionConfig(**overrides),
                                args.registration_residual), ensure_ascii=False))
