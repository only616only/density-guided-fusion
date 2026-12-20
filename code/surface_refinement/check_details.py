"""Replay checks and fixed read-only audits of the joint and thin structures."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cloudio import sha
from shape_metrics import Evaluator, ply

OUTPUT_ROOT = Path(__file__).resolve().parents[2]


def json_read(path):
    return json.loads(path.read_text())


def csv_write(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--rebuilt-prior", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--release", type=Path, default=OUTPUT_ROOT / "18场景单视角验证_20261215")
    parser.add_argument("--patch", type=Path, default=OUTPUT_ROOT / "座椅与桶身修复_20261215")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    original = args.release / "final/clouds"
    released = args.run / "clouds"
    report = {}
    if args.replay:
        assert sha(args.run / "protocol.json") == sha(args.replay / "protocol.json")
        proof = {}
        for scene in sorted(released.iterdir()):
            other = args.replay / "clouds" / scene.name
            assert json_read(scene / "record.json") == json_read(other / "record.json")
            for filename in ("native.ply", "eval16384.ply", "origin.npz"):
                digest = sha(scene / filename)
                assert digest == sha(other / filename), (scene.name, filename)
                proof[f"{scene.name}/{filename}"] = digest
        assert len(proof) == 54
        report["replay_identical_files"] = proof
    if args.rebuilt_prior:
        hashes = {}
        for scene in sorted(original.iterdir()):
            for filename in ("native.ply", "eval16384.ply", "origin.npz"):
                digest = sha(scene / filename)
                assert digest == sha(args.rebuilt_prior / scene.name / filename), (scene.name, filename)
                hashes[f"{scene.name}/{filename}"] = digest
        assert len(hashes) == 54
        report["previous_release_matches_earlier_independent_rebuild"] = hashes
    sys.path.append(str(args.patch / "code"))
    from eval_chair import assess
    from touch import assess_path

    key = "redwood_09639"
    with np.load(args.release / "comparators" / (key + ".npz"), allow_pickle=False) as data:
        clouds = {"ComPC": data["ComPC"]}
    clouds["Previous"] = ply(original / key / "eval16384.ply")
    clouds["Ours"] = ply(released / key / "eval16384.ply")
    projection = [assess(label, cloud) for label, cloud in clouds.items()]
    connectivity = [assess_path(label, cloud) for label, cloud in clouds.items()]
    csv_write(args.out / "Exe-Chair_接缝投影.csv", projection)
    csv_write(args.out / "Exe-Chair_三维连通.csv", connectivity)
    report["exe_chair"] = dict(projection=projection, connectivity=connectivity,
                              eval_ply_matches_previous_development_case=sha(released / key / "eval16384.ply") ==
                              sha(args.patch / "clouds" / key / "eval16384.ply"))

    key = "synthetic_teapot"
    native_prior = ply(original / key / "native.ply")
    with np.load(original / key / "origin.npz", allow_pickle=False) as source:
        arch_mask, scale = source["native_arch"], float(source["h"])
    arch = native_prior[arch_mask]
    native = ply(released / key / "native.ply")
    output = ply(released / key / "eval16384.ply")
    with np.load(released / key / "origin.npz", allow_pickle=False) as source:
        evaluated_arch = arch_mask[source["mixed_indices"]]
    np.testing.assert_array_equal(native[arch_mask], arch)
    sampled = output[evaluated_arch]
    links = cKDTree(sampled).query_pairs(1.4 * scale, output_type="ndarray")
    graph = coo_matrix((np.ones(len(links), dtype=np.uint8), links.T), shape=(len(sampled), len(sampled)))
    count, labels = connected_components(graph, directed=False)
    report["teapot"] = dict(exact_arch_native_points=len(arch), arch_eval_points=len(sampled),
                            arch_components_at_1_4_h=count, largest_component_points=int(np.bincount(labels).max()))

    key = "redwood_06830"
    with np.load(args.release / "comparators" / (key + ".npz"), allow_pickle=False) as data:
        gt, scan, compc = data["gt"], data["scan"], data["ComPC"]
    evaluator = Evaluator(scan, gt)
    top = evaluator.missing[evaluator.missing[:, 1] > gt[:, 1].max() - 0.25 * np.ptp(gt[:, 1])]
    report["tricycle_upper_quarter"] = dict(
        missing_reference_points=len(top),
        hits_at_1_pctD={label: int(np.count_nonzero(cKDTree(cloud).query(top)[0] <= evaluator.tol))
                        for label, cloud in (("ComPC", compc), ("Previous", ply(original / key / "eval16384.ply")),
                                             ("Ours", ply(released / key / "eval16384.ply")))})
    (args.out / "复跑与结构复核.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("Checked replay, seat joint and separate thin structures", flush=True)


if __name__ == "__main__":
    main()
