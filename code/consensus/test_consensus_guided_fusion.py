"""Independent formula checks for §§2.1–2.3. Run with python -m unittest."""
import unittest

import numpy as np
from scipy.spatial.distance import cdist

from consensus_guided_fusion import FusionConfig, density_gate, geometric_consensus, select_candidates


class ConsensusFusionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(24)
        self.observation = rng.normal(size=(11, 3))
        self.candidates = rng.normal(size=(71, 3))
        self.references = [rng.normal(size=(n, 3)) for n in (29, 47, 89)]
        self.ratio = rng.normal(size=71)
        self.config = FusionConfig(k_min=1, k_max=8, observation_neighbors=4, surface_neighbors=5,
                                   alpha=0.7, beta=0.2, gamma=0.4, consensus_lambda=0.6, tau=-0.25)

    def test_against_direct_pairwise_formula(self):
        cfg = self.config
        residual = 0.13
        f = select_candidates(self.observation, self.candidates, self.references, self.ratio, cfg, residual)
        d_oo = np.sort(cdist(self.observation, self.observation), axis=1)
        d_gg = np.sort(cdist(self.candidates, self.candidates), axis=1)
        d_og = cdist(self.observation, self.candidates)
        radius = cfg.alpha * d_oo[:, 4] / np.sqrt(4) + cfg.beta * residual
        rho = 5 / (np.pi * d_gg[d_og.argmin(axis=1), 5]**2)
        expected = np.pi * radius**2 * rho
        k = np.clip(np.ceil(expected), cfg.k_min, cfg.k_max).astype(int)
        self.assertTrue(np.any(k != np.clip(np.rint(expected), cfg.k_min, cfg.k_max)))
        mask = np.zeros(len(self.candidates), dtype=bool)
        for i, neighbors in enumerate(k):
            indices = np.argsort(d_og[i])[:neighbors]
            mask[indices[d_og[i, indices] <= radius[i]]] = True
        np.testing.assert_allclose(f["observation_radius"], radius)
        np.testing.assert_allclose(f["generated_area_density"], rho)
        np.testing.assert_array_equal(f["adaptive_neighbor_count"], k)
        np.testing.assert_array_equal(f["observation_mask"], mask)

        sigma = np.hypot(d_gg[:, 5] / np.sqrt(5), residual)
        distances = np.stack([cdist(self.candidates, ref).min(axis=1) for ref in self.references], axis=1)
        support = np.exp(-0.5 * (distances / sigma[:, None])**2)
        mean = support.sum(axis=1) / 3
        sd = np.sqrt(((support - mean[:, None])**2).sum(axis=1) / 3)
        consensus = np.maximum(0, mean - cfg.consensus_lambda * sd)
        score = self.ratio + cfg.gamma * np.log(np.maximum(cfg.log_floor, consensus))
        score[consensus == 0] = -np.inf
        for key, expected_values in (("sigma_q", sigma), ("reference_distances", distances),
                                     ("reference_support", support), ("mean_support", mean),
                                     ("support_std", sd), ("consensus", consensus), ("consensus_density_score", score)):
            np.testing.assert_allclose(f[key], expected_values, atol=1e-14)
        np.testing.assert_array_equal(f["accepted_mask"], ~mask & (score > cfg.tau))

    def test_support_threshold_and_zero(self):
        cfg = FusionConfig(gamma=1, tau=2)
        mask = np.array([True, False, False, False, False])
        ratio = np.array([500., 500., 2., 2.001, 500.])
        support = np.array([1., 0., 1., 1., 1e-250])
        score, accepted = density_gate(mask, ratio, support, cfg)
        np.testing.assert_array_equal(accepted, [False, False, False, True, True])
        self.assertTrue(np.isneginf(score[1]))
        self.assertAlmostEqual(score[-1], 500 + np.log(cfg.log_floor))
        _, disabled = density_gate(mask, ratio, support, FusionConfig(gamma=0, tau=2))
        np.testing.assert_array_equal(disabled, ~mask & (ratio > 2))

    def test_tiny_inconsistent_support_is_not_unanimity(self):
        # Off-Can case, supports of order 1e-235 have variances below float64 range.
        q = np.zeros((1, 3))
        def evaluate(distances):
            references = [np.array([[d, 0., 0.]]) for d in distances]
            return geometric_consensus(q, references, np.ones(1), 0., FusionConfig())

        values = np.array([2.30063e-235, 3.47184e-241, 5.93864e-247])
        f = evaluate(np.sqrt(-2 * np.log(values)))
        self.assertAlmostEqual(f["support_std"][0] / values[0], (values/values[0]).std(), places=12)
        self.assertEqual(f["consensus"][0], 0.)
        _, accepted = density_gate(np.array([False]), np.array([311.]), f["consensus"], FusionConfig())
        self.assertFalse(accepted[0])
        self.assertGreater(evaluate([33., 33., 33.])["consensus"][0], 0.)
        self.assertEqual(evaluate([90., 91., 92.])["consensus"][0], 0.)

    def test_one_reference_and_lambda(self):
        q = np.zeros((1, 3))
        refs = [q, q + 30., q + 40.]
        for penalty, expected in [(1., 0.), (0.5, (1.-0.5*np.sqrt(2.))/3.)]:
            cfg = FusionConfig(consensus_lambda=penalty)
            f = geometric_consensus(q, refs, np.ones(1), 0., cfg)
            self.assertAlmostEqual(f["consensus"][0], expected)
            for gamma in [1.e-9, 0.25]:
                _, keep = density_gate(np.array([False]), np.array([10.]), f["consensus"],
                                       FusionConfig(gamma=gamma))
                self.assertEqual(bool(keep[0]), penalty == 0.5)

    def test_radius_boundary_and_no_forced_match(self):
        obs = np.array([[0., 0, 0], [4., 0, 0]])
        cand = np.array([[1., 0, 0], [-1.01, 0, 0], [40., 0, 0]])
        refs = [cand + shift for shift in (0.01, 0.02, 0.03)]
        cfg = FusionConfig(alpha=0.25, beta=0, k_min=4, k_max=8)
        f = select_candidates(obs, cand, refs, np.ones(3), cfg, residual=0)
        np.testing.assert_array_equal(f["adaptive_neighbor_count"], 3)
        np.testing.assert_array_equal(f["observation_mask"], [True, False, False])

    def test_scale_and_reference_permutation(self):
        f = select_candidates(self.observation, self.candidates, self.references, self.ratio, self.config)
        shift = np.array([13, -2, 1])
        transformed = lambda a: 9 * a + shift
        g = select_candidates(transformed(self.observation), transformed(self.candidates),
                              [transformed(r) for r in reversed(self.references)], self.ratio, self.config)
        np.testing.assert_allclose(g["observation_radius"], 9 * f["observation_radius"])
        np.testing.assert_allclose(g["reference_support"][:, ::-1], f["reference_support"], atol=1e-13)
        np.testing.assert_array_equal(g["accepted_mask"], f["accepted_mask"])

    def test_duplicate_sites_and_three_reference_requirement(self):
        candidates = np.repeat(self.candidates, 2, axis=0)
        f = select_candidates(self.observation, candidates, self.references, self.ratio.repeat(2), self.config)
        np.testing.assert_allclose(f["sigma_q"][::2], f["sigma_q"][1::2])
        self.assertTrue(np.isfinite(f["consensus"]).all())
        with self.assertRaises(ValueError):
            select_candidates(self.observation, self.candidates, self.references[:2], self.ratio, self.config)


if __name__ == "__main__":
    unittest.main()
