"""Unit tests for echoaudit.metrics (mass-action threshold & exact 2^L Shapley attribution)."""
import numpy as np
import pytest

from echoaudit.metrics import (
    exact_shapley_shares,
    mass_action_margin_log2,
    mass_action_threshold,
    molecular_ownership_share,
)


@pytest.mark.parametrize("f", [0.001, 0.01, 0.05, 0.25, 0.5, 0.9])
def test_mass_action_exact_50pct_boundary(f):
    r_star = mass_action_threshold(f)
    assert np.isclose(molecular_ownership_share(f, r_star), 0.5, atol=1e-12)
    assert np.isclose(mass_action_margin_log2(f, r_star), 0.0, atol=1e-12)
    assert molecular_ownership_share(f, r_star * 2.0) > 0.5
    assert molecular_ownership_share(f, r_star * 0.5) < 0.5


def test_shapley_axioms_efficiency_null_player_and_symmetry():
    # 7 lineages x 100 genes; signature genes 0..4 expressed ONLY identically in lineages 1 and 3, zero elsewhere
    rng = np.random.default_rng(7)
    counts = rng.uniform(1.0, 5.0, size=(7, 100))
    counts[:, 0:5] = 0.0
    counts[1, 0:5] = 50.0
    counts[3, 0:5] = 50.0

    shares = exact_shapley_shares(counts, [0, 1, 2, 3, 4])
    assert shares.shape == (7,)
    # Efficiency: sums to 1.0
    assert np.isclose(shares.sum(), 1.0, atol=1e-12)
    # Null players (lineages with 0 expression on signature genes) get 0.0
    for null_i in [0, 2, 4, 5, 6]:
        assert np.isclose(shares[null_i], 0.0, atol=1e-12)
    # Symmetry: lineages 1 and 3 get identical 0.5 share
    assert np.isclose(shares[1], 0.5, atol=1e-12)
    assert np.isclose(shares[3], 0.5, atol=1e-12)


def test_shapley_scale_invariance():
    rng = np.random.default_rng(123)
    counts = rng.exponential(2.0, size=(7, 80))
    counts[2, 0:6] += 40.0
    s1 = exact_shapley_shares(counts, [0, 1, 2, 3, 4, 5])
    s2 = exact_shapley_shares(counts * 17.3, [0, 1, 2, 3, 4, 5])
    assert np.allclose(s1, s2, atol=1e-12)
