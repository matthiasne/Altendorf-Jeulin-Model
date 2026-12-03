"""
Regression test for calculate_forces.

Freezes the forces and objective computed by the current (object-based)
implementation on several fixed configurations, so that any rewrite of the
force code can be checked against them.

Create or update the reference data (only when the physics is meant to change):
    python tests/test_force_regression.py --regenerate
Run the tests:
    pytest tests/test_force_regression.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

import Altendorf_Jeulin_Model.FiberModel as fm
import Altendorf_Jeulin_Model.utils.SpatialHashing as sh
from Altendorf_Jeulin_Model.CalculateForces import calculate_forces
from Altendorf_Jeulin_Model.ContactModel import find_contact_candidates
from Altendorf_Jeulin_Model.utils.rv_utils import schladitz_distribution

REF = Path(__file__).parent / "data" / "force_reference.npz"

# Each configuration exercises a different code path of calculate_forces.
CONFIGS = {
    # few contacts, mostly spring and angle forces
    "sparse": dict(n=40, L=40.0, R=2.0, beta=1.0, periodic=True),
    # many overlapping pairs, repulsion dominates
    "dense": dict(n=200, L=40.0, R=2.0, beta=1.0, periodic=True),
    # nearly parallel fibres: long side-by-side overlaps
    "aligned": dict(n=120, L=40.0, R=2.0, beta=0.1, periodic=True),
    # different radii: r1 + r2 and the radius-dependent spring length
    "random_radius": dict(n=120, L=40.0, R=stats.uniform(1.5, 1.0), beta=1.0, periodic=True),
    # non-periodic distances and grid
    #"nonperiodic": dict(n=120, L=40.0, R=2.0, beta=1.0, periodic=False),
    # contact forces from a shortlist
    "contact": dict(n=120, L=40.0, R=2.0, beta=1.0, periodic=True, contact=True),
}

IMAGE_SIZE = np.array([60, 60, 60])
HARDCORE_RATIO = 1.1
REPULSION_FACTOR = 1.1
R_MAX = 2.5  # largest radius used in any configuration


def make_system(cfg):
    beta = cfg["beta"]
    return fm.initialize_fiber_system_AJ(
        cfg["n"], cfg["L"], cfg["R"],
        lambda rng: schladitz_distribution(beta, rng),
        IMAGE_SIZE, 10, 100, seed=1,
    )


def compute(name, cell_factor=5.0):
    """Forces (flattened) and optim_sum for one configuration."""
    cfg = CONFIGS[name]
    fs = make_system(cfg)
    periodic = cfg["periodic"]
    shortlist = []
    if cfg.get("contact", False):
        shortlist = find_contact_candidates(fs, IMAGE_SIZE, is_periodic=periodic,
                                            interaction_distance=0.5 * R_MAX)
    grid = sh.SpatialHashing(IMAGE_SIZE, cell_factor * R_MAX)
    grid.add_fiber_system(fs, periodic)
    out = calculate_forces(grid, fiber_system=fs, is_periodic=periodic, shortlist=shortlist,
                           hardcore_ratio=HARDCORE_RATIO, repulsion_factor=REPULSION_FACTOR,
                           contact_distance=0.1 * R_MAX)
    forces = np.array([b.force[k] for f in fs for b in f.balls for k in range(3)])
    return forces, out[-1]


@pytest.mark.parametrize("name", CONFIGS)
def test_forces_match_reference(name):
    ref = np.load(REF)
    forces, optim_sum = compute(name)
    np.testing.assert_allclose(forces, ref[f"{name}_forces"], rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(optim_sum, ref[f"{name}_optim_sum"], rtol=1e-12)


@pytest.mark.parametrize("name", CONFIGS)
def test_cell_size_does_not_change_forces(name):
    """The grid is only a search structure: any cell size at least as wide as
    the interaction distance must give the same forces."""
    min_factor = 2 * HARDCORE_RATIO * REPULSION_FACTOR  # in units of R_MAX
    f_big, s_big = compute(name, cell_factor=5.0)
    f_small, s_small = compute(name, cell_factor=min_factor + 0.05)
    np.testing.assert_allclose(f_small, f_big, rtol=1e-12, atol=1e-10)
    np.testing.assert_allclose(s_small, s_big, rtol=1e-12)


if __name__ == "__main__" and "--regenerate" in sys.argv:
    data = {}
    for name in CONFIGS:
        forces, optim_sum = compute(name)
        data[f"{name}_forces"] = forces
        data[f"{name}_optim_sum"] = optim_sum
        print(f"{name}: {forces.size // 3} balls, optim_sum {optim_sum:.6g}")
    REF.parent.mkdir(exist_ok=True)
    np.savez(REF, **data)
    print("saved", REF, "with", sorted(np.load(REF).files))
