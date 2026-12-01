"""Automatic checks for electrostatics.py. Run:  python -m pytest -q

Each test checks one physical fact; a failure message says what was expected.
"""
import numpy as np
import pytest

from electrostatics import (
    dipole,
    field,
    field_gradient,
    interaction_energy,
    multipole_energy,
    potential,
    quadrupole,
)
from geometry import linear_axis_rotation, methane_rotation, place, rotation_matrix
from models import CH4, CO2, K_E2, MOLECULES, N2, Site, one_ion

RNG = np.random.default_rng(421)


def random_site(n=3):
    """A few random point charges, all at least 3 Å from the origin."""
    dirs = RNG.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=1)[:, None]
    return Site("random", RNG.uniform(-1, 1, n), dirs * RNG.uniform(3, 5, n)[:, None])


# --- models -----------------------------------------------------------------------------
@pytest.mark.parametrize("name", MOLECULES)
def test_models_are_neutral(name):
    assert abs(MOLECULES[name].charges.sum()) < 1e-12, f"{name} is not neutral"


# --- potential -----------------------------------------------------------------------------
def test_potential_of_one_charge():
    site = Site("one", [1.0], [[0, 0, 0]])
    assert potential([0, 0, 2.0], site) == pytest.approx(K_E2 / 2, rel=1e-9)


def test_potential_adds_up():
    site = Site("two", [1.0, -2.0], [[0, 0, 0], [0, 0, 4.0]])
    expected = K_E2 * (1.0 / 1.0 - 2.0 / 3.0)
    assert potential([0, 0, 1.0], site) == pytest.approx(expected, rel=1e-9)


# --- interaction energy ----------------------------------------------------------------------
def test_energy_of_two_point_charges():
    site = Site("ion", [1.0], [[0, 0, 3.0]])
    assert interaction_energy([-1.0], [[0, 0, 0]], site) == pytest.approx(-K_E2 / 3, rel=1e-9)


def test_co2_next_to_one_ion():
    """Section 4.1: the proposal's -0.36 eV (end-on) and +0.15 eV (side-on) at 3.5 Å."""
    site = one_ion(3.5)
    end_on = interaction_energy(CO2.charges, place(CO2, linear_axis_rotation(0.0)), site)
    side_on = interaction_energy(CO2.charges, place(CO2, linear_axis_rotation(90.0)), site)
    assert end_on == pytest.approx(-0.3554, abs=5e-4)
    assert side_on == pytest.approx(+0.1462, abs=5e-4)


# --- field -------------------------------------------------------------------------------------
def test_field_of_one_charge():
    site = Site("one", [1.0], [[0, 0, 0]])
    assert np.allclose(field([0, 0, 2.0], site), [0, 0, K_E2 / 4], rtol=1e-9)


def test_field_is_minus_gradient_of_potential():
    site, r, h = random_site(), RNG.normal(size=3) * 0.5, 1e-5
    numeric = [-(potential(r + h * e, site) - potential(r - h * e, site)) / (2 * h) for e in np.eye(3)]
    assert np.allclose(field(r, site), numeric, rtol=1e-6, atol=1e-8)


# --- field gradient --------------------------------------------------------------------------
def test_field_gradient_matches_field():
    site, r, h = random_site(), RNG.normal(size=3) * 0.5, 1e-5
    G = field_gradient(r, site)
    for i, e in enumerate(np.eye(3)):
        numeric_row = (field(r + h * e, site) - field(r - h * e, site)) / (2 * h)
        assert np.allclose(G[i], numeric_row, rtol=1e-5, atol=1e-7), f"row {i} (d/dx_{i}) is off"


def test_field_gradient_is_symmetric_and_traceless():
    """Curl E = 0 makes G symmetric; Gauss's law (no charge at the point) makes its trace zero."""
    G = field_gradient(RNG.normal(size=3) * 0.5, random_site(5))
    assert np.allclose(G, G.T, atol=1e-10), "G should be symmetric"
    assert abs(np.trace(G)) < 1e-9 * np.abs(G).max(), "the trace of G should be zero"


# --- dipole and quadrupole -------------------------------------------------------------------
def test_dipole_of_a_pair():
    assert np.allclose(dipole([-1.0, 1.0], [[0, 0, -0.5], [0, 0, 0.5]]), [0, 0, 1.0])


def test_quadrupole_convention_co2():
    Q = quadrupole(CO2.charges, CO2.positions)
    assert np.allclose(np.diag(Q), [0.94192, 0.94192, -1.88384], atol=1e-4), (
        "Q_zz should be 2 * sum(q z^2) = -1.884 e·Å² in Jackson's convention")
    assert np.allclose(Q - np.diag(np.diag(Q)), 0, atol=1e-12)


def test_quadrupole_is_traceless():
    q = RNG.uniform(-1, 1, 6)
    Q = quadrupole(q, RNG.normal(size=(6, 3)))
    assert abs(np.trace(Q)) < 1e-10
    assert np.allclose(Q, Q.T)


def test_methane_has_no_dipole_or_quadrupole():
    pos = place(CH4, rotation_matrix(RNG.normal(size=3), 37.0))   # any orientation
    assert np.allclose(dipole(CH4.charges, pos), 0, atol=1e-12)
    assert np.allclose(quadrupole(CH4.charges, pos), 0, atol=1e-12)


# --- dipole-quadrupole formula ---------------------------------------------------------------
@pytest.mark.parametrize(
    "molecule, R, d, tolerance",
    [
        (CO2, linear_axis_rotation(0.0), 12.0, 0.02),
        (CO2, linear_axis_rotation(90.0), 12.0, 0.02),
        (N2, linear_axis_rotation(30.0), 10.0, 0.01),
        (CO2, linear_axis_rotation(70.0), 25.0, 0.005),
    ],
)
def test_multipole_energy_matches_exact_far_away(molecule, R, d, tolerance):
    """Far from the ion, the truncated dipole-quadrupole formula must approach the exact Coulomb sum."""
    site, pos = one_ion(d), place(molecule, R)
    exact = interaction_energy(molecule.charges, pos, site)
    approx = multipole_energy(molecule.charges, pos, site)
    assert approx == pytest.approx(exact, rel=tolerance)


def test_multipole_energy_of_a_dipole():
    """A pure dipole in a field: only -p·E survives."""
    site = Site("ion", [1.0], [[0, 0, 20.0]])
    charges, pos = [-0.1, 0.1], [[0, 0, -0.05], [0, 0, 0.05]]
    expected = -(0.1 * 0.1) * (-K_E2 / 20.0**2)     # p_z = +0.01 e·Å, E_z = -K/400 at the origin
    assert multipole_energy(charges, pos, site) == pytest.approx(expected, rel=1e-6)


def test_methane_rotation_path_is_rigid():
    """The orientation paths only rotate: distances inside the molecule never change."""
    for alpha in (-54.7356, 0.0, 125.2644):
        pos = place(CH4, methane_rotation(alpha))
        assert np.allclose(np.linalg.norm(pos[1:] - pos[0], axis=1), 1.09)
