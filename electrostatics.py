"""Electrostatics of point charges (paper, Section 3), with every step commented.

Potential, field and field gradient of a binding site; dipole and quadrupole moments of a
molecule; and the exact and dipole-quadrupole interaction energies.

Units: lengths in Å, charges in e, energies in eV, potential in volts, field in V/Å.
"""
import numpy as np

from models import K_E2


# T1 ---------------------------------------------------------------------------------------
def potential(point, site):
    """V(r) = sum_a K s_a / |r - R_a|   (Coulomb + superposition, Griffiths 2.3)."""
    # site.positions has one row per ion; subtracting broadcasts `point` against every row,
    # so `d` holds the distance from the point to each ion.
    d = np.linalg.norm(np.asarray(point, dtype=float) - site.positions, axis=1)
    # Each ion contributes K s / d; superposition means we simply add the contributions.
    return K_E2 * np.sum(site.charges / d)


# T2 ---------------------------------------------------------------------------------------
def interaction_energy(charges, positions, site):
    """U = sum_n q_n V(r_n): each molecular charge times the site's potential where it sits."""
    # Only molecule–site pairs appear: charges inside the molecule never interact here,
    # which is exactly the interaction energy U of the paper (Section 3.1).
    return float(sum(q * potential(r, site) for q, r in zip(charges, positions)))


# T3 ---------------------------------------------------------------------------------------
def field(point, site):
    """E(r) = sum_a K s_a d / |d|^3 with d = r - R_a (points away from positive ions)."""
    d = np.asarray(point, dtype=float) - site.positions          # one row per ion
    n = np.linalg.norm(d, axis=1)                                 # |d| for each ion
    # (s / |d|^3) scales each row of d; summing the rows adds the ions' fields.
    return K_E2 * np.sum((site.charges / n**3)[:, None] * d, axis=0)


# T4 ---------------------------------------------------------------------------------------
def field_gradient(point, site):
    """G[i, j] = dE_j/dx_i = sum_a K s_a ( delta_ij/|d|^3 - 3 d_i d_j/|d|^5 ).

    Derivation for one ion: E_j = K s d_j / |d|^3. The product rule gives
      dE_j/dx_i = K s [ (dd_j/dx_i) / |d|^3 + d_j * d(|d|^-3)/dx_i ]
                = K s [ delta_ij / |d|^3  - 3 d_j |d|^-4 * (d_i/|d|) ]
                = K s [ delta_ij / |d|^3  - 3 d_i d_j / |d|^5 ].
    Its trace is K s (3/|d|^3 - 3|d|^2/|d|^5) = 0: Gauss's law, no charge at the point.
    """
    G = np.zeros((3, 3))
    for s, R in zip(site.charges, site.positions):
        d = np.asarray(point, dtype=float) - R
        n = np.linalg.norm(d)
        G += K_E2 * s * (np.eye(3) / n**3 - 3.0 * np.outer(d, d) / n**5)
    return G


# T5 ---------------------------------------------------------------------------------------
def dipole(charges, positions, centre=(0.0, 0.0, 0.0)):
    """p = sum_n q_n x_n, with x_n measured from the molecular centre."""
    x = np.asarray(positions, dtype=float) - np.asarray(centre, dtype=float)
    return np.sum(np.asarray(charges, dtype=float)[:, None] * x, axis=0)


def quadrupole(charges, positions, centre=(0.0, 0.0, 0.0)):
    """Q_ij = sum_n q_n (3 x_i x_j - r^2 delta_ij): the professor's (Jackson's) convention, no 1/2."""
    x = np.asarray(positions, dtype=float) - np.asarray(centre, dtype=float)
    Q = np.zeros((3, 3))
    for q, r in zip(charges, x):
        # np.outer(r, r)[i, j] = x_i x_j ; (r @ r) = r^2 ; np.eye(3) = delta_ij
        Q += q * (3.0 * np.outer(r, r) - (r @ r) * np.eye(3))
    return Q


# T6 ---------------------------------------------------------------------------------------
def multipole_energy(charges, positions, site, centre=(0.0, 0.0, 0.0)):
    """Her equation: U ≈ -p·E(0) - (1/6) sum_ij Q_ij dE_j/dx_i (0), everything at the centre."""
    p = dipole(charges, positions, centre)
    Q = quadrupole(charges, positions, centre)
    E0 = field(centre, site)
    G0 = field_gradient(centre, site)
    # np.sum(Q * G0) is the double sum over i and j of Q_ij G_ij (both are symmetric, so the
    # index order does not matter).
    return float(-p @ E0 - np.sum(Q * G0) / 6.0)
