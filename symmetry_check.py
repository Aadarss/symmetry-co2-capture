"""Numerical check of the symmetry predictions (paper, Section 3.3 and Tables 2-3), and the
random-orientation check of Section 4.2.

Run:  python symmetry_check.py

Idea. Each multipole order l has one rotation-invariant "size", so it can be tested without
picking an orientation (it uses the addition theorem for Legendre polynomials, P_l):

  molecule, l-pole:   M_l^2 = sum_n sum_m q_n q_m (r_n r_m)^l P_l(cos g_nm)
  site, l-th order:   S_l^2 = sum_a sum_b s_a s_b P_l(cos g_ab) / (R_a R_b)^(l+1)

Here g is the angle between the two position vectors. M_l = 0 means the molecule has no
l-pole. S_l = 0 means the site's potential has no order-l part at the centre, so all l-th
derivatives of V vanish there: l=1 is E, l=2 the gradient dE, l=3 is d2E, l=4 is d3E.
The term coupling a molecule's l-pole to the site falls off as 1/d^(l+1), and it can be
non-zero only if both M_l and S_l are.
"""
import numpy as np
from numpy.polynomial import legendre

from electrostatics import interaction_energy
from geometry import ALPHA_FACE, ALPHA_VERTEX, linear_axis_rotation, methane_rotation, place, rotation_matrix
from models import CH4, CO2, MOLECULES, N2, SITES

NAMES = {0: "monopole", 1: "dipole", 2: "quadrupole", 3: "octupole", 4: "hexadecapole"}
SITE_TERMS = {1: "E", 2: "dE", 3: "d2E", 4: "d3E"}


def P(l, x):
    return legendre.legval(x, [0] * l + [1])


def cos_matrix(pos):
    n = np.linalg.norm(pos, axis=1)
    safe = np.where(n > 0, n, 1.0)
    u = pos / safe[:, None]
    return np.clip(u @ u.T, -1, 1), n


def molecule_size(mol, l):
    c, r = cos_matrix(mol.positions)
    q = mol.charges
    return np.sqrt(max(0.0, float(np.sum(np.outer(q, q) * np.outer(r**l, r**l) * P(l, c)))))


def site_size(site, l):
    c, R = cos_matrix(site.positions)
    s = site.charges
    return np.sqrt(max(0.0, float(np.sum(np.outer(s, s) * P(l, c) / np.outer(R, R) ** (l + 1)))))


def decay_exponent(mol, rotation, make_site, d1=20.0, d2=40.0):
    """Slope of log|U| versus log d far away: -(l+1) for the leading surviving l-pole."""
    pos = place(mol, rotation)
    u1 = interaction_energy(mol.charges, pos, make_site(d1))
    u2 = interaction_energy(mol.charges, pos, make_site(d2))
    return np.log(abs(u2) / abs(u1)) / np.log(d2 / d1)


def random_orientation_check(n=20000, d=3.5, seed=1):
    """Paper Sec. 4.2: does any random orientation beat the lowest energy on the orientation path?

    Returns the largest amount (eV) by which a random orientation lies below the path minimum.
    """
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(n, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1)[:, None]).T       # random unit quaternions
    rotations = np.stack([
        np.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], axis=-1),
        np.stack([2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], axis=-1),
        np.stack([2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)], axis=-1)], axis=1)
    paths = {"CO2": (CO2, linear_axis_rotation, 0.0), "N2": (N2, linear_axis_rotation, 0.0),
             "CH4": (CH4, methane_rotation, ALPHA_VERTEX)}
    worst = 0.0
    for make in SITES.values():
        site = make(d)
        for mol, rotation, offset in paths.values():
            path = min(interaction_energy(mol.charges, place(mol, rotation(a + offset)), site)
                       for a in np.linspace(0.0, 180.0, 181))
            best = min(interaction_energy(mol.charges, place(mol, R), site) for R in rotations)
            worst = max(worst, path - best)
    return worst


def main():
    tiny = 1e-6   # anything smaller is floating-point round-off
    print("Which molecular moments are non-zero (size M_l, units e·Å^l)")
    for name, mol in MOLECULES.items():
        row = []
        for l in range(0, 5):
            m = molecule_size(mol, l)
            row.append(f"{NAMES[l]}={'0' if m < tiny else f'{m:.3f}'}")
        print(f"  {name:4s} " + "  ".join(row))

    print("\nWhich site terms are non-zero at the centre (size S_l at d = 1 Å)")
    for site_name, make in SITES.items():
        site = make(1.0)
        row = [f"{SITE_TERMS[l]}={'0' if site_size(site, l) < tiny else f'{site_size(site, l):.3f}'}"
               for l in range(1, 5)]
        print(f"  {site_name:9s} " + "  ".join(row))

    print("\nFar-field decay exponent of the exact energy (expect -(l+1))")
    print("  quick two-point check (d = 20 and 40 Å, one fixed orientation); the fitted exponents of")
    print("  the paper's Table 4 come from Figure 5, made by paper_figures.py")
    tilted = rotation_matrix([0.3, 0.7, 0.2], 23.0)      # a generic orientation, so no term vanishes by accident
    for site_name, make in SITES.items():
        for name, mol in MOLECULES.items():
            print(f"  {site_name:9s} {name:4s} slope = {decay_exponent(mol, tilted, make):+.2f}")

    print("\nRandom orientations (20 000 per molecule and site, d = 3.5 Å)")
    print(f"  largest amount a random orientation lies below the path minimum: "
          f"{random_orientation_check():.1e} eV")


if __name__ == "__main__":
    main()
