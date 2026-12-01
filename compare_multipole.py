"""Paper Section 4.3: exact Coulomb sum versus the truncated dipole-quadrupole formula.

Run:  python compare_multipole.py
Output: results/multipole_check.csv (exact energy and formula versus d; paper Section 4.3)

Where the molecule's dipole and quadrupole vanish (CH4), or the site's field and gradient
vanish (cube), the truncated formula returns exactly zero. That zero is an artefact of
truncation, not the true energy (paper, Section 4.3).
"""
import numpy as np

from electrostatics import interaction_energy, multipole_energy
from geometry import ALPHA_VERTEX, linear_axis_rotation, methane_rotation, place
from models import CH4, CO2, D_SCAN, N2, SITES

CASES = {   # molecule, fixed orientation used for this comparison
    "CO2": (CO2, linear_axis_rotation(0.0)),
    "N2": (N2, linear_axis_rotation(0.0)),
    "CH4": (CH4, methane_rotation(ALPHA_VERTEX)),
}


def exact_and_multipole(molecule, R, make_site, distances):
    """Return two numpy arrays (exact, approx), one value per distance.

    exact  = interaction_energy(...)  and  approx = multipole_energy(...)
    for the molecule placed with rotation R at the site make_site(d).
    """
    pos = place(molecule, R)                       # same fixed orientation at every distance
    exact = np.array([interaction_energy(molecule.charges, pos, make_site(d)) for d in distances])
    approx = np.array([multipole_energy(molecule.charges, pos, make_site(d)) for d in distances])
    return exact, approx


def main():
    rows = []
    for site_name, make_site in SITES.items():
        for mol_name, (molecule, R) in CASES.items():
            exact, approx = exact_and_multipole(molecule, R, make_site, D_SCAN)
            for d, e, a in zip(D_SCAN, exact, approx):
                rows.append((site_name, mol_name, d, e, a))
    with open("results/multipole_check.csv", "w") as f:
        f.write("site,molecule,d_angstrom,U_exact_eV,U_multipole_eV\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]:.4f},{r[3]:.6e},{r[4]:.6e}\n")
    print("saved results/multipole_check.csv")


if __name__ == "__main__":
    main()
