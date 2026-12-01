"""Paper Section 4.2 (orientation): energy versus orientation at a fixed distance.

Run:  python scan_orientation.py
Output: results/orientation_<site>.csv (plotted in the paper's Figure 4 by paper_figures.py)

Symmetry predicts (paper, Section 3.3): CO2 and N2 end-on at the ion sites and along a body
diagonal in the cube; CH4 face-on at one ion.
"""
import numpy as np

from electrostatics import interaction_energy
from geometry import ALPHA_VERTEX, linear_axis_rotation, methane_rotation, place
from models import CH4, CO2, D_REFERENCE, N2, SITES

ANGLES = np.linspace(0.0, 180.0, 181)   # degrees; theta for CO2/N2, alpha + offset for CH4 (see below)


def energies_vs_angle(molecule, site, angles, rotation):
    """Return a numpy array with one interaction energy U (eV) per angle.

    For each angle: build R = rotation(angle), place the molecule with place(molecule, R),
    and compute interaction_energy(...) with the site.
    """
    # One energy per angle: rotate the rigid molecule, place it at the centre, sum q_n V(r_n).
    return np.array([interaction_energy(molecule.charges, place(molecule, rotation(a)), site)
                     for a in angles])


def main():
    for site_name, make_site in SITES.items():
        site = make_site(D_REFERENCE)
        series = {
            "CO2": energies_vs_angle(CO2, site, ANGLES, linear_axis_rotation),
            "N2": energies_vs_angle(N2, site, ANGLES, linear_axis_rotation),
            # Methane uses its own path, shifted so its special orientations fall on the same
            # 0–180 axis: vertex-on at 0°, edge-on at 54.74°, face-on at 180°.
            "CH4": energies_vs_angle(CH4, site, ANGLES + ALPHA_VERTEX, methane_rotation),
        }
        np.savetxt(f"results/orientation_{site_name.replace(' ', '_')}.csv",
                   np.column_stack([ANGLES] + list(series.values())), delimiter=",",
                   header="angle_deg," + ",".join(f"U_{k}_eV" for k in series), comments="")
        print(f"saved results/orientation_{site_name.replace(' ', '_')}.csv")


if __name__ == "__main__":
    main()
