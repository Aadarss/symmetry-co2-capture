"""Paper Section 4.2 (distance): energy versus distance d for every molecule at every site.

Run:  python scan_distance.py
Output: results/distance_<site>.csv (plotted in the paper's Figure 5 by paper_figures.py)

At each d the reported energy is the lowest one found along the orientation path (2-degree
steps): the orientation the molecule would turn to at zero temperature.
"""
import numpy as np

from electrostatics import interaction_energy
from geometry import ALPHA_VERTEX, linear_axis_rotation, methane_rotation, place
from models import CH4, CO2, D_SCAN, N2, SITES

ANGLES = np.linspace(0.0, 180.0, 91)


def best_energy(molecule, site, rotation, angles):
    """Return the lowest interaction energy U (eV) over the given angles.

    Same loop as energies_vs_angle() in scan_orientation.py, followed by the minimum.
    """
    # The molecule turns to its most favourable orientation, so report the lowest energy found.
    return min(interaction_energy(molecule.charges, place(molecule, rotation(a)), site)
               for a in angles)


def main():
    for site_name, make_site in SITES.items():
        series = {"CO2": [], "N2": [], "CH4": []}
        for d in D_SCAN:
            site = make_site(d)
            series["CO2"].append(best_energy(CO2, site, linear_axis_rotation, ANGLES))
            series["N2"].append(best_energy(N2, site, linear_axis_rotation, ANGLES))
            series["CH4"].append(best_energy(CH4, site, methane_rotation, ANGLES + ALPHA_VERTEX))
        series = {k: np.array(v) for k, v in series.items()}
        tag = site_name.replace(" ", "_")
        np.savetxt(f"results/distance_{tag}.csv", np.column_stack([D_SCAN] + list(series.values())),
                   delimiter=",", header="d_angstrom," + ",".join(f"Umin_{k}_eV" for k in series),
                   comments="")
        print(f"saved results/distance_{tag}.csv")


if __name__ == "__main__":
    main()
