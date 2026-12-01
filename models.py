"""Charge models of the three molecules and the three binding sites.

Units used everywhere in this project:
    length  in angstroms (Å)
    charge  in units of the proton charge e
    energy  in electron-volts (eV)
With these units Coulomb's constant becomes K_E2 = e^2 / (4 pi eps0) = 14.3996 eV·Å,
so the energy of charges q1 and q2 (in e) a distance r (in Å) apart is K_E2 * q1 * q2 / r.

Every molecule is rigid, neutral and centred at the origin. Sources: Table 1 of the
paper and paper/references.bib.
"""
import numpy as np

K_E2 = 14.3996  # eV·Å, e^2/(4 pi eps0) (CODATA 2018: 1.439964548 eV·nm)


class Molecule:
    """A rigid set of point charges. positions[n] is where charge charges[n] sits (Å)."""

    def __init__(self, name, labels, charges, positions, source):
        self.name = name
        self.labels = list(labels)
        self.charges = np.asarray(charges, dtype=float)
        self.positions = np.asarray(positions, dtype=float)
        self.source = source

    def __repr__(self):
        return f"Molecule({self.name}, {len(self.charges)} charges)"


# --- CO2: TraPPE (Potoff & Siepmann 2001). Linear, C at the centre, C–O = 1.160 Å.
CO2 = Molecule(
    "CO2",
    ["O", "C", "O"],
    [-0.350, +0.700, -0.350],
    [[0, 0, -1.160], [0, 0, 0], [0, 0, +1.160]],
    "TraPPE, Potoff & Siepmann, AIChE J. 47, 1676 (2001)",
)

# --- N2: TraPPE (Potoff & Siepmann 2001). N–N = 1.10 Å; the +0.964e charge sits at the
# centre, on no atom.
N2 = Molecule(
    "N2",
    ["N", "centre", "N"],
    [-0.482, +0.964, -0.482],
    [[0, 0, -0.550], [0, 0, 0], [0, 0, +0.550]],
    "TraPPE, Potoff & Siepmann, AIChE J. 47, 1676 (2001)",
)

# --- CH4: OPLS-AA (Jorgensen, Maxwell & Tirado-Rives 1996). C–H = 1.09 Å, tetrahedral.
# The hydrogens sit at alternate corners of a cube of half-edge a = 1.09 / sqrt(3).
_a = 1.09 / np.sqrt(3.0)
CH4 = Molecule(
    "CH4",
    ["C", "H", "H", "H", "H"],
    [-0.240, +0.060, +0.060, +0.060, +0.060],
    [[0, 0, 0], [_a, _a, _a], [_a, -_a, -_a], [-_a, _a, -_a], [-_a, -_a, _a]],
    "OPLS-AA, Jorgensen, Maxwell & Tirado-Rives, J. Am. Chem. Soc. 118, 11225 (1996)",
)

MOLECULES = {"CO2": CO2, "N2": N2, "CH4": CH4}


class Site:
    """A binding site: point ions with charges[k] (e) at positions[k] (Å)."""

    def __init__(self, name, charges, positions):
        self.name = name
        self.charges = np.asarray(charges, dtype=float)
        self.positions = np.asarray(positions, dtype=float)

    def __repr__(self):
        return f"Site({self.name}, {len(self.charges)} ions)"


# All three sites use the SAME distance d: every ion is d angstroms from the molecule's centre
# (the origin). Sites are therefore compared at equal ion–centre distance, so differences come
# from the arrangement of the ions (their symmetry), not from one site being closer.
ION_CHARGE = +1.0  # each ion is +e, like Na+


def one_ion(d):
    """One +e ion on the z-axis at (0, 0, d)."""
    return Site("one ion", [ION_CHARGE], [[0.0, 0.0, d]])


def two_ions(d):
    """Two +e ions at (0, 0, ±d); the molecule sits at their midpoint."""
    return Site("two ions", [ION_CHARGE] * 2, [[0.0, 0.0, d], [0.0, 0.0, -d]])


def cube(d):
    """Eight +e ions at the corners (±s, ±s, ±s) of a cube, s = d/sqrt(3), so each corner is d from the centre."""
    s = d / np.sqrt(3.0)
    corners = [[sx * s, sy * s, sz * s] for sx in (1, -1) for sy in (1, -1) for sz in (1, -1)]
    return Site("cube", [ION_CHARGE] * 8, corners)


SITES = {"one ion": one_ion, "two ions": two_ions, "cube": cube}

D_REFERENCE = 3.5          # Å, the distance used in the proposal (Na+ to the C of CO2)
D_SCAN = np.linspace(3.0, 10.0, 141)   # Å, distance scans; below ~3 Å the missing short-range repulsion matters
