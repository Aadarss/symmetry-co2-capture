"""Rotations and the orientation paths used in the orientation scans.

A rigid rotation keeps every distance inside the molecule fixed, so it changes only the
interaction energy U (paper, Section 3.1).
"""
import numpy as np


def rotation_matrix(axis, angle_deg):
    """Matrix that rotates vectors by angle_deg (degrees, right-hand rule) about the given axis (Rodrigues' formula)."""
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    t = np.radians(angle_deg)
    ux = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.cos(t) * np.eye(3) + np.sin(t) * ux + (1 - np.cos(t)) * np.outer(u, u)


def place(molecule, R=None, centre=(0.0, 0.0, 0.0)):
    """Charge positions (Å) after rotating the molecule by matrix R about its centre, then moving its centre to `centre`."""
    pos = molecule.positions if R is None else molecule.positions @ np.asarray(R).T
    return pos + np.asarray(centre, dtype=float)


# --- Orientation path for the linear molecules (CO2, N2) -------------------------------
# The molecular axis points along n(theta) = (sin(theta)/sqrt2, sin(theta)/sqrt2, cos(theta)).
#   theta = 0       axis along z: END-ON to the ion(s) of the one-ion and two-ion sites,
#                   and pointing at the middle of a cube face
#   theta = 54.74   axis along the cube's body diagonal [111]: pointing straight at two corners
#   theta = 90      axis along [110]: SIDE-ON for the one-ion and two-ion sites,
#                   and pointing at the middle of a cube edge
# The one-ion and two-ion sites are symmetric about z, so any vertical plane gives the same
# energies; this plane is chosen because it also passes the cube's special directions.
THETA_DIAGONAL = np.degrees(np.arccos(1 / np.sqrt(3)))  # 54.7356°


def linear_axis_rotation(theta_deg):
    """Rotation that takes a molecule lying along z to the direction n(theta) above."""
    return rotation_matrix([-1.0, 1.0, 0.0], theta_deg)


# --- Orientation path for methane --------------------------------------------------------
# Start from the reference orientation in models.py (H at (a,a,a), (a,-a,-a), (-a,a,-a), (-a,-a,a))
# and rotate by alpha about the axis u = (-1, 1, 0)/sqrt2 (the same axis as the linear path).
#   alpha = 0          an H–H EDGE faces the +z direction (the H at (a,a,a) and (-a,-a,a) are on top)
#   alpha = -54.74     the H at (a,a,a) points straight along +z: VERTEX-on (one H faces the ion)
#   alpha = +125.26    the H3 face opposite that H faces +z: FACE-on (three H face the ion)
# The special angles can be checked with place(CH4, methane_rotation(alpha)).
ALPHA_VERTEX = -THETA_DIAGONAL
ALPHA_FACE = 180.0 - THETA_DIAGONAL


def methane_rotation(alpha_deg):
    """Rotation of methane by alpha about u = (-1, 1, 0)/sqrt2."""
    return rotation_matrix([-1.0, 1.0, 0.0], alpha_deg)
