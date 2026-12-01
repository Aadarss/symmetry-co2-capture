# Influence of Molecular Symmetry on Electrostatic Interaction Energies in Carbon Capture Materials

Code, data and manuscript source for a PHY 421 (Electricity and Magnetism I) project, University of
Southern Mississippi, Fall 2026. Aadarsh Yadav.

The project compares the fixed-charge electrostatic interaction energy of CO₂, N₂ and CH₄ at three
idealised binding sites: one +e ion, the midpoint between two +e ions, and the centre of a cube of eight
+e ions. It uses point-group symmetry to predict which multipole couplings survive at each site, and tests
these predictions against exact Coulomb sums and against the dipole–quadrupole formula
`U ≈ −p·E − (1/6) Σ Q_ij ∂E_j/∂x_i`.

## Main results (every ion 3.5 Å from the molecular centre)

| Site | CO₂ (eV) | N₂ (eV) | CH₄ (eV) | Leading coupling, decay with distance |
|---|---|---|---|---|
| One ion | −0.355 | −0.100 | −0.0139 | quadrupole d⁻³ (CO₂, N₂); octupole d⁻⁴ (CH₄) |
| Two ions | −0.711 | −0.201 | −0.0068 | quadrupole d⁻³ (CO₂, N₂); hexadecapole d⁻⁵ (CH₄) |
| Cube | −0.084 | −0.005 | −0.0081 | hexadecapole d⁻⁵ (all) |

The two-ion site is the most selective for CO₂ over CH₄. Its inversion symmetry makes both ions contribute
equally for the centrosymmetric CO₂, while their contributions from the octupole of CH₄ cancel. Details,
derivations and limitations are in the paper (`paper/main.tex`).

## Repository layout

| Path | Contents | Paper |
|---|---|---|
| `models.py` | Charge models (TraPPE CO₂ and N₂, OPLS-AA CH₄), the three sites, units | Sec. 2, Table 1 |
| `geometry.py` | Rotations (Rodrigues' formula) and the orientation paths | Sec. 2.2 |
| `electrostatics.py` | Potential, field, field gradient, dipole and quadrupole, exact and multipole energies | Sec. 3 |
| `scan_orientation.py` | Energy versus orientation at d = 3.5 Å | Sec. 4.2, Fig. 4 |
| `scan_distance.py` | Lowest energy versus distance, 3–10 Å | Sec. 4.2, Fig. 5 |
| `compare_multipole.py` | Exact energy versus the dipole–quadrupole formula | Sec. 4.3 |
| `symmetry_check.py` | Which moments and site derivatives vanish; a quick decay check; the random-orientation check | Sec. 3.3, Tables 2–3, Sec. 4.2 |
| `paper_figures.py` | The six figures of the paper, written to `paper/figures/`; Figure 5's legend gives the fitted exponents of Table 4 | Figs. 1–6, Table 4 |
| `tests/` | 21 automated checks (hand values, neutrality, symmetry zeros, Gauss's law, field = −∇V) | Sec. 4 |
| `results/` | The numbers behind the plots (CSV) | |
| `paper/` | Manuscript source: `main.tex`, `references.bib`, `figures/` | |

## Reproducing the results

Python 3 with NumPy, Matplotlib and pytest:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest -q                # 21 checks
.venv/bin/python scan_orientation.py         # results/orientation_*.csv
.venv/bin/python scan_distance.py            # results/distance_*.csv
.venv/bin/python compare_multipole.py        # results/multipole_check.csv
.venv/bin/python symmetry_check.py           # prints the symmetry checks
.venv/bin/python paper_figures.py            # paper/figures/fig1–fig6 (needs the CSVs above)
```

The manuscript compiles with pdfLaTeX and BibTeX (for example on Overleaf) from `paper/main.tex`.

## Conventions

- **Units:** Å, e and eV. Coulomb's constant is `K_E2 = e²/4πε₀ = 14.3996 eV·Å` (CODATA 2018).
- **Quadrupole:** `Q_ij = Σ q (3 x_i x_j − r² δ_ij)` (Jackson's convention). Measured values are usually
  Buckingham's `Θ = Q/2`.
- **Sites:** every ion carries +e and sits the same distance `d` from the molecular centre, so sites are
  compared at equal ion–centre distance.
- **Orientations:**
  - CO₂ and N₂: axis along `(sin θ/√2, sin θ/√2, cos θ)`, i.e. a rotation by θ about `(−1, 1, 0)/√2`.
    θ = 0° is end-on (and points at a cube face), 54.74° is a cube body diagonal, and 90° is side-on (a cube edge).
  - CH₄: rotation by α about the same axis, plotted against φ = α + 54.74°. φ = 0° and 109.47° are vertex-on,
    54.74° is edge-on and 180° is face-on.

## Sources of the parameters

- TraPPE CO₂ and N₂: J. J. Potoff and J. I. Siepmann, *AIChE J.* **47**, 1676 (2001).
- OPLS-AA CH₄: W. L. Jorgensen, D. S. Maxwell and J. Tirado-Rives, *J. Am. Chem. Soc.* **118**, 11225 (1996).
- Measured quadrupoles: C. Graham, D. A. Imrie and R. E. Raab, *Mol. Phys.* **93**, 49 (1998).

The full list is in `paper/references.bib`.
