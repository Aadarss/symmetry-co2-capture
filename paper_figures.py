"""Make the six figures of the paper (paper/figures/fig*.pdf, or the folder given as an argument).

Run:  python paper_figures.py
Needs the CSV files in results/ (run scan_orientation.py and scan_distance.py first).

fig1_molecules     the three charge models (Section 2.1)
fig2_sites         the three binding sites and the orientation angle (Section 2.2)
fig3_verification  CO2 end-on and side-on next to one ion (Section 4.1)
fig4_orientation   energy versus orientation at d = 3.5 A (Section 4.2)
fig5_distance      lowest energy versus distance, linear and log-log (Section 4.2)
fig6_multipole     exact energy versus the multipole formula (Section 4.3)
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import NullFormatter

from electrostatics import interaction_energy, multipole_energy
from geometry import ALPHA_VERTEX, THETA_DIAGONAL, linear_axis_rotation, methane_rotation, place
from models import CH4, CO2, K_E2, N2, SITES, cube, one_ion

OUT = sys.argv[1] if len(sys.argv) > 1 else "paper/figures"
PREVIEW = os.environ.get("PREVIEW_DIR")          # optional: also save PNG copies here
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})
COL = {"CO2": "#a8501a", "N2": "#2f5d8a", "CH4": "#4f7f3a"}
LAB = {"CO2": r"CO$_2$", "N2": r"N$_2$", "CH4": r"CH$_4$"}
NEG, POS, ION = "#d1495b", "#2e86ab", "#6a4c93"
SITE_TITLE = {"one ion": "one ion", "two ions": "two ions (midpoint)", "cube": "cubic cage (centre)"}


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    if PREVIEW:
        fig.savefig(os.path.join(PREVIEW, name + ".png"), dpi=170)
    plt.close(fig)
    print("saved", name)


def load(name):
    return np.loadtxt(os.path.join("results", name), delimiter=",", skiprows=1)


# ----------------------------------------------------------------------------- Figure 1
def atom(ax, x, y, r, colour, text, charge, below=True):
    ax.add_patch(plt.Circle((x, y), r, facecolor=colour, edgecolor="0.2", linewidth=0.6, alpha=0.9, zorder=3))
    ax.text(x, y, text, ha="center", va="center", fontsize=8, color="white", zorder=4, fontweight="bold")
    ax.text(x, y - r - 0.12 if below else y + r + 0.12, charge, ha="center",
            va="top" if below else "bottom", fontsize=7.5, zorder=4)


def zaxis(ax, x0, x1, y):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="->", lw=0.6, color="0.35"))
    ax.text(x1 + 0.05, y, r"$z$", va="center", fontsize=8, color="0.35")


def length(ax, x0, x1, y, text):
    ax.annotate("", xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle="<->", lw=0.5, color="0.3"))
    ax.text((x0 + x1) / 2, y + 0.06, text, ha="center", va="bottom", fontsize=7)


def fig1():
    fig = plt.figure(figsize=(6.6, 1.75))
    a1 = fig.add_axes([0.00, 0.0, 0.36, 1.0])
    a2 = fig.add_axes([0.37, 0.0, 0.27, 1.0])
    a3 = fig.add_axes([0.67, 0.0, 0.32, 0.92], projection="3d")

    a1.set_title(r"(a) CO$_2$: $D_{\infty h}$, TraPPE", pad=0)
    atom(a1, -1.16, 0, 0.30, NEG, "O", r"$-0.35e$")
    atom(a1, 0.00, 0, 0.26, POS, "C", r"$+0.70e$")
    atom(a1, 1.16, 0, 0.30, NEG, "O", r"$-0.35e$")
    a1.plot([-1.16, 1.16], [0, 0], color="0.3", lw=1.2, zorder=1)
    length(a1, 0.0, 1.16, 0.42, r"1.160 $\mathrm{\AA}$")
    a1.text(-1.16, 0.42, r"$z=-1.160$", ha="center", va="bottom", fontsize=6.5, color="0.35")
    zaxis(a1, -1.7, 1.75, -0.85)
    a1.set_xlim(-1.85, 1.95); a1.set_ylim(-0.95, 0.75)

    a2.set_title(r"(b) N$_2$: $D_{\infty h}$, TraPPE", pad=0)
    atom(a2, -0.55, 0, 0.27, NEG, "N", r"$-0.482e$")
    atom(a2, 0.55, 0, 0.27, NEG, "N", r"$-0.482e$")
    a2.plot([-0.55, 0.55], [0, 0], color="0.3", lw=1.2, zorder=1)
    a2.plot(0, 0, "o", ms=4.5, color=POS, mec="0.2", mew=0.5, zorder=5)
    a2.text(0, -0.13, r"$+0.964e$" "\n" r"(no atom)", ha="center", va="top", fontsize=6.5)
    length(a2, 0.0, 0.55, 0.42, r"0.55 $\mathrm{\AA}$")
    zaxis(a2, -1.05, 1.08, -0.85)
    a2.set_xlim(-1.2, 1.3); a2.set_ylim(-0.95, 0.75)
    for a in (a1, a2):
        a.set_aspect("equal"); a.axis("off")

    fig.text(0.83, 0.93, r"(c) CH$_4$: $T_d$, OPLS-AA", ha="center", va="center", fontsize=9)
    s = 1.09 / np.sqrt(3)
    corners = np.array([[i, j, k] for i in (-s, s) for j in (-s, s) for k in (-s, s)])
    for p in corners:
        for q in corners:
            if np.sum(np.isclose(p, q)) == 2 and np.all(p <= q):
                a3.plot(*zip(p, q), color="0.75", lw=0.5, ls="--")
    for h in CH4.positions[1:]:
        a3.plot(*zip((0, 0, 0), h), color="0.3", lw=1.0)
        a3.scatter(*h, s=55, color=POS, edgecolor="0.2", linewidth=0.5, depthshade=False)
    a3.scatter(0, 0, 0, s=95, color=NEG, edgecolor="0.2", linewidth=0.5, depthshade=False)
    a3.text(0.08, 0.0, -0.32, r"C $-0.24e$", fontsize=7)
    a3.text(s + 0.05, s, s + 0.12, r"H $+0.06e$", fontsize=7)
    for v, t in (((1.0, 0, 0), "x"), ((0, 0.8, 0), "y"), ((0, 0, 0.82), "z")):
        a3.quiver(0, 0, 0, *v, color="0.55", lw=0.6, arrow_length_ratio=0.12)
        a3.text(*(1.1 * np.array(v)), f"${t}$", fontsize=8, color="0.35")
    a3.set_xlim(-0.8, 0.8); a3.set_ylim(-0.8, 0.8); a3.set_zlim(-0.8, 0.8)
    a3.set_box_aspect((1, 1, 1), zoom=1.3); a3.view_init(elev=18, azim=28); a3.set_axis_off()
    save(fig, "fig1_molecules")


# ----------------------------------------------------------------------------- Figure 2
def ion3d(ax, p):
    ax.scatter(*p, s=70, color=ION, edgecolor="0.15", linewidth=0.5, depthshade=False)


def frame3d(ax, lim):
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1), zoom=1.25); ax.view_init(elev=16, azim=32); ax.set_axis_off()
    ax.scatter(0, 0, 0, s=14, color="k", depthshade=False)


def fig2():
    d = 1.0
    fig = plt.figure(figsize=(6.6, 2.35))
    axes = [fig.add_axes([0.00 + 0.335 * i, 0.0, 0.33, 0.93], projection="3d") for i in range(3)]
    titles = [r"(a) one ion: $(0,0,d)$", r"(b) two ions: $(0,0,\pm d)$", r"(c) cube: $(\pm s,\pm s,\pm s)$, $s=d/\sqrt{3}$"]
    for ax, t in zip(axes, titles):
        frame3d(ax, 1.0)
        ax.set_title(t, fontsize=8.5, pad=-4, y=1.0)
    a, b, c = axes
    # (a) one ion and the orientation of a linear molecule
    ion3d(a, (0, 0, d))
    a.plot([0, 0], [0, 0], [0, d], color="0.4", ls="--", lw=0.7)
    a.text(-0.10, -0.10, 0.62 * d, r"$d$", fontsize=9, ha="right")
    th = np.radians(55)
    n = np.array([np.sin(th) / np.sqrt(2), np.sin(th) / np.sqrt(2), np.cos(th)])
    a.plot(*zip(-0.6 * n, 0.6 * n), color=COL["CO2"], lw=2.2)
    a.quiver(0, 0, 0, *(0.75 * n), color=COL["CO2"], lw=0.8, arrow_length_ratio=0.18)
    a.text(*(0.80 * n + np.array([0.02, 0.02, 0.03])), r"$\hat{\mathbf{n}}(\theta)$", fontsize=8, color=COL["CO2"])
    arc = np.array([[np.sin(t) / np.sqrt(2) * 0.32, np.sin(t) / np.sqrt(2) * 0.32, np.cos(t) * 0.32]
                    for t in np.linspace(0, th, 20)])
    a.plot(*arc.T, color="0.3", lw=0.6)
    a.text(0.10, 0.10, 0.40, r"$\theta$", fontsize=8)
    u = np.array([-1, 1, 0]) / np.sqrt(2)
    a.plot(*zip(-0.85 * u, 0.85 * u), color="0.5", lw=0.6, ls=":")
    a.text(*(0.88 * u), r"$\hat{\mathbf{u}}$", fontsize=8, color="0.4")
    for v, t in (((0.7, 0, 0), "x"), ((0, 0.7, 0), "y"), ((0, 0, 0.7), "z")):
        a.quiver(-0.95, -0.95, -0.95, *v, color="0.6", lw=0.5, arrow_length_ratio=0.15)
        a.text(*(np.array([-0.95, -0.95, -0.95]) + 1.12 * np.array(v)), f"${t}$", fontsize=7, color="0.45")
    # (b) two ions
    for z in (d, -d):
        ion3d(b, (0, 0, z))
    b.plot([0, 0], [0, 0], [-d, d], color="0.4", ls="--", lw=0.7)
    b.text(0.05, 0.05, 0.5 * d, r"$d$", fontsize=9)
    b.text(0.05, 0.05, -0.5 * d, r"$d$", fontsize=9)
    # (c) cube
    s = d / np.sqrt(3)
    corners = np.array([[i, j, k] for i in (-s, s) for j in (-s, s) for k in (-s, s)])
    for p in corners:
        for q in corners:
            if np.sum(np.isclose(p, q)) == 2 and np.all(p <= q):
                c.plot(*zip(p, q), color="0.7", lw=0.5)
    for p in corners:
        ion3d(c, p)
    c.plot(*zip((0, 0, 0), (s, s, s)), color="0.4", ls="--", lw=0.7)
    c.text(0.5 * s, 0.5 * s - 0.12, 0.5 * s - 0.12, r"$d$", fontsize=9)
    save(fig, "fig2_sites")


# ----------------------------------------------------------------------------- Figure 3
def fig3():
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 1.75), gridspec_kw={"wspace": 0.05})
    r_atom = 0.27
    # (a) end-on
    for x, col, t in ((-1.16, NEG, "O"), (0, POS, "C"), (1.16, NEG, "O")):
        a.add_patch(plt.Circle((x, 0), r_atom, facecolor=col, edgecolor="0.2", lw=0.5, zorder=3))
        a.text(x, 0, t, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold", zorder=4)
    a.plot([-1.16, 1.16], [0, 0], color="0.3", lw=1.1, zorder=1)
    a.add_patch(plt.Circle((3.5, 0), 0.25, facecolor=ION, edgecolor="0.2", lw=0.5, zorder=3))
    a.text(3.5, 0, r"Na$^+$", ha="center", va="center", color="white", fontsize=6, zorder=4)
    for x0, y, t in ((1.16, -0.55, r"2.34 $\mathrm{\AA}$"), (0.0, -0.95, r"3.50 $\mathrm{\AA}$"), (-1.16, -1.35, r"4.66 $\mathrm{\AA}$")):
        a.annotate("", xy=(3.5, y), xytext=(x0, y), arrowprops=dict(arrowstyle="<->", lw=0.5, color="0.3"))
        a.plot([x0, x0], [y + 0.08, -0.3], color="0.75", lw=0.4, ls=":")
        a.text((x0 + 3.5) / 2, y + 0.04, t, ha="center", va="bottom", fontsize=7)
    a.set_title(r"(a) end-on: $U=-0.355$ eV (attraction)", fontsize=8.5)
    a.set_xlim(-1.6, 4.0); a.set_ylim(-1.55, 0.5)
    # (b) side-on
    for y, col, t in ((-1.16, NEG, "O"), (0, POS, "C"), (1.16, NEG, "O")):
        b.add_patch(plt.Circle((0, y), r_atom, facecolor=col, edgecolor="0.2", lw=0.5, zorder=3))
        b.text(0, y, t, ha="center", va="center", color="white", fontsize=7.5, fontweight="bold", zorder=4)
    b.plot([0, 0], [-1.16, 1.16], color="0.3", lw=1.1, zorder=1)
    b.add_patch(plt.Circle((3.5, 0), 0.25, facecolor=ION, edgecolor="0.2", lw=0.5, zorder=3))
    b.text(3.5, 0, r"Na$^+$", ha="center", va="center", color="white", fontsize=6, zorder=4)
    b.plot([0.3, 3.25], [0, 0], color="0.5", lw=0.5, ls="--")
    b.text(1.75, 0.04, r"3.50 $\mathrm{\AA}$", ha="center", va="bottom", fontsize=7)
    for y in (1.16, -1.16):
        b.plot([0.25, 3.27], [y * 0.93, y * 0.07], color="0.5", lw=0.5, ls="--")
    b.text(1.9, 0.78, r"3.69 $\mathrm{\AA}$", ha="center", fontsize=7, rotation=-18)
    b.text(1.9, -0.92, r"3.69 $\mathrm{\AA}$", ha="center", fontsize=7, rotation=18)
    b.set_title(r"(b) side-on: $U=+0.146$ eV (repulsion)", fontsize=8.5)
    b.set_xlim(-0.9, 4.2); b.set_ylim(-1.55, 1.55)
    for ax in (a, b):
        ax.set_aspect("equal"); ax.axis("off")
    save(fig, "fig3_verification")


# ----------------------------------------------------------------------------- Figure 4
def logticks(ax, ticks):
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(t) for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def style_legend(ax, molecules, second, **kw):
    """Legend with one colour entry per molecule plus two black entries for the line styles."""
    h = [Line2D([], [], color=COL[m], lw=1.4) for m in molecules]
    h += [Line2D([], [], color="k", lw=1.2), Line2D([], [], color="k", lw=1.1, ls="--")]
    ax.legend(h, [LAB[m] for m in molecules] + ["exact", second], frameon=False, **kw)


def style(ax):
    ax.grid(alpha=0.25, lw=0.5)
    ax.axhline(0, color="0.6", lw=0.6, zorder=1)


def fig4():
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.1), sharex=True)
    for j, (tag, name) in enumerate((("one_ion", "one ion"), ("two_ions", "two ions"), ("cube", "cube"))):
        a = load(f"orientation_{tag}.csv")
        top, bot = axes[0, j], axes[1, j]
        for k, m in ((1, "CO2"), (2, "N2")):
            top.plot(a[:, 0], a[:, k], color=COL[m], lw=1.4, label=LAB[m])
        bot.plot(a[:, 0], 1000 * a[:, 3], color=COL["CH4"], lw=1.4, label=LAB["CH4"])
        for ax in (top, bot):
            style(ax)
        for x in (THETA_DIAGONAL, 90, 180 - THETA_DIAGONAL):
            top.axvline(x, color="0.7", lw=0.5, ls=":")
        for x in (THETA_DIAGONAL, 2 * THETA_DIAGONAL):
            bot.axvline(x, color="0.7", lw=0.5, ls=":")
        top.set_title(f"({'abc'[j]}) {SITE_TITLE[name]}")
        bot.set_title(f"({'def'[j]}) {SITE_TITLE[name]}")
        bot.set_xlabel(r"orientation angle (deg): $\theta$ (top), $\varphi$ (bottom)" if j == 1 else " ")
        bot.set_xticks([0, 45, 90, 135, 180])
    axes[0, 0].set_ylabel(r"$U$ (eV)")
    axes[1, 0].set_ylabel(r"$U$ (meV)")
    axes[0, 0].legend(frameon=False, loc="lower center")
    axes[1, 0].legend(frameon=False, loc="lower left")
    axes[0, 2].text(THETA_DIAGONAL + 2, 0.095, r"[111]", fontsize=6.5, color="0.35", va="top")
    for x, t in ((0, "vertex"), (THETA_DIAGONAL, "edge"), (2 * THETA_DIAGONAL, "vertex"), (180, "face")):
        axes[1, 0].text(x, 21.5, t, fontsize=6.3, color="0.35", ha="center" if 0 < x < 180 else ("left" if x == 0 else "right"), va="bottom")
    axes[1, 0].set_ylim(-17, 25)
    fig.tight_layout(h_pad=0.6, w_pad=0.6)
    save(fig, "fig4_orientation")


# ----------------------------------------------------------------------------- Figure 5
CASES = {"CO2": (CO2, linear_axis_rotation, 0.0), "N2": (N2, linear_axis_rotation, 0.0),
         "CH4": (CH4, methane_rotation, ALPHA_VERTEX)}
ANG = np.linspace(0, 180, 91)


def best(mol, site, rot, off):
    return min(interaction_energy(mol.charges, place(mol, rot(a + off)), site) for a in ANG)


def fig5():
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 4.2))
    D = np.logspace(np.log10(4.0), np.log10(40.0), 40)
    for j, (tag, name) in enumerate((("one_ion", "one ion"), ("two_ions", "two ions"), ("cube", "cube"))):
        a = load(f"distance_{tag}.csv")
        top, bot = axes[0, j], axes[1, j]
        for k, m in ((1, "CO2"), (2, "N2"), (3, "CH4")):
            top.plot(a[:, 0], a[:, k], color=COL[m], lw=1.4, label=LAB[m])
        style(top)
        top.set_title(f"({'abc'[j]}) {SITE_TITLE[name]}")
        top.set_xlabel(r"$d$ ($\mathrm{\AA}$)")
        for m, (mol, rot, off) in CASES.items():
            u = np.array([abs(best(mol, SITES[name](d), rot, off)) for d in D])
            far = D > 15
            slope = np.polyfit(np.log(D[far]), np.log(u[far]), 1)[0]
            bot.loglog(D, u, color=COL[m], lw=1.4, label=f"{LAB[m]}: slope ${slope:+.2f}$".replace("-", "−"))
        bot.grid(alpha=0.25, lw=0.5, which="both")
        bot.set_title(f"({'def'[j]}) {SITE_TITLE[name]}, log–log")
        bot.set_xlabel(r"$d$ ($\mathrm{\AA}$)")
        logticks(bot, [4, 5, 7, 10, 20, 40])
        bot.legend(frameon=False, loc="lower left", fontsize=6.8, handlelength=1.4)
    axes[0, 0].set_ylabel(r"lowest $U$ (eV)")
    axes[1, 0].set_ylabel(r"$|U_{\min}|$ (eV)")
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.tight_layout(h_pad=0.8, w_pad=0.6)
    save(fig, "fig5_distance")


# ----------------------------------------------------------------------------- Figure 6
def fig6():
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.6, 2.3))
    D = np.linspace(3.0, 10.0, 141)
    R0 = linear_axis_rotation(0.0)
    Rv = methane_rotation(ALPHA_VERTEX)
    for m, mol, R in (("CO2", CO2, R0), ("N2", N2, R0), ("CH4", CH4, Rv)):
        ex = [interaction_energy(mol.charges, place(mol, R), one_ion(d)) for d in D]
        mp = [multipole_energy(mol.charges, place(mol, R), one_ion(d)) for d in D]
        a.plot(D, ex, color=COL[m], lw=1.4)
        a.plot(D, mp, color=COL[m], lw=1.2, ls="--")
    style(a)
    a.set_xlabel(r"$d$ ($\mathrm{\AA}$)"); a.set_ylabel(r"$U$ (eV)")
    a.set_title("(a) one ion, end-on / vertex-on")
    style_legend(a, ("CO2", "N2", "CH4"), "multipole formula", fontsize=6.5, loc="lower right", handlelength=1.8)
    Dl = np.logspace(np.log10(3.0), np.log10(40.0), 60)
    for m, mol, z0 in (("CO2", CO2, 1.16), ("N2", N2, 0.55)):
        for site, mk, mark in (("one ion", one_ion, "o"), ("two ions", SITES["two ions"], "x")):
            ex = np.array([interaction_energy(mol.charges, place(mol, R0), mk(d)) for d in Dl])
            mp = np.array([multipole_energy(mol.charges, place(mol, R0), mk(d)) for d in Dl])
            b.loglog(Dl[::5], ((ex - mp) / ex)[::5], mark, color=COL[m], ms=3.2, mew=0.8, mfc="none",
                     label=f"{LAB[m]}, {site}")
        b.loglog(Dl, (z0 / Dl) ** 2, color=COL[m], lw=0.8, ls="-")
    b.text(9, 0.035, r"$(z_0/d)^2$", fontsize=7.5)
    b.grid(alpha=0.25, lw=0.5, which="both")
    b.set_xlabel(r"$d$ ($\mathrm{\AA}$)"); b.set_ylabel(r"$(U_{\mathrm{exact}}-U_{\mathrm{mp}})/U_{\mathrm{exact}}$")
    logticks(b, [3, 5, 10, 20, 40])
    b.set_title("(b) error, end-on")
    b.legend(frameon=False, fontsize=6.0, loc="lower left", handlelength=1.0)
    Rd = linear_axis_rotation(THETA_DIAGONAL)
    Rch = methane_rotation(ALPHA_VERTEX)       # one H points at a cube face (phi = 0)
    for m, mol, R in (("CO2", CO2, Rd), ("N2", N2, Rd), ("CH4", CH4, Rch)):
        ex = np.array([interaction_energy(mol.charges, place(mol, R), cube(d)) for d in Dl])
        c.loglog(Dl, -ex, color=COL[m], lw=1.4, label=LAB[m])
        if m == "CO2":                         # a d^-5 guide line, drawn above the CO2 curve
            c.loglog(Dl, 3 * (-ex[-1]) * (Dl / Dl[-1]) ** -5, color="k", lw=0.9, ls=":",
                     label=r"$\propto d^{-5}$")
    c.grid(alpha=0.25, lw=0.5, which="both")
    c.set_xlabel(r"$d$ ($\mathrm{\AA}$)"); c.set_ylabel(r"$-U$ (eV)")
    logticks(c, [3, 5, 10, 20, 40])
    c.set_title("(c) cube: exact (multipole formula = 0)")
    c.legend(frameon=False, fontsize=6.5, loc="lower left", handlelength=1.8)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig6_multipole")


if __name__ == "__main__":
    fig1(); fig2(); fig3(); fig4(); fig5(); fig6()
