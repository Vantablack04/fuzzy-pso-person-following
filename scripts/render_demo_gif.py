# -*- coding: utf-8 -*-
"""
render_demo_gif.py : rejoue la simulation de PSO.py et en tire l'animation
« avant / après PSO » du README (docs/media/avant-apres-pso.gif).

Rien n'est dessiné à la main : les deux robots sont pilotés par les deux
contrôleurs du dépôt (réglage d'origine et nœuds de pso_best_params.json),
sur le scénario « traversée latérale », avec le même bruit, la même latence
de 0,3 s et le même champ de vision de ±33°.

Usage (depuis la racine du dépôt) :
    python scripts/render_demo_gif.py
    python scripts/render_demo_gif.py --scenario zigzag --out zigzag.gif

Le GIF est encodé avec ffmpeg s'il est installé ; sinon les images restent
dans le dossier --frames.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Wedge  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import PSO  # noqa: E402

BG, PANEL, GRID = "#05060a", "#0b0f19", "#1a2033"
MUTED, TEXT = "#8b93a7", "#e2e8f0"
C_AVANT, C_APRES, PERSONNE, PERTE = "#94a3b8", "#22d3ee", "#fbbf24", "#f87171"


def forme_robot(x, y, cap_deg, s=0.28):
    a = math.radians(cap_deg)
    pts = [(s, 0), (-0.7 * s, 0.55 * s), (-0.45 * s, 0), (-0.7 * s, -0.55 * s)]
    return [(x + px * math.cos(a) - py * math.sin(a),
             y + px * math.sin(a) + py * math.cos(a)) for px, py in pts]


def caps(res):
    """Cap du robot déduit de sa trajectoire (sens du mouvement)."""
    tr, pp = res["traj"], res["pos_p"]
    out, dernier = [], math.degrees(math.atan2(pp[0][1], pp[0][0]))
    for k in range(len(tr)):
        if k + 1 < len(tr) and math.hypot(*(tr[k + 1] - tr[k])) > 1e-4:
            dx, dy = tr[k + 1] - tr[k]
            dernier = math.degrees(math.atan2(dy, dx))
        out.append(dernier)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--scenario", default="traversee laterale",
                    help="aller-retour | traversee laterale | virage en L | zigzag")
    ap.add_argument("--params", default=str(ROOT / "src" / "pso_best_params.json"))
    ap.add_argument("--out", default=str(ROOT / "docs" / "media" / "avant-apres-pso.gif"))
    ap.add_argument("--frames", default=None, help="dossier des images (temporaire par défaut)")
    args = ap.parse_args()

    noeuds = json.loads(Path(args.params).read_text(encoding="utf-8"))["parametres"]
    ctrl_avant = PSO.FastController(PSO.baseline_mfs())
    ctrl_apres = PSO.FastController(PSO.mfs_from_knots(noeuds))
    scen = {s["name"]: s for s in PSO.build_scenarios()}[args.scenario]
    res = [PSO.simulate(ctrl_avant, scen), PSO.simulate(ctrl_apres, scen)]
    print(f"coût avant {res[0]['cout']:.2f} | après {res[1]['cout']:.2f}")

    frames_dir = Path(args.frames or tempfile.mkdtemp(prefix="pso_gif_"))
    frames_dir.mkdir(parents=True, exist_ok=True)

    fig = plt.figure(figsize=(9.6, 5.0), dpi=100, facecolor=BG)
    axes = [fig.add_axes([0.02 + 0.49 * i, 0.04, 0.47, 0.70]) for i in range(2)]
    fig.text(0.5, 0.94, "Suivi de personne · même scénario, même bruit, même latence",
             ha="center", fontsize=13, color=TEXT, weight="bold")
    fig.text(0.5, 0.895, "simulation de PSO.py : champ de vision ±33°, latence 0,3 s, "
             "actionneurs du 1er ordre", ha="center", fontsize=9, color=MUTED)

    xs = [*res[0]["traj"][:, 0], *res[1]["traj"][:, 0], *scen["pos"][:, 0]]
    ys = [*res[0]["traj"][:, 1], *res[1]["traj"][:, 1], *scen["pos"][:, 1]]
    xlim, ylim = (min(xs) - 0.8, max(xs) + 0.8), (min(ys) - 0.7, max(ys) + 0.7)

    n = len(scen["pos"])
    images = list(range(0, n, 2)) + [n - 1] * 12      # pause sur la fin
    tous_caps = [caps(r) for r in res]
    pertes_cumulees = [r["lost"].cumsum() for r in res]
    titres = ("Avant · réglage à la main", "Après · réglé par PSO")

    for fi, k in enumerate(images):
        for i, (ax, r, col) in enumerate(zip(axes, res, (C_AVANT, C_APRES))):
            ax.clear()
            ax.set_facecolor(PANEL)
            ax.set_xlim(*xlim)
            ax.set_ylim(*ylim)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID)
            for gx in range(math.floor(xlim[0]), math.ceil(xlim[1]) + 1):
                ax.axvline(gx, color=GRID, lw=0.6, zorder=0)
            for gy in range(math.floor(ylim[0]), math.ceil(ylim[1]) + 1):
                ax.axhline(gy, color=GRID, lw=0.6, zorder=0)

            tr, pp = r["traj"], r["pos_p"]
            x, y = tr[k]
            cap = tous_caps[i][k]
            perdu = bool(r["lost"][k])
            teinte = PERTE if perdu else col
            ax.add_patch(Wedge((x, y), 4.0, cap - 33, cap + 33, color=teinte,
                               alpha=0.10, lw=0, zorder=1))
            ax.plot(pp[: k + 1, 0], pp[: k + 1, 1], color=PERSONNE, lw=1.2,
                    alpha=0.55, ls=(0, (3, 3)), zorder=2)
            ax.plot(tr[: k + 1, 0], tr[: k + 1, 1], color=col, lw=2.2, alpha=0.9, zorder=3)
            ax.add_patch(Circle(pp[k], 0.16, color=PERSONNE, zorder=5))
            ax.add_patch(Circle(pp[k], 0.32, fill=False, ec=PERSONNE, alpha=0.35,
                                lw=1.2, zorder=5))
            ax.add_patch(Polygon(forme_robot(x, y, cap), closed=True, fc=teinte,
                                 ec="white", lw=0.8, zorder=6))
            if not perdu:
                ax.plot([x, pp[k][0]], [y, pp[k][1]], color=col, lw=0.8, alpha=0.5, zorder=4)

            ax.text(0.0, 1.10, titres[i], transform=ax.transAxes, fontsize=11,
                    weight="bold", color=col, va="bottom", clip_on=False)
            pct = 100.0 * pertes_cumulees[i][k] / (k + 1)
            ax.text(0.0, 1.03, f"distance {r['d'][k]:.2f} m   ·   cible perdue {pct:.0f} % du temps",
                    transform=ax.transAxes, fontsize=8.5, color=MUTED, va="bottom", clip_on=False)
            if perdu:
                ax.text(1.0, 1.10, "CIBLE HORS CHAMP", transform=ax.transAxes, fontsize=9,
                        weight="bold", color=PERTE, ha="right", va="bottom", clip_on=False)
            if k == n - 1:
                ax.text(0.5, 0.06, f"coût final {r['cout']:.2f}", transform=ax.transAxes,
                        fontsize=12, weight="bold", color=col, ha="center",
                        bbox=dict(boxstyle="round,pad=0.4", fc=BG, ec=col, lw=1))
        fig.savefig(frames_dir / f"f{fi:04d}.png", facecolor=BG)
    print(f"{len(images)} images -> {frames_dir}")

    if shutil.which("ffmpeg"):
        filtre = ("scale=860:-1:flags=lanczos,split[s0][s1];"
                  "[s0]palettegen=max_colors=96:stats_mode=diff[p];"
                  "[s1][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "15",
                        "-i", str(frames_dir / "f%04d.png"), "-vf", filtre, args.out],
                       check=True)
        print(f"GIF -> {args.out}")
    else:
        print("ffmpeg introuvable : les images sont prêtes à être assemblées.")


if __name__ == "__main__":
    main()
