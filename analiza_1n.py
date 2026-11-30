"""Analiza wyników identyfikacji 1:N: tabele i rysunki do rozdziału z wynikami.

Czyta wyniki_zdjec.csv zapisany przez identyfikacja_1n.py (bez ponownej detekcji).
    python analiza_1n.py [--wyniki wyniki_1n]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import evaluate_pairs as ep
from identyfikacja_1n import METHODS, PARTS

OUTCOMES = {
    "poprawna": "Poprawna identyfikacja",
    "nieznana": "Osoba nieznana",
    "bledna": "Błędna identyfikacja",
    "brak_detekcji": "Brak detekcji",
}
COLORS = dict(zip(OUTCOMES, ep.SERIES))
DISPLAY = {"maseczka": "maseczka", "czapka": "czapka", "okulary": "okulary", "ksztalty": "kształty"}
DECIMAL_COMMA = matplotlib.ticker.FuncFormatter(lambda x, _: f"{x:.2f}".replace(".", ",").replace("-", "−"))


def load(path):
    r = pd.read_csv(path)
    return r.assign(nr=r.wariant.str[:2].astype(int), s=1 - r.d_wlasciwa, sukces=r.status != "poprawna")


def variant_table(r):
    g = r.groupby("nr")
    t = pd.crosstab(r.nr, r.status, normalize="index").reindex(columns=list(OUTCOMES), fill_value=0) * 100
    t.insert(0, "N", g.size())
    t.insert(0, "wariant", g.wariant.first().str[3:])
    hits = g.sukces.sum()
    t["sukces"] = 100 * hits / t.N
    t["ci_lo"], t["ci_hi"] = 100 * np.array([ep.wilson_interval(k, n) for k, n in zip(hits, t.N)]).T
    t["s"] = g.s.mean()
    return t


def element_effects(r):
    """Efekt dodania elementu: pary wariantów różniących się tylko nim, zdjęcia sparowane po osobie i kącie."""
    by_photo = r.set_index(["nr", "osoba", "kat"])
    rows = []
    for i, part in enumerate(PARTS):
        for nr, parts in METHODS.items():
            if i not in parts or len(parts) < 2:
                continue
            base = next(n for n, p in METHODS.items() if p == [j for j in parts if j != i])
            with_, without = by_photo.loc[nr], by_photo.loc[base]
            common = with_.index.intersection(without.index)
            rows.append(pd.DataFrame({
                "element": part,
                "para": f"{base} → {nr}",
                "delta_s": with_.loc[common, "s"] - without.loc[common, "s"],
                "sukces_z": with_.loc[common, "sukces"],
                "sukces_bez": without.loc[common, "sukces"],
            }))
    d = pd.concat(rows)
    summary = d.groupby("element", sort=False).agg(
        pary_wariantow=("para", "nunique"),
        pary_zdjec=("delta_s", "size"),
        delta_s=("delta_s", "mean"),
        sukces_bez=("sukces_bez", "mean"),
        sukces_z=("sukces_z", "mean"),
    )
    summary[["sukces_bez", "sukces_z"]] *= 100
    summary["delta_sukces"] = summary.sukces_z - summary.sukces_bez
    return summary


def gallery_comparison(r_min, r_mean):
    a, b = variant_table(r_min), variant_table(r_mean)
    cols = ["poprawna", "nieznana", "bledna", "sukces", "s"]
    t = a[["wariant", "N"]].join(a[cols].add_suffix("_min")).join(b[cols].add_suffix("_srednia"))
    t["zmiana_sukcesu"] = t.sukces_srednia - t.sukces_min
    changed = r_min.status.to_numpy() != r_mean.status.to_numpy()
    return t, pd.crosstab(r_min.status[changed], r_mean.status[changed])


def angle_table(r):
    t = r.groupby("kat").agg(N=("s", "size"), s=("s", "mean"), sukces=("sukces", "mean"),
                             bledna=("status", lambda x: (x == "bledna").mean()))
    t[["sukces", "bledna"]] *= 100
    return t.reindex(["front", "bok"])


def style_axes(ax):
    ax.grid(True, axis="x", color=ep.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="y", length=0, colors=ep.INK)
    ax.tick_params(axis="x", colors=ep.MUTED)


def plot_outcomes(t, path):
    used = [o for o in OUTCOMES if t[o].sum() > 0]
    labels = [f"{nr}. " + " + ".join(DISPLAY[p] for p in name.split("+")) for nr, name in zip(t.index, t.wariant)]
    y = np.arange(len(t))[::-1]
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=200)
    left = np.zeros(len(t))
    for o in used:
        v = t[o].to_numpy()
        ax.barh(y, v, left=left, height=0.7, color=COLORS[o], edgecolor="white", linewidth=1.5, label=OUTCOMES[o])
        rgb = matplotlib.colors.to_rgb(COLORS[o])
        ink = "white" if 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2] < 0.45 else ep.INK
        for yi, x0, w in zip(y, left, v):
            if w >= 10:
                ax.text(x0 + w / 2, yi, f"{w:.0f}%", ha="center", va="center", fontsize=8, color=ink)
        left += v
    ax.set_yticks(y, labels, fontsize=9)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Odsetek zdjęć testowych [%]", color=ep.INK)
    style_axes(ax)
    ax.legend(loc="lower center", bbox_to_anchor=(0.4, 1.0), ncol=len(used), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_element_effects(e, path):
    e = e.sort_values("delta_s")
    y = np.arange(len(e))[::-1]
    fig, ax = plt.subplots(figsize=(7, 2.8), dpi=200)
    ax.barh(y, e.delta_s, height=0.6, color=ep.SERIES[0])
    for yi, v in zip(y, e.delta_s):
        ax.text(v - 0.006, yi, f"{v:.3f}".replace(".", ",").replace("-", "−"), ha="right", va="center",
                fontsize=9, color=ep.INK)
    ax.axvline(0, color=ep.MUTED, linewidth=0.8)
    ax.xaxis.set_major_formatter(DECIMAL_COMMA)
    ax.set_yticks(y, [DISPLAY[i] for i in e.index], fontsize=10)
    ax.set_xlim(min(e.delta_s) * 1.25, 0.02)
    ax.set_xlabel("Średnia zmiana podobieństwa po dodaniu elementu", color=ep.INK)
    style_axes(ax)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--wyniki", default="wyniki_1n")
    p.add_argument("--porownanie", default="wyniki_1n_srednia", help="wyniki z galerią uśrednioną (pomijane, gdy brak)")
    args = p.parse_args()
    out = Path(args.wyniki)

    r = load(out / "wyniki_zdjec.csv")
    variants, effects, angles = variant_table(r), element_effects(r), angle_table(r)
    errors = r[r.status == "bledna"][["osoba", "wariant", "kat", "najblizsza", "d_min", "d_wlasciwa"]]

    for name, df in {"warianty": variants, "efekt_elementow": effects, "katy": angles, "bledne": errors}.items():
        df.to_csv(out / f"{name}.csv")
    plot_outcomes(variants, out / "wyniki_identyfikacji.png")
    plot_element_effects(effects, out / "efekt_elementow.png")

    pd.set_option("display.width", 200)
    for title, df in (("Warianty", variants), ("Efekt elementów", effects), ("Kąt", angles), ("Błędne", errors)):
        print(f"\n== {title}\n{df.round(3).to_string()}")
    mean_csv = Path(args.porownanie) / "wyniki_zdjec.csv"
    if mean_csv.exists():
        comparison, transitions = gallery_comparison(r, load(mean_csv))
        comparison.to_csv(out / "porownanie_galerii.csv")
        print(f"\n== Galeria min vs średnia\n{comparison.round(3).to_string()}")
        print(f"\nZmiany statusu (wiersze: min, kolumny: średnia)\n{transitions.to_string()}")
        print(f"Łącznie sukces: min {r.sukces.mean() * 100:.1f}%, średnia {load(mean_csv).sukces.mean() * 100:.1f}%")

    print(f"\nd_min: poprawna max {r[r.status == 'poprawna'].d_min.max():.4f}, "
          f"nieznana min {r[r.status == 'nieznana'].d_min.min():.4f}")


if __name__ == "__main__":
    main()
