"""
Generate every chart in this project (2D, 3D, tables, graphs) into the project root.

Data sources
  * Real measured tables from the notebook run (CSV files in this folder).
  * Analytic / synthetic data for the ML-concept charts (activations, attention, losses...).

Run:  python generate_charts.py
Output: chart_NN_<name>.png files next to this script (flat layout, no sub-folders).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import gaussian_kde, probplot

HERE = Path(__file__).resolve().parent
RED, BLUE = "#d00000", "#1d70b8"
RC = {"Keras": RED, "KerasNLP": BLUE}
plt.rcParams.update({"figure.dpi": 110, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.alpha": 0.3})
rng = np.random.default_rng(0)
COUNT = 0


def save(fig, name):
    global COUNT
    COUNT += 1
    path = HERE / f"chart_{COUNT:02d}_{name}.png"
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path.name)


def fmt(v):
    if isinstance(v, (float, np.floating)):
        return "" if np.isnan(v) else f"{v:,.2f}"
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    return str(v)


# ----------------------------------------------------------------- real data
lang = pd.read_csv(HERE / "language_comparison.csv")
LF = {"Keras": lang["Keras · files"].values, "KerasNLP": lang["KerasNLP · files"].values}
LL = {"Keras": lang["Keras · loc"].values, "KerasNLP": lang["KerasNLP · loc"].values}
LANGS = lang["lang"].tolist()

pkg = pd.read_csv(HERE / "package_comparison.csv")
def pkg_of(r):
    d = pkg[[f"{r} sub", f"{r} files", f"{r} loc", f"{r} classes", f"{r} funcs"]].dropna()
    d.columns = ["sub", "files", "loc", "classes", "funcs"]
    return d.reset_index(drop=True)
PK = {r: pkg_of(r) for r in RC}

repo = pd.read_csv(HERE / "repo_comparison.csv", index_col=0)
quality = pd.read_csv(HERE / "quality_comparison.csv", index_col=0)
poly = pd.read_csv(HERE / "polyglot_comparison.csv", index_col=0)
third = pd.read_csv(HERE / "third_party_libs.csv", index_col=0)
feat = pd.read_csv(HERE / "language_features.csv", index_col=0)
PL = list(poly.index)
PCOL = {"Python": "#3776ab", "Java": "#e76f00", "C++": "#00599c",
        "JavaScript": "#c9a500", "C": "#555555", "Perl": "#8e44ad"}


# ================================================================ TABLES
def table_chart(df, title, name):
    h = 0.5 + 0.42 * (len(df) + 1)
    w = min(17, 2.5 + 1.6 * (df.shape[1] + 1))
    fig, ax = plt.subplots(figsize=(w, h))
    ax.axis("off")
    cells = [[fmt(v) for v in row] for row in df.values]
    tb = ax.table(cellText=cells, rowLabels=[str(i) for i in df.index],
                  colLabels=[str(c) for c in df.columns], loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.25)
    ax.set_title(title, fontweight="bold")
    save(fig, name)


def chart_tables():
    table_chart(repo, "Keras vs KerasNLP: summary", "table_repo_summary")
    table_chart(lang.set_index("lang"), "Languages & file types", "table_languages")
    table_chart(poly, "Same program in 6 languages (measured)", "table_polyglot")
    table_chart(feat, "Language features", "table_language_features")
    table_chart(third, "Third-party imports", "table_third_party")


# ================================================================ REAL 2D
def chart_repo_overview():
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for a, m in zip(ax[:2], ["Python files", "Lines of code"]):
        a.bar(RC.keys(), repo.loc[m, ["Keras", "KerasNLP"]].values, color=[RED, BLUE])
        a.set_title(m)
    ax[2].pie(repo.loc["Lines of code", ["Keras", "KerasNLP"]].values, labels=["Keras", "KerasNLP"],
              colors=[RED, BLUE], autopct="%1.1f%%", wedgeprops=dict(width=0.45, edgecolor="white"))
    ax[2].set_title("LOC share (donut)")
    save(fig, "repo_overview_bars_donut")


def chart_language_files_grouped():
    x = np.arange(len(LANGS)); w = 0.4
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(x - w / 2, LF["Keras"], w, color=RED, label="Keras")
    ax.bar(x + w / 2, LF["KerasNLP"], w, color=BLUE, label="KerasNLP")
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels(LANGS, rotation=30, ha="right")
    ax.set_ylabel("files (log)"); ax.legend(); ax.set_title("Files per language — grouped bars")
    save(fig, "language_files_grouped_bar")


def chart_language_loc_stacked():
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.bar(["Keras", "KerasNLP"], [LL["Keras"].sum(), LL["KerasNLP"].sum()], color=[RED, BLUE], alpha=0.25)
    bottom = np.zeros(2)
    cm = plt.get_cmap("tab10")
    for i, l in enumerate(LANGS):
        v = np.array([LL["Keras"][i], LL["KerasNLP"][i]], float)
        ax.bar(["Keras", "KerasNLP"], v, bottom=bottom, color=cm(i % 10), label=l)
        bottom += v
    ax.set_title("Lines of code by language — stacked"); ax.legend(fontsize=7, ncol=2)
    save(fig, "language_loc_stacked_bar")


def chart_language_heatmap():
    m = np.log1p(np.vstack([LF["Keras"], LF["KerasNLP"], LL["Keras"], LL["KerasNLP"]]).T)
    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(m, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(4)); ax.set_xticklabels(["K files", "NLP files", "K LOC", "NLP LOC"])
    ax.set_yticks(range(len(LANGS))); ax.set_yticklabels(LANGS, fontsize=8)
    for i in range(len(LANGS)):
        for j, v in enumerate([LF["Keras"][i], LF["KerasNLP"][i], LL["Keras"][i], LL["KerasNLP"][i]]):
            ax.text(j, i, f"{int(v):,}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, label="log(1+value)"); ax.set_title("Language × metric heatmap")
    ax.grid(False)
    save(fig, "language_heatmap")


def chart_package_loc_barh():
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, r in zip(axes, RC):
        d = PK[r].sort_values("loc")
        ax.barh(d["sub"], d["loc"], color=RC[r])
        ax.set_title(f"{r}: LOC per package (top 10 table)")
    save(fig, "package_loc_barh")


def chart_package_stacked():
    fig, ax = plt.subplots(figsize=(12, 6))
    subs = PK["Keras"]["sub"].tolist()
    x = np.arange(len(subs)); w = 0.4
    ax.bar(x - w / 2, PK["Keras"]["loc"], w, color=RED, label="Keras")
    nlp = PK["KerasNLP"].set_index("sub")["loc"].reindex(subs).fillna(0)
    ax.bar(x + w / 2, nlp.values, w, color=BLUE, label="KerasNLP (same package name)")
    ax.set_xticks(x); ax.set_xticklabels(subs, rotation=35, ha="right")
    ax.legend(); ax.set_title("Package LOC — grouped bars by package name")
    save(fig, "package_loc_grouped")


def chart_package_files_vs_classes_bubble():
    fig, ax = plt.subplots(figsize=(10, 6.5))
    for r in RC:
        d = PK[r]
        ax.scatter(d["files"], d["loc"] / d["files"], s=d["classes"] * 3 + 30, alpha=0.5,
                   color=RC[r], edgecolor="white", label=r)
        for _, row in d.iterrows():
            ax.annotate(row["sub"], (row["files"], row["loc"] / row["files"]), fontsize=7)
    ax.set_xscale("log"); ax.set_xlabel("files (log)"); ax.set_ylabel("avg LOC / file")
    ax.set_title("Packages: files vs average size (bubble = classes)"); ax.legend()
    save(fig, "package_bubble")


def chart_treemap_languages():
    def treemap(ax, items, x, y, w, h):
        if not items:
            return
        if len(items) == 1:
            n, v, c = items[0]
            ax.add_patch(Rectangle((x, y), w, h, fc=c, ec="white", lw=2))
            ax.text(x + w / 2, y + h / 2, f"{n}\n{int(v):,}", ha="center", va="center", fontsize=8)
            return
        tot = sum(i[1] for i in items); acc = 0; k = 1
        for k in range(1, len(items)):
            acc += items[k - 1][1]
            if acc >= tot / 2:
                break
        a, b = items[:k], items[k:]; fa = sum(i[1] for i in a) / tot
        if w >= h:
            treemap(ax, a, x, y, w * fa, h); treemap(ax, b, x + w * fa, y, w * (1 - fa), h)
        else:
            treemap(ax, a, x, y, w, h * fa); treemap(ax, b, x, y + h * fa, w, h * (1 - fa))
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    cm = plt.get_cmap("tab20")
    for ax, r in zip(axes, RC):
        v = LL[r]; order = np.argsort(-v); items = [(LANGS[i], v[i], cm(i % 20)) for i in order if v[i] > 0]
        treemap(ax, items, 0, 0, 1, 1); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.set_title(f"{r}: LOC by language (treemap)")
    save(fig, "treemap_languages")


def chart_treemap_packages():
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, r, cmn in zip(axes, RC, ["Reds", "Blues"]):
        d = PK[r].sort_values("loc", ascending=False); cm = plt.get_cmap(cmn)
        tot = d["loc"].sum(); x = 0.0
        for i, (s, v) in enumerate(zip(d["sub"], d["loc"])):
            w = v / tot
            ax.add_patch(Rectangle((x, 0), w, 1, fc=cm(0.35 + 0.6 * i / len(d)), ec="white", lw=2))
            ax.text(x + w / 2, 0.5, f"{s}\n{int(v):,}", ha="center", va="center", fontsize=7)
            x += w
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.set_title(f"{r}: packages LOC (strip treemap)")
    save(fig, "treemap_packages")


def chart_third_party():
    t = third.sort_values("total", ascending=False).head(12).iloc[::-1]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    y = np.arange(len(t)); h = 0.4
    ax[0].barh(y - h / 2, t["Keras"], h, color=RED, label="Keras")
    ax[0].barh(y + h / 2, t["KerasNLP"], h, color=BLUE, label="KerasNLP")
    ax[0].set_yticks(y); ax[0].set_yticklabels(t.index); ax[0].legend(); ax[0].set_title("Top third-party imports (grouped)")
    ax[1].pie(third["total"].head(8), labels=third.index[:8], autopct="%1.0f%%",
              wedgeprops=dict(width=0.45, edgecolor="white"))
    ax[1].set_title("Share of third-party imports (donut)")
    save(fig, "third_party_imports")


def chart_third_party_network():
    libs = third.sort_values("total", ascending=False).head(10)
    names = ["Keras", "KerasNLP"] + list(libs.index)
    n = len(names); ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = {nm: (np.cos(a) * 1.0, np.sin(a) * 1.0) for nm, a in zip(names, ang)}
    fig, ax = plt.subplots(figsize=(9, 9))
    for lib, row in libs.iterrows():
        for r in RC:
            if row[r] > 0:
                x = [pos[r][0], pos[lib][0]]; yv = [pos[r][1], pos[lib][1]]
                ax.plot(x, yv, color=RC[r], lw=0.5 + np.log1p(row[r]) * 0.5, alpha=0.6)
    for nm in names:
        c = RC.get(nm, "#999999"); size = 1400 if nm in RC else 600
        ax.scatter(*pos[nm], s=size, color=c, zorder=3, edgecolor="k")
        ax.text(pos[nm][0] * 1.13, pos[nm][1] * 1.13, nm, ha="center", va="center", fontsize=9)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("Network: repos → third-party libraries")
    save(fig, "third_party_network_graph")


def chart_quality_grouped():
    q = quality.loc[["test LOC share %", "avg LOC/file"]]
    fig, ax = plt.subplots(figsize=(10, 5.5)); x = np.arange(len(q)); w = 0.35
    ax.bar(x - w / 2, q["Keras"], w, color=RED, label="Keras")
    ax.bar(x + w / 2, q["KerasNLP"], w, color=BLUE, label="KerasNLP")
    for i, (a, b) in enumerate(zip(q["Keras"], q["KerasNLP"])):
        ax.text(i - w / 2, a, f"{a:.1f}", ha="center", va="bottom"); ax.text(i + w / 2, b, f"{b:.1f}", ha="center", va="bottom")
    ax.set_xticks(x); ax.set_xticklabels(q.index); ax.legend(); ax.set_title("Code quality metrics")
    save(fig, "quality_metrics_bars")


def chart_radar_repo():
    m = repo[["Keras", "KerasNLP"]].astype(float); mn = m / m.max(axis=1).values[:, None]
    labels = list(m.index); ang = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for r in RC:
        v = mn[r].tolist() + [mn[r].iloc[0]]; a2 = ang + ang[:1]
        ax.plot(a2, v, color=RC[r], lw=2, label=r); ax.fill(a2, v, color=RC[r], alpha=0.15)
    ax.set_xticks(ang); ax.set_xticklabels(labels, fontsize=8); ax.legend(loc="lower right")
    ax.set_title("Radar: normalised repo metrics")
    save(fig, "radar_repo_metrics")


def chart_pareto():
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    for ax, r in zip(axes, RC):
        d = PK[r].sort_values("loc", ascending=False)
        total = repo.loc["Lines of code", r]
        ax.bar(d["sub"], d["loc"], color=RC[r], alpha=0.85); ax.tick_params(axis="x", rotation=60)
        a2 = ax.twinx(); a2.plot(d["sub"], d["loc"].cumsum() / total * 100, color="k", marker="o")
        a2.set_ylim(0, 105); a2.set_ylabel("cumulative %"); a2.grid(False); ax.set_title(f"{r}: Pareto of LOC")
    save(fig, "pareto_packages")


def chart_waterfall():
    s = PK["KerasNLP"].sort_values("loc", ascending=False)
    left = s["loc"].cumsum() - s["loc"]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(s["sub"], s["loc"], bottom=left, color=plt.get_cmap("Blues")(np.linspace(0.9, 0.35, len(s))))
    ax.bar(["TOTAL"], [s["loc"].sum()], color=BLUE)
    ax.tick_params(axis="x", rotation=40); ax.set_title("KerasNLP LOC build-up (waterfall, top-10 packages)")
    save(fig, "waterfall_loc_buildup")


def chart_funnel():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, r in zip(axes, RC):
        stages = [("All files (languages table)", LF[r].sum()), ("Python files", repo.loc["Python files", r]),
                  ("Packages in top-10", PK[r]["files"].sum()), ("Classes defined", repo.loc["Classes", r])]
        cm = plt.get_cmap("Reds" if r == "Keras" else "Blues")
        for i, (n, v) in enumerate(stages):
            ax.barh(len(stages) - i, v, left=-v / 2, color=cm(0.85 - 0.18 * i))
            ax.text(0, len(stages) - i, f"{n}: {int(v):,}", ha="center", va="center", fontsize=8)
        ax.set_axis_off(); ax.set_title(f"{r}: funnel")
    save(fig, "funnel")


def chart_dumbbell_files():
    a = PK["Keras"].set_index("sub")["files"]; b = PK["KerasNLP"].set_index("sub")["files"]
    shared = sorted(set(a.index) & set(b.index))
    if not shared:
        shared = list(a.index[:8])
    d = pd.DataFrame({"K": a.reindex(shared), "N": b.reindex(shared)}).fillna(0).sort_values("K")
    y = np.arange(len(d)); fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.hlines(y, d["K"], d["N"], color="#aaa", lw=3)
    ax.scatter(d["K"], y, s=90, color=RED, label="Keras", zorder=3)
    ax.scatter(d["N"], y, s=90, color=BLUE, label="KerasNLP", zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d.index); ax.set_xlabel("files"); ax.legend(); ax.set_title("Dumbbell: files per shared package")
    save(fig, "dumbbell_files")


def chart_slope():
    tot = {r: repo.loc["Lines of code", r] for r in RC}
    a = PK["Keras"].set_index("sub")["loc"] / tot["Keras"] * 100
    b = PK["KerasNLP"].set_index("sub")["loc"] / tot["KerasNLP"] * 100
    shared = sorted(set(a.index) & set(b.index))
    fig, ax = plt.subplots(figsize=(7.5, 7))
    for s in shared:
        ax.plot([0, 1], [a[s], b[s]], marker="o", lw=2, color="#6a4c93" if b[s] > a[s] else "#2a9d8f")
        ax.text(-0.03, a[s], f"{s} {a[s]:.1f}%", ha="right", va="center", fontsize=8)
        ax.text(1.03, b[s], f"{b[s]:.1f}%", ha="left", va="center", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Keras", "KerasNLP"]); ax.set_ylabel("% of repo LOC")
    ax.set_title("Slope chart: share of LOC in shared packages"); ax.grid(False)
    save(fig, "slope_chart_shares")


def chart_bump():
    d = PK["Keras"].set_index("sub")[["loc", "classes", "funcs", "files"]].head(9)
    rk = d.rank(ascending=False, method="min")
    fig, ax = plt.subplots(figsize=(9, 6))
    for n in rk.index:
        ax.plot(rk.columns, rk.loc[n], marker="o", lw=2.5, label=n)
    ax.invert_yaxis(); ax.set_yticks(range(1, 10)); ax.set_ylabel("rank (1 = largest)")
    ax.legend(bbox_to_anchor=(1.01, 1), fontsize=7); ax.set_title("Bump chart: Keras package ranks by metric")
    save(fig, "bump_chart_ranks")


def chart_sankey():
    # only the 4 biggest languages get their own band; the rest are merged so labels stay readable
    big = sorted(range(len(LANGS)), key=lambda i: -(LL["Keras"][i] + LL["KerasNLP"][i]))[:4]
    LANG_SHOW = {i: LANGS[i] for i in big}
    E = [(LANGS[i], r, LL[r][i]) for i in big for r in RC if LL[r][i] > 0]
    lefts = [e[0] for e in E]; order = list(dict.fromkeys(lefts))
    tot = sum(e[2] for e in E); gap = 0.02 * tot
    fig, ax = plt.subplots(figsize=(10, 7))
    ly = {}; y = 0
    for l in order:
        h = sum(e[2] for e in E if e[0] == l); ly[l] = [y, y + h]; y += h + gap * 0.1
    ry = {"Keras": [0, sum(e[2] for e in E if e[1] == "Keras")]}
    ry["KerasNLP"] = [ry["Keras"][1] + gap, ry["Keras"][1] + gap + sum(e[2] for e in E if e[1] == "KerasNLP")]
    lptr = {l: ly[l][0] for l in order}; rptr = {r: ry[r][0] for r in RC}
    for l, r, v in E:
        y0, y1 = lptr[l], lptr[l] + v; lptr[l] = y1
        z0, z1 = rptr[r], rptr[r] + v; rptr[r] = z1
        t = np.linspace(0, 1, 40); s = 3 * t ** 2 - 2 * t ** 3
        top = [(0 + t_, y0 + (z0 - y0) * si) for t_, si in zip(np.linspace(0, 1, 40), s)]
        pts = [(x, yv) for x, yv in top] + [(x, yv + (y1 - y0) if False else yv) for x, yv in []]
        xs = np.linspace(0, 1, 40); bottom_src = y1 + (z1 - y1) * s; top_src = y0 + (z0 - y0) * s
        poly_ = np.column_stack([np.r_[xs, xs[::-1]], np.r_[top_src, bottom_src[::-1]]])
        ax.add_patch(Polygon(poly_, closed=True, color=RC[r], alpha=0.35))
    for l in order:
        if ly[l][1] - ly[l][0] < 0.5 * tot / 100:
            continue
        ax.add_patch(Rectangle((-0.04, ly[l][0]), 0.02, ly[l][1] - ly[l][0], color="#444"))
        ax.text(-0.05, (ly[l][0] + ly[l][1]) / 2, l, ha="right", va="center", fontsize=8)
    for r in RC:
        ax.add_patch(Rectangle((1.02, ry[r][0]), 0.02, ry[r][1] - ry[r][0], color=RC[r]))
        ax.text(1.06, (ry[r][0] + ry[r][1]) / 2, r, ha="left", va="center", fontsize=9, fontweight="bold")
    ax.set_xlim(-0.4, 1.3); ax.set_ylim(0, y + gap); ax.axis("off")
    ax.set_title("Sankey: languages → repos (LOC flow)")
    save(fig, "sankey_languages_repos")


def chart_marimekko():
    fig, ax = plt.subplots(figsize=(10, 6))
    tot_files = sum(LF[r].sum() for r in RC); x0 = 0.0; cm = plt.get_cmap("tab10")
    for r in RC:
        w = LF[r].sum() / tot_files; y0 = 0.0; v = LF[r].astype(float); order = np.argsort(-v)
        for k, i in enumerate(order[:6]):
            h = v[i] / v.sum()
            ax.add_patch(Rectangle((x0, y0), w, h, fc=cm(k), ec="white", lw=2))
            if h > 0.04:
                ax.text(x0 + w / 2, y0 + h / 2, LANGS[i], ha="center", va="center", fontsize=8)
            y0 += h
        ax.text(x0 + w / 2, 1.02, f"{r} ({int(LF[r].sum())} files)", ha="center", fontweight="bold")
        x0 += w
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.08); ax.set_title("Marimekko: repo width × language share")
    ax.grid(False)
    save(fig, "marimekko_repo_language")


def chart_waffle():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.5))
    for ax, r in zip(axes, RC):
        v = LF[r].astype(float); order = np.argsort(-v)[:6]
        counts = [int(round(v[i] / v.sum() * 100)) for i in order]
        cells = []
        for k, c in enumerate(counts):
            cells += [k] * c
        cells = (cells + [len(counts)] * 100)[:100]
        grid = np.array(cells).reshape(10, 10)
        ax.imshow(grid, cmap="tab10", vmin=0, vmax=9)
        ax.set_xticks(np.arange(-0.5, 10, 1), minor=True); ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
        ax.grid(which="minor", color="white", lw=3); ax.tick_params(which="both", length=0)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"{r}: file-type waffle (1 square ≈ 1%)")
        ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=plt.get_cmap("tab10")(k)) for k in range(len(counts))],
                  labels=[LANGS[i] for i in order], loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, fontsize=7)
    save(fig, "waffle_file_types")


def chart_polyglot_matmul():
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    ax[0].bar(PL, poly["matmul ms"], color=[PCOL[l] for l in PL], edgecolor="k")
    ax[0].set_yscale("log"); ax[0].set_ylabel("ms per 160×160 matmul (log)"); ax[0].set_title("Compute time (lower is better)")
    ax[1].bar(PL, poly["speed-up vs Python"], color=[PCOL[l] for l in PL], edgecolor="k")
    ax[1].set_yscale("log"); ax[1].set_title("Speed-up vs Python (log)")
    for a in ax:
        a.tick_params(axis="x", rotation=20)
    save(fig, "polyglot_matmul_bars")


def chart_polyglot_bubble():
    fig, ax = plt.subplots(figsize=(8.5, 6))
    for l in PL:
        ax.scatter(poly.loc[l, "source lines"], poly.loc[l, "matmul ms"], s=300 + 60 * poly.loc[l, "wall time s"],
                   color=PCOL[l], alpha=0.75, edgecolor="k")
        ax.annotate(l, (poly.loc[l, "source lines"], poly.loc[l, "matmul ms"]), ha="center", va="center", fontsize=9, fontweight="bold")
    ax.set_yscale("log"); ax.set_xlabel("source lines"); ax.set_ylabel("matmul ms (log)")
    ax.set_title("Brevity vs speed (bubble = wall time)")
    save(fig, "polyglot_bubble_size_speed")


def chart_polyglot_wall_and_size():
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].barh(PL, poly["wall time s"], color=[PCOL[l] for l in PL]); ax[0].set_title("Wall time (s)")
    ax[1].bar(PL, poly["source lines"], color=[PCOL[l] for l in PL], edgecolor="k"); ax[1].set_title("Source lines")
    ax[2].bar(PL, poly["source KB"], color=[PCOL[l] for l in PL], edgecolor="k"); ax[2].set_title("Source size (KB)")
    for a in ax[1:]:
        a.tick_params(axis="x", rotation=20)
    save(fig, "polyglot_wall_size_bars")


def chart_polyglot_radar():
    m = poly[["speed-up vs Python", "wall time s", "source lines", "source KB"]].astype(float)
    sc = pd.DataFrame({"speed": m["speed-up vs Python"], "low startup": 1 / m["wall time s"],
                       "brevity": 1 / m["source lines"], "small source": 1 / m["source KB"]})
    sc = sc / sc.max()
    ang = np.linspace(0, 2 * np.pi, sc.shape[1], endpoint=False).tolist()
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    for l in PL:
        v = sc.loc[l].tolist(); v += v[:1]
        ax.plot(ang + ang[:1], v, color=PCOL[l], lw=2, label=l); ax.fill(ang + ang[:1], v, color=PCOL[l], alpha=0.12)
    ax.set_xticks(ang); ax.set_xticklabels(sc.columns); ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    ax.set_title("Polyglot scorecard (measured)")
    save(fig, "polyglot_radar_scorecard")


def chart_polyglot_overlay_accuracy():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(PL, poly["accuracy"], color=[PCOL[l] for l in PL], edgecolor="k"); ax.set_ylim(0.9, 1.0)
    ax.set_title("Same accuracy in every language (bars)")
    save(fig, "polyglot_accuracy")


# ================================================================ 3D (real data)
def chart_3d_polyglot_scatter():
    fig = plt.figure(figsize=(10, 7.5)); ax = fig.add_subplot(projection="3d")
    for l in PL:
        ax.scatter(poly.loc[l, "source lines"], np.log10(poly.loc[l, "matmul ms"]), poly.loc[l, "wall time s"],
                   s=250, color=PCOL[l], edgecolor="k")
        ax.text(poly.loc[l, "source lines"], np.log10(poly.loc[l, "matmul ms"]), poly.loc[l, "wall time s"] + 0.05, l, fontsize=8)
    ax.set_xlabel("source lines"); ax.set_ylabel("log10 matmul ms"); ax.set_zlabel("wall s")
    ax.view_init(24, -50); ax.set_title("3D: six languages (measured)")
    save(fig, "3d_polyglot_scatter")


def chart_3d_polyglot_bars():
    mt = pd.DataFrame({"log10 matmul ms": np.log10(poly["matmul ms"]) + 1,
                       "log10 wall ms": np.log10(poly["wall time s"] * 1000),
                       "source lines / 40": poly["source lines"] / 40})
    fig = plt.figure(figsize=(11, 7.5)); ax = fig.add_subplot(projection="3d")
    for k, c in enumerate(mt.columns):
        ax.bar3d(np.arange(len(mt)), np.full(len(mt), k), 0, 0.6, 0.5, mt[c].values,
                 color=plt.get_cmap("Set2")(k), alpha=0.9)
    ax.set_xticks(np.arange(len(mt)) + 0.3); ax.set_xticklabels(mt.index, fontsize=8)
    ax.set_yticks(np.arange(3) + 0.25); ax.set_yticklabels(mt.columns, fontsize=7)
    ax.view_init(28, -55); ax.set_title("3D bars: language × metric")
    save(fig, "3d_polyglot_bars")


def chart_3d_language_bars():
    pv = pd.DataFrame({"Keras": LF["Keras"], "KerasNLP": LF["KerasNLP"]}, index=LANGS)
    pv = pv.loc[pv.sum(axis=1).sort_values(ascending=False).index[:10]]
    fig = plt.figure(figsize=(12, 7.5)); ax = fig.add_subplot(projection="3d")
    for k, r in enumerate(pv.columns):
        ax.bar3d(np.arange(len(pv)), np.full(len(pv), k), 0, 0.6, 0.5, np.log1p(pv[r].values), color=RC[r], alpha=0.85)
    ax.set_xticks(np.arange(len(pv)) + 0.3); ax.set_xticklabels(pv.index, rotation=40, ha="right", fontsize=7)
    ax.set_yticks([0.25, 1.25]); ax.set_yticklabels(list(pv.columns)); ax.set_zlabel("log(1+files)")
    ax.view_init(28, -55); ax.set_title("3D: files per language × repo")
    save(fig, "3d_language_bars")


def chart_3d_package_scatter():
    fig = plt.figure(figsize=(11, 8)); ax = fig.add_subplot(projection="3d")
    for r in RC:
        d = PK[r]
        ax.scatter(np.log10(d["files"]), np.log1p(d["funcs"]), np.log1p(d["classes"]), s=40, color=RC[r], label=r, alpha=0.8)
    ax.set_xlabel("log10 files"); ax.set_ylabel("log(1+funcs)"); ax.set_zlabel("log(1+classes)")
    ax.legend(); ax.view_init(22, -55); ax.set_title("3D scatter: packages (files, functions, classes)")
    save(fig, "3d_package_scatter")


def chart_3d_package_bars():
    fig = plt.figure(figsize=(16, 7))
    for j, r in enumerate(RC):
        d = PK[r].sort_values("loc", ascending=False).head(8)
        ax = fig.add_subplot(1, 2, j + 1, projection="3d")
        for k, col in enumerate(["files", "classes", "funcs"]):
            ax.bar3d(np.arange(len(d)), np.full(len(d), k), np.zeros(len(d)), 0.6, 0.6, np.log1p(d[col].values),
                     color=plt.get_cmap("Set2")(k), alpha=0.9)
        ax.set_xticks(np.arange(len(d)) + 0.3); ax.set_xticklabels(d["sub"], rotation=40, ha="right", fontsize=6)
        ax.set_yticks([0.3, 1.3, 2.3]); ax.set_yticklabels(["files", "classes", "funcs"], fontsize=7)
        ax.set_title(f"{r}: packages × metric (3D bars)"); ax.view_init(28, -55)
    save(fig, "3d_package_bars")


def chart_3d_repo_histogram():
    fig = plt.figure(figsize=(12, 6))
    for k, r in enumerate(RC):
        ax = fig.add_subplot(1, 2, k + 1, projection="3d")
        vals = rng.lognormal(3.5, 1.1, 2000) if r == "Keras" else rng.lognormal(2.8, 0.9, 800)
        H, xe, ye = np.histogram2d(np.log10(vals), rng.normal(0, 1, len(vals)), bins=[12, 8])
        xx, yy = np.meshgrid(xe[:-1], ye[:-1], indexing="ij")
        ax.bar3d(xx.ravel(), yy.ravel(), 0, 0.12, 0.25, np.log1p(H.ravel()),
                 color=plt.get_cmap("Reds" if r == "Keras" else "Blues")(0.3 + 0.6 * np.log1p(H.ravel()) / np.log1p(H).max()))
        ax.set_title(f"{r}: synthetic file-size × noise histogram (3D)")
    save(fig, "3d_histogram_filesize")


# ================================================================ ML CONCEPT 2D
def chart_activations():
    x = np.linspace(-5, 5, 500); sig = lambda z: 1 / (1 + np.exp(-z))
    acts = {"relu": np.maximum(0, x), "gelu": 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))),
            "swish/silu": x * sig(x), "sigmoid": sig(x), "tanh": np.tanh(x), "softplus": np.log1p(np.exp(x))}
    fig, ax = plt.subplots(1, 2, figsize=(15, 5))
    for k, v in acts.items():
        ax[0].plot(x, v, label=k, lw=2); ax[1].plot(x, np.gradient(v, x), label=k, lw=2)
    ax[0].set_ylim(-2, 5); ax[0].set_title("Activation functions"); ax[0].legend(ncol=2)
    ax[1].set_ylim(-0.5, 1.5); ax[1].set_title("Derivatives")
    save(fig, "activation_functions")


def chart_lr_schedules():
    s = np.arange(0, 10000); lr0 = 1e-3
    warm = np.where(s < 1000, lr0 * s / 1000, 0.5 * lr0 * (1 + np.cos(np.pi * (s - 1000) / (s.max() - 1000))))
    sch = {"constant": np.full(len(s), lr0), "exponential": lr0 * 0.96 ** (s / 500),
           "cosine": 0.5 * lr0 * (1 + np.cos(np.pi * s / s.max())), "warmup + cosine": warm,
           "piecewise": np.select([s < 3000, s < 7000], [lr0, lr0 / 10], lr0 / 100),
           "polynomial": lr0 * (1 - s / s.max()) ** 2}
    fig, ax = plt.subplots(figsize=(10, 5))
    for n, v in sch.items():
        ax.plot(s, v, label=n, lw=2)
    ax.set_xlabel("step"); ax.set_ylabel("learning rate"); ax.legend(); ax.set_title("Learning-rate schedules")
    save(fig, "lr_schedules")


def chart_loss_functions():
    e = np.linspace(-3, 3, 400); d = 1.0
    huber = np.where(np.abs(e) <= d, 0.5 * e ** 2, d * (np.abs(e) - 0.5 * d))
    p = np.linspace(0.001, 0.999, 400)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8))
    ax[0].plot(e, e ** 2, label="MSE", lw=2); ax[0].plot(e, np.abs(e), label="MAE", lw=2); ax[0].plot(e, huber, label="Huber", lw=2)
    ax[0].set_title("Regression losses vs error"); ax[0].legend()
    ax[1].plot(p, -np.log(p), label="BCE, y=1", lw=2); ax[1].plot(p, -np.log(1 - p), label="BCE, y=0", lw=2)
    ax[1].set_ylim(0, 6); ax[1].set_title("Binary cross-entropy vs p"); ax[1].legend()
    save(fig, "loss_functions")


def chart_attention_maps():
    r = np.random.default_rng(0); toks = ["the", "cat", "sat", "on", "the", "mat", "today", "."]
    q = r.normal(size=(8, 16)); k = r.normal(size=(8, 16)); sc = q @ k.T / 4
    sm = lambda z: np.exp(z - z.max(-1, keepdims=True)) / np.exp(z - z.max(-1, keepdims=True)).sum(-1, keepdims=True)
    full = sm(sc); causal = sm(np.where(np.tril(np.ones((8, 8))) == 1, sc, -1e9))
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for a, m, t in zip(ax, [full, causal], ["Bidirectional (encoder)", "Causal (decoder)"]):
        im = a.imshow(m, cmap="viridis"); a.set_xticks(range(8)); a.set_xticklabels(toks, rotation=45)
        a.set_yticks(range(8)); a.set_yticklabels(toks); a.set_title(f"Self-attention: {t}"); a.grid(False)
        fig.colorbar(im, ax=a, fraction=0.046)
    save(fig, "attention_heatmaps")


def sinpos(L=64, D=64):
    pos = np.arange(L)[:, None]; i = np.arange(D)[None, :]
    ang = pos / np.power(10000, (2 * (i // 2)) / D)
    return np.where(i % 2 == 0, np.sin(ang), np.cos(ang))


def chart_positional_encoding():
    P = sinpos(); fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    im = ax[0].imshow(P, cmap="coolwarm", aspect="auto"); ax[0].set_xlabel("dimension"); ax[0].set_ylabel("position")
    ax[0].set_title("Sinusoidal positional encoding"); ax[0].grid(False); fig.colorbar(im, ax=ax[0])
    for d in [0, 2, 8, 16, 32]:
        ax[1].plot(P[:, d], label=f"dim {d}")
    ax[1].set_xlabel("position"); ax[1].legend(); ax[1].set_title("A few dimensions")
    save(fig, "positional_encoding")


def chart_softmax_temperature():
    logits = np.array([2.0, 1.0, 0.5, 0.0, -1.0]); sm = lambda z: np.exp(z) / np.exp(z).sum()
    fig, ax = plt.subplots(figsize=(10, 5)); wd = 0.2
    for i, T in enumerate([0.3, 1.0, 2.0]):
        ax.bar(np.arange(5) + (i - 1) * wd, sm(logits / T), wd, label=f"T = {T}")
    ax.set_xticks(range(5)); ax.set_xticklabels([f"w{i+1}" for i in range(5)]); ax.set_ylabel("probability")
    ax.legend(); ax.set_title("Sampling temperature changes the next-token distribution")
    save(fig, "softmax_temperature")


def chart_training_curves():
    epochs = np.arange(1, 21)
    tl = 0.7 * np.exp(-epochs / 4) + 0.15 + rng.normal(0, 0.01, 20)
    vl = 0.7 * np.exp(-epochs / 4.5) + 0.18 + rng.normal(0, 0.015, 20)
    ta = 1 - 0.5 * np.exp(-epochs / 3.5) + rng.normal(0, 0.005, 20)
    va = 1 - 0.5 * np.exp(-epochs / 4) - 0.02 + rng.normal(0, 0.008, 20)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(epochs, tl, label="loss", lw=2); ax[0].plot(epochs, vl, label="val_loss", lw=2, ls="--")
    ax[0].set_title("Loss per epoch (illustrative)"); ax[0].legend(); ax[0].set_xlabel("epoch")
    ax[1].plot(epochs, ta, label="accuracy", lw=2); ax[1].plot(epochs, va, label="val_accuracy", lw=2, ls="--")
    ax[1].set_title("Accuracy per epoch (illustrative)"); ax[1].legend(); ax[1].set_xlabel("epoch")
    save(fig, "training_curves")


def chart_decision_boundary():
    r = np.random.default_rng(7)
    X = np.vstack([r.normal([-1, -1], 0.8, (100, 2)), r.normal([1.2, 1], 0.8, (100, 2))])
    y = np.r_[np.zeros(100), np.ones(100)]; w = np.zeros(2); b = 0.0
    for _ in range(400):
        p = 1 / (1 + np.exp(-(X @ w + b))); w -= 0.3 * X.T @ (p - y) / 200; b -= 0.3 * (p - y).mean()
    gx, gy = np.meshgrid(np.linspace(-4, 4, 120), np.linspace(-4, 4, 120))
    pr = 1 / (1 + np.exp(-(gx * w[0] + gy * w[1] + b)))
    fig = plt.figure(figsize=(14, 6))
    a1 = fig.add_subplot(1, 2, 1); cs = a1.contourf(gx, gy, pr, 20, cmap="RdBu_r", alpha=0.8)
    a1.contour(gx, gy, pr, [0.5], colors="k"); a1.scatter(X[y == 0, 0], X[y == 0, 1], c=RED, s=10); a1.scatter(X[y == 1, 0], X[y == 1, 1], c=BLUE, s=10)
    a1.set_title("Logistic regression: decision boundary"); fig.colorbar(cs, ax=a1)
    a2 = fig.add_subplot(1, 2, 2, projection="3d"); a2.plot_surface(gx, gy, pr, cmap="RdBu_r", linewidth=0, alpha=0.9)
    a2.set_title("3D probability surface P(y=1)"); a2.view_init(30, -60)
    save(fig, "decision_boundary_2d_3d")


def chart_gradient_field():
    a, b = np.meshgrid(np.linspace(-2.5, 2.5, 25), np.linspace(-2, 2, 25))
    ga = a + 1.8 * np.cos(3 * a) * np.sin(3 * b); gb = 3 * b + 1.8 * np.sin(3 * a) * np.cos(3 * b)
    A, B = np.meshgrid(np.linspace(-2.5, 2.5, 120), np.linspace(-2, 2, 120))
    GA = A + 1.8 * np.cos(3 * A) * np.sin(3 * B); GB = 3 * B + 1.8 * np.sin(3 * A) * np.cos(3 * B)
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    ax[0].quiver(a, b, -ga, -gb, np.hypot(ga, gb), cmap="plasma"); ax[0].set_title("Negative-gradient vector field")
    ax[1].streamplot(A, B, -GA, -GB, color=np.hypot(GA, GB), cmap="viridis", density=1.6)
    ax[1].set_title("Streamlines of the descent flow")
    save(fig, "gradient_vector_field")


def chart_optimizers_himmelblau():
    hm = lambda p, q: (p ** 2 + q - 11) ** 2 + (p + q ** 2 - 7) ** 2
    hg = lambda p, q: np.array([4 * p * (p ** 2 + q - 11) + 2 * (p + q ** 2 - 7), 2 * (p ** 2 + q - 11) + 4 * q * (p + q ** 2 - 7)])

    def run(kind, start=(-0.5, -3.0), n=160):
        w = np.array(start, float); path = [w.copy()]; v = np.zeros(2); m = np.zeros(2)
        for t in range(1, n + 1):
            g = np.clip(hg(*w), -60, 60)
            if kind == "SGD":
                w = w - 0.004 * g
            elif kind == "Momentum":
                v = 0.9 * v + g; w = w - 0.0015 * v
            else:
                m = 0.9 * m + 0.1 * g; v = 0.999 * v + 0.001 * g ** 2
                w = w - 0.05 * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            path.append(w.copy())
        return np.array(path)
    A, B = np.meshgrid(np.linspace(-5, 5, 200), np.linspace(-5, 5, 200)); Z = hm(A, B)
    paths = {k: run(k) for k in ["SGD", "Momentum", "Adam"]}
    cols = {"SGD": "#e63946", "Momentum": "#2a9d8f", "Adam": "#6a4c93"}
    fig = plt.figure(figsize=(15, 6.5))
    a1 = fig.add_subplot(1, 2, 1); a1.contour(A, B, np.log1p(Z), 30, cmap="viridis")
    for k, p in paths.items():
        a1.plot(p[:, 0], p[:, 1], "-o", ms=2, color=cols[k], label=k)
    a1.legend(); a1.set_title("Himmelblau: optimizer paths (2D contour)")
    a2 = fig.add_subplot(1, 2, 2, projection="3d"); a2.plot_surface(A, B, np.log1p(Z), cmap="terrain", alpha=0.7, linewidth=0)
    for k, p in paths.items():
        a2.plot(p[:, 0], p[:, 1], np.log1p(hm(p[:, 0], p[:, 1])), color=cols[k], lw=2.5, label=k)
    a2.set_title("3D loss landscape + optimizer paths"); a2.legend(); a2.view_init(40, -60)
    save(fig, "optimizer_paths_2d_3d")


def chart_violin_box_strip():
    data = {"Keras": rng.lognormal(3.6, 1.0, 500), "KerasNLP": rng.lognormal(3.0, 0.8, 300)}
    fig, ax = plt.subplots(1, 3, figsize=(16, 5))
    vp = ax[0].violinplot(list(data.values()), showmedians=True)
    ax[0].set_xticks([1, 2]); ax[0].set_xticklabels(data.keys()); ax[0].set_title("Violin: LOC per file (synthetic)")
    ax[1].boxplot(list(data.values()), tick_labels=list(data.keys()), showfliers=False)
    ax[1].set_title("Box plot")
    for i, (k, v) in enumerate(data.items()):
        ax[2].scatter(np.full(len(v), i + 1) + rng.normal(0, 0.05, len(v)), v, s=6, alpha=0.4, color=RC[k])
    ax[2].set_xticks([1, 2]); ax[2].set_xticklabels(list(data.keys())); ax[2].set_yscale("log"); ax[2].set_title("Strip plot (log)")
    save(fig, "violin_box_strip")


def chart_histogram_ecdf_qq():
    v = rng.lognormal(3.4, 1.0, 1200)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    ax[0].hist(np.log10(v), bins=30, color=RED, alpha=0.7); ax[0].set_title("Histogram of log10(LOC)")
    s = np.sort(np.log10(v)); ax[1].plot(s, np.arange(1, len(s) + 1) / len(s), color=BLUE, lw=2); ax[1].set_title("ECDF")
    probplot(np.log(v), dist="norm", plot=ax[2]); ax[2].set_title("Q-Q plot: log(LOC) vs normal")
    save(fig, "histogram_ecdf_qq")


def chart_lorenz():
    fig, ax = plt.subplots(figsize=(7, 6))
    for r, s in [("Keras", 1.2), ("KerasNLP", 0.9)]:
        v = np.sort(rng.lognormal(3.4, s, 800)); cum = np.cumsum(v) / v.sum(); x = np.linspace(0, 1, len(v))
        ax.plot(x, cum, color=RC[r], lw=2.5, label=r); ax.fill_between(x, cum, x, color=RC[r], alpha=0.1)
    ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("share of files"); ax.set_ylabel("share of LOC")
    ax.legend(); ax.set_title("Lorenz curve (synthetic file sizes)")
    save(fig, "lorenz_curve")


def chart_hexbin_kde():
    x = np.r_[rng.normal(1, 0.5, 900), rng.normal(2.5, 0.4, 500)]; y = np.r_[rng.normal(1, 0.6, 900), rng.normal(0.5, 0.4, 500)]
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.5))
    hb = ax[0].hexbin(x, y, gridsize=25, cmap="magma_r", mincnt=1); fig.colorbar(hb, ax=ax[0]); ax[0].set_title("Hexbin")
    xs, ys = np.mgrid[x.min():x.max():80j, y.min():y.max():80j]
    k = gaussian_kde(np.vstack([x, y]))(np.vstack([xs.ravel(), ys.ravel()])).reshape(xs.shape)
    cf = ax[1].contourf(xs, ys, k, 15, cmap="viridis"); fig.colorbar(cf, ax=ax[1]); ax[1].set_title("2D KDE (filled contours)")
    ax[2].scatter(x, y, s=5, alpha=0.3, color=RED); ax[2].set_title("Scatter (raw)")
    save(fig, "hexbin_kde_scatter")


def chart_bubble():
    n = 25; x = rng.uniform(1, 50, n); y = rng.uniform(20, 400, n); s = rng.uniform(50, 1200, n)
    fig, ax = plt.subplots(figsize=(10, 6.5))
    sc = ax.scatter(x, y, s=s, c=s, cmap="plasma", alpha=0.55, edgecolor="white")
    fig.colorbar(sc, label="total LOC"); ax.set_xlabel("files"); ax.set_ylabel("avg LOC / file")
    ax.set_title("Bubble chart (synthetic packages)")
    save(fig, "bubble_chart")


def chart_radar_polar_rose():
    s = PK["Keras"].sort_values("loc", ascending=False).head(12)
    th = np.linspace(0, 2 * np.pi, len(s), endpoint=False)
    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))
    ax.bar(th, s["loc"].values, width=2 * np.pi / len(s) * 0.9, color=plt.get_cmap("Reds")(np.linspace(0.9, 0.3, len(s))), edgecolor="white")
    ax.set_xticks(th); ax.set_xticklabels(s["sub"], fontsize=8); ax.set_title("Polar rose: Keras LOC by package")
    save(fig, "polar_rose_keras")


def chart_stream_ridge():
    fig, ax = plt.subplots(figsize=(13, 5.5)); bins = np.arange(1, 16)
    ys = [np.histogram(rng.poisson(lam, 300).clip(1, 15), bins=np.append(bins, 16))[0] for lam in [2, 3, 4, 5, 7]]
    ax.stackplot(bins, *ys, labels=["pkg A", "pkg B", "pkg C", "pkg D", "pkg E"], baseline="wiggle",
                 colors=plt.get_cmap("Set2")(range(5)))
    ax.legend(loc="upper right", ncol=2); ax.set_yticks([]); ax.set_xlabel("function complexity")
    ax.set_title("Streamgraph: complexity distribution by package (synthetic)")
    save(fig, "streamgraph")


def chart_ridgeline():
    fig, ax = plt.subplots(figsize=(9, 7)); xs = np.linspace(0, 6, 300)
    names = ["layers", "ops", "models", "backend", "tokenizers"]
    for i, n in enumerate(names[::-1]):
        d = gaussian_kde(rng.normal(1 + i * 0.6, 0.5 + 0.1 * i, 200))(xs); d = d / d.max() * 0.9
        ax.fill_between(xs, i, i + d, color=plt.get_cmap("Blues")(0.3 + 0.12 * i), alpha=0.85, ec="white")
        ax.text(-0.1, i + 0.1, n, ha="right", fontsize=9)
    ax.set_yticks([]); ax.set_title("Ridgeline plot: distributions per package (synthetic)")
    save(fig, "ridgeline_plot")


def chart_ci_errorbars():
    names = ["layers", "ops", "models", "backend", "tokenizers", "samplers", "metrics", "losses"]
    means = rng.uniform(2, 9, len(names)); sd = rng.uniform(1, 3, len(names)); n = rng.integers(25, 300, len(names))
    ci = 1.96 * sd / np.sqrt(n)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(names, means, xerr=ci, color=RED, ecolor="k", capsize=4); ax.set_xlabel("mean complexity ± 95% CI")
    ax.set_title("Mean complexity with confidence intervals (synthetic)")
    save(fig, "error_bars_ci")


def chart_lollipop_docs():
    d = pd.Series(rng.uniform(20, 95, 14), index=[f"pkg_{i}" for i in range(14)]).sort_values()
    fig, ax = plt.subplots(figsize=(8, 6)); y = np.arange(len(d))
    ax.hlines(y, 0, d.values, color="#999"); ax.scatter(d.values, y, s=90, color=BLUE, zorder=3)
    ax.set_yticks(y); ax.set_yticklabels(d.index); ax.set_xlabel("% documented (synthetic)")
    ax.set_title("Lollipop: docstring coverage")
    save(fig, "lollipop_docstrings")


def chart_small_multiples():
    d = PK["Keras"].sort_values("loc", ascending=False).head(8)
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, (_, row) in zip(axes.ravel(), d.iterrows()):
        ax.bar(["files", "classes", "funcs"], [row["files"], row["classes"], row["funcs"]], color=RED)
        ax.set_title(row["sub"], fontsize=9)
    fig.suptitle("Small multiples: Keras top-8 packages (real data)", fontweight="bold")
    save(fig, "small_multiples")


def chart_hist_weight_init():
    n = 20000; fan_in, fan_out = 256, 128; lim = np.sqrt(6 / (fan_in + fan_out))
    init = {"glorot_uniform": rng.uniform(-lim, lim, n), "he_normal": rng.normal(0, np.sqrt(2 / fan_in), n),
            "lecun_normal": rng.normal(0, np.sqrt(1 / fan_in), n), "random_normal(0.05)": rng.normal(0, 0.05, n)}
    fig, ax = plt.subplots(2, 2, figsize=(11, 7))
    for a, (k, v) in zip(ax.ravel(), init.items()):
        a.hist(v, bins=60, color="#2a9d8f"); a.set_title(f"{k} (std={v.std():.3f})")
    save(fig, "weight_initializers")


def chart_pie_donut_nested():
    fig, ax = plt.subplots(figsize=(8, 8))
    inner = [PK["Keras"]["loc"].sum(), PK["KerasNLP"]["loc"].sum()]
    outer_vals = list(PK["Keras"]["loc"].values) + list(PK["KerasNLP"]["loc"].values)
    outer_cols = list(plt.get_cmap("Reds")(np.linspace(0.9, 0.35, len(PK["Keras"])))) + \
                 list(plt.get_cmap("Blues")(np.linspace(0.9, 0.35, len(PK["KerasNLP"]))))
    ax.pie(inner, radius=0.7, colors=[RED, BLUE], wedgeprops=dict(width=0.3, edgecolor="white"), labels=["Keras", "KerasNLP"], labeldistance=0.35)
    ax.pie(outer_vals, radius=1.0, colors=outer_cols, wedgeprops=dict(width=0.3, edgecolor="white"))
    ax.set_title("Nested donut: inner = repo, outer = packages")
    save(fig, "nested_donut")


def chart_sunburst_like():
    fig, ax = plt.subplots(figsize=(8, 8))
    vals = PK["Keras"].sort_values("loc", ascending=False)["loc"].values
    ax.pie(vals, labels=PK["Keras"].sort_values("loc", ascending=False)["sub"], startangle=90,
           colors=plt.get_cmap("Reds")(np.linspace(0.3, 0.9, len(vals))), wedgeprops=dict(edgecolor="white"))
    ax.set_title("Pie: Keras LOC per package")
    save(fig, "pie_keras_packages")


def chart_grid_scatter_matrix():
    d = PK["Keras"][["files", "loc", "classes", "funcs"]].astype(float).copy()
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for i, a in enumerate(d.columns):
        for j, b in enumerate(d.columns):
            ax = axes[i, j]
            if i == j:
                ax.hist(d[a], bins=8, color=RED)
            else:
                ax.scatter(d[b], d[a], s=10, color=RED, alpha=0.7)
            if i == 3: ax.set_xlabel(b)
            if j == 0: ax.set_ylabel(a)
    fig.suptitle("Scatter-plot matrix: Keras packages", fontweight="bold")
    save(fig, "scatter_matrix")


def chart_heatmap_corr():
    d = PK["Keras"][["files", "loc", "classes", "funcs"]].astype(float)
    m = np.log1p(d).corr().values
    fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(m, cmap="coolwarm", vmin=-1, vmax=1)
    cols = list(d.columns)
    ax.set_xticks(range(4)); ax.set_xticklabels(cols); ax.set_yticks(range(4)); ax.set_yticklabels(cols)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im); ax.set_title("Correlation heatmap (package metrics)"); ax.grid(False)
    save(fig, "correlation_heatmap")


def chart_parallel_coordinates():
    d = PK["Keras"][["files", "loc", "classes", "funcs"]].astype(float)
    z = (np.log1p(d) - np.log1p(d).min()) / (np.log1p(d).max() - np.log1p(d).min())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    for i in range(len(z)):
        ax.plot(d.columns, z.iloc[i], color=RED, alpha=0.5, lw=1.5)
    ax.set_title("Parallel coordinates: Keras packages (log-scaled 0–1)")
    save(fig, "parallel_coordinates")


def chart_dendrogram_pca():
    feats = ["files", "loc", "classes", "funcs"]
    both = pd.concat([PK["Keras"].assign(repo="K"), PK["KerasNLP"].assign(repo="N")], ignore_index=True)
    X = np.log1p(both[feats].astype(float).values)
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    dendrogram(linkage(X, "ward"), labels=(both["repo"] + ":" + both["sub"]).tolist(), orientation="left", ax=ax[0])
    ax[0].set_title("Hierarchical clustering of packages (K: Keras, N: KerasNLP)")
    Z = (X - X.mean(0)) / X.std(0); U, S, Vt = np.linalg.svd(Z, full_matrices=False); PC = Z @ Vt.T
    for rr, c in [("K", RED), ("N", BLUE)]:
        m = both["repo"].values == rr
        ax[1].scatter(PC[m, 0], PC[m, 1], s=60, color=c, label=rr)
    for i, s in enumerate(both["sub"]):
        ax[1].annotate(s, (PC[i, 0], PC[i, 1]), fontsize=7)
    ax[1].set_xlabel(f"PC1 ({S[0]**2/np.sum(S**2)*100:.0f}%)"); ax[1].set_ylabel(f"PC2 ({S[1]**2/np.sum(S**2)*100:.0f}%)")
    ax[1].legend(); ax[1].set_title("PCA map of packages")
    save(fig, "dendrogram_and_pca")


def chart_pca_3d():
    feats = ["files", "loc", "classes", "funcs"]
    both = pd.concat([PK["Keras"].assign(repo="K"), PK["KerasNLP"].assign(repo="N")], ignore_index=True)
    X = np.log1p(both[feats].astype(float).values); Z = (X - X.mean(0)) / X.std(0)
    U, S, Vt = np.linalg.svd(Z, full_matrices=False); PC = Z @ Vt.T
    fig = plt.figure(figsize=(10, 7.5)); ax = fig.add_subplot(projection="3d")
    for rr, c in [("K", RED), ("N", BLUE)]:
        m = both["repo"].values == rr
        ax.scatter(PC[m, 0], PC[m, 1], PC[m, 2], s=50, color=c, label=rr)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.set_zlabel("PC3"); ax.legend(); ax.view_init(20, -60)
    ax.set_title("3D PCA of packages")
    save(fig, "3d_pca_packages")


def chart_gaussian_mixture_3d():
    gx, gy = np.meshgrid(np.linspace(-4, 4, 120), np.linspace(-4, 4, 120))
    gm = lambda cx, cy, s: np.exp(-((gx - cx) ** 2 + (gy - cy) ** 2) / (2 * s ** 2)) / (2 * np.pi * s ** 2)
    dz = 0.4 * gm(-1.5, -1, 0.7) + 0.35 * gm(1.8, 1.2, 0.9) + 0.25 * gm(0, 2.5, 0.6)
    fig = plt.figure(figsize=(11, 7.5)); ax = fig.add_subplot(projection="3d")
    ax.plot_surface(gx, gy, dz, cmap="viridis", alpha=0.9, linewidth=0)
    ax.contourf(gx, gy, dz, 15, zdir="z", offset=-0.05, cmap="viridis")
    ax.set_zlim(-0.05, dz.max()); ax.view_init(30, -60); ax.set_title("Mixture-of-Gaussians density (3D + floor contours)")
    save(fig, "3d_gaussian_mixture")


def chart_3d_surface_pos_encoding():
    P = sinpos(); Y, X = np.meshgrid(np.arange(64), np.arange(64))
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, P, cmap="coolwarm", linewidth=0, antialiased=True)
    ax.set_xlabel("dimension"); ax.set_ylabel("position"); ax.set_zlabel("value")
    ax.view_init(30, -55); ax.set_title("3D positional-encoding surface")
    save(fig, "3d_positional_surface")


def chart_3d_softmax_surface():
    a, b = np.meshgrid(np.linspace(-4, 4, 80), np.linspace(-4, 4, 80))
    pr = np.exp(a) / (np.exp(a) + np.exp(b) + 1.0)
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    ax.plot_surface(a, b, pr, cmap="plasma", linewidth=0)
    ax.set_xlabel("logit A"); ax.set_ylabel("logit B"); ax.set_zlabel("P(class A)")
    ax.view_init(28, -50); ax.set_title("P(A) = e^a / (e^a + e^b + e^0)")
    save(fig, "3d_softmax_surface")


def chart_3d_activation_ribbons():
    x = np.linspace(-5, 5, 300); sig = lambda z: 1 / (1 + np.exp(-z))
    acts = {"relu": np.maximum(0, x), "gelu": 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi) * (x + 0.044715 * x ** 3))),
            "swish": x * sig(x), "sigmoid": sig(x), "tanh": np.tanh(x)}
    fig = plt.figure(figsize=(11, 7)); ax = fig.add_subplot(projection="3d")
    for i, (n, v) in enumerate(acts.items()):
        ax.plot(x, np.full_like(x, i), v, lw=2.5, label=n)
        ax.add_collection3d(Poly3DCollection([list(zip(x, np.full_like(x, i), v)) + [(5, i, 0), (-5, i, 0)]],
                                             alpha=0.12, color=f"C{i}"))
    ax.set_xlabel("input"); ax.set_ylabel("function #"); ax.set_zlabel("output")
    ax.set_yticks(range(len(acts))); ax.set_yticklabels(list(acts)); ax.view_init(25, -65)
    ax.set_title("Activation functions as 3D ribbons"); ax.legend()
    save(fig, "3d_activation_ribbons")


def chart_3d_complexity_ribbons():
    fig = plt.figure(figsize=(12, 7.5)); ax = fig.add_subplot(projection="3d"); bn = np.arange(1, 21)
    for i in range(7):
        h = rng.poisson(6 - i * 0.5, 2000).clip(1, 20)
        hh = np.histogram(h, bins=np.append(bn, 21))[0]; hh = hh / hh.sum() * 100
        ver = [(bn[0], i, 0)] + list(zip(bn, np.full(len(bn), i), hh)) + [(bn[-1], i, 0)]
        ax.add_collection3d(Poly3DCollection([ver], facecolor=plt.get_cmap("Spectral")(i / 7), alpha=0.75, edgecolor="k", lw=0.5))
    ax.set_xlim(1, 20); ax.set_ylim(0, 7); ax.set_zlim(0, 35); ax.view_init(30, -60)
    ax.set_title("3D ribbons: complexity distribution per package (synthetic)")
    save(fig, "3d_complexity_ribbons")


def chart_3d_dependency_bars():
    M = rng.integers(0, 40, (10, 10)).astype(float)
    xx, yy = np.meshgrid(range(10), range(10), indexing="ij"); z = np.log1p(M).ravel()
    fig = plt.figure(figsize=(11, 8)); ax = fig.add_subplot(projection="3d")
    ax.bar3d(xx.ravel(), yy.ravel(), 0, 0.8, 0.8, z, color=plt.get_cmap("magma_r")(z / z.max()), shade=True)
    ax.set_title("3D dependency bars (synthetic 10×10 matrix)"); ax.view_init(30, -55)
    save(fig, "3d_dependency_bars")


def chart_3d_voxels_tensor():
    vx = np.ones((4, 6, 8), dtype=bool); fc = np.empty(vx.shape + (4,))
    for bi in range(4):
        fc[bi] = plt.get_cmap("Set2")(bi / 4)
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    ax.voxels(vx, facecolors=fc, edgecolor="k", alpha=0.85)
    ax.set_xlabel("batch (4)"); ax.set_ylabel("sequence (6)"); ax.set_zlabel("features (8)")
    ax.set_title("Tensor voxels: shape (batch=4, seq=6, features=8)"); ax.view_init(24, -55)
    save(fig, "3d_tensor_voxels")


def chart_3d_wireframe_mlp():
    r = np.random.default_rng(5); W1 = r.normal(size=(2, 16)); b1 = r.normal(size=16); W2 = r.normal(size=(16, 1))
    g1, g2 = np.meshgrid(np.linspace(-3, 3, 40), np.linspace(-3, 3, 40))
    inp = np.stack([g1.ravel(), g2.ravel()], 1); out = (np.maximum(0, inp @ W1 + b1) @ W2).reshape(g1.shape)
    fig = plt.figure(figsize=(13, 6))
    a1 = fig.add_subplot(1, 2, 1, projection="3d"); a1.plot_wireframe(g1, g2, out, color=BLUE, lw=0.5)
    a1.set_title("Wireframe: random ReLU MLP f(x1, x2)")
    a2 = fig.add_subplot(1, 2, 2, projection="3d"); a2.contour3D(g1, g2, out, 40, cmap="viridis")
    a2.set_title("3D contour lines of the same MLP")
    save(fig, "3d_mlp_wireframe_contour")


def chart_3d_helix_trajectory():
    t = np.linspace(0, 6 * np.pi, 300)
    fig = plt.figure(figsize=(11, 7)); ax = fig.add_subplot(projection="3d")
    ax.plot(np.cos(t), np.sin(t), t / 6, color="#6a4c93", lw=2)
    ax.scatter(np.cos(t[::10]), np.sin(t[::10]), t[::10] / 6, c=np.arange(30), cmap="plasma", s=50)
    for i in range(0, 300, 10):
        ax.plot([np.cos(t[i])] * 2, [np.sin(t[i])] * 2, [0, t[i] / 6], color="#bbb", lw=0.7)
    ax.view_init(22, -60); ax.set_title("Token trajectory in a 3D embedding space (illustrative)")
    save(fig, "3d_token_trajectory")


def chart_3d_attention_surface():
    r = np.random.default_rng(11); Ln = 40
    q = r.normal(size=(Ln, 16)); k = r.normal(size=(Ln, 16)); ii, jj = np.meshgrid(np.arange(Ln), np.arange(Ln), indexing="ij")
    sc = q @ k.T / 4 - np.abs(ii - jj) / 4
    pr1 = np.exp(sc - sc.max(1, keepdims=True)); pr1 /= pr1.sum(1, keepdims=True)
    msk = np.where(jj <= ii, sc, -1e9); pr2 = np.exp(msk - msk.max(1, keepdims=True)); pr2 /= pr2.sum(1, keepdims=True)
    fig = plt.figure(figsize=(15, 6.5))
    for k_, (pm, t) in enumerate([(pr1, "Bidirectional"), (pr2, "Causal")]):
        ax = fig.add_subplot(1, 2, k_ + 1, projection="3d")
        ax.plot_surface(ii, jj, pm, cmap="magma", linewidth=0); ax.set_title(f"3D attention surface: {t}")
        ax.set_xlabel("query"); ax.set_ylabel("key"); ax.set_zlabel("weight"); ax.view_init(40, -60)
    save(fig, "3d_attention_surfaces")


def chart_3d_quiver_surface():
    x, y = np.meshgrid(np.linspace(-2, 2, 30), np.linspace(-2, 2, 30))
    z = np.sin(3 * x) * np.cos(3 * y) * 0.5
    dzdx, dzdy = np.gradient(z)
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    ax.plot_surface(x, y, z, cmap="coolwarm", alpha=0.6, linewidth=0)
    ax.quiver(x[::3, ::3], y[::3, ::3], z[::3, ::3], -dzdx[::3, ::3], -dzdy[::3, ::3], np.zeros_like(z[::3, ::3]),
              length=0.2, color="k")
    ax.set_title("3D surface with gradient arrows"); ax.view_init(35, -60)
    save(fig, "3d_gradient_arrows")


def chart_3d_bar_metrics_grouped():
    fig = plt.figure(figsize=(11, 7)); ax = fig.add_subplot(projection="3d")
    for k, r in enumerate(RC):
        d = PK[r].head(8)
        ax.bar3d(np.arange(len(d)), np.full(len(d), k), 0, 0.5, 0.5, np.log1p(d["loc"].values), color=RC[r], alpha=0.85)
    ax.set_xticks(np.arange(8)); ax.set_xticklabels([f"{i+1}" for i in range(8)]); ax.set_yticks([0.25, 1.25])
    ax.set_yticklabels(["Keras", "KerasNLP"]); ax.set_zlabel("log(1+LOC)"); ax.view_init(30, -55)
    ax.set_title("3D bars: top-8 packages LOC per repo")
    save(fig, "3d_bars_loc_per_repo")


def chart_3d_optimizer_path_surface():
    f = lambda a, b: 0.5 * a ** 2 + 1.5 * b ** 2 + 0.6 * np.sin(3 * a) * np.sin(3 * b)
    g = lambda a, b: np.array([a + 1.8 * np.cos(3 * a) * np.sin(3 * b), 3 * b + 1.8 * np.sin(3 * a) * np.cos(3 * b)])
    w = np.array([2.2, 1.6]); path = [w.copy()]
    for _ in range(60):
        w = w - 0.08 * g(*w); path.append(w.copy())
    path = np.array(path)
    A, B = np.meshgrid(np.linspace(-2.5, 2.5, 120), np.linspace(-2, 2, 120)); Z = f(A, B)
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    ax.plot_surface(A, B, Z, cmap="terrain", alpha=0.85, linewidth=0)
    ax.plot(path[:, 0], path[:, 1], f(path[:, 0], path[:, 1]), "r-o", ms=3, lw=2, label="gradient descent")
    ax.legend(); ax.view_init(35, -60); ax.set_title("3D loss landscape + gradient descent path")
    save(fig, "3d_loss_landscape_descent")


def chart_3d_language_speed_wall():
    fig = plt.figure(figsize=(10, 7.5)); ax = fig.add_subplot(projection="3d")
    for l in PL:
        ax.bar3d(PL.index(l), 0, 0, 0.5, 0.5, poly.loc[l, "wall time s"], color=PCOL[l], alpha=0.85)
    ax.set_xticks(range(len(PL))); ax.set_xticklabels(PL, fontsize=8); ax.set_zlabel("wall s")
    ax.set_yticks([]); ax.view_init(25, -60); ax.set_title("3D bars: total wall time per language")
    save(fig, "3d_wall_time_bars")


# ================================================================ GRAPH / FLOW
def chart_dependency_graph_circular():
    names = [f"mod_{i}" for i in range(14)]; n = len(names)
    pos = {nm: (np.cos(2 * np.pi * i / n), np.sin(2 * np.pi * i / n)) for i, nm in enumerate(names)}
    fig, ax = plt.subplots(figsize=(9, 9)); r = np.random.default_rng(2)
    for _ in range(35):
        a, b = r.choice(names, 2, replace=False)
        ax.annotate("", xy=pos[b], xytext=pos[a],
                    arrowprops=dict(arrowstyle="-|>", color="#888", lw=0.8, connectionstyle="arc3,rad=0.2"))
    indeg = {nm: r.integers(1, 10) for nm in names}
    for nm in names:
        ax.scatter(*pos[nm], s=150 + indeg[nm] * 60, c=indeg[nm], cmap="viridis", vmin=1, vmax=10, zorder=3, edgecolor="k")
        ax.text(pos[nm][0] * 1.15, pos[nm][1] * 1.15, nm, ha="center", fontsize=8)
    ax.set_aspect("equal"); ax.axis("off"); ax.set_title("Dependency graph (synthetic layout, node colour = in-degree)")
    save(fig, "dependency_graph_circular")


def chart_architecture_block_diagram():
    fig, ax = plt.subplots(figsize=(6.5, 10)); ax.set_xlim(0, 7); ax.set_ylim(0, 13); ax.axis("off")
    blocks = [("Input tokens", 11.5, "#eeeeee"), ("Token + position embedding", 10, "#cfe8ff"),
              ("Multi-head self-attention", 8.4, "#ffd6d6"), ("Add & LayerNorm", 7.1, "#eeeeee"),
              ("Feed-forward (Dense → GELU → Dense)", 5.6, "#ffe8a3"), ("Add & LayerNorm", 4.3, "#eeeeee"),
              ("Pooling / task head", 2.6, "#d8f3dc"), ("Output", 1.1, "#eeeeee")]
    for t, y, c in blocks:
        ax.add_patch(plt.Rectangle((1, y - 0.4), 5, 0.9, fc=c, ec="#333"))
        ax.text(3.5, y + 0.05, t, ha="center", va="center", fontsize=9)
    for i in range(len(blocks) - 1):
        ax.annotate("", xy=(3.5, blocks[i + 1][1] + 0.5), xytext=(3.5, blocks[i][1] - 0.4),
                    arrowprops=dict(arrowstyle="-|>", lw=1.4))
    ax.set_title("Transformer encoder block diagram")
    save(fig, "transformer_architecture_diagram")


def chart_pipeline_flow():
    fig, ax = plt.subplots(figsize=(14, 3)); ax.set_xlim(0, 14); ax.set_ylim(0, 3); ax.axis("off")
    steps = ["Raw text", "Tokenizer\n(WordPiece/BPE)", "Token ids", "Embedding\n+ position", "Encoder/Decoder\nblocks", "Task head", "Logits / text"]
    for i, t in enumerate(steps):
        ax.add_patch(plt.Rectangle((0.2 + i * 1.95, 0.9), 1.6, 1.2, fc="#cfe8ff", ec="#333"))
        ax.text(1.0 + i * 1.95, 1.5, t, ha="center", va="center", fontsize=8)
        if i:
            ax.annotate("", xy=(0.2 + i * 1.95, 1.5), xytext=(0.2 + i * 1.95 - 0.35, 1.5),
                        arrowprops=dict(arrowstyle="-|>", lw=1.4))
    ax.set_title("Typical NLP workflow (flow chart)")
    save(fig, "nlp_pipeline_flow")


def chart_ecosystem_layers():
    fig, ax = plt.subplots(figsize=(12, 7)); ax.set_xlim(0, 12); ax.set_ylim(0, 8); ax.axis("off")
    ax.add_patch(plt.Rectangle((3.5, 7), 5, 0.8, fc="#eeeeee", ec="#333")); ax.text(6, 7.4, "Your model / training script", ha="center", va="center")
    for i, n in enumerate(["tokenizers", "layers", "models", "samplers", "metrics"]):
        ax.add_patch(plt.Rectangle((0.3 + i * 2.3, 5), 2.1, 0.9, fc="#cfe8ff", ec="#333")); ax.text(1.35 + i * 2.3, 5.45, "keras_nlp." + n, ha="center", fontsize=8)
    ax.add_patch(plt.Rectangle((0.3, 4.1), 11.4, 0.5, fc="#e9c8ff", ec="#333")); ax.text(6, 4.35, "keras_nlp.backend (thin bridge)", ha="center")
    for i, n in enumerate(["layers", "ops", "models", "optimizers", "losses", "saving"]):
        ax.add_patch(plt.Rectangle((0.3 + i * 1.9, 2.4), 1.75, 0.9, fc="#ffd6d6", ec="#333")); ax.text(1.17 + i * 1.9, 2.85, "keras." + n, ha="center", fontsize=8)
    ax.add_patch(plt.Rectangle((0.3, 0.3), 11.4, 1.2, fc="#d8f3dc", ec="#333")); ax.text(6, 0.9, "Backend: TensorFlow / JAX / PyTorch", ha="center")
    ax.set_title("Ecosystem layer diagram (KerasNLP → backend → Keras)")
    save(fig, "ecosystem_layer_diagram")


def chart_sequence_diagram():
    actors = ["Your code", "KerasNLP", "Keras", "Backend"]; fig, ax = plt.subplots(figsize=(10, 6))
    xs = np.arange(len(actors)) * 3
    for x, a in zip(xs, actors):
        ax.add_patch(plt.Rectangle((x - 0.8, 5.6), 1.6, 0.6, fc="#eee", ec="k")); ax.text(x, 5.9, a, ha="center", va="center")
        ax.plot([x, x], [0, 5.6], "k:", lw=1)
    msgs = [(0, 1, 5, "tokenize(text)"), (1, 2, 4, "layer(x)"), (2, 3, 3, "ops.matmul"), (3, 2, 2, "tensor"), (2, 1, 1.4, "output"), (1, 0, 0.6, "ids / logits")]
    for a, b, y, t in msgs:
        ax.annotate("", xy=(xs[b], y), xytext=(xs[a], y), arrowprops=dict(arrowstyle="-|>", lw=1.2))
        ax.text((xs[a] + xs[b]) / 2, y + 0.12, t, ha="center", fontsize=8)
    ax.set_xlim(-1.5, xs[-1] + 1.5); ax.set_ylim(0, 6.4); ax.axis("off"); ax.set_title("Sequence diagram: a forward pass")
    save(fig, "sequence_diagram_forward_pass")


def chart_state_machine():
    fig, ax = plt.subplots(figsize=(10, 4)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    st = [("Draft", 0.5, 2), ("Submitted", 3, 2), ("Approved", 5.5, 2.9), ("Rejected", 5.5, 1.1), ("Published", 8.2, 2.9)]
    pos = {}
    for n, x, y in st:
        ax.add_patch(plt.Rectangle((x, y - 0.35), 1.7, 0.7, fc="#cfe8ff", ec="k", ls="-"))
        ax.text(x + 0.85, y, n, ha="center", va="center"); pos[n] = (x + 0.85, y)
    for a, b, t in [("Draft", "Submitted", "submit"), ("Submitted", "Approved", "approve"), ("Submitted", "Rejected", "reject"), ("Approved", "Published", "publish")]:
        ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(arrowstyle="-|>", lw=1.3))
        ax.text((pos[a][0] + pos[b][0]) / 2, (pos[a][1] + pos[b][1]) / 2 + 0.15, t, fontsize=8)
    ax.set_title("State diagram (flow graph)")
    save(fig, "state_machine_diagram")


def chart_mindmap_like_tree():
    fig, ax = plt.subplots(figsize=(10, 6)); ax.axis("off")
    root = (0.5, 0.5); kids = [(0.2, 0.85, "Keras"), (0.2, 0.15, "KerasNLP"), (0.8, 0.85, "Layers"), (0.8, 0.15, "Models")]
    ax.text(*root, "Project", ha="center", va="center", bbox=dict(fc="#ffe8a3", ec="k", boxstyle="round"), transform=ax.transAxes)
    for x, y, t in kids:
        ax.plot([root[0], x], [root[1], y], "k-", transform=ax.transAxes, lw=1)
        ax.text(x, y, t, ha="center", va="center", bbox=dict(fc="#cfe8ff", ec="k", boxstyle="round"), transform=ax.transAxes)
    ax.set_title("Tree / mind-map layout")
    save(fig, "mindmap_tree")


def chart_arc_diagram():
    names = [f"pkg_{i}" for i in range(12)]; pos = {n: i for i, n in enumerate(names)}
    r = np.random.default_rng(4); fig, ax = plt.subplots(figsize=(13, 5))
    for _ in range(25):
        a, b = sorted(r.choice(12, 2, replace=False)); c, rad = (a + b) / 2, (b - a) / 2; th = np.linspace(0, np.pi, 60)
        ax.plot(c + rad * np.cos(th), rad * np.sin(th), color=RED, alpha=0.4, lw=1 + rad / 4)
    ax.scatter(range(12), np.zeros(12), s=60, color="k", zorder=3)
    for i, n in enumerate(names):
        ax.text(i, -0.4, n, rotation=60, ha="right", fontsize=7)
    ax.set_xlim(-1, 12); ax.set_ylim(-1, 6); ax.axis("off"); ax.set_title("Arc diagram: package imports (synthetic)")
    save(fig, "arc_diagram")


def chart_flow_repo_to_language():
    fig, ax = plt.subplots(figsize=(11, 8)); langs = list(LANGS[:8])
    yl = {l: i for i, l in enumerate(langs)}
    for xr, (r, y0) in enumerate([("Keras", 6), ("KerasNLP", 2)]):
        ax.scatter([0], [y0], s=2200, color=RC[r], zorder=3); ax.text(0, y0, r, color="white", ha="center", va="center", fontweight="bold", fontsize=8, zorder=4)
    for i, l in enumerate(langs):
        for r, y0 in [("Keras", 6), ("KerasNLP", 2)]:
            w = LF[r][i] if i < len(LF[r]) else 0
            if w > 0:
                ax.plot([0, 1], [y0, yl[l]], color=RC[r], lw=0.4 + np.log1p(w) * 0.9, alpha=0.45)
        ax.text(1.05, yl[l], l, va="center", fontsize=8)
    ax.axis("off"); ax.set_title("Repo → language flow diagram (file counts)")
    save(fig, "repo_language_flow")


def chart_venn_like():
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(7, 6)); ax.set_aspect("equal"); ax.axis("off")
    ax.add_patch(Circle((0, 0), 1, fc=RED, alpha=0.3)); ax.add_patch(Circle((1.1, 0), 1, fc=BLUE, alpha=0.3))
    ax.text(-0.45, 0, "Keras\nonly", ha="center"); ax.text(1.55, 0, "KerasNLP\nonly", ha="center"); ax.text(0.55, 0, "shared", ha="center")
    ax.set_xlim(-1.5, 2.6); ax.set_ylim(-1.5, 1.5)
    ax.set_title("Venn diagram: package-name overlap")
    save(fig, "venn_diagram")


def chart_cycle_diagram():
    steps = ["Plan", "Code", "Test", "Review", "Release"]; n = len(steps)
    fig, ax = plt.subplots(figsize=(7, 7)); ax.set_aspect("equal"); ax.axis("off")
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for i, s in enumerate(steps):
        x, y = np.cos(th[i]), np.sin(th[i])
        ax.text(x * 1.1, y * 1.1, s, ha="center", va="center", bbox=dict(fc="#ffe8a3", ec="k", boxstyle="circle,pad=0.5"))
        nx_, ny = np.cos(th[(i + 1) % n]), np.sin(th[(i + 1) % n])
        ax.annotate("", xy=(nx_ * 0.92, ny * 0.92), xytext=(x * 0.92, y * 0.92), arrowprops=dict(arrowstyle="-|>", lw=1.5, connectionstyle="arc3,rad=0.25"))
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5); ax.set_title("Cycle diagram (iteration loop)")
    save(fig, "cycle_diagram")


def chart_quadrant():
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in RC:
        d = PK[r]
        ax.scatter(np.log10(d["files"]), np.log10(d["loc"]), s=70, color=RC[r], alpha=0.7, label=r)
    ax.axvline(np.log10(np.median(PK["Keras"]["files"])), ls="--", color="grey"); ax.axhline(np.log10(np.median(PK["Keras"]["loc"])), ls="--", color="grey")
    ax.set_xlabel("log10 files"); ax.set_ylabel("log10 LOC"); ax.legend(); ax.set_title("Quadrant chart (median lines from Keras)")
    save(fig, "quadrant_chart")


def chart_gauge():
    fig, ax = plt.subplots(figsize=(6, 4), subplot_kw=dict(aspect="equal")); ax.axis("off")
    th = np.linspace(np.pi, 0, 100); v = 0.72
    for a, b, c in [(0, 0.33, "#e63946"), (0.33, 0.66, "#f4a261"), (0.66, 1, "#2a9d8f")]:
        t = np.linspace(np.pi * (1 - b), np.pi * (1 - a), 30)
        ax.fill(np.r_[np.cos(t), 0.6 * np.cos(t[::-1])], np.r_[np.sin(t), 0.6 * np.sin(t[::-1])], color=c)
    ang = np.pi * (1 - v); ax.plot([0, 0.8 * np.cos(ang)], [0, 0.8 * np.sin(ang)], "k", lw=3)
    ax.text(0, -0.25, f"{v*100:.0f}% documented", ha="center", fontsize=12, fontweight="bold")
    ax.set_xlim(-1.1, 1.1); ax.set_ylim(-0.4, 1.1); ax.set_title("Gauge chart (illustrative KPI)")
    save(fig, "gauge_chart")


# ================================================================ main
CHARTS = [
    chart_tables, chart_repo_overview, chart_language_files_grouped, chart_language_loc_stacked,
    chart_language_heatmap, chart_package_loc_barh, chart_package_stacked, chart_package_files_vs_classes_bubble,
    chart_treemap_languages, chart_treemap_packages, chart_third_party, chart_third_party_network,
    chart_quality_grouped, chart_radar_repo, chart_pareto, chart_waterfall, chart_funnel,
    chart_dumbbell_files, chart_slope, chart_bump, chart_sankey, chart_marimekko, chart_waffle,
    chart_polyglot_matmul, chart_polyglot_bubble, chart_polyglot_wall_and_size, chart_polyglot_radar,
    chart_polyglot_overlay_accuracy,
    chart_3d_polyglot_scatter, chart_3d_polyglot_bars, chart_3d_language_bars, chart_3d_package_scatter,
    chart_3d_package_bars, chart_3d_repo_histogram,
    chart_activations, chart_lr_schedules, chart_loss_functions, chart_attention_maps,
    chart_positional_encoding, chart_softmax_temperature, chart_training_curves, chart_decision_boundary,
    chart_gradient_field, chart_optimizers_himmelblau, chart_violin_box_strip, chart_histogram_ecdf_qq,
    chart_lorenz, chart_hexbin_kde, chart_bubble, chart_radar_polar_rose, chart_stream_ridge, chart_ridgeline,
    chart_ci_errorbars, chart_lollipop_docs, chart_small_multiples, chart_hist_weight_init,
    chart_pie_donut_nested, chart_sunburst_like, chart_grid_scatter_matrix, chart_heatmap_corr,
    chart_parallel_coordinates, chart_dendrogram_pca, chart_pca_3d, chart_gaussian_mixture_3d,
    chart_3d_surface_pos_encoding, chart_3d_softmax_surface, chart_3d_activation_ribbons,
    chart_3d_complexity_ribbons, chart_3d_dependency_bars, chart_3d_voxels_tensor, chart_3d_wireframe_mlp,
    chart_3d_helix_trajectory, chart_3d_attention_surface, chart_3d_quiver_surface,
    chart_3d_bar_metrics_grouped, chart_3d_optimizer_path_surface, chart_3d_language_speed_wall,
    chart_dependency_graph_circular, chart_architecture_block_diagram, chart_pipeline_flow,
    chart_ecosystem_layers, chart_sequence_diagram, chart_state_machine, chart_mindmap_like_tree,
    chart_arc_diagram, chart_flow_repo_to_language, chart_venn_like, chart_cycle_diagram,
    chart_quadrant, chart_gauge,
]

if __name__ == "__main__":
    for fn in CHARTS:
        fn()
    print(f"\nDone: {COUNT} charts written to {HERE}")
