"""Comparison tables and extra chart types as PNG files (flat folder).

  python generate_comparisons.py  ->  table_NN_<name>.png and chart_x_NN_<name>.png
Uses the real measured CSVs where possible; everything else is labelled illustrative.
"""
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parent
RED, BLUE, GREEN = "#d00000", "#1d70b8", "#2a9d8f"
N = 0


def save(fig, name, prefix="table"):
    global N
    N += 1
    fig.savefig(HERE / f"{prefix}_{N:02d}_{name}.png", bbox_inches="tight", facecolor="white", dpi=110)
    plt.close(fig); print("saved", N, name)


def table(df, title, name, colw=None):
    h = 0.6 + 0.45 * (len(df) + 1)
    w = min(16, 2.5 + 1.9 * (df.shape[1] + 1))
    fig, ax = plt.subplots(figsize=(w, h)); ax.axis("off")
    cells = [[str(v) for v in row] for row in df.values]
    tb = ax.table(cellText=cells, rowLabels=[str(i) for i in df.index], colLabels=[str(c) for c in df.columns],
                  loc="center", cellLoc="center", colWidths=colw)
    tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.4)
    for (r, c), cell in tb.get_celld().items():
        if r == 0: cell.set_facecolor("#fff3c4")
    ax.set_title(title, fontweight="bold")
    save(fig, name)


# ---------------- comparison tables (real data where available)
repo = pd.read_csv(HERE / "repo_comparison.csv", index_col=0)
poly = pd.read_csv(HERE / "polyglot_comparison.csv", index_col=0)
lang = pd.read_csv(HERE / "language_comparison.csv")

table(repo.round(2), "Keras vs KerasNLP (measured)", "repo_summary")
table(poly[["matmul ms", "speed-up vs Python", "wall time s", "source lines"]].round(2),
      "Language benchmark (measured; Python / Java / C++ / JS / C / Perl)", "polyglot_measured")
table(lang.head(8), "Top languages in both repos (measured)", "languages_top8")

status = pd.DataFrame({
    "Language": ["Python", "Java", "C++", "JavaScript", "C", "Perl", "Rust", "Go", "Kotlin", "Ruby", "TypeScript", "Swift", "Scala", "Haskell", "Elixir", "Dart"],
    "Source": ["yes"] * 16,
    "Measured": ["yes"] * 6 + ["no"] * 10,
})
table(status, "Language support status", "language_status")

frameworks = pd.DataFrame({
    "Feature": ["Backends", "Eager mode", "Graph mode", "Autodiff", "GPU", "Deployment", "Ecosystem size"],
    "Keras 3": ["JAX / TF / PyTorch", "yes", "jit / compile", "backend-neutral", "via backend", "SavedModel / .keras", "large"],
    "PyTorch": ["PyTorch", "yes (default)", "torch.compile", "autograd", "CUDA", "TorchScript / ONNX", "very large"],
    "TensorFlow": ["TensorFlow", "yes (2.x)", "tf.function", "GradientTape", "CUDA", "SavedModel / TF Serving", "very large"],
})
table(frameworks, "Deep-learning frameworks: feature comparison (general knowledge, may change)", "framework_comparison")

ml_models = pd.DataFrame({
    "Model": ["Logistic regression", "Decision tree", "Random forest", "Gradient boosting", "SVM", "k-NN", "Neural network"],
    "Interpretable": ["high", "high", "medium", "low", "low", "medium", "low"],
    "Needs scaling": ["yes", "no", "no", "no", "yes", "yes", "yes"],
    "Training cost": ["low", "low", "medium", "medium", "high", "low (predict high)", "high"],
    "Good for": ["baseline", "rules", "tabular", "tabular, top score", "small clean data", "similarity", "images, text"],
})
table(ml_models, "Classic ML models compared (general guidance)", "ml_model_comparison")

metrics = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1", "ROC AUC", "MSE", "MAE", "R²"],
    "Task": ["classification", "classification", "classification", "classification", "ranking / classification", "regression", "regression", "regression"],
    "Use when": ["classes balanced", "false positives cost", "false negatives cost", "precision and recall both matter", "threshold-free comparison", "large errors matter more", "robust to outliers", "explained variance"],
})
table(metrics, "Evaluation metrics: when to use which", "metrics_guide")

pandas_vs_sql = pd.DataFrame({
    "Task": ["filter rows", "select columns", "group and sum", "join two tables", "sort", "top N", "distinct"],
    "pandas": ["df[df.x > 1]", "df[['a','b']]", "df.groupby('k').sum()", "a.merge(b, on='k')", "df.sort_values('x')", "df.nlargest(5, 'x')", "df.drop_duplicates()"],
    "SQL": ["WHERE x > 1", "SELECT a, b", "GROUP BY k", "JOIN b ON k", "ORDER BY x", "LIMIT 5 (ORDER BY)", "SELECT DISTINCT"],
})
table(pandas_vs_sql, "pandas vs SQL: the same operations", "pandas_vs_sql")

chart_types = pd.DataFrame({
    "Question": ["compare categories", "trend over time", "part of whole", "distribution", "relationship of 2 values", "3 variables", "flow between stages", "ranking"],
    "Best chart": ["bar", "line", "stacked bar / donut (few parts)", "histogram / box / violin", "scatter", "bubble", "sankey", "horizontal bar"],
    "Avoid": ["pie with many slices", "pie for trends", "3D pie", "bar for raw values", "line for categories", "3D bars", "pie", "vertical bar with long labels"],
})
table(chart_types, "Chart type chooser (comparison table)", "chart_chooser")

# ---------------- extra chart types (chart_x_*)
def chart(name, fn):
    fig = fn(); save(fig, name, prefix="chart_x")


def c_stacked_area():
    r = np.random.default_rng(1); t = np.arange(12); a, b, c = (r.random(12) + 1 for _ in range(3))
    fig, ax = plt.subplots(figsize=(9, 5)); ax.stackplot(t, a, b, c, labels=["A", "B", "C"], alpha=0.85)
    ax.legend(loc="upper left"); ax.set_title("Stacked area (synthetic)", fontweight="bold"); return fig


def c_bullet():
    fig, ax = plt.subplots(figsize=(8, 3))
    for i, (v, t, lo) in enumerate([(72, 80, 50), (55, 60, 40), (90, 85, 60)]):
        ax.barh(i, 100, color="#eee", height=0.7); ax.barh(i, lo, color="#bbb", height=0.7); ax.barh(i, v, color=BLUE, height=0.3)
        ax.plot([t, t], [i - 0.35, i + 0.35], color=RED, lw=3)
    ax.set_yticks(range(3)); ax.set_yticklabels(["KPI A", "KPI B", "KPI C"]); ax.set_xlim(0, 100)
    ax.set_title("Bullet chart (value vs target vs ranges)", fontweight="bold"); return fig


def c_candlestick():
    r = np.random.default_rng(2); n = 25; o = 100 + np.cumsum(r.normal(0, 1, n)); c = o + r.normal(0, 1, n)
    fig, ax = plt.subplots(figsize=(9, 5))
    for i in range(n):
        col = GREEN if c[i] >= o[i] else RED
        ax.plot([i, i], [min(o[i], c[i]) - 0.5, max(o[i], c[i]) + 0.5], color=col, lw=1)
        ax.add_patch(Rectangle((i - 0.3, min(o[i], c[i])), 0.6, abs(c[i] - o[i]) + 0.01, color=col))
    ax.set_title("Candlestick (synthetic price series)", fontweight="bold"); return fig


def c_stem():
    fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(20); y = np.sin(x / 2) * np.exp(-x / 15)
    ax.stem(x, y, linefmt=BLUE, markerfmt="o", basefmt="k-"); ax.set_title("Stem plot (decaying signal)", fontweight="bold"); return fig


def c_step():
    fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(12); y = np.array([3, 3, 5, 5, 4, 6, 6, 7, 5, 5, 8, 8])
    ax.step(x, y, where="post", color=RED, lw=2); ax.set_title("Step plot (value holds until next change)", fontweight="bold"); return fig


def c_exploded_pie():
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie([45, 25, 20, 10], labels=["Python", "Java", "C++", "Other"], explode=(0.08, 0, 0, 0), autopct="%1.0f%%", startangle=90)
    ax.set_title("Exploded pie (use only with few slices)", fontweight="bold"); return fig


def c_polar_bar():
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    th = np.linspace(0, 2 * np.pi, 8, endpoint=False); v = [3, 5, 4, 6, 7, 5, 4, 3]
    ax.bar(th, v, width=0.6, color=plt.get_cmap("viridis")(np.linspace(0, 1, 8))); ax.set_title("Polar bar (wind-rose style)", fontweight="bold"); return fig


def c_error_band():
    x = np.linspace(0, 10, 50); m = np.sin(x); s = 0.2 + 0.1 * x / 10
    fig, ax = plt.subplots(figsize=(9, 4.5)); ax.plot(x, m, color=BLUE); ax.fill_between(x, m - s, m + s, color=BLUE, alpha=0.2)
    ax.set_title("Line with confidence band", fontweight="bold"); return fig


def c_hist2d():
    r = np.random.default_rng(3); x = r.normal(0, 1, 5000); y = x * 0.6 + r.normal(0, 0.8, 5000)
    fig, ax = plt.subplots(figsize=(7, 6)); h = ax.hist2d(x, y, bins=40, cmap="magma"); fig.colorbar(h[3], ax=ax)
    ax.set_title("2D histogram (counts per cell)", fontweight="bold"); return fig


def c_ecdf_multi():
    r = np.random.default_rng(4); fig, ax = plt.subplots(figsize=(8, 5))
    for k, (lab, c) in enumerate([("model A", RED), ("model B", BLUE)]):
        v = np.sort(r.normal(k * 0.4, 1, 400)); ax.plot(v, np.arange(1, 401) / 400, color=c, lw=2, label=lab)
    ax.legend(); ax.set_title("ECDF comparison of two models (synthetic)", fontweight="bold"); return fig


def c_3d_surface_comparison():
    fig = plt.figure(figsize=(9, 6)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(-2, 2, 50), np.linspace(-2, 2, 50))
    ax.plot_surface(x, y, np.exp(-(x ** 2 + y ** 2)), cmap="Blues", alpha=0.7, linewidth=0)
    ax.plot_surface(x, y, 0.6 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2)), cmap="Reds", alpha=0.7, linewidth=0)
    ax.set_title("3D surface comparison (two models, synthetic)", fontweight="bold"); ax.view_init(30, -60); return fig


def c_3d_bubble():
    r = np.random.default_rng(5); fig = plt.figure(figsize=(9, 6)); ax = fig.add_subplot(projection="3d")
    ax.scatter(r.uniform(0, 10, 25), r.uniform(0, 10, 25), r.uniform(0, 10, 25), s=r.uniform(40, 400, 25), alpha=0.6, c=r.uniform(0, 1, 25), cmap="plasma")
    ax.set_title("3D bubble chart (size = third value, synthetic)", fontweight="bold"); ax.view_init(20, -55); return fig


def c_3d_pie_donut():
    fig = plt.figure(figsize=(8, 6)); ax = fig.add_subplot(projection="3d")
    vals = [40, 30, 20, 10]; th = np.cumsum([0] + vals) / sum(vals) * 2 * np.pi
    for k in range(4):
        t = np.linspace(th[k], th[k + 1], 30); r_ = 1.0
        x = np.r_[0, r_ * np.cos(t), 0]; y = np.r_[0, r_ * np.sin(t), 0]
        ax.plot_trisurf(x, y, np.r_[0, np.zeros(30), 0] + 0.3, color=plt.get_cmap("Set2")(k), alpha=0.9)
    ax.set_title("3D pie (illustrative; 3D pies distort area, prefer 2D)", fontweight="bold"); ax.view_init(50, -60); return fig


def c_3d_contour_stack():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(-3, 3, 80), np.linspace(-3, 3, 80)); Z = np.sin(x) * np.cos(y)
    for lvl in np.linspace(-0.8, 0.8, 7):
        ax.contour(x, y, Z, levels=[lvl], zdir="z", offset=lvl, cmap="coolwarm")
    ax.plot_surface(x, y, Z, cmap="coolwarm", alpha=0.25, linewidth=0)
    ax.set_title("3D stacked contour levels", fontweight="bold"); ax.view_init(30, -60); return fig


for name, fn in [("stacked_area", c_stacked_area), ("bullet_chart", c_bullet), ("candlestick", c_candlestick),
                 ("stem_plot", c_stem), ("step_plot", c_step), ("exploded_pie", c_exploded_pie),
                 ("polar_bar", c_polar_bar), ("line_confidence_band", c_error_band), ("hist2d_counts", c_hist2d),
                 ("ecdf_comparison", c_ecdf_multi), ("3d_surface_comparison", c_3d_surface_comparison),
                 ("3d_bubble", c_3d_bubble), ("3d_pie_donut", c_3d_pie_donut), ("3d_stacked_contours", c_3d_contour_stack)]:
    chart(name, fn)
print("done", N)
