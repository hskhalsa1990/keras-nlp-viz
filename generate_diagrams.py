"""
Diagram generator (flat layout). Produces diagram_NN_<name>.png files plus gallery.html.

  python generate_diagrams.py

Covers: architecture, UML class / component, ER, sequence, flowchart with decision,
data-flow, swimlane, Gantt, timeline, tree, fishbone, neural-net layers, BERT / GPT block
diagrams, BPE merge tree, git branch graph, CI/CD pipeline, plus 3D diagrams
(3D layer stack, 3D neural net graph, 3D dependency graph, 3D isometric blocks, 3D flow ribbons).
Also rebuilds gallery.html that shows every PNG in this folder.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

HERE = Path(__file__).resolve().parent
N = 0
plt.rcParams.update({"figure.dpi": 110})
RED, BLUE = "#d00000", "#1d70b8"
C = {"blue": "#cfe8ff", "red": "#ffd6d6", "yellow": "#ffe8a3", "green": "#d8f3dc",
     "purple": "#e9c8ff", "grey": "#eeeeee", "orange": "#ffd1a6"}


def save(fig, name):
    global N
    N += 1
    p = HERE / f"diagram_{N:02d}_{name}.png"
    fig.savefig(p, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", p.name)


def box(ax, x, y, w, h, text, color="blue", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=C.get(color, color), ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, text=None, style="-|>", rad=0.0, ls="-"):
    ax.annotate("", xy=q, xytext=p,
                arrowprops=dict(arrowstyle=style, lw=1.3, color="#333", ls=ls,
                                connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.12, text, ha="center", fontsize=8, color="#444")


def canvas(w, h, title, size=None):
    fig, ax = plt.subplots(figsize=size or (w * 0.9, h * 0.9))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); ax.set_title(title, fontweight="bold")
    return fig, ax


# ------------------------------------------------------------------ 2D
def d_transformer_block():
    fig, ax = canvas(7, 13, "Transformer encoder block (detailed)", (6.5, 10))
    steps = [("Input tokens  (batch, seq)", "grey"), ("Token embedding + positional", "blue"),
             ("LayerNorm", "grey"), ("Multi-head self-attention  (Q, K, V)", "red"),
             ("Dropout + residual Add", "grey"), ("LayerNorm", "grey"),
             ("Dense 4d  →  GELU  →  Dense d", "yellow"), ("Dropout + residual Add", "grey"),
             ("Output  (batch, seq, d)", "green")]
    y = 12.0
    for i, (t, c) in enumerate(steps):
        box(ax, 1.2, y, 4.6, 0.8, t, c)
        if i < len(steps) - 1:
            arrow(ax, (3.5, y), (3.5, y - 0.35))
        y -= 1.35
    ax.plot([6.2, 6.6, 6.6, 6.2], [9.4, 9.4, 4.5, 4.5], color="#888", ls="--")
    ax.text(6.7, 7, "skip", rotation=90, va="center", color="#888")
    save(fig, "transformer_encoder_detailed")


def d_bert_vs_gpt():
    fig, axes = plt.subplots(1, 2, figsize=(13, 8))
    for ax, name, mask in [(axes[0], "BERT (bidirectional)", False), (axes[1], "GPT (causal)", True)]:
        ax.set_xlim(0, 7); ax.set_ylim(0, 10); ax.axis("off"); ax.set_title(name, fontweight="bold")
        toks = ["[CLS]", "The", "cat", "sat"]
        for i, t in enumerate(toks):
            box(ax, 0.3 + i * 1.65, 0.3, 1.4, 0.7, t, "grey", 8)
            box(ax, 0.3 + i * 1.65, 3.5, 1.4, 0.7, "Encoder" if not mask else "Decoder", "blue", 8)
            arrow(ax, (0.3 + i * 1.65 + 0.7, 1.0), (0.3 + i * 1.65 + 0.7, 3.5))
        box(ax, 0.3, 6.2, 6.4, 0.9, "Self-attention: " + ("full matrix" if not mask else "lower-triangular mask"), "red", 9)
        box(ax, 0.3, 8.6, 6.4, 0.8, "Output: " + ("[CLS] → classifier" if not mask else "next-token logits"), "green", 9)
        for i in range(4):
            arrow(ax, (0.3 + i * 1.65 + 0.7, 4.2), (0.3 + i * 1.65 + 0.7, 6.2))
        arrow(ax, (3.5, 7.1), (3.5, 8.6))
    save(fig, "bert_vs_gpt_architecture")


def d_encoder_decoder():
    fig, ax = canvas(10, 8, "Encoder–decoder (seq2seq) architecture")
    box(ax, 0.5, 6, 3.5, 1.2, "Source text tokens", "grey")
    box(ax, 0.5, 4, 3.5, 1.2, "Encoder stack ×N", "blue")
    box(ax, 6, 4, 3.5, 1.2, "Decoder stack ×N", "red")
    box(ax, 6, 6, 3.5, 1.2, "Target prefix tokens", "grey")
    box(ax, 6, 2, 3.5, 1.2, "Softmax over vocab", "yellow")
    box(ax, 6, 0.2, 3.5, 1.2, "Generated text", "green")
    arrow(ax, (2.25, 6), (2.25, 5.2)); arrow(ax, (4, 4.6), (6, 4.6), "context (cross-attn)")
    arrow(ax, (7.75, 6), (7.75, 5.2)); arrow(ax, (7.75, 4), (7.75, 3.2)); arrow(ax, (7.75, 2), (7.75, 1.4))
    save(fig, "encoder_decoder_seq2seq")


def d_uml_class():
    fig, ax = canvas(12, 8, "UML class diagram (Keras-style layers)")
    def cls(x, y, name, attrs, meths):
        ax.add_patch(Rectangle((x, y), 3.2, 2.2, fc="white", ec="k"))
        ax.add_patch(Rectangle((x, y + 1.7), 3.2, 0.5, fc=C["blue"], ec="k"))
        ax.text(x + 1.6, y + 1.95, name, ha="center", va="center", fontweight="bold", fontsize=9)
        ax.text(x + 0.1, y + 1.45, "\n".join(attrs), va="top", fontsize=7.5, family="monospace")
        ax.text(x + 0.1, y + 0.55, "\n".join(meths), va="top", fontsize=7.5, family="monospace")
    cls(0.5, 5.5, "Layer", ["- name: str", "- trainable: bool"], ["+ call(x)", "+ build(shape)"])
    cls(4.5, 5.5, "Dense", ["- units: int", "- kernel: Variable"], ["+ call(x)", "+ get_config()"])
    cls(8.5, 5.5, "Embedding", ["- vocab: int", "- table: Variable"], ["+ call(ids)"])
    cls(0.5, 1.5, "Model", ["- layers: list"], ["+ fit(x, y)", "+ predict(x)"])
    cls(4.5, 1.5, "Sequential", ["- stack: list"], ["+ add(layer)"])
    cls(8.5, 1.5, "TransformerEncoder", ["- num_heads: int"], ["+ call(x, mask)"])
    arrow(ax, (6.1, 5.5), (2.1, 3.7), style="-|>")
    ax.text(3.2, 4.9, "inherits", fontsize=8)
    arrow(ax, (10.1, 5.5), (2.1, 3.7), rad=0.1)
    arrow(ax, (6.1, 1.5 + 2.2), (6.1, 5.5), style="-|>")
    save(fig, "uml_class_diagram")


def d_er_diagram():
    fig, ax = canvas(12, 7, "ER diagram: notebook scan data model")
    ents = {"Repo": (0.5, 4.5, ["repo_id PK", "name", "url"]),
            "Package": (4.5, 4.5, ["package_id PK", "repo_id FK", "name"]),
            "Module": (8.5, 4.5, ["module_id PK", "package_id FK", "path", "loc"]),
            "Function": (8.5, 0.6, ["func_id PK", "module_id FK", "name", "complexity"]),
            "Import": (4.5, 0.6, ["import_id PK", "module_id FK", "target_id FK"])}
    for n, (x, y, attrs) in ents.items():
        ax.add_patch(Rectangle((x, y), 3.0, 0.5 + 0.38 * len(attrs), fc="white", ec="k", lw=1.2))
        ax.add_patch(Rectangle((x, y + 0.38 * len(attrs)), 3.0, 0.5, fc=C["yellow"], ec="k"))
        ax.text(x + 1.5, y + 0.38 * len(attrs) + 0.25, n, ha="center", va="center", fontweight="bold")
        ax.text(x + 0.1, y + 0.38 * len(attrs) - 0.05, "\n".join(attrs), va="top", fontsize=8, family="monospace")
    arrow(ax, (3.5, 5.5), (4.5, 5.5), "1 : N", style="-")
    arrow(ax, (7.5, 5.5), (8.5, 5.5), "1 : N", style="-")
    arrow(ax, (10, 4.5), (10, 2.1), "1 : N", style="-")
    arrow(ax, (8.5, 1.5), (7.5, 1.5), "N : M", style="-")
    save(fig, "er_diagram_data_model")


def d_flowchart_decision():
    fig, ax = canvas(10, 10, "Flowchart with decisions: training loop with early stopping")
    box(ax, 3.5, 9.0, 3, 0.7, "Start", "green")
    box(ax, 3.5, 7.6, 3, 0.8, "Load data & build model", "blue")
    box(ax, 3.5, 6.1, 3, 0.8, "Train one epoch", "blue")
    ax.add_patch(Polygon([(5, 5.0), (6.6, 3.8), (5, 2.6), (3.4, 3.8)], fc=C["yellow"], ec="k"))
    ax.text(5, 3.8, "Val loss\nimproved?", ha="center", va="center", fontsize=9)
    box(ax, 7.5, 3.4, 2.3, 0.8, "Save checkpoint\nreset patience", "green", 8)
    box(ax, 0.2, 3.4, 2.3, 0.8, "Patience\nexhausted?", "red", 8)
    box(ax, 3.5, 0.9, 3, 0.8, "Evaluate best checkpoint", "blue")
    box(ax, 3.5, -0.4, 3, 0.7, "End", "green")
    ax.set_ylim(-0.8, 10)
    arrow(ax, (5, 9.0), (5, 8.4)); arrow(ax, (5, 7.6), (5, 6.9))
    arrow(ax, (5, 6.1), (5, 5.0))
    arrow(ax, (6.6, 3.8), (7.5, 3.8), "yes")

    arrow(ax, (3.4, 3.8), (2.5, 3.8), "no")
    ax.plot([8.65, 8.65], [4.2, 6.5], color="#333", lw=1.3)
    ax.annotate("", xy=(6.5, 6.5), xytext=(8.65, 6.5), arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#333"))
    arrow(ax, (1.35, 4.2), (1.35, 6.5), "no: keep training")
    ax.annotate("", xy=(3.5, 6.5), xytext=(1.35, 6.5), arrowprops=dict(arrowstyle="-|>", lw=1.3, color="#333"))
    arrow(ax, (1.35, 3.4), (3.5, 1.3), "yes: stop", rad=0.0)
    arrow(ax, (5, 0.9), (5, 0.3))
    save(fig, "flowchart_training_decision")


def d_dataflow():
    fig, ax = canvas(12, 7, "Data-flow diagram: notebook → CSV → charts → gallery")
    box(ax, 0.3, 3, 2.4, 1.2, "Keras + KerasNLP\nsource (zip)", "grey")
    box(ax, 3.4, 3, 2.4, 1.2, "AST scanner\n(repo_scan)", "blue")
    box(ax, 6.5, 4.6, 2.4, 1.2, "CSV tables", "yellow")
    box(ax, 6.5, 1.4, 2.4, 1.2, "Polyglot\nbenchmark", "purple")
    box(ax, 9.4, 3, 2.4, 1.2, "generate_charts.py\n→ PNG", "green")
    ax.add_patch(Rectangle((0.2, 0.2), 0.0, 0.0)); ax.text(9.4, 0.5, "generate_diagrams.py → gallery.html", fontsize=8)
    arrow(ax, (2.7, 3.6), (3.4, 3.6)); arrow(ax, (5.8, 3.9), (6.5, 5.0)); arrow(ax, (5.8, 3.3), (6.5, 2.0))
    arrow(ax, (8.9, 5.2), (9.4, 3.9)); arrow(ax, (8.9, 2.0), (9.4, 3.2))
    save(fig, "dataflow_pipeline")


def d_swimlane():
    fig, ax = canvas(12, 7, "Swimlane diagram: release process")
    lanes = ["Developer", "CI system", "Reviewer", "Release manager"]
    for i, l in enumerate(lanes):
        y = 5.5 - i * 1.4
        ax.add_patch(Rectangle((0, y), 12, 1.3, fc="#fafafa" if i % 2 else "white", ec="#bbb"))
        ax.text(0.15, y + 0.65, l, va="center", fontweight="bold", fontsize=9)
    box(ax, 2.2, 5.6, 2.2, 0.9, "Write code", "blue", 8)
    box(ax, 4.9, 4.2, 2.2, 0.9, "Run tests", "yellow", 8)
    box(ax, 7.3, 2.8, 2.2, 0.9, "Review PR", "red", 8)
    box(ax, 9.4, 1.4, 2.2, 0.9, "Tag release", "green", 8)
    arrow(ax, (3.3, 5.6), (5.5, 5.1)); arrow(ax, (6, 4.2), (8.4, 3.7)); arrow(ax, (9.4, 2.9), (10.5, 2.3))
    save(fig, "swimlane_release_process")


def d_gantt():
    tasks = [("Scan repos", 0, 3, "blue"), ("Extract tables", 2, 2, "yellow"), ("Polyglot bench", 3, 4, "purple"),
             ("Charts (2D)", 5, 3, "green"), ("Charts (3D)", 7, 3, "green"), ("Diagrams", 8, 3, "red"), ("Gallery & docs", 10, 2, "grey")]
    fig, ax = plt.subplots(figsize=(11, 5))
    for i, (n, s, d, c) in enumerate(tasks):
        ax.barh(i, d, left=s, color=C[c], ec="#333")
        ax.text(s + d + 0.1, i, f"{d}d", va="center", fontsize=8)
    ax.set_yticks(range(len(tasks))); ax.set_yticklabels([t[0] for t in tasks]); ax.invert_yaxis()
    ax.set_xlabel("days"); ax.set_title("Gantt chart: project schedule (illustrative)", fontweight="bold"); ax.grid(axis="x", alpha=0.3)
    save(fig, "gantt_chart")


def d_timeline():
    ev = [("2015", "Keras 1.0 released"), ("2017", "Keras in TensorFlow (tf.keras)"), ("2019", "Keras 2.x unified API"),
          ("2023", "Keras 3 multi-backend"), ("2024", "KerasNLP models"), ("2026", "This project")]
    fig, ax = plt.subplots(figsize=(13, 4)); ax.axhline(0, color="#333", lw=2); ax.axis("off")
    for i, (y, t) in enumerate(ev):
        x = i * 2.2; up = 1 if i % 2 == 0 else -1
        ax.plot([x, x], [0, 0.6 * up], color="#333"); ax.scatter(x, 0, s=80, color=RED if i % 2 else BLUE, zorder=3)
        ax.text(x, 0.75 * up, f"{y}\n{t}", ha="center", va="bottom" if up > 0 else "top", fontsize=8)
    ax.set_xlim(-1, len(ev) * 2.2); ax.set_ylim(-1.3, 1.3); ax.set_title("Timeline of the Keras ecosystem", fontweight="bold")
    save(fig, "timeline")


def d_tree_hierarchy():
    fig, ax = canvas(12, 7, "Tree diagram: repo folder hierarchy (keras/)")
    nodes = {"keras/": (6, 6), "api/": (1.5, 4.5), "layers/": (4, 4.5), "models/": (6.5, 4.5), "ops/": (9, 4.5), "backend/": (11, 4.5),
             "core/": (2.5, 3), "src/": (5.5, 3), "tests/": (8.5, 3)}
    for a, b in [("keras/", "api/"), ("keras/", "layers/"), ("keras/", "models/"), ("keras/", "ops/"), ("keras/", "backend/"),
                 ("layers/", "core/"), ("layers/", "src/"), ("models/", "tests/")]:
        ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color="#555", lw=1)
    for n, (x, y) in nodes.items():
        ax.text(x, y, n, ha="center", va="center", bbox=dict(fc=C["blue"], ec="k", boxstyle="round,pad=0.3"), fontsize=9)
    save(fig, "tree_folder_hierarchy")


def d_fishbone():
    fig, ax = canvas(12, 7, "Fishbone (Ishikawa) diagram: why a model is slow")
    ax.annotate("", xy=(10, 3.5), xytext=(1, 3.5), arrowprops=dict(arrowstyle="-|>", lw=2.5))
    ax.text(10.1, 3.5, "Slow training", va="center", fontweight="bold", bbox=dict(fc=C["red"], ec="k"))
    cats = [("Data", 2.5, 6.2, ["small batches", "slow loader", "no caching"]),
            ("Model", 5.5, 6.2, ["too many layers", "big embeddings"]),
            ("Hardware", 2.5, 0.8, ["CPU only", "low VRAM"]),
            ("Software", 5.5, 0.8, ["no mixed precision", "eager mode"])]
    for name, x, y, items in cats:
        ax.plot([x, x + 1.8], [y, 3.5], color="#333", lw=1.5)
        ax.text(x, y + (0.3 if y > 3.5 else -0.3), name, fontweight="bold", ha="center")
        for k, it in enumerate(items):
            t = 0.25 + 0.2 * k
            xx = x + 1.8 * (t if y > 3.5 else t); yy = y + (3.5 - y) * t
            ax.plot([xx - 0.3, xx], [yy, yy], color="#999", lw=0.8); ax.text(xx - 0.35, yy, it, ha="right", fontsize=8)
    save(fig, "fishbone_ishikawa")


def d_nn_layers():
    fig, ax = canvas(12, 7, "Neural network layers (fully connected, labelled)")
    sizes = [4, 6, 6, 3]; names = ["Input (20)", "Dense 32 ReLU", "Dense 32 ReLU", "Dense 1 sigmoid"]
    xs = np.arange(len(sizes)) * 3 + 1; pos = []
    for li, (x, s) in enumerate(zip(xs, sizes)):
        ys = np.linspace(1.2, 5.8, s); pos.append([(x, y) for y in ys])
        for y in ys:
            ax.add_patch(Circle((x, y), 0.22, fc=C["blue"], ec="k"))
        ax.text(x, 0.3, names[li], ha="center", fontsize=9)
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                ax.plot([p[0], q[0]], [p[1], q[1]], color="#bbb", lw=0.5, zorder=0)
    save(fig, "nn_layers_fully_connected")


def d_cicd():
    fig, ax = canvas(13, 4, "CI/CD pipeline diagram")
    stages = [("Commit", "grey"), ("Lint &\ntype-check", "blue"), ("Unit tests", "yellow"), ("Build\nwheel", "purple"),
              ("Integration\ntests", "yellow"), ("Publish\nto PyPI", "green"), ("Docs\ndeploy", "green")]
    for i, (t, c) in enumerate(stages):
        box(ax, 0.2 + i * 1.85, 1.2, 1.5, 1.4, t, c, 8)
        if i < len(stages) - 1:
            arrow(ax, (0.2 + i * 1.85 + 1.5, 1.9), (0.2 + (i + 1) * 1.85, 1.9))
    save(fig, "cicd_pipeline")


def d_git_branches():
    fig, ax = plt.subplots(figsize=(11, 5.5)); ax.axis("off")
    lanes = {"main": 4.5, "feature/gantt": 3.0, "feature/3d": 1.5}
    for name, y in lanes.items():
        ax.plot([0, 10], [y, y], color="#999", lw=1.5, zorder=0); ax.text(-0.3, y, name, ha="right", va="center", fontsize=9)
    for x, y in [(1, 4.5), (3, 4.5), (6, 4.5), (9, 4.5)]:
        ax.scatter(x, y, s=120, color=RED, zorder=3, ec="k")
    for x, y in [(3.2, 3.0), (4.4, 3.0), (5.5, 3.0)]:
        ax.scatter(x, y, s=100, color=BLUE, zorder=3, ec="k")
    for x, y in [(3.3, 1.5), (5.0, 1.5), (6.8, 1.5)]:
        ax.scatter(x, y, s=100, color=C["green"], zorder=3, ec="k")
    ax.plot([3, 3.2], [4.5, 3.0], color="#555"); ax.plot([5.5, 6], [3.0, 4.5], color="#555")
    ax.plot([3, 3.3], [4.5, 1.5], color="#555"); ax.plot([6.8, 9], [1.5, 4.5], color="#555")
    ax.set_xlim(-2.5, 10.5); ax.set_ylim(0.5, 5.5); ax.set_title("Git branch graph (merge flow)", fontweight="bold")
    save(fig, "git_branch_graph")


def d_bpe_merge_tree():
    fig, ax = canvas(12, 6, "BPE tokenizer: merge tree for the word 'lower'")
    tree = {"lower": (6, 5), "lo + w": (3.5, 3.6), "l + o": (2, 2.2), "w + e + r": (5, 2.2)}
    for a, b in [("lower", "lo + w"), ("lower", "w + e + r"), ("lo + w", "l + o")]:
        ax.plot([tree[a][0], tree[b][0]], [tree[a][1], tree[b][1]], color="#555")
    for n, (x, y) in tree.items():
        ax.text(x, y, n, ha="center", va="center", bbox=dict(fc=C["yellow"], ec="k", boxstyle="round,pad=0.3"))
    ax.text(6, 0.7, "Each level = one learned merge rule (most frequent pair first)", ha="center", fontsize=9)
    save(fig, "bpe_merge_tree")


def d_isometric_blocks():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    layers = [("Input", 0, 0.5, "#cfe8ff"), ("Embedding", 1, 1.2, "#ffe8a3"), ("Encoder x6", 2, 3.0, "#ffd6d6"), ("Head", 3, 0.6, "#d8f3dc")]
    for name, z, h, col in layers:
        x0, y0 = 0, 0; w, d = 4, 3
        verts = [[(x0, y0, z), (x0 + w, y0, z), (x0 + w, y0 + d, z), (x0, y0 + d, z)],
                 [(x0, y0, z + h), (x0 + w, y0, z + h), (x0 + w, y0 + d, z + h), (x0, y0 + d, z + h)]]
        faces = [verts[0], verts[1]] + [[verts[0][i], verts[0][(i + 1) % 4], verts[1][(i + 1) % 4], verts[1][i]] for i in range(4)]
        ax.add_collection3d(Poly3DCollection(faces, facecolors=col, edgecolors="#333", alpha=0.9))
        ax.text(w / 2, d / 2, z + h + 0.2, name, ha="center", fontsize=9)
    ax.set_xlim(0, 4); ax.set_ylim(0, 3); ax.set_zlim(0, 5); ax.view_init(22, -60); ax.set_axis_off()
    ax.set_title("3D isometric block diagram: model stack", fontweight="bold")
    save(fig, "3d_isometric_model_stack")


def d_3d_neural_graph():
    rng = np.random.default_rng(3); sizes = [4, 6, 6, 3]; fig = plt.figure(figsize=(11, 8)); ax = fig.add_subplot(projection="3d")
    pos = []
    for li, s in enumerate(sizes):
        ys = np.linspace(-2, 2, s); pts = [(li, y, rng.normal(0, 0.1)) for y in ys]; pos.append(pts)
        ax.scatter([p[0] for p in pts], [p[1] for p in pts], [p[2] for p in pts], s=180, c=[plt.get_cmap("viridis")(li / 3)] * s, edgecolor="k")
    for a, b in zip(pos[:-1], pos[1:]):
        for p in a:
            for q in b:
                w = rng.normal()
                ax.plot([p[0], q[0]], [p[1], q[1]], [p[2], q[2]], color="red" if w > 0 else "blue", alpha=min(0.5, abs(w) * 0.3), lw=0.8)
    ax.set_xlabel("layer"); ax.set_ylabel("unit"); ax.set_zlabel("noise"); ax.view_init(18, -65)
    ax.set_title("3D neural network graph (red = positive weight)", fontweight="bold")
    save(fig, "3d_neural_network_graph")


def d_3d_dependency_graph():
    rng = np.random.default_rng(8); n = 30
    P = rng.normal(size=(n, 3)) * 2; fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d")
    for _ in range(60):
        i, j = rng.integers(0, n, 2)
        if i != j:
            ax.plot(*zip(P[i], P[j]), color="#888", lw=0.7, alpha=0.6)
    deg = rng.integers(1, 10, n)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=40 + deg * 30, c=deg, cmap="plasma", edgecolor="k")
    ax.set_title("3D force-style dependency graph (synthetic)", fontweight="bold"); ax.view_init(20, -50)
    ax.set_axis_off()
    save(fig, "3d_dependency_graph")


def d_3d_flow_ribbons():
    fig = plt.figure(figsize=(11, 7)); ax = fig.add_subplot(projection="3d")
    t = np.linspace(0, 1, 60)
    for k, (c, off) in enumerate([("#d00000", 0), ("#1d70b8", 1.5), ("#2a9d8f", 3)]):
        x = np.linspace(0, 6, 60); y = off + 0.6 * np.sin(2 * np.pi * t + k)
        z = 0.4 * np.cos(2 * np.pi * t)
        ax.plot(x, y, z, color=c, lw=3)
        for i in range(0, 60, 6):
            ax.plot([x[i]] * 2, [y[i]] * 2, [0, z[i]], color=c, lw=0.5, alpha=0.5)
    ax.set_xlabel("stage"); ax.set_ylabel("lane"); ax.set_zlabel("load")
    ax.set_title("3D flow ribbons: data moving through stages", fontweight="bold"); ax.view_init(25, -60)
    save(fig, "3d_flow_ribbons")


def d_3d_layer_stack():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    sizes = [(20, 8), (32, 16), (32, 8), (1, 1)]
    for i, (w, h) in enumerate(sizes):
        X, Y = np.meshgrid([0, w / 10], [0, h / 10]); Z = np.full_like(X, i)
        ax.plot_surface(X, Y, Z, color=plt.get_cmap("Set2")(i), alpha=0.8)
        ax.text(w / 20, h / 20, i + 0.2, ["Input", "Dense 32", "Dense 32", "Output"][i], fontsize=8)
    ax.set_zlim(0, 4); ax.set_axis_off(); ax.view_init(18, -60)
    ax.set_title("3D layer stack (plane size ~ units)", fontweight="bold")
    save(fig, "3d_layer_stack")


def d_pipeline_bpe_flow():
    fig, ax = canvas(12, 3.5, "Tokenization flow: text → subwords → ids")
    steps = ["'unbelievable'", "un | believ | able", "[1041, 8432, 92]", "embedding matrix", "(seq, d) vectors"]
    cols = ["grey", "yellow", "purple", "blue", "green"]
    for i, (s, c) in enumerate(zip(steps, cols)):
        box(ax, 0.2 + i * 2.4, 1.0, 2.1, 1.3, s, c, 8)
        if i: arrow(ax, (0.2 + i * 2.4 - 0.3, 1.65), (0.2 + i * 2.4, 1.65))
    save(fig, "tokenization_flow")


def d_mindmap_project():
    fig, ax = canvas(12, 8, "Mind map: project overview")
    ax.text(6, 4, "Keras +\nKerasNLP", ha="center", va="center", fontsize=13, fontweight="bold",
            bbox=dict(fc=C["yellow"], ec="k", boxstyle="round,pad=0.6"))
    branches = [("Data", 2.5, 6.6, -1, ["CSV tables", "polyglot bench", "pandas"]),
                ("Charts", 9.5, 6.6, 1, ["2D", "3D", "graphs"]),
                ("Diagrams", 2.5, 1.4, -1, ["architecture", "flow", "UML"]),
                ("Notebook", 9.5, 1.4, 1, ["README", "code cells", "sections"])]
    for name, x, y, side, leaves in branches:
        ax.plot([6, x], [4, y], color="#555", lw=1.5)
        ax.text(x, y, name, ha="center", va="center", bbox=dict(fc=C["blue"], ec="k", boxstyle="round,pad=0.4"), fontweight="bold")
        n = len(leaves)
        for k, lf in enumerate(leaves):
            ly = y + (k - (n - 1) / 2) * 0.75
            lx = x + side * 2.6
            ax.plot([x, lx], [y, ly], color="#999", lw=1)
            ax.text(lx + side * 0.15, ly, lf, ha="left" if side > 0 else "right", va="center", fontsize=9)
    ax.set_xlim(-0.5, 12.5); ax.set_ylim(0, 8.2)
    save(fig, "mindmap_project_overview")


def d_c4_context():
    fig, ax = canvas(12, 7, "C4 context diagram: who uses the project")
    box(ax, 4.2, 2.8, 3.6, 1.6, "Keras + KerasNLP\nvisualization project", "yellow", 10)
    box(ax, 0.3, 5.3, 2.8, 1.2, "Data scientist\n(reads charts)", "grey")
    box(ax, 0.3, 0.6, 2.8, 1.2, "ML engineer\n(runs scripts)", "grey")
    box(ax, 8.9, 5.3, 2.8, 1.2, "GitHub\n(hosts repo)", "blue")
    box(ax, 8.9, 0.6, 2.8, 1.2, "Keras source repos\n(zip, read-only)", "purple")
    arrow(ax, (3.1, 5.9), (4.2, 4.2), "views gallery"); arrow(ax, (3.1, 1.2), (4.2, 3.2), "runs generators")
    arrow(ax, (8.9, 5.9), (7.8, 4.2), "clone"); arrow(ax, (8.9, 1.2), (7.8, 3.2), "scans AST")
    save(fig, "c4_context_diagram")


def d_network_topology():
    fig, ax = canvas(12, 7, "Network topology: CI runners and artifact storage")
    nodes = {"Internet": (6, 6.2), "Firewall": (6, 4.9), "Switch": (6, 3.6),
             "Runner A (GPU)": (2.2, 2.2), "Runner B (CPU)": (5, 2.2), "Artifact store": (8.5, 2.2), "Docs host": (10.8, 3.6)}
    for a, b in [("Internet", "Firewall"), ("Firewall", "Switch"), ("Switch", "Runner A (GPU)"),
                 ("Switch", "Runner B (CPU)"), ("Switch", "Artifact store"), ("Switch", "Docs host")]:
        ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color="#555", lw=1.3)
    cols = {"Internet": "grey", "Firewall": "red", "Switch": "blue"}
    for n, (x, y) in nodes.items():
        box(ax, x - 1.1, y - 0.3, 2.2, 0.6, n, cols.get(n, "green"), 8)
    save(fig, "network_topology")


def d_decision_tree_model():
    fig, ax = canvas(12, 7, "Decision tree: which Keras model to use")
    box(ax, 4.2, 6.0, 3.6, 0.8, "Input type?", "yellow")
    box(ax, 0.3, 4.2, 3.0, 0.8, "Tabular numbers", "blue")
    box(ax, 4.5, 4.2, 3.0, 0.8, "Text", "blue")
    box(ax, 8.7, 4.2, 3.0, 0.8, "Images", "blue")
    box(ax, 0.3, 2.3, 3.0, 0.8, "MLP (Dense)", "green")
    box(ax, 3.4, 2.3, 2.4, 0.8, "BERT / DistilBERT", "green")
    box(ax, 6.0, 2.3, 2.4, 0.8, "GPT-2 (generate)", "green")
    box(ax, 8.7, 2.3, 3.0, 0.8, "CNN / ResNet", "green")
    for x, y, t in [(3.4, 6.4, ""), ]:
        pass
    arrow(ax, (5.2, 6.0), (1.8, 5.0), "numbers"); arrow(ax, (6.0, 6.0), (6.0, 5.0), "words"); arrow(ax, (7.0, 6.0), (10.2, 5.0), "pixels")
    arrow(ax, (1.8, 4.2), (1.8, 3.1)); arrow(ax, (5.0, 4.2), (4.6, 3.1), "classify"); arrow(ax, (6.3, 4.2), (7.2, 3.1), "generate")
    arrow(ax, (10.2, 4.2), (10.2, 3.1))
    save(fig, "decision_tree_model_choice")


def d_training_sequence():
    actors = ["Script", "DataLoader", "Model", "Optimizer", "Checkpoint"]
    fig, ax = plt.subplots(figsize=(11, 7)); xs = np.arange(len(actors)) * 2.6
    for x, a in zip(xs, actors):
        ax.add_patch(Rectangle((x - 0.8, 6.3), 1.6, 0.6, fc=C["blue"], ec="k"))
        ax.text(x, 6.6, a, ha="center", va="center", fontsize=9); ax.plot([x, x], [0, 6.3], "k:", lw=1)
    msgs = [(0, 1, 5.7, "next_batch()"), (1, 0, 5.2, "(x, y)"), (0, 2, 4.6, "forward(x)"), (2, 0, 4.1, "logits"),
            (0, 2, 3.5, "loss(y, logits)"), (0, 3, 2.9, "apply_gradients()"), (3, 2, 2.4, "update weights"),
            (0, 4, 1.8, "save if best")]
    for a, b, y, t in msgs:
        ax.annotate("", xy=(xs[b], y), xytext=(xs[a], y), arrowprops=dict(arrowstyle="-|>", lw=1.2, ls="--" if b < a else "-"))
        ax.text((xs[a] + xs[b]) / 2, y + 0.12, t, ha="center", fontsize=8)
    ax.set_xlim(-1, xs[-1] + 1); ax.set_ylim(0, 7); ax.axis("off"); ax.set_title("Sequence diagram: one training step", fontweight="bold")
    save(fig, "training_step_sequence")


def d_venn3():
    from matplotlib.patches import Circle
    fig, ax = plt.subplots(figsize=(7, 6.5)); ax.set_aspect("equal"); ax.axis("off")
    for (x, y), c, lab in [((0, 0.6), RED, "Keras"), ((-0.6, -0.4), BLUE, "KerasNLP"), ((0.6, -0.4), "#2a9d8f", "Tests")]:
        ax.add_patch(Circle((x, y), 1, fc=c, alpha=0.25, ec=c, lw=2)); ax.text(x * 1.6, y * 1.6, lab, ha="center", fontweight="bold")
    ax.text(0, 0.9, "shared", ha="center"); ax.text(0, -0.2, "core", ha="center", fontsize=8)
    ax.set_xlim(-2.2, 2.2); ax.set_ylim(-2.2, 2.2); ax.set_title("3-set Venn: code groups", fontweight="bold")
    save(fig, "venn_three_sets")


def d_radial_tree_3d():
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d")
    ax.scatter(0, 0, 0, s=300, c="gold", edgecolor="k")
    for i in range(6):
        a = 2 * np.pi * i / 6; x, y = 2 * np.cos(a), 2 * np.sin(a)
        ax.plot([0, x], [0, y], [0, 1], color="#555"); ax.scatter(x, y, 1, s=180, c=plt.get_cmap("tab10")(i), edgecolor="k")
        for j in range(3):
            b = a + (j - 1) * 0.3; x2, y2 = 3.5 * np.cos(b), 3.5 * np.sin(b)
            ax.plot([x, x2], [y, y2], [1, 2], color="#999"); ax.scatter(x2, y2, 2, s=60, color="#333")
    ax.set_axis_off(); ax.view_init(30, -60); ax.set_title("3D radial tree (hierarchy)", fontweight="bold")
    save(fig, "3d_radial_tree")


def d_hub_spoke_3d():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(12); hubs = [(0, 0, 0, "Keras"), (4, 0, 0, "KerasNLP"), (2, 3.5, 0, "Backend")]
    for x, y, z, n in hubs:
        ax.scatter(x, y, z, s=600, color={"Keras": RED, "KerasNLP": BLUE, "Backend": "#2a9d8f"}[n], edgecolor="k")
        ax.text(x, y, z + 0.6, n, ha="center", fontweight="bold")
        for _ in range(8):
            p = np.array([x, y, z]) + r.normal(0, 1.2, 3)
            ax.plot([x, p[0]], [y, p[1]], [z, p[2]], color="#aaa", lw=0.8); ax.scatter(*p, s=25, color="#444")
    ax.set_axis_off(); ax.view_init(20, -60); ax.set_title("3D hub-and-spoke network", fontweight="bold")
    save(fig, "3d_hub_spoke")


def d_pipeline_parallel_gantt_3d_free():
    fig, ax = plt.subplots(figsize=(11, 4.8))
    jobs = [("lint", 0, 1, "yellow"), ("unit tests", 1, 3, "blue"), ("build", 1, 2, "purple"), ("docs", 3, 2, "green"), ("publish", 5, 1, "red")]
    for i, (n, s, d, c) in enumerate(jobs):
        ax.barh(i, d, left=s, color=C.get(c, c), ec="#333"); ax.text(s + d / 2, i, n, ha="center", va="center", fontsize=9)
    ax.set_yticks([]); ax.invert_yaxis(); ax.set_xlabel("minutes")
    ax.set_title("Parallel CI jobs (Gantt view)", fontweight="bold")
    save(fig, "parallel_ci_gantt")


def d_concept_map():
    fig, ax = canvas(12, 7, "Concept map: attention → transformer → LLM")
    nodes = {"Attention": (6, 5.5), "Q, K, V": (2, 4), "Softmax": (4, 2.5), "Multi-head": (8, 4), "Transformer": (6, 2.5), "Positional encoding": (10, 2), "LLM": (6, 0.8)}
    rel = [("Attention", "Q, K, V", "uses"), ("Attention", "Softmax", "normalises"), ("Attention", "Multi-head", "extends"),
           ("Multi-head", "Transformer", "builds"), ("Transformer", "Positional encoding", "needs"), ("Transformer", "LLM", "scales to")]
    for a, b, t in rel:
        ax.plot([nodes[a][0], nodes[b][0]], [nodes[a][1], nodes[b][1]], color="#888", zorder=0)
        ax.text((nodes[a][0] + nodes[b][0]) / 2, (nodes[a][1] + nodes[b][1]) / 2 + 0.1, t, fontsize=7, color="#555", ha="center")
    for n, (x, y) in nodes.items():
        ax.text(x, y, n, ha="center", va="center", bbox=dict(fc=C["yellow"], ec="k", boxstyle="round,pad=0.4"), fontsize=9)
    save(fig, "concept_map_attention")


# ------------------------------------------------------------------ v4 diagrams
def d_rag_pipeline():
    fig, ax = canvas(13, 4.5, "RAG pipeline: retrieval-augmented generation")
    st = [("Documents", "grey"), ("Chunk + embed", "blue"), ("Vector index", "purple"), ("Retrieve top-k", "yellow"), ("Prompt + context", "blue"), ("LLM answer", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.1, 1.4, 1.7, 1.2, t, c, 8)
        if i: arrow(ax, (0.2 + i * 2.1 - 0.4, 2.0), (0.2 + i * 2.1, 2.0))
    ax.text(6.5, 0.5, "query → embed → search the index → same top-k chunks go into the prompt", ha="center", fontsize=8)
    save(fig, "rag_pipeline")


def d_model_serving():
    fig, ax = canvas(12, 7, "Model serving architecture")
    box(ax, 0.3, 4.6, 2.6, 1.0, "Client app", "grey")
    box(ax, 3.7, 4.6, 2.6, 1.0, "Load balancer", "blue")
    box(ax, 7.1, 5.6, 2.6, 0.9, "Replica 1 (GPU)", "yellow")
    box(ax, 7.1, 4.2, 2.6, 0.9, "Replica 2 (GPU)", "yellow")
    box(ax, 7.1, 2.8, 2.6, 0.9, "Replica 3 (CPU)", "yellow")
    box(ax, 3.7, 1.2, 2.6, 0.9, "Model registry", "purple")
    box(ax, 7.1, 0.9, 2.6, 0.9, "Metrics / logs", "green")
    arrow(ax, (2.9, 5.1), (3.7, 5.1)); arrow(ax, (6.3, 5.1), (7.1, 6.0)); arrow(ax, (6.3, 5.1), (7.1, 4.6))
    arrow(ax, (6.3, 5.1), (7.1, 3.2)); arrow(ax, (5.0, 4.6), (5.0, 2.1)); arrow(ax, (8.4, 2.8), (8.4, 1.8))
    save(fig, "model_serving_architecture")


def d_mlops_loop():
    fig, ax = canvas(10, 8, "MLOps feedback loop")
    names = ["Collect data", "Train", "Evaluate", "Deploy", "Monitor", "Retrain trigger"]
    th = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(names), endpoint=False)
    for i, n in enumerate(names):
        x, y = 5 + 3.2 * np.cos(th[i]), 4 + 2.8 * np.sin(th[i])
        box(ax, x - 1.0, y - 0.4, 2.0, 0.8, n, ["blue", "yellow", "purple", "green", "red", "grey"][i], 8)
    for i in range(len(names)):
        j = (i + 1) % len(names)
        ax.annotate("", xy=(5 + 3.2 * np.cos(th[j]) * 0.78, 4 + 2.8 * np.sin(th[j]) * 0.78),
                    xytext=(5 + 3.2 * np.cos(th[i]) * 0.78, 4 + 2.8 * np.sin(th[i]) * 0.78),
                    arrowprops=dict(arrowstyle="-|>", lw=1.3, connectionstyle="arc3,rad=0.1"))
    ax.text(5, 4, "MLOps\nloop", ha="center", va="center", fontsize=11, fontweight="bold")
    save(fig, "mlops_feedback_loop")


def d_jupyter_notebook_structure():
    fig, ax = canvas(10, 8, "Notebook structure (this project)")
    secs = [("0. Title & note", "grey"), ("1. Unzip repos", "blue"), ("2. Install", "blue"), ("3. Show structure", "blue"),
            ("4. Keras demo", "green"), ("5. KerasNLP demo", "green"), ("6. Presets", "yellow"),
            ("7. Charts (AST scan)", "purple"), ("8. Dashboard", "purple"), ("9. Export bundle", "red")]
    for i, (t, c) in enumerate(secs):
        box(ax, 1.5 + (i % 2) * 4.2, 7.0 - (i // 2) * 1.5, 3.6, 0.9, t, c, 9)
    ax.set_ylim(0, 8.5)
    save(fig, "notebook_structure")


def d_loss_surface_contours():
    x, y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200)); z = x ** 2 + 3 * y ** 2 + np.sin(2 * x) * np.cos(2 * y)
    fig, ax = plt.subplots(figsize=(7.5, 6)); cs = ax.contourf(x, y, z, 25, cmap="magma"); fig.colorbar(cs)
    ax.contour(x, y, z, 12, colors="k", linewidths=0.4); ax.set_title("Loss surface contour map", fontweight="bold")
    save(fig, "loss_contour_map")


def d_attention_flow_diagram():
    fig, ax = canvas(12, 6, "Scaled dot-product attention: data flow")
    box(ax, 0.3, 4.2, 2.2, 0.9, "Q  (seq, d)", "blue"); box(ax, 0.3, 2.6, 2.2, 0.9, "K  (seq, d)", "yellow"); box(ax, 0.3, 1.0, 2.2, 0.9, "V  (seq, d)", "green")
    box(ax, 3.4, 3.4, 2.2, 0.9, "Q · Kᵀ / √d", "red"); box(ax, 6.4, 3.4, 2.0, 0.9, "softmax", "purple")
    box(ax, 9.2, 2.2, 2.4, 0.9, "· V  → output", "green")
    arrow(ax, (2.5, 4.6), (3.4, 3.9)); arrow(ax, (2.5, 3.0), (3.4, 3.7)); arrow(ax, (5.6, 3.85), (6.4, 3.85))
    arrow(ax, (8.4, 3.85), (9.2, 2.9)); arrow(ax, (2.5, 1.45), (9.2, 2.5), rad=-0.25)
    save(fig, "attention_dataflow")


def d_cnn_feature_map():
    fig, ax = canvas(12, 5, "CNN feature-map pipeline")
    shapes = [("Input\n224×224×3", 0.3, 4.0), ("Conv 3×3\n112×112×32", 2.6, 3.4), ("Pool 2×2\n56×56×32", 4.9, 2.8),
              ("Conv 3×3\n56×56×64", 7.2, 2.2), ("Flatten\n→ Dense", 9.5, 1.5)]
    for t, x, h in shapes:
        ax.add_patch(Rectangle((x, 2.5 - h / 2 + 0.5), 1.2, h, fc=C["blue"], ec="k"))
        ax.text(x + 0.6, 0.9, t, ha="center", va="top", fontsize=8)
    for i in range(len(shapes) - 1):
        arrow(ax, (shapes[i][1] + 1.3, 2.9), (shapes[i + 1][1] - 0.1, 2.9))
    save(fig, "cnn_feature_map_pipeline")


def d_fault_tree():
    fig, ax = canvas(13, 7, "Fault tree: training run fails")
    box(ax, 5.0, 6.0, 3.6, 0.8, "Training run fails", "red", 9)
    gates = [("Out-of-memory (OR)", 0.6, ["batch too big", "leaked tensors"]),
             ("NaN loss (OR)", 4.4, ["lr too high", "exploding grads"]),
             ("Data corrupt (AND)", 8.2, ["bad rows", "no validation"])]
    ax.plot([6.8, 6.8], [6.0, 5.4], "k-"); ax.plot([2.4, 9.8], [5.4, 5.4], "k-")
    for name, x, leaves in gates:
        box(ax, x, 4.0, 3.2, 0.8, name, "yellow", 9)
        ax.plot([x + 1.6, x + 1.6], [5.4, 4.8], "k-")
        for k, lf in enumerate(leaves):
            lx = x + 0.1 + k * 1.6
            ax.plot([x + 1.6, lx + 0.7], [4.0, 3.1], "k-", lw=1)
            box(ax, lx, 2.1, 1.5, 0.9, lf, "grey", 8)
    ax.set_xlim(0, 13); ax.set_ylim(1.5, 7.2)
    save(fig, "fault_tree")


def d_kanban():
    fig, ax = canvas(12, 6, "Kanban board: project tasks (current state)")
    cols = [("To do", "grey", ["Review remaining diagrams", "Visual QA of 3D set"]),
            ("Doing", "yellow", ["Notebook section upgrades"]),
            ("Review", "blue", ["INDEX.md accuracy"]),
            ("Done", "green", ["94 charts", "195 diagrams", "Zip packaging"])]
    for i, (h, c, cards) in enumerate(cols):
        x = 0.3 + i * 3
        ax.add_patch(Rectangle((x, 0.3), 2.7, 5.2, fc="#fafafa", ec="#bbb"))
        box(ax, x + 0.1, 5.0, 2.5, 0.5, h, c, 10)
        for k, t in enumerate(cards):
            box(ax, x + 0.2, 4.0 - k * 1.0, 2.3, 0.7, t, "white", 8)
    save(fig, "kanban_board")


def d_okr_tree():
    fig, ax = canvas(13, 7, "Goal tree (OKR style)")
    box(ax, 4.9, 6.0, 3.4, 0.8, "Objective: ship a usable project", "yellow", 9)
    kr = [("KR1: 90+ charts", 0.3), ("KR2: 150+ diagrams", 3.3), ("KR3: every PNG verified", 6.3), ("KR4: notebook runs clean", 9.3)]
    tasks = ["chart script runs", "diagram script runs", "make verify passes", "notebook JSON valid"]
    ax.plot([6.6, 6.6], [6.0, 5.2], color="#666"); ax.plot([1.85, 10.65], [5.2, 5.2], color="#666")
    for (t, x), task in zip(kr, tasks):
        box(ax, x, 3.9, 2.8, 0.8, t, "blue", 8)
        ax.plot([x + 1.4, x + 1.4], [5.2, 4.7], color="#666")
        box(ax, x, 2.1, 2.8, 0.7, task, "grey", 8)
        ax.plot([x + 1.4, x + 1.4], [3.9, 2.8], color="#666")
    ax.set_xlim(0, 13); ax.set_ylim(1.5, 7.2)
    save(fig, "okr_goal_tree")


def d_3d_clustered_columns():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(21)
    for k, (c, lab) in enumerate([(RED, "Q1"), (BLUE, "Q2"), ("#2a9d8f", "Q3")]):
        vals = r.integers(3, 12, 5)
        ax.bar3d(np.arange(5), np.full(5, k), 0, 0.5, 0.5, vals, color=c, alpha=0.85)
    ax.set_xticks(np.arange(5) + 0.25); ax.set_xticklabels(["lint", "tests", "build", "docs", "publish"], fontsize=7)
    ax.set_yticks([0.25, 1.25, 2.25]); ax.set_yticklabels(["Q1", "Q2", "Q3"], fontsize=7); ax.set_zlabel("minutes")
    ax.view_init(28, -55); ax.set_title("3D clustered columns (synthetic)", fontweight="bold")
    save(fig, "3d_clustered_columns")


def d_3d_dependency_tiers():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(31)
    for tier in range(4):
        n = 5 - tier
        for i in range(n):
            x, y = i - n / 2, r.normal(0, 0.2); z = tier
            ax.scatter(x, y, z, s=260, color=plt.get_cmap("viridis")(tier / 3), edgecolor="k")
            if tier:
                ax.plot([x, x + r.choice([-0.5, 0.5])], [y, y], [z, z - 1], color="#999", lw=0.8)
    ax.set_zlabel("tier"); ax.set_axis_off(); ax.view_init(12, -60)
    ax.set_title("3D dependency tiers (layers depend downward)", fontweight="bold")
    save(fig, "3d_dependency_tiers")


def d_3d_cube_data_model():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    dims = ["Repo", "Package", "Metric"]; ax.set_xlim(0, 3); ax.set_ylim(0, 3); ax.set_zlim(0, 3)
    r = np.random.default_rng(5)
    for x in range(3):
        for y in range(3):
            for z in range(3):
                if r.random() < 0.55:
                    ax.bar3d(x + 0.1, y + 0.1, z + 0.1, 0.8, 0.8, 0.8, color=plt.get_cmap("Set3")((x * 9 + y * 3 + z) % 12), alpha=0.85, shade=True)
    ax.set_xlabel(dims[0]); ax.set_ylabel(dims[1]); ax.set_zlabel(dims[2]); ax.view_init(25, -55)
    ax.set_title("3D data cube: repo × package × metric", fontweight="bold")
    save(fig, "3d_data_cube")


# ------------------------------------------------------------------ v5 diagrams
def d_gan_architecture():
    fig, ax = canvas(12, 6, "GAN architecture: generator vs discriminator")
    box(ax, 0.3, 3.8, 2.6, 1.0, "Noise z ~ N(0,1)", "grey")
    box(ax, 3.6, 3.8, 2.6, 1.0, "Generator G", "red")
    box(ax, 6.9, 3.8, 2.6, 1.0, "Fake image", "yellow")
    box(ax, 6.9, 1.6, 2.6, 1.0, "Real image", "green")
    box(ax, 10.1, 2.7, 1.7, 1.0, "Discriminator D", "blue", 8)
    box(ax, 10.1, 4.9, 1.7, 0.8, "real / fake", "grey", 8)
    arrow(ax, (2.9, 4.3), (3.6, 4.3)); arrow(ax, (6.2, 4.3), (6.9, 4.3)); arrow(ax, (9.5, 4.3), (10.1, 3.4))
    arrow(ax, (9.5, 2.1), (10.1, 3.0)); arrow(ax, (10.95, 3.7), (10.95, 4.9))
    save(fig, "gan_architecture")


def d_autoencoder():
    fig, ax = canvas(12, 6, "Autoencoder: compress and reconstruct")
    layers = [("Input 784", 1.0, 4.5), ("Dense 128", 3.0, 3.2), ("Latent 32", 5.0, 1.8), ("Dense 128", 7.0, 3.2), ("Output 784", 9.0, 4.5)]
    for i, (t, x, h) in enumerate(layers):
        ax.add_patch(Rectangle((x, 3 - h / 2), 1.4, h, fc=C["purple"] if i == 2 else C["blue"], ec="k"))
        ax.text(x + 0.7, 0.8, t, ha="center", fontsize=8)
    for i in range(len(layers) - 1):
        arrow(ax, (layers[i][1] + 1.45, 3), (layers[i + 1][1] - 0.05, 3))
    ax.text(5.7, 5.2, "encoder", ha="center", fontsize=9); ax.text(3.7, 5.2, "", ha="center")
    ax.text(5.7, 5.5, "bottleneck", ha="center", fontsize=9, fontweight="bold")
    save(fig, "autoencoder_bottleneck")


def d_gnn_message_passing():
    fig, ax = canvas(10, 7, "Graph neural network: message passing")
    pos = {"A": (2, 5), "B": (5, 6), "C": (8, 5), "D": (5, 2.5), "E": (2, 1.5)}
    for a, b in [("A", "B"), ("B", "C"), ("B", "D"), ("D", "E"), ("A", "D")]:
        ax.annotate("", xy=pos[b], xytext=pos[a], arrowprops=dict(arrowstyle="-|>", color="#666", lw=1.2, shrinkA=18, shrinkB=18))
    for n, (x, y) in pos.items():
        ax.add_patch(Circle((x, y), 0.55, fc=C["yellow"], ec="k")); ax.text(x, y, n, ha="center", va="center", fontweight="bold")
    ax.text(5, 0.3, "each node aggregates neighbour messages, then updates its state", ha="center", fontsize=8)
    ax.set_xlim(0, 10); ax.set_ylim(0, 7)
    save(fig, "gnn_message_passing")


def d_reinforcement_loop():
    fig, ax = canvas(10, 6, "Reinforcement learning: agent–environment loop")
    box(ax, 0.5, 2.4, 3.2, 1.4, "Agent (policy π)", "blue")
    box(ax, 6.3, 2.4, 3.2, 1.4, "Environment", "green")
    arrow(ax, (3.7, 3.4), (6.3, 3.4), "action aₜ"); arrow(ax, (6.3, 2.8), (3.7, 2.8), "state sₜ₊₁, reward rₜ₊₁")
    ax.text(5, 5.0, "learn: update π to maximise expected return", ha="center", fontsize=9, fontweight="bold")
    save(fig, "rl_agent_environment")


def d_ci_matrix():
    fig, ax = plt.subplots(figsize=(8, 5)); ax.axis("off")
    os_ = ["ubuntu", "macos", "windows"]; py = ["3.10", "3.11", "3.12"]
    for i, o in enumerate(os_):
        for j, p_ in enumerate(py):
            ok = not (o == "windows" and p_ == "3.10")
            ax.add_patch(Rectangle((j, 2 - i), 0.95, 0.9, fc=C["green"] if ok else C["red"], ec="k"))
            ax.text(j + 0.47, 2 - i + 0.45, "pass" if ok else "skip", ha="center", va="center")
        ax.text(-0.1, 2 - i + 0.45, o, ha="right", va="center")
    for j, p_ in enumerate(py):
        ax.text(j + 0.47, 3.1, p_, ha="center", fontweight="bold")
    ax.set_xlim(-1, 3.2); ax.set_ylim(-0.2, 3.4); ax.set_title("CI test matrix (OS × Python)", fontweight="bold")
    save(fig, "ci_test_matrix")


def d_api_layers():
    fig, ax = canvas(12, 7, "Layered architecture: public API vs internals")
    layers = [("Public API  (keras.layers, keras.models)", "green"), ("Layer & model classes", "blue"),
              ("ops (backend-neutral numeric API)", "yellow"), ("backend adapter (TF / JAX / PyTorch)", "purple"), ("hardware (CPU / GPU / TPU)", "grey")]
    for i, (t, c) in enumerate(layers):
        box(ax, 1.0, 5.6 - i * 1.2, 10, 0.9, t, c, 9)
    ax.text(11.2, 6.1, "stable", fontsize=8, va="center"); ax.text(11.2, 0.9, "varies", fontsize=8, va="center")
    save(fig, "layered_api_architecture")


def d_event_storming():
    fig, ax = canvas(12, 6, "Event storming: notebook run")
    items = [("Repo zipped", "yellow"), ("Repo unpacked", "yellow"), ("Source scanned", "yellow"),
             ("Tables computed", "yellow"), ("Charts rendered", "yellow"), ("Bundle exported", "yellow")]
    for i, (t, c) in enumerate(items):
        box(ax, 0.3 + i * 2.0, 3.2, 1.8, 1.2, t, c, 8)
        if i: arrow(ax, (0.3 + i * 2.0 - 0.2, 3.8), (0.3 + i * 2.0, 3.8))
    ax.text(0.3, 5.0, "Command: run notebook", fontsize=8, color="#555")
    save(fig, "event_storming_timeline")


def d_3d_neural_layers_stack_colored():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(44)
    for i, n in enumerate([8, 16, 16, 4]):
        xs = r.uniform(-1, 1, n); ys = r.uniform(-1, 1, n)
        ax.scatter(xs, ys, np.full(n, i), s=120, c=plt.get_cmap("plasma")(i / 3), edgecolor="k")
    ax.set_zlabel("layer"); ax.set_axis_off(); ax.view_init(15, -60)
    ax.set_title("3D stacked neural layers (node count per layer)", fontweight="bold")
    save(fig, "3d_stacked_layers")


def d_3d_loss_bowl_wells():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(-2, 2, 120), np.linspace(-2, 2, 120))
    z = np.minimum((x - 1) ** 2 + y ** 2, (x + 1) ** 2 + (y - 1) ** 2) + 0.2
    ax.plot_surface(x, y, z, cmap="cividis", linewidth=0, alpha=0.9)
    ax.set_title("3D loss with two local minima", fontweight="bold"); ax.view_init(35, -50)
    save(fig, "3d_two_minima_loss")


def d_3d_sphere_embedding():
    fig = plt.figure(figsize=(8, 8)); ax = fig.add_subplot(projection="3d")
    u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
    ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#bbb", lw=0.4)
    r = np.random.default_rng(9); P = r.normal(size=(40, 3)); P /= np.linalg.norm(P, axis=1, keepdims=True)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=P[:, 2], cmap="coolwarm", s=40)
    ax.set_axis_off(); ax.set_title("Embeddings normalised on a 3D sphere", fontweight="bold")
    save(fig, "3d_embedding_sphere")


# ------------------------------------------------------------------ v6: more 3D diagrams
def _cuboid(ax, x, y, z, dx, dy, dz, color, alpha=0.85):
    v = np.array([[x, y, z], [x + dx, y, z], [x + dx, y + dy, z], [x, y + dy, z],
                  [x, y, z + dz], [x + dx, y, z + dz], [x + dx, y + dy, z + dz], [x, y + dy, z + dz]])
    faces = [[v[0], v[1], v[2], v[3]], [v[4], v[5], v[6], v[7]], [v[0], v[1], v[5], v[4]],
             [v[2], v[3], v[7], v[6]], [v[1], v[2], v[6], v[5]], [v[0], v[3], v[7], v[4]]]
    ax.add_collection3d(Poly3DCollection(faces, facecolors=color, edgecolors="#333", alpha=alpha, linewidths=0.4))


def d_3d_city_of_packages():
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(101)
    for i in range(6):
        for j in range(5):
            h = r.gamma(2, 1.2) + 0.3
            _cuboid(ax, i, j, 0, 0.8, 0.8, h, plt.get_cmap("tab20")((i * 5 + j) % 20))
    ax.set_xlim(0, 6); ax.set_ylim(0, 5); ax.set_zlim(0, 6); ax.set_axis_off(); ax.view_init(35, -55)
    ax.set_title("3D code city: building height = LOC (synthetic)", fontweight="bold")
    save(fig, "3d_code_city")


def d_3d_exploded_architecture():
    fig = plt.figure(figsize=(9, 9)); ax = fig.add_subplot(projection="3d")
    names = ["Application", "Model API", "Layers & ops", "Backend", "Hardware"]
    cols = ["#eeeeee", "#cfe8ff", "#ffd6d6", "#e9c8ff", "#d8f3dc"]
    for i, (n, c) in enumerate(zip(names, cols)):
        _cuboid(ax, 0, 0, i * 1.6, 4, 3, 0.5, c, 0.9)
        ax.text(2, 1.5, i * 1.6 + 0.8, n, ha="center", fontsize=8)
    ax.set_xlim(0, 4); ax.set_ylim(0, 3); ax.set_zlim(0, 8); ax.set_axis_off(); ax.view_init(18, -60)
    ax.set_title("3D exploded layer diagram", fontweight="bold")
    save(fig, "3d_exploded_layers")


def d_3d_pipeline_tubes():
    fig = plt.figure(figsize=(11, 6)); ax = fig.add_subplot(projection="3d")
    stages = ["tokenize", "embed", "encode", "pool", "classify"]
    t = np.linspace(0, 2 * np.pi, 40)
    for i, n in enumerate(stages):
        x = np.full_like(t, i * 1.5); y = np.cos(t) * 0.6; z = np.sin(t) * 0.6
        ax.plot(x, y, z, color=plt.get_cmap("plasma")(i / 4), lw=2)
        ax.text(i * 1.5, 0, 1.0, n, ha="center", fontsize=8)
        if i:
            for k in range(0, 40, 8):
                ax.plot([(i - 1) * 1.5, i * 1.5], [y[k], y[k]], [z[k], z[k]], color="#bbb", lw=0.6)
    ax.set_axis_off(); ax.view_init(18, -70); ax.set_title("3D pipeline of rings (stage = ring)", fontweight="bold")
    save(fig, "3d_pipeline_rings")


def d_3d_bar_heights_heatmap():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(55); M = r.gamma(2, 2, (6, 8))
    xx, yy = np.meshgrid(np.arange(8), np.arange(6))
    cm = plt.get_cmap("inferno")(M / M.max())
    ax.bar3d(xx.ravel(), yy.ravel(), 0, 0.8, 0.8, M.ravel(), color=cm.reshape(-1, 4), shade=True)
    ax.set_xlabel("feature"); ax.set_ylabel("epoch"); ax.set_zlabel("value"); ax.view_init(30, -60)
    ax.set_title("3D bar heatmap (colour and height = value)", fontweight="bold")
    save(fig, "3d_bar_heatmap")


def d_3d_scatter_clusters():
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(66)
    for k, c in enumerate(centers := [(-2, 0, 0), (2, 1, 0), (0, -2, 2)]):
        P = r.normal(c, 0.6, (120, 3))
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=14, color=["#d00000", "#1d70b8", "#2a9d8f"][k], alpha=0.7, label=f"cluster {k+1}")
    ax.legend(); ax.view_init(20, -55); ax.set_title("3D k-means style clusters (synthetic)", fontweight="bold")
    save(fig, "3d_clusters_scatter")


def d_3d_vector_field_flow():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    x, y, z = np.meshgrid(np.linspace(-1, 1, 4), np.linspace(-1, 1, 4), np.linspace(-1, 1, 4))
    u, v, w = -y, x, 0.3 * np.ones_like(z)
    ax.quiver(x, y, z, u, v, w, length=0.25, normalize=True, color="#6a4c93")
    ax.set_title("3D rotational vector field", fontweight="bold"); ax.view_init(25, -60)
    save(fig, "3d_vector_field")


def d_3d_cone_attention():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    t = np.linspace(0, 2 * np.pi, 40); h = np.linspace(0, 3, 20); T, H = np.meshgrid(t, h)
    R = 1.2 * (1 - H / 3)
    ax.plot_surface(R * np.cos(T), R * np.sin(T), H, cmap="YlOrRd", alpha=0.85, linewidth=0)
    ax.set_title("3D cone: attention narrows over layers (illustrative)", fontweight="bold"); ax.set_axis_off(); ax.view_init(15, -60)
    save(fig, "3d_attention_cone")


def d_3d_torus_cycle():
    fig = plt.figure(figsize=(8, 8)); ax = fig.add_subplot(projection="3d")
    u, v = np.mgrid[0:2 * np.pi:60j, 0:2 * np.pi:30j]
    R, r = 2, 0.6
    ax.plot_surface((R + r * np.cos(v)) * np.cos(u), (R + r * np.cos(v)) * np.sin(u), r * np.sin(v), cmap="cool", alpha=0.85, linewidth=0)
    ax.set_title("3D torus: iterative training loop (illustrative)", fontweight="bold"); ax.set_axis_off(); ax.view_init(35, -60)
    save(fig, "3d_training_torus")


def d_3d_stacked_bar_timeline():
    fig = plt.figure(figsize=(11, 7)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(77); cats = ["data", "train", "eval", "deploy"]
    for yi, year in enumerate([2022, 2023, 2024, 2025]):
        bottom = 0
        for ci, c in enumerate(cats):
            v = r.uniform(1, 4)
            ax.bar3d(ci, yi, bottom, 0.6, 0.6, v, color=plt.get_cmap("Set2")(ci), alpha=0.9)
            bottom += v
    ax.set_xticks(np.arange(4) + 0.3); ax.set_xticklabels(cats); ax.set_yticks(np.arange(4) + 0.3); ax.set_yticklabels([2022, 2023, 2024, 2025])
    ax.set_zlabel("hours"); ax.view_init(28, -55); ax.set_title("3D stacked bars: hours per stage per year (synthetic)", fontweight="bold")
    save(fig, "3d_stacked_timeline")


def d_3d_knowledge_graph():
    fig = plt.figure(figsize=(10, 8)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(88)
    names = ["Keras", "KerasNLP", "Layers", "Models", "Tokenizers", "Ops", "Backend", "Tests", "Docs"]
    P = r.normal(size=(len(names), 3)) * 2.5
    for _ in range(14):
        i, j = r.choice(len(names), 2, replace=False)
        ax.plot(*zip(P[i], P[j]), color="#999", lw=0.8)
    for i, n in enumerate(names):
        ax.scatter(*P[i], s=260, color=plt.get_cmap("Set3")(i), edgecolor="k")
        ax.text(*(P[i] + 0.3), n, fontsize=8)
    ax.set_axis_off(); ax.view_init(18, -60); ax.set_title("3D knowledge graph (synthetic layout)", fontweight="bold")
    save(fig, "3d_knowledge_graph")


# ------------------------------------------------------------------ v7 diagrams
def d_sankey_model_flow():
    fig, ax = canvas(12, 7, "Sankey: where training time goes")
    L = [("Data loading", 30, 0), ("Forward", 40, 0), ("Backward", 35, 0), ("Eval", 15, 0)]
    R = [("GPU compute", 0, 0), ("CPU idle", 0, 0), ("I/O wait", 0, 0)]
    flows = [(0, 0, 20), (0, 1, 10), (1, 0, 40), (2, 0, 25), (2, 1, 10), (3, 2, 15)]
    ly = [6.0 - i * 1.4 for i in range(len(L))]; ry = [5.5, 3.6, 1.7]
    for i, (n, v, _) in enumerate(L):
        ax.add_patch(Rectangle((1.0, ly[i] - v / 40), 0.3, v / 20, color="#444"))
        ax.text(0.9, ly[i], n, ha="right", va="center", fontsize=8)
    for j, (n, _, _) in enumerate(R):
        ax.add_patch(Rectangle((8.7, ry[j] - 1.0), 0.3, 2.0, color=C["blue"]))
        ax.text(9.1, ry[j], n, va="center", fontsize=8)
    for k, (i, j, v) in enumerate(flows):
        xs = np.linspace(1.3, 8.7, 40); t = (xs - 1.3) / 7.4; sm = 3 * t ** 2 - 2 * t ** 3
        y0 = ly[i] - 0.3 + k * 0.1; y1 = ry[j] - 0.3 + k * 0.1
        top = y0 + (y1 - y0) * sm; bot = top - v / 40
        ax.add_patch(Polygon(np.column_stack([np.r_[xs, xs[::-1]], np.r_[top, bot[::-1]]]), closed=True, color="#e76f51", alpha=0.35))
    ax.set_xlim(-2, 11); ax.set_ylim(0, 7.2); ax.axis("off")
    save(fig, "sankey_training_time")


def d_bpe_vocab_growth():
    fig, ax = plt.subplots(figsize=(9, 5))
    merges = np.arange(0, 1001, 50); vocab = 256 + merges; ratio = 1 + 0.6 * (1 - np.exp(-merges / 300))
    ax.plot(merges, vocab, "o-", color=BLUE, label="vocabulary size")
    ax2 = ax.twinx(); ax2.plot(merges, ratio, "s--", color=RED, label="compression ratio")
    ax.set_xlabel("merge operations"); ax.set_ylabel("vocab size"); ax2.set_ylabel("chars per token (relative)")
    ax.set_title("BPE: vocabulary and compression vs merges (illustrative)", fontweight="bold")
    save(fig, "bpe_vocab_growth")


def d_softmax_entropy_curve():
    p = np.linspace(0.001, 0.999, 300); H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    fig, ax = plt.subplots(figsize=(8, 4.5)); ax.plot(p, H, color=RED, lw=2.5)
    ax.axvline(0.5, ls="--", color="grey"); ax.set_xlabel("p(class 1)"); ax.set_ylabel("entropy (bits)")
    ax.set_title("Binary entropy: uncertainty peaks at p = 0.5", fontweight="bold")
    save(fig, "entropy_curve")


def d_residual_block():
    fig, ax = canvas(9, 8, "Residual (skip) connection block")
    box(ax, 3.0, 6.5, 3.0, 0.8, "input x", "grey")
    box(ax, 3.0, 5.0, 3.0, 0.8, "Conv → BN → ReLU", "blue")
    box(ax, 3.0, 3.5, 3.0, 0.8, "Conv → BN", "blue")
    ax.add_patch(Circle((4.5, 2.4), 0.35, fc=C["yellow"], ec="k")); ax.text(4.5, 2.4, "+", ha="center", va="center", fontsize=14)
    box(ax, 3.0, 1.0, 3.0, 0.8, "ReLU → output", "green")
    arrow(ax, (4.5, 6.5), (4.5, 5.8)); arrow(ax, (4.5, 5.0), (4.5, 4.3)); arrow(ax, (4.5, 3.5), (4.5, 2.75)); arrow(ax, (4.5, 2.05), (4.5, 1.8))
    ax.plot([3.0, 1.2, 1.2, 4.15], [6.9, 6.9, 2.4, 2.4], color="#d00000", lw=1.5, ls="--")
    ax.text(0.9, 4.6, "identity skip", rotation=90, color="#d00000", fontsize=9)
    save(fig, "residual_block")


def d_inception_module():
    fig, ax = canvas(12, 6, "Inception-style parallel module")
    box(ax, 0.3, 2.5, 2.0, 1.0, "input", "grey")
    branches = [("1×1", "blue"), ("3×3", "yellow"), ("5×5", "purple"), ("pool 3×3", "red")]
    for i, (t, c) in enumerate(branches):
        y = 4.8 - i * 1.2
        arrow(ax, (2.3, 3.0), (3.2, y + 0.3))
        box(ax, 3.2, y, 2.2, 0.7, t, c, 9)
        arrow(ax, (5.4, y + 0.35), (7.0, 3.0))
    box(ax, 7.0, 2.5, 2.2, 1.0, "concat", "green")
    box(ax, 9.8, 2.5, 1.9, 1.0, "output", "grey")
    arrow(ax, (9.2, 3.0), (9.8, 3.0))
    save(fig, "inception_parallel_module")


def d_grouped_bars_model_size():
    names = ["MLP", "CNN", "LSTM", "BERT-tiny", "GPT-2 small"]; params = [0.1, 0.9, 0.5, 4.4, 124]
    fig, ax = plt.subplots(figsize=(10, 5.5)); ax.barh(names, params, color=[BLUE, BLUE, BLUE, RED, RED])
    ax.set_xscale("log"); ax.set_xlabel("parameters (millions, log scale, illustrative)")
    for i, v in enumerate(params): ax.text(v, i, f" {v}M", va="center")
    ax.set_title("Model size comparison (approximate)", fontweight="bold")
    save(fig, "model_size_comparison")


def d_hierarchical_treemap_3d():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(202)
    for i in range(4):
        for j in range(4):
            h = r.uniform(0.5, 3)
            _cuboid(ax, i, j, 0, 0.9, 0.9, h, plt.get_cmap("Paired")((i * 4 + j) % 12), 0.9)
    ax.set_axis_off(); ax.view_init(40, -50); ax.set_title("3D block treemap (height = value, synthetic)", fontweight="bold")
    save(fig, "3d_block_treemap")


def d_3d_parametric_helix_pair():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    t = np.linspace(0, 4 * np.pi, 300)
    ax.plot(np.cos(t), np.sin(t), t / 4, color=RED, lw=2.5, label="strand A")
    ax.plot(np.cos(t + np.pi), np.sin(t + np.pi), t / 4, color=BLUE, lw=2.5, label="strand B")
    for k in range(0, 300, 25):
        ax.plot([np.cos(t[k]), np.cos(t[k] + np.pi)], [np.sin(t[k]), np.sin(t[k] + np.pi)], [t[k] / 4] * 2, color="#777", lw=1)
    ax.legend(); ax.set_axis_off(); ax.view_init(20, -60)
    ax.set_title("3D double helix: paired representations (illustrative)", fontweight="bold")
    save(fig, "3d_double_helix")


def d_3d_error_surface_convergence():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    epochs = np.arange(1, 31); lr = np.array([1e-4, 1e-3, 1e-2])
    E, L = np.meshgrid(epochs, np.log10(lr))
    Z = 2.0 * np.exp(-E / (6 * (1 + (L + 3) ** 2 / 2))) + 0.1
    ax.plot_surface(E, L, Z, cmap="RdYlGn_r", alpha=0.9, linewidth=0)
    ax.set_xlabel("epoch"); ax.set_ylabel("log10 lr"); ax.set_zlabel("loss"); ax.view_init(30, -60)
    ax.set_title("3D loss surface across learning rates (illustrative)", fontweight="bold")
    save(fig, "3d_lr_loss_surface")


def d_3d_confusion_bars():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    M = np.array([[50, 3, 2], [4, 45, 6], [1, 5, 52]])
    xx, yy = np.meshgrid(range(3), range(3), indexing="ij")
    ax.bar3d(xx.ravel(), yy.ravel(), 0, 0.6, 0.6, M.ravel(), color=plt.get_cmap("Blues")(M.ravel() / M.max()), shade=True)
    ax.set_xticks(np.arange(3) + 0.3); ax.set_xticklabels(["cat", "dog", "bird"])
    ax.set_yticks(np.arange(3) + 0.3); ax.set_yticklabels(["cat", "dog", "bird"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_zlabel("count"); ax.view_init(30, -55)
    ax.set_title("3D confusion matrix (illustrative)", fontweight="bold")
    save(fig, "3d_confusion_matrix")


def d_3d_manifold_swiss_roll():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(303); t = 1.5 * np.pi * (1 + 2 * r.random(800)); h = 21 * r.random(800)
    ax.scatter(t * np.cos(t), h, t * np.sin(t), c=t, cmap="viridis", s=8)
    ax.set_title("3D swiss-roll manifold (illustrative)", fontweight="bold"); ax.view_init(15, -60)
    save(fig, "3d_swiss_roll")


# ------------------------------------------------------------------ v8 diagrams
def d_language_status_map():
    langs = [("Python", "measured"), ("Java", "measured"), ("C++", "measured"), ("JavaScript", "measured"),
             ("C", "measured"), ("Perl", "measured"), ("Rust", "source only"), ("Dart", "source only"),
             ("Go", "source only"), ("Kotlin", "source only"), ("Ruby", "source only")]
    fig, ax = canvas(12, 8, "Polyglot benchmark: language status")
    for i, (n, st) in enumerate(langs):
        col, row = i % 2, i // 2
        x, y = 0.5 + col * 6, 6.5 - row * 1.15
        box(ax, x, y, 2.6, 0.8, n, "green" if st == "measured" else "yellow", 10)
        ax.text(x + 2.8, y + 0.4, st, va="center", fontsize=9, color="#444")
    save(fig, "language_status_map")


def d_3d_language_landscape():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    langs = ["Python", "Java", "C++", "JavaScript", "C", "Perl", "Rust", "Dart", "Go", "Kotlin", "Ruby"]
    r = np.random.default_rng(404)
    for i, n in enumerate(langs):
        x, y = i % 4, i // 4
        h = [1.7, 1.65, 0.79, 0.34, 0.22, 0.97, 0, 0, 0, 0, 0][i]
        ax.bar3d(x, y, 0, 0.6, 0.6, max(h, 0.05), color="#6fbf73" if h else "#e9c46a", alpha=0.9)
        ax.text(x + 0.3, y + 0.3, max(h, 0.05) + 0.1, n, ha="center", fontsize=7)
    ax.set_zlabel("wall s (0 = not measured)"); ax.set_axis_off(); ax.view_init(30, -55)
    ax.set_title("3D language landscape: measured vs pending", fontweight="bold")
    save(fig, "3d_language_landscape")


def d_3d_compile_pipeline():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    stages = ["source", "parse", "IR", "optimise", "machine code"]
    for i, n in enumerate(stages):
        _cuboid(ax, i * 1.4, 0, 0, 1.0, 1.0, 0.5 + i * 0.3, plt.get_cmap("Blues")(0.3 + i * 0.15), 0.9)
        ax.text(i * 1.4 + 0.5, 0.5, 0.9 + i * 0.3, n, ha="center", fontsize=8)
    ax.set_axis_off(); ax.view_init(22, -60); ax.set_title("3D compiler pipeline (stacked stages)", fontweight="bold")
    save(fig, "3d_compile_pipeline")


def d_3d_memory_hierarchy():
    fig = plt.figure(figsize=(8, 8)); ax = fig.add_subplot(projection="3d")
    levels = [("registers", 0.4, 0.4, 0.4, "#e63946"), ("L1", 0.8, 0.8, 0.8, "#f4a261"), ("L2", 1.4, 1.4, 1.4, "#e9c46a"),
              ("RAM", 2.2, 2.2, 2.2, "#2a9d8f"), ("disk", 3.2, 3.2, 3.2, "#1d70b8")]
    for i, (n, dx, dy, dz, c) in enumerate(levels):
        _cuboid(ax, 1.5 - dx / 2, 1.5 - dy / 2, i * 1.1, dx, dy, 0.8, c, 0.85)
        ax.text(1.5, 1.5 + 2.0, i * 1.1 + 0.4, n, fontsize=8)
    ax.set_axis_off(); ax.view_init(18, -60); ax.set_title("3D memory hierarchy (size grows, speed falls)", fontweight="bold")
    save(fig, "3d_memory_hierarchy")


def d_3d_thread_pool():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(505)
    for th in range(4):
        t = np.linspace(0, 6, 60)
        x = t; y = np.full_like(t, th); z = np.cumsum(r.random(60) * (r.random(60) > 0.3))
        ax.plot(x, y, z, lw=2, color=plt.get_cmap("tab10")(th), label=f"worker {th}")
    ax.set_xlabel("time"); ax.set_ylabel("thread"); ax.set_zlabel("tasks done"); ax.legend(fontsize=7)
    ax.view_init(25, -60); ax.set_title("3D thread timelines (synthetic)", fontweight="bold")
    save(fig, "3d_thread_timelines")


def d_3d_tensor_slices():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(606)
    for k in range(5):
        X, Y = np.meshgrid(np.arange(6), np.arange(6))
        Z = np.full_like(X, k * 2.0, dtype=float)
        ax.plot_surface(X, Y, Z, color=plt.get_cmap("Pastel1")(k), alpha=0.55, linewidth=0.2, edgecolor="#888")
    ax.set_xlabel("width"); ax.set_ylabel("height"); ax.set_zlabel("channel"); ax.view_init(25, -55)
    ax.set_title("3D tensor as stacked feature-map slices", fontweight="bold")
    save(fig, "3d_tensor_slices")


def d_3d_git_history():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    for b, (c, off) in enumerate([("#d00000", 0), ("#1d70b8", 2), ("#2a9d8f", 4)]):
        t = np.arange(8)
        ax.plot(t, np.full_like(t, off, dtype=float), np.zeros_like(t, dtype=float), color=c, lw=2.5)
        ax.scatter(t, np.full_like(t, off, dtype=float), np.zeros_like(t, dtype=float), color=c, s=60, edgecolor="k")
    ax.plot([2, 2], [0, 2], [0, 0], "k--"); ax.plot([5, 5], [2, 4], [0, 0], "k--")
    ax.set_yticks([0, 2, 4]); ax.set_yticklabels(["main", "feature/a", "feature/b"]); ax.set_zticks([])
    ax.view_init(70, -90); ax.set_title("3D git history (commits as dots)", fontweight="bold")
    save(fig, "3d_git_history")


def d_3d_cost_surface():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    b, n = np.meshgrid(np.linspace(8, 512, 60), np.linspace(1, 24, 60))
    cost = (1 / np.sqrt(b)) * 20 + 0.4 * n + 0.001 * b * n
    ax.plot_surface(np.log2(b), n, cost, cmap="coolwarm", linewidth=0, alpha=0.9)
    ax.set_xlabel("log2 batch size"); ax.set_ylabel("layers"); ax.set_zlabel("cost (illustrative)")
    ax.view_init(30, -55); ax.set_title("3D cost surface: batch size vs depth (illustrative)", fontweight="bold")
    save(fig, "3d_cost_surface")


def d_3d_cluster_nodes():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(707); n = 12
    P = np.column_stack([np.cos(np.linspace(0, 2 * np.pi, n, endpoint=False)) * 3,
                         np.sin(np.linspace(0, 2 * np.pi, n, endpoint=False)) * 3, r.uniform(0, 2, n)])
    for i in range(n):
        for j in range(i + 1, n):
            if r.random() < 0.3:
                ax.plot(*zip(P[i], P[j]), color="#aaa", lw=0.8)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=260, c=P[:, 2], cmap="viridis", edgecolor="k")
    ax.set_axis_off(); ax.view_init(25, -60); ax.set_title("3D compute cluster: nodes and links (synthetic)", fontweight="bold")
    save(fig, "3d_cluster_nodes")


# ------------------------------------------------------------------ v9 diagrams
def d_pipeline_ci_cd_detailed():
    fig, ax = canvas(13, 6, "CI/CD with gates and rollback")
    st = [("Commit", "grey"), ("Lint", "blue"), ("Test", "yellow"), ("Build", "purple"), ("Stage", "blue"), ("Approve?", "red"), ("Prod", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 1.85, 3.2, 1.5, 1.1, t, c, 9)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 1.85 + 1.5, 3.75), (0.2 + (i + 1) * 1.85, 3.75))
    box(ax, 10.5, 0.8, 2.2, 0.9, "Rollback", "red", 9)
    arrow(ax, (11.6, 3.2), (11.6, 1.7), "fail")
    save(fig, "cicd_gates_rollback")


def d_erd_notebook_outputs():
    fig, ax = canvas(12, 6, "Output files and how they relate")
    items = [("repo_comparison.csv", 0.5, 4.5), ("language_comparison.csv", 4.0, 4.5), ("package_comparison.csv", 7.5, 4.5),
             ("polyglot_comparison.csv", 0.5, 1.5), ("third_party_libs.csv", 4.0, 1.5), ("quality_comparison.csv", 7.5, 1.5)]
    for t, x, y in items:
        box(ax, x, y, 3.2, 0.8, t, "yellow", 8)
    box(ax, 4.0, 3.0 - 0.1, 3.2, 0.7, "generate_charts.py", "green", 9)
    for t, x, y in items:
        arrow(ax, (x + 1.6, y + (0 if y < 3 else 0.8)), (5.6, 3.6 if y > 3 else 2.8), style="-|>")
    save(fig, "output_file_relations")


def d_release_branching():
    fig, ax = canvas(12, 6, "Release branching model")
    lanes = {"main": 4.8, "release/1.0": 3.2, "hotfix/1.0.1": 1.6}
    for n, y in lanes.items():
        ax.plot([0.5, 11], [y, y], color="#999", lw=1.5); ax.text(0.2, y, n, ha="right", va="center", fontsize=9)
    for x in [1.5, 4, 7, 9.5]: ax.scatter(x, 4.8, s=110, color=RED, zorder=3, ec="k")
    for x in [4.5, 7.5]: ax.scatter(x, 3.2, s=100, color=BLUE, zorder=3, ec="k")
    ax.scatter(8.2, 1.6, s=100, color="#2a9d8f", zorder=3, ec="k")
    ax.plot([4, 4.5], [4.8, 3.2], color="#555"); ax.plot([7.5, 8.2], [3.2, 1.6], color="#555"); ax.plot([8.2, 9.5], [1.6, 4.8], color="#555")
    ax.set_ylim(0.8, 5.5); ax.axis("off"); ax.set_title("Release branching (main, release, hotfix)", fontweight="bold")
    save(fig, "release_branching")


def d_user_journey():
    fig, ax = plt.subplots(figsize=(12, 4.5))
    steps = ["Open README", "Install", "Run charts", "Open gallery", "Pick chart", "Reuse in report"]
    score = [4, 3, 5, 5, 4, 5]
    ax.plot(range(len(steps)), score, "o-", color=BLUE, lw=2.5, ms=10)
    for i, (s_, v) in enumerate(zip(steps, score)):
        ax.text(i, v + 0.25, s_, ha="center", fontsize=9)
    ax.set_ylim(1, 6.5); ax.set_xticks([]); ax.set_ylabel("ease (1-5)")
    ax.set_title("User journey map (illustrative)", fontweight="bold")
    save(fig, "user_journey_map")


def d_3d_user_persona_bars():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    personas = ["student", "researcher", "engineer"]; skills = ["Python", "ML", "viz"]
    vals = np.array([[3, 2, 1], [4, 5, 3], [5, 4, 4]])
    for i in range(3):
        for j in range(3):
            ax.bar3d(i, j, 0, 0.6, 0.6, vals[i, j], color=plt.get_cmap("Set2")(j), alpha=0.9)
    ax.set_xticks(np.arange(3) + 0.3); ax.set_xticklabels(personas, fontsize=8)
    ax.set_yticks(np.arange(3) + 0.3); ax.set_yticklabels(skills, fontsize=8); ax.set_zlabel("level")
    ax.view_init(28, -55); ax.set_title("3D persona skill bars (illustrative)", fontweight="bold")
    save(fig, "3d_persona_skills")


def d_3d_sensor_grid_surface():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(0, 10, 50), np.linspace(0, 10, 50))
    z = 2 + np.sin(x) * np.cos(y) + 0.3 * np.random.default_rng(1).normal(size=x.shape)
    ax.plot_surface(x, y, z, cmap="ocean", linewidth=0, alpha=0.9)
    ax.set_title("3D sensor grid surface (synthetic)", fontweight="bold"); ax.view_init(35, -60)
    save(fig, "3d_sensor_surface")


def d_3d_star_schema():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    ax.scatter(0, 0, 0, s=700, color="#e9c46a", edgecolor="k"); ax.text(0, 0, 0.5, "fact_runs", ha="center", fontweight="bold")
    dims = [("dim_repo", 2, 0, 0), ("dim_language", -2, 0, 0), ("dim_package", 0, 2, 0), ("dim_date", 0, -2, 0), ("dim_backend", 0, 0, 2)]
    for n, x, y, z in dims:
        ax.plot([0, x], [0, y], [0, z], color="#888")
        ax.scatter(x, y, z, s=300, color="#1d70b8", edgecolor="k"); ax.text(x, y, z + 0.4, n, ha="center", fontsize=8)
    ax.set_axis_off(); ax.view_init(20, -60); ax.set_title("3D star schema (fact table + dimensions)", fontweight="bold")
    save(fig, "3d_star_schema")


def d_3d_pareto_front():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(909); P = r.uniform(0, 1, (150, 3))
    dom = np.array([not np.any(np.all(P >= p, axis=1) & np.any(P > p, axis=1)) for p in P])
    ax.scatter(*P[~dom].T, s=12, color="#bbb", label="dominated")
    ax.scatter(*P[dom].T, s=60, color=RED, edgecolor="k", label="Pareto front")
    ax.set_xlabel("speed"); ax.set_ylabel("accuracy"); ax.set_zlabel("size"); ax.legend(); ax.view_init(25, -55)
    ax.set_title("3D Pareto front (speed, accuracy, size)", fontweight="bold")
    save(fig, "3d_pareto_front")


def d_3d_timeline_ribbon():
    fig = plt.figure(figsize=(11, 6)); ax = fig.add_subplot(projection="3d")
    years = np.arange(2015, 2027); vals = np.abs(np.sin(np.arange(12) / 2)) * 5 + 1
    for i, (y, v) in enumerate(zip(years, vals)):
        _cuboid(ax, i * 0.9, 0, 0, 0.6, 1.2, v, plt.get_cmap("viridis")(i / 12), 0.9)
        ax.text(i * 0.9 + 0.3, -0.5, 0, str(y), fontsize=7, ha="center")
    ax.set_axis_off(); ax.view_init(30, -65); ax.set_title("3D timeline ribbon (illustrative)", fontweight="bold")
    save(fig, "3d_timeline_ribbon")


def d_3d_hexagon_tiles():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(1212)
    for i in range(5):
        for j in range(5):
            cx = i * 1.5 + (j % 2) * 0.75; cy = j * 1.3
            t = np.linspace(0, 2 * np.pi, 7)
            h = r.uniform(0.2, 2.2)
            xs = cx + 0.7 * np.cos(t); ys = cy + 0.7 * np.sin(t)
            verts = [list(zip(xs, ys, np.zeros(7)))[:-1] + list(zip(xs, ys, np.full(7, h)))[:-1]]
            ax.add_collection3d(Poly3DCollection([list(zip(xs[:-1], ys[:-1], np.full(6, h)))], facecolors=plt.get_cmap("YlGnBu")(h / 2.2), edgecolors="#333", alpha=0.9))
            ax.plot(xs, ys, np.full(7, h), color="#333", lw=0.5)
    ax.set_axis_off(); ax.view_init(45, -60); ax.set_title("3D hexagon tiles (height = value, synthetic)", fontweight="bold")
    save(fig, "3d_hex_tiles")


# ------------------------------------------------------------------ v10 diagrams
def d_ml_lifecycle_cycle():
    fig, ax = canvas(10, 8, "ML lifecycle cycle")
    names = ["Problem", "Data", "Features", "Model", "Evaluate", "Deploy", "Monitor"]
    th = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, len(names), endpoint=False)
    for i, n in enumerate(names):
        x, y = 5 + 3.1 * np.cos(th[i]), 4 + 2.7 * np.sin(th[i])
        box(ax, x - 0.9, y - 0.35, 1.8, 0.7, n, ["blue", "grey", "yellow", "purple", "green", "red", "blue"][i], 9)
    ax.text(5, 4, "ML\nlifecycle", ha="center", va="center", fontsize=11, fontweight="bold")
    save(fig, "ml_lifecycle_cycle")


def d_hyperparameter_tree():
    fig, ax = canvas(12, 7, "Hyperparameter search space")
    box(ax, 4.5, 6.0, 3, 0.7, "Search space", "yellow", 10)
    cats = [("learning rate", 0.8, ["1e-4", "1e-3", "1e-2"]), ("batch size", 4.0, ["16", "32", "64"]), ("dropout", 7.2, ["0.1", "0.3", "0.5"]), ("layers", 10.0, ["2", "4", "6"])]
    for n, x, vals in cats:
        box(ax, x, 3.9, 1.9, 0.7, n, "blue", 8); ax.plot([6, x + 0.95], [6.0, 4.6], color="#666")
        for k, v in enumerate(vals):
            box(ax, x, 2.3 - k * 0.8, 1.9, 0.55, v, "grey", 8); ax.plot([x + 0.95, x + 0.95], [3.9, 2.85 - k * 0.8], color="#999")
    ax.set_ylim(0, 7); save(fig, "hyperparameter_search_tree")


def d_inference_timeline():
    fig, ax = plt.subplots(figsize=(12, 3.8)); ax.axis("off")
    stages = [("tokenize", 0.8), ("embed", 0.6), ("encoder ×12", 4.5), ("pool", 0.4), ("head", 0.6), ("decode", 1.4)]
    x = 0
    for n, d in stages:
        ax.add_patch(Rectangle((x, 0.5), d, 1.0, fc=plt.get_cmap("Set3")(stages.index((n, d)) % 12), ec="k"))
        ax.text(x + d / 2, 1.0, n, ha="center", va="center", fontsize=8); x += d
    ax.set_xlim(-0.2, x + 0.2); ax.set_ylim(0, 2); ax.set_title("Inference time budget per request (illustrative)", fontweight="bold")
    save(fig, "inference_time_budget")


def d_quantization_levels():
    x = np.linspace(-1, 1, 500); fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(x, np.tanh(2 * x), color="#333", lw=2, label="float32")
    for bits, c in [(4, RED), (8, BLUE)]:
        lv = 2 ** bits; q = np.round((np.tanh(2 * x) + 1) / 2 * (lv - 1)) / (lv - 1) * 2 - 1
        ax.step(x, q, color=c, lw=1.5, label=f"{bits}-bit")
    ax.legend(); ax.set_title("Quantization: fewer levels, coarser steps", fontweight="bold")
    save(fig, "quantization_steps")


def d_distributed_training():
    fig, ax = canvas(12, 6, "Data-parallel distributed training")
    box(ax, 4.6, 4.6, 2.8, 0.9, "Parameter server / all-reduce", "purple", 9)
    for i in range(4):
        x = 0.4 + i * 3.0
        box(ax, x, 2.0, 2.4, 1.0, f"GPU {i}\nbatch shard {i}", "blue", 8)
        ax.annotate("", xy=(6, 4.6), xytext=(x + 1.2, 3.0), arrowprops=dict(arrowstyle="<|-|>", lw=1.1))
    ax.text(6, 0.9, "each GPU computes gradients; they are averaged and every replica updates", ha="center", fontsize=8)
    save(fig, "distributed_data_parallel")


def d_3d_gpu_sm_grid():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(1313)
    for i in range(6):
        for j in range(6):
            load = r.uniform(0.1, 1.0)
            _cuboid(ax, i, j, 0, 0.85, 0.85, load * 2.5, plt.get_cmap("hot")(load), 0.9)
    ax.set_axis_off(); ax.view_init(40, -55); ax.set_title("3D GPU streaming-multiprocessor load (synthetic)", fontweight="bold")
    save(fig, "3d_gpu_sm_load")


def d_3d_loss_valley_walk():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(-2, 2, 120), np.linspace(-2, 2, 120)); z = 0.5 * x ** 2 + 2 * y ** 2
    ax.plot_surface(x, y, z, cmap="Blues", alpha=0.8, linewidth=0)
    t = np.linspace(0, 1, 30); px = 1.8 * (1 - t) ** 2 - 0.2 * t; py = 1.2 * (1 - t) ** 1.5 * np.sin(4 * t)
    ax.plot(px, py, 0.5 * px ** 2 + 2 * py ** 2 + 0.05, "r-o", ms=3, lw=2)
    ax.set_title("3D valley walk: descent with oscillation", fontweight="bold"); ax.view_init(40, -60)
    save(fig, "3d_valley_walk")


def d_3d_embedding_space_clusters():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(1414)
    labels = ["sports", "finance", "science"]; cols = ["#e63946", "#1d70b8", "#2a9d8f"]
    for k, (c, col) in enumerate(zip([(-2, 0, 0), (2, 0, 1), (0, 2.5, -1)], cols)):
        P = r.normal(c, 0.5, (80, 3)); ax.scatter(*P.T, s=15, color=col, label=labels[k])
    ax.legend(); ax.set_title("3D document-embedding clusters (synthetic)", fontweight="bold"); ax.view_init(20, -55)
    save(fig, "3d_embedding_clusters")


def d_3d_bayes_posterior():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    a, b = np.meshgrid(np.linspace(0, 1, 80), np.linspace(0, 1, 80))
    post = np.exp(-((a - 0.6) ** 2 + (b - 0.4) ** 2) / 0.02)
    ax.plot_surface(a, b, post, cmap="magma", linewidth=0, alpha=0.9)
    ax.set_xlabel("theta 1"); ax.set_ylabel("theta 2"); ax.set_zlabel("posterior"); ax.view_init(35, -55)
    ax.set_title("3D Bayesian posterior (illustrative)", fontweight="bold")
    save(fig, "3d_bayes_posterior")


def d_3d_moe_routing():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    ax.scatter(0, 0, 0, s=400, color="#e9c46a", edgecolor="k")
    r = np.random.default_rng(1515)
    for e in range(6):
        a = 2 * np.pi * e / 6; ex, ey, ez = 3 * np.cos(a), 3 * np.sin(a), 1.5
        ax.plot([0, ex], [0, ey], [0, ez], color="#999", lw=1 + r.random() * 2)
        ax.scatter(ex, ey, ez, s=300, color=plt.get_cmap("tab10")(e), edgecolor="k")
    ax.set_axis_off(); ax.view_init(25, -60)
    ax.set_title("3D mixture-of-experts routing (illustrative)", fontweight="bold")
    save(fig, "3d_moe_routing")


def d_3d_knn_neighbourhood():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(1616)
    P = r.normal(0, 2, (120, 3)); q = np.array([0.5, 0.5, 0.5])
    d = np.linalg.norm(P - q, axis=1); nn = d < np.sort(d)[9]
    ax.scatter(*P[~nn].T, s=14, color="#bbb"); ax.scatter(*P[nn].T, s=50, color=RED, edgecolor="k")
    ax.scatter(*q, s=200, marker="*", color="#1d70b8", edgecolor="k")
    ax.set_title("3D k-nearest-neighbours (k = 10)", fontweight="bold"); ax.view_init(20, -60)
    save(fig, "3d_knn_neighbourhood")


def d_3d_layer_norm_slices():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(1717)
    for i in range(6):
        v = r.normal(0, 1, 12); v = (v - v.mean()) / v.std()
        ax.bar(np.arange(12), v, zs=i, zdir="y", color=plt.get_cmap("coolwarm")(i / 5), alpha=0.85)
    ax.set_xlabel("feature"); ax.set_ylabel("token"); ax.set_zlabel("normalised value"); ax.view_init(25, -60)
    ax.set_title("3D LayerNorm: each token row centred and scaled", fontweight="bold")
    save(fig, "3d_layernorm_rows")


# ------------------------------------------------------------------ v11 instruments
def d_switch_spst_spdt():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for ax in axes: ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    a = axes[0]; a.set_title("SPST switch (open)", fontweight="bold")
    a.plot([1, 4], [3, 3], "k", lw=2); a.plot([6, 9], [3, 3], "k", lw=2)
    a.plot([4, 6], [3, 4.2], "k", lw=2); a.scatter([4, 6], [3, 3], s=40, color="k")
    a.text(5, 1.2, "contacts apart → no current", ha="center", fontsize=8)
    b = axes[1]; b.set_title("SPDT switch (common → NO / NC)", fontweight="bold")
    b.plot([1, 4], [3, 3], "k", lw=2); b.plot([6, 9], [4.5, 4.5], "k", lw=2); b.plot([6, 9], [1.5, 1.5], "k", lw=2)
    b.plot([4, 6], [3, 4.5], "k", lw=2); b.scatter([4, 6, 6], [3, 4.5, 1.5], s=40, color="k")
    b.text(6.2, 5.2, "NO", fontsize=8); b.text(6.2, 0.9, "NC", fontsize=8); b.text(1, 3.4, "COM", fontsize=8)
    save(fig, "switch_spst_spdt_symbols")


def d_switch_mechanism_snap():
    fig, ax = canvas(10, 7, "Snap-action switch mechanism (cross-section)")
    ax.add_patch(Rectangle((1, 1), 8, 0.5, fc="#ddd", ec="k"))
    ax.add_patch(Polygon([(2, 1.5), (7, 1.5), (4.5, 4.8)], fc=C["blue"], ec="k"))
    ax.text(4.5, 2.5, "snap spring", ha="center", fontsize=8)
    ax.add_patch(Rectangle((1.5, 4.8), 1.5, 0.4, fc=C["yellow"], ec="k")); ax.text(2.25, 5.5, "contact A", ha="center", fontsize=8)
    ax.add_patch(Rectangle((7, 4.8), 1.5, 0.4, fc=C["yellow"], ec="k")); ax.text(7.75, 5.5, "contact B", ha="center", fontsize=8)
    ax.annotate("", xy=(4.5, 6.4), xytext=(4.5, 4.9), arrowprops=dict(arrowstyle="-|>", lw=2)); ax.text(4.5, 6.6, "press", ha="center")
    ax.text(5, 0.4, "Past the tipping point the spring snaps and the contact changes state quickly", ha="center", fontsize=8)
    save(fig, "switch_snap_mechanism")


def d_switch_push_button_3d():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    _cuboid(ax, 0, 0, 0, 2, 2, 0.4, "#cccccc", 0.9)
    _cuboid(ax, 0.4, 0.4, 0.4, 1.2, 1.2, 1.0, "#d00000", 0.95)
    ax.text(1, 1, 1.8, "push", ha="center", fontsize=9)
    ax.set_xlim(0, 2); ax.set_ylim(0, 2); ax.set_zlim(0, 2.5); ax.set_axis_off(); ax.view_init(25, -60)
    ax.set_title("3D push-button switch", fontweight="bold")
    save(fig, "3d_push_button_switch")


def d_rotameter_schematic():
    fig, ax = canvas(8, 9, "Rotameter (variable-area flow meter)")
    ax.add_patch(Polygon([(2.5, 1), (5.5, 1), (4.6, 8), (3.4, 8)], fc="#eaf6ff", ec="k", lw=1.5))
    for y in np.linspace(1.5, 7.5, 8):
        ax.plot([2.9 + (y - 1) * 0.025, 5.1 - (y - 1) * 0.025], [y, y], color="#bbb", lw=0.5)
    ax.add_patch(Circle((4, 4.5), 0.35, fc=RED, ec="k")); ax.text(5.6, 4.5, "float", va="center")
    ax.annotate("", xy=(4, 1.0), xytext=(4, 0.4), arrowprops=dict(arrowstyle="-|>", lw=2))
    ax.text(4, 0.1, "flow in", ha="center", fontsize=8)
    ax.annotate("", xy=(4, 8.6), xytext=(4, 8.0), arrowprops=dict(arrowstyle="-|>", lw=2)); ax.text(4, 8.8, "flow out", ha="center", fontsize=8)
    ax.text(1, 4.5, "read scale", rotation=90, va="center", fontsize=8)
    ax.set_ylim(0, 9.2); ax.set_xlim(0, 8)
    save(fig, "rotameter_schematic")


def d_rotameter_force_balance():
    fig, ax = canvas(9, 6, "Rotameter mechanism: force balance on the float")
    ax.add_patch(Circle((4.5, 3.2), 0.6, fc=RED, ec="k"))
    ax.annotate("", xy=(4.5, 5.5), xytext=(4.5, 4.0), arrowprops=dict(arrowstyle="-|>", lw=2, color="#2a9d8f")); ax.text(4.8, 5.2, "drag force (up)", color="#2a9d8f")
    ax.annotate("", xy=(4.5, 0.6), xytext=(4.5, 2.5), arrowprops=dict(arrowstyle="-|>", lw=2, color="k")); ax.text(4.8, 0.9, "weight (down)")
    ax.text(0.3, 4.6, "At equilibrium:\ndrag = weight − buoyancy\nfloat height ∝ flow rate", fontsize=9, va="top")
    ax.text(0.3, 1.2, "Taper: bigger tube section\nhigher up → bigger gap\nfor same flow", fontsize=8)
    ax.set_xlim(0, 9); ax.set_ylim(0, 6)
    save(fig, "rotameter_force_balance")


def d_3d_rotameter():
    fig = plt.figure(figsize=(8, 9)); ax = fig.add_subplot(projection="3d")
    t = np.linspace(0, 2 * np.pi, 40); h = np.linspace(0, 8, 30); T, H = np.meshgrid(t, h)
    R = 0.8 + 0.25 * H / 8
    ax.plot_surface(R * np.cos(T), R * np.sin(T), H, color="#9bd1f7", alpha=0.25, linewidth=0)
    fr = 0.42; ax.plot(fr * np.cos(t), fr * np.sin(t), np.full_like(t, 4.5), color=RED, lw=3)
    ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2); ax.set_zlim(0, 8.5); ax.set_axis_off(); ax.view_init(12, -60)
    ax.set_title("3D rotameter: tapered glass tube with float", fontweight="bold")
    save(fig, "3d_rotameter")


def d_thermometer_liquid_glass():
    fig, ax = canvas(6, 9, "Liquid-in-glass thermometer")
    ax.add_patch(Rectangle((2.6, 2.0), 0.8, 6.5, fc="white", ec="k", lw=1.5))
    ax.add_patch(Circle((3.0, 1.4), 0.7, fc=RED, ec="k"))
    ax.add_patch(Rectangle((2.8, 1.8), 0.4, 4.0, fc=RED, ec="none"))
    for y in np.arange(2.5, 8.2, 0.5):
        ax.plot([3.4, 3.6 if int(y * 10) % 10 else 3.8], [y, y], color="k", lw=0.8)
    ax.text(4.2, 1.4, "bulb (mercury/alcohol)", va="center", fontsize=8)
    ax.text(4.2, 5, "expands with heat\nrises in capillary", va="center", fontsize=8)
    ax.set_xlim(0, 6); ax.set_ylim(0, 9)
    save(fig, "thermometer_liquid_in_glass")


def d_thermometer_bimetallic():
    fig, ax = canvas(9, 6, "Bimetallic thermometer mechanism")
    ax.add_patch(Rectangle((1, 1), 2.5, 0.8, fc="#ddd", ec="k"))
    th = np.linspace(0, np.pi / 2, 40)
    ax.plot(1 + 2.5 + 2 * np.sin(th) * 0.8, 1.4 + 2 * (1 - np.cos(th)) * 0.8, color=RED, lw=5, label="metal A (high expansion)")
    ax.plot(1 + 2.5 + 2 * np.sin(th) * 0.8 + 0.12, 1.4 + 2 * (1 - np.cos(th)) * 0.8 + 0.12, color=BLUE, lw=5)
    ax.text(0.5, 4.2, "Two metals bonded together.\nHeat → A expands more → strip bends.\nBend drives a pointer.", fontsize=9, va="top")
    ax.text(4.5, 0.4, "red = metal A, blue = metal B", fontsize=8)
    ax.set_xlim(0, 9); ax.set_ylim(0, 6)
    save(fig, "bimetallic_thermometer_mechanism")


def d_3d_thermocouple():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    t = np.linspace(0, 1, 30)
    ax.plot(t * 3, np.zeros_like(t), np.zeros_like(t), color=RED, lw=4, label="wire A")
    ax.plot(t * 3, np.full_like(t, 0.6), np.zeros_like(t), color=BLUE, lw=4, label="wire B")
    ax.scatter(3, 0.3, 0, s=160, color="#e9c46a", edgecolor="k"); ax.text(3.1, 0.3, 0.3, "hot junction")
    ax.scatter(0, 0.3, 0, s=160, color="#bbb", edgecolor="k"); ax.text(-0.5, 0.3, 0.3, "cold junction")
    ax.legend(fontsize=7); ax.set_axis_off(); ax.view_init(25, -60)
    ax.set_title("3D thermocouple: two wires joined at a hot junction", fontweight="bold")
    save(fig, "3d_thermocouple")


# ------------------------------------------------------------------ v12 data science / ML / DL / pandas
def d_data_science_lifecycle():
    fig, ax = canvas(12, 6, "Data science lifecycle")
    st = [("Ask", "grey"), ("Collect", "blue"), ("Clean", "yellow"), ("Explore (EDA)", "purple"), ("Model", "red"), ("Evaluate", "green"), ("Communicate", "grey")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 1.75, 2.6, 1.5, 1.2, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 1.75 + 1.5, 3.2), (0.2 + (i + 1) * 1.75, 3.2))
    ax.annotate("", xy=(0.95, 2.5), xytext=(10.7, 2.5), arrowprops=dict(arrowstyle="-|>", lw=1.1, ls="--", connectionstyle="arc3,rad=0.25"))
    ax.text(6, 0.9, "results lead to new questions (loop)", ha="center", fontsize=8)
    save(fig, "data_science_lifecycle")


def d_ml_taxonomy():
    fig, ax = canvas(12, 7, "Machine learning taxonomy")
    box(ax, 4.5, 6.2, 3, 0.7, "Machine learning", "yellow", 10)
    cats = [("Supervised", 1.0, ["regression", "classification", "trees", "SVM"]), ("Unsupervised", 4.4, ["clustering", "PCA", "autoencoders"]),
            ("Reinforcement", 7.8, ["Q-learning", "policy gradient"]), ("Semi-supervised", 10.2, ["pseudo-labels"])]
    for n, x, items in cats:
        box(ax, x, 4.3, 2.4, 0.7, n, "blue", 9); ax.plot([6, x + 1.2], [6.2, 5.0], color="#666")
        for k, it in enumerate(items):
            box(ax, x, 3.0 - k * 0.7, 2.4, 0.5, it, "grey", 8)
    ax.set_ylim(0, 7); save(fig, "ml_taxonomy")


def d_bias_variance():
    x = np.linspace(0.1, 4, 200)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(x, 1 / x, label="bias²", lw=2); ax.plot(x, 0.2 * x, label="variance", lw=2)
    ax.plot(x, 1 / x + 0.2 * x, "k", lw=2.5, label="total error")
    ax.axvline(x[np.argmin(1 / x + 0.2 * x)], ls="--", color="grey")
    ax.set_xlabel("model complexity"); ax.set_ylabel("error"); ax.legend()
    ax.set_title("Bias–variance trade-off (illustrative)", fontweight="bold")
    save(fig, "bias_variance_tradeoff")


def d_overfit_underfit():
    r = np.random.default_rng(3); x = np.linspace(0, 1, 40); y = np.sin(2 * np.pi * x) + r.normal(0, 0.2, 40)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    for ax, deg, t in zip(axes, [1, 4, 15], ["underfit (deg 1)", "good fit (deg 4)", "overfit (deg 15)"]):
        c = np.polyfit(x, y, deg); xx = np.linspace(0, 1, 200)
        ax.scatter(x, y, s=12, color="#333"); ax.plot(xx, np.polyval(c, xx), color=RED, lw=2); ax.set_title(t); ax.set_ylim(-2, 2)
    save(fig, "overfit_underfit_polynomials")


def d_confusion_metrics_diagram():
    fig, ax = canvas(9, 7, "Confusion matrix: where each metric comes from")
    ax.text(4.5, 6.6, "Predicted", ha="center", fontweight="bold"); ax.text(0.8, 3.5, "Actual", rotation=90, va="center", fontweight="bold")
    cells = [(2, 3.4, "TP", "green"), (5, 3.4, "FN", "red"), (2, 1.2, "FP", "red"), (5, 1.2, "TN", "green")]
    for x, y, t, c in cells:
        box(ax, x, y, 2.5, 1.8, t, c, 14)
    ax.text(3.2, 5.6, "positive", ha="center"); ax.text(6.2, 5.6, "negative", ha="center")
    ax.text(0.9, 4.3, "positive", ha="right"); ax.text(0.9, 2.1, "negative", ha="right")
    ax.text(4.5, 0.2, "precision = TP/(TP+FP)   recall = TP/(TP+FN)   accuracy = (TP+TN)/all", ha="center", fontsize=8)
    ax.set_xlim(-0.5, 9); ax.set_ylim(0, 7); save(fig, "confusion_metrics_diagram")


def d_pandas_dataframe_structure():
    fig, ax = canvas(12, 6, "pandas DataFrame structure")
    ax.add_patch(Rectangle((2.2, 0.6), 7.6, 4.8, fc="white", ec="k", lw=1.2))
    cols = ["lang", "Keras · files", "KerasNLP · files", "Keras · loc"]
    for j, c in enumerate(cols):
        ax.add_patch(Rectangle((2.2 + j * 1.9, 4.6), 1.9, 0.8, fc=C["yellow"], ec="k")); ax.text(3.15 + j * 1.9, 5.0, c, ha="center", va="center", fontsize=7)
    rows = [["Python", "310", "96", "42000"], ["Java", "12", "3", "900"], ["C++", "8", "0", "300"]]
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            ax.add_patch(Rectangle((2.2 + j * 1.9, 3.8 - i * 0.9), 1.9, 0.9, fc="white", ec="#999"))
            ax.text(3.15 + j * 1.9, 4.25 - i * 0.9, v, ha="center", va="center", fontsize=8)
    ax.text(0.3, 4.9, "index", fontsize=8, ha="left")
    for i, lbl in enumerate(["0", "1", "2"]): ax.text(1.9, 3.85 - i * 0.9, lbl, ha="right", va="center", fontsize=8)
    ax.text(6, 0.2, "columns = Series (one dtype each) · rows = labelled records · index = row labels", ha="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); save(fig, "pandas_dataframe_structure")


def d_pandas_groupby_split_apply():
    fig, ax = canvas(12, 6, "pandas groupby: split → apply → combine")
    box(ax, 0.3, 2.5, 2.6, 1.2, "DataFrame", "grey")
    for i, g in enumerate(["Keras", "KerasNLP", "Other"]):
        box(ax, 4.0, 4.0 - i * 1.4, 2.4, 0.9, f"group: {g}", "blue", 8)
        box(ax, 7.4, 4.0 - i * 1.4, 2.6, 0.9, "sum / mean", "yellow", 8)
        arrow(ax, (6.4, 4.45 - i * 1.4), (7.4, 4.45 - i * 1.4))
    box(ax, 10.3, 2.5, 1.6, 1.2, "result", "green", 9)
    arrow(ax, (2.9, 3.1), (4.0, 3.1))
    for i in range(3): arrow(ax, (1.7 + 0.0, 3.1), (4.0, 4.45 - i * 1.4), style="-|>")
    for i in range(3): arrow(ax, (10.0, 4.45 - i * 1.4), (10.3, 3.1))
    save(fig, "pandas_groupby_split_apply")


def d_pandas_merge_join_types():
    fig, ax = canvas(12, 6, "pandas merge: inner, left, right, outer")
    kinds = [("inner", "keys in both"), ("left", "all of left"), ("right", "all of right"), ("outer", "all keys")]
    for i, (k, desc) in enumerate(kinds):
        x = 0.4 + i * 3.0
        ax.add_patch(Circle((x + 0.9, 3.2), 0.9, fc=RED, alpha=0.3, ec="k")); ax.add_patch(Circle((x + 1.9, 3.2), 0.9, fc=BLUE, alpha=0.3, ec="k"))
        ax.text(x + 1.4, 3.2, "shared" if k == "inner" else "", ha="center", fontsize=7)
        ax.text(x + 1.4, 1.5, f"how='{k}'\n{desc}", ha="center", fontsize=9)
    ax.set_xlim(0, 12); ax.set_ylim(0.5, 5); save(fig, "pandas_merge_join_types")


def d_pandas_real_groupby_chart():
    lang = pd.read_csv(HERE / "language_comparison.csv")
    lang["Keras · loc"].sum()
    top = lang.assign(total=lang["Keras · loc"] + lang["KerasNLP · loc"]).sort_values("total", ascending=False).head(6)
    fig, ax = plt.subplots(figsize=(10, 5)); x = np.arange(len(top)); w = 0.4
    ax.bar(x - w / 2, top["Keras · loc"], w, color=RED, label="Keras")
    ax.bar(x + w / 2, top["KerasNLP · loc"], w, color=BLUE, label="KerasNLP")
    ax.set_xticks(x); ax.set_xticklabels(top["lang"], rotation=20); ax.legend(); ax.set_ylabel("LOC")
    ax.set_title("pandas: sort_values + head (top 6 languages, real CSV)", fontweight="bold")
    save(fig, "pandas_top_languages_real")


def d_deep_learning_stack():
    fig, ax = canvas(10, 9, "Deep learning stack")
    layers = [("Applications: vision, text, audio, RL", "green"), ("Architectures: CNN, RNN, Transformer, GNN, GAN", "yellow"),
              ("Layers: Dense, Conv, Attention, Norm, Dropout", "blue"), ("Losses & optimisers: CE/MSE, Adam/SGD", "purple"),
              ("Autodiff (backprop) on tensors", "red"), ("Hardware: CPU / GPU / TPU", "grey")]
    for i, (t, c) in enumerate(layers):
        box(ax, 0.5, 7.4 - i * 1.25, 9, 0.9, t, c, 9)
    save(fig, "deep_learning_stack")


def d_neural_network_training_loop():
    fig, ax = canvas(12, 6, "One deep-learning training step")
    st = [("batch x, y", "grey"), ("forward pass", "blue"), ("loss L(ŷ, y)", "yellow"), ("backward (∂L/∂θ)", "red"), ("optimiser update θ", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.3 + i * 2.4, 2.6, 2.0, 1.2, t, c, 9)
        if i < len(st) - 1: arrow(ax, (0.3 + i * 2.4 + 2.0, 3.2), (0.3 + (i + 1) * 2.4, 3.2))
    ax.annotate("", xy=(1.3, 2.5), xytext=(10.9, 2.5), arrowprops=dict(arrowstyle="-|>", lw=1.1, ls="--", connectionstyle="arc3,rad=-0.3"))
    ax.text(6, 1.0, "repeat for every batch, every epoch", ha="center", fontsize=8)
    save(fig, "dl_training_step")


def d_3d_feature_importance():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    feats = ["age", "income", "clicks", "tenure", "region"]; models = ["LR", "RF", "GBM"]
    r = np.random.default_rng(1818); V = r.uniform(0.1, 1, (5, 3))
    for i in range(5):
        for j in range(3):
            ax.bar3d(i, j, 0, 0.6, 0.6, V[i, j], color=plt.get_cmap("Paired")(i), alpha=0.9)
    ax.set_xticks(np.arange(5) + 0.3); ax.set_xticklabels(feats, fontsize=7)
    ax.set_yticks(np.arange(3) + 0.3); ax.set_yticklabels(models, fontsize=7); ax.set_zlabel("importance")
    ax.view_init(28, -55); ax.set_title("3D feature importance per model (synthetic)", fontweight="bold")
    save(fig, "3d_feature_importance")


def d_3d_cnn_filters():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(1919)
    for f in range(8):
        K = r.normal(size=(3, 3)); X, Y = np.meshgrid(np.arange(3), np.arange(3))
        ax.plot_surface(X + f * 4, Y, K, cmap="RdBu_r", alpha=0.9, linewidth=0)
    ax.set_axis_off(); ax.view_init(25, -60); ax.set_title("3D convolution filters (8 kernels, synthetic)", fontweight="bold")
    save(fig, "3d_cnn_filters")


def d_3d_rnn_unrolled():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    for t in range(6):
        _cuboid(ax, t * 1.6, 0, 0, 1.0, 1.0, 0.8, plt.get_cmap("Blues")(0.3 + t * 0.1), 0.9)
        ax.text(t * 1.6 + 0.5, 0.5, 1.0, f"h{t}", ha="center", fontsize=8)
        if t:
            ax.plot([(t - 1) * 1.6 + 1, t * 1.6], [0.5, 0.5], [0.4, 0.4], color="k", lw=1.5)
    ax.set_axis_off(); ax.view_init(20, -65); ax.set_title("3D RNN unrolled over time", fontweight="bold")
    save(fig, "3d_rnn_unrolled")


# ------------------------------------------------------------------ v14 diagrams
def d_numpy_broadcasting():
    fig, ax = canvas(12, 6, "NumPy broadcasting: (3,1) + (1,4) → (3,4)")
    for i in range(3):
        for j in range(1): ax.add_patch(Rectangle((0.5, 4 - i * 1.1), 1.0, 0.9, fc=C["blue"], ec="k"))
    for j in range(4): ax.add_patch(Rectangle((2.2 + j * 1.0, 5.8), 0.95, 0.6, fc=C["yellow"], ec="k"))
    ax.text(1.0, 6.3, "a: (3,1)", ha="center", fontsize=8); ax.text(4.2, 6.6, "b: (1,4)", ha="center", fontsize=8)
    for i in range(3):
        for j in range(4):
            ax.add_patch(Rectangle((7.0 + j * 1.0, 3.9 - i * 1.1), 0.95, 0.9, fc=C["green"], ec="k"))
    ax.text(9.0, 1.0, "result: (3,4)", ha="center", fontsize=9)
    ax.annotate("", xy=(6.7, 3.8), xytext=(3.2, 3.8), arrowprops=dict(arrowstyle="-|>", lw=1.5))
    ax.set_xlim(0, 12); ax.set_ylim(0.5, 7); save(fig, "numpy_broadcasting")


def d_numpy_memory_layout():
    fig, ax = canvas(12, 5, "NumPy memory: C-order vs F-order and strides")
    vals = [f"{i}" for i in range(12)]
    for k, (t, y) in enumerate([("C-order (row-major)", 3.2), ("F-order (column-major)", 1.2)]):
        ax.text(0.2, y + 0.4, t, fontsize=9, fontweight="bold")
        order = list(range(12)) if k == 0 else [0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]
        for pos, v in enumerate(order):
            ax.add_patch(Rectangle((3.0 + pos * 0.7, y), 0.65, 0.7, fc=C["blue"] if k == 0 else C["yellow"], ec="k"))
            ax.text(3.33 + pos * 0.7, y + 0.35, vals[v], ha="center", va="center", fontsize=8)
    ax.text(6, 0.3, "same 3×4 array; strides decide which elements are adjacent in memory", ha="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); save(fig, "numpy_memory_layout")


def d_numpy_ufunc_pipeline():
    fig, ax = canvas(12, 4, "NumPy ufunc + reduction pipeline")
    st = [("array x", "grey"), ("ufunc: np.exp", "blue"), ("reduce: .sum(axis=1)", "yellow"), ("result", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.3 + i * 3.0, 1.2, 2.5, 1.2, t, c, 9)
        if i < len(st) - 1: arrow(ax, (0.3 + i * 3.0 + 2.5, 1.8), (0.3 + (i + 1) * 3.0, 1.8))
    save(fig, "numpy_ufunc_pipeline")


def d_sklearn_pipeline():
    fig, ax = canvas(12, 5, "scikit-learn Pipeline: fit / transform / predict")
    st = [("StandardScaler\n.fit_transform", "blue"), ("PCA\n.fit_transform", "purple"), ("LogisticRegression\n.fit / .predict", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.5 + i * 4.0, 1.8, 3.0, 1.4, t, c, 9)
        if i < len(st) - 1: arrow(ax, (0.5 + i * 4.0 + 3.0, 2.5), (0.5 + (i + 1) * 4.0, 2.5))
    ax.text(6, 0.9, "each step learns on the training split only; the test split is only transformed", ha="center", fontsize=8)
    save(fig, "sklearn_pipeline")


def d_cross_validation_folds():
    fig, ax = canvas(12, 6, "5-fold cross-validation")
    for f in range(5):
        for k in range(5):
            ax.add_patch(Rectangle((2 + k * 1.8, 4.2 - f * 0.8), 1.6, 0.6, fc=RED if k == f else C["blue"], ec="k"))
        ax.text(1.5, 4.5 - f * 0.8, f"fold {f+1}", ha="right", va="center", fontsize=9)
    ax.text(6, 0.6, "red = validation fold, blue = training folds; score = mean of the 5 validation scores", ha="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); save(fig, "cross_validation_folds")


def d_train_val_test_split():
    fig, ax = canvas(12, 3.5, "Train / validation / test split")
    ax.add_patch(Rectangle((0.5, 1.0), 6.5, 1.4, fc=C["blue"], ec="k")); ax.text(3.75, 1.7, "train (70%) — fit weights", ha="center", fontsize=9)
    ax.add_patch(Rectangle((7.1, 1.0), 2.0, 1.4, fc=C["yellow"], ec="k")); ax.text(8.1, 1.7, "val (15%)\ntune / early stop", ha="center", fontsize=8)
    ax.add_patch(Rectangle((9.2, 1.0), 2.3, 1.4, fc=C["red"], ec="k")); ax.text(10.35, 1.7, "test (15%)\nfinal score once", ha="center", fontsize=8)
    save(fig, "train_val_test_split")


def d_data_leakage_flow():
    fig, ax = canvas(12, 5, "Data leakage: the common mistake")
    box(ax, 0.3, 2.5, 3.0, 1.2, "full dataset", "grey")
    box(ax, 4.2, 2.5, 3.0, 1.2, "scaler fit on ALL rows", "red", 9)
    box(ax, 8.1, 2.5, 3.6, 1.2, "test score looks too good", "yellow", 9)
    arrow(ax, (3.3, 3.1), (4.2, 3.1)); arrow(ax, (7.2, 3.1), (8.1, 3.1))
    ax.text(6, 1.0, "fix: split first, then fit the scaler on the training part only (use a Pipeline)", ha="center", fontsize=8)
    save(fig, "data_leakage_flow")


def d_gradient_descent_steps():
    fig, ax = plt.subplots(figsize=(9, 5)); x = np.linspace(-3, 3, 200)
    ax.plot(x, x ** 2, color="#333", lw=2)
    w = 2.5
    for k in range(6):
        g = 2 * w; w2 = w - 0.35 * g
        ax.annotate("", xy=(w2, w2 ** 2), xytext=(w, w ** 2), arrowprops=dict(arrowstyle="-|>", color=RED))
        w = w2
    ax.set_title("Gradient descent steps on f(w) = w²", fontweight="bold"); ax.set_xlabel("w"); ax.set_ylabel("loss")
    save(fig, "gradient_descent_1d_steps")


def d_backprop_graph():
    fig, ax = canvas(12, 6, "Backpropagation on a computation graph")
    nodes = {"x": (0.8, 4.5), "w": (0.8, 1.5), "×": (3.2, 3.0), "+b": (5.6, 3.0), "σ": (8.0, 3.0), "L": (10.4, 3.0)}
    for n, (x, y) in nodes.items():
        ax.add_patch(Circle((x, y), 0.5, fc=C["yellow"] if n in "L" else C["blue"], ec="k")); ax.text(x, y, n, ha="center", va="center", fontsize=10)
    for a, b in [("x", "×"), ("w", "×"), ("×", "+b"), ("+b", "σ"), ("σ", "L")]:
        arrow(ax, (nodes[a][0] + 0.5, nodes[a][1] - 0.2 if a in "xw" else nodes[a][1]), (nodes[b][0] - 0.5, nodes[b][1]))
    ax.annotate("", xy=(0.8, 4.0), xytext=(10.4, 2.4), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.8, connectionstyle="arc3,rad=0.4"))
    ax.text(5.6, 0.5, "red arrow: gradients flow backward (chain rule) to x and w", ha="center", color=RED, fontsize=9)
    save(fig, "backprop_computation_graph")


def d_pytorch_autograd_tape():
    fig, ax = canvas(12, 5, "PyTorch autograd: dynamic graph built during forward pass")
    st = [("forward ops\nrecorded", "blue"), ("grad_fn nodes\n(graph)", "purple"), (".backward()\ntraverses graph", "red"), ("w.grad\nfilled", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.3 + i * 3.0, 1.8, 2.5, 1.4, t, c, 9)
        if i < len(st) - 1: arrow(ax, (0.3 + i * 3.0 + 2.5, 2.5), (0.3 + (i + 1) * 3.0, 2.5))
    save(fig, "pytorch_autograd_tape")


def d_tensorflow_graph_tracing():
    fig, ax = canvas(12, 5, "TensorFlow: @tf.function tracing into a graph")
    st = [("Python function", "grey"), ("trace with\nconcrete inputs", "blue"), ("graph (ops + edges)", "purple"), ("optimised &\nexecuted in C++", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.3 + i * 3.0, 1.8, 2.5, 1.4, t, c, 9)
        if i < len(st) - 1: arrow(ax, (0.3 + i * 3.0 + 2.5, 2.5), (0.3 + (i + 1) * 3.0, 2.5))
    ax.text(6, 0.9, "Python side effects run during tracing only; retracing happens when input shapes/types change", ha="center", fontsize=8)
    save(fig, "tensorflow_tracing")


def d_keras_model_lifecycle():
    fig, ax = canvas(12, 5, "Keras model lifecycle")
    st = [("define\n(Sequential / functional)", "blue"), ("compile\n(loss, optimizer, metrics)", "yellow"), ("fit\n(train loop)", "red"), ("evaluate / predict", "green"), ("save / export", "purple")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.35, 1.8, 2.0, 1.4, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.35 + 2.0, 2.5), (0.2 + (i + 1) * 2.35, 2.5))
    save(fig, "keras_model_lifecycle")


def d_3d_numpy_array_axes():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    for i in range(2):
        for j in range(3):
            for k in range(4):
                _cuboid(ax, i * 1.2, j * 1.2, k * 1.2, 1.0, 1.0, 1.0, plt.get_cmap("Set2")((i * 12 + j * 4 + k) % 8), 0.85)
    ax.set_axis_off(); ax.view_init(20, -55); ax.set_title("3D NumPy array shape (2, 3, 4)", fontweight="bold")
    save(fig, "3d_numpy_shape")


def d_3d_loss_landscape_mlp():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    a, b = np.meshgrid(np.linspace(-2, 2, 90), np.linspace(-2, 2, 90))
    Z = np.sin(2 * a) * np.cos(2 * b) + 0.3 * (a ** 2 + b ** 2) / 4
    ax.plot_surface(a, b, Z, cmap="viridis", linewidth=0, alpha=0.9)
    ax.set_title("3D loss landscape of a small network (illustrative)", fontweight="bold"); ax.view_init(35, -55)
    save(fig, "3d_mlp_loss_landscape")


def d_3d_pca_projection_planes():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(2020)
    P = r.normal(size=(120, 3)) @ np.array([[2, 0, 0], [0.5, 1, 0], [0.2, 0.3, 0.2]])
    ax.scatter(*P.T, s=12, color="#666")
    xx, yy = np.meshgrid(np.linspace(-4, 4, 10), np.linspace(-3, 3, 10))
    ax.plot_surface(xx, yy, np.zeros_like(xx), alpha=0.25, color=BLUE)
    ax.set_title("3D data with a 2D PCA plane", fontweight="bold"); ax.view_init(20, -55)
    save(fig, "3d_pca_plane")


def d_3d_pandas_index_cube():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(2121)
    for i in range(4):
        for j in range(3):
            for k in range(2):
                if r.random() < 0.8:
                    _cuboid(ax, i, j, k, 0.8, 0.8, 0.8, plt.get_cmap("Pastel2")((i + j + k) % 8), 0.9)
    ax.set_axis_off(); ax.view_init(22, -55); ax.set_title("3D multi-index (row, col, level) of a pandas frame", fontweight="bold")
    save(fig, "3d_multiindex")


# ------------------------------------------------------------------ v15 diagrams
def d_pandas_pivot_table():
    fig, ax = canvas(12, 5, "pandas pivot_table: long → wide")
    rows = [("Keras", "2024", 12), ("Keras", "2025", 18), ("KerasNLP", "2024", 5), ("KerasNLP", "2025", 9)]
    for i, (a, b, v) in enumerate(rows):
        for j, t in enumerate([a, b, str(v)]):
            ax.add_patch(Rectangle((0.4 + j * 1.6, 3.6 - i * 0.7), 1.5, 0.6, fc=C["grey"], ec="k")); ax.text(1.15 + j * 1.6, 3.9 - i * 0.7, t, ha="center", va="center", fontsize=7)
    arrow(ax, (5.4, 2.4), (6.3, 2.4))
    cols = ["repo", "2024", "2025"]
    data = [["Keras", 12, 18], ["KerasNLP", 5, 9]]
    for j, c in enumerate(cols):
        ax.add_patch(Rectangle((6.6 + j * 1.9, 3.2), 1.8, 0.6, fc=C["yellow"], ec="k")); ax.text(7.5 + j * 1.9, 3.5, c, ha="center", va="center", fontsize=8)
    for i, r in enumerate(data):
        for j, v in enumerate(r):
            ax.add_patch(Rectangle((6.6 + j * 1.9, 2.5 - i * 0.7), 1.8, 0.6, fc="white", ec="k")); ax.text(7.5 + j * 1.9, 2.8 - i * 0.7, str(v), ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); save(fig, "pandas_pivot_table")


def d_pandas_missing_data():
    fig, ax = plt.subplots(figsize=(9, 4.5)); r = np.random.default_rng(3)
    M = (r.random((12, 6)) < 0.2).astype(float)
    ax.imshow(M, cmap="Reds", aspect="auto"); ax.set_xticks(range(6)); ax.set_xticklabels([f"col{i}" for i in range(6)]); ax.grid(False)
    ax.set_ylabel("row"); ax.set_title("Missing-value map (red = NaN), synthetic", fontweight="bold")
    save(fig, "pandas_missing_map")


def d_pandas_method_chain():
    fig, ax = canvas(12, 4, "pandas method chaining: read → clean → transform → aggregate")
    st = [("read_csv", "grey"), ("dropna / fillna", "yellow"), ("assign(new col)", "blue"), ("groupby().agg()", "purple"), ("to_csv / plot", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.35, 1.2, 2.0, 1.2, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.35 + 2.0, 1.8), (0.2 + (i + 1) * 2.35, 1.8))
    save(fig, "pandas_method_chain")


def d_numpy_vs_python_loop():
    fig, ax = plt.subplots(figsize=(9, 5)); n = np.array([1e3, 1e4, 1e5, 1e6])
    ax.loglog(n, n * 80e-9, "o-", color=RED, label="pure Python loop (illustrative)")
    ax.loglog(n, n * 2e-9 + 5e-6, "s-", color=BLUE, label="vectorised NumPy (illustrative)")
    ax.set_xlabel("array length"); ax.set_ylabel("time (s)"); ax.legend()
    ax.set_title("Why vectorisation is faster (illustrative scale)", fontweight="bold")
    save(fig, "numpy_vs_loop_scaling")


def d_sklearn_estimator_api():
    fig, ax = canvas(12, 5, "scikit-learn estimator API")
    box(ax, 0.5, 3.0, 3.2, 1.2, "estimator = Model(params)", "blue", 9)
    box(ax, 4.4, 3.0, 3.2, 1.2, ".fit(X, y)", "yellow", 9)
    box(ax, 8.3, 3.0, 3.2, 1.2, ".predict(X) / .transform(X)", "green", 9)
    arrow(ax, (3.7, 3.6), (4.4, 3.6)); arrow(ax, (7.6, 3.6), (8.3, 3.6))
    ax.text(6, 1.5, "same three verbs for almost every estimator: learn state (trailing _) from data, then apply it", ha="center", fontsize=8)
    save(fig, "sklearn_estimator_api")


def d_decision_tree_splits():
    fig, ax = canvas(10, 6, "Decision tree: how a split is chosen")
    box(ax, 3.5, 4.8, 3, 0.8, "all samples (Gini=0.5)", "grey", 9)
    box(ax, 0.5, 2.6, 3, 0.8, "x1 ≤ 2.4 (Gini=0.2)", "blue", 9)
    box(ax, 6.5, 2.6, 3, 0.8, "x1 > 2.4 (Gini=0.3)", "blue", 9)
    arrow(ax, (5, 4.8), (2, 3.4), "try every threshold"); arrow(ax, (5, 4.8), (8, 3.4))
    box(ax, 0.5, 0.6, 2.2, 0.7, "leaf: class A", "green", 8); box(ax, 3.0, 0.6, 2.2, 0.7, "leaf: class B", "green", 8)
    arrow(ax, (1.6, 2.6), (1.6, 1.3)); arrow(ax, (3.5, 2.8), (4.1, 1.3))
    ax.text(0.5, 5.6, "best split = lowest weighted Gini after the split", fontsize=8)
    save(fig, "decision_tree_split")


def d_random_forest_bagging():
    fig, ax = canvas(12, 6, "Random forest: bagging and voting")
    box(ax, 0.3, 2.4, 2.4, 1.2, "training data", "grey")
    for i in range(4):
        box(ax, 3.4, 4.6 - i * 1.0, 2.2, 0.7, f"bootstrap {i+1} → tree {i+1}", "blue", 8)
        arrow(ax, (2.7, 3.0), (3.4, 4.95 - i * 1.0))
        arrow(ax, (5.6, 4.95 - i * 1.0), (7.4, 3.0))
    box(ax, 7.4, 2.4, 2.4, 1.2, "majority vote", "green", 9)
    box(ax, 10.2, 2.4, 1.6, 1.2, "prediction", "yellow", 8)
    arrow(ax, (9.8, 3.0), (10.2, 3.0))
    save(fig, "random_forest_bagging")


def d_kmeans_iterations():
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5)); r = np.random.default_rng(12)
    P = np.vstack([r.normal([0, 0], 0.5, (60, 2)), r.normal([3, 3], 0.5, (60, 2))])
    cent = np.array([[0.5, 2.5], [2.5, 0.5]])
    for ax, it in zip(axes, ["start", "after 1 step", "converged"]):
        d = ((P[:, None] - cent[None]) ** 2).sum(-1); lab = d.argmin(1)
        ax.scatter(P[:, 0], P[:, 1], c=np.where(lab == 0, RED, BLUE), s=12); ax.scatter(*cent.T, marker="X", s=180, c="k")
        ax.set_title(it, fontweight="bold")
        cent = np.array([P[lab == k].mean(0) for k in range(2)])
    save(fig, "kmeans_iterations")


def d_pca_variance_bars():
    fig, ax = plt.subplots(figsize=(9, 5)); r = np.random.default_rng(13)
    X = r.normal(size=(200, 8)) @ r.normal(size=(8, 8)); X = X - X.mean(0)
    ev = np.linalg.svd(X, compute_uv=False) ** 2; ev = ev / ev.sum()
    ax.bar(range(1, 9), ev * 100, color=BLUE, label="each PC"); ax.plot(range(1, 9), np.cumsum(ev) * 100, "o-", color=RED, label="cumulative")
    ax.axhline(90, ls="--", color="grey"); ax.set_xlabel("principal component"); ax.set_ylabel("% variance"); ax.legend()
    ax.set_title("PCA explained variance (synthetic)", fontweight="bold")
    save(fig, "pca_explained_variance")


def d_dl_optimizers_comparison():
    fig, ax = plt.subplots(figsize=(9, 5)); t = np.arange(0, 100)
    ax.plot(t, 1 / (1 + 0.05 * t), label="SGD (illustrative)", lw=2)
    ax.plot(t, 1 / (1 + 0.12 * t), label="SGD + momentum", lw=2)
    ax.plot(t, 1 / (1 + 0.2 * t) + 0.02 * np.sin(t / 3) * np.exp(-t / 40), label="Adam", lw=2)
    ax.set_xlabel("step"); ax.set_ylabel("loss"); ax.legend(); ax.set_title("Optimizer convergence (illustrative)", fontweight="bold")
    save(fig, "optimizer_convergence")


def d_dl_regularisation():
    fig, ax = canvas(12, 5, "Regularisation toolbox")
    items = [("Dropout\nrandomly zero units", "blue"), ("L2 weight decay\npenalise large weights", "yellow"), ("Early stopping\nstop at best val loss", "green"), ("Data augmentation\nflip, crop, noise", "purple")]
    for i, (t, c) in enumerate(items):
        box(ax, 0.3 + i * 3.0, 1.6, 2.7, 1.8, t, c, 9)
    save(fig, "regularisation_toolbox")


def d_dl_batchnorm_flow():
    fig, ax = canvas(12, 4, "BatchNorm: normalise per batch, then scale and shift")
    st = [("batch mean μ", "blue"), ("batch var σ²", "blue"), ("x̂ = (x − μ)/√(σ²+ε)", "yellow"), ("y = γ x̂ + β", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.3 + i * 3.0, 1.2, 2.6, 1.2, t, c, 9)
        if i < len(st) - 1: arrow(ax, (0.3 + i * 3.0 + 2.6, 1.8), (0.3 + (i + 1) * 3.0, 1.8))
    ax.text(6, 0.4, "γ and β are learned; μ and σ² are running averages at inference time", ha="center", fontsize=8)
    save(fig, "batchnorm_flow")


def d_3d_decision_boundary_forest():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(14)
    X = r.uniform(-2, 2, (300, 2)); y = (X[:, 0] * X[:, 1] > 0).astype(int)
    z = X[:, 0] ** 2 + X[:, 1] ** 2
    ax.scatter(X[:, 0], X[:, 1], z, c=np.where(y, RED, BLUE), s=14)
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("x1²+x2²"); ax.view_init(25, -60)
    ax.set_title("3D lift: separating a non-linear boundary (synthetic)", fontweight="bold")
    save(fig, "3d_lifted_classes")


def d_3d_confusion_surface():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    t = np.linspace(0, 1, 50); T, Q = np.meshgrid(t, t)
    Z = 1 - np.abs(T - Q) * 0.8
    ax.plot_surface(T, Q, Z, cmap="RdYlGn", linewidth=0, alpha=0.9)
    ax.set_xlabel("threshold"); ax.set_ylabel("class weight"); ax.set_zlabel("score (illustrative)")
    ax.view_init(30, -60); ax.set_title("3D threshold × weight score surface", fontweight="bold")
    save(fig, "3d_threshold_surface")


# ------------------------------------------------------------------ v16 diagrams
def d_cnn_pooling_types():
    fig, ax = canvas(12, 5, "Pooling types on a 4×4 feature map")
    M = np.array([[1, 3, 2, 1], [4, 8, 5, 0], [7, 2, 9, 6], [1, 0, 3, 4]])
    for k, (name, f) in enumerate([("max pool 2×2", np.max), ("avg pool 2×2", np.mean)]):
        ox = 0.5 + k * 6
        for i in range(4):
            for j in range(4):
                ax.add_patch(Rectangle((ox + j * 0.8, 3.2 - i * 0.8), 0.75, 0.75, fc=C["blue"], ec="k"))
                ax.text(ox + j * 0.8 + 0.37, 3.2 - i * 0.8 + 0.37, str(M[i, j]), ha="center", va="center", fontsize=8)
        out = np.array([[f(M[a:a + 2, b:b + 2]) for b in (0, 2)] for a in (0, 2)])
        for i in range(2):
            for j in range(2):
                ax.add_patch(Rectangle((ox + 4.0 + j * 0.8, 3.2 - 0.8 * i - 0.8), 0.75, 0.75, fc=C["green"], ec="k"))
                ax.text(ox + 4.0 + j * 0.8 + 0.37, 3.2 - 0.8 * i - 0.8 + 0.37, f"{out[i, j]:.1f}".rstrip("0").rstrip("."), ha="center", va="center", fontsize=8)
        ax.text(ox + 2, 0.4, name, ha="center", fontweight="bold")
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); save(fig, "cnn_pooling_types")


def d_cnn_receptive_field():
    fig, ax = canvas(12, 5, "Receptive field grows with depth")
    for L, (w, y) in enumerate([(3, 3.6), (5, 2.4), (7, 1.2)]):
        ax.add_patch(Rectangle((6 - w / 2 * 0.6, y), w * 0.6, 0.8, fc=C["yellow"], ec="k"))
        ax.text(0.2, y + 0.4, f"layer {L+1}: each unit sees {w}×{w} inputs (3×3 kernels, stride 1)", fontsize=8, va="center")
    ax.add_patch(Rectangle((3.0, 0.2), 6.0, 0.5, fc=C["grey"], ec="k")); ax.text(6, 0.45, "input image", ha="center", va="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); save(fig, "cnn_receptive_field")


def d_rnn_lstm_cell():
    fig, ax = canvas(12, 8, "LSTM cell: gates and state")
    ax.add_patch(Rectangle((1.5, 1.2), 9.0, 5.6, fc="white", ec="k", lw=1.5))
    ax.text(6, 6.5, "LSTM cell", ha="center", fontweight="bold")
    ax.plot([1.0, 11.0], [5.4, 5.4], color="#555", lw=1.5); ax.text(1.1, 5.55, "cell state c_t-1 → c_t", fontsize=8)
    gates = [("forget gate f\nσ", 2.4, "red"), ("input gate i\nσ", 4.6, "blue"), ("candidate g\ntanh", 6.8, "yellow"), ("output gate o\nσ", 9.0, "green")]
    for n, x, c in gates:
        box(ax, x - 0.9, 2.6, 1.8, 1.2, n, c, 8)
        arrow(ax, (x, 3.8), (x, 4.9))
    ax.text(5.7, 4.2, "×    +    ×", ha="center", fontsize=10)
    ax.text(6, 0.6, "inputs h_t-1 and x_t enter from below; new hidden state h_t leaves at the top", ha="center", fontsize=8)
    arrow(ax, (6, 0.9), (6, 1.2))
    save(fig, "lstm_cell_gates")


def d_gru_vs_lstm():
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax in axes:
        ax.set_xlim(0, 10); ax.set_ylim(0, 8); ax.axis("off")
    a, b = axes
    a.set_title("LSTM: 3 gates, separate cell state c", fontweight="bold")
    box(a, 0.5, 6.0, 5.2, 0.9, "cell state c_t (long memory)", "yellow", 9)
    for i, (t, c) in enumerate([("forget f", "red"), ("input i", "blue"), ("output o", "green")]):
        box(a, 0.4 + i * 3.1, 3.4, 2.6, 0.9, t, c, 9)
        arrow(a, (1.7 + i * 3.1, 4.3), (1.7 + i * 3.1, 5.9))
    box(a, 0.5, 0.8, 8.5, 1.2, "h_t = o ⊙ tanh(c_t)   (hidden output)", "grey", 9)
    b.set_title("GRU: 2 gates, one merged state h", fontweight="bold")
    box(b, 0.5, 6.0, 5.2, 0.9, "hidden state h_t (one memory)", "yellow", 9)
    for i, (t, c) in enumerate([("update z", "green"), ("reset r", "blue")]):
        box(b, 0.9 + i * 4.1, 3.4, 3.2, 0.9, t, c, 9)
        arrow(b, (2.5 + i * 4.1, 4.3), (2.5 + i * 4.1, 5.9))
    box(b, 0.5, 0.8, 8.5, 1.2, "h_t = (1 − z) ⊙ h_t-1 + z ⊙ h̃_t   (fewer parameters)", "grey", 9)
    save(fig, "gru_vs_lstm")


def d_attention_heads_split():
    fig, ax = canvas(12, 5, "Multi-head attention: split, attend in parallel, concat")
    box(ax, 0.3, 2.0, 2.2, 1.2, "input (seq, 512)", "grey", 8)
    for h in range(4):
        box(ax, 3.2, 3.8 - h * 0.85, 2.6, 0.65, f"head {h+1}: (seq, 128)", "blue", 7)
        arrow(ax, (2.5, 2.6), (3.2, 4.1 - h * 0.85))
        arrow(ax, (5.8, 4.1 - h * 0.85), (7.3, 2.6))
    box(ax, 7.3, 2.0, 2.2, 1.2, "concat (seq, 512)", "yellow", 8)
    box(ax, 10.0, 2.0, 1.8, 1.2, "W_O proj", "green", 8)
    arrow(ax, (9.5, 2.6), (10.0, 2.6))
    save(fig, "multihead_attention_split")


def d_embedding_lookup():
    fig, ax = canvas(12, 6, "Embedding layer = row lookup in a weight matrix")
    box(ax, 0.3, 2.6, 2.4, 1.0, "token ids [4, 1, 7]", "grey", 8)
    for r in range(8):
        hit = r in (1, 4, 7)
        ax.add_patch(Rectangle((4.0, 0.8 + r * 0.55), 3.0, 0.45, fc=C["yellow"] if hit else "white", ec="#999"))
        ax.text(4.1, 1.02 + r * 0.55, f"row {r}  →  [w0, w1, w2, w3]", fontsize=7, va="center")
    ax.text(5.5, 5.4, "embedding matrix (vocab=8, dim=4)", ha="center", fontsize=8, fontweight="bold")
    for k, r in enumerate((4, 1, 7)):
        arrow(ax, (2.7, 3.1 - k * 0.2), (4.0, 1.02 + r * 0.55))
    box(ax, 8.2, 2.6, 3.4, 1.0, "output (3, 4)", "green", 9)
    for k, r in enumerate((4, 1, 7)):
        arrow(ax, (7.0, 1.02 + r * 0.55), (8.2, 3.1 - k * 0.2))
    save(fig, "embedding_lookup")


def d_text_preprocessing_steps():
    fig, ax = canvas(12, 4, "Text preprocessing: raw string → model input")
    st = [("raw text", "grey"), ("lowercase", "blue"), ("tokenise", "yellow"), ("vocab lookup", "purple"), ("pad / truncate", "red"), ("tensor batch", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.0, 1.4, 1.7, 1.1, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.0 + 1.7, 1.95), (0.2 + (i + 1) * 2.0, 1.95))
    save(fig, "text_preprocessing_steps")


def d_sequence_padding_mask():
    fig, ax = canvas(12, 4, "Padding and attention mask")
    seqs = [["the", "cat", "sat", "<pad>", "<pad>"], ["hi", "there", "<pad>", "<pad>", "<pad>"], ["a", "b", "c", "d", "e"]]
    for i, s_ in enumerate(seqs):
        for j, t in enumerate(s_):
            ax.add_patch(Rectangle((0.5 + j * 1.8, 2.6 - i * 0.9), 1.7, 0.7, fc=C["grey"] if t == "<pad>" else C["blue"], ec="k"))
            ax.text(1.35 + j * 1.8, 2.95 - i * 0.9, t, ha="center", va="center", fontsize=8)
        for j in range(5):
            ax.add_patch(Rectangle((10.5 + j * 0.3, 2.6 - i * 0.9), 0.28, 0.7, fc=C["green"] if (t != "<pad>" if False else (j < len([x for x in s_ if x != "<pad>"]))) else "white", ec="k"))
    ax.text(0.5, 3.6, "tokens", fontsize=9, fontweight="bold"); ax.text(10.5, 3.6, "mask (1 = attend)", fontsize=8, fontweight="bold")
    save(fig, "padding_attention_mask")


def d_3d_lstm_unroll():
    fig = plt.figure(figsize=(11, 6)); ax = fig.add_subplot(projection="3d")
    for t in range(5):
        _cuboid(ax, t * 1.5, 0, 0, 1.1, 1.1, 1.0, plt.get_cmap("Purples")(0.3 + t * 0.12), 0.9)
        ax.text(t * 1.5 + 0.5, 0.5, 1.2, f"LSTM t={t}", ha="center", fontsize=7)
        if t: ax.plot([(t - 1) * 1.5 + 1.1, t * 1.5], [0.5, 0.5], [0.5, 0.5], color=RED, lw=2)
    ax.set_axis_off(); ax.view_init(18, -65); ax.set_title("3D LSTM unrolled over time steps", fontweight="bold")
    save(fig, "3d_lstm_unrolled")


def d_3d_positional_heatmap_bars():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    pos = np.arange(12); dims = np.arange(8)
    ang = pos[:, None] / (10000 ** (dims[None, :] / 8))
    Z = np.sin(ang)
    xx, yy = np.meshgrid(pos, dims, indexing="ij")
    ax.bar3d(xx.ravel(), yy.ravel(), np.zeros(Z.size), 0.5, 0.5, np.abs(Z).ravel(), color=plt.get_cmap("coolwarm")((Z.ravel() + 1) / 2), alpha=0.9)
    ax.set_xlabel("position"); ax.set_ylabel("dim"); ax.set_zlabel("|sin|"); ax.view_init(30, -55)
    ax.set_title("3D positional encoding magnitudes", fontweight="bold")
    save(fig, "3d_positional_bars")


def d_3d_wordvec_arithmetic():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    king = np.array([2, 2, 1]); man = np.array([1, 1, 0]); woman = np.array([1, 2, 0])
    queen = king - man + woman
    for v, lab, c in [(king, "king", RED), (man, "man", BLUE), (woman, "woman", "#2a9d8f"), (queen, "queen ≈ king − man + woman", "#6a4c93")]:
        ax.scatter(*v, s=160, color=c, edgecolor="k"); ax.text(*(v + 0.1), lab, fontsize=8)
    ax.plot(*zip(king, man), color="#999", ls="--"); ax.plot(*zip(man, queen), color="#999", ls="--"); ax.plot(*zip(woman, queen), color="#999", ls="--")
    ax.set_title("3D word-vector arithmetic (illustrative)", fontweight="bold"); ax.view_init(20, -55)
    save(fig, "3d_wordvector_arithmetic")


def d_3d_attention_head_grid():
    fig = plt.figure(figsize=(10, 7)); r = np.random.default_rng(2222)
    for h in range(4):
        ax = fig.add_subplot(2, 2, h + 1, projection="3d")
        M = r.random((6, 6)); M /= M.sum(1, keepdims=True)
        xx, yy = np.meshgrid(range(6), range(6), indexing="ij")
        ax.bar3d(xx.ravel(), yy.ravel(), 0, 0.6, 0.6, M.ravel(), color=plt.get_cmap("magma")(M.ravel() / M.max()))
        ax.set_title(f"head {h+1}", fontsize=9); ax.view_init(30, -55)
    fig.suptitle("3D attention weights for 4 heads (synthetic)", fontweight="bold")
    save(fig, "3d_attention_heads_grid")


# ------------------------------------------------------------------ v19 3D diagrams
def d_3d_transformer_stack():
    fig = plt.figure(figsize=(9, 9)); ax = fig.add_subplot(projection="3d")
    names = ["Embedding", "Encoder 1", "Encoder 2", "Encoder 3", "Pooling", "Head"]
    cols = ["#cfe8ff", "#ffd6d6", "#ffd6d6", "#ffd6d6", "#e9c8ff", "#d8f3dc"]
    for i, (n, c) in enumerate(zip(names, cols)):
        _cuboid(ax, 0, 0, i * 1.3, 3, 2, 0.8, c, 0.9)
        ax.text(1.5, 1.0, i * 1.3 + 1.2, n, ha="center", fontsize=8)
    ax.set_xlim(0, 3); ax.set_ylim(0, 2); ax.set_zlim(0, 8); ax.set_axis_off(); ax.view_init(18, -60)
    ax.set_title("3D transformer stack (blocks stacked by depth)", fontweight="bold")
    save(fig, "3d_transformer_stack")


def d_3d_gradient_flow_tubes():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    t = np.linspace(0, 1, 40)
    for i, (y, c) in enumerate([(0, RED), (1.5, BLUE), (3, "#2a9d8f")]):
        x = np.linspace(0, 6, 40); z = 0.5 * np.exp(-((x - 3) ** 2) / (2 + i))
        ax.plot(x, np.full_like(x, y), z, color=c, lw=2 + i)
    ax.set_xlabel("layer depth"); ax.set_ylabel("neuron group"); ax.set_zlabel("gradient magnitude")
    ax.view_init(20, -60); ax.set_title("3D gradient magnitude across layers (illustrative)", fontweight="bold")
    save(fig, "3d_gradient_flow")


def d_3d_sigmoid_surface():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(-4, 4, 80), np.linspace(-4, 4, 80))
    z = 1 / (1 + np.exp(-(x + y)))
    ax.plot_surface(x, y, z, cmap="cool", linewidth=0, alpha=0.9)
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("sigmoid(x1+x2)"); ax.view_init(30, -60)
    ax.set_title("3D sigmoid surface of a neuron", fontweight="bold")
    save(fig, "3d_sigmoid_neuron")


def d_3d_relu_network_regions():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(-2, 2, 120), np.linspace(-2, 2, 120))
    z = np.maximum(0, x) + np.maximum(0, y - x) - np.maximum(0, -y)
    ax.plot_surface(x, y, z, cmap="rainbow", linewidth=0, alpha=0.85)
    ax.set_title("3D piecewise-linear ReLU network surface", fontweight="bold"); ax.view_init(30, -55)
    save(fig, "3d_relu_piecewise")


def d_3d_kernel_convolution():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    img = np.zeros((8, 8)); img[2:6, 2:6] = 1
    kern = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
    xx, yy = np.meshgrid(range(8), range(8), indexing="ij")
    ax.bar3d(xx.ravel(), yy.ravel(), 0, 0.7, 0.7, img.ravel(), color=plt.get_cmap("Greys")(0.3 + 0.6 * img.ravel()), alpha=0.9)
    ax.set_title("3D input image (8×8) convolved with a 3×3 kernel", fontweight="bold"); ax.view_init(35, -60)
    save(fig, "3d_conv_input")


def d_3d_dropout_mask():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(3030)
    for layer, n in enumerate([6, 8, 6]):
        keep = r.random(n) > 0.4
        ys = np.linspace(-2, 2, n)
        ax.scatter(np.full(n, layer), ys, np.zeros(n), s=np.where(keep, 220, 40), c=np.where(keep, BLUE, "#bbb"), edgecolor="k")
    ax.set_xlabel("layer"); ax.set_ylabel("unit"); ax.set_axis_off(); ax.view_init(20, -60)
    ax.set_title("3D dropout: dropped units (grey) in a training step", fontweight="bold")
    save(fig, "3d_dropout_mask")


def d_3d_adam_moments():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d"); t = np.arange(1, 41)
    m = 1 - 0.9 ** t; v = 1 - 0.999 ** t
    ax.plot(t, np.zeros_like(t, dtype=float), m, color=RED, lw=2.5, label="m̂ (first moment)")
    ax.plot(t, np.ones_like(t, dtype=float), v, color=BLUE, lw=2.5, label="v̂ (second moment)")
    ax.set_xlabel("step"); ax.set_zlabel("bias factor"); ax.legend(fontsize=7); ax.view_init(20, -60)
    ax.set_title("3D Adam moment bias-correction over steps", fontweight="bold")
    save(fig, "3d_adam_moments")


def d_3d_batch_gradient_noise():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(3131)
    for b, bs in enumerate([8, 32, 128]):
        pts = r.normal(0, 1 / np.sqrt(bs), (60, 2))
        ax.scatter(pts[:, 0], pts[:, 1], np.full(60, b), s=14, color=plt.get_cmap("viridis")(b / 2))
    ax.set_xlabel("grad x"); ax.set_ylabel("grad y"); ax.set_zlabel("batch size index (8, 32, 128)")
    ax.view_init(25, -55); ax.set_title("3D gradient noise shrinks as batch size grows", fontweight="bold")
    save(fig, "3d_batch_gradient_noise")


def d_3d_softmax_simplex():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(3232)
    L = r.normal(size=(200, 3)); P = np.exp(L) / np.exp(L).sum(1, keepdims=True)
    ax.scatter(P[:, 0], P[:, 1], P[:, 2], s=12, c=P.argmax(1), cmap="Set1")
    tri = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    ax.plot(*np.vstack([tri, tri[:1]]).T, color="k", lw=1.2)
    ax.set_xlabel("p1"); ax.set_ylabel("p2"); ax.set_zlabel("p3"); ax.view_init(25, -55)
    ax.set_title("3D softmax outputs on the probability simplex", fontweight="bold")
    save(fig, "3d_softmax_simplex")


def d_3d_regularisation_path():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    lam = np.logspace(-3, 1, 60); w = np.arange(4)
    for j in w:
        coef = np.exp(-lam * (j + 1)) * (1 + 0.2 * j)
        ax.plot(np.log10(lam), np.full_like(lam, j), coef, lw=2, color=plt.get_cmap("tab10")(j))
    ax.set_xlabel("log10 penalty λ"); ax.set_ylabel("weight index"); ax.set_zlabel("coefficient")
    ax.view_init(25, -60); ax.set_title("3D L1/L2 regularisation path (illustrative)", fontweight="bold")
    save(fig, "3d_regularisation_path")


def d_3d_precision_recall_tradeoff():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    th = np.linspace(0.05, 0.95, 40)
    prec = th ** 0.5; rec = 1 - th ** 1.2
    ax.plot(th, prec, rec, color=RED, lw=2.5, label="(threshold, precision, recall)")
    ax.set_xlabel("threshold"); ax.set_ylabel("precision"); ax.set_zlabel("recall"); ax.legend(fontsize=7)
    ax.view_init(20, -60); ax.set_title("3D threshold trade-off curve (illustrative)", fontweight="bold")
    save(fig, "3d_precision_recall_curve")


def d_3d_roc_surface():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    fpr, tpr = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60))
    auc_like = tpr ** 2 / (tpr ** 2 + (1 - fpr) ** 2 + 1e-9)
    ax.plot_surface(fpr, tpr, auc_like, cmap="YlGnBu", linewidth=0, alpha=0.9)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.set_zlabel("score"); ax.view_init(30, -60)
    ax.set_title("3D ROC-style score surface (illustrative)", fontweight="bold")
    save(fig, "3d_roc_surface")


# ------------------------------------------------------------------ v20 3D diagrams
def d_3d_learning_rate_landscape():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    lr, ep = np.meshgrid(np.logspace(-4, -1, 60), np.arange(1, 41))
    Z = np.exp(-ep / (8 * (1 + (np.log10(lr) + 2.5) ** 2))) + 0.1
    ax.plot_surface(np.log10(lr), ep, Z, cmap="plasma", linewidth=0, alpha=0.9)
    ax.set_xlabel("log10 lr"); ax.set_ylabel("epoch"); ax.set_zlabel("loss"); ax.view_init(30, -60)
    ax.set_title("3D learning-rate × epoch loss surface (illustrative)", fontweight="bold")
    save(fig, "3d_lr_epoch_surface")


def d_3d_kmeans_voronoi_like():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4040)
    cents = r.uniform(-3, 3, (4, 3)); P = r.uniform(-3, 3, (400, 3))
    lab = np.argmin(((P[:, None] - cents[None]) ** 2).sum(-1), 1)
    ax.scatter(*P.T, c=lab, cmap="Set1", s=10, alpha=0.6)
    ax.scatter(*cents.T, marker="X", s=260, c="k")
    ax.set_title("3D k-means partition (4 centroids)", fontweight="bold"); ax.view_init(20, -55)
    save(fig, "3d_kmeans_partition")


def d_3d_gaussian_process_band():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    x = np.linspace(0, 6, 80); mu = np.sin(x); sd = 0.2 + 0.3 * np.abs(np.cos(x))
    for k, off in enumerate(np.linspace(-1, 1, 5)):
        ax.plot(x, np.full_like(x, off), mu + off * sd, color=plt.get_cmap("Blues")(0.4 + 0.1 * k), lw=1.2)
    ax.plot(x, np.zeros_like(x), mu, color=RED, lw=2.5, label="posterior mean")
    ax.set_xlabel("x"); ax.set_ylabel("sample"); ax.set_zlabel("f(x)"); ax.legend(fontsize=7); ax.view_init(25, -60)
    ax.set_title("3D Gaussian-process posterior samples (illustrative)", fontweight="bold")
    save(fig, "3d_gp_samples")


def d_3d_svm_margin():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4141)
    X = r.normal(0, 1, (120, 2)); y = (X[:, 0] + X[:, 1] > 0).astype(int)
    ax.scatter(X[:, 0], X[:, 1], np.zeros(120), c=np.where(y, RED, BLUE), s=16)
    xx, yy = np.meshgrid(np.linspace(-3, 3, 20), np.linspace(-3, 3, 20))
    ax.plot_surface(xx, yy, np.zeros_like(xx) + 0.0, alpha=0.2, color="grey")
    t = np.linspace(-3, 3, 50)
    for off, ls in [(0, "-"), (0.6, "--"), (-0.6, "--")]:
        ax.plot(t, -t + off * np.sqrt(2), np.full_like(t, 0.0), "k" + ls, lw=1.5)
    ax.set_title("3D SVM: separating plane and margins (2D view lifted)", fontweight="bold"); ax.view_init(70, -90)
    save(fig, "3d_svm_margin")


def d_3d_autoencoder_manifold():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4242)
    t = r.uniform(0, 2 * np.pi, 300)
    X = np.column_stack([np.cos(t), np.sin(t), 0.3 * np.sin(3 * t)]) + r.normal(0, 0.03, (300, 3))
    ax.scatter(*X.T, c=t, cmap="twilight", s=12)
    ax.set_title("3D data lying near a 1-D loop: what an autoencoder learns", fontweight="bold"); ax.view_init(25, -60)
    save(fig, "3d_autoencoder_manifold")


def d_3d_tsne_clusters():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4343)
    for k in range(5):
        P = r.normal(r.uniform(-4, 4, 3), 0.5, (60, 3))
        ax.scatter(*P.T, s=14, color=plt.get_cmap("tab10")(k), label=f"group {k+1}")
    ax.legend(fontsize=6); ax.set_title("3D embedding visualisation (t-SNE-style clusters, synthetic)", fontweight="bold"); ax.view_init(20, -60)
    save(fig, "3d_tsne_clusters")


def d_3d_bootstrap_distribution():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4444)
    for k, n in enumerate([10, 50, 200]):
        means = np.array([r.normal(0, 1, n).mean() for _ in range(400)])
        h, e = np.histogram(means, bins=30, density=True); xc = (e[:-1] + e[1:]) / 2
        ax.bar(xc, h, zs=k, zdir="y", width=0.08, color=plt.get_cmap("viridis")(k / 3), alpha=0.85)
    ax.set_xlabel("sample mean"); ax.set_ylabel("sample size index"); ax.set_zlabel("density")
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["n=10", "n=50", "n=200"]); ax.view_init(25, -60)
    ax.set_title("3D sampling distributions shrink with n (CLT)", fontweight="bold")
    save(fig, "3d_clt_distributions")


def d_3d_correlation_bars():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4545)
    M = np.corrcoef(r.normal(size=(50, 5)).T)
    xx, yy = np.meshgrid(range(5), range(5), indexing="ij")
    ax.bar3d(xx.ravel(), yy.ravel(), np.minimum(M, 0).ravel(), 0.6, 0.6, np.abs(M).ravel(),
             color=plt.get_cmap("RdBu")((M.ravel() + 1) / 2), alpha=0.9)
    ax.set_xlabel("feature i"); ax.set_ylabel("feature j"); ax.set_zlabel("correlation"); ax.view_init(30, -55)
    ax.set_title("3D correlation bars (red = positive, blue = negative)", fontweight="bold")
    save(fig, "3d_correlation_bars")


def d_3d_time_series_decomp():
    fig = plt.figure(figsize=(11, 6)); ax = fig.add_subplot(projection="3d")
    t = np.arange(120); trend = 0.05 * t; season = np.sin(2 * np.pi * t / 12)
    comps = [("observed", trend + season + 0.2 * np.random.default_rng(4646).normal(size=120)), ("trend", trend), ("seasonal", season)]
    for k, (n, v) in enumerate(comps):
        ax.plot(t, np.full_like(t, k, dtype=float), v, lw=2, color=plt.get_cmap("Set1")(k), label=n)
    ax.set_yticks([0, 1, 2]); ax.set_yticklabels([c[0] for c in comps]); ax.legend(fontsize=7); ax.view_init(25, -60)
    ax.set_title("3D time-series decomposition (synthetic)", fontweight="bold")
    save(fig, "3d_time_series_decomposition")


def d_3d_cluster_silhouette():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4747)
    for k in range(3):
        sil = r.uniform(0.2, 0.9, 40) * (1 - k * 0.2)
        for i in range(40):
            ax.plot([k, k], [i, i], [0, sil[i]], color=plt.get_cmap("Dark2")(k), lw=3)
    ax.set_xlabel("cluster"); ax.set_ylabel("point"); ax.set_zlabel("silhouette"); ax.view_init(25, -55)
    ax.set_title("3D silhouette bars per cluster (synthetic)", fontweight="bold")
    save(fig, "3d_silhouette_bars")


def d_3d_feature_hashing():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(4848)
    tokens = r.integers(0, 16, 60); buckets = np.zeros(16)
    np.add.at(buckets, tokens, 1)
    xx, yy = np.meshgrid(range(4), range(4), indexing="ij")
    ax.bar3d(xx.ravel(), yy.ravel(), 0, 0.7, 0.7, buckets, color=plt.get_cmap("GnBu")(buckets / buckets.max()))
    ax.set_title("3D feature-hashing buckets (16 slots, synthetic)", fontweight="bold"); ax.view_init(35, -55)
    save(fig, "3d_feature_hashing")


# ------------------------------------------------------------------ v23 topic set
def d_python_ecosystem():
    fig, ax = canvas(12, 7, "Python for data & AI: the library ecosystem")
    box(ax, 4.5, 5.9, 3, 0.8, "Python (core)", "yellow", 10)
    cats = [("Data", 0.3, ["NumPy", "pandas", "Polars"]), ("Viz", 3.4, ["Matplotlib", "Seaborn", "Plotly"]),
            ("ML", 6.5, ["scikit-learn", "XGBoost"]), ("Deep learning", 9.4, ["Keras", "PyTorch", "TensorFlow"])]
    for name, x, libs in cats:
        box(ax, x, 4.0, 2.6, 0.7, name, "blue", 9); ax.plot([6, x + 1.3], [5.9, 4.7], color="#666")
        for k, l in enumerate(libs):
            box(ax, x, 2.6 - k * 0.7, 2.6, 0.5, l, "grey", 8)
    save(fig, "python_ecosystem_map")


def d_data_cleaning_pipeline():
    fig, ax = canvas(12, 5, "Data cleaning pipeline")
    st = [("load raw CSV", "grey"), ("fix dtypes", "blue"), ("handle missing\n(drop / impute)", "yellow"),
          ("remove duplicates", "purple"), ("fix outliers\n(IQR / clip)", "red"), ("validate\n(asserts)", "green"), ("save clean", "grey")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 1.75, 1.9, 1.5, 1.2, t, c, 7)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 1.75 + 1.5, 2.5), (0.2 + (i + 1) * 1.75, 2.5))
    save(fig, "data_cleaning_pipeline")


def d_data_cleaning_issues():
    fig, ax = canvas(12, 6, "Common data problems and fixes")
    rows = [("Missing values (NaN)", "fillna / dropna / impute median"), ("Wrong dtype ('12' as text)", "astype / to_numeric"),
            ("Duplicate rows", "drop_duplicates"), ("Inconsistent labels ('IN', 'India')", "map / replace"),
            ("Outliers (age = 300)", "IQR rule or clip"), ("Mixed units (cm vs m)", "convert to one unit")]
    for i, (p_, f) in enumerate(rows):
        y = 4.8 - i * 0.8
        box(ax, 0.4, y, 4.8, 0.6, p_, "red", 9)
        arrow(ax, (5.2, y + 0.3), (6.0, y + 0.3))
        box(ax, 6.0, y, 5.5, 0.6, f, "green", 9)
    save(fig, "data_cleaning_issues")


def d_missing_data_types():
    fig, ax = canvas(12, 5, "Missing data: MCAR, MAR, MNAR")
    items = [("MCAR", "missing completely at random", "blue"), ("MAR", "missing depends on observed columns", "yellow"),
             ("MNAR", "missing depends on the missing value itself", "red")]
    for i, (k, d, c) in enumerate(items):
        box(ax, 0.4 + i * 4.0, 2.6, 3.4, 1.0, k, c, 12)
        ax.text(2.1 + i * 4.0, 2.1, d, ha="center", fontsize=8)
    ax.text(6, 0.8, "the type decides whether dropping rows is safe or introduces bias", ha="center", fontsize=8)
    save(fig, "missing_data_types")


def d_vision_pipeline():
    fig, ax = canvas(12, 5, "Computer vision pipeline")
    st = [("image\n(H×W×3)", "grey"), ("resize &\nnormalise", "blue"), ("augment\nflip / crop", "yellow"),
          ("CNN backbone", "purple"), ("head\nclass / box / mask", "green"), ("prediction", "grey")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.0, 1.8, 1.7, 1.3, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.0 + 1.7, 2.45), (0.2 + (i + 1) * 2.0, 2.45))
    save(fig, "computer_vision_pipeline")


def d_vision_tasks():
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.5))
    titles = ["classification", "detection", "segmentation", "keypoints"]
    for ax, t in zip(axes, titles):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_xticks([]); ax.set_yticks([])
        ax.add_patch(Rectangle((0.5, 0.5), 9, 9, fc="#f2f2f2", ec="k"))
        ax.set_title(t, fontweight="bold")
    axes[0].text(5, 5, "cat", ha="center", fontsize=14, fontweight="bold")
    axes[1].add_patch(Rectangle((2.5, 2.5), 4, 5, fill=False, ec=RED, lw=3)); axes[1].text(2.5, 7.8, "cat 0.93", color=RED)
    axes[2].add_patch(Circle((5, 5), 2.8, fc=BLUE, alpha=0.5))
    for x, y in [(3.5, 3.5), (6.5, 3.8), (5, 6.5)]: axes[3].scatter(x, y, s=120, c=RED, edgecolor="k")
    save(fig, "computer_vision_tasks")


def d_cnn_image_filters():
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.5))
    img = np.zeros((20, 20)); img[:, 10:] = 1
    kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    from scipy.signal import convolve2d
    edges = np.abs(convolve2d(img, kx, mode="same"))
    for ax, d, t in zip(axes, [img, edges, np.clip(edges, 0, 1) * 0.5 + img * 0.5], ["input", "vertical edges (Sobel)", "combined"]):
        ax.imshow(d, cmap="gray"); ax.set_title(t); ax.axis("off")
    save(fig, "cv_filter_example")


def d_image_augmentation():
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.5))
    base = np.zeros((24, 24)); base[6:18, 8:12] = 1; base[10:14, 4:20] = 0.6
    variants = [("original", base), ("flip", np.fliplr(base)), ("rotate 90", np.rot90(base)),
                ("crop", base[4:20, 4:20]), ("noise", base + np.random.default_rng(1).normal(0, 0.1, base.shape))]
    for ax, (t, im) in zip(axes, variants):
        ax.imshow(im, cmap="gray"); ax.set_title(t, fontsize=9); ax.axis("off")
    save(fig, "image_augmentation_examples")


def d_object_detection_iou():
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.add_patch(Rectangle((1, 1), 4, 4, fill=False, ec=BLUE, lw=3, label="prediction"))
    ax.add_patch(Rectangle((2, 2), 4, 4, fill=False, ec=RED, lw=3, ls="--", label="ground truth"))
    ax.add_patch(Rectangle((2, 2), 3, 3, fc=BLUE, alpha=0.2))
    ax.set_xlim(0, 7.5); ax.set_ylim(0, 7.5); ax.set_aspect("equal")
    ax.set_title("IoU = intersection / union (here 9 / 23 ≈ 0.39)", fontweight="bold"); ax.legend(loc="upper right")
    save(fig, "object_detection_iou")


def d_viz_choose_chart():
    fig, ax = canvas(12, 7, "Which chart should I use?")
    box(ax, 4.2, 6.0, 3.6, 0.8, "What do you want to show?", "yellow", 9)
    opts = [("comparison", 0.3, "bar chart"), ("trend over time", 3.2, "line chart"), ("distribution", 6.1, "histogram / box"), ("relationship", 9.0, "scatter / bubble")]
    for t, x, c in opts:
        box(ax, x, 4.0, 2.6, 0.7, t, "blue", 9); ax.plot([6, x + 1.3], [6.0, 4.7], color="#666")
        box(ax, x, 2.4, 2.6, 0.7, c, "green", 9); ax.plot([x + 1.3, x + 1.3], [4.0, 3.1], color="#666")
    box(ax, 0.3, 0.6, 11.4, 0.8, "part of a whole → pie or stacked bar (only with few parts)", "grey", 9)
    save(fig, "chart_selection_guide")


def d_viz_grammar_layers():
    fig, ax = canvas(12, 6, "Visualization grammar: data → marks → channels → scales")
    st = [("data\n(rows, columns)", "grey"), ("transform\n(aggregate, bin)", "blue"), ("marks\n(bar, point, line)", "yellow"),
          ("encodings\n(x, y, colour, size)", "purple"), ("scales & axes", "green"), ("final chart", "grey")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.0, 2.2, 1.7, 1.4, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.0 + 1.7, 2.9), (0.2 + (i + 1) * 2.0, 2.9))
    save(fig, "viz_grammar_layers")


def d_viz_colour_scales():
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    x = np.linspace(0, 1, 200)[None, :].repeat(20, 0)
    for ax, (t, cm) in zip(axes, [("sequential (viridis)", "viridis"), ("diverging (RdBu)", "RdBu"), ("qualitative (Set2)", "Set2")]):
        ax.imshow(x, aspect="auto", cmap=cm); ax.set_title(t); ax.set_xticks([]); ax.set_yticks([])
    save(fig, "colour_scale_types")


def d_dl_cv_cnn_architecture():
    fig, ax = canvas(13, 6, "CNN architecture for image classification")
    blocks = [("Input\n224×224×3", "grey", 0.2, 1.6), ("Conv+ReLU\n112×112×32", "blue", 2.2, 1.9), ("Pool\n56×56×32", "yellow", 4.4, 1.5),
              ("Conv+ReLU\n28×28×64", "blue", 6.2, 1.9), ("GlobalAvgPool\n64", "yellow", 8.4, 1.5), ("Dense softmax\n10 classes", "green", 10.2, 2.1)]
    for t, c, x, w in blocks:
        box(ax, x, 2.5, w, 1.4, t, c, 8)
    for i in range(len(blocks) - 1):
        arrow(ax, (blocks[i][2] + blocks[i][3], 3.2), (blocks[i + 1][2], 3.2))
    save(fig, "cnn_classification_architecture")


def d_3d_image_as_volume():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    H, W = 6, 8
    for ch, c in enumerate([RED, "#2a9d8f", BLUE]):
        xx, yy = np.meshgrid(range(W), range(H))
        ax.bar3d(xx.ravel(), yy.ravel(), np.full(H * W, ch * 1.5), 0.8, 0.8, 0.8, color=c, alpha=0.7)
    ax.set_xlabel("width"); ax.set_ylabel("height"); ax.set_zlabel("channel (R, G, B)")
    ax.view_init(25, -55); ax.set_title("3D image tensor: height × width × channels", fontweight="bold")
    save(fig, "3d_image_tensor")


def d_3d_data_cleaning_outliers():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(5151)
    P = r.normal(0, 1, (300, 3)); out = r.uniform(4, 6, (12, 3))
    ax.scatter(*P.T, s=10, color="#999", label="clean")
    ax.scatter(*out.T, s=60, color=RED, edgecolor="k", label="outliers")
    ax.legend(); ax.view_init(20, -55); ax.set_title("3D outliers flagged after cleaning (synthetic)", fontweight="bold")
    save(fig, "3d_outliers")


def d_3d_vision_feature_maps():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(5252)
    for k, (hh, ww) in enumerate([(16, 16), (8, 8), (4, 4)]):
        X, Y = np.meshgrid(np.arange(ww), np.arange(hh))
        Z = r.random((hh, ww)) * 0.5 + k * 1.5
        ax.plot_surface(X * (16 // ww), Y * (16 // hh), Z, cmap="magma", alpha=0.85, linewidth=0)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("depth (layer)")
    ax.view_init(25, -60); ax.set_title("3D feature maps shrinking with depth (pooling)", fontweight="bold")
    save(fig, "3d_feature_pyramid")


# ------------------------------------------------------------------ v26 diagrams
def d_ml_model_selection_flow():
    fig, ax = canvas(12, 7, "Model selection flow")
    box(ax, 4.2, 6.1, 3.6, 0.7, "Start: labelled data?", "yellow", 9)
    box(ax, 0.3, 4.6, 3.4, 0.8, "No → unsupervised\n(clustering, PCA)", "purple", 8)
    box(ax, 4.3, 4.6, 3.4, 0.8, "Yes → small tabular?", "yellow", 8)
    box(ax, 8.4, 4.6, 3.3, 0.8, "Yes → images / text?", "yellow", 8)
    box(ax, 0.3, 2.9, 3.4, 0.8, "k-means / PCA / autoencoder", "purple", 8)
    box(ax, 4.3, 2.9, 3.4, 0.8, "linear or gradient boosting", "green", 8)
    box(ax, 8.4, 2.9, 3.3, 0.8, "deep learning (CNN / Transformer)", "green", 8)
    box(ax, 4.3, 1.2, 3.4, 0.8, "evaluate (CV / metrics), then deploy", "blue", 8)
    arrow(ax, (6, 6.1), (2, 5.4), "no"); arrow(ax, (6, 6.1), (6, 5.4), "yes"); arrow(ax, (6, 6.1), (10, 5.4), "")
    arrow(ax, (6, 4.6), (6, 3.7)); arrow(ax, (10, 4.6), (10, 3.7)); arrow(ax, (2, 4.6), (2, 3.7)); arrow(ax, (2, 2.9), (3.6, 1.6), rad=0.0)
    arrow(ax, (6, 2.9), (6, 2.0)); arrow(ax, (10, 2.9), (7.7, 2.0))
    ax.set_ylim(0.5, 7.2); save(fig, "model_selection_flow")


def d_ml_workflow_loop():
    fig, ax = canvas(10, 8, "Supervised ML workflow (loop)")
    names = ["Split data", "Preprocess\n(fit on train)", "Train model", "Validate", "Tune hyperparams", "Test once", "Deploy"]
    th = np.linspace(np.pi / 2, np.pi / 2 - 2 * np.pi, 6, endpoint=False)
    pts = [(5 + 3.1 * np.cos(t), 4 + 2.8 * np.sin(t)) for t in th]
    for (x, y), n in zip(pts, names[:6]):
        box(ax, x - 0.95, y - 0.4, 1.9, 0.8, n, "blue", 8)
    box(ax, 4.1, 0.2, 1.8, 0.7, names[6], "green", 9)
    for i in range(5): arrow(ax, pts[i], pts[i + 1], rad=0.0)
    save(fig, "supervised_ml_workflow")


def d_deep_learning_training_curves_diag():
    fig, ax = canvas(12, 6, "Diagnosing training curves")
    cases = [("both losses fall", "healthy", "green"), ("train falls, val rises", "overfitting → regularise, more data", "red"),
             ("both stay high", "underfitting → bigger model, longer training", "yellow"), ("loss jumps to NaN", "exploding gradients → lower lr, clip", "red")]
    for i, (a, b, c) in enumerate(cases):
        y = 4.6 - i * 1.1
        box(ax, 0.4, y, 4.2, 0.7, a, c, 9)
        arrow(ax, (4.6, y + 0.35), (5.4, y + 0.35))
        box(ax, 5.4, y, 6.2, 0.7, b, "grey", 9)
    save(fig, "training_curve_diagnosis")


def d_pandas_read_write_formats():
    fig, ax = canvas(12, 6, "pandas: reading and writing formats")
    fmts = ["CSV", "Excel", "JSON", "Parquet", "SQL", "HTML", "clipboard"]
    box(ax, 4.5, 2.6, 3.0, 1.0, "pandas DataFrame", "yellow", 10)
    for i, f in enumerate(fmts):
        x = 0.3 + (i % 4) * 2.9; y = 4.5 - (i // 4) * 2.6
        box(ax, x, y, 2.3, 0.7, f"read_{f.lower()} / to_{f.lower()}", "blue", 7)
        arrow(ax, (x + 1.15, y), (5.4 if x < 6 else 6.6, 3.1)) if False else None
    ax.text(6, 0.7, "each reader returns a DataFrame; each writer takes one; dtypes are inferred on read", ha="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); save(fig, "pandas_read_write_formats")


def d_numpy_array_creation():
    fig, ax = canvas(12, 5, "NumPy array creation routes")
    st = [("list / tuple", "grey"), ("np.array(...)", "blue"), ("np.zeros / ones / full", "yellow"), ("np.arange / linspace", "purple"), ("np.random.*", "red"), ("ndarray", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.0, 2.0, 1.8, 1.1, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.0 + 1.8, 2.55), (0.2 + (i + 1) * 2.0, 2.55))
    save(fig, "numpy_array_creation")


def d_sql_style_join_flow():
    fig, ax = canvas(12, 5, "Relational thinking: SELECT → WHERE → GROUP BY → ORDER BY")
    st = [("FROM table", "grey"), ("WHERE filter", "blue"), ("GROUP BY keys", "yellow"), ("aggregate", "purple"), ("ORDER BY", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.3 + i * 2.35, 1.9, 2.0, 1.1, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.3 + i * 2.35 + 2.0, 2.45), (0.3 + (i + 1) * 2.35, 2.45))
    ax.text(6, 1.1, "pandas equivalent: df[mask].groupby(keys).agg(...).sort_values(...)", ha="center", fontsize=8)
    save(fig, "sql_vs_pandas_flow")


def d_viz_storytelling_layout():
    fig, ax = canvas(12, 7, "Dashboard layout for a data story")
    ax.add_patch(Rectangle((0.3, 5.6), 11.4, 1.1, fc=C["yellow"], ec="k")); ax.text(6, 6.15, "headline KPI + one-sentence takeaway", ha="center", fontsize=10, fontweight="bold")
    for i, t in enumerate(["KPI 1", "KPI 2", "KPI 3"]):
        ax.add_patch(Rectangle((0.3 + i * 3.9, 4.1), 3.5, 1.1, fc=C["blue"], ec="k")); ax.text(2.05 + i * 3.9, 4.65, t, ha="center")
    ax.add_patch(Rectangle((0.3, 0.4), 7.3, 3.4, fc="white", ec="k")); ax.text(3.9, 2.1, "main chart (trend or comparison)", ha="center", fontsize=9)
    ax.add_patch(Rectangle((7.9, 0.4), 3.8, 3.4, fc="white", ec="k")); ax.text(9.8, 2.1, "supporting detail\n(table or small multiples)", ha="center", fontsize=8)
    save(fig, "dashboard_layout")


def d_colour_accessibility():
    fig, ax = canvas(12, 5, "Colour accessibility checklist")
    items = [("use colour-blind safe palettes (viridis, cividis)", "green"), ("do not rely on red vs green alone", "red"),
             ("add labels or patterns, not only colour", "yellow"), ("check contrast ≥ 4.5:1 for text", "blue")]
    for i, (t, c) in enumerate(items):
        box(ax, 0.5, 3.6 - i * 0.9, 11, 0.7, t, c, 9)
    save(fig, "colour_accessibility_checklist")


def d_svg_vs_png():
    fig, ax = canvas(12, 5, "Image formats for charts: PNG vs SVG vs PDF")
    cols = [("PNG", "raster, fixed size, good for web previews"), ("SVG", "vector, scales cleanly, editable text"), ("PDF", "vector, print and reports")]
    for i, (t, d) in enumerate(cols):
        box(ax, 0.5 + i * 4.0, 2.4, 3.4, 1.0, t, ["yellow", "blue", "green"][i], 12)
        ax.text(2.2 + i * 4.0, 1.9, d, ha="center", fontsize=8)
    save(fig, "image_formats_chart")


def d_3d_sankey_flow_ribbons():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    for k, (c, off, w) in enumerate([(RED, 0, 2.0), (BLUE, 2.5, 1.2), ("#2a9d8f", 5.0, 0.6)]):
        t = np.linspace(0, 1, 60)
        x = 6 * t; y = off + 0.8 * np.sin(np.pi * t); z = w * (1 - t) * 0.5
        ax.plot(x, y, z + 0.05, color=c, lw=1 + w * 2)
        ax.plot(x, y, np.zeros_like(x), color=c, lw=0.5, alpha=0.4)
    ax.set_xlabel("stage"); ax.set_ylabel("flow"); ax.set_zlabel("volume"); ax.view_init(25, -60)
    ax.set_title("3D flow ribbons (sankey-style, illustrative)", fontweight="bold")
    save(fig, "3d_sankey_ribbons")


def d_3d_scatter_matrix_cube():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(6060)
    P = r.multivariate_normal([0, 0, 0], [[1, .6, .2], [.6, 1, .4], [.2, .4, 1]], 300)
    ax.scatter(*P.T, c=P[:, 0], cmap="coolwarm", s=12)
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z"); ax.view_init(20, -55)
    ax.set_title("3D scatter of correlated variables (synthetic)", fontweight="bold")
    save(fig, "3d_correlated_scatter")


# ------------------------------------------------------------------ v27 diagrams
def d_feature_engineering_flow():
    fig, ax = canvas(12, 5, "Feature engineering flow")
    st = [("raw columns", "grey"), ("encode categories\n(one-hot / target)", "blue"), ("scale numbers", "yellow"),
          ("create features\n(ratios, dates)", "purple"), ("select features\n(importance, corr)", "red"), ("model input", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.0, 1.9, 1.7, 1.2, t, c, 7)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.0 + 1.7, 2.5), (0.2 + (i + 1) * 2.0, 2.5))
    save(fig, "feature_engineering_flow")


def d_one_hot_encoding():
    fig, ax = canvas(12, 5, "One-hot encoding of a categorical column")
    cats = ["red", "green", "blue"]; rows = ["red", "blue", "green", "red"]
    for j, t in enumerate(["colour"]):
        ax.add_patch(Rectangle((0.5, 3.4), 2.5, 0.6, fc=C["grey"], ec="k")); ax.text(1.75, 3.7, t, ha="center")
    for i, r in enumerate(rows):
        ax.add_patch(Rectangle((0.5, 2.6 - i * 0.6), 2.5, 0.5, fc="white", ec="#999")); ax.text(1.75, 2.85 - i * 0.6, r, ha="center", fontsize=8)
    arrow(ax, (3.2, 1.8), (4.2, 1.8))
    for j, c in enumerate(cats):
        ax.add_patch(Rectangle((4.5 + j * 1.8, 3.4), 1.7, 0.6, fc=C["yellow"], ec="k")); ax.text(5.35 + j * 1.8, 3.7, c, ha="center")
    for i, r in enumerate(rows):
        for j, c in enumerate(cats):
            ax.add_patch(Rectangle((4.5 + j * 1.8, 2.6 - i * 0.6), 1.7, 0.5, fc=C["blue"] if r == c else "white", ec="#999"))
            ax.text(5.35 + j * 1.8, 2.85 - i * 0.6, "1" if r == c else "0", ha="center", fontsize=8)
    ax.text(6, 0.5, "each category becomes its own 0/1 column; avoid this for very many categories", ha="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 5); save(fig, "one_hot_encoding")


def d_train_test_leakage_timeline():
    fig, ax = canvas(12, 4, "Time-series split: never train on the future")
    ax.add_patch(Rectangle((0.5, 1.5), 6.5, 1.0, fc=C["blue"], ec="k")); ax.text(3.75, 2.0, "train (past)", ha="center")
    ax.add_patch(Rectangle((7.2, 1.5), 2.2, 1.0, fc=C["yellow"], ec="k")); ax.text(8.3, 2.0, "validation", ha="center", fontsize=8)
    ax.add_patch(Rectangle((9.6, 1.5), 2.0, 1.0, fc=C["red"], ec="k")); ax.text(10.6, 2.0, "test (latest)", ha="center", fontsize=8)
    ax.annotate("", xy=(11.8, 1.0), xytext=(0.5, 1.0), arrowprops=dict(arrowstyle="-|>", lw=1.5))
    ax.text(6, 0.4, "time →", ha="center")
    save(fig, "time_series_split")


def d_bagging_vs_boosting():
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax in axes: ax.axis("off"); ax.set_xlim(0, 6); ax.set_ylim(0, 6)
    a, b = axes
    a.set_title("Bagging (parallel)", fontweight="bold")
    for i in range(3):
        box(a, 0.4 + i * 1.9, 3.4, 1.6, 0.9, f"tree {i+1}", "blue", 8)
    box(a, 1.2, 1.2, 3.6, 0.9, "average / vote", "green", 9)
    for i in range(3): arrow(a, (1.2 + i * 1.9, 3.4), (2.8, 2.1))
    b.set_title("Boosting (sequential)", fontweight="bold")
    for i in range(3):
        box(b, 0.4 + i * 1.9, 3.4, 1.6, 0.9, f"tree {i+1}", "purple", 8)
    box(b, 1.2, 1.2, 3.6, 0.9, "sum with weights", "green", 9)
    for i in range(2): arrow(b, (0.4 + i * 1.9 + 1.6, 3.85), (0.4 + (i + 1) * 1.9, 3.85))
    arrow(b, (3.0, 3.2), (3.0, 2.1))
    save(fig, "bagging_vs_boosting")


def d_confusion_multiclass_heat():
    fig, ax = plt.subplots(figsize=(6.5, 5.5)); r = np.random.default_rng(7070)
    M = np.array([[48, 3, 1], [4, 40, 8], [2, 6, 44]])
    im = ax.imshow(M, cmap="Blues")
    for i in range(3):
        for j in range(3): ax.text(j, i, M[i, j], ha="center", va="center", color="k" if M[i, j] < 30 else "w")
    ax.set_xticks(range(3)); ax.set_xticklabels(["cat", "dog", "bird"]); ax.set_yticks(range(3)); ax.set_yticklabels(["cat", "dog", "bird"])
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.grid(False); fig.colorbar(im)
    ax.set_title("Multi-class confusion matrix (illustrative)", fontweight="bold")
    save(fig, "multiclass_confusion_heatmap")


def d_roc_curve_diagram():
    fig, ax = plt.subplots(figsize=(6, 6)); fpr = np.linspace(0, 1, 100)
    for k, (c, lab) in enumerate([(RED, "good model"), (BLUE, "weak model")]):
        tpr = fpr ** (0.25 if k == 0 else 0.7)
        ax.plot(fpr, tpr, color=c, lw=2.5, label=lab)
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="random")
    ax.set_xlabel("false positive rate"); ax.set_ylabel("true positive rate"); ax.legend(loc="lower right")
    ax.set_title("ROC curve (illustrative)", fontweight="bold")
    save(fig, "roc_curve_diagram")


def d_cross_entropy_softmax_flow():
    fig, ax = canvas(12, 5, "From logits to loss: softmax then cross-entropy")
    st = [("logits z", "grey"), ("softmax\np_i = e^z_i / Σe^z_j", "yellow"), ("pick true class p_y", "blue"), ("loss = −log p_y", "red")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.3 + i * 3.0, 1.9, 2.6, 1.3, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.3 + i * 3.0 + 2.6, 2.55), (0.3 + (i + 1) * 3.0, 2.55))
    save(fig, "logits_to_loss_flow")


def d_attention_mask_causal_matrix():
    fig, ax = plt.subplots(figsize=(6, 6)); n = 6
    M = np.tril(np.ones((n, n)))
    ax.imshow(M, cmap="Greens")
    for i in range(n):
        for j in range(n): ax.text(j, i, "1" if M[i, j] else "−∞", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.set_xlabel("key position"); ax.set_ylabel("query position"); ax.grid(False)
    ax.set_title("Causal attention mask (lower triangle)", fontweight="bold")
    save(fig, "causal_mask_matrix")


def d_3d_bias_surface():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    x, y = np.meshgrid(np.linspace(-3, 3, 80), np.linspace(-3, 3, 80))
    Z = (x - 0.5) ** 2 * 0.6 + (y + 0.5) ** 2 * 0.4 + 0.5 * np.exp(-(x ** 2 + y ** 2))
    ax.plot_surface(x, y, Z, cmap="coolwarm", linewidth=0, alpha=0.9)
    ax.set_title("3D error surface: bias shifts the minimum (illustrative)", fontweight="bold"); ax.view_init(35, -60)
    save(fig, "3d_error_surface_bias")


# ------------------------------------------------------------------ v28 diagrams
def d_dl_transfer_learning():
    fig, ax = canvas(12, 6, "Transfer learning: freeze the base, retrain the head")
    box(ax, 0.4, 3.5, 3.4, 1.4, "pretrained backbone\n(frozen weights)", "grey", 9)
    box(ax, 4.3, 3.5, 3.0, 1.4, "new head\n(trainable)", "green", 9)
    box(ax, 7.8, 3.5, 3.8, 1.4, "your classes\n(e.g. 5 flowers)", "yellow", 9)
    arrow(ax, (3.8, 4.2), (4.3, 4.2)); arrow(ax, (7.3, 4.2), (7.8, 4.2))
    ax.text(6, 2.5, "optional step 2: unfreeze top layers and fine-tune with a small learning rate", ha="center", fontsize=8)
    save(fig, "transfer_learning_freeze")


def d_dl_embedding_space_analogy():
    fig, ax = canvas(10, 7, "Embeddings: similar items sit close together")
    pts = {"cat": (2, 5), "dog": (2.8, 5.4), "lion": (3.2, 4.6), "car": (7.5, 2.2), "truck": (8.2, 2.6), "bus": (7.9, 1.6)}
    for n, (x, y) in pts.items():
        c = "#e63946" if n in ("cat", "dog", "lion") else "#1d70b8"
        ax.add_patch(Circle((x, y), 0.25, fc=c, ec="k")); ax.text(x + 0.35, y, n, va="center")
    ax.add_patch(Circle((2.8, 5.0), 1.4, fill=False, ls="--", ec="#e63946")); ax.text(2.8, 6.6, "animals", ha="center", color="#e63946")
    ax.add_patch(Circle((7.9, 2.1), 1.3, fill=False, ls="--", ec="#1d70b8")); ax.text(7.9, 3.7, "vehicles", ha="center", color="#1d70b8")
    ax.set_xlim(0, 10); ax.set_ylim(0, 7.5); save(fig, "embedding_space_clusters")


def d_nlp_pipeline_transformer_inference():
    fig, ax = canvas(12, 5, "Text generation: how an LLM picks the next token")
    st = [("prompt", "grey"), ("tokenise", "blue"), ("forward pass\n→ logits", "purple"), ("softmax with\ntemperature / top-k", "yellow"), ("sample token", "red"), ("append & repeat", "green")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.0, 1.9, 1.7, 1.2, t, c, 7)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.0 + 1.7, 2.5), (0.2 + (i + 1) * 2.0, 2.5))
    save(fig, "llm_next_token_sampling")


def d_k_fold_vs_stratified():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    r = np.random.default_rng(8080)
    for ax, t in zip(axes, ["plain k-fold", "stratified k-fold"]):
        ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off"); ax.set_title(t, fontweight="bold")
        for f in range(4):
            for k in range(20):
                cls = (k % 3) if t.startswith("strat") else r.integers(0, 3)
                col = [RED, BLUE, "#2a9d8f"][cls]
                ax.add_patch(Rectangle((0.3 + k * 0.45, 4.6 - f * 1.0), 0.4, 0.7, fc=col, ec="none", alpha=0.85 if f != k % 4 else 0.25))
            ax.text(-0.1, 4.9 - f * 1.0, f"fold {f+1}", ha="right", fontsize=7)
    save(fig, "kfold_vs_stratified")


def d_pipeline_leakage_safe():
    fig, ax = canvas(12, 6, "Leakage-safe pipeline: split first, then fit on train only")
    box(ax, 0.3, 4.2, 2.4, 1.0, "full data", "grey", 9)
    box(ax, 3.4, 4.2, 2.4, 1.0, "split", "blue", 9)
    box(ax, 6.5, 5.2, 2.6, 0.8, "train → fit scaler + model", "green", 8)
    box(ax, 6.5, 3.0, 2.6, 0.8, "test → transform only", "yellow", 8)
    box(ax, 9.6, 3.0, 2.2, 0.8, "score once", "red", 8)
    arrow(ax, (2.7, 4.7), (3.4, 4.7)); arrow(ax, (5.8, 4.9), (6.5, 5.5)); arrow(ax, (5.8, 4.5), (6.5, 3.4))
    arrow(ax, (9.1, 3.4), (9.6, 3.4)); arrow(ax, (9.1, 5.6), (9.6, 3.8), rad=-0.2)
    save(fig, "leakage_safe_pipeline")


def d_hyperparameter_grid_vs_random():
    fig, axes = plt.subplots(1, 2, figsize=(11, 5)); r = np.random.default_rng(9090)
    axes[0].scatter(*np.meshgrid(np.linspace(0, 1, 4), np.linspace(0, 1, 4)), s=60, color=BLUE)
    axes[0].set_title("grid search (16 points)", fontweight="bold")
    axes[1].scatter(r.random(16), r.random(16), s=60, color=RED)
    axes[1].set_title("random search (16 points)", fontweight="bold")
    for ax in axes: ax.set_xlabel("learning rate (scaled)"); ax.set_ylabel("dropout (scaled)")
    save(fig, "grid_vs_random_search")


def d_viz_small_multiples_layout():
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.5)); r = np.random.default_rng(1010)
    for k, ax in enumerate(axes.ravel()):
        ax.plot(np.cumsum(r.normal(0, 1, 40)), color=plt.get_cmap("tab10")(k), lw=1.5)
        ax.set_title(f"group {k+1}", fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Small multiples: same axes, one panel per group", fontweight="bold")
    save(fig, "small_multiples_layout")


def d_3d_loss_slices():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    x = np.linspace(-2, 2, 60)
    for k, w2 in enumerate([-1, -0.5, 0, 0.5, 1]):
        z = (x - 0.6) ** 2 + (w2 - 0.2) ** 2 * 3 + 0.3 * np.sin(3 * x)
        ax.plot(x, np.full_like(x, w2), z, color=plt.get_cmap("viridis")(k / 4), lw=2)
    ax.set_xlabel("w1"); ax.set_ylabel("w2"); ax.set_zlabel("loss"); ax.view_init(30, -60)
    ax.set_title("3D loss slices across a second weight", fontweight="bold")
    save(fig, "3d_loss_slices")


def d_3d_confusion_cube():
    fig = plt.figure(figsize=(8, 7)); ax = fig.add_subplot(projection="3d")
    r = np.random.default_rng(1111); M = r.integers(0, 50, (4, 4, 3))
    for i in range(4):
        for j in range(4):
            for k in range(3):
                if M[i, j, k] > 20:
                    _cuboid(ax, i, j, k * 1.2, 0.8, 0.8, 0.9, plt.get_cmap("Blues")(M[i, j, k] / 50), 0.85)
    ax.set_xlabel("true class"); ax.set_ylabel("predicted"); ax.set_zlabel("experiment"); ax.view_init(25, -55)
    ax.set_title("3D confusion cube across three runs (synthetic)", fontweight="bold")
    save(fig, "3d_confusion_cube")


# ------------------------------------------------------------------ v30 CUDA diagrams
def d_cuda_thread_hierarchy():
    fig, ax = canvas(12, 7, "CUDA thread hierarchy: grid → blocks → threads")
    box(ax, 0.5, 5.6, 11, 1.0, "Grid (one kernel launch)", "yellow", 10)
    for b in range(3):
        x = 0.8 + b * 3.7
        box(ax, x, 2.8, 3.2, 2.2, f"Block ({b}, 0)\nshared memory", "blue", 9)
        for t in range(4):
            box(ax, x + 0.2 + t * 0.7, 3.0, 0.6, 0.55, f"t{t}", "green", 7)
        ax.plot([6, x + 1.6], [5.6, 5.0], color="#666")
    box(ax, 0.8, 0.8, 10.4, 1.2, "each thread computes  i = blockIdx.x * blockDim.x + threadIdx.x", "grey", 9)
    save(fig, "cuda_thread_hierarchy")


def d_cuda_memory_hierarchy():
    fig, ax = canvas(12, 7, "GPU memory hierarchy (fast = small)")
    lv = [("Registers (per thread)", "fastest, tiny", "#e63946"), ("Shared memory (per block)", "fast, on-chip", "#f4a261"),
          ("L1 / L2 cache", "automatic caching", "#e9c46a"), ("Global memory (VRAM)", "large, slower, coalesce accesses", "#2a9d8f"),
          ("Host RAM (CPU)", "reached over PCIe, slowest", "#1d70b8")]
    for i, (n, d, c) in enumerate(lv):
        y = 5.5 - i * 1.1
        ax.add_patch(Rectangle((0.6 + i * 0.5, y), 10.8 - i, 0.9, fc=c, ec="k", alpha=0.85))
        ax.text(6, y + 0.45, f"{n}  —  {d}", ha="center", va="center", fontsize=9)
    ax.set_ylim(0, 7); save(fig, "gpu_memory_hierarchy")


def d_cuda_host_device_flow():
    fig, ax = canvas(12, 6, "CUDA program flow: host (CPU) and device (GPU)")
    st = [("cudaMalloc\n(GPU memory)", "grey"), ("cudaMemcpy H→D", "blue"), ("kernel<<<grid, block>>>", "red"),
          ("cudaDeviceSynchronize", "yellow"), ("cudaMemcpy D→H", "blue"), ("cudaFree", "grey")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.0, 2.4, 1.7, 1.2, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.0 + 1.7, 3.0), (0.2 + (i + 1) * 2.0, 3.0))
    ax.text(6, 1.4, "the kernel runs on the GPU, asynchronously, until a synchronise or copy waits for it", ha="center", fontsize=8)
    save(fig, "cuda_host_device_flow")


def d_cuda_warp_simt():
    fig, ax = canvas(12, 5, "A warp: 32 threads run the same instruction (SIMT)")
    for t in range(32):
        ax.add_patch(Rectangle((0.3 + t * 0.35, 2.8), 0.3, 0.9, fc=C["blue"], ec="k", lw=0.4))
    ax.text(6, 4.1, "one instruction issued to 32 lanes", ha="center", fontsize=9, fontweight="bold")
    ax.add_patch(Rectangle((0.3, 1.2), 11.2, 0.8, fc=C["yellow"], ec="k"))
    ax.text(6, 1.6, "if threads diverge (if/else), each branch runs in turn: slower", ha="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0.8, 5); save(fig, "cuda_warp_simt")


def d_cuda_coalesced_access():
    fig, ax = canvas(12, 6, "Memory coalescing: adjacent threads, adjacent addresses")
    ax.text(0.3, 4.9, "good (coalesced): thread i reads element i", fontsize=9, fontweight="bold")
    for t in range(12):
        ax.add_patch(Rectangle((0.5 + t * 0.9, 3.9), 0.8, 0.7, fc=C["green"], ec="k"))
        ax.text(0.9 + t * 0.9, 4.25, f"t{t}", ha="center", fontsize=7)
    ax.text(0.3, 2.8, "bad (strided): thread i reads element i × 8", fontsize=9, fontweight="bold")
    for t in range(12):
        ax.add_patch(Rectangle((0.5 + t * 0.9, 1.8), 0.8, 0.7, fc=C["red"], ec="k"))
        ax.text(0.9 + t * 0.9, 2.15, f"t{t}", ha="center", fontsize=7)
    ax.text(6, 0.7, "one memory transaction serves a whole warp when accesses are contiguous", ha="center", fontsize=8)
    ax.set_xlim(0, 12); ax.set_ylim(0, 6); save(fig, "cuda_coalesced_access")


def d_cuda_streams_timeline():
    fig, ax = plt.subplots(figsize=(11, 4)); rows = ["stream 1", "stream 2"]
    jobs = [(0, 0, 2, "copy A", BLUE), (0, 2, 3, "kernel A", RED), (1, 1, 2, "copy B", BLUE), (1, 3, 3, "kernel B", RED)]
    for r, st, d, lab, c in jobs:
        ax.barh(r, d, left=st, color=c, ec="k"); ax.text(st + d / 2, r, lab, ha="center", va="center", color="w", fontsize=8)
    ax.set_yticks([0, 1]); ax.set_yticklabels(rows); ax.set_xlabel("time (arbitrary units)"); ax.invert_yaxis()
    ax.set_title("CUDA streams: copies and kernels overlap across streams", fontweight="bold")
    save(fig, "cuda_streams_timeline")


def d_cuda_occupancy_diagram():
    fig, ax = canvas(12, 5, "Occupancy: keep the SMs busy")
    st = [("many threads per block", "blue"), ("limit registers per thread", "yellow"), ("limit shared memory per block", "purple"), ("more resident warps per SM", "green"), ("hide memory latency", "red")]
    for i, (t, c) in enumerate(st):
        box(ax, 0.2 + i * 2.4, 1.9, 2.1, 1.2, t, c, 8)
        if i < len(st) - 1: arrow(ax, (0.2 + i * 2.4 + 2.1, 2.5), (0.2 + (i + 1) * 2.4, 2.5))
    save(fig, "cuda_occupancy_flow")


def d_3d_cuda_grid():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    for bx in range(3):
        for by in range(3):
            for bz in range(2):
                _cuboid(ax, bx * 1.4, by * 1.4, bz * 1.4, 1.0, 1.0, 1.0, plt.get_cmap("Blues")(0.3 + 0.2 * bz), 0.85)
    ax.set_axis_off(); ax.view_init(25, -60); ax.set_title("3D CUDA grid of blocks (3 × 3 × 2)", fontweight="bold")
    save(fig, "3d_cuda_block_grid")


# ------------------------------------------------------------------ v32 3D diagrams
def d_3d_pipeline_stages_arrow():
    fig = plt.figure(figsize=(11, 5)); ax = fig.add_subplot(projection="3d")
    names = ["Load", "Clean", "Features", "Train", "Evaluate", "Serve"]
    cols = ["#cfe8ff", "#ffd6d6", "#ffe8a3", "#e9c8ff", "#d8f3dc", "#f4a261"]
    for i, (n, c) in enumerate(zip(names, cols)):
        _cuboid(ax, i * 1.6, 0, 0, 1.2, 1.2, 0.6 + 0.2 * i, c, 0.9)
        ax.text(i * 1.6 + 0.6, 0.6, 1.6 + 0.2 * i, n, ha="center", fontsize=8)
    ax.plot([0.9, 9.0], [0.6, 0.6], [0.3, 1.8], "k--", lw=1)
    ax.set_axis_off(); ax.view_init(25, -65); ax.set_title("3D ML pipeline: stages rise in complexity", fontweight="bold")
    save(fig, "3d_ml_pipeline_stages")


def d_3d_sigmoid_softmax_compare():
    fig = plt.figure(figsize=(10, 6)); ax = fig.add_subplot(projection="3d")
    x = np.linspace(-4, 4, 60)
    ax.plot(x, np.zeros_like(x), 1 / (1 + np.exp(-x)), color=RED, lw=2.5, label="sigmoid (binary)")
    ax.plot(x, np.ones_like(x), np.tanh(x), color=BLUE, lw=2.5, label="tanh")
    ax.plot(x, np.full_like(x, 2), np.maximum(0, x), color="#2a9d8f", lw=2.5, label="ReLU")
    ax.set_xlabel("input"); ax.set_ylabel("function"); ax.set_zlabel("output"); ax.legend(fontsize=7); ax.view_init(20, -60)
    ax.set_title("3D activation comparison", fontweight="bold"); save(fig, "3d_activation_compare")


def d_3d_embedding_arithmetic_vectors():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    vecs = {"paris": (3, 1, 2), "france": (2, 0, 1), "berlin": (3, 2, 2), "germany": (2, 1, 1)}
    for n, v in vecs.items():
        ax.quiver(0, 0, 0, *v, color=RED if n in ("paris", "france") else BLUE, arrow_length_ratio=0.1)
        ax.text(*(np.array(v) * 1.08), n, fontsize=8)
    ax.set_title("3D word vectors: capital − country is roughly constant", fontweight="bold"); ax.view_init(25, -55)
    save(fig, "3d_capital_country_vectors")


def d_3d_gradient_boost_residuals():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(1212)
    x = r.uniform(0, 6, 120); y = r.uniform(0, 6, 120); z = np.sin(x) + np.cos(y) + r.normal(0, 0.1, 120)
    ax.scatter(x, y, z, c=z, cmap="viridis", s=12, label="target")
    xx, yy = np.meshgrid(np.linspace(0, 6, 30), np.linspace(0, 6, 30))
    ax.plot_surface(xx, yy, np.sin(xx) + np.cos(yy), alpha=0.35, color="grey", linewidth=0)
    ax.set_title("3D regression: data and fitted surface (illustrative)", fontweight="bold"); ax.view_init(30, -60)
    save(fig, "3d_regression_fit")


def d_3d_classifier_regions():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(1313)
    X = r.uniform(-2, 2, (300, 3)); y = ((X[:, 0] ** 2 + X[:, 1] ** 2 - X[:, 2]) > 0.5).astype(int)
    ax.scatter(*X[y == 0].T, s=10, color=BLUE, label="class 0", alpha=0.6)
    ax.scatter(*X[y == 1].T, s=10, color=RED, label="class 1", alpha=0.6)
    ax.legend(fontsize=7); ax.set_title("3D classifier: two regions in feature space", fontweight="bold"); ax.view_init(20, -55)
    save(fig, "3d_classifier_regions")


def d_3d_cnn_depth_stack():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    shapes = [(28, 28, 1), (14, 14, 8), (7, 7, 16), (1, 1, 64)]
    for i, (h, w, c) in enumerate(shapes):
        sc = 4.0 / max(h, 1)
        _cuboid(ax, 0, i * 2.2, 0, w * sc / 6, 1.2, h * sc / 6, plt.get_cmap("Pastel1")(i), 0.85)
        ax.text(0.4, i * 2.2 + 0.6, 3.5, f"{h}x{w}x{c}", fontsize=8)
    ax.set_axis_off(); ax.view_init(20, -60); ax.set_title("3D CNN: spatial size shrinks, channels grow", fontweight="bold")
    save(fig, "3d_cnn_depth_stack")


def d_3d_attention_head_planes():
    fig = plt.figure(figsize=(10, 7)); ax = fig.add_subplot(projection="3d")
    for h in range(4):
        X, Y = np.meshgrid(np.linspace(0, 4, 15), np.linspace(0, 4, 15))
        Z = np.exp(-((X - 1 - h * 0.6) ** 2 + (Y - 2) ** 2)) * 0.8
        ax.plot_surface(X, Y + h * 5, Z, cmap="magma", alpha=0.8, linewidth=0)
    ax.set_xlabel("query"); ax.set_ylabel("head"); ax.set_zlabel("weight"); ax.view_init(25, -60)
    ax.set_title("3D multi-head attention planes (illustrative)", fontweight="bold"); save(fig, "3d_multihead_planes")


def d_3d_rl_trajectories():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d"); r = np.random.default_rng(1414)
    for k in range(6):
        t = np.linspace(0, 1, 60); x = 3 * t; y = r.normal(0, 0.3) * np.sin(3 * np.pi * t); z = t * (1 + 0.2 * k)
        ax.plot(x, y + k * 0.5, z, lw=1.5, color=plt.get_cmap("plasma")(k / 6))
    ax.set_xlabel("step"); ax.set_ylabel("policy run"); ax.set_zlabel("reward"); ax.view_init(20, -60)
    ax.set_title("3D reinforcement-learning trajectories (synthetic)", fontweight="bold"); save(fig, "3d_rl_trajectories")


def d_3d_data_lake_layers():
    fig = plt.figure(figsize=(9, 8)); ax = fig.add_subplot(projection="3d")
    layers = [("raw", "#eee"), ("cleaned", "#cfe8ff"), ("features", "#ffe8a3"), ("model outputs", "#d8f3dc")]
    for i, (n, c) in enumerate(layers):
        _cuboid(ax, 0, 0, i * 1.4, 4, 3, 0.5, c, 0.9)
        ax.text(2, 1.5, i * 1.4 + 0.7, n, ha="center", fontsize=8)
    ax.set_xlim(0, 4); ax.set_ylim(0, 3); ax.set_zlim(0, 6); ax.set_axis_off(); ax.view_init(20, -60)
    ax.set_title("3D data-lake layers (raw → cleaned → features → outputs)", fontweight="bold"); save(fig, "3d_data_lake_layers")


def d_3d_model_serving_nodes():
    fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(projection="3d")
    nodes = {"client": (0, 0, 0), "gateway": (2, 0, 1), "replica A": (4, -1.5, 2), "replica B": (4, 1.5, 2), "cache": (3, 0, 0.2), "store": (6, 0, 0)}
    for a, b in [("client", "gateway"), ("gateway", "replica A"), ("gateway", "replica B"), ("gateway", "cache"), ("replica A", "store"), ("replica B", "store")]:
        ax.plot(*zip(nodes[a], nodes[b]), color="#777", lw=1.2)
    for n, p in nodes.items():
        ax.scatter(*p, s=300, color=BLUE if "replica" in n else "#e9c46a", edgecolor="k"); ax.text(p[0], p[1], p[2] + 0.4, n, fontsize=8)
    ax.set_axis_off(); ax.view_init(22, -60); ax.set_title("3D model serving topology", fontweight="bold"); save(fig, "3d_serving_topology")


DIAGRAMS = [d_transformer_block, d_bert_vs_gpt, d_encoder_decoder, d_uml_class, d_er_diagram,
            d_flowchart_decision, d_dataflow, d_swimlane, d_gantt, d_timeline, d_tree_hierarchy,
            d_fishbone, d_nn_layers, d_cicd, d_git_branches, d_bpe_merge_tree, d_isometric_blocks,
            d_3d_neural_graph, d_3d_dependency_graph, d_3d_flow_ribbons, d_3d_layer_stack,
            d_pipeline_bpe_flow, d_mindmap_project,
            d_c4_context, d_network_topology, d_decision_tree_model, d_training_sequence, d_venn3,
            d_radial_tree_3d, d_hub_spoke_3d, d_pipeline_parallel_gantt_3d_free, d_concept_map,
            d_rag_pipeline, d_model_serving, d_mlops_loop, d_jupyter_notebook_structure, d_loss_surface_contours,
            d_attention_flow_diagram, d_cnn_feature_map, d_fault_tree, d_kanban, d_okr_tree,
            d_3d_clustered_columns, d_3d_dependency_tiers, d_3d_cube_data_model,
            d_gan_architecture, d_autoencoder, d_gnn_message_passing, d_reinforcement_loop, d_ci_matrix,
            d_api_layers, d_event_storming, d_3d_neural_layers_stack_colored, d_3d_loss_bowl_wells, d_3d_sphere_embedding,
            d_3d_city_of_packages, d_3d_exploded_architecture, d_3d_pipeline_tubes, d_3d_bar_heights_heatmap,
            d_3d_scatter_clusters, d_3d_vector_field_flow, d_3d_cone_attention, d_3d_torus_cycle, d_3d_stacked_bar_timeline, d_3d_knowledge_graph,
            d_sankey_model_flow, d_language_status_map, d_3d_language_landscape, d_3d_compile_pipeline, d_3d_memory_hierarchy, d_3d_thread_pool, d_3d_tensor_slices, d_3d_git_history, d_3d_cost_surface, d_3d_cluster_nodes,
            d_pipeline_ci_cd_detailed, d_erd_notebook_outputs, d_release_branching, d_user_journey,
            d_3d_user_persona_bars, d_3d_sensor_grid_surface, d_3d_star_schema, d_3d_pareto_front, d_3d_timeline_ribbon, d_3d_hexagon_tiles,
            d_ml_lifecycle_cycle, d_hyperparameter_tree, d_inference_timeline, d_quantization_levels, d_distributed_training,
            d_3d_gpu_sm_grid, d_3d_loss_valley_walk, d_3d_embedding_space_clusters, d_3d_bayes_posterior, d_3d_moe_routing, d_3d_knn_neighbourhood, d_3d_layer_norm_slices,
            d_switch_spst_spdt, d_switch_mechanism_snap, d_switch_push_button_3d, d_rotameter_schematic,
            d_rotameter_force_balance, d_3d_rotameter, d_thermometer_liquid_glass, d_thermometer_bimetallic, d_3d_thermocouple,
            d_data_science_lifecycle, d_ml_taxonomy, d_bias_variance, d_overfit_underfit, d_confusion_metrics_diagram,
            d_pandas_dataframe_structure, d_pandas_groupby_split_apply, d_pandas_merge_join_types, d_pandas_real_groupby_chart,
            d_deep_learning_stack, d_neural_network_training_loop, d_3d_feature_importance, d_3d_cnn_filters, d_3d_rnn_unrolled,
            d_numpy_broadcasting, d_numpy_memory_layout, d_numpy_ufunc_pipeline, d_sklearn_pipeline, d_cross_validation_folds,
            d_train_val_test_split, d_data_leakage_flow, d_gradient_descent_steps, d_backprop_graph, d_pytorch_autograd_tape,
            d_tensorflow_graph_tracing, d_keras_model_lifecycle, d_3d_numpy_array_axes, d_3d_loss_landscape_mlp, d_3d_pca_projection_planes, d_3d_pandas_index_cube,
            d_pandas_pivot_table, d_pandas_missing_data, d_pandas_method_chain, d_numpy_vs_python_loop,
            d_sklearn_estimator_api, d_decision_tree_splits, d_random_forest_bagging, d_kmeans_iterations, d_pca_variance_bars,
            d_dl_optimizers_comparison, d_dl_regularisation, d_dl_batchnorm_flow, d_3d_decision_boundary_forest, d_3d_confusion_surface,
            d_cnn_pooling_types, d_cnn_receptive_field, d_rnn_lstm_cell, d_gru_vs_lstm, d_attention_heads_split,
            d_embedding_lookup, d_text_preprocessing_steps, d_sequence_padding_mask, d_3d_lstm_unroll,
            d_3d_positional_heatmap_bars, d_3d_wordvec_arithmetic, d_3d_attention_head_grid,
            d_3d_transformer_stack, d_3d_gradient_flow_tubes, d_3d_sigmoid_surface, d_3d_relu_network_regions,
            d_3d_kernel_convolution, d_3d_dropout_mask, d_3d_adam_moments, d_3d_batch_gradient_noise,
            d_3d_softmax_simplex, d_3d_regularisation_path, d_3d_precision_recall_tradeoff, d_3d_roc_surface,
            d_3d_learning_rate_landscape, d_3d_kmeans_voronoi_like, d_3d_gaussian_process_band, d_3d_svm_margin,
            d_3d_autoencoder_manifold, d_3d_tsne_clusters, d_3d_bootstrap_distribution, d_3d_correlation_bars,
            d_3d_time_series_decomp, d_3d_cluster_silhouette, d_3d_feature_hashing,
            d_python_ecosystem, d_data_cleaning_pipeline, d_data_cleaning_issues, d_missing_data_types,
            d_vision_pipeline, d_vision_tasks, d_cnn_image_filters, d_image_augmentation, d_object_detection_iou,
            d_viz_choose_chart, d_viz_grammar_layers, d_viz_colour_scales, d_dl_cv_cnn_architecture,
            d_3d_image_as_volume, d_3d_data_cleaning_outliers, d_3d_vision_feature_maps,
            d_ml_model_selection_flow, d_ml_workflow_loop, d_deep_learning_training_curves_diag, d_pandas_read_write_formats,
            d_numpy_array_creation, d_sql_style_join_flow, d_viz_storytelling_layout, d_colour_accessibility, d_svg_vs_png,
            d_3d_sankey_flow_ribbons, d_3d_scatter_matrix_cube,
            d_feature_engineering_flow, d_one_hot_encoding, d_train_test_leakage_timeline, d_bagging_vs_boosting,
            d_confusion_multiclass_heat, d_roc_curve_diagram, d_cross_entropy_softmax_flow, d_attention_mask_causal_matrix,
            d_3d_bias_surface,
            d_dl_transfer_learning, d_dl_embedding_space_analogy, d_nlp_pipeline_transformer_inference, d_k_fold_vs_stratified,
            d_pipeline_leakage_safe, d_hyperparameter_grid_vs_random, d_viz_small_multiples_layout, d_3d_loss_slices, d_3d_confusion_cube,
            d_cuda_thread_hierarchy, d_cuda_memory_hierarchy, d_cuda_host_device_flow, d_cuda_warp_simt,
            d_cuda_coalesced_access, d_cuda_streams_timeline, d_cuda_occupancy_diagram, d_3d_cuda_grid,
            d_3d_pipeline_stages_arrow, d_3d_sigmoid_softmax_compare, d_3d_embedding_arithmetic_vectors, d_3d_gradient_boost_residuals,
            d_3d_classifier_regions, d_3d_cnn_depth_stack, d_3d_attention_head_planes, d_3d_rl_trajectories,
            d_3d_data_lake_layers, d_3d_model_serving_nodes,
            d_bpe_vocab_growth, d_softmax_entropy_curve, d_residual_block, d_inception_module,
            d_grouped_bars_model_size, d_hierarchical_treemap_3d, d_3d_parametric_helix_pair,
            d_3d_error_surface_convergence, d_3d_confusion_bars, d_3d_manifold_swiss_roll]

if __name__ == "__main__":
    for fn in DIAGRAMS:
        fn()
    print(f"\nDone: {N} diagrams")
