"""Project checks. Run with:  python test_project.py   or   make test

They do not need Keras, PyTorch, TensorFlow, or a GPU.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
failures = []


def check(cond, msg):
    if not cond:
        failures.append(msg)


def test_flat_layout():
    subdirs = [p for p in HERE.iterdir() if p.is_dir() and not p.name.startswith(".")]
    check(not subdirs, f"sub-folders found: {[p.name for p in subdirs]}")


def test_required_files():
    for f in ["README.md", "LICENSE", "CONTRIBUTING.md", "CHANGELOG.md", "requirements.txt",
              "Makefile", "generate_charts.py", "generate_diagrams.py", "generate_images.py",
              "generate_comparisons.py", "verify_outputs.py", "build_index.py", "keras_nlp_viz.ipynb"]:
        check((HERE / f).exists(), f"missing file: {f}")


def test_notebook_is_valid_json():
    nb = json.loads((HERE / "keras_nlp_viz.ipynb").read_text(encoding="utf-8"))
    check(nb.get("nbformat") == 4, "notebook is not nbformat 4")
    check(len(nb["cells"]) > 0, "notebook has no cells")


def test_python_sources_parse():
    import ast
    for p in HERE.glob("*.py"):
        try:
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
        except SyntaxError as e:
            check(False, f"syntax error in {p.name}: {e}")


def test_no_stale_app_references():
    for f in ["README.md", "Makefile", "INDEX.md"]:
        p = HERE / f
        if p.exists():
            t = p.read_text(encoding="utf-8")
            check("gallery.html" not in t, f"stale gallery.html reference in {f}")


def test_index_matches_files():
    idx = HERE / "INDEX.md"
    if not idx.exists():
        return
    listed = set(re.findall(r"`([^`]+\.png)`", idx.read_text(encoding="utf-8")))
    actual = {p.name for p in HERE.glob("*.png")}
    check(listed == actual, f"INDEX.md out of date: {len(actual - listed)} missing, {len(listed - actual)} extra")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
    if failures:
        print("FAILED:")
        for f in failures:
            print("  -", f)
        sys.exit(1)
    print("all project checks passed")
