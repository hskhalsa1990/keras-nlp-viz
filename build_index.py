"""Build INDEX.md: every PNG in this folder, grouped by kind (2D chart, 3D, diagram)."""
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def kind(name: str) -> str:
    if name.startswith("chart_"):
        return "Chart (data or concept)"
    if "3d" in name:
        return "3D diagram"
    return "Diagram"


def topic(name: str) -> str:
    base = re.sub(r"^(chart|diagram)_\d+_", "", name[:-4])
    base = re.sub(r"^3d_", "", base)
    return base.replace("_", " ")


rows = []
for p in sorted(HERE.glob("*.png"), key=lambda x: (kind(x.name), x.name)):
    rows.append((kind(p.name), topic(p.name), p.name))

lines = ["# Image index", "", f"{len(rows)} images in this folder. Regenerate with `make all`.", ""]
current = None
for k, t, n in rows:
    if k != current:
        current = k
        lines += ["", f"## {k}", "", "| Topic | File |", "|---|---|"]
    lines.append(f"| {t} | `{n}` |")
(HERE / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("INDEX.md written with", len(rows), "images")
