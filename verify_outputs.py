"""Check every generated PNG exists, opens, and is not blank. Run after the generators."""
import sys
from pathlib import Path
import numpy as np
import matplotlib.image as mpimg

HERE = Path(__file__).resolve().parent
bad = []
pngs = sorted(HERE.glob("*.png"))
for p in pngs:
    img = mpimg.imread(p)
    if img.size == 0 or np.nanstd(img[..., :3]) < 1e-3:
        bad.append(p.name)
print(f"{len(pngs)} PNG files checked")
print("gallery.html present:", (HERE / "gallery.html").exists())
if bad:
    print("BLANK OR BROKEN:", *bad, sep="\n  "); sys.exit(1)
print("all images look valid")
