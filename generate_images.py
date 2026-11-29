"""Procedural images (not photographs): fractals, noise, synthetic scenes, sample CV inputs.

  python generate_images.py   ->  image_NN_<name>.png in this folder
Everything is computed from maths or random seeds, so no camera or download is needed.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
N = 0


def save(img, name, cmap="viridis"):
    global N
    N += 1
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap=cmap); ax.axis("off"); ax.set_title(name.replace("_", " "), fontsize=10)
    fig.savefig(HERE / f"image_{N:02d}_{name}.png", bbox_inches="tight", facecolor="white", dpi=110)
    plt.close(fig); print("saved", N, name)


def mandelbrot(w=600, h=600, it=120):
    x = np.linspace(-2.2, 1.0, w); y = np.linspace(-1.5, 1.5, h)
    C = x[None, :] + 1j * y[:, None]; Z = np.zeros_like(C); M = np.zeros(C.shape)
    for k in range(it):
        mask = np.abs(Z) <= 2
        Z[mask] = Z[mask] ** 2 + C[mask]; M[mask] = k
    return M


def julia(c=-0.8 + 0.156j, w=600, h=600, it=120):
    x = np.linspace(-1.5, 1.5, w); y = np.linspace(-1.5, 1.5, h)
    Z = x[None, :] + 1j * y[:, None]; M = np.zeros(Z.shape)
    for k in range(it):
        mask = np.abs(Z) <= 2
        Z[mask] = Z[mask] ** 2 + c; M[mask] = k
    return M


def value_noise(size=256, cells=8, seed=0):
    r = np.random.default_rng(seed); g = r.random((cells + 1, cells + 1))
    xs = np.linspace(0, cells, size); X, Y = np.meshgrid(xs, xs)
    x0 = np.floor(X).astype(int); y0 = np.floor(Y).astype(int)
    x0 = np.minimum(x0, cells - 1); y0 = np.minimum(y0, cells - 1)
    fx = X - x0; fy = Y - y0; sx = fx * fx * (3 - 2 * fx); sy = fy * fy * (3 - 2 * fy)
    a = g[y0, x0]; b = g[y0, x0 + 1]; c = g[y0 + 1, x0]; d = g[y0 + 1, x0 + 1]
    return (a * (1 - sx) + b * sx) * (1 - sy) + (c * (1 - sx) + d * sx) * sy


def scene(seed=1, size=256):
    r = np.random.default_rng(seed); img = np.zeros((size, size, 3))
    yy, xx = np.mgrid[0:size, 0:size]
    img[..., 2] = np.linspace(0.9, 0.5, size)[:, None]           # sky gradient
    img[yy > size * 0.65] = [0.2, 0.55, 0.25]                    # ground
    for _ in range(5):                                           # soft circles (sun, trees, ball)
        cx, cy, rad = r.integers(20, size - 20), r.integers(40, size - 60), r.integers(10, 30)
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < rad ** 2
        img[m] = r.random(3)
    return img


def checker_with_perspective(size=256, horizon=0.4, cell=0.5):
    """Floor plane seen from a camera: rows below the horizon map to depth z = 1/(y - horizon)."""
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    y = yy / size; x = xx / size - 0.5
    below = y > horizon
    z = np.where(below, 1 / np.maximum(y - horizon, 1e-6), 0)
    X = np.where(below, x * z, 0)
    img = ((np.floor(X / cell) + np.floor(z / cell)) % 2)
    img = np.where(below, img, 0.85)
    return img


def sample_digits(seed=7):
    r = np.random.default_rng(seed); tiles = []
    for d in range(10):
        t = np.zeros((28, 28))
        yy, xx = np.mgrid[0:28, 0:28]
        t += np.exp(-((xx - 14) ** 2 + (yy - 14) ** 2) / (2 * (5 + d % 3) ** 2)) * (d / 10 + 0.2)
        t += r.normal(0, 0.05, t.shape)
        tiles.append(np.clip(t, 0, 1))
    return np.hstack(tiles)


def gallery_numbers(size=64):
    r = np.random.default_rng(3); return r.random((size, size))


save(mandelbrot(), "mandelbrot_set", "inferno")
save(julia(), "julia_set", "magma")
save(julia(c=0.285 + 0.01j), "julia_set_alt", "twilight")
save(value_noise(seed=1), "value_noise_smooth", "gray")
save(sum(value_noise(seed=s, cells=c) / c for s, c in [(2, 4), (3, 8), (4, 16)]), "fractal_noise_octaves", "terrain")
save(scene(seed=1), "synthetic_scene_a", None)
save(scene(seed=9), "synthetic_scene_b", None)
save(checker_with_perspective(), "perspective_checkerboard", "gray")
save(sample_digits(), "synthetic_digits_strip", "gray")
save(gallery_numbers(), "random_noise_image", "gray")
save(np.sin(np.linspace(0, 20, 400))[None, :] * np.cos(np.linspace(0, 20, 400))[:, None], "wave_interference", "RdBu")
save(np.hypot(*np.gradient(value_noise(seed=5, cells=6))), "gradient_magnitude_map", "hot")
print("done", N, "images")
