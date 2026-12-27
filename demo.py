"""Standalone soil quality teaching example. No private inputs."""
import csv
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "demo-output"
NAMES = ("Organic C", "Beta-glucosidase", "Porosity", "Bulk density",
         "Exchangeable Na", "Sodium saturation")
DIRECTION = np.array([1, 1, 1, -1, -1, -1])


def simulate(seed=42):
    """Generate three correlated pairs in arbitrary units, without yield data."""
    rng = np.random.default_rng(seed)
    farms = np.repeat(np.arange(1, 11), 12)
    factors = rng.normal(size=(10, 3))[farms - 1] * .55 + rng.normal(size=(120, 3))
    signals = np.repeat(factors, 2, axis=1) * [1, 1, 1, -1, 1, 1]
    return farms, np.exp(.24 * signals + rng.normal(0, .095, signals.shape))


def check(x):
    if (x.ndim != 2 or x.shape[1] != len(NAMES) or not len(x)
            or not np.isfinite(x).all() or (x < 0).any()):
        raise ValueError("Expected complete, finite, nonnegative indicator rows")


def select(eigen, loadings):
    # Pick one unique representative per retained component, in variance order.
    selected = []
    for col in loadings[:, eigen > 1].T:
        available = [j for j in range(len(col)) if j not in selected]
        selected.append(max(available, key=lambda j: abs(col[j])))
    if not selected:
        raise ValueError("No component retained")
    return selected


def fit(x):
    check(x)
    if len(x) <= len(NAMES) or np.any(np.ptp(x, axis=0) == 0):
        raise ValueError("Need more rows than indicators and nonconstant columns")
    std = x.std(axis=0, ddof=1)
    if not np.isfinite(std).all() or (std == 0).any():
        raise ValueError("Invalid calibration scale")
    z = (x - x.mean(axis=0)) / std
    _, singular, axes = np.linalg.svd(z, full_matrices=False)
    eigen = singular**2 / (len(x) - 1)
    loadings = axes.T * np.sqrt(eigen)
    selected = select(eigen, loadings)
    return x.min(axis=0), x.max(axis=0), eigen, loadings, selected


def score(x, model):
    check(x)
    low, high, _, _, selected = model
    scaled = np.clip((x - low) / (high - low), 0, 1)
    scores = np.where(DIRECTION > 0, scaled, 1 - scaled)
    return scores, scores.mean(axis=1), scores[:, selected].mean(axis=1)


def save(name, header, rows):
    with (OUT / name).open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)


def plot(model, train, full, compact):
    from matplotlib.figure import Figure

    _, _, eigen, load, selected = model
    fig = Figure(figsize=(11, 5))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=.18, right=.96, bottom=.19, top=.71, wspace=.42)
    fig.text(.04, .90, "Soil quality scores from synthetic orchards", size=18, weight="bold")
    fig.text(.04, .83, "120 orchards   /   8 calibration farms   /   2 held-out farms   /   No yield data used", size=11)
    n = len(selected)
    cells = np.abs(load[:, :n])
    left.imshow(cells, cmap="Greys", vmin=0, vmax=1, aspect="auto")
    left.set_yticks(range(len(NAMES)), NAMES)
    left.set_xticks(range(n), [f"PC{i+1}\n{v / eigen.sum():.1%}" for i, v in enumerate(eigen[:n])])
    for (i, j), value in np.ndenumerate(cells):
        left.text(j, i, f"{value:.3f}" + (" *" if selected[j] == i else ""),
                  ha="center", va="center", color="white" if value > .55 else "black")
    left.set_title("Absolute PCA loadings", loc="left", weight="bold", pad=10)
    fig.text(.18, .035, "* Selected for the compact index", size=9)
    right.plot([0, 1], [0, 1], "--", color=".5", lw=1)
    right.scatter(full[train], compact[train], s=17, color=".62", label="Calibration")
    right.scatter(full[~train], compact[~train], s=29, marker="^", facecolors="none",
                  edgecolors=".1", label="Held out")
    right.set(xlim=(0, 1), ylim=(0, 1), xlabel="Six-indicator index", ylabel="Compact index")
    right.set_title("Agreement between indices", loc="left", weight="bold", pad=10)
    right.legend(frameon=False, fontsize=9)
    right.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "synthetic_sqi.png", dpi=160)


def calibrate(farms, x):
    train = farms <= 8
    model = fit(x[train])
    return train, model


def stability():
    """Compare unordered selections with seed 42, always excluding farms 9 and 10."""
    farms, x = simulate(42)
    reference = set(calibrate(farms, x)[1][-1])
    for seed, omitted in ([(i, 0) for i in range(100)] + [(42, i) for i in range(1, 9)]):
        farms, x = simulate(seed)
        _, _, eigen, loadings, selected = fit(x[(farms <= 8) & (farms != omitted)])
        chosen = set(selected)
        gaps = []
        for pc in range(len(selected)):
            eligible = sorted(abs(v) for j, v in enumerate(loadings[:, pc])
                              if j not in selected[:pc])
            gaps.append(eligible[-1] - eligible[-2])
        yield (seed, omitted, len(selected), " | ".join(NAMES[j] for j in sorted(chosen)),
               len(chosen & reference) / len(chosen | reference),
               min(abs(eigen - 1)), min(gaps))


def main():
    farms, x = simulate()
    train, model = calibrate(farms, x)
    low, high, eigen, loadings, selected = model
    scaled, full, compact = score(x, model)
    OUT.mkdir(exist_ok=True)
    save("orchards.csv", ["orchard", "farm", "split", *NAMES],
         ([i+1, farm, "calibration" if train[i] else "held-out", *x[i]] for i, farm in enumerate(farms)))
    save("indicators.csv", ["indicator", "direction", "min", "max", "chosen_for",
                            *[f"PC{i+1}" for i in range(len(NAMES))]],
         ([name, int(DIRECTION[i]), low[i], high[i],
           f"PC{selected.index(i)+1}" if i in selected else "", *loadings[i]]
          for i, name in enumerate(NAMES)))
    save("variance.csv", ["PC", "eigenvalue", "fraction", "retained"],
         ([i+1, v, v/eigen.sum(), int(v > 1)] for i, v in enumerate(eigen)))
    save("scores.csv", ["orchard", *NAMES, "full", "compact", "outside_calibration"],
         ([i+1, *values, full[i], compact[i], int(((x[i] < low) | (x[i] > high)).sum())]
          for i, values in enumerate(scaled)))
    save("stability.csv", ["seed", "omitted_farm", "retained", "indicators",
                           "jaccard_vs_42", "min_kaiser_distance", "min_loading_gap"], stability())
    plot(model, train, full, compact)
    print("Synthetic demo saved in", OUT)


if __name__ == "__main__":
    main()
