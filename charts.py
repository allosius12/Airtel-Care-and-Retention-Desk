"""Chart contract for Part C. Each function returns a matplotlib Figure and never saves a file."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets[tickets["resolution_hours"].notna() & tickets["city"].isin(METROS)]
    means = closed.groupby("city")["resolution_hours"].mean().reindex(METROS)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(means.index, means.values, color="#4c72b0")
    for i, v in enumerate(means.values):
        ax.text(i, v + 0.3, f"{v:.1f}", ha="center")
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Mean resolution time (hours)")
    top = means.idxmax()
    ax.set_title(f"{top} is slowest: {means.max():.1f} h on average")
    return fig


def chart_resolution_hist(tickets):
    x = tickets["resolution_hours"].dropna()
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(x, bins=30, color="#4c72b0", edgecolor="white")
    ax.axvline(x.median(), color="black", linestyle="--")
    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Median ticket closes in {x.median():.1f} h, but the tail runs to {x.max():.0f} h")
    return fig


def chart_corr_heatmap(features):
    corr = features.select_dtypes("number").corr()
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)))
    ax.set_xticklabels(corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)))
    ax.set_yticklabels(corr.columns)
    fig.colorbar(im, ax=ax, label="Pearson r")
    off = corr.where(~np.eye(len(corr), dtype=bool)).abs().stack()
    (a, b), r = off.idxmax(), corr.loc[off.idxmax()]
    ax.set_title(f"Strongest link: {a} vs {b}, r = {r:.2f}")
    fig.tight_layout()
    return fig
