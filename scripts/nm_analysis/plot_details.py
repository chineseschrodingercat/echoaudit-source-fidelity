"""Place observations at their measured values and keep the annotations legible."""

import numpy as np
from scipy.spatial import cKDTree
from matplotlib.text import Text

FRAME = dict(boxstyle="square,pad=0.23", facecolor="white", edgecolor="black", linewidth=0.52)


FRAME_WIDTH = 1.05


def frame_axes(ax):
    """Keep the axis limits and draw a complete border, even on reversed axes."""
    if not ax.axison:
        return
    if "outline" in ax.spines:
        border = ax.spines["outline"]
        border.set_visible(True)
        border.set_color("black")
        border.set_linewidth(FRAME_WIDTH)
        return
    ax.set_frame_on(True)
    for edge in ("left", "bottom", "right", "top"):
        spine = ax.spines[edge]
        spine.set_visible(True)
        bounds = ax.get_xbound() if edge in ("bottom", "top") else ax.get_ybound()
        spine.set_bounds(*bounds)
        spine.set_edgecolor("black")
        spine.set_linewidth(FRAME_WIDTH)
        spine.set_capstyle("projecting")
        spine.set_zorder(6)
    ax.tick_params(direction="out", top=False, right=False, color="black", width=0.75)


def finish(fig):
    for item in fig.findobj(Text):
        item.set_color("black")
        item.set_fontfamily("Arial")
        item.set_fontsize(max(item.get_fontsize(), 5.05))
        if item.get_bbox_patch() is not None:
            item.set_bbox(FRAME)
    fig.canvas.draw()
    for ax in fig.axes:
        for args in getattr(ax, "_observations", []):
            swarm(ax, *args)
        frame_axes(ax)
    fig.canvas.draw()


def queue(ax, center, values, colors, width, diameter):
    if not hasattr(ax, "_observations"):
        ax._observations = []
    ax._observations.append((center, values, colors, width, diameter))


def swarm(ax, center, values, colors, width, diameter):
    """Pack symbols along the categorical axis in physical units, including on log scales."""
    z = np.asarray(values, float)
    if not len(z):
        return
    pix = ax.figure.dpi / 72
    y = ax.transData.transform(np.c_[np.full(len(z), center), z])[:, 1] / pix
    scale = ax.bbox.width / np.ptp(ax.get_xlim()) / pix
    order = np.argsort(y, kind="stable")
    width *= scale
    for step in np.geomspace(diameter + 0.32, 0.45, 45):
        dx = np.zeros(len(y))
        lanes = np.arange(step * 0.52, width - step * 0.3, step)
        lanes = np.column_stack([-lanes, lanes]).ravel()
        for k, idx in enumerate(order):
            earlier = order[:k]
            near = earlier[(y[idx] - y[earlier]) < step]
            mask = (np.abs(lanes[:, None] - dx[near]) > 0.25 * step).all(axis=1)
            if not mask.any():
                break
            dx[idx] = lanes[np.argmax(mask)]
        else:
            break
    else:
        raise ValueError("Observation strip too narrow")
    delta = np.c_[dx, y]
    if len(y) > 1 and cKDTree(delta).query(delta, k=2)[0][:, 1].min() < step * 0.985:
        raise ValueError("Swarm separation failed")
    ax.scatter(
        center + dx / scale,
        z,
        c=colors,
        s=(step * 0.78) ** 2,
        edgecolors="white",
        linewidth=0.095,
        alpha=0.94,
        zorder=4,
    )


def points(ax, x, y, colors, maximum=2.7):
    """Limit the radius of close neighbours without shifting their coordinates."""
    xy = np.c_[x, y]
    pos = ax.transData.transform(xy) * 72 / ax.figure.dpi
    d = cKDTree(pos).query(pos, k=2)[0][:, 1]
    sizes = np.minimum(0.88 * d, maximum)
    ax.scatter(x, y, s=sizes**2, c=colors, edgecolors="none", zorder=4)


def paired(ax, x, y, rows, c1, c2, size=11):
    """Separate the endpoints of near ties along the categorical axis."""
    for i, a, b in zip(rows, x, y):
        delta = 0.19 if abs(a - b) < 0.105 else 0
        ax.plot([a, b], [i - delta, i + delta], lw=0.79, color=c2, zorder=2)
        ax.scatter(
            [a, b],
            [i - delta, i + delta],
            c=[c1, c2],
            s=size,
            edgecolors="white",
            lw=0.27,
            zorder=4,
        )
