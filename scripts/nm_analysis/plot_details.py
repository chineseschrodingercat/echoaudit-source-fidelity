"""Place observations at their measured values and keep the annotations legible.

Restyled copy: open frames, one type ladder, one symbol size per panel.
"""

import numpy as np
from scipy.spatial import cKDTree
from matplotlib.collections import QuadMesh
from matplotlib.text import Text

FRAME = dict(boxstyle="square,pad=0.23", facecolor="white", edgecolor="black", linewidth=0.5)

FRAME_WIDTH = 0.6
TYPE_LADDER = (5.5, 6.0, 7.0, 8.0)  # ticks and notes, axis labels, panel titles, panel letters


def snap(size):
    """Map any requested size to the nearest role in the type ladder."""
    if size < 5.75:
        return TYPE_LADDER[0]
    if size < 6.45:
        return TYPE_LADDER[1]
    if size < 7.6:
        return TYPE_LADDER[2]
    return TYPE_LADDER[3]


def frame_axes(ax):
    """Left and bottom axes only; a full thin border only around images and heat maps."""
    if not ax.axison:
        return
    if "outline" in ax.spines:
        border = ax.spines["outline"]
        border.set_visible(True)
        border.set_color("black")
        border.set_linewidth(0.5)
        ax.tick_params(direction="out", color="black", width=0.5, length=2.0)
        return
    mode = getattr(ax, "_frame", None)  # None: open, or boxed around an image; "box"; "none"
    if mode is None:
        image = bool(ax.images) or any(isinstance(c, QuadMesh) for c in ax.collections)
        mode = "box" if image else "open"
    ax.set_frame_on(True)
    for edge in ("left", "bottom", "right", "top"):
        spine = ax.spines[edge]
        spine.set_visible(mode == "box" or (mode == "open" and edge in ("left", "bottom")))
        spine.set_edgecolor("black")
        spine.set_linewidth(FRAME_WIDTH)
        spine.set_zorder(6)
    if getattr(ax, "_xbounds", None):  # the axis line stops at the last tick when the limit only makes room for labels
        ax.spines["bottom"].set_bounds(*ax._xbounds)
    if mode == "none":
        ax.tick_params(which="both", length=0, top=False, right=False, pad=2.5)
        return
    ax.tick_params(which="major", direction="out", top=False, right=False, color="black",
                   width=FRAME_WIDTH, length=2.4, pad=2.2)
    ax.tick_params(which="minor", direction="out", top=False, right=False, color="black",
                   width=0.45, length=1.4)


def finish(fig):
    for item in fig.findobj(Text):
        item.set_color("black")
        item.set_fontfamily("Arial")
        item.set_fontsize(snap(item.get_fontsize()))
        if item.get_bbox_patch() is not None:
            item.set_bbox(FRAME)
    for item in fig.texts:  # panel titles in regular weight beside the bold panel letter
        if item.get_fontsize() == TYPE_LADDER[2]:
            item.set_fontweight("normal")
    fig.canvas.draw()
    for ax in fig.axes:
        queued = getattr(ax, "_observations", [])
        if queued:
            # one symbol size for every group of a panel: the size the densest group needs
            common = min(_layout(ax, c, v, w, d + 0.32)[0] for c, v, _, w, d in queued)
            for args in queued:
                swarm(ax, *args, start=common)
        frame_axes(ax)
    fig.canvas.draw()
    import os
    if os.environ.get("ECHOAUDIT_LAYOUT_CHECK"):
        layout_report(fig, getattr(fig, "_stem", ""))


def queue(ax, center, values, colors, width, diameter):
    if not hasattr(ax, "_observations"):
        ax._observations = []
    ax._observations.append((center, values, colors, width, diameter))


def _layout(ax, center, values, width, start):
    """Pack symbols along the categorical axis in physical units, including on log scales."""
    z = np.asarray(values, float)
    pix = ax.figure.dpi / 72
    y = ax.transData.transform(np.c_[np.full(len(z), center), z])[:, 1] / pix
    scale = ax.bbox.width / np.ptp(ax.get_xlim()) / pix
    if not len(z):
        return start, np.zeros(0), scale
    order = np.argsort(y, kind="stable")
    width = width * scale
    for step in np.geomspace(start, 0.45, 45):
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
    return step, dx, scale


def swarm(ax, center, values, colors, width, diameter, start=None):
    z = np.asarray(values, float)
    if not len(z):
        return
    step, dx, scale = _layout(ax, center, z, width, diameter + 0.32 if start is None else start)
    ax.scatter(
        center + dx / scale,
        z,
        c=colors,
        s=(step * 0.78) ** 2,
        edgecolors="white",
        linewidth=0.1,
        alpha=0.94,
        zorder=4,
    )


def points(ax, x, y, colors, maximum=2.7):
    """Every observation at its coordinates and at one size; overlaps show through."""
    ax.scatter(x, y, s=(0.95 * maximum) ** 2, c=colors, edgecolors="white", linewidths=0.3,
               alpha=0.85, zorder=4)


def paired(ax, x, y, rows, c1, c2, size=11):
    """Separate the endpoints of near ties along the categorical axis."""
    for i, a, b in zip(rows, x, y):
        delta = 0.19 if abs(a - b) < 0.105 else 0
        ax.plot([a, b], [i - delta, i + delta], lw=0.8, color=c2, zorder=2)
        ax.scatter(
            [a, b],
            [i - delta, i + delta],
            c=[c1, c2],
            s=size,
            edgecolors="white",
            lw=0.3,
            zorder=4,
        )



def layout_report(fig, stem=""):
    """List text that overlaps other text or leaves the canvas (set ECHOAUDIT_LAYOUT_CHECK=1)."""
    rend = fig.canvas.get_renderer()
    hidden = set()
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tick in list(axis.get_major_ticks()) + list(axis.get_minor_ticks()):
                if not lo - 1e-9 <= tick.get_loc() <= hi + 1e-9:
                    hidden.update((id(tick.label1), id(tick.label2)))
    items = []
    for t in fig.findobj(Text):
        if id(t) in hidden or not t.get_visible() or not t.get_text().strip():
            continue
        ax = t.axes
        if ax is not None and not ax.get_visible():
            continue
        try:
            bb = t.get_window_extent(rend)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        items.append((t.get_text().replace("\n", " ")[:38], bb))
    W, H = fig.canvas.get_width_height()
    out = [a for a, bb in items if bb.x0 < -1 or bb.y0 < -1 or bb.x1 > W + 1 or bb.y1 > H + 1]
    hits = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            a, b = items[i][1], items[j][1]
            w = min(a.x1, b.x1) - max(a.x0, b.x0)
            h = min(a.y1, b.y1) - max(a.y0, b.y0)
            if w > 1.0 and h > 1.0 and w * h > 0.04 * min(a.width * a.height, b.width * b.height):
                hits.append((items[i][0], items[j][0]))
    print(f"LAYOUT {stem}: outside={out} overlaps={hits}")
