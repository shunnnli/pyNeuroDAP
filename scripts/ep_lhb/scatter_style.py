"""Shared visual conventions for EP→LHb association plots."""
import numpy as np

NOMINAL = "#fff1ce"
ADJUSTED = "#d7f2e4"
INK = "#345689"


def highlight(ax, p, adjusted=None):
    """Tint only panels passing a displayed test. Preserve the default otherwise."""
    if adjusted is not None and adjusted < .05:
        ax.set_facecolor(ADJUSTED)
    elif p < .05:
        ax.set_facecolor(NOMINAL)


def mean_fit(x, y, grid=None):
    """OLS fitted mean and pointwise standard error, evaluated within the data range."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    keep = np.isfinite(x) & np.isfinite(y)
    x, y = x[keep], y[keep]
    if len(x) < 3 or np.ptp(x) == 0:
        return None
    if grid is None:
        grid = np.linspace(x.min(), x.max(), 128)
    dx = x - x.mean()
    ssx = dx @ dx
    beta = dx @ (y - y.mean()) / ssx
    fit = y.mean() + beta * (grid - x.mean())
    residual = y - y.mean() - beta * dx
    mse = (residual @ residual) / (len(x) - 2)
    se = np.sqrt(mse * (1 / len(x) + (grid - x.mean())**2 / ssx))
    return grid, fit, se


def trend(ax, x, y, color=INK):
    """One row per independent observation, e.g. mouse or matched pair."""
    result = mean_fit(x, y)
    if result is None:
        return
    grid, fit, se = result
    ax.fill_between(grid, fit-se, fit+se, color=color, alpha=.18, lw=0, zorder=.6)
    ax.plot(grid, fit, color=color, lw=1.85, zorder=1.1)


def grouped_trend(ax, data, x, y, group, *, color=INK):
    """Equally weight fitted lines within units. Never treat nested sites as replicates."""
    transform = ax.xaxis.get_transform()
    curves = []
    for _, g in data.groupby(group):
        xv = np.asarray(g[x], float)
        xv = transform.transform(xv)
        result = mean_fit(xv, g[y])
        if result is not None:
            curves.append(result[:2])
    if not curves:
        return
    # Keep the same set of units along the entire line. Avoid extrapolation.
    left = max(u[0] for u, _ in curves)
    right = min(u[-1] for u, _ in curves)
    if right <= left:
        return
    u = np.linspace(left, right, 128)
    fits = np.array([np.interp(u, grid, fit) for grid, fit in curves])
    u = transform.inverted().transform(u)
    center = fits.mean(axis=0)
    if len(fits) > 1:
        se = fits.std(axis=0, ddof=1) / np.sqrt(len(fits))
        ax.fill_between(u, center-se, center+se, color=color, alpha=.2, lw=0)
    ax.plot(u, center, color=color, lw=2, zorder=2.5)


def plane_trend(ax, x, y):
    """Fit the mouse centroids on the displayed current-plane scales."""
    tx, ty = ax.xaxis.get_transform(), ax.yaxis.get_transform()
    result = mean_fit(tx.transform(np.asarray(x)), ty.transform(np.asarray(y)))
    if result is None:
        return
    u, fit, se = result
    xv = tx.inverted().transform(u)
    back = ty.inverted().transform
    ax.fill_between(xv, back(fit-se), back(fit+se), color=INK, alpha=.18, lw=0)
    ax.plot(xv, back(fit), color=INK, lw=1.8, zorder=1.5)
