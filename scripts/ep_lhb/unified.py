"""One preprocessing for retained sweeps: selection and every hotspot value read the same array.

1. Preprocess. Each sweep minus its median over `BASELINE_MS`, then a `SMOOTH_MS` boxcar, levelled
   once more so the baseline median of the smoothed sweep is exactly zero.
2. Hotspot versus null. Unchanged: the source notebook's call on the mean of all sweeps.
3. Kept sweeps. A sweep is kept when its outward or inward peak in the selection window exceeds the
   cutoff of that direction. A crossing is discounted when the sweep already exceeds the same cutoff
   in `PRESTIM_MS`, unless the response still exceeds it after the sweep is re-levelled on its median
   over `ONSET_MS` (a separate peak, not the tail of the earlier event).
4. Values. I and E are the largest outward and inward sample of the kept-sweep mean over `SIZE_MS`,
   the net peak is the largest plus the smallest sample over `NET_MS`. Single samples: the boxcar has
   already averaged over 1 ms.
"""

import numpy as np

BASELINE_MS = (-30., -1.)
SMOOTH_MS = 1.
PRESTIM_MS = (-10., 0.)
ONSET_MS = (-2., 0.)
SIZE_MS = (0., 50.)
NET_MS = (5., 50.)
CONTROL_MS = (65., 100.)


def preprocess(rec, smooth_ms=SMOOTH_MS):
    """Time and the levelled, smoothed sweeps of one trace record."""
    t = np.asarray(rec["time_ms"], float)
    y = np.asarray(rec["traces"], float)
    baseline = (t >= BASELINE_MS[0]) & (t <= BASELINE_MS[1])
    y = y - np.nanmedian(y[:, baseline], axis=1, keepdims=True)
    if smooth_ms:
        width = max(1, int(round(smooth_ms / np.median(np.diff(t)))))
        y = np.apply_along_axis(lambda v: np.convolve(v, np.ones(width) / width, mode="same"), 1, y)
        # Level again on the smoothed sweep, so its baseline median is exactly zero and no later
        # baseline subtraction can change it.
        y = y - np.nanmedian(y[:, baseline], axis=1, keepdims=True)
    return t, y


def window_peaks(t, y, window):
    """Largest outward and inward value of every sweep in `window`, both positive."""
    a = y[:, (t >= window[0]) & (t <= window[1])]
    return a.max(1), -a.min(1)


def fresh_crossing(t, signal, cut, select_ms):
    """Per sweep: crossed in `select_ms`, crossed before the stimulus, and the crossing that counts."""
    peak = window_peaks(t, signal, select_ms)[0]
    crossed = peak > cut
    early = window_peaks(t, signal, PRESTIM_MS)[0] > cut
    level = np.median(signal[:, (t >= ONSET_MS[0]) & (t <= ONSET_MS[1])], axis=1)
    return crossed, early, crossed & (~early | (peak - level > cut))


def kept(t, y, out_cut, in_cut, select_ms):
    """Boolean mask of kept sweeps for preprocessed sweeps `y` and the cutoffs of their map."""
    return fresh_crossing(t, y, out_cut, select_ms)[2] | fresh_crossing(t, -y, in_cut, select_ms)[2]


def measure(t, mean):
    """I, E and net peak of preprocessed mean traces (last axis is time).

    I and E are |maximum| and |minimum|, the convention of the source peak sign index and of every
    module that rebuilds them from the trace cache.
    """
    mean = np.asarray(mean, float)
    size = mean[..., (t >= SIZE_MS[0]) & (t <= SIZE_MS[1])]
    net = mean[..., (t >= NET_MS[0]) & (t <= NET_MS[1])]
    return abs(size.max(-1)), abs(size.min(-1)), net.max(-1) + net.min(-1)


def measure_masks(t, y, masks):
    """`measure` on the mean of each subset of sweeps given by the boolean rows of `masks`."""
    masks = np.atleast_2d(masks).astype(float)
    return measure(t, masks @ y / masks.sum(1)[:, None])
