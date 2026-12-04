"""
Non-rigid face registration for prepare_sessions.py.

Refines a coarse placement (landmarks, image registration or by hand; shift +
rotation + size) into a per-pixel field. This is a port of Priya Srikanth's
`facemesh.core.register` (github.com/priya-srikanth/face-rhythm_session_registration,
Sabatini lab): DeepFlow on the coarsely aligned picture, smoothing in three
zones (mouth raw, face interior light, outside strong), local fold repair, and
fallbacks to the coarse placement where DeepFlow is worse. Her pixel constants
are for a ~400 px wide face and are scaled here to the width of the tracked
region. One addition of ours: near the border of the picture the field fades
to the coarse placement.

FIELD CONVENTION (hers, and Face Rhythm's): a field R is an (H, W, 2) float32
array on the template's pixel grid; R[y, x] = (x', y') is where that template
pixel is found in the other picture. So cv2.remap(other, R[..., 0], R[..., 1])
draws the other picture on the template's grid.
"""

import numpy as np

# ----------------------------------------------------------------------------
# Fields
# ----------------------------------------------------------------------------

def prep(image):
    """Contrast-equalised float32 picture in [0, 1]: what every fit sees."""
    import cv2

    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(image).astype(np.float32) / 255.0


def ncc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt(max((a * a).sum() * (b * b).sum(), 1e-12)))


def identity_field(shape):
    height, width = shape
    return np.stack(np.meshgrid(np.arange(width, dtype=np.float32),
                                np.arange(height, dtype=np.float32)), -1)


def affine_field(matrix, shape):
    """The field of a 2x3 transform (template px -> other picture px)."""
    grid = identity_field(shape)
    matrix = np.asarray(matrix, np.float32)
    return np.stack([matrix[0, 0] * grid[..., 0] + matrix[0, 1] * grid[..., 1] + matrix[0, 2],
                     matrix[1, 0] * grid[..., 0] + matrix[1, 1] * grid[..., 1] + matrix[1, 2]], -1)


def warp_image(image, field):
    import cv2

    return cv2.remap(image, field[..., 0], field[..., 1], cv2.INTER_LINEAR)


def compose_fields(outer, inner):
    """Field p -> outer(inner(p))."""
    import cv2

    return cv2.remap(outer, inner[..., 0], inner[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def sample_field(field, points, outside=None):
    """
    Field values at points (bilinear). Points outside the field's grid get
    `outside` (a 2x3 transform) applied instead, if given.
    """
    import cv2

    points = np.asarray(points, np.float32).reshape(-1, 2)
    out = cv2.remap(field, points[None, :, 0].copy(), points[None, :, 1].copy(), cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE)[0].astype(float)
    if outside is not None:
        height, width = field.shape[:2]
        off = ((points[:, 0] < 0) | (points[:, 1] < 0) | (points[:, 0] > width - 1) | (points[:, 1] > height - 1))
        if off.any():
            matrix = np.asarray(outside, float)
            out[off] = points[off].astype(float) @ matrix[:, :2].T + matrix[:, 2]
    return out


def inverse_points(field, points, step=2, cache=None):
    """
    The other way round: positions in the other picture -> template px, for a
    template -> other field. Nearest sampled field value (KD-tree), then one
    local linear step to sub-pixel (Priya's inverse_points). Pass a dict as
    cache to reuse the tree between calls for the same field.
    """
    from scipy.spatial import cKDTree

    height, width, _ = field.shape
    ys, xs = np.mgrid[0:height:step, 0:width:step]
    if cache is not None and 'tree' in cache:
        tree = cache['tree']
    else:
        tree = cKDTree(field[ys, xs].reshape(-1, 2))
        if cache is not None:
            cache['tree'] = tree
    out = np.full((len(points), 2), np.nan)
    for i, target in enumerate(np.asarray(points, float)):
        _, k = tree.query(target)
        x0 = int(min(max(xs.flat[k], 1), width - 2))
        y0 = int(min(max(ys.flat[k], 1), height - 2))
        jacobian = np.c_[(field[y0, x0 + 1] - field[y0, x0 - 1]) / 2, (field[y0 + 1, x0] - field[y0 - 1, x0]) / 2]
        try:
            step_xy = np.linalg.solve(jacobian, target - field[y0, x0])
        except np.linalg.LinAlgError:
            step_xy = np.zeros(2)
        out[i] = [x0 + step_xy[0], y0 + step_xy[1]]
    return out


def _local_ncc(a, b, window):
    import cv2

    k = (window, window)
    ma, mb = cv2.boxFilter(a, -1, k), cv2.boxFilter(b, -1, k)
    va = cv2.boxFilter(a * a, -1, k) - ma * ma
    vb = cv2.boxFilter(b * b, -1, k) - mb * mb
    return (cv2.boxFilter(a * b, -1, k) - ma * mb) / np.sqrt(np.clip(va * vb, 1e-8, None))


def _landmark_error(field, marks_template, marks_moving):
    shared = [k for k in marks_template if k in marks_moving]
    if not shared:
        return np.nan
    found = sample_field(field, [marks_template[k] for k in shared])
    return float(np.linalg.norm(found - np.array([marks_moving[k] for k in shared]), axis=1).max())


def register_pair(template, moving, coarse, marks_template, marks_moving, polygon, face_width):
    """
    Refine a coarse placement with DeepFlow. `template` and `moving` are
    `prep`-ed pictures of the same size, `coarse` a 2x3 transform (template px
    -> moving px), the marks dicts name -> (x, y) in each picture, `polygon`
    the tracked region in template px. Returns (field, info); info['method']
    says whether DeepFlow was kept.
    """
    import cv2
    import face_rhythm as fr

    k = face_width / 400.0                                # her constants are for a ~400 px wide face
    smooth_out, shell, mouth_r, smooth_in = 25.0 * k, 50.0 * k, 80.0 * k, 8.0 * k
    fold_grow, fold_smooth = max(int(round(25 * k)), 1), 20.0 * k
    window = int(round(41 * k)) | 1
    shape = template.shape
    grid = identity_field(shape)

    S = affine_field(coarse, shape)
    aligner = fr.rois.Image_Aligner(verbose=False)
    D = np.asarray(aligner.fit_nonrigid(template=template, ims_moving=[warp_image(moving, S)],
                                        template_method='image',
                                        mode_transform='createOptFlow_DeepFlow'))[0].astype(np.float32)
    # zone weights: raw DeepFlow around the mouth, light smoothing inside the face, strong outside
    mouth = marks_template.get('mouth', marks_template.get('chin'))
    if mouth is None:
        raw = np.zeros(shape, np.float32)
    else:
        gx, gy = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
        raw = np.clip((mouth_r + shell - np.hypot(gx - mouth[0], gy - mouth[1])) / shell, 0, 1).astype(np.float32)
    inside = np.zeros(shape, np.uint8)
    cv2.fillPoly(inside, [np.round(np.asarray(polygon)).astype(np.int32)], 1)
    depth = np.clip(cv2.distanceTransform(inside, cv2.DIST_L2, 5) / shell, 0, 1).astype(np.float32)
    wm, ws = raw[..., None], depth[..., None]

    disp = D - grid
    D = grid + wm * disp + (1 - wm) * (ws * cv2.GaussianBlur(disp, (0, 0), smooth_in)
                                       + (1 - ws) * cv2.GaussianBlur(disp, (0, 0), smooth_out))
    # local fold repair: where the field squeezes strongly, smooth it (never around the mouth)
    disp = D - grid
    det = (np.gradient(D[..., 0], axis=1) * np.gradient(D[..., 1], axis=0)
           - np.gradient(D[..., 0], axis=0) * np.gradient(D[..., 1], axis=1))
    fold = (det < 0.6).astype(np.uint8)
    if fold.any():
        fold = cv2.dilate(fold, np.ones((2 * fold_grow + 1,) * 2, np.uint8)).astype(np.float32)
        fm = cv2.GaussianBlur(fold, (0, 0), fold_grow / 2.0)[..., None] * (1 - wm)
        D = grid + (1 - fm) * disp + fm * cv2.GaussianBlur(disp, (0, 0), fold_smooth)

    T = cv2.remap(S, D[..., 0], D[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # local fallback: where the coarse placement matches the template clearly better, use it
    better_coarse = (_local_ncc(template, warp_image(moving, S), window)
                     > _local_ncc(template, warp_image(moving, T), window) + 0.05).astype(np.float32)
    w_coarse = (cv2.GaussianBlur(better_coarse, (0, 0), 15.0 * k) * (1 - raw))[..., None]
    T = (1 - w_coarse) * T + w_coarse * S
    # near the border of either picture DeepFlow has nothing to match (our addition: the snout often
    # reaches the edge of the frame here): fade to the coarse placement over the last ~30 px
    has_data = (warp_image(np.ones(shape, np.float32), S) > 0.99).astype(np.uint8)
    has_data[[0, -1], :] = 0
    has_data[:, [0, -1]] = 0
    w_border = np.clip((cv2.distanceTransform(has_data, cv2.DIST_L2, 5) - 8.0 * k) / (25.0 * k), 0, 1)[..., None]
    T = (w_border * T + (1 - w_border) * S).astype(np.float32)

    info = {'ncc_coarse': ncc(template, warp_image(moving, S)), 'ncc_final': ncc(template, warp_image(moving, T)),
            'landmark_error_coarse': _landmark_error(S, marks_template, marks_moving),
            'landmark_error_final': _landmark_error(T, marks_template, marks_moving)}
    # whole-pair fallback: DeepFlow must not push landmarks away, nor (without landmarks) lower the correlation
    es, et = info['landmark_error_coarse'], info['landmark_error_final']
    if np.isfinite(et) and et > max(es, 8.0 * k):
        info.update(method=f'coarse only (non-rigid moved a landmark {et:.1f} px off)', ncc_final=info['ncc_coarse'])
        return S, info
    if not np.isfinite(es) and info['ncc_final'] < info['ncc_coarse']:
        info.update(method='coarse only (non-rigid lowered the image correlation)', ncc_final=info['ncc_coarse'])
        return S, info
    info['method'] = 'non-rigid'
    return T, info


# ----------------------------------------------------------------------------
# All sessions: session -> its animal's template session -> baseline session
# ----------------------------------------------------------------------------

def _apply(matrix, points):
    matrix = np.asarray(matrix, float)
    return np.asarray(points, float) @ matrix[:, :2].T + matrix[:, 2]


def _invert(matrix):
    inverse = np.linalg.inv(np.asarray(matrix, float)[:, :2])
    return np.column_stack([inverse, -inverse @ np.asarray(matrix, float)[:, 2]])


def _compose(outer, inner):
    outer, inner = np.asarray(outer, float), np.asarray(inner, float)
    return np.column_stack([outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2] + outer[:, 2]])


class Registration:
    """
    Per-session fields from the baseline session's picture to every session.

    The coarse placements come from the editor's state (`state['transforms']`,
    baseline coordinates -> session px). The chain is the labmate's: each
    animal has a template session (the baseline session for its own animal,
    else the animal's first session); the template is registered to the
    baseline session, every other session to its animal's template, and the
    two fields are composed. Results are cached, so only pairs whose inputs
    changed are recomputed.
    """

    def __init__(self, sessions, region_of):
        self.sessions = sessions
        self.region_of = region_of                        # state -> tracked region in baseline coordinates
        self._prepped = {}
        self._cache = {}
        self.first_of = {}
        for i, sess in enumerate(sessions):
            self.first_of.setdefault(sess['animal'], i)

    def base(self, state):
        """Index of the session whose picture is the common canvas."""
        return state['template'] if state['template'] is not None else 0

    def template_of(self, index, state):
        base = self.base(state)
        animal = self.sessions[index]['animal']
        return base if self.sessions[base]['animal'] == animal else self.first_of[animal]

    def coarse(self, index, state):
        """2x3 transform: canvas (baseline session px) -> session px."""
        return _compose(state['transforms'][index], _invert(state['transforms'][self.base(state)]))

    def _picture(self, index):
        if index not in self._prepped:
            self._prepped[index] = prep(self.sessions[index]['frame'])
        return self._prepped[index]

    def _pair(self, template, moving, coarse, polygon, state, face_width):
        marks_t, marks_m = state['marks'][template], state['marks'][moving]
        key = (template, moving, np.round(coarse, 4).tobytes(), np.round(polygon, 2).tobytes(),
               repr(sorted((k, np.round(v, 2).tolist()) for k, v in marks_t.items())),
               repr(sorted((k, np.round(v, 2).tolist()) for k, v in marks_m.items())))
        if key not in self._cache:
            self._cache[key] = register_pair(self._picture(template), self._picture(moving), coarse,
                                             marks_t, marks_m, polygon, face_width)
        return self._cache[key]

    def field(self, index, state):
        """
        (field canvas -> session px, info) for one session. info['method'] is
        'baseline session', 'non-rigid', or says why only the coarse placement
        is used.
        """
        base = self.base(state)
        shape = self.sessions[base]['frame'].shape
        if index == base:
            return identity_field(shape), {'method': 'baseline session'}
        if self.sessions[index]['frame'].shape != shape:
            return (affine_field(self.coarse(index, state), shape),
                    {'method': 'coarse only (picture size differs from the baseline session)'})
        region = _apply(state['transforms'][base], self.region_of(state))       # tracked region on the canvas
        face_width = float(np.ptp(region[:, 0]))
        template = self.template_of(index, state)
        if template == base:
            return self._pair(base, index, self.coarse(index, state), region, state, face_width)
        if self.sessions[template]['frame'].shape != shape:
            return (affine_field(self.coarse(index, state), shape),
                    {'method': "coarse only (the animal's first picture has another size)"})
        to_template, info_template = self._pair(base, template, self.coarse(template, state), region, state,
                                                face_width)
        if index == template:
            return to_template, info_template
        # template px -> session px: both placements are known in baseline coordinates
        within = _compose(state['transforms'][index], _invert(state['transforms'][template]))
        region_template = sample_field(to_template, region, outside=self.coarse(template, state))
        to_session, info = self._pair(template, index, within, region_template, state, face_width)
        info = dict(info, template_method=info_template['method'])
        return compose_fields(to_session, to_template), info

    def canvas_points(self, points, state):
        """Baseline coordinates -> canvas px."""
        return _apply(state['transforms'][self.base(state)], points)

    def place(self, points, index, state, nonrigid=True):
        """Baseline-coordinate points -> session px, and the info dict."""
        if not nonrigid:
            return _apply(state['transforms'][index], points), {'method': 'coarse only (non-rigid switched off)'}
        field, info = self.field(index, state)
        return sample_field(field, self.canvas_points(points, state), outside=self.coarse(index, state)), info
