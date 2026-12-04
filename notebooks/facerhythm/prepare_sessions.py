"""
Prepare Face Rhythm inputs for many sessions at once.

Run on the Mac in the `face_rhythm` env:

    python prepare_sessions.py SESSION_FOLDER [SESSION_FOLDER ...]
    python prepare_sessions.py --root /path/to/Recordings/202604-BiPOLES --pattern '*-M445-*'
    python prepare_sessions.py --root /path/to/Recordings/202604-BiPOLES --animal M445 --animal SL433
    python prepare_sessions.py --root /path/to/Recordings/202604-BiPOLES --drawn-only

It works in two parts. The reference picture of a session is its middle frame.

1. You: one ROI editor opens for all the sessions, with a button panel on
   the right (every button also has a key, shown on it).
2. Unattended, after "Save and prepare": the outline and its point grid are
   warped onto every session, and trial_frames.csv, ROIs.h5, point_grid.npz
   and params.json are written into <session>/facerhythm/. Grid point i is
   the same spot on the face in every session of every animal; points outside
   a session's picture are left out of that session only (point_grid.npz says
   which). Check sheets go to roi_qc/ next to this script.

Workflow in the editor
    1. In any session, draw the face outline (drag its corners) and place three
       landmarks: front corner of the eye (towards the nose), back corner of
       the eye (towards the ear), and the nose tip. Two are the minimum. Use the video-frame buttons to find a frame
       with the tongue out, to see how far the mouth reaches.
    2. Go to the next session. In the first session of another animal, place
       the same landmarks again. In later sessions of an animal you need not.
    3. Press "apply here" (a). The outline is warped onto this session:
       coarsely from the landmarks (or, without landmarks, by registering the
       picture to the animal's first session), then finely by the non-rigid
       warp. What you see is what will be used.
    4. Not happy? Drag landmarks and press a again, or switch the fine warp
       off for this session (n), or reshape the outline right here: outline
       edits made in any session change the one shared outline, so they show
       up in every other session.
    5. "apply to rest of animal" (A) does step 3 for all other sessions of
       the animal. Check with "registered view" (v) and the overviews (g, G).
    6. "Save and prepare" (Enter).
There is no baseline session to choose: the session where you first place two
landmarks is the one the others are lined up to.

What is drawn
    face outline (cyan, with corners)    the tight outline you draw
    tracked region (cyan, dashed)        outline + margin: points are placed here
    background mask (orange)             a bit further out; pixels outside it
                                         are blacked out before tracking
    The two margins are the sliders in the panel (uniform expansion in %).

Mouse
    drag a corner / an edge          move the corner / add one there
    right-click a corner             delete it
    shift + drag inside              move the whole outline relative to the face
    drag a landmark                  fine-tune it;  Backspace over it: remove
    drag inside (no landmarks here)  move the outline in this session only

Keys without a button
    [ ]   - =              rotate / resize the outline in this session (only
                           where it has no landmarks)
    PageUp / PageDown      10% of the session back / forward
    1 2 3 4 5              place eye front corner / eye back corner / nose tip /
                           mouth / chin at the pointer

If every session already has the shared outline, the editor is not shown
again unless --redraw is given. --no-nonrigid leaves the fine warp out everywhere.
"""

import argparse
import fnmatch
import json
import os
import sys
import time

import numpy as np

ROI_NAMES = ('ROI_0', 'ROI_1')                     # face region, background mask
ROI_LABELS = {'ROI_0': 'face ROI', 'ROI_1': 'background mask'}
ROI_COLORS = {'ROI_0': '#00D5FF', 'ROI_1': '#FF9F1C'}
POLYGON_FILE = 'roi_polygons.json'


# ----------------------------------------------------------------------------
# Polygon geometry
# ----------------------------------------------------------------------------

# Starting shapes for a side view of the head with the nose pointing right and
# the lick spout at the bottom right, as (x, y) fractions of the frame size.
# The face ROI covers the eye and the fur around it, whisker pad, nose, cheek and jaw;
# the mask follows the head and leaves out the spout and the bottom-left corner.
DEFAULT_FACE = [(0.21, 0.45), (0.26, 0.22), (0.36, 0.12), (0.52, 0.12), (0.63, 0.26),
                (0.76, 0.39), (0.90, 0.50), (0.85, 0.65), (0.64, 0.74), (0.39, 0.73),
                (0.21, 0.61)]
DEFAULT_MASK = [(0.00, 0.02), (0.62, 0.02), (0.94, 0.32), (0.98, 0.56), (0.86, 0.73),
                (0.66, 0.80), (0.47, 0.98), (0.20, 0.98), (0.00, 0.62)]


def default_polygons(height, width):
    """Starting polygons for a frame of this size, when no saved ROIs are available."""
    scale = np.array([width - 1, height - 1], float)
    return {'ROI_0': np.array(DEFAULT_FACE) * scale, 'ROI_1': np.array(DEFAULT_MASK) * scale}


def point_in_polygon(point, polygon):
    x, y = point
    inside = False
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def distance_to_segment(point, a, b):
    """Distance from point to segment a-b, and the closest point on it."""
    point, a, b = (np.asarray(v, float) for v in (point, a, b))
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip(np.dot(point - a, ab) / np.dot(ab, ab), 0, 1))
    closest = a + t * ab
    return float(np.linalg.norm(point - closest)), closest


# ----------------------------------------------------------------------------
# Placement: a rigid transform (rotation + shift) per session, as a 2x3 matrix
# that maps the animal's shared shape into that session's picture
# ----------------------------------------------------------------------------

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


def apply_transform(matrix, points):
    points = np.asarray(points, float)
    return points @ np.asarray(matrix)[:, :2].T + np.asarray(matrix)[:, 2]


def invert_transform(matrix):
    inverse = np.linalg.inv(np.asarray(matrix, float)[:, :2])
    return np.column_stack([inverse, -inverse @ np.asarray(matrix, float)[:, 2]])


def scale_of(matrix):
    """Size of a placement relative to the shared shape (1.0 = same size)."""
    return float(np.sqrt(abs(np.linalg.det(np.asarray(matrix, float)[:, :2]))))


def scaling_about(center, factor):
    center = np.asarray(center, float)
    return np.column_stack([np.eye(2) * factor, center - factor * center])


def compose(outer, inner):
    """Transform that applies `inner` first, then `outer`."""
    outer, inner = np.asarray(outer), np.asarray(inner)
    return np.column_stack([outer[:, :2] @ inner[:, :2], outer[:, :2] @ inner[:, 2] + outer[:, 2]])


def shift_transform(dxy):
    return np.array([[1.0, 0.0, dxy[0]], [0.0, 1.0, dxy[1]]])


def rotation_about(center, degrees):
    a = np.deg2rad(degrees)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    center = np.asarray(center, float)
    return np.column_stack([rot, center - rot @ center])


def describe_transform(matrix, pivot):
    """(dx, dy, degrees) of a placement, measured at `pivot` (the frame centre)."""
    matrix = np.asarray(matrix)
    shift = apply_transform(matrix, [pivot])[0] - np.asarray(pivot, float)
    return float(shift[0]), float(shift[1]), float(np.rad2deg(np.arctan2(matrix[1, 0], matrix[0, 0])))


def fit_rigid(source, target):
    """Least-squares rotation + shift taking the points `source` onto `target`."""
    source, target = np.asarray(source, float), np.asarray(target, float)
    cs, ct = source.mean(0), target.mean(0)
    u, _, vt = np.linalg.svd((source - cs).T @ (target - ct))
    rot = (u @ vt).T
    if np.linalg.det(rot) < 0:                            # no mirror images
        vt[-1] *= -1
        rot = (u @ vt).T
    return np.column_stack([rot, ct - rot @ cs])


def register_images(reference, image, max_shift=120.0, max_degrees=20.0):
    """
    Rigid transform taking positions in `reference` to the matching positions
    in `image` (OpenCV ECC on contrast-normalised, half-size pictures).
    Returns None if registration fails or gives an implausibly large movement.
    """
    import cv2

    scale = 0.5
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def prepare(picture):
        small = cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(clahe.apply(small), (0, 0), 2).astype(np.float32) / 255.0

    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 300, 1e-6)
    try:
        _, warp = cv2.findTransformECC(prepare(reference), prepare(image), warp,
                                       cv2.MOTION_EUCLIDEAN, criteria, None, 5)
    except cv2.error:
        return None
    matrix = warp.astype(float)
    matrix[:, 2] /= scale                                 # back to full-size pixels
    height, width = reference.shape[:2]
    dx, dy, degrees = describe_transform(matrix, [(width - 1) / 2, (height - 1) / 2])
    if np.hypot(dx, dy) > max_shift or abs(degrees) > max_degrees:
        return None
    return matrix


def make_point_grid(face_polygon, point_spacing):
    """Evenly spaced points inside the face polygon, in the shared shape's own coordinates."""
    from matplotlib.path import Path

    polygon = np.asarray(face_polygon, float)
    lo, hi = polygon.min(0), polygon.max(0)
    xs = np.arange(np.floor(lo[0]), hi[0] + 1, point_spacing)
    ys = np.arange(np.floor(lo[1]), hi[1] + 1, point_spacing)
    grid = np.array([(x, y) for x in xs for y in ys], float)
    return grid[Path(polygon).contains_points(grid)]


def points_in_view(grid, transform, frame_shape, margin=2):
    """Which points of the shared grid lie inside a session's picture (boolean mask)."""
    height, width = frame_shape[:2]
    pts = apply_transform(transform, grid)
    return ((pts[:, 0] >= margin) & (pts[:, 1] >= margin) &
            (pts[:, 0] <= width - 1 - margin) & (pts[:, 1] <= height - 1 - margin))


def polygon_centroid(polygon):
    """Area centroid of a polygon (does not move when a corner is added on an edge)."""
    p = np.asarray(polygon, float)
    q = np.roll(p, -1, axis=0)
    cross = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    if abs(cross.sum()) < 1e-9:
        return p.mean(0)
    return ((p + q) * cross[:, None]).sum(0) / (3 * cross.sum())


def expand_polygon(polygon, percent):
    """The polygon made `percent` % larger in every direction, about its centroid."""
    polygon = np.asarray(polygon, float)
    center = polygon_centroid(polygon)
    return center + (polygon - center) * (1 + percent / 100.0)


def fit_similarity(source, target):
    """
    Least-squares shift + rotation + size change taking the points `source`
    onto `target` (exact for two points).
    """
    source, target = np.asarray(source, float), np.asarray(target, float)
    cs, ct = source.mean(0), target.mean(0)
    a, b = source - cs, target - ct
    u, s, vt = np.linalg.svd(a.T @ b)
    flip = np.diag([1.0, np.sign(np.linalg.det(u @ vt)) or 1.0])     # no mirror images
    rot = (u @ flip @ vt).T
    scale = (s * np.diag(flip)).sum() / max((a ** 2).sum(), 1e-12)
    return np.column_stack([scale * rot, ct - scale * rot @ cs])


# ----------------------------------------------------------------------------
# ROI editor
# ----------------------------------------------------------------------------

# Keys 1-5. The two corners of the eye are sharp points (front = towards the nose, back = towards the
# ear); with the nose tip they fix position, angle and size. Mouth corner and chin are optional.
LANDMARKS = ('eye front', 'eye back', 'nose', 'mouth', 'chin')
LANDMARK_COLORS = {'eye front': '#FFE600', 'eye back': '#FF8A3D', 'nose': '#FF3DDB', 'mouth': '#5CFF5C',
                   'chin': '#B08CFF'}
DEFAULT_MARGIN = 20.0                              # % added around the baseline for the tracked points
DEFAULT_MASK_EXTRA = 20.0                         # % further out for the background mask


def new_state(baseline, n_sessions):
    """Everything the editor edits. Saved per session in roi_polygons.json."""
    return {'baseline': np.array(baseline, float), 'margin': DEFAULT_MARGIN, 'mask_extra': DEFAULT_MASK_EXTRA,
            'transforms': [IDENTITY.copy() for _ in range(n_sessions)],
            'marks': [{} for _ in range(n_sessions)],        # clicked landmarks, picture px
            'reg': [None] * n_sessions,                      # registration to the animal's first session
            'nonrigid': [True] * n_sessions,                 # fine (non-rigid) warp on for this session
            'template_marks': {},                            # the landmarks in baseline coordinates
            'template': None}                                # index of the session that defines them


def copy_state(state):
    return {'baseline': state['baseline'].copy(), 'margin': state['margin'], 'mask_extra': state['mask_extra'],
            'transforms': [np.array(m, float) for m in state['transforms']],
            'marks': [{k: np.array(v, float) for k, v in m.items()} for m in state['marks']],
            'reg': [None if r is None else np.array(r, float) for r in state['reg']],
            'nonrigid': list(state['nonrigid']),
            'template_marks': {k: np.array(v, float) for k, v in state['template_marks'].items()},
            'template': state['template']}


def state_polygons(state):
    """Tracked region and background mask in baseline coordinates."""
    return {'ROI_0': expand_polygon(state['baseline'], state['margin']),
            'ROI_1': expand_polygon(state['baseline'], state['margin'] + state['mask_extra'])}


class _Pressed:
    """Stands in for a key event when a panel button is clicked."""
    def __init__(self, key):
        self.key, self.inaxes, self.xdata, self.ydata, self.x, self.y = key, None, None, None, 0, 0


class RoiEditor:
    """
    Edit one face outline for all sessions of all animals, and where it sits
    in each session: a coarse placement (shift, rotation, size) from landmarks,
    image registration or by hand, optionally fine-tuned by the non-rigid warp.

    `sessions` is a list of dicts with keys 'session', 'animal', 'frame' (the
    reference picture), 'reference', 'n_frames', 'fps' and 'frame_at' (frame
    index -> picture). `state` comes from `new_state` / `starting_point`.
    `on_save(state)` is called by Save. `registration` is a
    face_registration.Registration, or None to leave the non-rigid warp out.
    """

    PICK_PX = 10      # how close (screen pixels) a click must be to a corner, edge or landmark
    ROTATE_STEP = 0.5                             # degrees per key press
    SCALE_STEP = 1.01                             # size change per key press
    FRAME_STEP, FRAME_JUMP = 5, 100               # frames per arrow press / with shift

    # the panel: (heading, [(label, key), ...] per row)
    PANEL = [
        ('Go to', [[('< session  ,', ','), ('session >  .', '.')],
                   [('< animal  <', '<'), ('animal >  >', '>')]]),
        ('Landmark: click a button, then the picture', [[('eye front corner  1', 'mark:eye front'),
                                                         ('eye back corner  2', 'mark:eye back')],
                                                        [('nose tip  3', 'mark:nose'), ('mouth  4', 'mark:mouth'),
                                                         ('chin  5', 'mark:chin')]]),
        ('Warp the outline onto this session', [[('apply here  a', 'a')],
                                                [('apply to rest of animal  A', 'A')],
                                                [('fine warp on / off here  n', 'n')]]),
        ('Check', [[('registered view  v', 'v')],
                   [('this animal  g', 'g'), ('all animals  G', 'G')]]),
        ('Video frame', [[('< 5', 'left'), ('5 >', 'right'), ('< 100', 'shift+left'), ('100 >', 'shift+right')],
                         [('reference picture', 'home'), ('darker', 'down'), ('brighter', 'up')]]),
        ('Finish', [[('save  w', 'w'), ('reset  r', 'r')],
                    [('SAVE AND PREPARE  Enter', 'enter')],
                    [('quit without saving  q', 'q')]]),
    ]

    def __init__(self, sessions, state, title='', on_save=None, point_spacing=9, registration=None):
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, Slider

        self.sessions = sessions
        self.state = copy_state(state)
        self._start = copy_state(state)
        self.on_save = on_save
        self.point_spacing = point_spacing
        self.registration = registration
        self._grid_cache = (None, None)
        self._fields = {}             # session index -> (key of the coarse placements, field, info, inverse tree)
        self.animals = list(dict.fromkeys(sess['animal'] for sess in sessions))
        # index of the first session of each animal: what its other sessions are registered to
        self.first_of = {animal: next(i for i, s in enumerate(sessions) if s['animal'] == animal)
                         for animal in self.animals}
        self.result = None            # 'accept' or 'quit'
        self.current = 0
        self.registered_view = False
        self._drag = None
        self._pending_mark = None     # landmark waiting for a click in the picture
        self._mouse = None            # last mouse position over the picture (for the number keys)
        self._frame_idx = [None] * len(sessions)          # None = the session's reference picture
        self._frames = [{None: sess['frame']} for sess in sessions]
        self._title = title
        self._message = ''

        # these keys are matplotlib shortcuts by default
        for shortcut in [k for k in plt.rcParams if k.startswith('keymap.')]:
            plt.rcParams[shortcut] = []

        self.fig = plt.figure(figsize=(13.5, 8.6))
        self.ax = self.fig.add_axes([0.01, 0.09, 0.70, 0.80])
        self.gamma = 0.6                                  # < 1 brightens dark fur
        # Display only: the tracking uses the raw video.
        self._stretched = self._stretch(sessions[0]['frame'])
        self.image = self.ax.imshow(self._stretched ** self.gamma, cmap='gray', vmin=0, vmax=1)
        self.ax.set_axis_off()
        self.fig.text(0.36, 0.008,
                      'OUTLINE (changes in every session)   drag corner: move   drag edge: add corner   '
                      'right-click corner: delete   shift+drag inside: move the outline\n'
                      'LANDMARKS   drag: fine-tune   Backspace over one: remove          '
                      'NO LANDMARKS HERE?   drag inside: move   [ ]: rotate   - =: size',
                      ha='center', va='bottom', fontsize=8.5)
        self.lines = {}
        styles = {'mask': dict(color=ROI_COLORS['ROI_1'], lw=1.3, ls='-', label='background mask'),
                  'region': dict(color=ROI_COLORS['ROI_0'], lw=1.3, ls='--', label='tracked region (outline + margin)'),
                  'outline': dict(color=ROI_COLORS['ROI_0'], lw=1.8, ls='-', label='face outline')}
        for name, style in styles.items():
            self.lines[name], = self.ax.plot([], [], **style)
        self.corners, = self.ax.plot([], [], 'o', ms=6, mfc='white', mec=ROI_COLORS['ROI_0'], mew=1.8)
        self.mark_artists = {}
        for name in LANDMARKS:
            dot, = self.ax.plot([], [], 'o', ms=14, mfc='none', mew=2.5, color=LANDMARK_COLORS[name], label=name,
                                 zorder=10)
            cross, = self.ax.plot([], [], '+', ms=9, mew=1.5, color=LANDMARK_COLORS[name], zorder=10)
            self.mark_artists[name] = (dot, cross)
        self.ax.legend(loc='upper right', fontsize=8, framealpha=0.8)

        # ---- panel on the right ----
        left, width, y, row_h = 0.735, 0.255, 0.955, 0.034
        self.buttons = []
        for heading, rows in self.PANEL:
            self.fig.text(left, y, heading, fontsize=9, weight='bold', va='top')
            y -= 0.026
            for row in rows:
                each = width / len(row)
                for k, (label, key) in enumerate(row):
                    button = Button(self.fig.add_axes([left + k * each, y - row_h, each - 0.004, row_h]), label,
                                    color='#F2F2F2', hovercolor='#D6ECFF')
                    button.label.set_fontsize(8.5)
                    button.on_clicked(lambda event, key=key: self.on_key(_Pressed(key)))
                    self.buttons.append(button)
                y -= row_h + 0.004
            y -= 0.012
        self.fig.text(left, y, 'Margins (uniform, % of the outline)', fontsize=9, weight='bold', va='top')
        self.sliders = {}
        for key, label, top in (('margin', 'points', 40), ('mask_extra', 'mask, further', 40)):
            y -= 0.045
            slider = Slider(self.fig.add_axes([left + 0.075, y, width - 0.115, 0.022]), label, 0, top,
                            valinit=self.state[key], valstep=1)
            slider.label.set_fontsize(8.5)
            slider.valtext.set_fontsize(9)
            slider.on_changed(lambda value, key=key: self._set_margin(key, value))
            self.sliders[key] = slider
        self._show_session()

        canvas = self.fig.canvas

        def report(error):                                # a live window would otherwise swallow errors silently
            import traceback
            print('ERROR in the ROI editor (please pass this on):', flush=True)
            traceback.print_exception(type(error), error, error.__traceback__)
        canvas.callbacks.exception_handler = report
        canvas.mpl_connect('button_press_event', self.on_press)
        canvas.mpl_connect('motion_notify_event', self.on_motion)
        canvas.mpl_connect('button_release_event', self.on_release)
        canvas.mpl_connect('key_press_event', self.on_key)
        canvas.mpl_connect('close_event', self.on_close)

    # ---- geometry ----
    @property
    def height(self):
        return self.sessions[self.current]['frame'].shape[0]

    @property
    def width(self):
        return self.sessions[self.current]['frame'].shape[1]

    @property
    def transforms(self):
        return self.state['transforms']

    @property
    def base(self):
        """The session whose picture everything is lined up to: where landmarks were first clicked, else the first."""
        return self.state['template'] if self.state['template'] is not None else 0

    def coarse(self, index):
        """2x3 transform: the base session's picture -> this session's picture."""
        return compose(self.transforms[index], invert_transform(self.transforms[self.base]))

    def _field_key(self, index):
        template = self.first_of[self.sessions[index]['animal']]
        return (self.base, np.round(self.coarse(index), 3).tobytes(), np.round(self.coarse(template), 3).tobytes())

    def fine(self, index):
        """The fine (non-rigid) warp of a session if it was applied and still fits its placement, else None."""
        entry = self._fields.get(index)
        if entry is None or not self.state['nonrigid'][index] or entry[0] != self._field_key(index):
            return None
        return entry

    def compute_fine(self, index):
        """Run the non-rigid warp for a session (about a second). Returns its info, or None if switched off."""
        if self.registration is None or not self.state['nonrigid'][index] or index == self.base:
            self._fields.pop(index, None)
            return None
        field, info = self.registration.field(index, self.state)
        self._fields[index] = (self._field_key(index), field, info, {})
        return info

    def to_picture(self, points, index, view=False):
        """Outline coordinates -> where they are drawn for a session."""
        if view and self.registered_view:
            return apply_transform(self.transforms[self.base], points)
        fine = self.fine(index)
        if fine is None:
            return apply_transform(self.transforms[index], points)
        import face_registration as reg
        return reg.sample_field(fine[1], apply_transform(self.transforms[self.base], points),
                                outside=self.coarse(index))

    def from_picture(self, xy, index=None):
        """A position in a session's picture -> outline coordinates."""
        index = self.current if index is None else index
        fine = self.fine(index)
        if fine is None:
            return apply_transform(invert_transform(self.transforms[index]), [xy])[0]
        import face_registration as reg
        on_base = reg.inverse_points(fine[1], [xy], cache=fine[3])[0]
        return apply_transform(invert_transform(self.transforms[self.base]), [on_base])[0]

    def placed(self, index=None, view=False):
        """Outline corners, and outline / tracked region / mask as closed lines, in a session's picture."""
        index = self.current if index is None else index
        polygons = state_polygons(self.state)
        return {'corners': self.to_picture(self.state['baseline'], index, view),
                'outline': self.to_picture(densify(self.state['baseline']), index, view),
                'region': self.to_picture(densify(polygons['ROI_0']), index, view),
                'mask': self.to_picture(densify(polygons['ROI_1']), index, view)}

    def grid(self):
        """The shared point grid for the current outline and margin (cached)."""
        region = state_polygons(self.state)['ROI_0']
        key = region.tobytes()
        if self._grid_cache[0] != key:
            self._grid_cache = (key, make_point_grid(region, self.point_spacing))
        return self._grid_cache[1]

    def in_view(self, index):
        """(points inside the picture, points in the grid) for a session."""
        grid = self.grid()
        if len(grid) == 0:
            return 0, 0
        return int(points_in_view(grid, self.transforms[index],
                                  self.sessions[index]['frame'].shape).sum()), len(grid)

    # ---- landmarks and placement ----
    def shared_marks(self, index):
        """Names of the landmarks clicked both here and in the session they were first clicked in."""
        return [n for n in LANDMARKS if n in self.state['marks'][index] and n in self.state['template_marks']]

    def by_landmarks(self, index):
        return index != self.state['template'] and len(self.shared_marks(index)) >= 2

    def fit_error(self, index):
        """Largest distance (px) between a clicked landmark and where the placement puts it, or None."""
        names = self.shared_marks(index)
        if len(names) < 2:
            return None
        predicted = apply_transform(self.transforms[index], [self.state['template_marks'][n] for n in names])
        return float(np.abs(np.linalg.norm(predicted - [self.state['marks'][index][n] for n in names], axis=1)).max())

    def update_placements(self):
        """Recompute every coarse placement that follows from landmarks or from registration."""
        st = self.state
        template = st['template']
        if template is None:                              # first session with two landmarks defines them
            if not st['template_marks'] and len(st['marks'][self.current]) >= 2:
                st['template'] = template = self.current
        if template is not None:
            inverse = invert_transform(st['transforms'][template])
            st['template_marks'] = {n: apply_transform(inverse, [xy])[0]
                                    for n, xy in st['marks'][template].items()}
        for i in range(len(self.sessions)):
            if self.by_landmarks(i):
                names = self.shared_marks(i)
                st['transforms'][i] = fit_similarity([st['template_marks'][n] for n in names],
                                                     [st['marks'][i][n] for n in names])
        for i, sess in enumerate(self.sessions):          # sessions that follow their animal's first session
            if st['reg'][i] is not None and not self.by_landmarks(i) and i != template:
                st['transforms'][i] = compose(st['reg'][i], st['transforms'][self.first_of[sess['animal']]])

    def nudge(self, delta):
        """Move / rotate / resize the placement of the current session by hand."""
        st, i = self.state, self.current
        if self.by_landmarks(i):
            self._message = 'this session is placed by its landmarks: drag those instead'
            return
        if i == st['template']:
            self._message = 'the landmarks were first clicked here: drag inside to move the outline, or drag its corners'
            return
        st['transforms'][i] = compose(delta, st['transforms'][i])
        if st['reg'][i] is not None:
            st['reg'][i] = compose(delta, st['reg'][i])
        self.update_placements()

    def auto_align(self, index):
        """
        Register a session's picture to the first session of its animal, whose
        placement it then follows. Returns False if the registration failed.
        """
        target = self.first_of[self.sessions[index]['animal']]
        if index == target:
            return True
        found = register_images(self.sessions[target]['frame'], self.sessions[index]['frame'])
        if found is None:
            return False
        self.state['reg'][index] = found
        return True

    def apply_warp(self, index):
        """
        Warp the outline onto a session: coarse placement from its landmarks if
        it has two, else by registering it to its animal's first session; then
        the fine (non-rigid) warp if that is on. Returns a short description.
        """
        animal = self.sessions[index]['animal']
        if index == self.base:
            return 'the outline is defined here; nothing to warp'
        if self.by_landmarks(index):
            how = f'{len(self.shared_marks(index))} landmarks'
        elif index == self.first_of[animal]:
            return f'first session of {animal}: place the eye corners and nose here first (or place it by hand)'
        elif self.auto_align(index):
            how = "registered to this animal's first session"
        else:
            return 'registration failed: place the eye corners and nose here instead'
        self.update_placements()
        info = self.compute_fine(index)
        if info is None:
            return how + ('; fine warp is off here' if self.registration is not None else '')
        match = f" (image match {info['ncc_coarse']:.2f} -> {info['ncc_final']:.2f})" if 'ncc_final' in info else ''
        return f"{how}; fine warp: {info['method']}{match}"

    def _set_margin(self, key, value):
        self.state[key] = float(value)
        self._redraw()

    # ---- drawing ----
    @staticmethod
    def _stretch(frame):
        lo, hi = np.percentile(frame, [0.5, 99.5])
        return np.clip((frame.astype(float) - lo) / max(hi - lo, 1), 0, 1)

    def _set_title(self):
        st, i = self.state, self.current
        sess = self.sessions[i]
        animal = sess['animal']
        members = [k for k, s in enumerate(self.sessions) if s['animal'] == animal]
        dx, dy, deg = describe_transform(self.transforms[i], [(self.width - 1) / 2, (self.height - 1) / 2])
        seen, total = self.in_view(i)
        if i == self.base and st['template'] is not None:
            how = 'outline and landmarks defined here'
        elif self.by_landmarks(i):
            how = f"placed by {len(self.shared_marks(i))} landmarks (fit error {self.fit_error(i):.1f} px)"
        elif st['reg'][i] is not None:
            how = "follows this animal's first session"
        else:
            how = 'placed by hand / from the old ROI'
        if i == self.base:
            fine = ''
        elif self.registration is None or not st['nonrigid'][i]:
            fine = ' | fine warp OFF'
        elif self.fine(i) is not None:
            fine = ' | fine warp applied'
        else:
            fine = ' | fine warp not applied yet (press a)'
        frame = self._frame_idx[i]
        shown = ('reference picture (middle frame)' if frame is None
                 else f"frame {frame} ({frame / sess['fps']:.2f} s)")
        view = '      REGISTERED VIEW: the face should not move between sessions' if self.registered_view else ''
        lines = [f"{animal} (animal {self.animals.index(animal) + 1} of {len(self.animals)})   "
                 f"session {members.index(i) + 1} of {len(members)}"
                 + ('  (first of this animal)' if i == self.first_of[animal] else '')
                 + f"   [{i + 1} of {len(self.sessions)} overall]{self._title}",
                 f"{sess['session']}   {shown}{view}",
                 f"{how}{fine}:  {dx:+.0f} px right, {dy:+.0f} px down, {deg:+.1f} deg, "
                 f"size {scale_of(self.transforms[i]):.0%}      points in view: {seen} of {total}",
                 self._message or (f'click in the picture to place the {self._pending_mark}' if self._pending_mark
                                   else ' ')]
        few = total > 0 and seen < 0.8 * total
        self.ax.set_title('\n'.join(lines), fontsize=9.5, color='#B00020' if few else 'black')

    def _picture(self, index):
        frame = self._frame_idx[index]
        cache = self._frames[index]
        if frame not in cache:
            if len(cache) > 40:                           # keep the reference picture and the latest ones
                for key in list(cache)[1:20]:
                    del cache[key]
            cache[frame] = self.sessions[index]['frame_at'](frame)
        return cache[frame]

    def _show_session(self):
        """Show the current session's picture at its current frame."""
        i = self.current
        try:
            picture = self._picture(i)
        except Exception as err:
            self._message = f'could not read frame {self._frame_idx[i]}: {err}'
            self._frame_idx[i] = None
            picture = self._picture(i)
        if self.registered_view:
            import cv2
            fine = self.fine(i)
            if fine is not None:
                picture = cv2.remap(picture, fine[1][..., 0], fine[1][..., 1], cv2.INTER_LINEAR)
            else:
                picture = cv2.warpAffine(picture, invert_transform(self.coarse(i)),
                                         self.sessions[self.base]['frame'].shape[::-1])
        self._stretched = self._stretch(picture)
        self.image.set_data(self._stretched ** self.gamma)
        self.image.set_extent((-0.5, picture.shape[1] - 0.5, picture.shape[0] - 0.5, -0.5))
        self._redraw(picture_changed=False)

    def _redraw(self, picture_changed=None):
        if picture_changed is None and self.registered_view:
            return self._show_session()                   # the moved picture depends on the placement
        placed = self.placed(view=True)
        for name, line in self.lines.items():
            closed = np.vstack([placed[name], placed[name][:1]])
            line.set_data(closed[:, 0], closed[:, 1])
        self.corners.set_data(placed['corners'][:, 0], placed['corners'][:, 1])
        to_base = invert_transform(self.coarse(self.current))
        for name, artists in self.mark_artists.items():
            xy = self.state['marks'][self.current].get(name)
            if xy is not None and self.registered_view:
                xy = apply_transform(to_base, [xy])[0]
            for artist in artists:
                artist.set_data(*(([], []) if xy is None else ([xy[0]], [xy[1]])))
        self._set_title()
        self.fig.canvas.draw_idle()

    def go_to(self, index):
        self.current = int(np.clip(index, 0, len(self.sessions) - 1))
        self._message, self._pending_mark = '', None
        self._show_session()

    def step_frame(self, step):
        i = self.current
        if step is None:
            self._frame_idx[i] = None
        else:
            # from the reference picture, browsing starts just after a reward (licking), if known
            here = self._frame_idx[i] if self._frame_idx[i] is not None else self.sessions[i]['reference']['start_frame']
            self._frame_idx[i] = int(np.clip(here + step, 0, self.sessions[i]['n_frames'] - 1))
        self._message = ''
        self._show_session()

    def show_overview(self, indices, heading):
        """A grid of the given sessions with the ROIs drawn where they currently sit."""
        import matplotlib.pyplot as plt

        n = len(indices)
        n_cols = int(np.ceil(np.sqrt(n * 1.3)))
        n_rows = int(np.ceil(n / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols, 2.7 * n_rows), squeeze=False)
        for ax in axes.ravel():
            ax.set_axis_off()
        for ax, i in zip(axes.ravel(), indices):
            sess = self.sessions[i]
            ax.imshow(self._stretch(sess['frame']) ** self.gamma, cmap='gray', vmin=0, vmax=1)
            placed = self.placed(i)
            for name, color, style in (('mask', ROI_COLORS['ROI_1'], '-'), ('region', ROI_COLORS['ROI_0'], '--'),
                                       ('outline', ROI_COLORS['ROI_0'], '-')):
                closed = np.vstack([placed[name], placed[name][:1]])
                ax.plot(closed[:, 0], closed[:, 1], color=color, lw=1.1, ls=style)
            for name, xy in self.state['marks'][i].items():
                ax.plot(*xy, 'o', ms=6, mfc='none', mew=1.3, color=LANDMARK_COLORS[name])
            ax.set_xlim(-0.5, sess['frame'].shape[1] - 0.5)
            ax.set_ylim(sess['frame'].shape[0] - 0.5, -0.5)
            seen, total = self.in_view(i)
            ax.set_title(f"{i + 1}. {sess['session']}"[:36] + f"\n{seen} of {total} points in view"
                         + (', fine warp' if self.fine(i) is not None else ''),
                         fontsize=7, color='#B00020' if total and seen < 0.8 * total else 'black')
        fig.suptitle(f'{heading}. Numbers are the overall session numbers. '
                     f'Close this window to go on editing.', fontsize=10)
        fig.tight_layout()
        fig.show()
        return fig

    # ---- hit testing (in screen pixels, so it does not depend on zoom) ----
    def _to_screen(self, points):
        return self.ax.transData.transform(np.atleast_2d(points))

    def _nearest_mark(self, event):
        best = None
        for name, xy in self.state['marks'][self.current].items():
            dist = float(np.linalg.norm(self._to_screen(xy)[0] - [event.x, event.y]))
            if dist <= self.PICK_PX * 1.3 and (best is None or dist < best[1]):
                best = (name, dist)
        return best[0] if best else None

    def _nearest_vertex(self, event):
        screen = self._to_screen(self.placed()['corners'])
        dist = np.linalg.norm(screen - [event.x, event.y], axis=1)
        idx = int(np.argmin(dist))
        return idx if dist[idx] <= self.PICK_PX else None

    def _nearest_edge(self, event):
        screen = self._to_screen(self.placed()['corners'])
        best = None
        for idx in range(len(screen)):
            dist, _ = distance_to_segment([event.x, event.y], screen[idx], screen[(idx + 1) % len(screen)])
            if dist <= self.PICK_PX and (best is None or dist < best[1]):
                best = (idx, dist)
        return best[0] if best else None

    def _editing_allowed(self):
        if self.registered_view:
            self._message = 'registered view is for looking: switch it off (v) to edit'
            self._redraw(picture_changed=False)
            return False
        return True

    def _place_mark(self, name, xy):
        self.state['marks'][self.current][name] = np.array(xy, float)
        print(f"  {name} placed at ({xy[0]:.0f}, {xy[1]:.0f}) in {self.sessions[self.current]['session']}", flush=True)
        self._message, self._pending_mark = '', None
        self.update_placements()
        self._redraw()

    # ---- events ----
    def on_press(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        # leave clicks alone while the toolbar's zoom or pan tool is active, but say so
        mode = str(getattr(getattr(self.fig.canvas, 'toolbar', None), 'mode', '') or '')
        if mode:
            self._message = (f'the toolbar\'s {mode} tool is on, so clicks do not edit: '
                             f'click that toolbar button again to switch it off')
            self._redraw(picture_changed=False)
            return
        if not self._editing_allowed():
            return
        xy = np.array([event.xdata, event.ydata])
        if self._pending_mark and event.button == 1:      # a landmark button was clicked before
            self._place_mark(self._pending_mark, xy)
            return
        mark = self._nearest_mark(event)
        vertex = self._nearest_vertex(event)
        baseline = self.state['baseline']

        if event.button == 3:
            if mark is None and vertex is not None and len(baseline) > 3:
                self.state['baseline'] = np.delete(baseline, vertex, axis=0)
                self._redraw()
            return
        if event.button != 1:
            return
        if mark:
            self._drag = ('mark', mark, None)
            return
        if vertex is not None:
            self._drag = ('vertex', vertex, None)
            return
        edge = self._nearest_edge(event)
        if edge is not None:
            self.state['baseline'] = np.insert(baseline, edge + 1, self.from_picture(xy), axis=0)
            self._drag = ('vertex', edge + 1, None)
            self._redraw()
            return
        if point_in_polygon(xy, self.placed()['region']):
            # where the landmarks were first clicked there is no placement to move, only the outline
            whole_outline = 'shift' in (event.key or '') or self.current == self.state['template']
            self._drag = ('outline' if whole_outline else 'placement', None, xy)

    def on_motion(self, event):
        if event.inaxes is self.ax and event.xdata is not None:
            self._mouse = (event.xdata, event.ydata)
        if self._drag is None or event.inaxes is not self.ax or event.xdata is None:
            return
        xy = np.array([event.xdata, event.ydata])
        kind, item, last = self._drag
        if kind == 'mark':
            self.state['marks'][self.current][item] = xy
            self.update_placements()
        elif kind == 'vertex':
            self.state['baseline'][item] = self.from_picture(xy)
        elif kind == 'outline':                           # the outline relative to the face, all sessions
            self.state['baseline'] = self.state['baseline'] + (self.from_picture(xy) - self.from_picture(last))
            self._drag = (kind, item, xy)
        else:                                             # this session's placement
            self.nudge(shift_transform(xy - last))
            self._drag = (kind, item, xy)
        self._redraw()

    def on_release(self, event):
        self._drag = None

    def on_key(self, event):
        key = event.key or ''
        st, i = self.state, self.current
        over_picture = event.inaxes is self.ax and event.xdata is not None
        # where the mouse is: from the key event if it says, else from the last mouse movement
        pointer = (event.xdata, event.ydata) if over_picture else self._mouse
        if key in ('up', 'down'):
            self.gamma = float(np.clip(self.gamma * (0.8 if key == 'up' else 1.25), 0.15, 2.5))
            self.image.set_data(self._stretched ** self.gamma)
            self.fig.canvas.draw_idle()
        elif key in ('left', 'right', 'shift+left', 'shift+right'):
            size = self.FRAME_JUMP if key.startswith('shift') else self.FRAME_STEP
            self.step_frame(-size if key.endswith('left') else size)
        elif key in ('pageup', 'pagedown'):
            self.step_frame((-1 if key == 'pageup' else 1) * self.sessions[i]['n_frames'] // 10)
        elif key == 'home':
            self.step_frame(None)
        elif key in (',', '.'):
            self.go_to(i + (-1 if key == ',' else 1))
        elif key in ('<', '>'):
            here = self.animals.index(self.sessions[i]['animal'])
            there = int(np.clip(here + (-1 if key == '<' else 1), 0, len(self.animals) - 1))
            self.go_to(self.first_of[self.animals[there]])
        elif key == 'v':
            self.registered_view = not self.registered_view
            self._message = ''
            self._show_session()
        elif key.startswith('mark:'):                     # panel button: the next click places it
            if self._editing_allowed():
                self._pending_mark = key[5:]
                self._message = f'NOW CLICK IN THE PICTURE to place the {key[5:]}'
                self._redraw()
        elif key in ('1', '2', '3', '4', '5'):
            if pointer is None:
                self._message = 'move the mouse over the picture first, then press the number key'
                self._redraw(picture_changed=False)
            elif self._editing_allowed():
                self._place_mark(LANDMARKS[int(key) - 1], pointer)
        elif key in ('backspace', 'delete'):
            mark = None
            if pointer is not None and self._editing_allowed():
                at = _Pressed(key)
                at.x, at.y = self.ax.transData.transform(pointer)
                mark = self._nearest_mark(at)
            if mark:
                del st['marks'][i][mark]
                self.update_placements()
                self._redraw()
        elif key in ('[', ']', '-', '_', '=', '+'):
            if self._editing_allowed():
                center = self.placed()['corners'].mean(0)
                if key in ('[', ']'):
                    self.nudge(rotation_about(center, -self.ROTATE_STEP if key == '[' else self.ROTATE_STEP))
                else:
                    self.nudge(scaling_about(center, 1 / self.SCALE_STEP if key in ('-', '_') else self.SCALE_STEP))
                self._redraw()
        elif key == 'a':
            self._message = self.apply_warp(i)
            self._redraw()
        elif key == 'A':
            animal = self.sessions[i]['animal']
            others = [k for k, s in enumerate(self.sessions)
                      if s['animal'] == animal and k not in (self.first_of[animal], self.base)]
            print(f'  Warping the outline onto {len(others)} other sessions of {animal} ...', flush=True)
            failed = [k + 1 for k in others if self.apply_warp(k).startswith('registration failed')]
            self._message = (f'outline warped onto {len(others)} other sessions of {animal}' if not failed
                             else f'registration failed for session(s) {failed}: place the eye corners and nose there')
            self._redraw()
        elif key == 'n':
            if self.registration is None:
                self._message = 'the fine warp is switched off for this run (--no-nonrigid)'
            elif i == self.base:
                self._message = 'the outline is defined here; nothing to warp'
            else:
                st['nonrigid'][i] = not st['nonrigid'][i]
                if st['nonrigid'][i]:
                    self.compute_fine(i)
                self._message = 'fine warp ON for this session' if st['nonrigid'][i] else 'fine warp OFF for this session'
            self._redraw()
        elif key == 'g':
            animal = self.sessions[i]['animal']
            self.show_overview([k for k, s in enumerate(self.sessions) if s['animal'] == animal],
                               f'{animal}: every session')
        elif key == 'G':
            self.show_overview([self.first_of[a] for a in self.animals], 'First session of every animal')
        elif key == 'w':
            if self.on_save:
                self.on_save(self.state)
                self._message = f'saved {len(self.sessions)} sessions'
            self._redraw()
        elif key == 'r':
            self.state = copy_state(self._start)
            self._fields = {}
            for name, slider in self.sliders.items():
                slider.set_val(self.state[name])
            self._message = 'reset to how the window opened'
            self._redraw()
        else:
            outcome = {'enter': 'accept', 'q': 'quit', 'escape': 'quit'}.get(key.lower())
            if outcome:
                self.result = outcome
                import matplotlib.pyplot as plt
                plt.close('all')

    def on_close(self, event):
        if self.result is None:       # window closed with the mouse
            self.result = 'quit'

    def run(self):
        """Show the window and block until a key decides the outcome."""
        import matplotlib.pyplot as plt
        plt.show(block=True)
        return self.result, self.state


# ----------------------------------------------------------------------------
# Sessions
# ----------------------------------------------------------------------------

def animal_of(session):
    """'20261122-SL484-RewardClamp_g0' -> 'SL484'."""
    parts = session.split('-')
    return parts[1] if len(parts) > 1 else session


def find_sessions(args):
    folders = [os.path.abspath(os.path.expanduser(f)) for f in args.sessions]
    if args.root:
        root = os.path.abspath(os.path.expanduser(args.root))
        folders += sorted(os.path.join(root, d) for d in os.listdir(root)
                          if fnmatch.fnmatch(d, args.pattern)
                          and os.path.isdir(os.path.join(root, d)))
    seen, unique = set(), []
    for folder in folders:
        if folder not in seen:
            seen.add(folder)
            unique.append(folder)

    def animal(folder):
        return animal_of(os.path.basename(folder.rstrip(os.sep)))

    if args.animal:
        unique = [f for f in unique if animal(f) in args.animal]
    if args.drawn_only:
        # animals with ROIs saved for at least one session (all their sessions are kept)
        drawn = {animal(f) for f in unique
                 if os.path.isfile(os.path.join(f, 'facerhythm', POLYGON_FILE))
                 or os.path.isfile(os.path.join(f, 'facerhythm', 'ROIs.h5'))}
        unique = [f for f in unique if animal(f) in drawn]
    return unique


def lick_frame(project_folder, video):
    """
    A frame where the mouse is probably licking (0.3 s after reward in the
    middle rewarded trial), from an earlier trial_frames.csv if there is one;
    otherwise the middle of the session. Where browsing with the arrows starts.
    """
    path = os.path.join(project_folder, 'trial_frames.csv')
    try:
        import pandas as pd
        trials = pd.read_csv(path)
        frames = trials.loc[trials['isReward'].astype(bool) & (trials['outcome_frame'] >= 0), 'outcome_frame']
        if len(frames):
            return int(min(frames.iloc[len(frames) // 2] + 0.3 * video['fps'], video['n_frames'] - 1))
    except Exception:
        pass
    return video['n_frames'] // 2


def read_frame(video_path, frame_idx):
    import cv2
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f'Could not read frame {frame_idx} of {video_path}')
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def load_saved_rois(project_folder):
    """
    What is saved for a session, or None. Returns a dict with
        'polygons'  tracked region and mask as they sit in this session's picture
        'shared'    None for ROIs drawn per session (old style), else a dict with
                    'baseline', 'margin', 'mask_extra', 'transform', 'marks',
                    'template_marks', 'is_template', 'reg'
    """
    path_json = os.path.join(project_folder, POLYGON_FILE)
    if os.path.isfile(path_json):
        with open(path_json) as f:
            saved = json.load(f)
        raw, shared = saved.get('shared'), None
        if raw and 'baseline' in raw:
            shared = {'baseline': np.array(raw['baseline'], float),
                      'margin': float(raw['margin_pct']), 'mask_extra': float(raw['mask_extra_pct']),
                      'transform': np.array(raw['transform'], float),
                      'marks': {k: np.array(v, float) for k, v in raw.get('landmarks_px', {}).items()
                                if k in LANDMARKS},
                      'template_marks': {k: np.array(v, float) for k, v in raw.get('template_landmarks', {}).items()
                                         if k in LANDMARKS},
                      'is_template': bool(raw.get('is_baseline_session')),
                      'reg': None if raw.get('registration') is None else np.array(raw['registration'], float),
                      'nonrigid': bool(raw.get('fine_warp', True))}
        return {'polygons': {name: np.array(saved[name], float) for name in ROI_NAMES}, 'shared': shared}
    path_h5 = os.path.join(project_folder, 'ROIs.h5')
    if os.path.isfile(path_h5):
        import h5py
        with h5py.File(path_h5, 'r') as f:
            if 'roi_points' in f and all(name in f['roi_points'] for name in ROI_NAMES):
                return {'polygons': {name: f['roi_points'][name][()].astype(float)
                                     for name in ROI_NAMES}, 'shared': None}
    return None


def save_rois(project_folder, state, index, frame_shape):
    """Write roi_polygons.json for one session: its placed polygons plus everything needed to edit again."""
    os.makedirs(project_folder, exist_ok=True)
    transform = np.asarray(state['transforms'][index], float)
    height, width = frame_shape[:2]
    dx, dy, degrees = describe_transform(transform, [(width - 1) / 2, (height - 1) / 2])
    polygons = state_polygons(state)
    saved = {name: np.round(apply_transform(transform, polygons[name]), 2).tolist() for name in ROI_NAMES}
    saved['shared'] = {
        'scope': 'all animals',
        'baseline': np.round(state['baseline'], 2).tolist(),
        'margin_pct': state['margin'], 'mask_extra_pct': state['mask_extra'],
        'transform': transform.tolist(),
        'placement': {'dx_px': round(dx, 2), 'dy_px': round(dy, 2), 'degrees': round(degrees, 3),
                      'scale': round(scale_of(transform), 4)},
        'landmarks_px': {k: np.round(v, 2).tolist() for k, v in state['marks'][index].items()},
        'template_landmarks': {k: np.round(v, 3).tolist() for k, v in state['template_marks'].items()},
        'is_baseline_session': state['template'] == index,
        'registration': None if state['reg'][index] is None else np.asarray(state['reg'][index]).tolist(),
        'fine_warp': bool(state['nonrigid'][index]),
    }
    with open(os.path.join(project_folder, POLYGON_FILE), 'w') as f:
        json.dump(saved, f, indent=2)


def starting_point(sessions):
    """
    The editor's starting state from whatever is saved.
    Returns (state, source, needs_edit).
    """
    saved = [sess['saved'] for sess in sessions]
    first_shared = next((s['shared'] for s in saved if s and s['shared']), None)
    first_any = next((s for s in saved if s), None)
    if first_shared:
        state = new_state(first_shared['baseline'], len(sessions))
        state.update(margin=first_shared['margin'], mask_extra=first_shared['mask_extra'],
                     template_marks=dict(first_shared['template_marks']))
        source = 'the saved baseline'
    elif first_any:
        state = new_state(first_any['polygons']['ROI_0'], len(sessions))
        source = 'the old face ROI of the first session as the baseline'
    else:
        height, width = sessions[0]['frame'].shape[:2]
        state = new_state(default_polygons(height, width)['ROI_0'], len(sessions))
        source = 'the standard starting shape'
    baseline = state['baseline']

    def current(s):                                       # saved with this very baseline
        return bool(s and s['shared'] and s['shared']['baseline'].shape == baseline.shape
                    and np.abs(s['shared']['baseline'] - baseline).max() <= 0.02)

    up_to_date, unplaced = 0, []
    for i, s in enumerate(saved):
        if current(s):
            state['transforms'][i] = s['shared']['transform']
            state['marks'][i] = dict(s['shared']['marks'])
            state['reg'][i] = s['shared']['reg']
            state['nonrigid'][i] = s['shared']['nonrigid']
            if s['shared']['is_template']:
                state['template'] = i
            up_to_date += 1
        elif s and s['polygons']['ROI_0'].shape == baseline.shape and not s['shared']:
            # same corners as the baseline: put it where the old face ROI was (best rigid fit)
            state['transforms'][i] = fit_rigid(baseline, s['polygons']['ROI_0'])
        elif s:
            # differently drawn old ROI: centre the baseline on it
            state['transforms'][i] = shift_transform(s['polygons']['ROI_0'].mean(0) - baseline.mean(0))
        else:
            unplaced.append(i)
    # sessions with nothing saved: register to the first placed session of the same animal
    placed = [i for i in range(len(sessions)) if i not in unplaced]
    for i in unplaced:
        target = next((j for j in placed if sessions[j]['animal'] == sessions[i]['animal']),
                      placed[0] if placed else None)
        if target is None:
            continue
        found = register_images(sessions[target]['frame'], sessions[i]['frame'])
        state['transforms'][i] = (compose(found, state['transforms'][target]) if found is not None
                                  else np.array(state['transforms'][target], float))
    if unplaced:
        source += f'; {len(unplaced)} session(s) without ROIs placed automatically'
    return state, source, up_to_date < len(sessions)


# ----------------------------------------------------------------------------
# Part 1: ROIs (needs you)
# ----------------------------------------------------------------------------

def densify(polygon, step=10.0):
    """The polygon with extra corners every `step` px along its edges, so a non-rigid warp can bend them."""
    polygon = np.asarray(polygon, float)
    out = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        n = max(int(np.ceil(np.linalg.norm(b - a) / step)), 1)
        out.extend(a + (b - a) * k / n for k in range(n))
    return np.array(out)


def write_qc(sessions, state, registration, folder):
    """
    One sheet per animal: every session's reference picture moved onto the
    baseline session's picture, with the outline drawn. The face should look
    the same in every panel. Also registration.csv with the numbers.
    """
    import csv
    import cv2
    import matplotlib.pyplot as plt

    os.makedirs(folder, exist_ok=True)
    base = registration.base(state)
    outline = {name: apply_transform(state['transforms'][base], poly)
               for name, poly in (('baseline', state['baseline']), ('region', state_polygons(state)['ROI_0']))}
    rows = []
    for animal in dict.fromkeys(sess['animal'] for sess in sessions):
        members = [i for i, sess in enumerate(sessions) if sess['animal'] == animal]
        shown = [base] + [i for i in members if i != base]
        n_cols = int(np.ceil(np.sqrt(len(shown) * 1.3)))
        n_rows = int(np.ceil(len(shown) / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols, 2.8 * n_rows), squeeze=False)
        for ax in axes.ravel():
            ax.set_axis_off()
        for ax, i in zip(axes.ravel(), shown):
            sess = sessions[i]
            field, info = sess['field']
            ax.imshow(cv2.remap(sess['frame'], field[..., 0], field[..., 1], cv2.INTER_LINEAR), cmap='gray')
            for name, style in (('region', '--'), ('baseline', '-')):
                closed = np.vstack([outline[name], outline[name][:1]])
                ax.plot(closed[:, 0], closed[:, 1], color=ROI_COLORS['ROI_0'], lw=1.0, ls=style)
            ax.set_xlim(-0.5, field.shape[1] - 0.5)
            ax.set_ylim(field.shape[0] - 0.5, -0.5)
            match = (f"\nimage match {info['ncc_coarse']:.2f} -> {info['ncc_final']:.2f}" if 'ncc_final' in info else '')
            ax.set_title(f"{sess['session']}"[:36] + f"\n{info['method']}"[:60] + match, fontsize=6.5,
                         color='black' if info['method'] in ('non-rigid', 'baseline session') else '#B00020')
        fig.suptitle(f'{animal}: each session moved onto the baseline session ({sessions[base]["session"]}, first panel)',
                     fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(folder, f'{animal}.png'), dpi=110)
        plt.close(fig)
        for i in members:
            info = sessions[i]['field'][1]
            rows.append({'session': sessions[i]['session'], 'animal': animal, 'method': info['method'],
                         'template_method': info.get('template_method', ''),
                         'image_match_coarse': round(info.get('ncc_coarse', np.nan), 4),
                         'image_match_final': round(info.get('ncc_final', np.nan), 4),
                         'landmark_error_px': round(info.get('landmark_error_final', np.nan), 2),
                         'points_in_view': int(sessions[i]['in_view'].sum()), 'points': len(sessions[i]['points'])})
    with open(os.path.join(folder, 'registration.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_rois(sessions, redraw, point_spacing=9, editor_class=None, nonrigid=True, qc_folder=None):
    """
    Open the editor if needed, then work out where every grid point sits in
    every session. Returns the sessions to prepare, each with 'transform',
    'grid', 'points', 'in_view', 'polygons' and 'field' filled in.
    """
    import face_registration as reg

    editor_class = editor_class or RoiEditor
    sessions.sort(key=lambda sess: (sess['animal'], sess['session']))
    animals = list(dict.fromkeys(sess['animal'] for sess in sessions))
    state, source, needs_edit = starting_point(sessions)
    registration = reg.Registration(sessions, region_of=lambda st: state_polygons(st)['ROI_0'])

    def save_all(state):
        for index, sess in enumerate(sessions):
            save_rois(sess['files']['project'], state, index, sess['frame'].shape)

    if redraw or needs_edit:
        print(f'\nOpening the ROI editor: {len(sessions)} sessions of {len(animals)} animals, '
              f'starting from {source}.')
        for sess in sessions:
            sess.setdefault('n_frames', sess['video']['n_frames'])
            sess.setdefault('fps', sess['video']['fps'])
            sess.setdefault('frame_at', lambda index, v=sess['files']['video']: read_frame(v, index))
        editor = editor_class(sessions, state, on_save=save_all, point_spacing=point_spacing,
                              registration=registration if nonrigid else None)
        result, state = editor.run()
        if result != 'accept':
            for sess in sessions:
                sess['status'] = 'not prepared (editor closed without Enter)'
            print('  Editor closed without Enter: nothing is prepared.')
            return []
        save_all(state)
        print(f'  ROIs saved for {len(sessions)} sessions.')
    else:
        print(f'\nAll {len(sessions)} sessions already have the shared baseline (use --redraw to change it).')

    polygons = state_polygons(state)
    grid = make_point_grid(polygons['ROI_0'], point_spacing)
    dense = {name: densify(polygons[name]) for name in ROI_NAMES}
    print(f'\nPlacing the {len(grid)} grid points in every session'
          + (' (non-rigid step, a few seconds per session)...' if nonrigid else '...'))
    start = time.time()
    for index, sess in enumerate(sessions):
        height, width = sess['frame'].shape[:2]
        fine = nonrigid and state['nonrigid'][index]
        try:
            points, info = registration.place(grid, index, state, nonrigid=fine)
            sess['polygons'] = {name: registration.place(dense[name], index, state, nonrigid=fine)[0]
                                for name in ROI_NAMES}
            sess['field'] = (registration.field(index, state) if fine else
                             (reg.affine_field(registration.coarse(index, state),
                                               sessions[registration.base(state)]['frame'].shape), info))
        except Exception as err:                          # keep going with the coarse placement
            info = {'method': f'coarse only (non-rigid failed: {str(err).splitlines()[0][:60]})'}
            points = apply_transform(state['transforms'][index], grid)
            sess['polygons'] = {name: apply_transform(state['transforms'][index], dense[name]) for name in ROI_NAMES}
            sess['field'] = (reg.affine_field(registration.coarse(index, state),
                                              sessions[registration.base(state)]['frame'].shape), info)
        margin = 2
        sess['transform'], sess['grid'], sess['points'] = np.asarray(state['transforms'][index], float), grid, points
        sess['in_view'] = ((points[:, 0] >= margin) & (points[:, 1] >= margin) &
                           (points[:, 0] <= width - 1 - margin) & (points[:, 1] <= height - 1 - margin))
        sess['placement'] = info['method']
        if (index + 1) % 10 == 0 or index + 1 == len(sessions):
            print(f'  {index + 1} of {len(sessions)} sessions ({time.time() - start:.0f} s)', flush=True)
    fallbacks = [sess for sess in sessions if sess['placement'] not in ('non-rigid', 'baseline session')
                 and 'switched off' not in sess['placement']]
    if nonrigid and fallbacks:
        print(f'  {len(fallbacks)} session(s) use the coarse placement only:')
        for sess in fallbacks[:15]:
            print(f"    {sess['session']}: {sess['placement']}")
    if qc_folder:
        try:
            write_qc(sessions, state, registration, qc_folder)
            print(f'  Check sheets (one per animal) and registration.csv: {qc_folder}')
        except Exception as err:
            print(f'  Could not write the check sheets: {err}')
    return list(sessions)


# ----------------------------------------------------------------------------
# Part 2: inputs (unattended)
# ----------------------------------------------------------------------------

def prepare_session(sess, args, fr, frh):
    files, project = sess['files'], sess['files']['project']
    os.makedirs(project, exist_ok=True)

    sync = frh.load_sync(files['sync'])
    cam_fs = float(np.asarray(sync['camFs']))
    trial_frames = frh.get_trial_frames(frh.load_trial_table(files['behavior']), sync,
                                        n_video_frames=sess['video']['n_frames'],
                                        session=sess['session'])
    trial_frames.to_csv(os.path.join(project, 'trial_frames.csv'), index=False)

    # One point grid for all sessions, made in baseline coordinates and carried
    # into this session by its placement (landmarks / registration, then the
    # non-rigid step), so grid point i is the same spot on the face everywhere.
    # Points outside this session's picture are left out here only;
    # point_grid.npz records which grid points this session has.
    height, width = sess['frame'].shape[:2]
    grid, keep = sess['grid'], sess['in_view']
    if keep.sum() < 0.5 * len(grid):
        raise ValueError(f'only {int(keep.sum())} of {len(grid)} points are inside the picture; '
                         f'check this session\'s placement (rerun with --redraw)')
    points = sess['points'][keep].astype(np.float32)
    np.savez(os.path.join(project, 'point_grid.npz'), grid=grid, grid_index=np.flatnonzero(keep),
             points_px=sess['points'], transform=sess['transform'], point_spacing=args.point_spacing,
             placement=sess['placement'])
    # Face Rhythm draws the masks from these polygons and cannot handle corners outside the frame
    clipped = {name: np.column_stack([np.clip(sess['polygons'][name][:, 0], 0, width - 1),
                                      np.clip(sess['polygons'][name][:, 1], 0, height - 1)])
               for name in ROI_NAMES}
    rois = fr.rois.ROIs(select_mode='custom', exampleImage=sess['frame'], coords_rois=clipped,
                        point_positions=points, verbose=0)
    path_rois = os.path.join(project, 'ROIs.h5')
    if os.path.exists(path_rois):
        os.remove(path_rois)
    rois.save_run_data(path_run_data=path_rois, overwrite=True, verbose=0)

    params = frh.make_params(fs=cam_fs, rank=args.rank, downsample_factor=args.downsample_factor,
                             f_min=args.f_min, f_max=args.f_max, point_spacing=args.point_spacing)
    frh.save_params(params, project)

    selected = trial_frames.query('isTone and isReward')
    counts = selected['trial_type'].value_counts()
    surplus = sess['video']['n_frames'] - np.asarray(sync['timeCamera']).size
    sess['status'] = 'prepared'
    sess['summary'] = (f"{rois.num_points} of {len(grid)} points, {counts.get('clamp', 0)} clamp / "
                       f"{counts.get('unclamp', 0)} unclamp trials, {cam_fs:.1f} fps"
                       + (f', {surplus} surplus video frames' if surplus else '')
                       + ('' if sess['placement'] in ('non-rigid', 'baseline session') else f", {sess['placement']}"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sessions', nargs='*', help='Session folders.')
    parser.add_argument('--root', help='Folder holding session folders (used with --pattern).')
    parser.add_argument('--pattern', default='*', help="Session name pattern under --root, e.g. '202611*-SL48*'.")
    parser.add_argument('--animal', action='append', default=[],
                        help='Only this animal, e.g. --animal M445. Repeat for several.')
    parser.add_argument('--drawn-only', dest='drawn_only', action='store_true',
                        help='Only animals that already have ROIs saved for at least one session.')
    parser.add_argument('--no-nonrigid', dest='nonrigid', action='store_false',
                        help='Skip the non-rigid refinement: place points by landmarks / registration only.')
    parser.add_argument('--redraw', action='store_true', help='Open the editor even if every session already has the shared shape.')
    parser.add_argument('--point_spacing', type=int, default=9, help='Pixels between tracked points.')
    parser.add_argument('--rank', type=int, default=12, help='Number of TCA factors.')
    parser.add_argument('--downsample_factor', type=int, default=10, help='Spectrogram time bins = fps / this.')
    parser.add_argument('--f_min', type=float, default=1.0)
    parser.add_argument('--f_max', type=float, default=60.0)
    args = parser.parse_args()

    folders = find_sessions(args)
    if not folders:
        parser.error('No sessions given. Pass session folders, or --root with --pattern.')

    import warnings
    from pyNeuroDAP import facerhythm as frh

    # ---- check every session before asking for any input ----
    print(f'Checking {len(folders)} sessions...')
    sessions, not_ready = [], []
    for folder in folders:
        name = os.path.basename(folder.rstrip(os.sep))
        try:
            files = frh.find_session_files(folder)
            video = frh.get_video_info(files['video'])
            sess = {'session': files['session'], 'animal': animal_of(files['session']),
                    'files': files, 'video': video, 'status': None, 'summary': '',
                    'saved': load_saved_rois(files['project'])}
            sess['frame'] = read_frame(files['video'], video['n_frames'] // 2)
            sess['reference'] = {'kind': 'middle frame', 'start_frame': lick_frame(files['project'], video)}
            sessions.append(sess)
            print(f"  ok        {name}")
        except Exception as err:
            not_ready.append((name, str(err).splitlines()[0]))
            print(f"  NOT READY {name}: {str(err).splitlines()[0]}")
    if not sessions:
        sys.exit('No session is ready.')

    # ---- part 1: ROIs ----
    qc_folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'roi_qc')
    ready = collect_rois(sessions, args.redraw, args.point_spacing, nonrigid=args.nonrigid, qc_folder=qc_folder)

    # ---- part 2: inputs ----
    print(f'\nPreparing {len(ready)} sessions (no input needed from here)...')
    import face_rhythm as fr
    for sess in ready:
        start = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                prepare_session(sess, args, fr, frh)
            print(f"  done   {sess['session']} ({time.time() - start:.0f} s)")
        except Exception as err:
            sess['status'] = f'FAILED: {str(err).splitlines()[0]}'
            print(f"  FAILED {sess['session']}: {str(err).splitlines()[0]}")

    # ---- summary ----
    print('\nSummary')
    for sess in sessions:
        print(f"  {sess['session']}: {sess['status']}" + (f" ({sess['summary']})" if sess['summary'] else ''))
    for name, reason in not_ready:
        print(f'  {name}: not ready ({reason})')
    prepared = [s for s in sessions if s['status'] == 'prepared']
    print(f'\n{len(prepared)} of {len(folders)} sessions prepared.')
    if prepared:
        path_list = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'prepared_sessions.txt')
        folders_done = [os.path.dirname(s['files']['project']) for s in prepared]
        if os.path.isfile(path_list):                     # keep sessions prepared in earlier runs
            with open(path_list) as f:
                folders_done = sorted(set(folders_done) | {line.strip() for line in f if line.strip()})
        with open(path_list, 'w') as f:
            f.write('\n'.join(folders_done) + '\n')
        print(f'Session list for upload: {path_list}')


if __name__ == '__main__':
    main()
