"""
Prepare Face Rhythm inputs for many sessions at once.

Run on the Mac in the `face_rhythm` env:

    python prepare_sessions.py SESSION_FOLDER [SESSION_FOLDER ...]
    python prepare_sessions.py --root /path/to/Recordings/202604-BiPOLES --pattern '2026112*-SL48*'

It works in two parts:

1. You: an ROI editor opens for each session in turn, already showing two
   default polygons. Adjust them and press Enter to move to the next session.
2. Unattended: for every session it writes, into <session>/facerhythm/,
   trial_frames.csv, ROIs.h5 and params.json.

ROI editor
    face ROI (cyan)        where points are placed and tracked
    background mask (orange)  pixels outside it are blacked out before tracking;
                           it must contain the face ROI with some margin, and
                           should leave out things that move but are not the
                           face (lick spout, paws, holder)

    drag a corner          move it
    drag an edge           add a corner there and move it
    drag inside a polygon  move the whole polygon
    right-click a corner   delete it
    Enter                  accept and go to the next session
    r                      reset to the defaults shown when the window opened
    up / down arrow        brighter / darker picture (display only)
    left / right arrow     show frames from 10, 30, 50, 70, 90% of the session,
                           to check the ROIs across poses (starts at 50%)
    s                      skip this session
    q or Esc               stop editing; sessions accepted so far are still prepared

Defaults come from, in order: this session's own saved ROIs, the most recent
ROIs accepted for the same animal in this run, the last ROIs accepted in this
run, a standard head-shaped starting polygon.

Sessions that already have ROIs are not shown again unless --redraw is given.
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
# ROI editor
# ----------------------------------------------------------------------------

class RoiEditor:
    """Edit the two ROI polygons on top of one example frame."""

    PICK_PX = 10      # how close (screen pixels) a click must be to a corner or edge
    FRAME_FRACTIONS = [0.1, 0.3, 0.5, 0.7, 0.9]   # frames the arrow keys step through

    def __init__(self, frame, polygons, title='', frame_loader=None):
        import matplotlib.pyplot as plt

        self.frame = frame
        self.height, self.width = frame.shape[:2]
        self.defaults = {name: np.array(polygons[name], float) for name in ROI_NAMES}
        self.polygons = {name: poly.copy() for name, poly in self.defaults.items()}
        self.result = None            # 'accept', 'skip' or 'quit'
        self._drag = None             # (name, vertex index) or (name, 'all', last xy)
        # frame_loader(fraction) returns the frame at that fraction of the video
        self._frame_loader = frame_loader
        self._frames = {0.5: frame}   # cache, keyed by fraction of the session
        self._fraction_idx = self.FRAME_FRACTIONS.index(0.5)
        self._title = title

        # r, s, q and the arrows are matplotlib shortcuts by default
        for shortcut in ('keymap.home', 'keymap.save', 'keymap.quit', 'keymap.quit_all',
                         'keymap.back', 'keymap.forward'):
            plt.rcParams[shortcut] = []

        self.fig, self.ax = plt.subplots(figsize=(9, 7.5))
        # Display only: the saved example frame and the tracking use the raw video.
        self._stretched = self._stretch(frame)
        self.gamma = 0.6                                  # < 1 brightens dark fur
        self.image = self.ax.imshow(self._stretched ** self.gamma, cmap='gray', vmin=0, vmax=1)
        self.ax.set_axis_off()
        self._set_title()
        self.fig.text(0.5, 0.02,
                      'drag corner: move   drag edge: add corner   drag inside: move all   '
                      'right-click corner: delete\nleft / right arrow: other frames   '
                      'up / down arrow: brighter / darker   '
                      'Enter: accept   r: reset   s: skip   q: stop',
                      ha='center', fontsize=9)
        self.artists = {}
        for name in ROI_NAMES[::-1]:                      # draw the mask underneath
            line, = self.ax.plot([], [], '-o', color=ROI_COLORS[name], lw=1.8, ms=6,
                                 mfc='white', label=ROI_LABELS[name])
            self.artists[name] = line
        self.ax.legend(loc='upper right', fontsize=9, framealpha=0.8)
        self._redraw()

        canvas = self.fig.canvas
        canvas.mpl_connect('button_press_event', self.on_press)
        canvas.mpl_connect('motion_notify_event', self.on_motion)
        canvas.mpl_connect('button_release_event', self.on_release)
        canvas.mpl_connect('key_press_event', self.on_key)
        canvas.mpl_connect('close_event', self.on_close)

    # ---- drawing ----
    @staticmethod
    def _stretch(frame):
        lo, hi = np.percentile(frame, [0.5, 99.5])
        return np.clip((frame.astype(float) - lo) / max(hi - lo, 1), 0, 1)

    def _set_title(self):
        fraction = self.FRAME_FRACTIONS[self._fraction_idx]
        self.ax.set_title(f'{self._title}\nframe at {fraction:.0%} of the session', fontsize=10)

    def step_frame(self, direction):
        """Show the next or previous example frame; the polygons stay where they are."""
        if self._frame_loader is None:
            return
        idx = int(np.clip(self._fraction_idx + direction, 0, len(self.FRAME_FRACTIONS) - 1))
        fraction = self.FRAME_FRACTIONS[idx]
        if fraction not in self._frames:
            try:
                self._frames[fraction] = self._frame_loader(fraction)
            except Exception as err:
                print(f'  could not read the frame at {fraction:.0%}: {err}')
                return
        self._fraction_idx = idx
        self._stretched = self._stretch(self._frames[fraction])
        self.image.set_data(self._stretched ** self.gamma)
        self._set_title()
        self.fig.canvas.draw_idle()

    def _redraw(self):
        for name, line in self.artists.items():
            closed = np.vstack([self.polygons[name], self.polygons[name][:1]])
            line.set_data(closed[:, 0], closed[:, 1])
        self.fig.canvas.draw_idle()

    def _clip(self, xy):
        return np.array([np.clip(xy[0], 0, self.width - 1), np.clip(xy[1], 0, self.height - 1)])

    # ---- hit testing (in screen pixels, so it does not depend on zoom) ----
    def _to_screen(self, points):
        return self.ax.transData.transform(np.atleast_2d(points))

    def _nearest_vertex(self, event):
        best = None
        for name in ROI_NAMES:
            dist = np.linalg.norm(self._to_screen(self.polygons[name]) - [event.x, event.y], axis=1)
            idx = int(np.argmin(dist))
            if dist[idx] <= self.PICK_PX and (best is None or dist[idx] < best[2]):
                best = (name, idx, dist[idx])
        return best

    def _nearest_edge(self, event):
        best = None
        for name in ROI_NAMES:
            screen = self._to_screen(self.polygons[name])
            for idx in range(len(screen)):
                dist, _ = distance_to_segment([event.x, event.y], screen[idx],
                                              screen[(idx + 1) % len(screen)])
                if dist <= self.PICK_PX and (best is None or dist < best[2]):
                    best = (name, idx, dist)
        return best

    # ---- events ----
    def on_press(self, event):
        if event.inaxes is not self.ax or event.xdata is None:
            return
        # leave clicks alone while the toolbar's zoom or pan tool is active
        if getattr(getattr(self.fig.canvas, 'toolbar', None), 'mode', ''):
            return
        xy = np.array([event.xdata, event.ydata])
        vertex = self._nearest_vertex(event)

        if event.button == 3:
            if vertex and len(self.polygons[vertex[0]]) > 3:
                self.polygons[vertex[0]] = np.delete(self.polygons[vertex[0]], vertex[1], axis=0)
                self._redraw()
            return
        if event.button != 1:
            return

        if vertex:
            self._drag = (vertex[0], vertex[1])
            return
        edge = self._nearest_edge(event)
        if edge:
            name, idx, _ = edge
            self.polygons[name] = np.insert(self.polygons[name], idx + 1, self._clip(xy), axis=0)
            self._drag = (name, idx + 1)
            self._redraw()
            return
        for name in ROI_NAMES:                            # the face ROI wins where they overlap
            if point_in_polygon(xy, self.polygons[name]):
                self._drag = (name, 'all', xy)
                return

    def on_motion(self, event):
        if self._drag is None or event.inaxes is not self.ax or event.xdata is None:
            return
        xy = np.array([event.xdata, event.ydata])
        name = self._drag[0]
        if self._drag[1] == 'all':
            moved = self.polygons[name] + (xy - self._drag[2])
            # keep the whole polygon inside the frame
            shift = np.minimum(0, moved.min(0)) + np.maximum(
                0, moved.max(0) - [self.width - 1, self.height - 1])
            self.polygons[name] = moved - shift
            self._drag = (name, 'all', xy - shift)
        else:
            self.polygons[name][self._drag[1]] = self._clip(xy)
        self._redraw()

    def on_release(self, event):
        self._drag = None

    def on_key(self, event):
        key = (event.key or '').lower()
        if key in ('up', 'down'):
            self.gamma = float(np.clip(self.gamma * (0.8 if key == 'up' else 1.25), 0.15, 2.5))
            self.image.set_data(self._stretched ** self.gamma)
            self.fig.canvas.draw_idle()
            return
        if key in ('left', 'right'):
            self.step_frame(-1 if key == 'left' else 1)
            return
        if key == 'r':
            self.polygons = {name: poly.copy() for name, poly in self.defaults.items()}
            self._redraw()
            return
        outcome = {'enter': 'accept', 's': 'skip', 'q': 'quit', 'escape': 'quit'}.get(key)
        if outcome:
            self.result = outcome
            import matplotlib.pyplot as plt
            plt.close(self.fig)

    def on_close(self, event):
        if self.result is None:       # window closed with the mouse
            self.result = 'quit'

    def run(self):
        """Show the window and block until a key decides the outcome."""
        import matplotlib.pyplot as plt
        plt.show(block=True)
        return self.result, {name: poly.copy() for name, poly in self.polygons.items()}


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
    return unique


def read_frame(video_path, frame_idx):
    import cv2
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise IOError(f'Could not read frame {frame_idx} of {video_path}')
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def load_saved_polygons(project_folder):
    """ROI polygons saved for a session, from roi_polygons.json or ROIs.h5; else None."""
    path_json = os.path.join(project_folder, POLYGON_FILE)
    if os.path.isfile(path_json):
        with open(path_json) as f:
            return {name: np.array(points, float) for name, points in json.load(f).items()}
    path_h5 = os.path.join(project_folder, 'ROIs.h5')
    if os.path.isfile(path_h5):
        import h5py
        with h5py.File(path_h5, 'r') as f:
            if 'roi_points' in f and all(name in f['roi_points'] for name in ROI_NAMES):
                return {name: f['roi_points'][name][()].astype(float) for name in ROI_NAMES}
    return None


def save_polygons(project_folder, polygons):
    os.makedirs(project_folder, exist_ok=True)
    with open(os.path.join(project_folder, POLYGON_FILE), 'w') as f:
        json.dump({name: np.round(poly, 1).tolist() for name, poly in polygons.items()}, f, indent=2)


def fit_to_frame(polygons, height, width):
    """Clip polygons taken from another session into this frame."""
    return {name: np.column_stack([np.clip(poly[:, 0], 0, width - 1),
                                   np.clip(poly[:, 1], 0, height - 1)])
            for name, poly in polygons.items()}


# ----------------------------------------------------------------------------
# Part 1: ROIs (needs you)
# ----------------------------------------------------------------------------

def collect_rois(sessions, redraw):
    """
    Open the editor for each session that needs ROIs. Returns the sessions to
    prepare, each with 'polygons' and 'frame' filled in.
    """
    ready, last_by_animal, last_any = [], {}, None
    to_edit = [s for s in sessions if redraw or s['saved'] is None]
    print(f'\n{len(to_edit)} of {len(sessions)} sessions need ROIs '
          f'({len(sessions) - len(to_edit)} already have them).')

    stopped = False
    for sess in sessions:
        needs_edit = redraw or sess['saved'] is None
        if not needs_edit:
            sess['polygons'] = sess['saved']
            ready.append(sess)
            last_by_animal[sess['animal']] = last_any = sess['saved']
            continue
        if stopped:
            sess['status'] = 'not reached (editing stopped)'
            continue

        frame = sess['frame']
        height, width = frame.shape
        start = sess['saved'] or last_by_animal.get(sess['animal']) or last_any
        source = ('its own saved ROIs' if sess['saved'] else
                  f"previous {sess['animal']} session" if sess['animal'] in last_by_animal else
                  'previous session' if last_any else 'the standard starting shape')
        polygons = fit_to_frame(start, height, width) if start else default_polygons(height, width)

        position = to_edit.index(sess) + 1
        video_path, n_frames = sess['files']['video'], sess['video']['n_frames']
        editor = RoiEditor(frame, polygons,
                           title=f"{sess['session']}   ({position} of {len(to_edit)}, "
                                 f"starting from {source})",
                           frame_loader=lambda fraction, v=video_path, n=n_frames:
                               read_frame(v, int(fraction * (n - 1))))
        result, polygons = editor.run()

        if result == 'accept':
            save_polygons(sess['files']['project'], polygons)
            sess['polygons'] = polygons
            ready.append(sess)
            last_by_animal[sess['animal']] = last_any = polygons
            print(f"  ROIs accepted: {sess['session']}")
        elif result == 'skip':
            sess['status'] = 'skipped in editor'
            print(f"  skipped:       {sess['session']}")
        else:
            sess['status'] = 'not reached (editing stopped)'
            stopped = True
            print('  Editing stopped. Preparing the sessions accepted so far.')
    return ready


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

    rois = fr.rois.ROIs(select_mode='custom', exampleImage=sess['frame'],
                        coords_rois={name: np.asarray(sess['polygons'][name], float)
                                     for name in ROI_NAMES}, verbose=0)
    rois.make_points(rois=rois[0], point_spacing=args.point_spacing)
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
    sess['summary'] = (f"{rois.num_points} points, {counts.get('clamp', 0)} clamp / "
                       f"{counts.get('unclamp', 0)} unclamp trials, {cam_fs:.1f} fps"
                       + (f', {surplus} surplus video frames' if surplus else ''))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sessions', nargs='*', help='Session folders.')
    parser.add_argument('--root', help='Folder holding session folders (used with --pattern).')
    parser.add_argument('--pattern', default='*', help="Session name pattern under --root, e.g. '202611*-SL48*'.")
    parser.add_argument('--redraw', action='store_true', help='Open the editor even for sessions that already have ROIs.')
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
                    'saved': load_saved_polygons(files['project'])}
            sess['frame'] = read_frame(files['video'], video['n_frames'] // 2)
            sessions.append(sess)
            print(f"  ok        {name}")
        except Exception as err:
            not_ready.append((name, str(err).splitlines()[0]))
            print(f"  NOT READY {name}: {str(err).splitlines()[0]}")
    if not sessions:
        sys.exit('No session is ready.')

    # ---- part 1: ROIs ----
    ready = collect_rois(sessions, args.redraw)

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
        with open(path_list, 'w') as f:
            f.write('\n'.join(os.path.dirname(s['files']['project']) for s in prepared) + '\n')
        print(f'Session list for upload: {path_list}')


if __name__ == '__main__':
    main()
