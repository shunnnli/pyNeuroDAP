"""Assemble the DMD supplementary figures (Supp 17–22) in Adobe Illustrator from the panel PDFs.

    python scripts/ep_lhb/supp_illustrator.py 17 18        # rebuild those .ai files in place
    python scripts/ep_lhb/supp_illustrator.py --preview 21 # untitled document, nothing saved

Each `supp_*.py` module exports one artboard-sized vector PDF per panel into `Results/ep_lhb/supp`.
This script imports them as named groups (live Helvetica text, no linked or raster art), aligned on
the registration rectangle that `supp_style.export` puts behind every panel. The previous content of
the .ai file is replaced; the first run copies the original into `Old versions/` beside it, and
every run copies the file it is about to replace to `<name> (previous).ai` there. A
`<name>_notes.pdf` (sample sizes, tests, exact p values) lands on the pasteboard right of the artboard.
"""

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from supp_style import OUT, W, H

NOTES_GAP = 24.  # the parameter table sits this far to the right of the artboard, points

FIGURES = Path(os.environ.get(
    "EP_FIGURES", Path.home() / "Library/CloudStorage/Dropbox-HarvardUniversity/Shun Li/2025 Shun Plasticity/Figures"))
DOCS = {17: "Supp 17-dmdQC", 18: "Supp 18-dmdSpotSelection", 19: "Supp 19-dmdSpotvsMini",
        20: "Supp 20-dmdAvgMaps", 21: "Supp 21-dmdOtherRanking",
        22: "Supp 22-dmdSpatial", 23: "Supp 23-dmdTransport"}

JSX = r"""
function isRegistration(it) {
  if (it.typename != 'PathItem' || !it.filled || it.fillColor.typename != 'RGBColor') return false;
  var c = it.fillColor;
  return Math.round(c.red) == 254 && Math.round(c.green) == 1 && Math.round(c.blue) == 254;
}
// The registration rectangle is drawn first, so it lies at the bottom: search from there and stop at the first hit.
function findRegistration(it) {
  if (isRegistration(it)) return it;
  if (it.typename != 'GroupItem') return null;
  for (var i = it.pageItems.length - 1; i >= 0; i--) {
    var hit = findRegistration(it.pageItems[i]);
    if (hit) return hit;
  }
  return null;
}
function importPanel(doc, layer, path, name, dx) {
  var g = layer.groupItems.createFromFile(new File(path));
  g.name = name;
  var reg = findRegistration(g);
  if (!reg) throw new Error('No registration rectangle in ' + path);
  var b = reg.geometricBounds, ab = doc.artboards[0].artboardRect;
  g.translate(ab[0] - b[0] + dx, ab[1] - b[1]);
  reg.remove();
  return g;
}
function isBold(range) { return range.characterAttributes.textFont.name.indexOf('Bold') >= 0; }
// Arial to Helvetica. One assignment per frame when its font is uniform; per character is far slower.
function swapFonts(doc) {
  var regular = app.textFonts.getByName('Helvetica'), bold = app.textFonts.getByName('Helvetica-Bold');
  var frames = doc.textFrames, mixed = 0;
  for (var i = 0; i < frames.length; i++) {
    var chars = frames[i].characters, n = chars.length;
    if (!n) continue;
    var first = isBold(chars[0]), uniform = true;
    if (n > 1) {
      if (isBold(chars[n - 1]) != first) uniform = false;
      else if (isBold(chars[Math.floor(n / 2)]) != first) uniform = false;
    }
    if (uniform) { frames[i].textRange.characterAttributes.textFont = first ? bold : regular; continue; }
    mixed++;
    for (var k = 0; k < n; k++) chars[k].characterAttributes.textFont = isBold(chars[k]) ? bold : regular;
  }
  return mixed;
}
function findDocument(path) {
  for (var i = 0; i < app.documents.length; i++) {
    try { if (app.documents[i].fullName.fsName == path) return app.documents[i]; } catch (e) {}
  }
  return null;
}
var TARGET = %(target)s, PANELS = %(panels)s, PREVIEW = %(preview)s, PNG = %(png)s, LAYER = %(layer)s;
var previous = app.documents.length ? app.activeDocument : null;
var alerts = app.userInteractionLevel, result;
app.userInteractionLevel = UserInteractionLevel.DONTDISPLAYALERTS;  // a missing link in a draft must not block the run
try {
  var doc, opened = false;
  if (PREVIEW) {
    doc = app.documents.add(DocumentColorSpace.RGB, %(w)s, %(h)s);
  } else {
    doc = findDocument(TARGET);
    if (!doc) { doc = app.open(new File(TARGET)); opened = true; }
  }
  app.activeDocument = doc;
  var layer = doc.layers.add();
  layer.name = LAYER;
  for (var i = doc.layers.length - 1; i >= 0; i--) {
    var old = doc.layers[i];
    if (old == layer) continue;
    old.locked = false; old.visible = true;
    old.remove();
  }
  for (var j = 0; j < PANELS.length; j++) importPanel(doc, layer, PANELS[j][0], PANELS[j][1], PANELS[j][2]);
  var mixed = swapFonts(doc);
  var report = [doc.name, doc.documentColorSpace == DocumentColorSpace.RGB ? 'RGB' : 'CMYK',
                'groups ' + layer.groupItems.length, 'text ' + doc.textFrames.length,
                'paths ' + doc.pathItems.length, 'raster ' + doc.rasterItems.length,
                'placed ' + doc.placedItems.length, 'mixed-font frames ' + mixed];
  var o = new ExportOptionsPNG24();
  o.artBoardClipping = true; o.horizontalScale = 300; o.verticalScale = 300; o.transparency = false;
  doc.exportFile(new File(PNG), ExportType.PNG24, o);
  if (PREVIEW) { doc.close(SaveOptions.DONOTSAVECHANGES); }
  else {
    var s = new IllustratorSaveOptions();
    s.pdfCompatible = true; s.embedICCProfile = true; s.compressed = true;
    doc.saveAs(new File(TARGET), s);
    report.push('saved');
    if (opened) doc.close(SaveOptions.DONOTSAVECHANGES);  // leave Illustrator's open documents as they were
  }
  result = report.join(' | ');
} finally {
  app.userInteractionLevel = alerts;
  if (previous) { try { app.activeDocument = previous; } catch (e) {} }
}
result;
"""


def js(value):
    import json
    return json.dumps(value, ensure_ascii=False)


def panel(path, figure):
    """[file, group name, shift to the right]: panels on the artboard, the parameter table beside it."""
    key = path.stem.split("_", 1)[1]
    return [str(path), f"{'Parameters' if key == 'notes' else key} - {figure}", W + NOTES_GAP if key == "notes" else 0.]


def assemble(number, preview=False, png=None):
    stem = DOCS[number]
    target = FIGURES / f"{stem}.ai"
    panels = sorted(OUT.glob(f"supp{number}_*.pdf"))
    if not panels:
        raise FileNotFoundError(f"No panel PDFs for supp{number} in {OUT}")
    if not preview:
        if not target.exists():
            raise FileNotFoundError(target)
        backup = FIGURES / "Old versions" / f"{stem} (draft).ai"
        backup.parent.mkdir(exist_ok=True)
        if not backup.exists():
            shutil.copy2(target, backup)
        shutil.copy2(target, backup.with_name(f"{stem} (previous).ai"))  # the file as it was before this run
    png = Path(png or OUT / f"supp{number}_illustrator.png")
    script = JSX % dict(
        target=js(str(target)), preview="true" if preview else "false", png=js(str(png)),
        layer=js(stem), w=W, h=H,
        panels=js([panel(p, stem.split("-", 1)[1]) for p in panels]))
    with tempfile.NamedTemporaryFile("w", suffix=".jsx", delete=False, encoding="utf-8") as f:
        f.write(script)
    command = ('with timeout of 1800 seconds\n'
               f'tell application "Adobe Illustrator" to do javascript (read POSIX file "{f.name}" as «class utf8»)\n'
               'end timeout')
    done = subprocess.run(["osascript", "-e", command], capture_output=True, text=True)
    os.unlink(f.name)
    if done.returncode:
        raise RuntimeError(done.stderr.strip())
    return done.stdout.strip()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("numbers", nargs="+", type=int, choices=sorted(DOCS))
    parser.add_argument("--preview", action="store_true", help="build in an untitled document; save nothing")
    args = parser.parse_args()
    for n in args.numbers:
        print(assemble(n, preview=args.preview))
