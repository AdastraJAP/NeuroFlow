"""
Calibration manifest (owner: Member B): where rest_ref / rom_ref came from.

segment.calibrate() returns two bare numbers, so nothing stops references made on
one angle (or person) from being used on another. For real-data runs (G2, B8) the
references travel in a small JSON manifest instead:

    {"manifest_version": 1, "angle_col": "theta_v_deg",
     "rest_ref": ..., "rom_ref": ...,            exact values from calibrate()
     "subject_id": "P001", "session_id": "...",  whose calibration it is
     "source": "...", "source_blocks": [...],    what was calibrated on
     "source_files": [{"name": ..., "sha256": ...,  the file as read
                       "sha256_lf": ..., "sha256_crlf": ...}],   line endings as LF / CRLF
     "method": "segment.calibrate",
     "tilt_slope": ...,                           optional: features.tilt_slope(), deg of
                                                  shoulder tilt per deg of elevation
                                                  (null if the block has no tilt data)
     "side": "left" | "right"}                    the calibrated arm (A5): taken from the
                                                  recordings, or given for old sidecars
                                                  whose rows have no "arm"; null if neither
                                                  says it, and then the sidecars are refused

check_manifest(m, frames, angle_col, source) is the only way B8 gets the numbers.
source is the folder with the calibration recordings themselves (the sidecars, or
a frames v2 export). It raises when:
  - the manifest's angle_col differs from the angle being segmented,
  - the subject differs from the frames' subject,
  - a source block is one of the blocks being evaluated (test clips stay held out),
  - the values are not finite or rom_ref <= 0,
  - the manifest or its recordings are of one arm and the frames of the other
    (A5: each arm has its own calibration),
  - a source block has no recorded hash, or its recording in source is missing or
    has another hash (verify_sources; PR #20 re-review).
A different session only warns (and is reported): on G1 the calibration comes
from separate practice clips, so a same-session calibration isn't possible yet.
session_id may be null when the source has no session ID (G1 practice clips);
that also warns, and "notes" says why.

Make one from Adastra's V4 practice sidecars (*.jsonl):
    python -m neuroflow.segmentation.calib_manifest data/g1/practice/complete_0{7,8,9}.jsonl \\
        --subject P001 --no-session --note "practice metadata has no session ID" \
        --out data/g1/calibration_manifest.json
"""

import argparse
import hashlib
import json
import os

import numpy as np
import pandas as pd

from neuroflow.segmentation.features import TILT_COL, rep_features, tilt_slope, with_saved_tilt
from neuroflow.segmentation.segment import ANGLE_COLS, calibrate, frames_angle_col, segment_reps

MANIFEST_VERSION = 1
GAP_MS = 1000.0       # practice clips are joined back to back with 1 s of nothing between


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# Hash policy (PR #18 review, PR #20 review): every calibration source must have a
# recorded hash; a source without one is refused, never let through unchecked.
# B's sidecars are LF copies of the recorder's CRLF files, so their raw hashes differ
# from the export manifest's. Each source file keeps three hashes: as read (sha256),
# with every line ending made LF, and made CRLF.
#   B's own copy (calib_blocks, sidecars)      raw bytes must match sha256 exactly
#   the recorder's original (export_calib_*)   raw bytes must match one of the three,
#                                              i.e. differ from B's copy by line
#                                              endings alone
# Any other byte change fails.
HASH_KEYS = ("sha256", "sha256_lf", "sha256_crlf")


def _hashes(path):
    """{"name", "sha256", "sha256_lf", "sha256_crlf"} for one source file."""
    with open(path, "rb") as f:
        raw = f.read()
    lf = raw.replace(b"\r\n", b"\n")
    return {"name": os.path.basename(path), "sha256": hashlib.sha256(raw).hexdigest(),
            "sha256_lf": hashlib.sha256(lf).hexdigest(),
            "sha256_crlf": hashlib.sha256(lf.replace(b"\n", b"\r\n")).hexdigest()}


# V4's saved arm_elevation_deg is the shoulder-to-elbow angle against the downward
# image vertical (Adastra, #18), i.e. theta_v_deg. It is never relabelled.
V4_ANGLE_COL = "theta_v_deg"
V4_ANGLE_DEFINITION = "shoulder_to_elbow_vs_downward_image_vertical"


def _one_arm(arms, what):
    """The single arm in arms (None where not recorded), or None if none is recorded.
    Rows without an arm predate A5 and can't be mixed with rows that have one."""
    arms = set(arms)
    if not arms <= {None, "left", "right"}:
        raise ValueError(f"{what}: arm must be left or right, got {sorted(map(str, arms))}")
    if len(arms) > 1:
        raise ValueError(f"{what}: the arm is not the same everywhere: {sorted(map(str, arms))}")
    return arms.pop() if arms else None


def read_sidecar(path, angle_col=V4_ANGLE_COL):
    """
    One V4 sidecar (one JSON object per frame): frame_idx, t_capture_ms, the
    elevation angle, shoulder_tilt_deg and side. Frames marked not usable get NaN.
    side is the rows' own "arm" (A5, PR #7), missing for older sidecars without it;
    a sidecar with more than one arm, or an arm on only some rows, raises.
    frame_idx is the sidecar's own "frame" number, kept as recorded (never
    renumbered): every row needs one, as a whole number, strictly increasing.
    The angle is V4's arm_elevation_deg, so angle_col must be theta_v_deg; a row
    that records another angle_definition raises (PR #20 review).
    """
    if angle_col != V4_ANGLE_COL:
        raise ValueError(f"V4 sidecars measure {V4_ANGLE_COL} ({V4_ANGLE_DEFINITION}); "
                         f"they can't be read as {angle_col!r}")
    rows = [json.loads(line) for line in open(path) if line.strip()]
    if not rows:
        raise ValueError(f"{path}: the sidecar has no frames")
    defs = sorted({str(r["angle_definition"]) for r in rows if r.get("angle_definition") is not None})
    if defs and defs != [V4_ANGLE_DEFINITION]:
        raise ValueError(f"{path}: angle_definition {defs}, expected {V4_ANGLE_DEFINITION}")
    frame = [r.get("frame") for r in rows]
    if any(type(f) is not int for f in frame):
        raise ValueError(f"{path}: every row needs an integer 'frame' number")
    if any(b <= a for a, b in zip(frame, frame[1:])):
        raise ValueError(f"{path}: 'frame' numbers must be strictly increasing (repeated or out of order)")
    arm = _one_arm([r.get("arm") for r in rows], path)
    ok = [bool(r.get("usable")) for r in rows]
    return pd.DataFrame({
        "frame_idx": np.asarray(frame, dtype="int64"),
        "t_capture_ms": [float(r["timestamp_ms"]) for r in rows],
        angle_col: [r["arm_elevation_deg"] if u else np.nan for r, u in zip(rows, ok)],
        TILT_COL: [r.get(TILT_COL, np.nan) if u else np.nan for r, u in zip(rows, ok)],
        "side": pd.Series([arm] * len(rows), dtype=object),
    }).astype({angle_col: float, TILT_COL: float})


def practice_frames(paths, angle_col=V4_ANGLE_COL):
    """Adastra's V4 practice sidecars joined into one calibration block
    (t_capture_ms, the angle, shoulder_tilt_deg and side), with GAP_MS between clips.
    All clips must be of the same arm.
    Only for calibrate(): the joined table is not one source block, so it drops
    the clips' frame numbers rather than mix them."""
    parts, off = [], 0.0
    for p in paths:
        f = read_sidecar(p, angle_col).drop(columns="frame_idx")
        f["t_capture_ms"] += off
        parts.append(f)
        off = f["t_capture_ms"].max() + GAP_MS
    _one_arm([f["side"].iloc[0] for f in parts], "calibration clips")
    return pd.concat(parts, ignore_index=True)


# ---- calibration reps (reps schema v2, issue #14 / PR #16) ----

def calib_blocks(m, folder, condition="normal", level="unspecified", block_role="practice"):
    """
    The manifest's source clips as frames blocks, one per source block, read from
    folder/<block>.jsonl. block_role is the clips' recorded role (sidecars don't
    carry it; G1's complete_07-09 are "practice", Adastra, PR #18); the reps get
    is_calib = True from the manifest instead of a rewritten role. Every sidecar
    needs a recorded sha256 in the manifest that its bytes match exactly (B's own
    copy, see the hash policy); a missing or different hash raises, so the reps come
    from exactly the clips rest_ref / rom_ref were made on. frame_idx is the
    sidecar's own frame number (read_sidecar). session_id is the manifest's (may be null).
    side is the arm the sidecar's rows record, which must be the manifest's; rows
    without an arm (recorded before A5) take the manifest's, which must then be left
    or right: an unknown arm is never accepted (PR #20 review).
    """
    if block_role not in ("calib", "practice"):
        raise ValueError(f"calibration clips must be recorded as calib or practice, not {block_role!r}")
    hashes = {f["name"]: f.get("sha256") for f in m.get("source_files", [])}
    blocks = []
    for b in m["source_blocks"]:
        path = os.path.join(folder, f"{b}.jsonl")
        want = hashes.get(os.path.basename(path))
        if not want:
            raise ValueError(f"{path}: the calibration manifest records no sha256 for it; "
                             "a source without a hash is never accepted")
        if _sha256(path) != want:
            raise ValueError(f"{path}: sha256 differs from the calibration manifest")
        f = read_sidecar(path, m["angle_col"])
        arm, side = f["side"].iloc[0], m.get("side")
        if arm and side and arm != side:
            raise ValueError(f"{path}: recorded with the {arm} arm, the calibration manifest "
                             f"says {side}")
        if not arm and side not in ("left", "right"):
            raise ValueError(f"{path}: the recording has no arm and the calibration manifest's side "
                             f"is {side!r}; it must say left or right")
        blocks.append(f.assign(subject_id=m["subject_id"], session_id=m["session_id"],
                               block_id=b, block_role=block_role, condition=condition,
                               level=level, side=arm or side))
    return blocks


def calib_reps(m, folder, **meta):
    """
    Calibration reps for the scorer (is_calib True): every source clip
    segmented and featurised with the manifest's own rest_ref / rom_ref and angle.
    Returns (reps, blocks); blocks are the frames, e.g. for rep_curves. A rep whose
    end is outside the clip keeps NaN t_end_ms / duration_s, as everywhere else.
    Tilt uses the manifest's tilt_slope (missing -> max_shoulder_tilt_excess_deg NaN).
    """
    return _reps_of_blocks(m, calib_blocks(m, folder, **meta))


def _reps_of_blocks(m, blocks):
    rest, rom, angle = float(m["rest_ref"]), float(m["rom_ref"]), m["angle_col"]
    slope = m.get("tilt_slope")
    reps = [rep_features(f, segment_reps(f, rom, rest, angle_col=angle), rest, rom,
                         tilt_slope=slope)
            for f in blocks]
    reps = pd.concat(reps, ignore_index=True)
    reps["is_calib"] = pd.array([True] * len(reps), dtype="boolean")   # named by the manifest
    return reps, blocks


# ---- frames schema v2 (Adastra's export_v4_v2, PR #18) ----

def load_export(folder):
    """
    (frames, export manifest) from one export_v4_v2 output folder: frames.parquet
    with V4's saved shoulder_tilt_deg joined from frame_provenance.parquet, and
    manifest.json (per clip: block_id, clip_id, side, role, sha256 of the original
    recorder files).
    """
    with open(os.path.join(folder, "manifest.json")) as f:
        export = json.load(f)
    if export.get("schema_version") != 2:
        raise ValueError(f"{folder}: frames export schema_version {export.get('schema_version')}, "
                         "expected 2")
    frames = pd.read_parquet(os.path.join(folder, export["frames_parquet"]))
    if not (frames["schema_version"] == 2).all():
        raise ValueError(f"{folder}: frames.parquet is not schema v2")
    prov = pd.read_parquet(os.path.join(folder, export["provenance_parquet"]))
    return with_saved_tilt(frames, prov), export


def export_calib_blocks(m, frames, export):
    """
    The manifest's source blocks taken from a frames v2 export, for calibration
    reps. Each source block is found by block_id (else clip_id) in the export
    manifest, and the sha256 of its V4 sidecar (live_pose.jsonl) must be one of
    the hashes the calibration manifest recorded for that block (HASH_KEYS: the
    copy as read, LF, CRLF), so the reps come from exactly the recordings
    rest_ref / rom_ref were made on, up to line endings.
    The frames and the reps keep their recorded role (PR #18: a practice clip
    stays practice); the reps get is_calib = True because the calibration
    manifest names them. A test clip is never accepted as calibration. Subject,
    session, side, condition and level come from the frames and must agree with
    the manifest where it records them; the angle must be the manifest's. The
    frames must say left or right: an unknown arm is never accepted.
    """
    hashes = {}
    for f in m.get("source_files", []):
        hashes.setdefault(f["name"].split(".")[0], set()).update(
            f[k] for k in HASH_KEYS if f.get(k))
    clips = export["clips"]
    blocks = []
    for b in m["source_blocks"]:
        found = ([c for c in clips if c["block_id"] == b]
                 or [c for c in clips if c["clip_id"] == b])
        if len(found) != 1:
            raise ValueError(f"calibration block {b}: {len(found)} matching clips in the export")
        clip = found[0]
        if not hashes.get(b):
            raise ValueError(f"calibration block {b}: the calibration manifest records no hash "
                             "for it; a source without a hash is never accepted")
        got = clip.get("sources", {}).get("live_pose.jsonl", {}).get("sha256")
        if not got:
            raise ValueError(f"calibration block {b}: the export manifest records no sha256 "
                             "for its live_pose.jsonl")
        if got not in hashes[b]:
            raise ValueError(f"calibration block {b}: the exported recording's sha256 differs "
                             "from the calibration manifest (also with LF or CRLF line endings)")
        f = frames[frames["block_id"].astype(str) == clip["block_id"]]
        if f.empty:
            raise ValueError(f"calibration block {b}: no frames for {clip['block_id']}")
        role = sorted(f["block_role"].astype(str).unique())
        if role not in (["calib"], ["practice"]):
            raise ValueError(f"calibration block {b} was recorded as {role}, not calib or practice")
        frames_angle_col(f, m["angle_col"])            # raises on another angle
        if sorted(f["subject_id"].astype(str).unique()) != [m["subject_id"]]:
            raise ValueError(f"calibration block {b} is not subject {m['subject_id']}")
        sessions = f["session_id"].dropna().astype(str).unique()
        if m["session_id"] is not None and list(sessions) != [m["session_id"]]:
            raise ValueError(f"calibration block {b}: session {list(sessions)}, "
                             f"manifest says {m['session_id']}")
        sides = sorted(f["side"].astype(str).unique())
        if sides not in (["left"], ["right"]):
            raise ValueError(f"calibration block {b}: the exported frames' side is {sides}; "
                             "it must be left or right")
        if m.get("side") and sides != [m["side"]]:
            raise ValueError(f"calibration block {b}: side differs from the manifest's {m['side']}")
        blocks.append(f.sort_values("frame_idx"))
    return blocks


def export_calib_reps(m, folder):
    """calib_reps() from a frames v2 export folder (load_export) instead of sidecars.
    Returns (reps, blocks)."""
    frames, export = load_export(folder)
    return _reps_of_blocks(m, export_calib_blocks(m, frames, export))


def verify_sources(m, source):
    """
    Check the manifest's source blocks against the recordings in the folder source,
    before rest_ref / rom_ref are used (PR #20 re-review). source is either
      - a frames v2 export (it has a manifest.json): export_calib_blocks' checks, or
      - the folder with B's sidecars, <block>.jsonl: calib_blocks' checks.
    Every source block needs a recorded hash that matches its recording; anything
    missing or different raises. Returns the verified blocks' frames (in an export
    their block_id can differ from source_blocks, which may name clip_ids).
    """
    if not source:
        raise ValueError("the calibration sources are needed to verify the manifest: give the "
                         "folder with the sidecars or the frames v2 export")
    if not m["source_blocks"]:
        raise ValueError("the calibration manifest names no source blocks")
    if os.path.exists(os.path.join(source, "manifest.json")):
        return export_calib_blocks(m, *load_export(source))
    return calib_blocks(m, source)


def manifest_reps(m, frames, source):
    """
    Reps for evaluation through the calibration manifest (PR #15 review: the
    references are only used with the angle they were made on). For frames of
    one subject: the angle is the frames' own (frames_angle_col, which raises if
    it isn't the manifest's), check_manifest() checks subject, side, held-out
    source blocks, values and the calibration recordings in the folder source
    (verify_sources), then each block is segmented and featurised with
    the manifest's rest_ref / rom_ref / tilt_slope. Returns (reps, warnings).
    """
    angle = frames_angle_col(frames, m["angle_col"])
    rest, rom, warnings = check_manifest(m, frames, angle, source)
    reps = [rep_features(f, segment_reps(f, rom, rest, angle_col=angle), rest, rom,
                         tilt_slope=m.get("tilt_slope"))
            for _, f in frames.groupby("block_id", sort=True)]
    return pd.concat(reps, ignore_index=True), warnings


def make_manifest(frames, angle_col, subject_id, session_id, source, source_blocks, source_files=(),
                  notes="", side=None):
    """Run calibrate() on a calibration block and record where the numbers came from.
    session_id None = the source has no session ID (recorded as null, never guessed).
    The arm comes from the frames' own side; side is only needed when they record
    none (G1 sidecars) and must agree when they do. check_manifest refuses frames of
    the other arm."""
    if "side" in frames.columns:
        recorded = _one_arm([None if pd.isna(s) else s for s in frames["side"].unique()],
                            "calibration frames")
        if recorded and side and recorded != side:
            raise ValueError(f"calibration frames are of the {recorded} arm, not {side}")
        side = recorded or side
    rest, rom = calibrate(frames, angle_col=angle_col)
    slope = tilt_slope(frames, angle_col)
    return {
        "manifest_version": MANIFEST_VERSION,
        "angle_col": angle_col,
        "rest_ref": rest,
        "rom_ref": rom,
        "subject_id": str(subject_id),
        "session_id": None if session_id is None else str(session_id),
        "source": source,
        "source_blocks": [str(b) for b in source_blocks],
        "source_files": [_hashes(f) for f in source_files],
        "method": "segment.calibrate",
        "tilt_slope": None if np.isnan(slope) else slope,
        "side": side,
        "notes": notes,
    }


def save_manifest(m, path):
    with open(path, "w") as f:
        json.dump(m, f, indent=2)


def load_manifest(path):
    with open(path) as f:
        m = json.load(f)
    need = ["manifest_version", "angle_col", "rest_ref", "rom_ref", "subject_id",
            "session_id", "source", "source_blocks"]
    missing = [k for k in need if k not in m]
    if missing:
        raise ValueError(f"{path}: calibration manifest misses {missing}")
    if m["manifest_version"] != MANIFEST_VERSION:
        raise ValueError(f"{path}: manifest_version {m['manifest_version']}, expected {MANIFEST_VERSION}")
    return m


def _check_side(calib_sides, frames):
    """Raise if a recorded calibration arm is not the frames' arm."""
    if "side" not in frames.columns:
        return
    sides = sorted(frames["side"].dropna().astype(str).unique())
    for side in calib_sides:
        if not pd.isna(side) and sides != [side]:
            raise ValueError(f"calibration is for the {side} arm, frames are {sides}")


def _check_held_out(blocks, frames):
    """Raise if a calibration block is one of the blocks being evaluated."""
    overlap = sorted(set(map(str, blocks)) & set(frames["block_id"].astype(str)))
    if overlap:
        raise ValueError(f"calibration source blocks {overlap} are also being evaluated; "
                         "calibrate on separate clips")


def check_manifest(m, frames, angle_col, source):
    """(rest_ref, rom_ref, warnings) if the manifest fits these frames and angle and its
    calibration recordings, in the folder source, match their hashes (verify_sources);
    raises otherwise."""
    if m["angle_col"] not in ANGLE_COLS:
        raise ValueError(f"manifest angle_col {m['angle_col']!r} is not one of {ANGLE_COLS}")
    if m["angle_col"] != angle_col:
        raise ValueError(f"calibration was made on {m['angle_col']}, not {angle_col}")
    rest, rom = float(m["rest_ref"]), float(m["rom_ref"])
    if not (np.isfinite(rest) and np.isfinite(rom) and rom > 0):
        raise ValueError(f"manifest values not usable: rest_ref {rest}, rom_ref {rom}")
    subjects = sorted(frames["subject_id"].astype(str).unique())
    if subjects != [m["subject_id"]]:
        raise ValueError(f"calibration is for subject {m['subject_id']}, frames hold {subjects}")
    _check_side([m.get("side")], frames)
    _check_held_out(m["source_blocks"], frames)
    # The recordings themselves: hashes, then their own arm and block_id, which the
    # manifest may not record (no side) or may name differently (clip_id).
    blocks = verify_sources(m, source)
    _check_side([s for b in blocks for s in b["side"].unique()], frames)
    _check_held_out([b["block_id"].iloc[0] for b in blocks], frames)
    warnings = []
    sessions = sorted(frames["session_id"].astype(str).unique())
    if m["session_id"] is None:
        warnings.append(f"calibration session not recorded ({m.get('notes') or 'no session ID'}); "
                        f"frames are {sessions}")
    elif sessions != [m["session_id"]]:
        warnings.append(f"calibration session {m['session_id']} differs from frames' {sessions}")
    return rest, rom, warnings


def main():
    p = argparse.ArgumentParser(description="Calibration manifest from V4 practice sidecars")
    p.add_argument("jsonl", nargs="+", help="practice sidecars, e.g. complete_07.jsonl")
    p.add_argument("--subject", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--session")
    g.add_argument("--no-session", action="store_true", help="the source has no session ID")
    p.add_argument("--note", default="", help="free text kept in the manifest (e.g. file provenance)")
    p.add_argument("--angle", default="theta_v_deg")
    p.add_argument("--side", choices=("left", "right"),
                   help="the calibrated arm, only for old sidecars whose rows record none")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    blocks = [os.path.splitext(os.path.basename(f))[0] for f in a.jsonl]
    m = make_manifest(practice_frames(a.jsonl, a.angle), a.angle, a.subject,
                      None if a.no_session else a.session,
                      source="V4 practice sidecars, joined back to back", source_blocks=blocks,
                      source_files=a.jsonl, notes=a.note, side=a.side)
    save_manifest(m, a.out)
    print(f"rest_ref {m['rest_ref']:.3f} deg, rom_ref {m['rom_ref']:.3f} deg on {a.angle} "
          f"from {blocks} -> {a.out}")


if __name__ == "__main__":
    main()
