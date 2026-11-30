"""Calibration manifest: references carry their angle, subject and source (PR #3 re-review)."""
import json
import os

import numpy as np
import pandas as pd
import pytest

from neuroflow.segmentation.calib_manifest import (
    check_manifest, load_manifest, make_manifest, practice_frames, save_manifest)
from neuroflow.segmentation.segment import calibrate

FX = os.path.join(os.path.dirname(__file__), "..", "fixtures")


@pytest.fixture(scope="module")
def frames():
    return pd.read_parquet(os.path.join(FX, "mock_frames_normal.parquet"))


@pytest.fixture()
def manifest(frames, tmp_path):
    sub = frames["subject_id"].iloc[0]
    calib = pd.read_parquet(os.path.join(FX, "mock_frames_slow.parquet"))   # a separate block
    src = tmp_path / "calib.parquet"
    calib.to_parquet(src)
    return make_manifest(calib, "theta_v_deg", sub, frames["session_id"].iloc[0],
                         source="mock slow block", source_blocks=["slow"], source_files=[src])


def test_values_are_exactly_calibrate(manifest):
    calib = pd.read_parquet(os.path.join(FX, "mock_frames_slow.parquet"))
    assert (manifest["rest_ref"], manifest["rom_ref"]) == calibrate(calib, angle_col="theta_v_deg")
    assert len(manifest["source_files"][0]["sha256"]) == 64


def test_round_trip_and_check(manifest, frames, tmp_path):
    path = tmp_path / "m.json"
    save_manifest(manifest, path)
    rest, rom, warnings = check_manifest(load_manifest(path), frames, "theta_v_deg")
    assert (rest, rom) == (manifest["rest_ref"], manifest["rom_ref"]) and warnings == []


def test_other_angle_is_rejected(manifest, frames):
    with pytest.raises(ValueError, match="made on theta_v_deg, not theta_ht_deg"):
        check_manifest(manifest, frames, "theta_ht_deg")


def test_other_subject_is_rejected(manifest, frames):
    with pytest.raises(ValueError, match="calibration is for subject"):
        check_manifest({**manifest, "subject_id": "P999"}, frames, "theta_v_deg")


def test_calibrating_on_an_evaluated_block_is_rejected(manifest, frames):
    with pytest.raises(ValueError, match="also being evaluated"):
        check_manifest({**manifest, "source_blocks": ["normal"]}, frames, "theta_v_deg")


@pytest.mark.parametrize("rest, rom", [(np.nan, 80.0), (10.0, np.inf), (10.0, 0.0), (10.0, -5.0)])
def test_unusable_values_are_rejected(manifest, frames, rest, rom):
    with pytest.raises(ValueError, match="not usable"):
        check_manifest({**manifest, "rest_ref": rest, "rom_ref": rom}, frames, "theta_v_deg")


def test_other_session_only_warns(manifest, frames):
    _, _, warnings = check_manifest({**manifest, "session_id": "s9"}, frames, "theta_v_deg")
    assert len(warnings) == 1 and "session" in warnings[0]


def test_incomplete_manifest_is_rejected(manifest, tmp_path):
    path = tmp_path / "m.json"
    json.dump({k: v for k, v in manifest.items() if k != "angle_col"}, open(path, "w"))
    with pytest.raises(ValueError, match="misses"):
        load_manifest(path)


def test_practice_sidecars_are_joined_with_gaps(tmp_path):
    paths = []
    for i in range(2):
        p = tmp_path / f"complete_0{i}.jsonl"
        rows = [{"timestamp_ms": 40 * k, "arm_elevation_deg": 10.0 + k, "usable": int(k != 1)}
                for k in range(3)]
        p.write_text("\n".join(json.dumps(r) for r in rows))
        paths.append(p)
    f = practice_frames(paths)
    assert list(f["t_capture_ms"]) == [0, 40, 80, 1080, 1120, 1160]
    assert np.isnan(f["theta_v_deg"].iloc[1]) and f["theta_v_deg"].iloc[2] == 12.0


def test_unrecorded_session_is_null_and_warns(manifest, frames, tmp_path):
    m = {**manifest, "session_id": None, "notes": "practice metadata has no session ID"}
    path = tmp_path / "m.json"
    save_manifest(m, path)
    back = load_manifest(path)
    assert back["session_id"] is None
    _, _, warnings = check_manifest(back, frames, "theta_v_deg")
    assert len(warnings) == 1 and "not recorded" in warnings[0] and "no session ID" in warnings[0]


# ---- calibration reps: recorded role kept, is_calib True (reps schema v2, #14 / PR #18) ----

def _sidecars(tmp_path, frames, blocks=("complete_07", "complete_08")):
    """Write mock normal frames as V4 practice sidecars, one per block."""
    paths = []
    for b in blocks:
        p = tmp_path / f"{b}.jsonl"
        rows = [{"timestamp_ms": t, "arm_elevation_deg": th, "shoulder_tilt_deg": 1.0,
                 "usable": int(np.isfinite(th))}
                for t, th in zip(frames["t_capture_ms"], frames["theta_v_deg"])]
        p.write_text("\n".join(json.dumps(r) for r in rows))
        paths.append(p)
    return paths


def _calib_manifest(paths, session=None):
    from neuroflow.segmentation.calib_manifest import practice_frames
    blocks = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return make_manifest(practice_frames(paths), "theta_v_deg", "P001", session,
                         source="practice sidecars", source_blocks=blocks, source_files=paths)


def test_calib_reps_carry_role_and_manifest_references(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    reps, blocks = calib_reps(m, tmp_path)
    assert len(blocks) == 2 and len(reps) > 0
    assert (reps["block_role"] == "practice").all() and reps["is_calib"].all()
    assert (reps["angle_col"] == "theta_v_deg").all()
    assert reps["session_id"].isna().all() and reps["side"].isna().all()
    assert set(reps["block_id"]) == {"complete_07", "complete_08"}
    assert reps["rep_id"].is_unique and reps["rep_id"].str.startswith("P001_NA_").all()
    assert reps["duration_s"].notna().any()
    assert reps["max_shoulder_tilt_deg"].notna().any()     # sidecars carry the tilt
    assert reps["max_shoulder_tilt_excess_deg"].notna().any()   # manifest has a tilt_slope


def test_calib_reps_refuse_a_changed_sidecar(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    with open(paths[0], "a") as f:
        f.write("\n" + json.dumps({"timestamp_ms": 1e9, "arm_elevation_deg": 10.0, "usable": 1}))
    with pytest.raises(ValueError, match="sha256"):
        calib_reps(m, tmp_path)


# ---- calibration reps from a frames v2 export (Adastra's export_v4_v2, PR #18) ----

def _export(tmp_path, frames, paths, role="practice", side="right", schema=2):
    """A minimal export_v4_v2 output folder: the practice sidecars' frames as v2
    frames (original role kept), provenance with the saved tilt, and manifest.json
    with each recording's live_pose sha256."""
    from neuroflow.segmentation.calib_manifest import _sha256
    out = tmp_path / "export"
    out.mkdir()
    blocks, prov, clips = [], [], []
    for p in paths:
        b = os.path.splitext(os.path.basename(p))[0]
        f = frames.assign(schema_version=schema, subject_id="P001", session_id=None, block_id=b,
                          side=side, block_role=role, angle_col="theta_v_deg",
                          theta_ht_deg=np.nan)
        blocks.append(f)
        prov.append(pd.DataFrame({"block_id": b, "frame_idx": f["frame_idx"],
                                  "t_capture_ms": f["t_capture_ms"], "source_usable": True,
                                  "source_status": "ok", "shoulder_tilt_deg": 1.0}))
        clips.append({"clip_id": b, "block_id": b, "side": side, "block_role": role,
                      "sources": {"live_pose.jsonl": {"path": f"{b}.live_pose.jsonl",
                                                      "sha256": _sha256(p)}}})
    pd.concat(blocks, ignore_index=True).astype({"session_id": "string"}).to_parquet(
        out / "frames.parquet", index=False)
    pd.concat(prov, ignore_index=True).to_parquet(out / "frame_provenance.parquet", index=False)
    (out / "manifest.json").write_text(json.dumps({
        "schema_version": schema, "frames_parquet": "frames.parquet",
        "provenance_parquet": "frame_provenance.parquet", "clips": clips}))
    return out


def test_export_calib_reps_match_sidecar_reps(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps, export_calib_reps, load_export
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    out = _export(tmp_path, frames, paths)
    reps, blocks = export_calib_reps(m, out)
    old, _ = calib_reps(m, tmp_path)
    assert (reps["block_role"] == "practice").all() and reps["is_calib"].all()
    assert (reps["side"] == "right").all() and reps["session_id"].isna().all()
    assert reps["rep_id"].tolist() == old["rep_id"].tolist()
    for col in ("t_start_ms", "t_end_ms", "max_shoulder_tilt_deg", "max_shoulder_tilt_excess_deg"):
        np.testing.assert_allclose(reps[col], old[col], equal_nan=True)
    stored, _ = load_export(out)                               # the export itself is untouched
    assert (stored["block_role"] == "practice").all()
    assert all((b["block_role"] == "practice").all() for b in blocks)


def test_export_calib_refuses_another_recording_or_role(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import export_calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    other = dict(m, source_files=[dict(f, sha256="0" * 64, sha256_lf="1" * 64, sha256_crlf="2" * 64)
                                  for f in m["source_files"]])
    out = _export(tmp_path, frames, paths)
    with pytest.raises(ValueError, match="sha256 differs"):
        export_calib_reps(other, out)
    with pytest.raises(ValueError, match="0 matching clips"):
        export_calib_reps(dict(m, source_blocks=["complete_99"]), out)
    with pytest.raises(ValueError, match="side differs"):
        export_calib_reps(dict(m, side="left"), out)
    with pytest.raises(ValueError, match="not subject"):
        export_calib_reps(dict(m, subject_id="P002"), out)
    with pytest.raises(ValueError, match="made on|measured"):
        export_calib_reps(dict(m, angle_col="theta_ht_deg"), out)


def test_export_calib_refuses_a_test_clip(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import export_calib_reps
    paths = _sidecars(tmp_path, frames)
    with pytest.raises(ValueError, match="recorded as \\['test'\\]"):
        export_calib_reps(_calib_manifest(paths), _export(tmp_path, frames, paths, role="test"))


def test_load_export_refuses_schema_1(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import load_export
    paths = _sidecars(tmp_path, frames)
    with pytest.raises(ValueError, match="schema_version 1"):
        load_export(_export(tmp_path, frames, paths, schema=1))


def test_manifest_side_refuses_the_other_arm(manifest, frames):
    assert make_manifest.__defaults__[-1] is None and manifest["side"] is None
    check_manifest(dict(manifest, side="right"), frames, "theta_v_deg")
    with pytest.raises(ValueError, match="right arm, frames are \\['left'\\]"):
        check_manifest(dict(manifest, side="right"), frames.assign(side="left"), "theta_v_deg")


def test_export_hash_accepts_line_ending_changes_only(frames, tmp_path):
    """PR #18 review: B's sidecars are LF copies of CRLF originals."""
    from neuroflow.segmentation.calib_manifest import export_calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    f0 = m["source_files"][0]
    assert f0["sha256"] == f0["sha256_lf"] != f0["sha256_crlf"]          # copies are LF
    crlf = tmp_path / "originals"
    crlf.mkdir()
    for p in paths:                                                       # the recorder's CRLF files
        (crlf / p.name).write_bytes(p.read_bytes().replace(b"\n", b"\r\n"))
    out = _export(tmp_path, frames, [crlf / p.name for p in paths])
    reps, _ = export_calib_reps(m, out)                                   # accepted
    assert reps["is_calib"].all()
    old = dict(m, source_files=[{"name": f["name"], "sha256": f["sha256"]}
                                for f in m["source_files"]])
    with pytest.raises(ValueError, match="sha256 differs"):              # raw hash only: refused
        export_calib_reps(old, out)
    edited = tmp_path / "edited"
    edited.mkdir()
    for p in paths:                                                       # one byte changed
        (edited / p.name).write_bytes(p.read_bytes().replace(b"1.0", b"1.5", 1))
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(ValueError, match="also with LF or CRLF"):
        export_calib_reps(m, _export(other, frames, [edited / p.name for p in paths]))


def test_manifest_reps_use_the_manifest_angle_and_references(manifest, frames):
    from neuroflow.segmentation.calib_manifest import manifest_reps
    from neuroflow.segmentation.features import rep_features
    from neuroflow.segmentation.segment import segment_reps
    v2 = frames.assign(angle_col="theta_v_deg")
    reps, warnings = manifest_reps(manifest, v2)
    rest, rom = manifest["rest_ref"], manifest["rom_ref"]
    want = rep_features(v2, segment_reps(v2, rom, rest), rest, rom,
                        tilt_slope=manifest["tilt_slope"])
    pd.testing.assert_frame_equal(reps, want)
    assert warnings == []
    with pytest.raises(ValueError, match="measured theta_ht_deg, not theta_v_deg"):
        manifest_reps(manifest, frames.assign(angle_col="theta_ht_deg"))
    with pytest.raises(ValueError, match="also being evaluated"):
        manifest_reps(dict(manifest, source_blocks=["normal"]), v2)


def test_calib_reps_take_the_manifest_side(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps
    m = dict(_calib_manifest(_sidecars(tmp_path, frames)), side="right")
    reps, _ = calib_reps(m, tmp_path)
    assert (reps["side"] == "right").all()


def test_calib_reps_keep_a_dedicated_calib_role(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps, export_calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    reps, _ = export_calib_reps(m, _export(tmp_path, frames, paths, role="calib"))
    assert (reps["block_role"] == "calib").all() and reps["is_calib"].all()
    with pytest.raises(ValueError, match="calib or practice, not 'test'"):
        calib_reps(m, tmp_path, block_role="test")
