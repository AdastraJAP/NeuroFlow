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
    src = _sidecars(tmp_path, calib, blocks=["slow"])       # tmp_path is the source folder
    return make_manifest(calib, "theta_v_deg", sub, frames["session_id"].iloc[0],
                         source="mock slow block", source_blocks=["slow"], source_files=src)


def test_values_are_exactly_calibrate(manifest):
    calib = pd.read_parquet(os.path.join(FX, "mock_frames_slow.parquet"))
    assert (manifest["rest_ref"], manifest["rom_ref"]) == calibrate(calib, angle_col="theta_v_deg")
    assert len(manifest["source_files"][0]["sha256"]) == 64


def test_round_trip_and_check(manifest, frames, tmp_path):
    path = tmp_path / "m.json"
    save_manifest(manifest, path)
    rest, rom, warnings = check_manifest(load_manifest(path), frames, "theta_v_deg", tmp_path)
    assert (rest, rom) == (manifest["rest_ref"], manifest["rom_ref"]) and warnings == []


def test_other_angle_is_rejected(manifest, frames, tmp_path):
    with pytest.raises(ValueError, match="made on theta_v_deg, not theta_ht_deg"):
        check_manifest(manifest, frames, "theta_ht_deg", tmp_path)


def test_other_subject_is_rejected(manifest, frames, tmp_path):
    with pytest.raises(ValueError, match="calibration is for subject"):
        check_manifest({**manifest, "subject_id": "P999"}, frames, "theta_v_deg", tmp_path)


def test_calibrating_on_an_evaluated_block_is_rejected(manifest, frames, tmp_path):
    with pytest.raises(ValueError, match="also being evaluated"):
        check_manifest({**manifest, "source_blocks": ["normal"]}, frames, "theta_v_deg", tmp_path)


@pytest.mark.parametrize("rest, rom", [(np.nan, 80.0), (10.0, np.inf), (10.0, 0.0), (10.0, -5.0)])
def test_unusable_values_are_rejected(manifest, frames, tmp_path, rest, rom):
    with pytest.raises(ValueError, match="not usable"):
        check_manifest({**manifest, "rest_ref": rest, "rom_ref": rom}, frames, "theta_v_deg", tmp_path)


def test_other_session_only_warns(manifest, frames, tmp_path):
    _, _, warnings = check_manifest({**manifest, "session_id": "s9"}, frames, "theta_v_deg", tmp_path)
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
        rows = [{"frame": k, "timestamp_ms": 40 * k, "arm_elevation_deg": 10.0 + k,
                 "usable": int(k != 1)} for k in range(3)]
        p.write_bytes("\n".join(json.dumps(r) for r in rows).encode())   # LF on every OS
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
    _, _, warnings = check_manifest(back, frames, "theta_v_deg", tmp_path)
    assert len(warnings) == 1 and "not recorded" in warnings[0] and "no session ID" in warnings[0]


# ---- calibration reps: recorded role kept, is_calib True (reps schema v2, #14 / PR #18) ----

def _sidecars(tmp_path, frames, blocks=("complete_07", "complete_08"), arm=None):
    """Write mock normal frames as V4 practice sidecars, one per block. Written as
    explicit LF bytes (as B's copies are), so the hashes are the same on every OS
    (PR #20 review: write_text gives CRLF on Windows). arm: the rows' recorded arm
    (A5); None = an older sidecar without it."""
    paths = []
    for b in blocks:
        p = tmp_path / f"{b}.jsonl"
        rows = [{"frame": int(i), "timestamp_ms": t, "arm_elevation_deg": th,
                 "shoulder_tilt_deg": 1.0, "usable": int(np.isfinite(th)), **({"arm": arm} if arm else {})}
                for i, t, th in zip(frames["frame_idx"], frames["t_capture_ms"],
                                    frames["theta_v_deg"])]
        p.write_bytes("\n".join(json.dumps(r) for r in rows).encode())
        paths.append(p)
    return paths


def _calib_manifest(paths, session=None, side=None):
    from neuroflow.segmentation.calib_manifest import practice_frames
    blocks = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return make_manifest(practice_frames(paths), "theta_v_deg", "P001", session,
                         source="practice sidecars", source_blocks=blocks, source_files=paths,
                         side=side)


def test_calib_reps_carry_role_and_manifest_references(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths, side="right")
    reps, blocks = calib_reps(m, tmp_path)
    assert len(blocks) == 2 and len(reps) > 0
    assert (reps["block_role"] == "practice").all() and reps["is_calib"].all()
    assert (reps["angle_col"] == "theta_v_deg").all()
    assert reps["session_id"].isna().all() and (reps["side"] == "right").all()
    assert set(reps["block_id"]) == {"complete_07", "complete_08"}
    assert reps["rep_id"].is_unique and reps["rep_id"].str.startswith("P001_NA_").all()
    assert reps["duration_s"].notna().any()
    assert reps["max_shoulder_tilt_deg"].notna().any()     # sidecars carry the tilt
    assert reps["max_shoulder_tilt_excess_deg"].notna().any()   # manifest has a tilt_slope


def test_calib_reps_refuse_a_changed_sidecar(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    with open(paths[0], "ab") as f:
        f.write(("\n" + json.dumps({"frame": 10**6, "timestamp_ms": 1e9,
                                    "arm_elevation_deg": 10.0, "usable": 1})).encode())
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
    m = _calib_manifest(paths, side="right")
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


def test_manifest_side_refuses_the_other_arm(manifest, frames, tmp_path):
    assert manifest["side"] == "right"                        # from the frames' own side
    check_manifest(dict(manifest, side="right"), frames, "theta_v_deg", tmp_path)
    with pytest.raises(ValueError, match="right arm, frames are \\['left'\\]"):
        check_manifest(dict(manifest, side="right"), frames.assign(side="left"), "theta_v_deg", tmp_path)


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


def test_manifest_reps_use_the_manifest_angle_and_references(manifest, frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import manifest_reps
    from neuroflow.segmentation.features import rep_features
    from neuroflow.segmentation.segment import segment_reps
    v2 = frames.assign(angle_col="theta_v_deg")
    reps, warnings = manifest_reps(manifest, v2, tmp_path)
    rest, rom = manifest["rest_ref"], manifest["rom_ref"]
    want = rep_features(v2, segment_reps(v2, rom, rest), rest, rom,
                        tilt_slope=manifest["tilt_slope"])
    pd.testing.assert_frame_equal(reps, want)
    assert warnings == []
    with pytest.raises(ValueError, match="measured theta_ht_deg, not theta_v_deg"):
        manifest_reps(manifest, frames.assign(angle_col="theta_ht_deg"), tmp_path)
    with pytest.raises(ValueError, match="also being evaluated"):
        manifest_reps(dict(manifest, source_blocks=["normal"]), v2, tmp_path)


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


# ---- PR #20 review (Adastra): provenance regressions ----

def _sidecar(path, rows):
    path.write_bytes("\n".join(json.dumps(r) for r in rows).encode())
    return path


def test_calibration_sources_need_a_recorded_hash(frames, tmp_path):
    """1. A source without a recorded hash is refused, in both paths."""
    from neuroflow.segmentation.calib_manifest import calib_reps, export_calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    out = _export(tmp_path, frames, paths)
    for bad in (dict(m, source_files=[]), {k: v for k, v in m.items() if k != "source_files"},
                dict(m, source_files=m["source_files"][1:])):          # one block unhashed
        with pytest.raises(ValueError, match="no sha256|no hash"):
            calib_reps(bad, tmp_path)
        with pytest.raises(ValueError, match="no hash"):
            export_calib_reps(bad, out)


def test_sidecar_copy_must_match_its_raw_hash(frames, tmp_path):
    """1. B's own copy: raw bytes only. A CRLF copy of an LF-hashed sidecar is refused
    here (it would be accepted only as the recorder's original, via the export)."""
    from neuroflow.segmentation.calib_manifest import calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    paths[0].write_bytes(paths[0].read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="sha256 differs"):
        calib_reps(m, tmp_path)


def test_export_needs_a_recorded_source_hash(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import export_calib_reps
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths)
    out = _export(tmp_path, frames, paths)
    exp = json.loads((out / "manifest.json").read_text())
    del exp["clips"][0]["sources"]["live_pose.jsonl"]["sha256"]
    (out / "manifest.json").write_text(json.dumps(exp))
    with pytest.raises(ValueError, match="export manifest records no sha256"):
        export_calib_reps(m, out)


def test_sidecar_angle_is_never_relabelled(tmp_path):
    """2. V4's arm_elevation_deg is theta_v_deg; another tag or definition raises."""
    from neuroflow.segmentation.calib_manifest import calib_reps, read_sidecar
    p = _sidecar(tmp_path / "a.jsonl", [{"frame": 0, "timestamp_ms": 0, "arm_elevation_deg": 20.0,
                                         "usable": 1}])
    assert read_sidecar(p)["theta_v_deg"].tolist() == [20.0]
    with pytest.raises(ValueError, match="can't be read as 'theta_ht_deg'"):
        read_sidecar(p, "theta_ht_deg")
    with pytest.raises(ValueError, match="can't be read as 'theta_ht_deg'"):
        practice_frames([p], "theta_ht_deg")
    other = _sidecar(tmp_path / "b.jsonl", [{"frame": 0, "timestamp_ms": 0, "arm_elevation_deg": 20.0,
                                             "usable": 1, "angle_definition": "arm_vs_trunk"}])
    with pytest.raises(ValueError, match="angle_definition"):
        read_sidecar(other)
    m = {"angle_col": "theta_ht_deg", "rest_ref": 10.0, "rom_ref": 80.0, "subject_id": "P001",
         "session_id": None, "source_blocks": ["a"],
         "source_files": [{"name": "a.jsonl", "sha256": __import__("hashlib").sha256(
             p.read_bytes()).hexdigest()}]}
    with pytest.raises(ValueError, match="can't be read as 'theta_ht_deg'"):
        calib_reps(m, tmp_path)


def test_sidecar_frame_numbers_are_kept_and_checked(tmp_path):
    """5. The sidecar's own frame numbers (10, 12) are kept, never renumbered to 0, 1."""
    from neuroflow.segmentation.calib_manifest import read_sidecar
    row = lambda f, t: {"frame": f, "timestamp_ms": t, "arm_elevation_deg": 20.0, "usable": 1}  # noqa: E731
    p = _sidecar(tmp_path / "a.jsonl", [row(10, 0), row(12, 66)])
    assert read_sidecar(p)["frame_idx"].tolist() == [10, 12]
    for rows, why in (([row(10, 0), row(10, 33)], "strictly increasing"),
                      ([row(12, 0), row(10, 33)], "strictly increasing"),
                      ([row(10, 0), {k: v for k, v in row(11, 33).items() if k != "frame"}], "integer"),
                      ([row(10, 0), row(11.0, 33)], "integer")):
        with pytest.raises(ValueError, match=why):
            read_sidecar(_sidecar(tmp_path / "bad.jsonl", rows))


def test_calib_blocks_carry_the_sidecar_frame_numbers(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_blocks
    paths = _sidecars(tmp_path, frames)
    blocks = calib_blocks(_calib_manifest(paths, side="right"), tmp_path)
    assert all(b["frame_idx"].tolist() == frames["frame_idx"].tolist() for b in blocks)


# ---- PR #20 re-review (Adastra): the references are only used once their sources are verified ----

def _bad_hash(m):
    return dict(m, source_files=[dict(f, sha256="0" * 64, sha256_lf="1" * 64, sha256_crlf="2" * 64)
                                 for f in m["source_files"]])


@pytest.fixture(params=["sidecars", "export"])
def verified(request, frames, tmp_path):
    """(manifest, frames to evaluate, source folder) for both kinds of source."""
    paths = _sidecars(tmp_path, frames)
    source = tmp_path if request.param == "sidecars" else _export(tmp_path, frames, paths)
    return (_calib_manifest(paths, side="right"),
            frames.assign(subject_id="P001", angle_col="theta_v_deg"), source)


def _both(m, frames, source):
    """check_manifest and manifest_reps must refuse alike."""
    from neuroflow.segmentation.calib_manifest import manifest_reps
    return (lambda: check_manifest(m, frames, "theta_v_deg", source),
            lambda: manifest_reps(m, frames, source))


def test_valid_sources_are_accepted(verified):
    from neuroflow.segmentation.calib_manifest import manifest_reps
    m, frames, source = verified
    rest, rom, _ = check_manifest(m, frames, "theta_v_deg", source)
    assert (rest, rom) == (m["rest_ref"], m["rom_ref"])
    assert len(manifest_reps(m, frames, source)[0]) > 0


def test_missing_or_empty_source_hashes_are_refused(verified):
    m, frames, source = verified
    for bad in (dict(m, source_files=[]), {k: v for k, v in m.items() if k != "source_files"},
                dict(m, source_files=m["source_files"][1:]),               # one block unhashed
                dict(m, source_files=[{"name": f["name"], "sha256": ""} for f in m["source_files"]])):
        for call in _both(bad, frames, source):
            with pytest.raises(ValueError, match="no sha256|no hash"):
                call()
    for call in _both(dict(m, source_blocks=[]), frames, source):
        with pytest.raises(ValueError, match="names no source blocks"):
            call()


def test_mismatched_source_hashes_are_refused(verified):
    """Nonempty hash strings are not enough: they must match the recordings."""
    m, frames, source = verified
    for call in _both(_bad_hash(m), frames, source):
        with pytest.raises(ValueError, match="sha256 differs"):
            call()


def test_absent_sources_are_refused(verified, tmp_path):
    m, frames, _ = verified
    for call in _both(m, frames, None):
        with pytest.raises(ValueError, match="sources are needed"):
            call()
    (tmp_path / "empty").mkdir()
    for call in _both(m, frames, tmp_path / "empty"):
        with pytest.raises(FileNotFoundError):
            call()


def test_changed_sidecar_is_refused_before_the_references_are_used(manifest, frames, tmp_path):
    src = tmp_path / "slow.jsonl"
    src.write_bytes(src.read_bytes() + b"\n")
    for call in _both(manifest, frames.assign(angle_col="theta_v_deg"), tmp_path):
        with pytest.raises(ValueError, match="sha256 differs"):
            call()


def test_source_clip_is_held_out_under_its_export_block_id(frames, tmp_path):
    """The manifest may name a clip_id; evaluating the same clip by its block_id is refused."""
    paths = _sidecars(tmp_path, frames, blocks=["complete_07"])
    m, out = _calib_manifest(paths), _export(tmp_path, frames, paths)
    for name in ("frames.parquet", "frame_provenance.parquet"):
        pd.read_parquet(out / name).assign(block_id="b7").to_parquet(out / name, index=False)
    exp = json.loads((out / "manifest.json").read_text())
    exp["clips"][0]["block_id"] = "b7"
    (out / "manifest.json").write_text(json.dumps(exp))
    for call in _both(m, frames.assign(subject_id="P001", block_id="b7", angle_col="theta_v_deg"), out):
        with pytest.raises(ValueError, match="\\['b7'\\] are also being evaluated"):
            call()


def test_s3_study_needs_and_checks_the_calibration_sources(manifest, frames, tmp_path, monkeypatch):
    from neuroflow.segmentation import s3_study
    fr, good, empty = tmp_path / "f.parquet", tmp_path / "good.json", tmp_path / "empty.json"
    frames.to_parquet(fr)
    save_manifest(manifest, good)
    save_manifest(dict(manifest, source_files=[]), empty)

    def run(calib, *more):
        monkeypatch.setattr("sys.argv", ["s3_study", "--labels", str(tmp_path), "--frames", str(fr),
                                         "--calib", str(calib), "--angle", "theta_v_deg", *more])
        s3_study.main()
    with pytest.raises(SystemExit):
        run(good)                                                   # no --calib-source
    with pytest.raises(ValueError, match="no sha256"):
        run(empty, "--calib-source", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="labels"):          # sources pass; no labels here
        run(good, "--calib-source", str(tmp_path))


# ---- the recorded arm (A5, PR #7): left sidecars never calibrate the right arm ----

def test_sidecar_arm_becomes_the_side(frames, tmp_path):
    from neuroflow.segmentation.calib_manifest import calib_reps, read_sidecar
    paths = _sidecars(tmp_path, frames, arm="left")
    assert (read_sidecar(paths[0])["side"] == "left").all()
    m = _calib_manifest(paths)
    assert m["side"] == "left"
    for man in (m, dict(m, side=None)):              # also if the manifest lacks it
        reps, _ = calib_reps(man, tmp_path)
        assert (reps["side"] == "left").all()


def test_sidecar_with_an_unclear_arm_is_refused(tmp_path):
    from neuroflow.segmentation.calib_manifest import read_sidecar
    row = lambda f, **arm: {"frame": f, "timestamp_ms": 33 * f, "arm_elevation_deg": 20.0,  # noqa: E731
                            "usable": 1, **arm}
    for rows, why in (([row(0, arm="left"), row(1, arm="right")], "not the same"),
                      ([row(0, arm="left"), row(1)], "not the same"),
                      ([row(0, arm="both"), row(1, arm="both")], "must be left or right"),
                      ([], "no frames")):
        with pytest.raises(ValueError, match=why):
            read_sidecar(_sidecar(tmp_path / "bad.jsonl", rows))


def test_clips_of_different_arms_are_not_calibrated_together(frames, tmp_path):
    left = _sidecars(tmp_path, frames, blocks=["l"], arm="left")
    right = _sidecars(tmp_path, frames, blocks=["r"], arm="right")
    old = _sidecars(tmp_path, frames, blocks=["o"])
    for other in (right, old):
        with pytest.raises(ValueError, match="not the same"):
            practice_frames(left + other)


def test_make_manifest_side_must_agree_with_the_recordings(frames, tmp_path):
    f = practice_frames(_sidecars(tmp_path, frames, arm="left"))
    with pytest.raises(ValueError, match="of the left arm, not right"):
        make_manifest(f, "theta_v_deg", "P001", None, "x", ["a"], side="right")
    old = practice_frames(_sidecars(tmp_path, frames))       # no arm recorded: side is needed
    assert make_manifest(old, "theta_v_deg", "P001", None, "x", ["a"])["side"] is None
    assert make_manifest(old, "theta_v_deg", "P001", None, "x", ["a"], side="right")["side"] == "right"


@pytest.mark.parametrize("kind", ["sidecars", "export"])
@pytest.mark.parametrize("side", [None, "right"])
def test_left_recordings_are_refused_for_right_frames(frames, tmp_path, kind, side):
    """Whatever the manifest says (no side, or the wrong one), the recordings decide."""
    paths = _sidecars(tmp_path, frames, arm="left")
    m = dict(_calib_manifest(paths), side=side)
    source = tmp_path if kind == "sidecars" else _export(tmp_path, frames, paths, side="left")
    right = frames.assign(subject_id="P001", side="right", angle_col="theta_v_deg")
    for call in _both(m, right, source):
        with pytest.raises(ValueError, match="left arm|side differs"):
            call()
    if side is None:                                          # the left arm itself is fine
        for call in _both(m, right.assign(side="left"), source):
            call()


@pytest.mark.parametrize("side", [None, "", "Right", "r"])
def test_sidecar_without_an_arm_needs_a_valid_manifest_side(frames, tmp_path, side):
    """PR #20 review: an unidentified arm is refused for both arms, never accepted for either."""
    from neuroflow.segmentation.calib_manifest import calib_reps
    m = dict(_calib_manifest(_sidecars(tmp_path, frames)), side=side)
    with pytest.raises(ValueError, match="must say left or right"):
        calib_reps(m, tmp_path)
    for arm in ("left", "right"):
        f = frames.assign(subject_id="P001", side=arm, angle_col="theta_v_deg")
        for call in _both(m, f, tmp_path):
            with pytest.raises(ValueError, match="must say left or right|calibration is for"):
                call()


@pytest.mark.parametrize("side, other", [("right", "left"), ("left", "right")])
def test_sidecar_without_an_arm_takes_the_manifest_side(frames, tmp_path, side, other):
    """The G1 case: old sidecars, the arm stated in the manifest. Only that arm is accepted."""
    m = _calib_manifest(_sidecars(tmp_path, frames), side=side)
    f = frames.assign(subject_id="P001", angle_col="theta_v_deg")
    for call in _both(m, f.assign(side=side), tmp_path):
        call()
    for call in _both(m, f.assign(side=other), tmp_path):
        with pytest.raises(ValueError, match=f"calibration is for the {side} arm"):
            call()


@pytest.mark.parametrize("side", [None, "right"])
def test_export_without_a_side_is_refused(frames, tmp_path, side):
    """The same rule for a frames v2 export, whatever the manifest says."""
    paths = _sidecars(tmp_path, frames)
    m = _calib_manifest(paths, side=side)
    out = _export(tmp_path, frames, paths, side=None)
    for arm in ("left", "right"):
        f = frames.assign(subject_id="P001", side=arm, angle_col="theta_v_deg")
        for call in _both(m, f, out):
            with pytest.raises(ValueError, match="must be left or right|calibration is for"):
                call()
