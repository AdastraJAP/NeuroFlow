"""Study-only A7 projected shoulder-angle pilot; never reruns MediaPipe.

``prepare`` validates original diagnostic captures and creates blinded raw-frame
images plus annotation templates. ``analyze`` compares human coordinates with
the saved live measurement. Keep all generated material under ignored data/.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import tempfile
from pathlib import Path

import cv2


ANGLE_DEFINITION = "shoulder_to_elbow_vs_downward_image_vertical"
ANNOTATION_FIELDS = ("trial_id", "frame_idx", "timestamp_ms", "side", "image",
                     "reader_id", "shoulder_x_px", "shoulder_y_px", "elbow_x_px",
                     "elbow_y_px", "quality_flag", "exclusion_reason")
FRACTIONS = (0.25, 0.50, 0.75)
REPOSITORY_ROOT = Path(__file__).resolve().parent.parent


def _private_output(path):
    """Inside this checkout, generated research files belong only under data/."""
    resolved = Path(path).resolve()
    if (resolved.is_relative_to(REPOSITORY_ROOT)
            and not resolved.is_relative_to(REPOSITORY_ROOT / "data")):
        raise ValueError("research output inside repository must be under ignored data/")


def _integer(value, name):
    if type(value) is int and value >= 0:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ValueError(f"{name} must be a nonnegative integer")


def _finite(value, name, *, positive=False):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    if positive and value <= 0:
        raise ValueError(f"{name} must be positive")
    return float(value)


def _relative_file(root, value, name):
    if not isinstance(value, str) or not value or "\\" in value:
        raise ValueError(f"{name} must be a relative POSIX path")
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{name} must remain inside the study root")
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"{name} missing or outside study root: {value}")
    return path


def _sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def projected_angle(shoulder_x, shoulder_y, elbow_x, elbow_y):
    """Independent human pixel coordinates; unsigned angle versus image down."""
    x1 = _finite(shoulder_x, "shoulder_x_px")
    y1 = _finite(shoulder_y, "shoulder_y_px")
    x2 = _finite(elbow_x, "elbow_x_px")
    y2 = _finite(elbow_y, "elbow_y_px")
    dx, dy = x2 - x1, y2 - y1
    if math.hypot(dx, dy) < 2:
        raise ValueError("reference shoulder-to-elbow vector is shorter than 2 px")
    return math.degrees(math.atan2(abs(dx), dy))


def _capture(trial, root):
    """Validate metadata, CSV, pose rows and fully decoded raw AVI together."""
    paths = {key: _relative_file(root, trial[key], key) for key in
             ("video", "metadata", "timestamps", "live_pose")}
    meta = json.loads(paths["metadata"].read_text(encoding="utf-8"))
    if (meta.get("clip") != trial["recording_id"] or meta.get("category") != "diagnostic"
            or meta.get("arm") != trial["side"] or meta.get("position") != "seated"
            or meta.get("angle_definition") != ANGLE_DEFINITION
            or meta.get("timestamp_source") != "monotonic capture clock"
            or meta.get("recording_schema_version") != 3):
        raise ValueError(f"{trial['trial_id']}: unsupported recording provenance")
    with paths["timestamps"].open(newline="", encoding="utf-8") as source:
        stamp_rows = list(csv.DictReader(source))
    with paths["live_pose"].open(encoding="utf-8") as source:
        pose_rows = [json.loads(line) for line in source if line.strip()]
    expected = _integer(meta.get("capture_frames"), "capture_frames")
    if not expected or len(stamp_rows) != expected or len(pose_rows) != expected:
        raise ValueError(f"{trial['trial_id']}: pose/timestamp/metadata count mismatch")
    last_time = -1
    for index, (stamp, pose) in enumerate(zip(stamp_rows, pose_rows)):
        time = _integer(pose.get("timestamp_ms"), "pose timestamp")
        angle = pose.get("arm_elevation_deg")
        if (pose.get("frame") != index or pose.get("arm") != trial["side"]
                or _integer(stamp.get("frame"), "CSV frame") != index
                or _integer(stamp.get("timestamp_ms"), "CSV timestamp") != time
                or time <= last_time or pose.get("usable") not in (0, 1)
                or type(pose.get("usable")) is not int
                or bool(pose["usable"]) != (angle is not None)
                or (angle is not None and (type(angle) not in (int, float)
                                           or not math.isfinite(angle)))):
            raise ValueError(f"{trial['trial_id']}: frame, clock, arm or validity mismatch at {index}")
        last_time = time
    if pose_rows[-1]["timestamp_ms"] != meta.get("termination_elapsed_ms"):
        raise ValueError(f"{trial['trial_id']}: termination timestamp mismatch")
    indices = select_frames(pose_rows, trial["hold_start_ms"], trial["hold_end_ms"])
    capture = cv2.VideoCapture(str(paths["video"]))
    if not capture.isOpened():
        raise ValueError(f"{trial['trial_id']}: cannot decode raw AVI")
    frames = {}
    count, dimensions = 0, None
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            current = frame.shape[:2]
            if dimensions is None:
                dimensions = current
            if current != dimensions:
                raise ValueError(f"{trial['trial_id']}: video resolution changes within clip")
            if count in indices:
                frames[count] = frame
            count += 1
    finally:
        capture.release()
    if count != expected or len(frames) != len(indices):
        raise ValueError(f"{trial['trial_id']}: decoded video frame count mismatch")
    height, width = dimensions
    if (meta.get("resolution") != [width, height]
            or trial["camera"]["resolution"] != [width, height]):
        raise ValueError(f"{trial['trial_id']}: video resolution mismatch")
    return paths, pose_rows, frames, indices, width, height


def select_frames(pose_rows, start_ms, end_ms):
    """Nearest timestamp to 25/50/75% of a declared hold; no validity filtering."""
    start = _integer(start_ms, "hold_start_ms")
    end = _integer(end_ms, "hold_end_ms")
    if start >= end or start < pose_rows[0]["timestamp_ms"] or end > pose_rows[-1]["timestamp_ms"]:
        raise ValueError("hold interval must be ordered and inside captured time")
    eligible = [row for row in pose_rows if start <= row["timestamp_ms"] <= end]
    if len(eligible) < len(FRACTIONS):
        raise ValueError("hold interval has fewer than three captured frames")
    chosen = []
    for fraction in FRACTIONS:
        target = start + fraction * (end - start)
        candidate = min((row for row in eligible if row["frame"] not in chosen),
                        key=lambda row: (abs(row["timestamp_ms"] - target), row["frame"]))
        chosen.append(candidate["frame"])
    return sorted(chosen)


def _manifest(path):
    _private_output(path)
    study = json.loads(path.read_text(encoding="utf-8"))
    source_root = study.get("source_root")
    if source_root is not None and (not isinstance(source_root, str) or not source_root.strip()):
        raise ValueError("source_root must be a nonempty local path when provided")
    root = Path(source_root).resolve() if source_root is not None else path.parent.resolve()
    if study.get("study_version") != 1 or study.get("reference_definition") != ANGLE_DEFINITION:
        raise ValueError("unsupported A7 study/reference definition")
    for name in ("study_id", "participant_id"):
        if not isinstance(study.get(name), str) or not study[name].strip():
            raise ValueError(f"{name} is required")
    if study.get("session_id") is not None and not isinstance(study["session_id"], str):
        raise ValueError("session_id must be a string or null")
    trials = study.get("trials")
    if not isinstance(trials, list) or not trials:
        raise ValueError("at least one declared trial is required")
    ids = set()
    for trial in trials:
        if not isinstance(trial, dict) or not isinstance(trial.get("trial_id"), str) or not trial["trial_id"]:
            raise ValueError("trial_id is required")
        if not re.fullmatch(r"[A-Za-z0-9_-]+", trial["trial_id"]):
            raise ValueError("trial_id must be safe for an extracted image filename")
        if trial["trial_id"] in ids:
            raise ValueError("duplicate trial_id")
        ids.add(trial["trial_id"])
        if trial.get("side") not in ("left", "right") or trial.get("recording_role") != "diagnostic":
            raise ValueError(f"{trial['trial_id']}: expected unilateral diagnostic side and role")
        if not isinstance(trial.get("recording_id"), str) or not trial["recording_id"]:
            raise ValueError("recording_id is required")
        _finite(trial.get("target_deg"), "target_deg")
        if not 0 <= trial["target_deg"] <= 180:
            raise ValueError("target_deg outside supported angle range")
        camera = trial.get("camera")
        if (not isinstance(camera, dict) or camera.get("image_source") != "original_avi"
                or camera.get("extracted_frames_mirrored") is not False
                or not isinstance(camera.get("camera_id"), str) or not camera["camera_id"]
                or not isinstance(camera.get("setup_id"), str) or not camera["setup_id"]
                or not isinstance(camera.get("resolution"), list) or len(camera["resolution"]) != 2):
            raise ValueError(f"{trial['trial_id']}: camera must describe raw unmirrored frames")
        for dimension in camera["resolution"]:
            _integer(dimension, "camera resolution")
            if dimension == 0:
                raise ValueError("camera resolution must be positive")
        _finite(camera.get("height_m"), "camera height_m", positive=True)
        _finite(camera.get("distance_m"), "camera distance_m", positive=True)
        for key in ("video", "metadata", "timestamps", "live_pose"):
            _relative_file(root, trial.get(key), key)
    return study, root


def _verify_prepared_package(stage, selected):
    """Check the exact blinded package before it becomes the requested output."""
    expected_images = {row["image"] for row in selected}
    if len(expected_images) != len(selected):
        raise ValueError("duplicate extracted image filenames")
    expected_files = {"selection.json", "annotation_template.csv"} | {
        f"frames/{name}" for name in expected_images}
    actual_files = {path.relative_to(stage).as_posix() for path in stage.rglob("*") if path.is_file()}
    if actual_files != expected_files:
        raise ValueError("prepared package has missing or unexpected files")
    selection = json.loads((stage / "selection.json").read_text(encoding="utf-8"))
    if selection["frames"] != selected:
        raise ValueError("prepared selection differs from selected frames")
    with (stage / "annotation_template.csv").open(newline="", encoding="utf-8") as stream:
        template = csv.DictReader(stream)
        if template.fieldnames != list(ANNOTATION_FIELDS):
            raise ValueError("prepared annotation template has wrong columns")
        rows = list(template)
    if len(rows) != len(selected):
        raise ValueError("prepared annotation template has wrong frame count")
    for row, chosen in zip(rows, selected):
        identity = (chosen["trial_id"], str(chosen["frame_idx"]),
                    str(chosen["timestamp_ms"]), chosen["side"], chosen["image"])
        if (tuple(row[field] for field in ANNOTATION_FIELDS[:5]) != identity
                or any(row[field] for field in ANNOTATION_FIELDS[5:])):
            raise ValueError("prepared annotation template is not blinded or aligned")
        image = stage / "frames" / chosen["image"]
        if _sha256(image) != chosen["image_sha256"]:
            raise ValueError("prepared image hash mismatch")


def prepare(manifest_path, output):
    """Stage and verify a new private package, then publish it by directory rename."""
    manifest_path, output = Path(manifest_path), Path(output)
    _private_output(output)
    study, root = _manifest(manifest_path)
    if output.exists():
        raise FileExistsError(output)
    selected, images = [], []
    for trial in study["trials"]:
        paths, poses, frames, indices, width, height = _capture(trial, root)
        hashes = {key: _sha256(path) for key, path in paths.items()}
        for index in indices:
            pose = poses[index]
            image = f"{trial['trial_id']}_frame_{index:06d}.png"
            images.append((image, frames[index]))
            selected.append(dict(trial_id=trial["trial_id"], recording_id=trial["recording_id"],
                                 participant_id=study["participant_id"], session_id=study.get("session_id"),
                                 side=trial["side"], target_deg=trial["target_deg"],
                                 camera=trial["camera"],
                                 frame_idx=index, timestamp_ms=pose["timestamp_ms"], image=image,
                                 width=width, height=height, tracking_valid=bool(pose["usable"]),
                                 neuroflow_theta_v_deg=pose["arm_elevation_deg"],
                                 source_paths={key: path.relative_to(root).as_posix() for key, path in paths.items()},
                                 source_sha256=hashes))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}.staging-", dir=output.parent) as temp:
        stage = Path(temp)
        (stage / "frames").mkdir()
        for name, frame in images:
            if not cv2.imwrite(str(stage / "frames" / name), frame):
                raise OSError(f"cannot write {name}")
        for row in selected:
            row["image_sha256"] = _sha256(stage / "frames" / row["image"])
        (stage / "selection.json").write_text(json.dumps({"study_id": study["study_id"],
            "reference_definition": ANGLE_DEFINITION, "source_root": str(root),
            "source_manifest_sha256": _sha256(manifest_path),
            "frames": selected}, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (stage / "annotation_template.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader()
            for row in selected:
                writer.writerow({"trial_id": row["trial_id"], "frame_idx": row["frame_idx"],
                                 "timestamp_ms": row["timestamp_ms"], "side": row["side"],
                                 "image": row["image"]})
        _verify_prepared_package(stage, selected)
        if output.exists():
            raise FileExistsError(output)
        os.rename(stage, output)
    return selected


def _annotations(path, selected):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(ANNOTATION_FIELDS):
            raise ValueError("annotation columns do not match the blinded template")
        rows = list(reader)
    expected = {(row["trial_id"], row["frame_idx"]): row for row in selected}
    seen, reader_ids, angles = set(), set(), {}
    for row in rows:
        key = (row["trial_id"], _integer(row["frame_idx"], "annotation frame_idx"))
        if key not in expected or key in seen:
            raise ValueError("annotation has unknown or duplicate frame identity")
        seen.add(key)
        source = expected[key]
        if (row["timestamp_ms"] != str(source["timestamp_ms"])
                or row["side"] != source["side"] or row["image"] != source["image"]):
            raise ValueError("annotation does not match selected raw frame")
        reader_id = row["reader_id"].strip()
        if not reader_id:
            raise ValueError("reader_id is required")
        reader_ids.add(reader_id)
        coords = [row[field].strip() for field in ANNOTATION_FIELDS[6:10]]
        if row["quality_flag"] == "unannotatable":
            if any(coords) or not row["exclusion_reason"].strip():
                raise ValueError("unannotatable frame needs a reason and no coordinates")
            angles[key] = None
        elif row["quality_flag"] == "ok":
            if row["exclusion_reason"].strip():
                raise ValueError("valid annotation cannot have an exclusion reason")
            try:
                values = [float(value) for value in coords]
            except ValueError as exc:
                raise ValueError("valid annotation needs four pixel coordinates") from exc
            if any(not 0 <= value < (source["width"] if i % 2 == 0 else source["height"])
                   for i, value in enumerate(values)):
                raise ValueError("reference coordinate outside raw image")
            angles[key] = projected_angle(*values)
        else:
            raise ValueError("quality_flag must be ok or unannotatable")
    if seen != set(expected) or len(reader_ids) != 1:
        raise ValueError("each reader must annotate every selected frame exactly once")
    return reader_ids.pop(), angles


def _verify_selected_pose(selected, root):
    """Bind each selected value to its original, hash-checked capture row."""
    counts, trial_sources, captures = {}, {}, {}
    required = {"video", "metadata", "timestamps", "live_pose"}
    for row in selected:
        trial = row["trial_id"]
        frame = _integer(row["frame_idx"], f"{trial} frame_idx")
        counts[trial] = counts.get(trial, 0) + 1
        if counts[trial] > len(FRACTIONS):
            raise ValueError(f"{trial}: expected exactly three selected frames")
        if set(row["source_paths"]) != required:
            raise ValueError(f"{trial} frame {frame}: incomplete source recording identity")
        source_paths = tuple(_relative_file(root, row["source_paths"][key], key)
                             for key in ("video", "metadata", "timestamps", "live_pose"))
        identity = (row["recording_id"], row["side"], source_paths)
        if trial in trial_sources and trial_sources[trial] != identity:
            raise ValueError(f"{trial} frame {frame}: source recording identity differs within trial")
        trial_sources[trial] = identity
        if source_paths not in captures:
            metadata = json.loads(source_paths[1].read_text(encoding="utf-8"))
            with source_paths[2].open(newline="", encoding="utf-8") as source:
                stamps = list(csv.DictReader(source))
            with source_paths[3].open(encoding="utf-8") as source:
                poses = [json.loads(line) for line in source if line.strip()]
            if (metadata.get("recording_schema_version") != 3
                    or metadata.get("category") != "diagnostic"
                    or metadata.get("angle_definition") != ANGLE_DEFINITION
                    or metadata.get("timestamp_source") != "monotonic capture clock"
                    or len(poses) != metadata.get("capture_frames")
                    or len(stamps) != len(poses)):
                raise ValueError(f"{trial} frame {frame}: original recording provenance differs")
            by_frame = {}
            for pose, stamp in zip(poses, stamps):
                source_frame = _integer(pose.get("frame"), "pose frame")
                source_time = _integer(pose.get("timestamp_ms"), "pose timestamp")
                if (source_frame in by_frame
                        or _integer(stamp.get("frame"), "CSV frame") != source_frame
                        or _integer(stamp.get("timestamp_ms"), "CSV timestamp") != source_time):
                    raise ValueError(f"{trial} frame {source_frame}: original pose/timestamp identity differs")
                by_frame[source_frame] = pose
            captures[source_paths] = metadata, by_frame
        metadata, by_frame = captures[source_paths]
        if (metadata.get("clip") != row["recording_id"]
                or metadata.get("arm") != row["side"]
                or metadata.get("resolution") != [row["width"], row["height"]]):
            raise ValueError(f"{trial} frame {frame}: source recording identity differs")
        pose = by_frame.get(frame)
        if pose is None:
            raise ValueError(f"{trial} frame {frame}: selected frame missing from original pose")
        if pose.get("arm") != row["side"]:
            raise ValueError(f"{trial} frame {frame}: anatomical side differs from original pose")
        if row["timestamp_ms"] != pose.get("timestamp_ms"):
            raise ValueError(f"{trial} frame {frame}: timestamp_ms differs from original pose")
        usable = pose.get("usable")
        angle = pose.get("arm_elevation_deg")
        if (type(usable) is not int or usable not in (0, 1)
                or bool(usable) != (angle is not None)
                or (angle is not None and (type(angle) not in (int, float)
                                           or not math.isfinite(angle)))):
            raise ValueError(f"{trial} frame {frame}: original pose validity is invalid")
        if type(row.get("tracking_valid")) is not bool or row["tracking_valid"] != bool(usable):
            raise ValueError(f"{trial} frame {frame}: tracking_valid differs from original pose")
        model = row.get("neuroflow_theta_v_deg")
        if (model is not None and (type(model) not in (int, float) or not math.isfinite(model))
                or model != angle):
            raise ValueError(f"{trial} frame {frame}: neuroflow_theta_v_deg differs from original pose")
    if any(count != len(FRACTIONS) for count in counts.values()):
        raise ValueError("each trial must have exactly three selected frames")


def analyze(selection_path, annotation_paths):
    """Trial-weighted metrics; missing readings remain in denominators."""
    data = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    if data.get("reference_definition") != ANGLE_DEFINITION:
        raise ValueError("selection has incompatible angle definition")
    selected = data["frames"]
    if not selected or len({(r["trial_id"], r["frame_idx"]) for r in selected}) != len(selected):
        raise ValueError("invalid selected frame identities")
    root = Path(data["source_root"])
    checked = {}
    for row in selected:
        image = Path(selection_path).parent / "frames" / row["image"]
        if not image.is_file() or _sha256(image) != row["image_sha256"]:
            raise ValueError("extracted raw frame changed since preparation")
        for key, relative in row["source_paths"].items():
            source = _relative_file(root, relative, key)
            if source not in checked:
                checked[source] = _sha256(source)
            if checked[source] != row["source_sha256"][key]:
                raise ValueError("original recording changed since preparation")
    _verify_selected_pose(selected, root)
    readers = {}
    normalized_reader_ids = set()
    for path in annotation_paths:
        reader, angles = _annotations(path, selected)
        normalized = reader.casefold()
        if normalized in normalized_reader_ids:
            raise ValueError(f"duplicate reader_id after case normalization: {reader}")
        normalized_reader_ids.add(normalized)
        readers[reader] = angles
    if not readers:
        raise ValueError("at least one annotation file is required")
    if len(readers) > 2:
        raise ValueError("pilot supports a maximum of two blinded readers")
    by_trial, frame_report, disagreement = {}, [], []
    reader_missing = {reader: 0 for reader in readers}
    for row in selected:
        key = row["trial_id"], row["frame_idx"]
        references = []
        for reader, angles in readers.items():
            if angles[key] is None:
                reader_missing[reader] += 1
            else:
                references.append(angles[key])
        reference = statistics.median(references) if references else None
        model = row["neuroflow_theta_v_deg"]
        valid = row["tracking_valid"]
        if valid != (model is not None) or (model is not None and not math.isfinite(model)):
            raise ValueError("selection has inconsistent saved tracking validity")
        error = model - reference if valid and reference is not None else None
        reader_difference = abs(references[0] - references[1]) if len(references) == 2 else None
        if reader_difference is not None:
            disagreement.append(reader_difference)
        item = {"trial_id": row["trial_id"], "frame_idx": row["frame_idx"],
                "timestamp_ms": row["timestamp_ms"], "side": row["side"],
                "reference_theta_v_deg": reference, "neuroflow_theta_v_deg": model,
                "tracking_valid": valid, "signed_error_deg": error,
                "reference_readers": len(references),
                "reader_abs_disagreement_deg": reader_difference}
        frame_report.append(item)
        by_trial.setdefault(row["trial_id"], []).append(item)
    trials = []
    for trial_id, rows in by_trial.items():
        errors = [row["signed_error_deg"] for row in rows if row["signed_error_deg"] is not None]
        trials.append({"trial_id": trial_id, "side": rows[0]["side"],
                       "selected_frames": len(rows),
                       "tracking_missing_frames": sum(not row["tracking_valid"] for row in rows),
                       "reference_missing_frames": sum(row["reference_theta_v_deg"] is None for row in rows),
                       "paired_frames": len(errors),
                       "signed_error_deg": statistics.median(errors) if errors else None,
                       "mae_deg": statistics.mean(map(abs, errors)) if errors else None,
                       "rmse_deg": math.sqrt(statistics.mean(e * e for e in errors)) if errors else None})
    trial_errors = [trial["signed_error_deg"] for trial in trials if trial["signed_error_deg"] is not None]
    summary = {"study_id": data.get("study_id"), "reader_ids": sorted(readers),
               "reference_reliability_complete": len(readers) >= 2 and bool(disagreement),
               "reader_missing_frames": reader_missing,
               "selected_frames": len(selected), "trials": len(trials),
               "analyzable_trials": len(trial_errors),
               "tracking_missing_frames": sum(not row["tracking_valid"] for row in frame_report),
               "tracking_failure_rate": sum(not row["tracking_valid"] for row in frame_report) / len(selected),
               "reference_missing_frames": sum(row["reference_theta_v_deg"] is None for row in frame_report),
               "bias_deg": statistics.mean(trial_errors) if trial_errors else None,
               "mae_deg": statistics.mean(map(abs, trial_errors)) if trial_errors else None,
               "rmse_deg": math.sqrt(statistics.mean(e * e for e in trial_errors)) if trial_errors else None,
               "reader_paired_frames": len(disagreement),
               "reader_mean_abs_disagreement_deg": statistics.mean(disagreement) if disagreement else None,
               "reader_max_abs_disagreement_deg": max(disagreement) if disagreement else None}
    return {"summary": summary, "trials": trials, "frames": frame_report}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("prepare")
    make.add_argument("--manifest", type=Path, required=True)
    make.add_argument("--output", type=Path, required=True)
    score = commands.add_parser("analyze")
    score.add_argument("--selection", type=Path, required=True)
    score.add_argument("--annotations", nargs="+", type=Path, required=True)
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        rows = prepare(args.manifest, args.output)
        print(f"Prepared {len(rows)} raw frames in {args.output}")
    else:
        _private_output(args.output)
        if args.output.exists():
            raise FileExistsError(args.output)
        result = analyze(args.selection, args.annotations)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
