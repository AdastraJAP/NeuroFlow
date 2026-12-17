"""Synthetic-only A7 reference and alignment regressions."""
import csv
import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import a7_accuracy as pilot
from a7_accuracy import (ANNOTATION_FIELDS, analyze, prepare, projected_angle,
                         select_frames)


class A7PilotTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def fixture(self, trial_id="hold1", side="left", angles=None, category="diagnostic"):
        angles = [45.0] * 9 if angles is None else angles
        clip = f"{trial_id}_clip"
        folder = self.root / "source" / trial_id
        folder.mkdir(parents=True)
        video_path = folder / f"{clip}.avi"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 90))
        self.assertTrue(writer.isOpened())
        for index in range(len(angles)):
            # Distinctive raw, unmirrored left/right colors reveal a preview flip.
            frame = np.zeros((90, 160, 3), np.uint8)
            frame[:, :80] = (20 + index, 0, 0)
            frame[:, 80:] = (0, 0, 150 + index)
            writer.write(frame)
        writer.release()
        meta_path = folder / f"{clip}.json"
        meta_path.write_text(json.dumps({"clip": clip, "category": category, "arm": side,
            "position": "seated", "angle_definition": "shoulder_to_elbow_vs_downward_image_vertical",
            "timestamp_source": "monotonic capture clock", "recording_schema_version": 3,
            "capture_frames": len(angles), "resolution": [160, 90],
            "termination_elapsed_ms": (len(angles) - 1) * 100}), encoding="utf-8")
        stamps_path = folder / f"{clip}.timestamps.csv"
        with stamps_path.open("w", newline="", encoding="utf-8") as out:
            writer_csv = csv.writer(out)
            writer_csv.writerow(("frame", "timestamp_ms"))
            writer_csv.writerows((i, 100*i) for i in range(len(angles)))
        pose_path = folder / f"{clip}.live_pose.jsonl"
        with pose_path.open("w", encoding="utf-8") as out:
            for index, angle in enumerate(angles):
                out.write(json.dumps({"frame": index, "timestamp_ms": index * 100,
                    "arm": side, "usable": int(angle is not None),
                    "arm_elevation_deg": angle, "landmarks": None}) + "\n")
        return {"trial_id": trial_id, "recording_id": clip, "recording_role": "diagnostic",
                "side": side, "target_deg": 45.0, "hold_start_ms": 100,
                "hold_end_ms": min(700, (len(angles) - 1) * 100),
                "video": video_path.relative_to(self.root).as_posix(),
                "metadata": meta_path.relative_to(self.root).as_posix(),
                "timestamps": stamps_path.relative_to(self.root).as_posix(),
                "live_pose": pose_path.relative_to(self.root).as_posix(),
                "camera": {"camera_id": "synthetic_camera", "setup_id": "synthetic_setup",
                           "height_m": 1.2, "distance_m": 2.0, "resolution": [160, 90],
                           "image_source": "original_avi", "extracted_frames_mirrored": False}}

    def manifest(self, *trials):
        path = self.root / "study.json"
        path.write_text(json.dumps({"study_version": 1, "study_id": "synthetic_study",
            "participant_id": "synthetic_person", "session_id": None,
            "reference_definition": "shoulder_to_elbow_vs_downward_image_vertical",
            "trials": list(trials)}), encoding="utf-8")
        return path

    def annotations(self, prepared, reader, offsets=None, missing=None):
        offsets = offsets or {}
        missing = missing or set()
        path = self.root / f"{reader}.csv"
        with path.open("w", newline="", encoding="utf-8") as out:
            writer = csv.DictWriter(out, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader()
            for row in prepared:
                key = row["trial_id"], row["frame_idx"]
                base = {"trial_id": row["trial_id"], "frame_idx": row["frame_idx"],
                        "timestamp_ms": row["timestamp_ms"], "side": row["side"],
                        "image": row["image"], "reader_id": reader}
                if key in missing:
                    base.update(quality_flag="unannotatable", exclusion_reason="marker occluded")
                else:
                    # Shoulder at (40,20); elbow horizontal to the left/right.
                    shift = offsets.get(key, 0)
                    base.update(shoulder_x_px=40, shoulder_y_px=20,
                                elbow_x_px=20 if row["side"] == "left" else 60,
                                elbow_y_px=20 + shift, quality_flag="ok")
                writer.writerow(base)
        return path

    def change_selection(self, change):
        path = self.root / "prepared" / "selection.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        change(data["frames"])
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_reference_geometry_and_non_square_pixels(self):
        self.assertAlmostEqual(projected_angle(40, 20, 40, 50), 0)
        self.assertAlmostEqual(projected_angle(40, 50, 40, 20), 180)
        self.assertAlmostEqual(projected_angle(40, 20, 60, 20), 90)
        self.assertAlmostEqual(projected_angle(40, 20, 20, 20), 90)
        self.assertAlmostEqual(projected_angle(40, 20, 60, 40), 45)
        self.assertAlmostEqual(projected_angle(40, 20, 20, 40), 45)
        # Pixel displacement, not normalized x/y, defines this image angle.
        self.assertAlmostEqual(projected_angle(20, 10, 40, 30), 45)
        for coords in ((0, 0, 0, 0), (0, 0, math.nan, 5), (0, 0, 1, 0)):
            with self.assertRaises(ValueError):
                projected_angle(*coords)

    def test_selection_is_time_based_and_does_not_drop_invalid_frames(self):
        pose = [{"frame": i, "timestamp_ms": t, "usable": 0 if i == 3 else 1}
                for i, t in enumerate((0, 90, 170, 280, 400, 530, 660, 790))]
        selected = select_frames(pose, 90, 660)
        self.assertEqual(selected, [3, 4, 5])
        pose[4]["usable"] = 0
        self.assertEqual(select_frames(pose, 90, 660), selected)
        with self.assertRaises(ValueError):
            select_frames(pose, 800, 900)

    def test_raw_frames_blinded_template_and_sources_unchanged(self):
        trial = self.fixture()
        manifest = self.manifest(trial)
        sources = [self.root / trial[name] for name in ("video", "metadata", "timestamps", "live_pose")]
        before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
        selected = prepare(manifest, self.root / "prepared")
        self.assertEqual(len(selected), 3)
        self.assertEqual(before, [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources])
        image = cv2.imread(str(self.root / "prepared" / "frames" / selected[0]["image"]))
        self.assertGreater(int(image[30, 120, 2]), int(image[30, 40, 2]))
        template = (self.root / "prepared" / "annotation_template.csv").read_text()
        self.assertNotIn("neuroflow_theta", template)
        self.assertNotIn("45.0", template)
        self.assertIn("reader_id", template)
        with self.assertRaises(FileExistsError):
            prepare(manifest, self.root / "prepared")

    def test_failed_image_write_cleans_staging_without_publishing(self):
        trial = self.fixture()
        manifest = self.manifest(trial)
        output = self.root / "prepared"
        real_write = cv2.imwrite
        writes = 0

        def interrupted_write(path, image):
            nonlocal writes
            writes += 1
            return False if writes == 2 else real_write(path, image)

        with patch.object(pilot.cv2, "imwrite", side_effect=interrupted_write):
            with self.assertRaisesRegex(OSError, "cannot write"):
                prepare(manifest, output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".prepared.staging-*")), [])
        self.assertEqual(len(prepare(manifest, output)), 3)

    def test_failed_publish_preserves_existing_package_and_cleans_staging(self):
        trial = self.fixture()
        manifest = self.manifest(trial)
        output = self.root / "prepared"
        with patch.object(pilot.os, "rename", side_effect=OSError("simulated publish failure")):
            with self.assertRaisesRegex(OSError, "simulated publish failure"):
                prepare(manifest, output)
        self.assertFalse(output.exists())
        self.assertEqual(list(self.root.glob(".prepared.staging-*")), [])
        prepare(manifest, output)
        before = {p.relative_to(output): hashlib.sha256(p.read_bytes()).hexdigest()
                  for p in output.rglob("*") if p.is_file()}
        with self.assertRaises(FileExistsError):
            prepare(manifest, output)
        self.assertEqual(before, {p.relative_to(output): hashlib.sha256(p.read_bytes()).hexdigest()
                                  for p in output.rglob("*") if p.is_file()})

    def test_trial_id_cannot_escape_staged_frame_directory(self):
        trial = self.fixture()
        trial["trial_id"] = "../outside"
        manifest = self.manifest(trial)
        with self.assertRaisesRegex(ValueError, "safe for an extracted image filename"):
            prepare(manifest, self.root / "prepared")
        self.assertFalse((self.root / "prepared").exists())

    def test_two_trials_missing_measurements_and_reader_disagreement(self):
        left = self.fixture("left_hold", "left", [45, 45, 45, 45, None, 45, 45, 45, 45])
        right = self.fixture("right_hold", "right", [90] * 9)
        prepared = prepare(self.manifest(left, right), self.root / "prepared")
        self.assertEqual(len(prepared), 6)
        self.assertTrue(any(not row["tracking_valid"] for row in prepared))
        first = self.annotations(prepared, "reader_a")
        offsets = {(row["trial_id"], row["frame_idx"]): 4 for row in prepared}
        second = self.annotations(prepared, "reader_b", offsets=offsets,
                                  missing={("right_hold", prepared[-1]["frame_idx"])})
        report = analyze(self.root / "prepared" / "selection.json", [first, second])
        self.assertEqual(report["summary"]["trials"], 2)
        self.assertEqual(report["summary"]["selected_frames"], 6)
        self.assertEqual(report["summary"]["tracking_missing_frames"], 1)
        self.assertAlmostEqual(report["summary"]["tracking_failure_rate"], 1/6)
        self.assertEqual(report["summary"]["reader_paired_frames"], 5)
        self.assertEqual(report["summary"]["reader_missing_frames"], {"reader_a": 0, "reader_b": 1})
        self.assertGreater(report["summary"]["reader_mean_abs_disagreement_deg"], 0)
        self.assertEqual(sum(row["reader_abs_disagreement_deg"] is not None
                             for row in report["frames"]), 5)
        self.assertEqual(len(report["trials"]), 2)
        self.assertEqual(report["trials"][0]["paired_frames"], 2)
        self.assertEqual(report["trials"][1]["paired_frames"], 3)
        self.assertTrue(report["summary"]["reference_reliability_complete"])

    def test_zero_valid_observations_are_reported_not_zero_imputed(self):
        trial = self.fixture(angles=[None] * 9)
        prepared = prepare(self.manifest(trial), self.root / "prepared")
        report = analyze(self.root / "prepared" / "selection.json",
                         [self.annotations(prepared, "reader_a")])
        self.assertEqual(report["summary"]["tracking_failure_rate"], 1)
        self.assertEqual(report["summary"]["analyzable_trials"], 0)
        self.assertIsNone(report["summary"]["mae_deg"])
        self.assertIsNone(report["trials"][0]["signed_error_deg"])
        self.assertFalse(report["summary"]["reference_reliability_complete"])

    def test_reliability_requires_a_usable_reader_pair(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        first = self.annotations(prepared, "reader_a")
        second = self.annotations(prepared, "reader_b")
        selection = self.root / "prepared" / "selection.json"
        complete = analyze(selection, [first, second])["summary"]
        self.assertTrue(complete["reference_reliability_complete"])
        self.assertEqual(complete["reader_paired_frames"], 3)
        self.assertEqual(complete["reader_mean_abs_disagreement_deg"], 0.0)
        self.assertEqual(complete["reader_max_abs_disagreement_deg"], 0.0)
        second = self.annotations(prepared, "reader_b",
                                  missing={(row["trial_id"], row["frame_idx"]) for row in prepared})
        unavailable = analyze(selection, [first, second])["summary"]
        self.assertFalse(unavailable["reference_reliability_complete"])
        self.assertEqual(unavailable["reader_paired_frames"], 0)
        self.assertIsNone(unavailable["reader_mean_abs_disagreement_deg"])

    def test_reliability_requires_overlapping_usable_frames(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        keys = [(row["trial_id"], row["frame_idx"]) for row in prepared]
        first = self.annotations(prepared, "reader_a", missing=set(keys[1:]))
        second = self.annotations(prepared, "reader_b", missing={keys[0]})
        report = analyze(self.root / "prepared" / "selection.json", [first, second])
        self.assertEqual(report["summary"]["reader_paired_frames"], 0)
        self.assertFalse(report["summary"]["reference_reliability_complete"])

    def test_case_variant_reader_ids_are_not_independent(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        first = self.annotations(prepared, "Reader_A")
        second = self.annotations(prepared, "reader_a")
        with self.assertRaisesRegex(ValueError, "duplicate reader_id after case normalization"):
            analyze(self.root / "prepared" / "selection.json", [first, second])

    def test_whitespace_variant_reader_ids_are_not_independent(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        first = self.annotations(prepared, "reader_a")
        second = self.annotations(prepared, " reader_a ")
        with self.assertRaisesRegex(ValueError, "duplicate reader_id after case normalization"):
            analyze(self.root / "prepared" / "selection.json", [first, second])

    def test_three_distinct_readers_are_rejected(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        paths = [self.annotations(prepared, reader) for reader in
                 ("reader_a", "reader_b", "reader_c")]
        with self.assertRaisesRegex(ValueError, "maximum of two blinded readers"):
            analyze(self.root / "prepared" / "selection.json", paths)

    def test_alignment_and_provenance_fail_before_output(self):
        trial = self.fixture()
        path = self.manifest(trial)
        stamp = self.root / trial["timestamps"]
        original = stamp.read_text()
        for changed in (original.replace("4,400", "4,401"), original.replace("4,400", "3,400")):
            stamp.write_text(changed)
            with self.assertRaisesRegex(ValueError, "mismatch"):
                prepare(path, self.root / "prepared")
            self.assertFalse((self.root / "prepared").exists())
        stamp.write_text(original)
        trial["camera"]["extracted_frames_mirrored"] = True
        path = self.manifest(trial)
        with self.assertRaisesRegex(ValueError, "raw unmirrored"):
            prepare(path, self.root / "prepared")
        trial["camera"]["extracted_frames_mirrored"] = False
        meta = self.root / trial["metadata"]
        doc = json.loads(meta.read_text())
        doc["category"] = "test"
        meta.write_text(json.dumps(doc))
        with self.assertRaisesRegex(ValueError, "provenance"):
            prepare(self.manifest(trial), self.root / "prepared")

    def test_invalid_annotations_and_frame_identity_rejected(self):
        trial = self.fixture()
        selected = prepare(self.manifest(trial), self.root / "prepared")
        path = self.annotations(selected, "reader_a")
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
        rows[0]["frame_idx"] = "999"
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader(); writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
            analyze(self.root / "prepared" / "selection.json", [path])
        rows[0]["frame_idx"] = str(selected[0]["frame_idx"])
        rows[0]["shoulder_x_px"] = "nan"
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader(); writer.writerows(rows)
        with self.assertRaises(ValueError):
            analyze(self.root / "prepared" / "selection.json", [path])

    def test_original_source_and_extracted_image_hashes_checked(self):
        trial = self.fixture()
        prepared = prepare(self.manifest(trial), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        selection = self.root / "prepared" / "selection.json"
        self.assertEqual(analyze(selection, [annotation])["summary"]["analyzable_trials"], 1)
        image = self.root / "prepared" / "frames" / prepared[0]["image"]
        image.write_bytes(image.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "extracted raw frame changed"):
            analyze(selection, [annotation])
        image.write_bytes(image.read_bytes()[:-7])
        source = self.root / trial["metadata"]
        source.write_text(source.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "original recording changed"):
            analyze(selection, [annotation])

    def test_selected_values_reconcile_with_original_pose(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        result = analyze(self.root / "prepared" / "selection.json", [annotation])
        self.assertEqual(result["summary"]["selected_frames"], 3)
        self.assertEqual(result["summary"]["mae_deg"], 45.0)
        self.assertFalse(result["summary"]["reference_reliability_complete"])

    def test_tampered_selected_angle_is_rejected(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        selection = self.change_selection(lambda rows: rows[0].update(neuroflow_theta_v_deg=90.0))
        with self.assertRaisesRegex(ValueError, "hold1 frame .*neuroflow_theta_v_deg differs"):
            analyze(selection, [annotation])

    def test_tampered_selected_validity_is_rejected(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        selection = self.change_selection(lambda rows: rows[0].update(tracking_valid=False))
        with self.assertRaisesRegex(ValueError, "hold1 frame .*tracking_valid differs"):
            analyze(selection, [annotation])

    def test_missing_selected_frame_is_rejected(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        selection = self.change_selection(lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "exactly three selected frames"):
            analyze(selection, [annotation])

    def test_empty_selection_is_rejected(self):
        prepare(self.manifest(self.fixture()), self.root / "prepared")
        selection = self.change_selection(lambda rows: rows.clear())
        with self.assertRaisesRegex(ValueError, "invalid selected frame identities"):
            analyze(selection, [])

    def test_wrong_selected_timestamp_is_rejected(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        selection = self.change_selection(lambda rows: rows[0].update(timestamp_ms=999))
        with self.assertRaisesRegex(ValueError, "hold1 frame .*timestamp_ms differs"):
            analyze(selection, [annotation])

    def test_duplicate_selected_frame_is_rejected(self):
        prepared = prepare(self.manifest(self.fixture()), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        selection = self.change_selection(lambda rows: rows.__setitem__(1, rows[0].copy()))
        with self.assertRaisesRegex(ValueError, "invalid selected frame identities"):
            analyze(selection, [annotation])

    def test_frame_index_cannot_cross_recording_identity(self):
        first = self.fixture("first")
        second = self.fixture("second")
        prepared = prepare(self.manifest(first, second), self.root / "prepared")
        annotation = self.annotations(prepared, "reader_a")
        def redirect(rows):
            rows[0]["source_paths"] = rows[3]["source_paths"]
            rows[0]["source_sha256"] = rows[3]["source_sha256"]
        selection = self.change_selection(redirect)
        with self.assertRaisesRegex(ValueError, "first frame .*source recording identity differs"):
            analyze(selection, [annotation])

    def test_external_source_root_and_missing_annotation_row(self):
        trial = self.fixture()
        # The private manifest may point at originals without copying them.
        manifest = self.manifest(trial)
        study = json.loads(manifest.read_text())
        study["source_root"] = str(self.root / "source" / trial["trial_id"])
        for key in ("video", "metadata", "timestamps", "live_pose"):
            study["trials"][0][key] = Path(trial[key]).name
        manifest.write_text(json.dumps(study))
        prepared = prepare(manifest, self.root / "prepared")
        self.assertEqual(len(prepared), 3)
        path = self.annotations(prepared, "reader_a")
        with path.open(newline="") as source:
            rows = list(csv.DictReader(source))
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader(); writer.writerows(rows[:-1])
        with self.assertRaisesRegex(ValueError, "every selected frame"):
            analyze(self.root / "prepared" / "selection.json", [path])


if __name__ == "__main__":
    unittest.main()
