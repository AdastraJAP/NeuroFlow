"""Synthetic-only tests for the human-click A7 CSV interface."""
import csv
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

import a7_annotate as gui
from a7_accuracy import ANNOTATION_FIELDS


class A7AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.images = self.root / "frames"
        self.images.mkdir()
        self.template = self.root / "annotation_template.csv"
        self.rows = [{"trial_id": "synthetic_trial", "frame_idx": str(i),
                      "timestamp_ms": str(i * 100), "side": "right",
                      "image": f"synthetic_{i}.png"} for i in range(3)]
        with self.template.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        for row in self.rows:
            image = np.zeros((90, 160, 3), np.uint8)
            image[:, :80] = (80, 10, 10)
            image[:, 80:] = (10, 10, 120)
            self.assertTrue(cv2.imwrite(str(self.images / row["image"]), image))
        self.pilot_patch = patch.object(gui, "PILOT_ROOT", self.root)
        self.pilot_patch.start()
        self.addCleanup(self.pilot_patch.stop)

    def package(self, manifest_name="selection_manifest.json"):
        root = self.root / "configurable_package"
        for directory in ("templates", "frames", "readers", "reader_provenance"):
            (root / directory).mkdir(parents=True)
        selected = []
        for row in self.rows:
            image = root / "frames" / row["image"]
            image.write_bytes((self.images / row["image"]).read_bytes())
            selected.append({"frame_idx": int(row["frame_idx"]),
                             "timestamp_ms": int(row["timestamp_ms"]),
                             "image": "frames/" + row["image"],
                             "image_sha256": hashlib.sha256(image.read_bytes()).hexdigest()})
        manifest = root / manifest_name
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"trials": [
            {"trial_id": "synthetic_trial", "side": "right", "selected_frames": selected}]}),
            encoding="utf-8")
        template = root / "templates" / "reader_a_template.csv"
        with template.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader()
            writer.writerows(self.rows)
        provenance = root / "reader_provenance" / "reader_a.json"
        provenance.write_text(json.dumps({"reader_id": "reader_a",
            "human_identity_verified": True, "prior_a7_overlays_or_results": False,
            "prior_model_predictions": False, "reader_status": "independent"}), encoding="utf-8")
        return root, template, provenance

    def test_scaled_coordinate_mapping_uses_original_pixels(self):
        self.assertEqual(gui.display_size(1280, 720, 640, 360), (640, 360))
        self.assertEqual(gui.to_original(100, 50, (1280, 720), (640, 360)), (200.5, 100.5))
        self.assertEqual(gui.to_original(100, 50, (1280, 720), (1280, 720)), (100.0, 50.0))
        self.assertEqual(gui.display_size(160, 90, 300, 300), (160, 90))
        for coords in ((-1, 10), (640, 10), (10, 360)):
            with self.assertRaises(ValueError):
                gui.to_original(*coords, (1280, 720), (640, 360))

    def test_click_order_undo_and_correction(self):
        clicks = gui.Clicks((160, 90), (80, 45))
        self.assertEqual(clicks.click(30, 10), (60.5, 20.5))
        with self.assertRaisesRegex(ValueError, "shoulder and elbow"):
            gui.completed_row(self.rows[0], "reader_a", clicks=clicks)
        self.assertEqual(clicks.click(10, 20), (20.5, 40.5))
        with self.assertRaisesRegex(ValueError, "two points"):
            clicks.click(5, 5)
        clicks.undo()
        self.assertEqual(clicks.click(12, 18), (24.5, 36.5))
        saved = gui.completed_row(self.rows[0], "reader_a", clicks=clicks)
        self.assertEqual((saved["shoulder_x_px"], saved["elbow_x_px"]), ("60.5", "24.5"))
        self.assertEqual(saved["quality_flag"], "ok")
        self.assertEqual(saved["exclusion_reason"], "")
        clicks.reset()
        self.assertEqual(clicks.points, [])

    def test_invalid_reference_coordinates_rejected(self):
        clicks = gui.Clicks((160, 90), (160, 90))
        clicks.points = [(20, 20), (160, 30)]
        with self.assertRaisesRegex(ValueError, "outside original image"):
            gui.completed_row(self.rows[0], "reader_a", clicks=clicks)
        clicks.points = [(20, 20), (float("nan"), 30)]
        with self.assertRaisesRegex(ValueError, "outside original image"):
            gui.completed_row(self.rows[0], "reader_a", clicks=clicks)
        clicks.points = [(20, 20), (20, 20)]
        with self.assertRaisesRegex(ValueError, "too close"):
            gui.completed_row(self.rows[0], "reader_a", clicks=clicks)

    def test_reader_files_are_separate_and_preserve_schema(self):
        a_path, b_path = self.root / "reader_a.csv", self.root / "reader_b.csv"
        a_rows = gui.load_rows(self.template, a_path, "reader_a")
        b_rows = gui.load_rows(self.template, b_path, "reader_b")
        clicks = gui.Clicks((160, 90), (160, 90))
        clicks.click(60, 20)
        clicks.click(20, 20)
        a_rows[0] = gui.completed_row(a_rows[0], "reader_a", clicks=clicks)
        gui.save_rows(a_path, a_rows)
        gui.save_rows(b_path, b_rows)
        with a_path.open(newline="") as source:
            reader = csv.DictReader(source)
            self.assertEqual(tuple(reader.fieldnames), ANNOTATION_FIELDS)
            self.assertEqual(list(reader)[0]["quality_flag"], "ok")
        self.assertEqual(gui.load_rows(self.template, b_path, "reader_b")[0]["quality_flag"], "")
        self.assertEqual(gui.load_rows(self.template, a_path, "reader_a")[0]["reader_id"], "reader_a")
        with self.assertRaisesRegex(ValueError, "filename must match"):
            gui.load_rows(self.template, a_path, "reader_b")
        self.assertNotIn("selection.json", self.template.read_text())

    def test_combined_template_resumes_after_preserved_completed_rows(self):
        old_rows = gui.load_rows(self.template, self.root / "reader_a.csv", "reader_a")
        clicks = gui.Clicks((160, 90), (160, 90))
        clicks.click(60, 20)
        clicks.click(20, 20)
        old_rows = [gui.completed_row(row, "reader_a", clicks=clicks) for row in old_rows]

        extended = self.rows + [
            {"trial_id": "new_trial", "frame_idx": str(i),
             "timestamp_ms": str(i * 100), "side": "right",
             "image": f"synthetic_{i}.png"} for i in range(3, 6)
        ]
        template = self.root / "combined_template.csv"
        with template.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
            writer.writeheader()
            writer.writerows(extended)
        for row in extended[3:]:
            self.assertTrue(cv2.imwrite(str(self.images / row["image"]),
                                         np.zeros((90, 160, 3), np.uint8)))

        output = self.root / "combined" / "reader_a.csv"
        output.parent.mkdir()
        combined = old_rows + gui.load_rows(template, output, "reader_a")[3:]
        gui.save_rows(output, combined)
        before = [dict(row) for row in old_rows]
        callbacks = []
        key_count = 0

        def wait_key(_delay):
            nonlocal key_count
            key_count += 1
            if key_count == 1:
                callbacks[-1](cv2.EVENT_LBUTTONDOWN, 60, 20, None, None)
                callbacks[-1](cv2.EVENT_LBUTTONDOWN, 20, 20, None, None)
                return ord("s")
            return ord("q")

        with (patch.object(gui.cv2, "namedWindow"),
              patch.object(gui.cv2, "setMouseCallback", side_effect=lambda _w, cb: callbacks.append(cb)),
              patch.object(gui.cv2, "imshow"),
              patch.object(gui.cv2, "waitKey", side_effect=wait_key),
              patch.object(gui.cv2, "getWindowProperty", return_value=1),
              patch.object(gui.cv2, "destroyWindow"),
              redirect_stdout(io.StringIO())):
            gui.run_gui(template, self.images, output, "reader_a", 160, 90)
        resumed = gui.load_rows(template, output, "reader_a")
        self.assertEqual(resumed[:3], before)
        self.assertEqual([row["quality_flag"] for row in resumed[3:]], ["ok", "", ""])

    def test_unannotatable_requires_reason_and_has_no_coordinates(self):
        with self.assertRaisesRegex(ValueError, "nonempty reason"):
            gui.completed_row(self.rows[0], "reader_a", exclusion_reason="  ")
        row = gui.completed_row(self.rows[0], "reader_a", exclusion_reason="  marker occluded  ")
        self.assertEqual(row["quality_flag"], "unannotatable")
        self.assertEqual(row["exclusion_reason"], "marker occluded")
        self.assertTrue(all(row[field] == "" for field in gui.COORD_FIELDS))
        path = self.root / "reader_a.csv"
        rows = gui.load_rows(self.template, path, "reader_a")
        rows[0] = row
        gui.save_rows(path, rows)
        self.assertEqual(gui.load_rows(self.template, path, "reader_a")[0]["quality_flag"],
                         "unannotatable")

    def test_images_remain_unchanged_and_foreign_rows_rejected(self):
        image_path = self.images / self.rows[0]["image"]
        before = hashlib.sha256(image_path.read_bytes()).hexdigest()
        image = gui._checked_image(self.images, self.rows[0]["image"])
        self.assertEqual(image.shape[:2], (90, 160))
        clicks = gui.Clicks((160, 90), (80, 45))
        clicks.click(30, 10)
        clicks.click(10, 20)
        gui._draw(image, clicks, self.rows[0], "reader_a")
        self.assertEqual(hashlib.sha256(image_path.read_bytes()).hexdigest(), before)
        with self.assertRaisesRegex(ValueError, "PNG filename"):
            gui._checked_image(self.images, "../other.png")
        path = self.root / "reader_a.csv"
        rows = gui.load_rows(self.template, path, "reader_a")
        rows[0] = gui.completed_row(rows[0], "reader_b", clicks=clicks)
        gui.save_rows(path, rows)
        with self.assertRaisesRegex(ValueError, "foreign completed row"):
            gui.load_rows(self.template, path, "reader_a")

    def test_gui_advances_only_after_save_or_explicit_exclusion(self):
        output = self.root / "reader_a.csv"
        callbacks = []
        key_count = 0

        def wait_key(_delay):
            nonlocal key_count
            key_count += 1
            if key_count == 1:
                callbacks[-1](cv2.EVENT_LBUTTONDOWN, 60, 20, None, None)
                callbacks[-1](cv2.EVENT_LBUTTONDOWN, 20, 20, None, None)
                return ord("s")
            return ord("x") if key_count == 2 else ord("q")

        with (patch.object(gui.cv2, "namedWindow"),
              patch.object(gui.cv2, "setMouseCallback", side_effect=lambda _w, cb: callbacks.append(cb)),
              patch.object(gui.cv2, "imshow"),
              patch.object(gui.cv2, "waitKey", side_effect=wait_key),
              patch.object(gui.cv2, "getWindowProperty", return_value=1),
              patch.object(gui.cv2, "destroyWindow"),
              patch("builtins.input", return_value="marker occluded"),
              redirect_stdout(io.StringIO())):
            gui.run_gui(self.template, self.images, output, "reader_a", 160, 90)
        rows = gui.load_rows(self.template, output, "reader_a")
        self.assertEqual([r["quality_flag"] for r in rows], ["ok", "unannotatable", ""])
        self.assertEqual(rows[0]["reader_id"], "reader_a")
        self.assertEqual(rows[1]["exclusion_reason"], "marker occluded")
        self.assertTrue(all(rows[1][field] == "" for field in gui.COORD_FIELDS))

    def test_phase2_package_accepts_permuted_private_template_and_rejects_wrong_paths(self):
        parent = self.root / "phase2_reference_method"
        package = parent / "block1"
        (package / "templates").mkdir(parents=True)
        (package / "readers").mkdir()
        (package / "reader_provenance").mkdir()
        (package / "frames").mkdir()
        with self.subTest("legacy Phase 2 package"):
            selected = []
            for row in self.rows:
                source = self.images / row["image"]
                target = package / "frames" / row["image"]
                target.write_bytes(source.read_bytes())
                selected.append({"frame_idx": int(row["frame_idx"]),
                                 "timestamp_ms": int(row["timestamp_ms"]),
                                 "image": "frames/" + row["image"],
                                 "image_sha256": hashlib.sha256(target.read_bytes()).hexdigest()})
            (package / "selection_manifest_provisional.json").write_text(json.dumps({
                "trials": [{"trial_id": "synthetic_trial", "side": "right",
                            "selected_frames": selected}]}))
            template = package / "templates" / "reader_a_b1_template.csv"
            with template.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
                writer.writeheader()
                writer.writerows(reversed(self.rows))
            output = package / "readers" / "reader_a_b1.csv"
            provenance = package / "reader_provenance" / "reader_a_b1.json"
            provenance.write_text(json.dumps({"reader_id": "reader_a_b1",
                                              "human_identity_verified": None,
                                              "prior_a7_overlays_or_results": None,
                                              "prior_model_predictions": None,
                                              "reader_status": None}))
            with self.assertRaisesRegex(ValueError, "complete this reader"):
                gui.validate_phase2_reader(package, "reader_a_b1")
            provenance.write_text(json.dumps({"reader_id": "reader_a_b1",
                                              "human_identity_verified": True,
                                              "prior_a7_overlays_or_results": False,
                                              "prior_model_predictions": False,
                                              "reader_status": "independent"}))
            gui.validate_phase2_reader(package, "reader_a_b1")
            with self.assertRaisesRegex(ValueError, "reader ID"):
                gui.validate_phase2_reader(package, "../reader_a_b1")
            gui.validate_phase2_package(package, template, package / "frames")
            gui.validate_annotation_package(package, template, package / "frames")
            rows = gui.load_rows(template, output, "reader_a_b1", package)
            self.assertEqual([row["frame_idx"] for row in rows], ["2", "1", "0"])
            with self.assertRaisesRegex(ValueError, "private package"):
                gui.load_rows(template, self.root / "reader_a_b1.csv", "reader_a_b1", package)
            with self.assertRaisesRegex(ValueError, "private package"):
                gui.load_rows(template, package / "readers" / "reader_b_b1.csv", "reader_b_b1", package)
            with self.assertRaisesRegex(ValueError, "private package"):
                gui.validate_phase2_package(package, template, self.images)
            bad = [dict(row) for row in reversed(self.rows)]
            bad[0]["timestamp_ms"] = "999"
            with template.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS)
                writer.writeheader()
                writer.writerows(bad)
            with self.assertRaisesRegex(ValueError, "differs from the manifest"):
                gui.validate_phase2_package(package, template, package / "frames")

    def test_configurable_package_and_manifest_paths(self):
        root, template, _ = self.package("frozen/images.json")
        images = root / "frames"
        with self.assertRaisesRegex(ValueError, "one selection manifest"):
            gui.validate_annotation_package(root, template, images)
        gui.validate_annotation_package(root, template, images, Path("frozen/images.json"))
        gui.validate_phase2_reader(root, "reader_a")
        self.assertEqual(len(gui.load_rows(template, root / "readers" / "reader_a.csv",
                                           "reader_a", root)), 3)
        with self.assertRaisesRegex(ValueError, "inside the private package"):
            gui.validate_annotation_package(root, template, images,
                                            self.root / "outside.json")
        with patch.object(gui, "PROJECT_ROOT", self.root.resolve()):
            with self.assertRaisesRegex(ValueError, "under private data"):
                gui.validate_annotation_package(root, template, images,
                                                Path("frozen/images.json"))
        image = images / self.rows[0]["image"]
        image.write_bytes(image.read_bytes() + b"corrupted")
        with self.assertRaisesRegex(ValueError, "image hash mismatch"):
            gui.validate_annotation_package(root, template, images, Path("frozen/images.json"))

    def test_package_cli_defaults_and_legacy_alias(self):
        root, template, _ = self.package()
        for option in ("--package-root", "--phase2-root"):
            with (patch("sys.argv", ["a7_annotate", "--reader-id", "reader_a",
                                     option, str(root)]),
                  patch.object(gui, "run_gui") as run):
                gui.main()
            self.assertEqual(tuple(path.resolve() for path in run.call_args.args[:3]),
                             tuple(path.resolve() for path in
                                   (template, root / "frames", root / "readers" / "reader_a.csv")))
            self.assertEqual(run.call_args.args[3], "reader_a")
            self.assertEqual(run.call_args.args[6].resolve(), root.resolve())
        gui.validate_annotation_package(root, template, root / "frames")
        (root / "selection_manifest_provisional.json").write_bytes(
            (root / "selection_manifest.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "one selection manifest"):
            gui.validate_annotation_package(root, template, root / "frames")
        gui.validate_annotation_package(root, template, root / "frames",
                                        Path("selection_manifest.json"))

    def test_repeat_session_provenance_in_configurable_package(self):
        root, _, provenance = self.package()
        record = json.loads(provenance.read_text(encoding="utf-8"))
        record.update(repeat_measurement_type="delayed_within_reader_repeat",
                      same_human_as_original_verified=True, current_exposure_verified=True,
                      latest_documented_original_completion_bound_utc="2026-12-08T14:56:56Z",
                      original_annotation_session_start_utc=None,
                      original_annotation_session_end_utc=None,
                      minimum_delay_hours=48)
        provenance.write_text(json.dumps(record), encoding="utf-8")
        instant = datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
        with patch.object(gui, "datetime") as clock:
            clock.now.return_value = instant
            clock.fromisoformat.side_effect = datetime.fromisoformat
            gui._repeat_session(root, "reader_a")
            gui._repeat_session(root, "reader_a", ending=True)
        saved = json.loads(provenance.read_text(encoding="utf-8"))
        self.assertEqual(saved["repeat_annotation_session_start_utc"],
                         "2026-12-12T15:00:00Z")
        self.assertEqual(saved["repeat_annotation_session_end_utc"],
                         "2026-12-12T15:00:00Z")
        self.assertGreater(saved["minimum_elapsed_hours_from_completion_bound"], 48)
        self.assertIsNone(saved["original_annotation_session_start_utc"])
        self.assertIsNone(saved["original_annotation_session_end_utc"])

    def test_completed_annotations_cannot_be_overwritten(self):
        output = self.root / "reader_a.csv"
        rows = gui.load_rows(self.template, output, "reader_a")
        clicks = gui.Clicks((160, 90), (160, 90))
        clicks.click(60, 20)
        clicks.click(20, 20)
        rows[0] = gui.completed_row(rows[0], "reader_a", clicks=clicks)
        gui.save_rows(output, rows)
        before = output.read_bytes()
        changed = [dict(row) for row in rows]
        changed[0]["shoulder_x_px"] = "61"
        with self.assertRaisesRegex(ValueError, "cannot overwrite a completed annotation"):
            gui.save_rows(output, changed)
        self.assertEqual(output.read_bytes(), before)
        changed = [dict(row) for row in rows]
        changed[1] = gui.completed_row(changed[1], "reader_a", exclusion_reason="blurred")
        gui.save_rows(output, changed)
        self.assertEqual(gui.load_rows(self.template, output, "reader_a")[0], rows[0])


if __name__ == "__main__":
    unittest.main()
