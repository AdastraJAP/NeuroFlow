"""Local, human-click A7 reference annotation. Never reads selection.json.

Run ``python -m a7_annotate --help`` from the V4 application directory.
Only the blank template, prepared raw PNGs, package integrity manifest,
selected reader's CSV, and that reader's provenance are opened. Display
overlays are temporary; original PNGs are never rewritten.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2

from a7_accuracy import ANNOTATION_FIELDS


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PILOT_ROOT = PROJECT_ROOT / "data" / "a7" / "pilot"
IDENTITY_FIELDS = ANNOTATION_FIELDS[:5]
COORD_FIELDS = ANNOTATION_FIELDS[6:10]


def _private_package_root(root: Path) -> Path:
    """Keep any in-checkout annotation package below ignored data/."""
    root = root.resolve()
    if root.is_relative_to(PROJECT_ROOT) and not root.is_relative_to(PROJECT_ROOT / "data"):
        raise ValueError("annotation package inside the checkout must be under private data/")
    return root


def display_size(width: int, height: int, max_width: int, max_height: int) -> tuple[int, int]:
    """Fit without cropping or changing aspect ratio; never enlarge the source."""
    if min(width, height, max_width, max_height) <= 0:
        raise ValueError("image and display dimensions must be positive")
    scale = min(1.0, max_width / width, max_height / height)
    return max(1, round(width * scale)), max(1, round(height * scale))


def to_original(x: int, y: int, source_size: tuple[int, int],
                shown_size: tuple[int, int]) -> tuple[float, float]:
    """Map a displayed pixel center into the original image pixel system."""
    width, height = source_size
    shown_w, shown_h = shown_size
    if min(width, height, shown_w, shown_h) <= 0 or not (0 <= x < shown_w and 0 <= y < shown_h):
        raise ValueError("click is outside the displayed image")
    original_x = min(width - 1, max(0, (x + 0.5) * width / shown_w - 0.5))
    original_y = min(height - 1, max(0, (y + 0.5) * height / shown_h - 0.5))
    return round(original_x, 3), round(original_y, 3)


class Clicks:
    """Two human points in shoulder-then-elbow order, with reversible edits."""

    def __init__(self, source_size: tuple[int, int], shown_size: tuple[int, int]):
        self.source_size = source_size
        self.shown_size = shown_size
        self.points: list[tuple[float, float]] = []

    def click(self, x: int, y: int) -> tuple[float, float]:
        if len(self.points) == 2:
            raise ValueError("two points selected; undo or reset before changing one")
        point = to_original(x, y, self.source_size, self.shown_size)
        self.points.append(point)
        return point

    def undo(self) -> None:
        if self.points:
            self.points.pop()

    def reset(self) -> None:
        self.points.clear()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != list(ANNOTATION_FIELDS):
            raise ValueError(f"{path.name}: CSV columns differ from the A7 template")
        rows = list(reader)
    if not rows or any(None in row for row in rows):
        raise ValueError(f"{path.name}: empty or malformed CSV rows")
    return rows


def load_rows(template: Path, output: Path, reader_id: str,
              phase2_root: Path | None = None) -> list[dict[str, str]]:
    """Read only this reader's file; reject identities or completed foreign rows."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", reader_id):
        raise ValueError("reader ID must contain letters, digits, _ or -")
    output = output.resolve()
    if output.suffix.lower() != ".csv" or output.stem != reader_id:
        raise ValueError("output CSV filename must match the reader ID")
    if phase2_root is None:
        if not output.is_relative_to(PILOT_ROOT.resolve()) or output == template.resolve():
            raise ValueError("reader output must be a separate file under ignored data/a7/pilot/")
    else:
        root = _private_package_root(phase2_root)
        if (template.resolve().parent != root / "templates"
                or template.stem != f"{reader_id}_template"
                or output.parent != root / "readers"):
            raise ValueError("Phase 2 template and reader output must stay in the selected private package")
    base = _read_csv(template)
    identities = [(row["trial_id"], row["frame_idx"]) for row in base]
    if len(set(identities)) != len(base):
        raise ValueError("annotation template has duplicate frame identities")
    for row in base:
        if (not row["trial_id"] or row["side"] not in ("left", "right")
                or not row["frame_idx"].isdigit() or not row["timestamp_ms"].isdigit()
                or Path(row["image"]).name != row["image"]
                or Path(row["image"]).suffix.lower() != ".png"):
            raise ValueError("annotation template has an invalid frame identity or image path")
    if any(any(row[field] for field in ANNOTATION_FIELDS[5:]) for row in base):
        raise ValueError("annotation template must be blank")
    if not output.exists():
        return base
    rows = _read_csv(output)
    if len(rows) != len(base):
        raise ValueError("reader CSV has a different number of frames")
    for original, row in zip(base, rows):
        if any(original[field] != row[field] for field in IDENTITY_FIELDS):
            raise ValueError("reader CSV frame identity differs from the template")
        quality = row["quality_flag"]
        if quality == "":
            if any(row[field] for field in ANNOTATION_FIELDS[5:]):
                raise ValueError("reader CSV contains a partially filled row")
        elif quality == "ok":
            if row["reader_id"] != reader_id or row["exclusion_reason"] or any(not row[f] for f in COORD_FIELDS):
                raise ValueError("reader CSV has an invalid or foreign completed row")
            try:
                if any(not math.isfinite(float(row[field])) for field in COORD_FIELDS):
                    raise ValueError("reader CSV has a nonfinite coordinate")
            except ValueError as exc:
                raise ValueError("reader CSV has an invalid coordinate") from exc
        elif quality == "unannotatable":
            if row["reader_id"] != reader_id or not row["exclusion_reason"].strip() or any(row[f] for f in COORD_FIELDS):
                raise ValueError("reader CSV has an invalid or foreign exclusion")
        else:
            raise ValueError("reader CSV has an unsupported quality flag")
    return rows


def validate_annotation_package(root: Path, template: Path, images: Path,
                                selection_manifest: Path | None = None) -> None:
    """Bind a blank reader template to hashed, original-frame PNGs."""
    root = _private_package_root(root)
    if (template.resolve().parent != root / "templates"
            or images.resolve() != root / "frames"):
        raise ValueError("annotation inputs must stay in the selected private package")
    if selection_manifest is None:
        candidates = [root / name for name in
                      ("selection_manifest.json", "selection_manifest_provisional.json")]
        present = [path for path in candidates if path.is_file()]
        if len(present) != 1:
            raise ValueError("package needs one selection manifest, or an explicit --selection-manifest")
        manifest_path = present[0]
    else:
        manifest_path = Path(selection_manifest)
        if not manifest_path.is_absolute():
            manifest_path = root / manifest_path
        manifest_path = manifest_path.resolve()
        if not manifest_path.is_relative_to(root) or not manifest_path.is_file():
            raise ValueError("selection manifest must be a file inside the private package")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {}
    for trial in manifest["trials"]:
        for frame in trial["selected_frames"]:
            name = frame["image"]
            if Path(name).parent.as_posix() != "frames" or Path(name).name != name.split("/")[-1]:
                raise ValueError("manifest image path is invalid")
            key = (trial["trial_id"], str(frame["frame_idx"]))
            if key in expected:
                raise ValueError("manifest has duplicate frame identities")
            expected[key] = (str(frame["timestamp_ms"]), trial["side"], Path(name).name,
                             frame["image_sha256"])
    rows = _read_csv(template)
    if len(rows) != len(expected):
        raise ValueError("Phase 2 template does not contain every selected frame")
    seen = set()
    for row in rows:
        key = (row["trial_id"], row["frame_idx"])
        if key not in expected or key in seen:
            raise ValueError("Phase 2 template has an unknown or duplicate frame")
        seen.add(key)
        timestamp, side, name, digest = expected[key]
        if (row["timestamp_ms"], row["side"], row["image"]) != (timestamp, side, name):
            raise ValueError("Phase 2 template frame identity differs from the manifest")
        image = images / name
        if hashlib.sha256(image.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Phase 2 image hash mismatch: {name}")


def validate_phase2_package(root: Path, template: Path, images: Path) -> None:
    """Compatibility entry point for the original Phase 2 package format."""
    validate_annotation_package(root, template, images,
                                Path("selection_manifest_provisional.json"))


def validate_phase2_reader(root: Path, reader_id: str) -> None:
    """Require a separate, completed provenance record before a Phase 2 GUI session."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", reader_id):
        raise ValueError("reader ID must contain letters, digits, _ or -")
    path = root.resolve() / "reader_provenance" / f"{reader_id}.json"
    if not path.is_file():
        raise ValueError(f"missing private Phase 2 reader provenance: {reader_id}")
    record = json.loads(path.read_text(encoding="utf-8"))
    exposure = record.get("prior_a7_overlays_or_results")
    model_exposure = record.get("prior_model_predictions")
    status = record.get("reader_status")
    if (record.get("reader_id") != reader_id
            or record.get("human_identity_verified") is not True
            or type(exposure) is not bool or type(model_exposure) is not bool
            or status not in ("independent", "informed_repeat")
            or ((exposure or model_exposure) and status != "informed_repeat")):
        raise ValueError("complete this reader's private Phase 2 provenance before annotation")


def _repeat_session(root: Path, reader_id: str, ending: bool = False) -> None:
    """Record real UTC GUI times and enforce the documented completion bound."""
    path = root.resolve() / "reader_provenance" / f"{reader_id}.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    if record.get("repeat_measurement_type") != "delayed_within_reader_repeat":
        return
    now = datetime.now(timezone.utc)
    if ending:
        sessions = record.get("repeat_gui_sessions", [])
        if not sessions or sessions[-1].get("end_utc") is not None:
            raise ValueError("repeat GUI start was not recorded")
        sessions[-1]["end_utc"] = now.isoformat().replace("+00:00", "Z")
        record["repeat_annotation_session_end_utc"] = sessions[-1]["end_utc"]
    else:
        if (record.get("same_human_as_original_verified") is not True
                or record.get("current_exposure_verified") is not True):
            raise ValueError("repeat reader identity or current exposure is unverified")
        bound_text = record.get("latest_documented_original_completion_bound_utc")
        if not bound_text:
            raise ValueError("missing documented original completion bound")
        bound = datetime.fromisoformat(bound_text.replace("Z", "+00:00"))
        if bound.utcoffset() is None:
            raise ValueError("completion bound must include a UTC offset")
        minimum_hours = (now - bound).total_seconds() / 3600
        if minimum_hours < record.get("minimum_delay_hours", 48):
            raise ValueError("less than 48 hours since documented original completion bound")
        start = now.isoformat().replace("+00:00", "Z")
        record.setdefault("repeat_gui_sessions", []).append({
            "start_utc": start, "end_utc": None,
            "minimum_elapsed_hours_from_completion_bound": minimum_hours})
        if record.get("repeat_annotation_session_start_utc") is None:
            record["repeat_annotation_session_start_utc"] = start
            record["minimum_elapsed_hours_from_completion_bound"] = minimum_hours
        record["delay_verified"] = True
    pending = path.with_suffix(".json.pending")
    if pending.exists():
        raise FileExistsError(f"stale repeat provenance file: {pending}")
    try:
        with pending.open("x", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(pending, path)
    finally:
        if pending.exists():
            pending.unlink()


def _checked_image(images: Path, image_name: str):
    if Path(image_name).name != image_name or Path(image_name).suffix.lower() != ".png":
        raise ValueError("template image must be a PNG filename, not a path")
    image = cv2.imread(str(images / image_name), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"cannot read raw image: {image_name}")
    return image


def completed_row(row: dict[str, str], reader_id: str, clicks: Clicks | None = None,
                  exclusion_reason: str | None = None) -> dict[str, str]:
    """Produce one valid row without inventing any reference coordinate."""
    result = dict(row)
    if exclusion_reason is not None:
        reason = exclusion_reason.strip()
        if not reason:
            raise ValueError("unannotatable frame requires a nonempty reason")
        result.update(reader_id=reader_id, quality_flag="unannotatable", exclusion_reason=reason)
        for field in COORD_FIELDS:
            result[field] = ""
        return result
    if clicks is None or len(clicks.points) != 2:
        raise ValueError("click shoulder and elbow before saving")
    width, height = clicks.source_size
    for x, y in clicks.points:
        if not all(math.isfinite(value) for value in (x, y)) or not (0 <= x < width and 0 <= y < height):
            raise ValueError("reference point outside original image")
    (sx, sy), (ex, ey) = clicks.points
    if math.hypot(ex - sx, ey - sy) < 2:
        raise ValueError("shoulder and elbow reference points are too close")
    result.update(reader_id=reader_id, shoulder_x_px=str(sx), shoulder_y_px=str(sy),
                  elbow_x_px=str(ex), elbow_y_px=str(ey), quality_flag="ok",
                  exclusion_reason="")
    return result


def save_rows(output: Path, rows: list[dict[str, str]]) -> None:
    """Atomically save this reader's CSV; never touch template or image files."""
    output = Path(output)
    if output.exists():
        previous = _read_csv(output)
        if len(previous) != len(rows):
            raise ValueError("cannot overwrite an annotation file with different frames")
        for old, new in zip(previous, rows):
            if (any(old[field] != new[field] for field in IDENTITY_FIELDS)
                    or (old["quality_flag"] and old != new)):
                raise ValueError("cannot overwrite a completed annotation or change frame identity")
    temp = output.with_name(output.name + ".pending")
    if temp.exists():
        raise FileExistsError(f"stale temporary annotation file: {temp}")
    try:
        with temp.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=ANNOTATION_FIELDS, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temp, output)
    finally:
        if temp.exists():
            temp.unlink()


def _draw(image, clicks: Clicks, row: dict[str, str], reader_id: str):
    shown_w, shown_h = clicks.shown_size
    shown = cv2.resize(image, (shown_w, shown_h), interpolation=cv2.INTER_AREA)
    for label, (x, y), color in zip(("SHOULDER", "ELBOW"), clicks.points,
                                    ((0, 255, 255), (255, 255, 0))):
        sx = round((x + 0.5) * shown_w / clicks.source_size[0] - 0.5)
        sy = round((y + 0.5) * shown_h / clicks.source_size[1] - 0.5)
        cv2.drawMarker(shown, (sx, sy), color, cv2.MARKER_CROSS, 22, 2)
        cv2.putText(shown, label, (max(4, sx + 9), max(24, sy - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    status = "SHOULDER" if len(clicks.points) == 0 else "ELBOW" if len(clicks.points) == 1 else "S=save  U=undo  R=reset"
    top = f"{reader_id} | {row['trial_id']} | frame {row['frame_idx']} | {row['timestamp_ms']} ms | {row['side']} | click {status}"
    cv2.rectangle(shown, (0, 0), (shown_w, 36), (25, 25, 25), -1)
    cv2.putText(shown, top, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
    cv2.putText(shown, "S save | U undo | R reset | X unannotatable | Q exit",
                (8, shown_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return shown


def run_gui(template: Path, images: Path, output: Path, reader_id: str,
            max_width: int, max_height: int, phase2_root: Path | None = None,
            selection_manifest: Path | None = None) -> None:
    if phase2_root is not None:
        validate_annotation_package(phase2_root, template, images, selection_manifest)
        validate_phase2_reader(phase2_root, reader_id)
    rows = load_rows(template, output, reader_id, phase2_root)
    if phase2_root is not None:
        _repeat_session(phase2_root, reader_id)
    window = f"A7 manual reference | {reader_id} | original unmirrored AVI frame"
    try:
        cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)
        for index, row in enumerate(rows):
            if row["quality_flag"]:
                continue  # Resume only this reader's completed work.
            image = _checked_image(images, row["image"])
            height, width = image.shape[:2]
            shown_size = display_size(width, height, max_width, max_height)
            clicks = Clicks((width, height), shown_size)

            def on_mouse(event, x, y, _flags, _param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    try:
                        point = clicks.click(x, y)
                        print(f"{row['image']}: {('shoulder', 'elbow')[len(clicks.points)-1]} at original pixels {point}")
                    except ValueError as exc:
                        print(exc)

            cv2.setMouseCallback(window, on_mouse)
            while True:
                cv2.imshow(window, _draw(image, clicks, row, reader_id))
                key = cv2.waitKey(20) & 0xFF
                try:
                    visible = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) >= 1
                except cv2.error:
                    visible = False
                if not visible:
                    print("Window closed; current frame not saved.")
                    return
                if key in (ord("q"), 27):
                    print("Exited; current frame not saved. Re-run to resume.")
                    return
                if key == ord("u"):
                    clicks.undo()
                elif key == ord("r"):
                    clicks.reset()
                elif key == ord("s"):
                    try:
                        rows[index] = completed_row(row, reader_id, clicks=clicks)
                    except ValueError as exc:
                        print(exc)
                        continue
                    save_rows(output, rows)
                    print(f"Saved frame {row['frame_idx']} to {output}")
                    break
                elif key == ord("x"):
                    reason = input("Reason this frame cannot be annotated (blank cancels): ")
                    try:
                        rows[index] = completed_row(row, reader_id, exclusion_reason=reason)
                    except ValueError as exc:
                        print(exc)
                        continue
                    save_rows(output, rows)
                    print(f"Marked frame {row['frame_idx']} unannotatable")
                    break
    finally:
        try:
            cv2.destroyWindow(window)
        except cv2.error:
            pass  # The user may already have closed the window.
        if phase2_root is not None:
            _repeat_session(phase2_root, reader_id, ending=True)
    print(f"Completed {len(rows)} frames for {reader_id}: {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reader-id", required=True, help="must match the output filename stem")
    parser.add_argument("--output", type=Path, help="this reader's separate CSV")
    parser.add_argument("--template", type=Path, help="blank template CSV")
    parser.add_argument("--images", type=Path, help="original, unmirrored frame PNG directory")
    parser.add_argument("--package-root", "--phase2-root", dest="package_root", type=Path,
                        help="private annotation package root; --phase2-root is a legacy alias")
    parser.add_argument("--selection-manifest", type=Path,
                        help="selection manifest inside --package-root; default is auto-detected")
    parser.add_argument("--max-width", type=int, default=1280)
    parser.add_argument("--max-height", type=int, default=720)
    args = parser.parse_args()
    if args.selection_manifest is not None and args.package_root is None:
        parser.error("--selection-manifest requires --package-root")
    if args.package_root is not None:
        root = _private_package_root(args.package_root)
        template = args.template or root / "templates" / f"{args.reader_id}_template.csv"
        images = args.images or root / "frames"
        output = args.output or root / "readers" / f"{args.reader_id}.csv"
    else:
        if args.output is None:
            parser.error("--output is required without --package-root")
        template = args.template or PILOT_ROOT / "prepared" / "annotation_template.csv"
        images = args.images or PILOT_ROOT / "prepared" / "frames"
        output = args.output
    run_gui(template, images, output, args.reader_id,
            args.max_width, args.max_height, args.package_root, args.selection_manifest)


if __name__ == "__main__":
    main()
