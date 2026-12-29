# A7 shoulder-angle validation utilities: pilot workflow

This pilot compares a saved V4 **unilateral seated diagnostic** measurement with
human-selected shoulder and elbow pixel coordinates on the same original,
unmirrored AVI frames. It measures agreement for the 2D projected angle, not
anatomical or clinical shoulder range of motion. No MediaPipe inference runs in
this tool. Neither DTW threshold, production frame schema nor scoring changes.
This repository contains tooling and synthetic tests only; the completed private
A7 Phase 2 annotations, recordings, analyses and reports are not included.

## Small pilot and safeguards

Use one pseudonymous participant, one anatomical arm, and one stable hold each
at comfortable rest, approximately 45 degrees, and approximately 90 degrees.
Targets guide collection; the actual human-marked angle is the reference.
Stop or lower the requested angle if uncomfortable. Record each trial as a new
`diagnostic` clip with the existing V4 recorder. Do not use held-out G1 T clips.
Keep its AVI, JSON metadata, `.timestamps.csv`, and `.live_pose.jsonl` together.
Declare hold start/end times after observing the raw movement, **before**
examining model-angle errors. Retain a trial even when tracking or reference
annotation fails. The selector uses capture timestamps at 25%, 50%, and 75%
of each hold, taking the nearest distinct captured frames and never filtering
on model validity. Three selected frames per hold are expected.

Use two blinded readers if available. With one reader, results explicitly say
that reference reliability is incomplete. The readers must not view live-pose
landmarks, Neuro-Flow angles, model overlays, or each other's annotations.
For each raw frame, mark independently chosen shoulder and elbow centers in
**pixel coordinates of that raw image**; note how the surface points were
defined. Use a consistent anatomical placement, ideally visible small skin
markers, and document marker occlusion or movement. The software's preview is
mirrored, but the AVI is not. Never annotate a preview screenshot.

Keep manifest, frames and filled annotations under repository `data/a7/`,
which is gitignored. A path elsewhere outside the repository is also allowed;
inside the checkout the tool rejects research output outside `data/`. Keep the
participant identity key separately. Do not publish raw frames or annotations.

## Manifest

Make `data/a7/pilot/study.json`. Each source-file path is relative to
`source_root`, or to this manifest's directory when `source_root` is omitted.
Use a local `source_root` pointing at the original V4 diagnostic capture tree;
this avoids copying or editing the original recordings. The private manifest
may contain a local absolute path because it is never committed. Substitute actual diagnostic filenames,
measured hold times, actual camera height/distance and decoded resolution.
The same `participant_id` and nullable `session_id` apply to all pilot trials.

```json
{
  "study_version": 1,
  "study_id": "A7_pilot_001",
  "participant_id": "PSEUDONYM",
  "session_id": null,
  "source_root": "REPLACE_WITH_LOCAL_DIAGNOSTIC_CAPTURE_DIRECTORY",
  "reference_definition": "shoulder_to_elbow_vs_downward_image_vertical",
  "trials": [
    {
      "trial_id": "rest_01",
      "recording_id": "DIAGNOSTIC_CLIP_STEM",
      "recording_role": "diagnostic",
      "side": "left",
      "target_deg": 0,
      "hold_start_ms": 1000,
      "hold_end_ms": 3000,
      "video": "DIAGNOSTIC_CLIP_STEM.avi",
      "metadata": "DIAGNOSTIC_CLIP_STEM.json",
      "timestamps": "DIAGNOSTIC_CLIP_STEM.timestamps.csv",
      "live_pose": "DIAGNOSTIC_CLIP_STEM.live_pose.jsonl",
      "camera": {
        "camera_id": "webcam_01",
        "setup_id": "fixed_frontal_01",
        "height_m": 1.2,
        "distance_m": 2.0,
        "resolution": [1280, 720],
        "image_source": "original_avi",
        "extracted_frames_mirrored": false
      }
    }
  ]
}
```

Add the 45-degree and 90-degree trials with unique `trial_id`,
`recording_id`, paths, and measured hold intervals. The illustrative numeric
camera and hold values above are **not** measurements of your setup. Original
V4 metadata must agree on diagnostic category, seated position, anatomical
arm, angle definition, frame count, resolution and monotonic clock. The tool
rejects missing, mismatched or noncontiguous pose/timestamp rows and decoded
AVI count mismatches. Modern diagnostic sidecars must explicitly record arm.

## Prepare and annotate

From this V4 folder in PowerShell:

```powershell
python -B -m a7_accuracy prepare --manifest ..\data\a7\pilot\study.json --output ..\data\a7\pilot\prepared
```

Activate the project's Python environment first (with OpenCV installed).
Preparation writes `prepared/frames/*.png` directly from decoded raw AVI
frames, `prepared/selection.json` with exact saved model values, local source
path and SHA-256 hashes for original files and extracted images, and
`prepared/annotation_template.csv`. The template has **no
model angles**. Give each reader a private copy of the template and only the
selected PNG files; do not give them `selection.json`.
Preparation first writes these files into a temporary sibling directory,
verifies the package and its image hashes, then renames the complete directory
to the requested output. An existing output is never overwritten. A failure
removes only this operation's staging directory.

Each reader fills every row with a unique `reader_id` across files. For a
readable frame, set `quality_flag=ok`, provide all four pixel coordinates and
leave `exclusion_reason` blank. For an unreadable frame, set
`quality_flag=unannotatable`, leave coordinates blank and give a reason such as
`marker_occluded`. Do not remove rows or replace missing coordinates with zero.
Anatomical `side` remains as recorded; it does not describe screen-left.

### Optional local click interface

In pilot mode, the OpenCV interface reads only `annotation_template.csv`, the
extracted raw PNGs, and **the selected reader's own CSV**. In package mode it
also reads the package's integrity manifest and that reader's provenance.
It never displays previous coordinates, saved model measurements, or another
reader's file. It does not use MediaPipe or image recognition. Run it separately
for each reader from this V4 directory with
the project Python environment active:

```powershell
python -B -m a7_annotate --reader-id reader_a --output ..\data\a7\pilot\reader_a.csv
python -B -m a7_annotate --reader-id reader_b --output ..\data\a7\pilot\reader_b.csv
```

Give each reader access only to `prepared/frames/`, the blank template, and
their own output CSV. Do **not** provide `prepared/selection.json`. The output
CSV filename must match `--reader-id`, preventing accidental use of the other
reader's file. The interface resumes completed rows from the selected reader's
own CSV if interrupted. The original 1280×720 PNG is displayed without a
mirror or crop. For a smaller monitor, add for example `--max-width 960
--max-height 540`; clicks are mapped back to original-image pixel coordinates.
The temporary colored crosses appear only in the display, never in the PNG.

For each frame, **left-click the shoulder marker center first**, then
**left-click the elbow marker center**. Press **U** to undo the last click or
**R** to reset both points. Press **S** to save the two points and advance.
Press **X** to mark a frame unannotatable; enter a nonblank reason in the
terminal, leaving all four coordinates blank. A blank reason cancels that
action. Press **Q** or **Esc** to exit without saving the current frame;
already saved rows remain. The next frame is never shown until the current
one is saved or explicitly marked unannotatable. A reader should not view
the other reader's completed output until both are finished.

### Configurable private annotation package

For a multi-block or delayed-repeat study, use `--package-root` instead of the
pilot defaults. The package can be anywhere in a private, access-controlled
location; if it is inside this checkout, keep it under ignored `data/`. Its
required layout is:

```text
PACKAGE_ROOT/
  selection_manifest.json              # or legacy selection_manifest_provisional.json
  frames/FRAME.png                       # original, unmirrored image bytes
  templates/READER_ID_template.csv       # blank A7 annotation columns
  readers/                               # READER_ID.csv is created here
  reader_provenance/READER_ID.json
```

The selection manifest contains `trials`, each with `trial_id`, anatomical
`side`, and `selected_frames`. Each selected frame has `frame_idx`,
`timestamp_ms`, `image` (for example `frames/FRAME.png`), and `image_sha256`.
The blank template must contain every selected trial/frame exactly once, with
matching timestamp, side and PNG filename. It may be randomized. The tool
checks each image hash before opening the GUI. Store no prior annotation
coordinates or model overlays in reader-facing PNGs or templates.

Each reader's JSON provenance must identify `reader_id`, set
`human_identity_verified` and the two exposure fields
`prior_a7_overlays_or_results` and `prior_model_predictions`, and set
`reader_status` to `independent` or `informed_repeat`. These fields are supplied
by the study team; the GUI cannot independently verify human identity or
exposure. For `repeat_measurement_type=delayed_within_reader_repeat`, also
record `same_human_as_original_verified`, `current_exposure_verified`,
`latest_documented_original_completion_bound_utc`, and
`minimum_delay_hours`. The GUI checks the delay and appends actual UTC GUI
start/end times. The provenance JSON and reader CSV remain separate files.

From the V4 directory, with the package and reader provenance prepared:

```powershell
python -B -m a7_annotate --reader-id reader_a --package-root ..\data\a7\example_package
```

The command infers the template, images and output paths from that layout.
Use `--selection-manifest NAME.json` for a manifest with another name inside
the package. `--template`, `--images` and `--output` can be supplied explicitly,
but they must resolve to the package's `templates/`, `frames/` and `readers/`
locations. The existing `--phase2-root` spelling remains an alias for
`--package-root`, and legacy `selection_manifest_provisional.json` packages
remain accepted. If both default manifest filenames exist, choose one
explicitly. Standalone pilot mode and its original commands remain available.
The tool does not migrate, rewrite or normalize historical reader files.

```powershell
python -B -m a7_accuracy analyze --selection ..\data\a7\pilot\prepared\selection.json --annotations ..\data\a7\pilot\reader_a.csv ..\data\a7\pilot\reader_b.csv --output ..\data\a7\pilot\analysis.json
```

With one reader, omit the second annotation file and report that reference
reliability is incomplete. Analysis rejects missing or duplicate annotation
rows, changed frame identity/clock, nonfinite or out-of-image coordinates,
malformed missing-data flags, or changed source/image hashes.

## Interpretation

Reference angle is `degrees(atan2(abs(elbow_x-shoulder_x),
elbow_y-shoulder_y))`, evaluated **only** from the human coordinates. Valid
two-reader reference angles are combined by their median; the report also
gives paired reader absolute disagreement. A model error is calculated only
when both reference and saved model angle are present. Signed error is model
minus reference. The trial's signed error is the median of its paired-frame
errors. Overall bias, MAE and RMSE use **trial signed errors** so three nearby
frames do not count as three independent trials. Each trial also reports
paired-frame MAE and RMSE. Null metrics indicate no valid paired observation,
not zero error. Tracking failure rate uses all preselected frames as the
denominator, including failed measurements.

This first pilot checks that frame matching, annotation instructions and
reader agreement work. It cannot establish population accuracy with one
participant and one hold per condition. Before the full 30-hold design,
review reader disagreement, marker placement, camera roll/out-of-plane motion,
and missingness; then freeze a larger protocol without tuning V4 geometry or
unilateral DTW thresholds on pilot or held-out clips.

The `a7_accuracy analyze` summary is an **earlier pilot estimand**: it uses a
median of two available reader angles per frame, a median signed error within
each recording, and then equal weight for recording-level signed errors. It is
not the completed A7 Phase 2 frame-level model-versus-reference calculation.
Neither analysis establishes anatomical joint-center or clinical accuracy;
manually selected surface markers are a technical 2D reference only.
