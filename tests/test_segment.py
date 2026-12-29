"""Golden-file test for B2: every rep found, start and end within +-67 ms of truth."""
import os

import pandas as pd
import pytest

from neuroflow.segmentation.segment import TOLERANCE_MS, validate

FX = os.path.join(os.path.dirname(__file__), "..", "fixtures")


@pytest.mark.parametrize("variant", ["normal", "slow", "capped", "leaning"])
def test_b2_matches_truth(variant):
    frames = pd.read_parquet(os.path.join(FX, f"mock_frames_{variant}.parquet"))
    truth = pd.read_csv(os.path.join(FX, f"mock_frames_{variant}_truth.csv"))
    ok, n, err = validate(frames, truth)
    assert n == len(truth), f"found {n} reps, expected {len(truth)}"
    worst = max(err["err_start_ms"].abs().max(), err["err_end_ms"].abs().max())
    assert ok, f"worst boundary error {worst:.1f} ms > {TOLERANCE_MS} ms"


# ---- B3: ROM-normalised segmenter ----
import numpy as np

from neuroflow.segmentation.segment import calibration_refs, segment_fixed, segment_reps

CALIB = calibration_refs()  # from separate calibration blocks, never the block under test


def _load(variant):
    frames = pd.read_parquet(os.path.join(FX, f"mock_frames_{variant}.parquet"))
    truth = pd.read_csv(os.path.join(FX, f"mock_frames_{variant}_truth.csv"))
    rest, rom = CALIB[frames["subject_id"].iloc[0]]
    return frames, truth, rest, rom


@pytest.mark.parametrize("variant", ["normal", "slow", "capped", "leaning", "low_rom"])
def test_b3_finds_every_rep(variant):
    frames, truth, rest, rom = _load(variant)
    assert len(segment_reps(frames, rom, rest)) == len(truth)


@pytest.mark.parametrize("variant", ["normal", "slow", "capped", "leaning"])
def test_b3_boundaries_match_truth(variant):
    # low_rom is excluded on purpose: 5% of a ~15 deg range is below the noise
    # (documented known limit in tasks.md); only its rep count is tested.
    frames, truth, rest, rom = _load(variant)
    ok, n, err = validate(frames, truth, reps=segment_reps(frames, rom, rest))
    assert ok, f"worst boundary error > {TOLERANCE_MS} ms"


def test_v0_misses_low_rom_user():
    # Why B3 exists: fixed 30 deg thresholds never fire for a user who peaks ~25 deg.
    frames, _, _, _ = _load("low_rom")
    assert len(segment_fixed(frames)) == 0


def test_b3_no_false_reps_at_rest():
    frames, _, _, _ = _load("normal")
    frames = frames.copy()
    frames["theta_ht_deg"] = 10 + np.random.default_rng(0).normal(0, 1, len(frames))
    for rest, rom in CALIB.values():
        assert len(segment_reps(frames, rom, rest)) == 0


# ---- angle input: theta_ht_deg (default) or theta_v_deg (A's V4 clips), issue #4 ----
import sys

sys.path.insert(0, FX)
from make_mock_frames import make_session  # noqa: E402

from neuroflow.segmentation.features import rep_features  # noqa: E402
from neuroflow.segmentation.segment import calibrate  # noqa: E402
from neuroflow.segmentation.templates import rep_matrix  # noqa: E402

CALIB_V = calibrate(make_session("normal", seed=7)[0], angle_col="theta_v_deg")


def _v4_like(frames):
    """Like A's seated V4 export: no hip landmarks, so theta_ht_deg is all NaN."""
    return frames.assign(theta_ht_deg=np.nan, trunk_lean_deg=np.nan)


@pytest.mark.parametrize("variant", ["normal", "slow", "capped"])
def test_theta_v_segments_like_theta_ht(variant):
    frames, truth, _, _ = _load(variant)
    rest, rom = CALIB_V
    reps = segment_reps(_v4_like(frames), rom, rest, angle_col="theta_v_deg")
    ok, n, _ = validate(frames, truth, reps=reps)
    assert ok and n == len(truth)
    assert (reps["angle_col"] == "theta_v_deg").all()


def test_default_angle_is_recorded():
    frames, _, rest, rom = _load("normal")
    assert (segment_reps(frames, rom, rest)["angle_col"] == "theta_ht_deg").all()
    assert (segment_fixed(frames)["angle_col"] == "theta_ht_deg").all()


def test_missing_angle_fails_loudly_not_zero_reps():
    frames, _, rest, rom = _load("normal")
    with pytest.raises(ValueError, match="theta_ht_deg has no values"):
        segment_reps(_v4_like(frames), rom, rest)
    with pytest.raises(ValueError, match="theta_ht_deg has no values"):
        calibrate(_v4_like(frames))
    with pytest.raises(ValueError, match="angle_col must be one of"):
        segment_fixed(frames, angle_col="elbow_deg")


def test_downstream_follows_the_segmented_angle():
    frames, _, _, _ = _load("normal")
    rest, rom = CALIB_V
    v4 = _v4_like(frames)
    reps = segment_reps(v4, rom, rest, angle_col="theta_v_deg")
    feats = rep_features(v4, reps, rest, rom)              # picks theta_v_deg from reps
    assert not feats[["rom_peak_deg", "sparc"]].isna().any().any()
    assert feats["max_trunk_lean_deg"].isna().all()        # no hips -> no trunk lean
    R, kept = rep_matrix(v4, reps, rest, rom)
    assert R.shape[0] == len(reps)
    with pytest.raises(ValueError, match="segmented on theta_v_deg"):
        rep_features(v4, reps, rest, rom, angle_col="theta_ht_deg")
    with pytest.raises(ValueError, match="segmented on theta_v_deg"):
        rep_matrix(v4, reps, rest, rom, angle_col="theta_ht_deg")


def test_theta_v_reads_trunk_lean_as_extra_range():
    """Known limit of theta_v: on the leaning mock it adds the ~12 deg lean to the range."""
    frames, _, rest, rom = _load("leaning")
    reps = segment_reps(frames, rom, rest)
    ht = rep_features(frames, reps, rest, rom)["rom_peak_deg"].mean()
    rest_v, rom_v = CALIB_V
    reps_v = segment_reps(frames, rom_v, rest_v, angle_col="theta_v_deg")
    v = rep_features(frames, reps_v, rest_v, rom_v)["rom_peak_deg"].mean()
    assert v - ht == pytest.approx(12.0, abs=1.5)


# ---- reps contract: same columns and order as 7willA's mock (PR #2) ----

def test_rep_columns_match_7willA_contract():
    sys.path.insert(0, FX)
    from make_mock_reps import REP_COLUMNS as C_COLUMNS
    from neuroflow.segmentation.segment import REP_COLUMNS
    # 7willA's mock is still schema v1: leave out the v2 additions (issue #14)
    ours = [c for c in REP_COLUMNS if c not in ("angle_col", "block_role", "is_calib")]
    assert set(ours) <= set(C_COLUMNS)
    assert ours == [c for c in C_COLUMNS if c in ours]        # same relative order


def test_reps_carry_block_side_and_version():
    frames, _, rest, rom = _load("normal")
    reps = segment_reps(frames, rom, rest)
    assert (reps["schema_version"] == 2).all()
    assert (reps["block_id"] == "normal").all() and (reps["side"] == "right").all()
    assert reps["rep_id"].str.startswith("mock01_s1_normal_").all()


# ---- reps schema v2: block_role (issue #14) ----

def test_block_role_copied_from_frames():
    frames, _, rest, rom = _load("normal")
    for role in ("calib", "practice", "test"):
        reps = segment_reps(frames.assign(block_role=role), rom, rest)
        assert len(reps) > 0 and (reps["block_role"] == role).all()
        assert reps["is_calib"].dtype == "boolean" and (reps["is_calib"] == (role == "calib")).all()
    assert (segment_fixed(frames.assign(block_role="test"))["block_role"] == "test").all()


def test_v1_frames_without_block_role_give_missing_role(tmp_path):
    frames, _, rest, rom = _load("normal")
    assert "block_role" not in frames.columns              # the mocks are frames v1
    reps = segment_reps(frames, rom, rest)
    assert list(reps.columns) == REP_COLUMNS
    assert len(reps) > 0 and reps["block_role"].isna().all()   # unknown, never guessed
    assert reps["is_calib"].isna().all()                      # the scorer's v1 rule decides
    path = tmp_path / "reps.parquet"
    reps.to_parquet(path)
    assert pd.read_parquet(path)["block_role"].isna().all()


@pytest.mark.parametrize("bad", ["calibration", "Calib", "", None])
def test_invalid_block_role_rejected(bad):
    frames, _, rest, rom = _load("normal")
    with pytest.raises(ValueError, match="block_role must be one of"):
        segment_reps(frames.assign(block_role=bad), rom, rest)


def test_mixed_block_roles_in_one_block_rejected():
    frames, _, rest, rom = _load("normal")
    roles = np.where(np.arange(len(frames)) < len(frames) // 2, "calib", "test")
    with pytest.raises(ValueError, match="one block_role"):
        segment_reps(frames.assign(block_role=roles), rom, rest)


def test_null_session_id_is_kept():
    frames, _, rest, rom = _load("normal")
    reps = segment_reps(frames.assign(session_id=None, block_role="calib"), rom, rest)
    assert len(reps) > 0 and reps["session_id"].isna().all()


# ---- zero reps keep their angle (Adastra, PR #3 review) ----
from neuroflow.segmentation.segment import REP_COLUMNS  # noqa: E402

def _flat_v4(frames):
    """V4-like frames (theta_ht_deg all NaN) where the arm never lifts: 0 reps."""
    flat = 10 + np.random.default_rng(1).normal(0, 0.5, len(frames))
    return _v4_like(frames).assign(theta_v_deg=flat)


def test_zero_reps_keep_the_selected_angle(tmp_path):
    frames, _, _, _ = _load("normal")
    rest, rom = CALIB_V
    v4 = _flat_v4(frames)
    reps = segment_reps(v4, rom, rest, angle_col="theta_v_deg")
    assert len(reps) == 0 and reps.attrs["angle_col"] == "theta_v_deg"
    # downstream uses theta_v_deg, not the theta_ht_deg default (all NaN here)
    assert len(rep_features(v4, reps, rest, rom)) == 0
    assert rep_matrix(v4, reps, rest, rom)[0].shape[0] == 0
    with pytest.raises(ValueError, match="segmented on theta_v_deg"):
        rep_features(v4, reps, rest, rom, angle_col="theta_ht_deg")
    # the angle survives a parquet round trip
    path = tmp_path / "reps.parquet"
    reps.to_parquet(path)
    assert len(rep_features(v4, pd.read_parquet(path), rest, rom)) == 0


def test_empty_reps_without_angle_must_name_it():
    frames, _, _, _ = _load("normal")
    rest, rom = CALIB_V
    v4 = _flat_v4(frames)
    bare = pd.DataFrame(columns=REP_COLUMNS)              # 0 reps, no recorded angle
    with pytest.raises(ValueError, match="pass angle_col"):
        rep_features(v4, bare, rest, rom)
    assert len(rep_features(v4, bare, rest, rom, angle_col="theta_v_deg")) == 0


# ---- end rest must be still (G1 clips end while the arm is still coming down) ----

def test_end_uses_rest_before_rep_when_clip_ends_while_falling():
    frames, truth, rest, rom = _load("normal")
    last = truth.iloc[-1]
    # cut the clip on the last rep's way down: below the closing threshold (15 %)
    # but above the 5 % end level, like the G1 clips
    f = frames.sort_values("t_capture_ms")
    t, x = f["t_capture_ms"].to_numpy(float), f["theta_ht_deg"].to_numpy(float)
    after_peak = (t > last["t_peak_ms"]) & (x < rest + 0.10 * rom)
    cut = t[after_peak][0]
    reps = segment_reps(f[f["t_capture_ms"] <= cut], rom, rest)
    assert len(reps) == len(truth)                          # the cut rep still counts
    assert np.isnan(reps["t_end_ms"].iloc[-1])              # its end is not guessed
    assert reps["t_end_ms"].iloc[:-1].notna().all()         # the others keep theirs
    assert abs(reps["t_start_ms"].iloc[-1] - last["t_start_ms"]) <= TOLERANCE_MS


def test_still_rest_ignores_a_falling_tail():
    from neuroflow.segmentation.segment import still_rest
    t = np.arange(0, 2000, 33.0)
    falling = 25 - 10 * t / 1000                            # -10 deg/s, like G1's clip ends
    assert still_rest(falling, t, 0, len(t), t_low=30, side="after") is None
    flat = np.r_[falling[t < 1000], np.full((t >= 1000).sum(), 15.0)]
    assert still_rest(flat, t, 0, len(t), t_low=30, side="after") == pytest.approx(15.0, abs=0.5)


# ---- long tracking gaps are never bridged (issue #12) ----
from neuroflow.segmentation.segment import gap_breaks, long_gaps, smooth  # noqa: E402


def _with_gap(frames, t0, dur_ms):
    f = frames.sort_values("t_capture_ms").copy()
    t = f["t_capture_ms"]
    f.loc[(t >= t0) & (t < t0 + dur_ms), "theta_ht_deg"] = np.nan
    return f


def test_long_gaps_and_smooth_keep_long_gaps_nan():
    t = np.arange(0, 3000, 33.0)
    x = np.sin(t / 500.0)
    x[(t >= 1000) & (t < 1100)] = np.nan                  # 0.1 s: short, bridged
    x[(t >= 2000) & (t < 2500)] = np.nan                  # 0.5 s: long
    g = long_gaps(t, x)
    assert not g[(t >= 1000) & (t < 1100)].any() and g[(t >= 2000) & (t < 2500)].all()
    xs = smooth(t, x)
    assert np.isfinite(xs[(t >= 1000) & (t < 1100)]).all()
    assert np.isnan(xs[(t >= 2000) & (t < 2500)]).all()


def test_gap_on_the_rise_leaves_the_start_unknown():
    """The rep opens after the gap (peak and end measured), its start is not guessed."""
    frames, truth, rest, rom = _load("normal")
    r = truth.iloc[4]
    t0 = (r["t_start_ms"] + r["t_peak_ms"]) / 2 - 300
    reps = segment_reps(_with_gap(frames, t0, 600), rom, rest)
    assert len(reps) == len(truth) and reps.attrs["dropped_gap_reps"] == 0
    assert np.isnan(reps["t_start_ms"].iloc[4])
    assert abs(reps["t_end_ms"].iloc[4] - r["t_end_ms"]) <= TOLERANCE_MS
    for c in ("t_start_ms", "t_peak_ms", "t_end_ms"):
        assert not reps[c].between(t0, t0 + 600).any()


@pytest.mark.parametrize("where", ["peak", "fall"])
def test_rep_spanning_a_long_gap_is_not_reported(where):
    """A gap inside the detected rep (peak or way down not measured): the rep is
    left out and counted in reps.attrs["dropped_gap_reps"]."""
    frames, truth, rest, rom = _load("normal")
    k = 4
    r = truth.iloc[k]
    t0 = {"peak": r["t_peak_ms"] - 300,
          "fall": (r["t_peak_ms"] + r["t_end_ms"]) / 2 - 300}[where]
    reps = segment_reps(_with_gap(frames, t0, 600), rom, rest)
    assert len(reps) == len(truth) - 1 and reps.attrs["dropped_gap_reps"] == 1
    others = truth.drop(index=k).reset_index(drop=True)
    assert np.allclose(reps["t_start_ms"], others["t_start_ms"], atol=TOLERANCE_MS)
    # no boundary or peak inside the gap
    for c in ("t_start_ms", "t_peak_ms", "t_end_ms"):
        assert not reps[c].between(t0, t0 + 600).any()


def test_gap_at_rest_keeps_every_rep():
    frames, truth, rest, rom = _load("normal")
    mid = (truth["t_end_ms"].iloc[3] + truth["t_start_ms"].iloc[4]) / 2   # rest between reps
    reps = segment_reps(_with_gap(frames, mid - 150, 300), rom, rest)
    assert len(reps) == len(truth) and reps.attrs["dropped_gap_reps"] == 0
    known = reps["t_end_ms"].notna()
    assert np.allclose(reps.loc[known, "t_end_ms"], truth.loc[known, "t_end_ms"], atol=TOLERANCE_MS)


# ---- gaps measured on real timestamps (PR #15 review) ----

def test_irregular_timing_gap_is_measured_between_valid_samples():
    """Adastra's case: one missing sample at 165 ms between valid samples at 132 and
    500 ms. A median frame period would call it 33 ms long; it is 368 ms."""
    t = np.r_[np.arange(0, 166, 33.0), np.arange(500, 1500, 33.0)]
    x = 10.0 + 0.1 * t                                    # 26.5 deg at 165 ms if interpolated
    x[t == 165] = np.nan
    assert long_gaps(t, x)[t == 165].all()
    assert list(gap_breaks(t, x)) == [int(np.flatnonzero(t == 500)[0])]
    xs = smooth(t, x)
    assert np.isnan(xs[t == 165]).all()                  # nothing invented in the 368 ms
    assert np.isfinite(xs[t != 165]).all()


def test_short_gap_with_regular_timing_is_still_bridged():
    t = np.arange(0, 1500, 33.0)
    x = np.sin(t / 300.0)
    x[(t > 600) & (t < 700)] = np.nan                     # valid samples 132 ms apart
    assert not long_gaps(t, x).any() and len(gap_breaks(t, x)) == 0
    assert np.isfinite(smooth(t, x)).all()


def test_jump_in_capture_time_without_missing_rows_cuts_the_signal():
    t = np.r_[np.arange(0, 1000, 33.0), np.arange(1400, 2400, 33.0)]   # 400+ ms dropped
    x = np.sin(t / 300.0)
    assert not long_gaps(t, x).any()                     # no NaN rows ...
    assert list(gap_breaks(t, x)) == [int(np.flatnonzero(t == 1400)[0])]   # ... but a break
    left = t < 1000
    xs = smooth(t, x)
    ref = smooth(t[left], x[left])                        # left piece smoothed on its own
    np.testing.assert_allclose(xs[left], ref)


def test_missing_frames_at_the_clip_edges_are_not_extrapolated():
    t = np.arange(0, 1500, 33.0)
    x = np.sin(t / 300.0)
    x[:3] = np.nan                                        # tracking starts late
    x[-2:] = np.nan                                       # and stops early
    g = long_gaps(t, x)
    assert g[:3].all() and g[-2:].all() and not g[3:-2].any()
    xs = smooth(t, x)
    assert np.isnan(xs[:3]).all() and np.isnan(xs[-2:]).all() and np.isfinite(xs[3:-2]).all()


def _drop_rows(frames, t0, dur_ms):
    """Remove the frames in [t0, t0 + dur) entirely: a jump in capture time."""
    f = frames.sort_values("t_capture_ms")
    t = f["t_capture_ms"]
    return f[~((t >= t0) & (t < t0 + dur_ms))].copy()


def test_time_jump_inside_a_rep_drops_it():
    frames, truth, rest, rom = _load("normal")
    r = truth.iloc[4]
    t0 = r["t_peak_ms"] - 200
    reps = segment_reps(_drop_rows(frames, t0, 400), rom, rest)
    assert len(reps) == len(truth) - 1 and reps.attrs["dropped_gap_reps"] == 1
    for c in ("t_start_ms", "t_peak_ms", "t_end_ms"):
        assert not reps[c].between(t0, t0 + 400).any()


def test_boundary_next_to_a_long_gap_is_unknown_not_placed_in_it():
    """Missing samples just before a rep's start, with irregular timing: the start
    is not placed inside the unobserved interval."""
    frames, truth, rest, rom = _load("normal")
    r = truth.iloc[4]
    t0 = r["t_start_ms"] - 250
    f = _drop_rows(frames, t0, 150)                       # a 150 ms jump ...
    tt = f["t_capture_ms"]
    f.loc[(tt >= t0 + 150) & (tt < t0 + 230), "theta_ht_deg"] = np.nan   # ... then NaN: > 0.2 s
    reps = segment_reps(f, rom, rest)
    assert len(reps) == len(truth)
    s = reps["t_start_ms"].iloc[4]
    assert np.isnan(s) or s >= t0 + 230


def test_short_gap_inside_a_rep_is_bridged():
    frames, truth, rest, rom = _load("normal")
    r = truth.iloc[4]
    reps = segment_reps(_with_gap(frames, r["t_peak_ms"] - 50, 100), rom, rest)
    assert len(reps) == len(truth) and reps.attrs["dropped_gap_reps"] == 0


# ---- calibration with long invalid stretches (PR #15 review) ----
from neuroflow.segmentation.segment import CALIB_MIN_REPS, calibrate  # noqa: E402


def _calib_gap(frames, frac, dur_ms):
    f = frames.sort_values("t_capture_ms").copy()
    t = f["t_capture_ms"]
    t0 = t.min() + frac * (t.max() - t.min())
    f.loc[(t >= t0) & (t < t0 + dur_ms), "theta_ht_deg"] = np.nan
    return f


def test_calibration_ignores_a_long_gap_and_matches_the_clean_block():
    frames, _, _, _ = _load("normal")
    rest, rom = calibrate(frames)
    rest_g, rom_g = calibrate(_calib_gap(frames, 0.4, 600))   # one rep lost to the gap
    assert np.isfinite(rest_g) and np.isfinite(rom_g)
    assert rest_g == pytest.approx(rest, abs=0.5) and rom_g == pytest.approx(rom, abs=2.0)


def test_calibration_with_too_few_measured_reps_raises_and_says_why():
    frames, _, _, _ = _load("normal")
    f = frames.sort_values("t_capture_ms").copy()
    t = f["t_capture_ms"]
    keep_until = t.min() + 0.18 * (t.max() - t.min())         # about 2 reps measured
    f.loc[t > keep_until, "theta_ht_deg"] = np.nan
    with pytest.raises(ValueError, match=f"needs {CALIB_MIN_REPS}"):
        calibrate(f)


# ---- frames schema v2 (PR #18): the frames' angle_col tag picks the angle ----

def _tagged(frames, tag="theta_v_deg"):
    return _v4_like(frames).assign(angle_col=tag)


def test_frames_angle_tag_is_used_without_an_argument():
    frames, truth, _, _ = _load("normal")
    rest, rom = CALIB_V
    reps = segment_reps(_tagged(frames), rom, rest)            # no angle_col passed
    ok, n, _ = validate(frames, truth, reps=reps)
    assert ok and n == len(truth)
    assert (reps["angle_col"] == "theta_v_deg").all()
    assert calibrate(_tagged(frames)) == calibrate(_v4_like(frames), angle_col="theta_v_deg")


def test_frames_angle_tag_refuses_another_angle():
    frames, _, _, _ = _load("normal")
    rest, rom = CALIB_V
    with pytest.raises(ValueError, match="measured theta_v_deg, not theta_ht_deg"):
        segment_reps(_tagged(frames), rom, rest, angle_col="theta_ht_deg")
    with pytest.raises(ValueError, match="measured"):
        calibrate(_tagged(frames), angle_col="theta_ht_deg")


def test_frames_angle_tag_must_be_complete_and_constant():
    frames, _, _, _ = _load("normal")
    rest, rom = CALIB_V
    mixed = _tagged(frames)
    mixed.loc[mixed.index[:10], "angle_col"] = "theta_ht_deg"
    with pytest.raises(ValueError, match="one angle_col"):
        segment_reps(mixed, rom, rest)
    holes = _tagged(frames).astype({"angle_col": object})
    holes.loc[holes.index[:3], "angle_col"] = None
    with pytest.raises(ValueError, match="3 frames without angle_col"):
        segment_reps(holes, rom, rest)


def test_rep_features_refuse_frames_tagged_with_another_angle():
    from neuroflow.segmentation.features import rep_features
    frames, _, _, _ = _load("normal")
    rest, rom = CALIB_V
    reps = segment_reps(_v4_like(frames), rom, rest, angle_col="theta_v_deg")
    with pytest.raises(ValueError, match="measured theta_ht_deg"):
        rep_features(frames.assign(angle_col="theta_ht_deg"), reps, rest, rom)


# ---- capture times must be finite and distinct (PR #15 review, direct consumers) ----

@pytest.mark.parametrize("bad, msg", [(np.nan, "non-finite"), (np.inf, "non-finite"),
                                      ("dup", "repeat the previous")])
def test_bad_capture_times_raise(bad, msg):
    frames, _, _, _ = _load("normal")
    rest, rom = CALIB_V
    f = frames.astype({"t_capture_ms": float})
    f.loc[f.index[100], "t_capture_ms"] = f["t_capture_ms"].iloc[99] if bad == "dup" else bad
    for call in (lambda: segment_reps(f, rom, rest, angle_col="theta_v_deg"),
                 lambda: calibrate(f, angle_col="theta_v_deg")):
        with pytest.raises(ValueError, match=msg):
            call()
