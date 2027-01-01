import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

import ppg
import video

STEADY = np.arange(0.5, 60, 0.8)  # 75 per minute


def make(beats, seconds, height=3, noise=0, brightness=188):
    t = np.arange(0, seconds, 1 / 30)
    red = brightness + noise * np.random.default_rng(0).normal(size=len(t))
    for beat in beats:
        red -= height * np.exp(-((t - beat) / 0.1) ** 2)
    return ppg.Recording(t, np.column_stack([red, 0 * t, 0 * t + 10]))


def test_reads_time_and_colour(tmp_path):
    path = str(tmp_path / "red.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for _ in range(60):
        writer.write(np.full((48, 64, 3), (10, 0, 190), np.uint8))  # BGR
    writer.release()
    t, rgb = video.read_video(path)
    assert len(t) == 60 and abs(np.median(np.diff(t)) - 1 / 30) < 0.001
    assert np.allclose(rgb.mean(axis=0), [190, 0, 10], atol=6)


def test_damaged_file(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"not a video")
    with pytest.raises(ValueError, match="cannot be read"):
        video.read_video(str(path))


def test_heart_rate_of_steady_beats():
    assert all(abs(rate - 75) < 1 for _, rate in make(STEADY, 60).answers())


def test_finds_the_peak_and_the_low_point_of_every_pulse():
    recording = make(STEADY, 60)
    peaks, lows = recording.peaks / ppg.FS, recording.lows / ppg.FS
    assert len(peaks) == len(lows) == len(recording.beats)
    distance = [np.abs(STEADY - peak).min() for peak in peaks[1:-1]]
    assert max(distance) < 0.03
    assert (lows[1:-1] < peaks[1:-1]).all()


def test_missed_beat_is_not_counted():
    recording = make(np.delete(STEADY, 30), 60)
    long = recording.gaps > 1.4
    assert long.sum() == 1 and not recording.counted[long].any()
    assert recording.counted[~long].mean() > 0.9


def test_irregular_beats_are_kept():
    beats = np.cumsum(np.random.default_rng(0).uniform(0.7, 1.0, 65))
    assert make(beats, 50).counted[1:-1].mean() > 0.95


def test_short_disturbance_still_gives_a_number():
    t = np.arange(0, 10.1, 1 / 30)
    red = 188 - 3 * sum(np.exp(-((t - beat) / 0.1) ** 2) for beat in STEADY)
    red[120:180] += np.random.default_rng(0).normal(0, 2, 60)
    (_, rate), = ppg.Recording(t, np.column_stack([red, 0 * t, 0 * t])).answers()
    assert abs(rate - 75) < 3


def test_no_number_when_the_two_methods_disagree():
    beats = np.cumsum(np.tile([0.65, 0.65, 0.95], 27))  # the typical gap says 92, the average rhythm 80
    assert all(rate is None for _, rate in make(beats, 60).answers())


def test_noise_gives_no_number():
    assert all(rate is None for _, rate in make([], 30, noise=1).answers())


def test_warns_when_the_picture_is_not_red():
    t = np.arange(0, 30, 1 / 30)
    grey = 120 + 30 * np.sin(2 * np.pi * 1.3 * t)
    assert not ppg.Recording(t, np.column_stack([grey, grey, grey])).is_red
    assert make(STEADY, 30).is_red


def test_too_bright_gives_no_number():
    assert all(rate is None for _, rate in make(STEADY, 30, brightness=254).answers())


def test_repeated_frame_times_are_skipped():
    t = np.arange(0, 20, 1 / 30)
    t[100], t[500] = t[99], t[490]
    recording = ppg.Recording(t, np.column_stack([188 - 3 * np.sin(2 * np.pi * t), 0 * t, 0 * t]))
    assert all(abs(rate - 60) < 1 for _, rate in recording.answers())


def test_two_frames_at_almost_the_same_time_make_no_spike():
    t = np.arange(0, 20, 1 / 30)
    t[1] = t[2] - 0.0001
    red = 188 - 3 * np.sin(2 * np.pi * np.arange(len(t)) / 30)
    recording = ppg.Recording(t, np.column_stack([red, 0 * t, 0 * t]))
    assert 184 < recording.red.min() and recording.red.max() < 192


def test_short_video():
    with pytest.raises(ValueError, match="at least 10 seconds"):
        make(STEADY, 8)


def test_features_of_known_pulses():
    features = make(STEADY, 60).features()
    assert abs(features["heart rate (bpm)"] - 75) < 1
    assert abs(features["gap between beats (ms)"] - 800) < 10
    assert features["variation of the gaps (%)"] < 3
    assert features["signal quality (%)"] > 90


def test_harder_pressing_changes_the_height_but_not_the_heart_rate():
    soft, hard = make(STEADY, 60, height=3).features(), make(STEADY, 60, height=9).features()
    assert abs(hard["pulse height"] / soft["pulse height"] - 3) < 0.1
    assert abs(hard["heart rate (bpm)"] - soft["heart rate (bpm)"]) < 0.5


def test_bad_signal_has_a_quality_but_no_other_feature():
    features = make([], 30, noise=1).features()
    assert features.pop("signal quality (%)") < 70
    assert set(features.values()) == {None}


def test_dashboard_shows_the_example():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    assert not app.exception
    assert 65 <= float(app.metric[0].value.split()[0]) <= 80


def test_dashboard_reads_an_uploaded_video(tmp_path):
    path = tmp_path / "pulse.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (64, 48))
    for i in range(360):
        red = 180 + 10 * np.sin(2 * np.pi * 1.5 * i / 30)  # 90 per minute, the example has 72
        writer.write(np.full((48, 64, 3), (10, 0, red), np.uint8))
    writer.release()
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.file_uploader[0].set_value(("pulse.avi", path.read_bytes(), "video/avi")).run()
    assert not app.exception
    assert abs(float(app.metric[0].value.split()[0]) - 90) < 2


def test_dashboard_shows_only_an_error_for_a_damaged_upload():
    app = AppTest.from_file("app.py", default_timeout=60).run()
    app.file_uploader[0].set_value(("broken.mp4", b"not a video", "video/mp4")).run()
    assert "cannot be read" in app.error[0].value
    assert not app.metric and not app.exception
