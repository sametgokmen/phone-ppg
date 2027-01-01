import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

from ppg import Recording
from video import read_video

EXAMPLES = {
    "Finger at rest": "data/person_a_calm.npz",
    "Pressing and moving": "data/person_a_press_and_move.npz",
    "Disturbed on purpose": "data/person_a_disturbed.npz",
    "Fast pulse, then pressing": "data/person_a_fast_then_press.npz",
}
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#666666"


def read_upload(upload):
    """OpenCV needs a file on disk."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / ("video" + Path(upload.name).suffix)
        path.write_bytes(upload.getbuffer())
        return read_video(str(path))


def draw(recording):
    figure, (raw, top, middle, bottom) = plt.subplots(4, 1, figsize=(12, 8), sharex=True, height_ratios=[2, 3, 2, 1])
    good, peaks, lows, ppg = recording.good, recording.peaks, recording.lows, recording.ppg
    raw.plot(recording.time, recording.red, color="#d63031", linewidth=0.9)
    raw.set(title="Raw signal: red brightness of the video (0 to 255)", ylabel="brightness")

    top.plot(recording.time, ppg, color=GREY, linewidth=0.9)
    top.plot(recording.time[peaks[good]], ppg[peaks[good]], "o", color=BLUE, markersize=4, label="peak")
    top.plot(recording.time[lows[good]], ppg[lows[good]], "o", color=GREEN, markersize=3, label="low point")
    top.plot(recording.time[peaks[~good]], ppg[peaks[~good]], "x", color=ORANGE, label="rejected pulse")
    limit = 1.5 * np.percentile(np.abs(ppg), 98) + 0.1
    top.set(title="PPG: turned upside down and filtered (0.5 to 8 Hz)", ylabel="brightness change", ylim=(-limit, limit))

    counted = recording.counted
    middle.plot(recording.gap_times[counted], recording.gaps[counted], "o", color=BLUE, markersize=4, label="counted")
    middle.plot(recording.gap_times[~counted], recording.gaps[~counted], "x", color=ORANGE, label="not counted")
    middle.set(title="Time between the beats", ylabel="seconds", ylim=(0, 2))

    for start, rate in recording.answers():
        bottom.axvspan(start + 0.1, start + 9.9, color=GREY if rate is None else GREEN, alpha=0.3)
        bottom.text(start + 5, 0.5, "-" if rate is None else f"{rate:.0f}", ha="center", va="center")
    bottom.set(title="Heart rate of every 10 s (- = not measured)", xlabel="seconds", yticks=[], ylim=(0, 1),
               xlim=(0, recording.time[-1]))
    top.legend(loc="upper right", ncols=3)
    middle.legend(loc="upper right", ncols=2)
    return figure


def show(recording):
    if not recording.is_red:
        st.warning("The picture is not red. Is the finger on the camera and the flash? If not, ignore the result.")
    features = recording.features()
    rate = features["heart rate (bpm)"]
    answers = [answer for _, answer in recording.answers()]
    left, centre, right = st.columns(3)
    left.metric("Heart rate", "Not measured" if rate is None else f"{rate:.0f} bpm")
    centre.metric("Signal quality", f"{features['signal quality (%)']:.0f} %")
    right.metric("Measured parts", f"{sum(answer is not None for answer in answers)} of {len(answers)}")

    figure = draw(recording)
    st.pyplot(figure)
    plt.close(figure)

    values = ["-" if value is None else f"{value:.1f}" for value in features.values()]
    st.table({"feature": list(features), "value": values})
    st.caption("Pulse height, width and rise time depend on how hard the finger presses. "
               "Do not compare them between people.")


plt.style.use("style.mplstyle")
st.set_page_config(page_title="Heart rate from a finger video", layout="wide")
st.title("Heart rate from a finger video")
st.write("Cover the camera and the flash with one finger, press lightly and hold still for a minute. "
         "This is a signal processing project, not a medical device.")

upload = st.file_uploader("Finger video", type=["mp4", "mov", "avi"])
page = st.empty()  # clears the old result while a new video is read
try:
    if upload is not None:
        with page, st.spinner("Reading the video. A 4K video can take longer than its own length."):
            recording = Recording(*read_upload(upload))
    with page.container():
        if upload is None:
            example = np.load(EXAMPLES[st.selectbox("or an example", list(EXAMPLES))])
            recording = Recording(example["t"], example["rgb"])
        show(recording)
except ValueError as error:
    page.error(str(error))
