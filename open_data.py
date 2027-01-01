"""Compare the heart rate with pulse oximeters in two open data sets. Download them first:

git clone https://github.com/ubicomplab/oximetry-phone-cam-data data/oximetry
git clone https://github.com/MahdiFarvardin/MEDVSE data/mths
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ppg import Recording


def load_oximetry():
    """The reference is the median of four pulse oximeters."""
    folder = Path("data/oximetry/data")
    for file in sorted(folder.glob("ppg-csv/*/*.csv")):
        table = pd.read_csv(folder / "gt" / file.name)[["Pulse 1", "Pulse 2", "Pulse 4", "Pulse 5"]]
        pulse = table.apply(pd.to_numeric, errors="coerce")
        yield file.stem, pd.read_csv(file).to_numpy(), pulse.where(pulse >= 30).median(axis=1).to_numpy()


def load_mths():
    for file in sorted(Path("data/mths/MTHS/Data").glob("signal_*.npy")):
        label = np.load(file.with_name(file.name.replace("signal", "label")))
        yield file.stem, np.load(file), label[:, 0]


def compare(recordings):
    rows = []
    for person, rgb, pulse in recordings:
        for start, rate in Recording(np.arange(len(rgb)) / 30, rgb).answers():
            reference = np.nanmedian(pulse[int(start):int(start) + 10])
            rows.append((person, np.nan if rate is None else rate, reference))
    return pd.DataFrame(rows, columns=["person", "video", "oximeter"])


if __name__ == "__main__":
    plt.style.use("style.mplstyle")
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.8), sharex=True, sharey=True)
    for axis, name, recordings in [(axes[0], "Oximetry study", load_oximetry()), (axes[1], "MTHS", load_mths())]:
        table = compare(recordings)
        answers = table.dropna()
        error = (answers["video"] - answers["oximeter"]).abs()
        print(f"{name}: answer for {len(answers)} of {len(table)} parts and "
              f"{answers['person'].nunique()} of {table['person'].nunique()} people, "
              f"{100 * np.mean(error <= 5):.0f} % within 5 bpm, average error {error.mean():.1f} bpm")
        line = np.array([40, 120])
        axis.fill_between(line, line - 5, line + 5, color="#e8e8e8", label="within 5 bpm")
        axis.plot(answers["oximeter"], answers["video"], "o", markersize=3, alpha=0.4)
        axis.set(title=f"{name}: answer for {100 * len(answers) / len(table):.0f} % of the parts",
                 xlabel="pulse oximeter (bpm)")
    axes[0].set_ylabel("finger video (bpm)")
    axes[0].legend()
    Path("figures").mkdir(exist_ok=True)
    figure.savefig("figures/open_data.png")
