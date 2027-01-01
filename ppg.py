"""Turn the colour signal of a finger video into pulses, signal quality and heart rate."""
import numpy as np
from scipy import signal
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import percentile_filter

FS = 125  # samples per second
BEFORE, AFTER = int(0.15 * FS), int(0.3 * FS)

# Limits, chosen on my own videos, 46 open finger videos (Figshare) and, for MIN_RED, the open BUT PPG data
MIN_RED = 2
MIN_SIMILARITY = 0.9
MIN_RATIO, MAX_RATIO = 0.4, 2.5
MIN_HEIGHT = 1.0  # brightness steps
MAX_BRIGHTNESS = 250
MIN_GAP, MAX_GAP = 0.6, 1.5
MIN_COVERED = 0.5
MAX_DIFFERENCE = 5  # beats per minute


class Recording:
    """One finger video: the PPG signal, its beats and which of them are good."""

    def __init__(self, t, rgb):
        forward = np.append(True, t[1:] > np.maximum.accumulate(t)[:-1])  # some videos repeat a frame time
        t, red, green = t[forward], rgb[forward, 0], rgb[forward, 1]
        if len(t) < 2 or t[-1] - t[0] < 9.9:
            raise ValueError("The video must be at least 10 seconds long.")
        self.is_red = red.mean() > MIN_RED * green.mean()
        self.time = np.arange(0, t[-1] - t[0], 1 / FS)
        self.red = PchipInterpolator(t - t[0], red)(self.time)  # a cubic spline can overshoot
        self.ppg = bandpass(-self.red, 0.5, 8)  # more blood makes the picture darker
        self.beats = find_beats(self.ppg)
        self.lows, self.peaks = find_lows_and_peaks(self.ppg, self.beats)
        self.heights, self.good = check_pulses(self.ppg, self.beats)
        self.gaps = np.diff(self.beats) / FS
        self.gap_times = (self.beats[1:] + self.beats[:-1]) / 2 / FS
        self.counted = check_gaps(self.gaps, self.good[1:] & self.good[:-1])

    def heart_rate(self, start, stop):
        """Beats per minute, or None if the signal is bad or the gaps and the frequency disagree."""
        inside = (self.gap_times >= start) & (self.gap_times < stop)
        part = (self.time >= start) & (self.time < stop)
        covered = self.gaps[inside & self.counted].sum() / (stop - start)
        if covered < MIN_COVERED or self.red[part].mean() > MAX_BRIGHTNESS:
            return None
        rate = 60 / np.median(self.gaps[inside])
        return rate if abs(rate - strongest_frequency(self.ppg[part])) <= MAX_DIFFERENCE else None

    def answers(self):
        """Start and heart rate of every 10 s part."""
        starts = np.arange(0, self.time[-1] - 9.8, 10)
        return [(start, self.heart_rate(start, start + 10)) for start in starts]

    def features(self):
        rates = [rate for _, rate in self.answers() if rate is not None]
        gaps = self.gaps[self.counted]
        quality = min(100 * gaps.sum() / self.time[-1], 100)
        names = ["heart rate (bpm)", "gap between beats (ms)", "variation of the gaps (%)",
                 "pulse height", "rise time (ms)", "pulse width (ms)"]
        values = [None] * len(names)
        if rates:
            rise, width = self.pulse_times()
            values = [np.median(rates), 1000 * np.median(gaps), 100 * gaps.std() / gaps.mean(),
                      np.median(self.heights[self.good]), rise, width]
        return {**dict(zip(names, values)), "signal quality (%)": quality}

    def pulse_times(self):
        """Rise time and width at half height in ms."""
        widths = []
        for i in np.flatnonzero(self.good[:-1]):
            low, peak = self.lows[i], self.peaks[i]
            half = (self.ppg[low] + self.ppg[peak]) / 2
            up = low + np.argmax(self.ppg[low:peak] >= half)
            below = np.flatnonzero(self.ppg[peak:self.beats[i + 1]] < half)
            if len(below):
                widths.append(peak + below[0] - up)
        rises = (self.peaks - self.lows)[self.good]
        return 1000 * np.median(rises) / FS, 1000 * np.median(widths) / FS


def bandpass(x, low, high):
    sos = signal.butter(2, [low, high], "bandpass", fs=FS, output="sos")
    return signal.sosfiltfilt(sos, x)


def strongest_frequency(ppg):
    frequency, power = signal.periodogram(ppg, FS, window="hann", nfft=2 ** 14)
    rhythm = (frequency >= 40 / 60) & (frequency <= 200 / 60)
    return 60 * frequency[rhythm][np.argmax(power[rhythm])]


def find_beats(ppg):
    """Position of the steepest rise of every pulse. It is sharper than the peak, which is often flat."""
    slope = np.gradient(ppg)
    strong = percentile_filter(slope, 98, size=6 * FS)
    return signal.find_peaks(slope, height=0.3 * strong, distance=int(0.3 * FS))[0]


def find_lows_and_peaks(ppg, beats):
    lows, peaks = [], []
    for beat, next_beat in zip(beats, np.append(beats[1:], len(ppg))):
        start = max(beat - int(0.3 * FS), 0)
        lows.append(start + np.argmin(ppg[start:beat + 1]))
        peaks.append(beat + np.argmax(ppg[beat:min(beat + int(0.4 * FS), next_beat)]))
    return np.array(lows, int), np.array(peaks, int)


def check_pulses(ppg, beats):
    """Height of every pulse, and whether it looks like the 10 pulses before and after it."""
    heights, good = np.zeros(len(beats)), np.zeros(len(beats), bool)
    complete = np.flatnonzero((beats >= BEFORE) & (beats + AFTER <= len(ppg)))
    if len(complete) == 0:
        return heights, good
    pulses = np.array([ppg[beats[i] - BEFORE:beats[i] + AFTER] for i in complete])
    heights[complete] = np.ptp(pulses, axis=1)
    shapes = (pulses - pulses.mean(axis=1, keepdims=True)) / pulses.std(axis=1, keepdims=True)
    for k, i in enumerate(complete):
        near = slice(max(k - 10, 0), k + 11)
        similarity = np.corrcoef(shapes[k], np.median(shapes[near], axis=0))[0, 1]
        ratio = heights[i] / np.median(heights[complete][near])
        good[i] = similarity >= MIN_SIMILARITY and MIN_RATIO <= ratio <= MAX_RATIO and heights[i] >= MIN_HEIGHT
    return heights, good


def check_gaps(gaps, both_good):
    """A missed beat makes a gap twice as long as the gaps nearby, so it is not counted."""
    counted = np.zeros(len(gaps), bool)
    for i in np.flatnonzero(both_good):
        near = slice(max(i - 5, 0), i + 6)
        typical = gaps[near][both_good[near]]
        counted[i] = len(typical) >= 3 and MIN_GAP <= gaps[i] / np.median(typical) <= MAX_GAP
    return counted
