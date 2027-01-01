"""Turn a finger video into a colour signal."""
import cv2
import numpy as np


def read_video(path):
    """Time in seconds and average red, green and blue (0 to 255) of every frame."""
    video = cv2.VideoCapture(path)
    times, colours = [], []
    while True:
        ok, frame = video.read()
        if not ok:
            break
        times.append(video.get(cv2.CAP_PROP_POS_MSEC) / 1000)
        small = frame[::8, ::8]
        colours.append(small.reshape(-1, 3).mean(axis=0)[::-1])  # BGR to RGB
    video.release()
    if not times:
        raise ValueError("This file cannot be read as a video.")
    return np.array(times), np.array(colours)
