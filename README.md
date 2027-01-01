# Heart rate from a finger video

Put a finger on the phone camera with the flash on and record a video. This project turns the small colour changes into a pulse signal (PPG) and a heart rate. If the signal is bad, it says "not measured" instead of guessing.

This is a signal processing project, not a medical device.

![Dashboard with a recording in which I press and then move the finger](figures/dashboard.png)

In this recording I press harder from 12 to 32 s and move the finger from 33 to 48 s. Blue points are the peaks, green points the low points. The grey part has no answer because the signal is too disturbed.

## Main result

I compared the heart rate with pulse oximeters in two open data sets, in parts of 10 seconds:

| Data set | People | Parts with an answer | Answers within 5 bpm | Average error |
|---|---|---|---|---|
| [Oximetry study](https://github.com/ubicomplab/oximetry-phone-cam-data) | 6 | 877 of 1206 (73 %) | 95 % | 1.9 bpm |
| [MTHS](https://github.com/MahdiFarvardin/MEDVSE) | 62 | 80 of 447 (18 %) | 90 % | 2.5 bpm |

![Heart rate from the video against the pulse oximeter](figures/open_data.png)

**What I learned:** when the program gives an answer, it is mostly right, but it does not always give one. In MTHS the picture is almost completely bright, so the pulses are very small and most parts are rejected.

## How it works

![Raw and filtered signal of three recordings](figures/signals.png)

Red is the raw signal, blue the filtered one. In the second recording I disturbed the signal on purpose. The notebook [from_video_to_heart_rate.ipynb](from_video_to_heart_rate.ipynb) goes through all steps with figures.

1. **Video:** the average red, green and blue of every frame. Red is used for the pulse.
2. **Filter:** 0.5 to 8 Hz, forwards and backwards, so the beats stay where they are in time. This also removes slow changes.
3. **Beats:** the steepest rise, the peak and the low point of every pulse. I measure the time between the beats at the steepest rise, because the top of the pulse is flat and the peak jumps more.
4. **Quality:** a pulse must look like the pulses around it. A gap between two beats must be similar to the gaps around it, so a missed beat is not counted.
5. **Heart rate:** two methods, the typical gap between the beats and the strongest frequency. There is an answer only if they differ by 5 bpm or less and at least half of the 10 seconds is good.

The dashboard also shows the pulse height, rise time and width. They depend on how hard the finger presses: in the recording above, pressing makes the pulses almost 4 times higher while the heart rate stays the same. So they describe the signal, not the health of a person.

## Limits

- I chose the limits with my own test videos and 46 open [finger videos](https://doi.org/10.6084/m9.figshare.17052410.v2). There the program answers for 29 videos and 23 are within 5 bpm of the reference.
- I fixed the heart rate rule before I used the two data sets in the table. One thing changed after the oximetry study: the program refused all 12 recordings because the picture was not red. Now it only shows a warning.
- The two data sets contain colour signals made from videos, so they test the signal part. I tested the video reader with the 46 finger videos and my own videos.
- In the oximetry study the oxygen level was lowered on purpose. One of the 6 people got no answer at all. In MTHS only 17 of 62 people got an answer.
- Something else that moves in a regular rhythm in front of the camera can also give a number. The warning about the colour helps, but it is not a safe check.
- An irregular heart rhythm will often give "not measured", because the two methods do not agree. The program does not look for heart rhythm problems.
- 30 frames per second are enough for the heart rate but coarse for the rise time.

## Run it

Made with Python 3.12.

```
pip install -r requirements.txt
streamlit run app.py
```

Four example recordings are included. For your own video: press lightly, hold still and record about one minute. 720p is enough, a 4K video takes longer to read than to record.

`pytest` runs small tests with made-up signals. To repeat the comparison:

```
git clone https://github.com/ubicomplab/oximetry-phone-cam-data data/oximetry
git clone https://github.com/MahdiFarvardin/MEDVSE data/mths
python open_data.py
```

## Files

- `video.py`: video to colour signal
- `ppg.py`: pulses, quality, heart rate (class `Recording`)
- `app.py`: dashboard
- `from_video_to_heart_rate.ipynb`: all steps with figures
- `open_data.py`: comparison with the pulse oximeters

## Data

The examples in `data` are my own recordings, only the average colour of every frame. The open data are not in this repository.

- Hoffman et al. (2022), Smartphone camera oximetry in an induced hypoxemia study. [doi:10.1038/s41746-022-00665-y](https://doi.org/10.1038/s41746-022-00665-y), data with MIT license
- Samavati et al. (2022), Efficient deep learning-based estimation of the vital signs on smartphones. [arXiv:2204.08989](https://arxiv.org/abs/2204.08989), data with CC BY-NC-ND license
- Ayesha (2021), Fingertip Videos for Heart Rate estimation. [doi:10.6084/m9.figshare.17052410.v2](https://doi.org/10.6084/m9.figshare.17052410.v2)

The code has the MIT license.
