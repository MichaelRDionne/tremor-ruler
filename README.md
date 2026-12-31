# tremor-ruler

Measure a hand tremor from a smartphone video. Prop up a phone, put a US
quarter in the frame as the ruler, and get back the tremor's speed (frequency
in Hz) and an estimate of its size in millimeters.

Built by a psychiatric nurse practitioner who kept writing "tremor noted,
stable" in charts and wanted a number instead. Different tremors shake at
different speeds: drug-induced tremor, lithium tremor, parkinsonism, and
essential tremor each live in their own overlapping frequency bands, so
telling a "4.5 Hz rest tremor" from a "9 Hz postural tremor" changes the
clinical picture. Eyeballing can't make that call reliably. A phone video
plus signal processing can.

## How it works

```
video (>=30 fps, >=5 s, coin in frame)
  └─ MediaPipe Hands → index-fingertip pixel trajectory per frame
       └─ detrend → band-pass 2–14 Hz → Welch PSD → dominant peak (Hz)
       └─ Hough-circle coin detection → px/mm scale → peak-to-peak amplitude (mm)
       └─ QC gates at every step → named refusal instead of a fake number
```

- **Experimental measurement scope — frequency (`Hz`) vs. method.** The ±0.4 Hz
  accelerometry-validated figure often cited for smartphone-video tremor analysis comes
  from Williams et al. (2021, *Mov Disord Clin Pract* 8:69–75, DOI 10.1002/mdc3.13119),
  who tracked **optical flow over a manually-drawn bounding box** — not landmark points.
  This tool's MediaPipe fingertip-landmark pipeline has not been separately validated
  against accelerometry here. A MediaPipe-specific validation does exist (*Scientific
  Reports*, 2025, DOI 10.1038/s41598-025-97252-4): comparing MediaPipe and Apple Vision
  hand-tracking against motion capture, accelerometry, and clinical ratings in tremor
  patients, it found accurate frequency recovery but amplitude estimation not yet
  accurate enough for clinical use — the same frequency/amplitude split this tool assumes.
- **Amplitude (`mm`) is experimental and unvalidated here**, and only reported when a scale reference
  (the quarter, 24.26 mm) is in frame — pixel displacement is meaningless
  across videos otherwise. Calibration assumes the coin lies in the hand's plane;
  the README calls this out because the tool refuses to pretend otherwise.

## Intended use

- Research and engineering exploration of local, refusal-gated movement signal processing.
- **Not a medical device**, not FDA-cleared, and **not** intended for diagnosis, screening, treatment monitoring, or clinical decision-making.
- All processing runs locally after caching the MediaPipe hand-landmark model; video of a person's hand is identifying media and should not be sent to non-BAA APIs or committed to version control.

## The refusal philosophy

The most important design decision: **when the footage can't support a number,
the tool says so and names the reason** — short clip, tracking dropout, frame
rate below the Nyquist requirement for the band, or movement that is real but
not rhythmic. A research measurement tool that silently degrades into guesswork
is worse than no tool. Every refusal path is unit-tested.

```
$ python analyze_clip.py clip.mp4 --condition rest
INSUFFICIENT FOR QUANTIFICATION: only 3.2s of signal; need >= 5s
```

## Install

The signal core needs only numpy/scipy (any modern Python). Video extraction
needs MediaPipe, which currently requires Python 3.11/3.12:

```bash
pip install -r requirements.txt          # signal core + tests
pip install -r requirements-video.txt    # + mediapipe/opencv (Py 3.11/3.12)
```

First video run auto-downloads the MediaPipe hand-landmark model (~8 MB) from
Google's official model storage into `~/.cache/tremor-ruler/`.

## Use

```bash
python analyze_clip.py clip.mp4 --condition rest            # auto-detect coin
python analyze_clip.py clip.mp4 --condition postural --coin-px 142
python analyze_clip.py clip.mp4 --condition kinetic --json
```

Recording tips: prop the phone (do not handhold), 1080p at 60 fps, hand and coin
on a contrasting surface, at least 10 seconds per condition (rest / postural /
kinetic).

## Tests

```bash
python -m pytest tests/ -v
```

Synthetic ground-truth traces verify frequency recovery (±0.4 Hz), coin-scale
amplitude math, and — deliberately half the suite — that every QC gate refuses
when it should.

One test earned its keep immediately: a random-walk trace (slow hand drift, no
tremor) fooled the first prominence gate, because a 1/f² spectrum concentrates
band power at the low edge and mimics a 2–3 Hz "peak." The gate now fits the
1/f background in log-log space and measures the peak against that fit, so
rhythmic tremor stands out and drift gets refused.

## Engineering pipeline smoke test (not clinical validation)

Run end-to-end on a single 13.1 s iPhone clip (60 fps, propped phone,
quarter on the table, author's own hand at rest):

- **Tracking:** 784/784 frames (100%), zero gaps
- **Scale:** quarter auto-detected via Hough circle — no manual measurement
- **Result:** 2.52 Hz, 1.4 mm peak-to-peak, spectral prominence 3.2

Interpretation limit: this is a **single-clip engineering smoke test**, not a
clinical validation study and not a diagnostic rule-out. A weak ~2.5 Hz component
at ~1.4 mm peak-to-peak sat just above the rhythmicity gate (reflecting pulse
harmonics and postural micro-movement on an unpathological test clip). One QC
footnote from the run: frequency confidence was flagged "low" because the Welch
resolution came out at 0.504 Hz — a hair over the 0.5 Hz gate. The gates are
strict on purpose.

## Limits, stated plainly

- Not a medical device; no diagnostic claims. It measures movement and stops
  there — etiology never comes from a video.
- Amplitude is not comparable across visits unless camera geometry is identical.
- Irregular movements (chorea, tardive dyskinesia) are out of scope: FFT assumes
  rhythmicity, and applying it to non-rhythmic movement produces confident
  nonsense — which is exactly what the prominence gate exists to catch.
- All processing is local. No footage, frames, or landmarks leave the machine —
  by design, since video of people is inherently identifying.

MIT license.
