"""Signal-core tests: synthetic traces with known ground truth."""

import numpy as np
import pytest

from tremor_ruler.signal import (
    QUARTER_DIAMETER_MM,
    analyze_trace,
    px_per_mm_from_coin,
)


def synth_tremor(freq_hz: float, fps: float, seconds: float,
                 amp_px: float = 10.0, noise_px: float = 1.0,
                 seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(int(fps * seconds)) / fps
    drift = 0.5 * t  # slow positional drift, removed by detrending
    return amp_px * np.sin(2 * np.pi * freq_hz * t) + noise_px * rng.standard_normal(t.size) + drift


def test_recovers_known_frequency():
    trace = synth_tremor(freq_hz=6.0, fps=60, seconds=10)
    r = analyze_trace(trace, fps=60)
    assert r.ok
    assert r.peak_frequency_hz == pytest.approx(6.0, abs=0.4)
    assert r.frequency_confidence == "measurement-grade"


def test_recovers_low_frequency_parkinsonian_band():
    trace = synth_tremor(freq_hz=4.5, fps=60, seconds=12)
    r = analyze_trace(trace, fps=60)
    assert r.ok
    assert r.peak_frequency_hz == pytest.approx(4.5, abs=0.4)


def test_amplitude_calibration_with_coin():
    # 10 px sine amplitude -> ~20 px peak-to-peak; at 2 px/mm -> ~10 mm p-p.
    trace = synth_tremor(freq_hz=6.0, fps=60, seconds=10, amp_px=10, noise_px=0.1)
    r = analyze_trace(trace, fps=60, px_per_mm=2.0)
    assert r.ok
    assert r.amplitude_mm_pp == pytest.approx(10.0, rel=0.15)
    assert "screening-only" in r.amplitude_note


def test_no_scale_reference_means_no_amplitude():
    trace = synth_tremor(freq_hz=6.0, fps=60, seconds=10)
    r = analyze_trace(trace, fps=60)
    assert r.ok
    assert r.amplitude_mm_pp is None
    assert "no in-frame scale reference" in r.amplitude_note


def test_refuses_short_clip():
    trace = synth_tremor(freq_hz=6.0, fps=60, seconds=2)
    r = analyze_trace(trace, fps=60)
    assert not r.ok
    assert "need >= 5s" in r.refusal_reason


def test_refuses_gappy_tracking():
    trace = synth_tremor(freq_hz=6.0, fps=60, seconds=10)
    trace[:: 3] = np.nan  # 33% dropout
    r = analyze_trace(trace, fps=60)
    assert not r.ok
    assert "tracking gaps" in r.refusal_reason


def test_refuses_non_rhythmic_movement():
    rng = np.random.default_rng(3)
    trace = np.cumsum(rng.standard_normal(600))  # random walk, no rhythm
    r = analyze_trace(trace, fps=60)
    assert not r.ok
    assert "no dominant spectral peak" in r.refusal_reason


def test_refuses_low_fps_for_band():
    trace = synth_tremor(freq_hz=3.0, fps=4, seconds=10)
    r = analyze_trace(trace, fps=4)
    assert not r.ok


def test_coin_scale_math():
    # A quarter measured at 242.6 px across -> exactly 10 px/mm.
    assert px_per_mm_from_coin(242.6) == pytest.approx(10.0, rel=1e-6)
    assert QUARTER_DIAMETER_MM == 24.26
    with pytest.raises(ValueError):
        px_per_mm_from_coin(0)
