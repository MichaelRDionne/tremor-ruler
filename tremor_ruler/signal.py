"""Core tremor signal analysis: band-pass, spectral peak, QC refusal gates.

Design rule: when the data can't support a number, return a refusal with a named
reason — never a fake number. Frequency is the measurement-grade output (landmark
FFT validated to about +/-0.4 Hz against accelerometer in published work).
Amplitude is screening-grade only, and only when a physical scale reference
(e.g., a US quarter) is in frame.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy import signal as sp_signal

TREMOR_BAND_HZ = (2.0, 14.0)
MIN_VALID_SECONDS = 5.0
MAX_GAP_FRACTION = 0.20
MIN_PEAK_PROMINENCE_RATIO = 3.0  # peak power vs median band power

# US quarter diameter, the amplitude scale reference.
QUARTER_DIAMETER_MM = 24.26


@dataclass
class TremorResult:
    ok: bool
    refusal_reason: str | None = None
    peak_frequency_hz: float | None = None
    frequency_confidence: str | None = None  # "measurement-grade" | "low"
    amplitude_mm_pp: float | None = None
    amplitude_note: str | None = None
    qc: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items()}


def _refuse(reason: str, qc: dict) -> TremorResult:
    return TremorResult(ok=False, refusal_reason=reason, qc=qc)


def interpolate_gaps(trace: np.ndarray) -> tuple[np.ndarray, float]:
    """Linearly interpolate NaN gaps; return (filled trace, gap fraction)."""
    trace = np.asarray(trace, dtype=float)
    nan_mask = np.isnan(trace)
    gap_fraction = float(nan_mask.mean()) if trace.size else 1.0
    if 0 < nan_mask.sum() < trace.size:
        idx = np.arange(trace.size)
        trace = trace.copy()
        trace[nan_mask] = np.interp(idx[nan_mask], idx[~nan_mask], trace[~nan_mask])
    return trace, gap_fraction


def analyze_trace(
    trace: np.ndarray,
    fps: float,
    px_per_mm: float | None = None,
    band: tuple[float, float] = TREMOR_BAND_HZ,
) -> TremorResult:
    """Analyze a 1-D landmark displacement trace (pixels) sampled at `fps`.

    px_per_mm: pixel scale from an in-frame reference object (coin). Without it,
    amplitude is not reported at all.
    """
    qc: dict = {"fps": fps, "n_samples": int(np.asarray(trace).size)}

    trace, gap_fraction = interpolate_gaps(trace)
    qc["gap_fraction"] = round(gap_fraction, 3)

    if gap_fraction >= 1.0 or trace.size == 0:
        return _refuse("no valid tracking data", qc)
    if gap_fraction > MAX_GAP_FRACTION:
        return _refuse(
            f"tracking gaps {gap_fraction:.0%} exceed {MAX_GAP_FRACTION:.0%} limit", qc
        )

    duration = trace.size / fps
    qc["valid_seconds"] = round(duration, 2)
    if duration < MIN_VALID_SECONDS:
        return _refuse(
            f"only {duration:.1f}s of signal; need >= {MIN_VALID_SECONDS:.0f}s", qc
        )

    nyquist = fps / 2.0
    band_top = min(band[1], nyquist * 0.9)
    qc["effective_band_hz"] = [band[0], round(band_top, 1)]
    if band_top <= band[0]:
        return _refuse(f"frame rate {fps:.0f} fps too low for {band[0]}+ Hz analysis", qc)

    # Detrend and band-pass to the tremor band.
    trace = sp_signal.detrend(trace)
    sos = sp_signal.butter(4, [band[0], band_top], btype="bandpass", fs=fps, output="sos")
    filtered = sp_signal.sosfiltfilt(sos, trace)

    # Welch PSD; window sized for ~0.5 Hz resolution when possible.
    nperseg = min(trace.size, max(int(fps * 2), 64))
    freqs, psd = sp_signal.welch(filtered, fs=fps, nperseg=nperseg)
    in_band = (freqs >= band[0]) & (freqs <= band_top)
    if not in_band.any():
        return _refuse("no spectral bins in tremor band", qc)

    band_psd = psd[in_band]
    band_freqs = freqs[in_band]
    peak_idx = int(np.argmax(band_psd))
    peak_freq = float(band_freqs[peak_idx])

    # Prominence vs a 1/f^n background fitted in log-log space (peak excluded).
    # A plain median comparison is fooled by drift/random-walk motion, whose
    # steep 1/f^2 spectrum puts most band power at the low edge and mimics a
    # low-frequency "tremor peak". A true tremor stands above the fitted slope.
    fit_mask = np.ones(band_freqs.size, dtype=bool)
    fit_mask[max(0, peak_idx - 1): peak_idx + 2] = False
    if fit_mask.sum() >= 3:
        coeffs = np.polyfit(np.log(band_freqs[fit_mask]),
                            np.log(band_psd[fit_mask] + 1e-24), 1)
        background = float(np.exp(np.polyval(coeffs, np.log(band_freqs[peak_idx]))))
    else:
        background = float(np.median(band_psd))
    prominence_ratio = float(band_psd[peak_idx] / (background + 1e-24))
    qc["peak_prominence_ratio"] = round(prominence_ratio, 1)

    if prominence_ratio < MIN_PEAK_PROMINENCE_RATIO:
        return _refuse(
            "no dominant spectral peak (movement present but not rhythmic "
            "in the tremor band)",
            qc,
        )

    freq_resolution = float(freqs[1] - freqs[0]) if freqs.size > 1 else float("inf")
    qc["freq_resolution_hz"] = round(freq_resolution, 2)
    confidence = "measurement-grade" if freq_resolution <= 0.5 else "low"

    result = TremorResult(
        ok=True,
        peak_frequency_hz=round(peak_freq, 2),
        frequency_confidence=confidence,
        qc=qc,
    )

    if px_per_mm is not None and px_per_mm > 0:
        # Peak-to-peak amplitude estimate from the band-limited signal.
        pp_px = float(np.percentile(filtered, 97.5) - np.percentile(filtered, 2.5))
        result.amplitude_mm_pp = round(pp_px / px_per_mm, 2)
        result.amplitude_note = (
            "screening-only: coin calibration assumes the coin lies in the same "
            "plane as the hand; not comparable across visits unless setup is identical"
        )
    else:
        result.amplitude_note = "not reported: no in-frame scale reference provided"

    return result


def px_per_mm_from_coin(coin_diameter_px: float) -> float:
    """Pixel scale from a detected/measured US quarter diameter in pixels."""
    if coin_diameter_px <= 0:
        raise ValueError("coin diameter must be positive")
    return coin_diameter_px / QUARTER_DIAMETER_MM
