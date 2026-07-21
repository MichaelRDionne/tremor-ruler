#!/usr/bin/env python3
"""Analyze a hand-tremor video clip: dominant frequency + coin-calibrated amplitude.

Usage:
    python analyze_clip.py clip.mp4 --condition rest
    python analyze_clip.py clip.mp4 --condition postural --coin-px 142

Outputs a human-readable report and (with --json) machine-readable JSON.
Refuses with a named reason when the footage can't support quantification.
"""

import argparse
import json
import sys

import numpy as np

from tremor_ruler.signal import analyze_trace, px_per_mm_from_coin

CONDITIONS = ("rest", "postural", "kinetic")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", help="path to video clip (mp4/mov)")
    ap.add_argument("--condition", choices=CONDITIONS, required=True,
                    help="what the subject was doing (changes interpretation, not math)")
    ap.add_argument("--coin-px", type=float, default=None,
                    help="manually measured US quarter diameter in pixels "
                         "(overrides auto-detection)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of prose")
    args = ap.parse_args()

    try:
        from tremor_ruler.extract import extract_traces
    except Exception as exc:  # dependency guidance, not a stack trace
        print(f"error: {exc}", file=sys.stderr)
        return 2

    ext = extract_traces(args.video)

    coin_px = args.coin_px if args.coin_px else ext.coin_diameter_px
    px_per_mm = px_per_mm_from_coin(coin_px) if coin_px else None

    # Analyze the axis with more band-limited energy (tremor axis varies by setup).
    results = [
        analyze_trace(t, fps=ext.fps, px_per_mm=px_per_mm)
        for t in (ext.trace_x_px, ext.trace_y_px)
    ]
    best = max(
        results,
        key=lambda r: (r.ok, r.qc.get("peak_prominence_ratio", 0.0)),
    )
    payload = best.to_dict()
    payload["condition"] = args.condition
    payload["tracked_fraction"] = round(ext.tracked_fraction, 3)
    payload["scale_source"] = (
        "manual --coin-px" if args.coin_px
        else ("auto-detected coin" if ext.coin_diameter_px else "none")
    )

    if args.json:
        print(json.dumps(payload, indent=2, default=lambda o: None))
    elif best.ok:
        print(f"condition: {args.condition}")
        print(f"dominant frequency: {best.peak_frequency_hz} Hz "
              f"({best.frequency_confidence})")
        if best.amplitude_mm_pp is not None:
            print(f"amplitude (peak-to-peak): {best.amplitude_mm_pp} mm — "
                  f"{best.amplitude_note}")
        else:
            print(f"amplitude: {best.amplitude_note}")
        print(f"QC: {best.qc}")
    else:
        print(f"INSUFFICIENT FOR QUANTIFICATION: {best.refusal_reason}")
        print(f"QC: {best.qc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
