"""Inexpensive CPU reference controls: uniform legal policy, opening frequency, and clock-band median timing."""

from __future__ import annotations

from collections import Counter, defaultdict
import statistics
from typing import Any, Optional

from mira.schema import classify_clock_band


def predict_uniform(inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Generate uniform legal policy predictions (1/K per legal UCI move, no timing)."""
    preds: list[dict[str, Any]] = []
    for row in inputs:
        legal = row["legal_uci"]
        k = len(legal)
        p = 1.0 / k
        probs = {m: p for m in legal}
        preds.append(
            {
                "decision_id": row["decision_id"],
                "model_id": "uniform_legal",
                "model_revision": "v1",
                "probs": probs,
                "predicted_duration_sec": None,
            }
        )
    return preds


class TrainOnlyOpeningFreqAndTimingControl:
    """Train-only opening-frequency policy with uniform fallback + clock-band median timing."""

    def __init__(self, smoothing_alpha: float = 0.5) -> None:
        if smoothing_alpha < 0.0:
            raise ValueError("smoothing_alpha must be nonnegative")
        self.smoothing_alpha = smoothing_alpha
        self.move_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
        self.speed_clock_durations: dict[tuple[str, str], list[float]] = defaultdict(list)
        self.speed_durations: dict[str, list[float]] = defaultdict(list)
        self.global_durations: list[float] = []
        self.speed_clock_medians: dict[tuple[str, str], float] = {}
        self.speed_medians: dict[str, float] = {}
        self.global_median: Optional[float] = None

    def fit(self, train_inputs: list[dict[str, Any]], train_labels: list[dict[str, Any]]) -> None:
        """Fit move frequency and duration medians strictly from training inputs and labels."""
        lbl_by_id = {r["decision_id"]: r for r in train_labels}
        if len(lbl_by_id) != len(train_inputs):
            raise ValueError("train_inputs and train_labels must align 1:1 by decision_id")

        for inp in train_inputs:
            did = inp["decision_id"]
            lbl = lbl_by_id.get(did)
            if lbl is None:
                raise ValueError(f"Missing train label for decision_id={did}")
            key = (inp["speed"], inp["epd_key"])
            self.move_counts[key][lbl["human_uci"]] += 1

            if lbl["duration_status"] == "ok" and lbl["target_duration_sec"] is not None:
                dur = float(lbl["target_duration_sec"])
                cband = classify_clock_band(inp.get("mover_pre_clk_est"))
                self.speed_clock_durations[(inp["speed"], cband)].append(dur)
                self.speed_durations[inp["speed"]].append(dur)
                self.global_durations.append(dur)

        self.speed_clock_medians = {
            k: float(statistics.median(vals)) for k, vals in self.speed_clock_durations.items() if vals
        }
        self.speed_medians = {
            k: float(statistics.median(vals)) for k, vals in self.speed_durations.items() if vals
        }
        self.global_median = float(statistics.median(self.global_durations)) if self.global_durations else None

    def predict_one(self, inp: dict[str, Any]) -> dict[str, Any]:
        legal = inp["legal_uci"]
        k = len(legal)
        counts = self.move_counts.get((inp["speed"], inp["epd_key"]))
        if not counts:
            p = 1.0 / k
            probs = {m: p for m in legal}
        else:
            total = sum(counts.get(m, 0) for m in legal)
            if total == 0:
                p = 1.0 / k
                probs = {m: p for m in legal}
            else:
                alpha = self.smoothing_alpha
                denom = float(total) + alpha * k
                probs = {m: (float(counts.get(m, 0)) + alpha) / denom for m in legal}

        cband = classify_clock_band(inp.get("mover_pre_clk_est"))
        pred_dur = (
            self.speed_clock_medians.get((inp["speed"], cband))
            or self.speed_medians.get(inp["speed"])
            or self.global_median
        )
        return {
            "decision_id": inp["decision_id"],
            "model_id": "train_opening_freq_timing",
            "model_revision": f"alpha={self.smoothing_alpha}",
            "probs": probs,
            "predicted_duration_sec": pred_dur,
        }

    def predict(self, inputs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [self.predict_one(row) for row in inputs]
