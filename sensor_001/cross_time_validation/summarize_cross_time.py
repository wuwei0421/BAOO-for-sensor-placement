"""Summarize fixed-layout BAOO transfer across hydraulic snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

NETWORK_ORDER = {"Net3": 0, "Hanoi_temp": 1, "CY_DMA": 2}
DISPLAY = {"Net3": "Net3", "Hanoi_temp": "Hanoi", "CY_DMA": "CY-DMA"}
METRICS = ("Detection", "Exact", "Hop1", "Hop2", "F", "Hloc", "Red")
TRANSFER_METRICS = ("Detection", "Exact", "Hop1")


def paired_interval(delta: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    if np.all(delta == 0):
        return 0.0, 0.0
    draws = rng.integers(0, len(delta), size=(10000, len(delta)))
    means = delta[draws].mean(axis=1)
    return tuple(np.quantile(means, (0.025, 0.975)))


def summarize(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = pd.read_csv(root / "per_seed.csv")
    levels = pd.read_csv(root / "per_level.csv")
    if len(runs) != 540 or len(levels) != 2700:
        raise ValueError("Expected 9 settings x 3 times x 20 seeds x 5 leak levels")
    if set(runs.Network) != set(NETWORK_ORDER):
        raise ValueError("Unexpected networks")
    if not np.array_equal(runs.n.to_numpy(), runs.K.to_numpy()):
        raise ValueError("A saved layout does not match its target budget")
    if not np.allclose(runs.F, runs.Hloc + runs.Red, atol=1e-10):
        raise ValueError("Objective decomposition does not match")

    rows: list[dict[str, object]] = []
    rng = np.random.default_rng(20261213)
    for (network, budget), setting in runs.groupby(["Network", "K"], sort=False):
        baseline = setting[setting.IsTarget.astype(bool)].sort_values("Seed")
        if len(baseline) != 20 or baseline.Seed.nunique() != 20:
            raise ValueError(f"Invalid baseline for {network} K={budget}")
        for (time_index, clock), current in setting.groupby(["TimeIndex", "ClockTime"], sort=False):
            current = current.sort_values("Seed")
            if len(current) != 20 or not np.array_equal(current.Seed, baseline.Seed):
                raise ValueError(f"Unpaired validation time for {network} K={budget}")
            row: dict[str, object] = {
                "Network": network,
                "NetworkDisplay": DISPLAY[network],
                "K": budget,
                "TimeIndex": time_index,
                "ClockTime": clock,
                "IsTarget": bool(current.IsTarget.iloc[0]),
                "Runs": len(current),
            }
            for metric in METRICS:
                values = current[metric].to_numpy(dtype=float)
                row[f"Mean{metric}"] = values.mean()
                row[f"SD{metric}"] = values.std(ddof=1)
            for metric in TRANSFER_METRICS:
                delta = current[metric].to_numpy(dtype=float) - baseline[metric].to_numpy(dtype=float)
                lo, hi = paired_interval(delta, rng)
                row[f"Delta{metric}"] = delta.mean()
                row[f"Delta{metric}CIlo"] = lo
                row[f"Delta{metric}CIhi"] = hi
            rows.append(row)
    summary = pd.DataFrame(rows)
    summary["NetworkSort"] = summary.Network.map(NETWORK_ORDER)
    summary = summary.sort_values(["NetworkSort", "K", "TimeIndex"]).drop(columns="NetworkSort")
    per_level = (
        levels.groupby(["Network", "K", "TimeIndex", "ClockTime", "LeakLevel"], as_index=False)
        .agg(
            MeanDetection=("Detection", "mean"), SDDetection=("Detection", "std"),
            MeanExact=("Exact", "mean"), SDExact=("Exact", "std"),
            MeanHop1=("Hop1", "mean"), SDHop1=("Hop1", "std"),
        )
    )
    return summary, per_level


def write_tex(summary: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\caption{Cross-time validation of the 20 BAOO layouts selected at each network's target time. The layouts remain fixed; matching uses the fingerprint library at the evaluation time. Entries are means $\pm$ sample standard deviations over layouts. $\Delta$Exact is the paired change from the target time, in percentage points.}",
        r"\label{tab:cross_time_baoo}",
        r"\begin{tabular}{llccccc}", r"\toprule",
        r"Network & $K$ & Time & Detection & Exact match & $\leq1$ hop & $\Delta$Exact (pp) \\",
        r"\midrule",
    ]
    for network in NETWORK_ORDER:
        subset = summary[summary.Network == network]
        if network != "Net3":
            lines.append(r"\midrule")
        for row in subset.itertuples(index=False):
            change = "---" if row.IsTarget else f"{100 * row.DeltaExact:+.2f}"
            lines.append(
                f"{row.NetworkDisplay} & {row.K} & {row.ClockTime} & "
                f"${row.MeanDetection:.3f}\\pm{row.SDDetection:.3f}$ & "
                f"${row.MeanExact:.3f}\\pm{row.SDExact:.3f}$ & "
                f"${row.MeanHop1:.3f}\\pm{row.SDHop1:.3f}$ & "
                f"{change} \\\\"
            )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path)
    root = parser.parse_args().run_dir.resolve()
    summary, per_level = summarize(root)
    summary.to_csv(root / "cross_time_summary.csv", index=False)
    per_level.to_csv(root / "per_level_summary.csv", index=False)
    write_tex(summary, root / "cross_time_table.tex")
    print(f"Wrote {len(summary)} setting-time rows and {len(per_level)} leak-level rows to {root}")


if __name__ == "__main__":
    main()
