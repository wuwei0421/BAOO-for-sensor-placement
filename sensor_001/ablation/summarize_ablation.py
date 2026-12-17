"""Summarize a BAOO ablation without rerunning MATLAB."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import wilcoxon

VARIANTS = (
    "BAOO_Full",
    "BAOO_wo_Flip",
    "BAOO_wo_Roll",
    "BAOO_wo_Eject",
    "BAOO_wo_Greedy",
)
DISPLAY = {
    "BAOO_Full": "BAOO (Full)",
    "BAOO_wo_Flip": "BAOO-w/o-Flip",
    "BAOO_wo_Roll": "BAOO-w/o-Roll",
    "BAOO_wo_Eject": "BAOO-w/o-Eject",
    "BAOO_wo_Greedy": "BAOO-w/o-Greedy",
}
NETWORK_DISPLAY = {"Net3": "Net3", "CY_DMA": "CY-DMA", "Hanoi_temp": "Hanoi"}
NETWORK_BUDGETS = {"Net3": (5, 15), "CY_DMA": (5, 15), "Hanoi_temp": (3, 8)}


def read_run(root: Path, network: str, budget: int, variant: str) -> dict[str, np.ndarray]:
    source = root / "mat" / f"{network}__K{budget}__{variant}.mat"
    res = loadmat(source, squeeze_me=True, struct_as_record=False)["res"]
    if res.dataset != network or int(res.K) != budget or res.algName != variant:
        raise ValueError(f"Result metadata mismatch: {source}")
    return {
        key: np.atleast_1d(np.asarray(getattr(res, key), dtype=float)).ravel()
        for key in ("seeds", "fitness", "nSel", "Hloc", "Red")
    }


def holm_adjust(p: list[float]) -> np.ndarray:
    order = np.argsort(p)
    ranked = np.asarray(p, dtype=float)[order]
    adjusted_sorted = np.minimum(1.0, np.maximum.accumulate(ranked * np.arange(len(p), 0, -1)))
    adjusted = np.empty(len(p), dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def pm(mean: float, sd: float) -> str:
    return f"{mean:.3f}\\pm{sd:.3f}"


def p_label(p: float, direction: str) -> str:
    number = "$<0.001$" if p < 0.001 else f"${p:.3f}$"
    return number + (f" ({direction})" if p < 0.05 else "")


def summarize(root: Path, network: str) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for budget in NETWORK_BUDGETS[network]:
        results = {variant: read_run(root, network, budget, variant) for variant in VARIANTS}
        reference = results["BAOO_Full"]
        seed_ids = reference["seeds"]
        if len(seed_ids) != 20 or len(np.unique(seed_ids)) != 20:
            raise ValueError(f"Expected 20 distinct seeds at K={budget}")
        raw_p: list[float] = []
        for variant in VARIANTS[1:]:
            current = results[variant]
            if not np.array_equal(current["seeds"], seed_ids):
                raise ValueError(f"Seed mismatch: K={budget}, {variant}")
            difference = reference["fitness"] - current["fitness"]
            p = 1.0 if np.allclose(difference, 0, atol=1e-12, rtol=0) else float(
                wilcoxon(reference["fitness"], current["fitness"],
                         alternative="two-sided", method="auto").pvalue
            )
            raw_p.append(p)
        adjusted = holm_adjust(raw_p)
        for index, variant in enumerate(VARIANTS):
            values = results[variant]
            if any(len(values[key]) != len(seed_ids) for key in ("fitness", "nSel", "Hloc", "Red")):
                raise ValueError(f"Incomplete result: K={budget}, {variant}")
            rows.append({
                "Network": NETWORK_DISPLAY[network], "K": budget, "Variant": variant,
                "NMean": float(values["nSel"].mean()),
                "NSD": float(values["nSel"].std(ddof=1)),
                "FMean": float(values["fitness"].mean()),
                "FSD": float(values["fitness"].std(ddof=1)),
                "HlocMean": float(values["Hloc"].mean()),
                "RedMean": float(values["Red"].mean()),
                "WilcoxonP": np.nan if index == 0 else raw_p[index - 1],
                "HolmP": np.nan if index == 0 else adjusted[index - 1],
                "Direction": "" if index == 0 else (
                    "+" if reference["fitness"].mean() < values["fitness"].mean() else "-"
                ),
            })
    return pd.DataFrame(rows)


def write_tex(table: pd.DataFrame, target: Path, network: str) -> None:
    network_label = NETWORK_DISPLAY[network]
    table_label = {
        "Net3": "tab:baoo_ablation",
        "CY_DMA": "tab:baoo_ablation_cy_dma",
        "Hanoi_temp": "tab:baoo_ablation_hanoi",
    }[network]
    lines = [
        r"\begin{table}[htbp]", r"\centering", r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        rf"\caption{{{network_label} ablation at two target budgets. Entries for $n$ and $F$ are means $\pm$ sample standard deviations over 20 paired seeds. $\widehat H_{{\mathrm{{loc}}}}$ and Red are means. $p$ values are from two-sided paired Wilcoxon signed-rank tests with Holm adjustment within each budget. A plus sign indicates that BAOO (Full) has the lower mean $F$.}}",
        rf"\label{{{table_label}}}",
        r"\begin{tabular}{lllccccc}", r"\toprule",
        r"Network & $K$ & Variant & $n$ & $F$ & $\widehat H_{\mathrm{loc}}$ & Red & $p_{\mathrm{adj}}$ \\",
        r"\midrule",
    ]
    for budget in NETWORK_BUDGETS[network]:
        subset = table[table["K"] == budget]
        for j, row in enumerate(subset.itertuples(index=False)):
            network_cell = network_label if j == 0 else ""
            k_text = str(budget) if j == 0 else ""
            p_text = "---" if row.Variant == "BAOO_Full" else p_label(row.HolmP, row.Direction)
            variant_label = DISPLAY[row.Variant]
            lines.append(
                f"{network_cell} & {k_text} & {variant_label} & "
                f"${pm(row.NMean, row.NSD)}$ & ${pm(row.FMean, row.FSD)}$ & "
                f"{row.HlocMean:.3f} & {row.RedMean:.3f} & {p_text} \\\\"
            )
        if budget == NETWORK_BUDGETS[network][0]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dir", type=Path, help="ablation/result/run_... directory")
    parser.add_argument("--network", choices=NETWORK_DISPLAY, default="Net3")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    output = root / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    table = summarize(root, args.network)
    table.to_csv(output / "ablation_summary.csv", index=False)
    write_tex(table, output / "ablation_table.tex", args.network)
    print(f"Wrote {len(table)} rows to {output}")


if __name__ == "__main__":
    main()
