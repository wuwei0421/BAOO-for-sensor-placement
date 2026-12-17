from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy.io as sio


EXP_ROOT = Path(__file__).resolve().parent
if len(sys.argv) > 1:
    RUN_ROOT = Path(sys.argv[1]).resolve()
else:
    runs = sorted((EXP_ROOT / "result").glob("run_*"))
    if not runs:
        raise SystemExit("No run found. Run main.m first or pass a run directory.")
    RUN_ROOT = runs[-1]
MERGED_DIR = RUN_ROOT / "merged" / "mat"
COMPARISON_DIR = RUN_ROOT / "comparison"
DATA_DIR = EXP_ROOT / "data"
OUT_TABLE_DIR = RUN_ROOT / "tables"
OUT_CSV_DIR = RUN_ROOT / "csv"

ALG_ORDER = [
    "BAOO",
    "BAOO_S",
    "BAOO_T1",
    "BDE_S",
    "BDE_T1",
    "BPSO_S",
    "BPSO_T1",
    "BGWO_S",
    "BGWO_T1",
    "GA",
    "BGSK",
]

ALG_DISPLAY = {
    "BAOO": "BAOO",
    "BAOO_S": "BAOO-S",
    "BAOO_T1": "BAOO-T1",
    "BDE_S": "BDE-S",
    "BDE_T1": "BDE-T1",
    "BPSO_S": "BPSO-S",
    "BPSO_T1": "BPSO-T1",
    "BGWO_S": "BGWO-S",
    "BGWO_T1": "BGWO-T1",
    "GA": "GA",
    "BGSK": "BGSK",
}

NETWORKS = {
    "Net3": {
        "display": "Net3",
        "data_file": "Net3_data_set.mat",
        "target_time": 13,
        "k_list": [5, 10, 15],
        "pressure_to_m": 0.7032496,
        "epsilon_m": 0.007,
        "table_name": "fitness_net3.tex",
        "table_label": "tab:net3",
    },
    "Hanoi_temp": {
        "display": "Hanoi",
        "data_file": "Hanoi_temp_data_set.mat",
        "target_time": 13,
        "k_list": [3, 5, 8],
        "pressure_to_m": 1.0,
        "epsilon_m": 0.010,
        "table_name": "fitness_hanoi.tex",
        "table_label": "tab:hanoi",
    },
    "CY_DMA": {
        "display": "CY-DMA",
        "data_file": "CY_DMA_data_set.mat",
        "target_time": 25,
        "k_list": [5, 10, 15],
        "pressure_to_m": 1.0,
        "epsilon_m": 0.050,
        "table_name": "fitness_cy_dma.tex",
        "table_label": "tab:cy_dma",
    },
}


def pm(value: float, std: float, bold: bool = False) -> str:
    if bold:
        return rf"$\mathbf{{{value:.3f}}}\pm\mathbf{{{std:.3f}}}$"
    return f"${value:.3f}\\pm{std:.3f}$"


def load_result(dataset: str, k: int, alg: str):
    path = MERGED_DIR / f"{dataset}__K{k}__{alg}.mat"
    return sio.loadmat(path, squeeze_me=True, struct_as_record=False)["res"]


def get_best_bins(res) -> list[np.ndarray]:
    raw = np.asarray(res.bestBin)
    if raw.dtype == object:
        return [np.asarray(item).ravel() for item in raw]
    return [np.atleast_2d(raw)[i].ravel() for i in range(np.atleast_2d(raw).shape[0])]


def detection_coverage_table() -> pd.DataFrame:
    summary = pd.read_csv(COMPARISON_DIR / "merged_summary_entropy.csv")
    rows = []

    for dataset, net in NETWORKS.items():
        data = sio.loadmat(DATA_DIR / net["data_file"], squeeze_me=True)
        pressure = np.asarray(data["R"][:, :, net["target_time"] - 1, :], dtype=float)
        pressure *= net["pressure_to_m"]

        for k in net["k_list"]:
            for alg in ALG_ORDER:
                res = load_result(dataset, k, alg)
                values = []
                for best in get_best_bins(res):
                    selected = np.flatnonzero(best == 1)
                    if selected.size == 0:
                        values.append(0.0)
                        continue
                    peak = np.max(pressure[:, selected, :], axis=1).ravel()
                    values.append(float(np.mean(peak >= net["epsilon_m"])))
                values = np.asarray(values)
                rows.append(
                    {
                        "Dataset": dataset,
                        "DatasetDisplay": net["display"],
                        "K": k,
                        "Algorithm": ALG_DISPLAY[alg],
                        "EpsilonM": net["epsilon_m"],
                        "MeanCoverage": values.mean(),
                        "StdCoverage": values.std(ddof=1),
                    }
                )

    coverage = pd.DataFrame(rows)
    coverage.to_csv(
        OUT_CSV_DIR / "paper_detection_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return coverage


def localization_coverage_table() -> pd.DataFrame:
    summary = pd.read_csv(COMPARISON_DIR / "merged_summary_entropy.csv")
    localization = pd.read_csv(COMPARISON_DIR / "localization_coverage.csv")
    rows = []

    for dataset, net in NETWORKS.items():
        for k in net["k_list"]:
            for alg in ALG_ORDER:
                n_value = summary[
                    (summary["Dataset"] == dataset)
                    & (summary["K"] == k)
                    & (summary["Algorithm"] == alg)
                ]["MeanN"]
                if len(n_value) != 1:
                    raise RuntimeError(f"Missing MeanN for {dataset}, K={k}, {alg}")

                sub = localization[
                    (localization["Dataset"] == dataset)
                    & (localization["K"] == k)
                    & (localization["Algorithm"] == alg)
                ]
                if len(sub) != 4:
                    raise RuntimeError(f"Missing localization rows for {dataset}, K={k}, {alg}")
                by_hop = {int(r.Hops): r for r in sub.itertuples()}
                rows.append(
                    {
                        "Dataset": dataset,
                        "DatasetDisplay": net["display"],
                        "K": k,
                        "Algorithm": ALG_DISPLAY[alg],
                        "MeanN": float(n_value.iloc[0]),
                        **{
                            f"MeanHop{hop}": by_hop[hop].MeanCoverage
                            for hop in range(4)
                        },
                        **{
                            f"StdHop{hop}": by_hop[hop].StdCoverage
                            for hop in range(4)
                        },
                    }
                )

    localization_table = pd.DataFrame(rows)
    localization_table.to_csv(
        OUT_CSV_DIR / "paper_localization_coverage.csv",
        index=False,
        encoding="utf-8-sig",
    )
    return localization_table


def write_combined_fitness_table(summary: pd.DataFrame) -> None:
    lines = [
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\begin{longtable}{@{}clcccccc@{}}",
        (
            r"\caption{三个管网在联合最佳窗口中的传感器数量与目标值。"
            r"数值为20次运行的均值$\pm$样本标准差；$F$为含软预算惩罚的目标值。"
            r"$K$列按Net3/Hanoi/CY-DMA的顺序给出，三个预算层级分别对应"
            r"5/3/5、10/5/10和15/8/15。}"
            r"\label{tab:fitness}\\"
        ),
        r"\toprule",
        r" & & \multicolumn{2}{c}{Net3} & \multicolumn{2}{c}{Hanoi}"
        r" & \multicolumn{2}{c}{CY-DMA}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"$K$ & 算法 & $n$ & $F$ & $n$ & $F$ & $n$ & $F$\\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r" & & \multicolumn{2}{c}{Net3} & \multicolumn{2}{c}{Hanoi}"
        r" & \multicolumn{2}{c}{CY-DMA}\\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"$K$ & 算法 & $n$ & $F$ & $n$ & $F$ & $n$ & $F$\\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    datasets = list(NETWORKS.keys())
    budget_count = len(NETWORKS[datasets[0]]["k_list"])
    if any(len(NETWORKS[dataset]["k_list"]) != budget_count for dataset in datasets):
        raise RuntimeError("All networks must have the same number of budget levels")

    best_f = {
        (dataset, k): summary[
            (summary["Dataset"] == dataset) & (summary["K"] == k)
        ]["MeanF"].min()
        for dataset in datasets
        for k in NETWORKS[dataset]["k_list"]
    }

    for level_idx in range(budget_count):
        level_k = {
            dataset: NETWORKS[dataset]["k_list"][level_idx]
            for dataset in datasets
        }
        k_label = "/".join(str(level_k[dataset]) for dataset in datasets)

        for alg_idx, alg in enumerate(ALG_ORDER):
            metric_cells = []
            for dataset in datasets:
                k = level_k[dataset]
                row = summary[
                    (summary["Dataset"] == dataset)
                    & (summary["K"] == k)
                    & (summary["Algorithm"] == alg)
                ]
                if len(row) != 1:
                    raise RuntimeError(
                        f"Missing fitness row for {dataset}, K={k}, {alg}"
                    )
                row = row.iloc[0]
                metric_cells.extend(
                    [
                        pm(row.MeanN, row.StdN),
                        pm(
                            row.MeanF,
                            row.StdF,
                            bold=np.isclose(row.MeanF, best_f[(dataset, k)]),
                        ),
                    ]
                )

            k_cell = f"${k_label}$" if alg_idx == 0 else ""
            lines.append(
                f"{k_cell} & {ALG_DISPLAY[alg]} & "
                + " & ".join(metric_cells)
                + r"\\"
            )
        if level_idx < budget_count - 1:
            lines.append(r"\midrule")

    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    (OUT_TABLE_DIR / "fitness_combined.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_detection_table(coverage: pd.DataFrame) -> None:
    lines = [
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}clccc@{}}",
        (
            r"\caption{统一换算为米水头后的可检测覆盖率。Net3 使用"
            r"$\varepsilon=0.007$ m，Hanoi 使用$\varepsilon=0.010$ m，"
            r"CY-DMA 使用$\varepsilon=0.050$ m；数值为20次运行的"
            r"均值$\pm$样本标准差。$K$列按Net3/Hanoi/CY-DMA的顺序给出，"
            r"三个预算层级分别对应5/3/5、10/5/10和15/8/15。}"
            r"\label{tab:detection}\label{tab:external_detection}\\"
        ),
        r"\toprule",
        r"$K$ (Net3/Hanoi/CY) & 算法 & Net3 ($\varepsilon=0.007$ m) & "
        r"Hanoi ($\varepsilon=0.010$ m) & CY-DMA ($\varepsilon=0.050$ m)\\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"$K$ (Net3/Hanoi/CY) & 算法 & Net3 ($\varepsilon=0.007$ m) & "
        r"Hanoi ($\varepsilon=0.010$ m) & CY-DMA ($\varepsilon=0.050$ m)\\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    datasets = list(NETWORKS.keys())
    budget_count = len(NETWORKS["Net3"]["k_list"])
    if any(len(net["k_list"]) != budget_count for net in NETWORKS.values()):
        raise RuntimeError("All networks must have the same number of budget levels")

    for level_idx in range(budget_count):
        level_k = {
            dataset: NETWORKS[dataset]["k_list"][level_idx]
            for dataset in datasets
        }
        k_label = "/".join(str(level_k[dataset]) for dataset in datasets)

        for alg_idx, alg in enumerate(ALG_ORDER):
            coverage_cells = []
            for dataset in datasets:
                net = NETWORKS[dataset]
                k = level_k[dataset]
                row = coverage[
                    (coverage["Dataset"] == dataset)
                    & (coverage["K"] == k)
                    & (coverage["Algorithm"] == ALG_DISPLAY[alg])
                ]
                if len(row) != 1:
                    raise RuntimeError(f"Missing coverage row for {dataset}, K={k}, {alg}")
                row = row.iloc[0]
                coverage_cells.append(pm(row.MeanCoverage, row.StdCoverage))

            k_cell = k_label if alg_idx == 0 else ""
            lines.append(
                f"{k_cell} & {ALG_DISPLAY[alg]} & "
                + " & ".join(coverage_cells)
                + r"\\"
            )
        if level_idx < budget_count - 1:
            lines.append(r"\midrule")

    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    (OUT_TABLE_DIR / "detection_coverage.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def write_localization_table(localization: pd.DataFrame) -> None:
    lines = [
        r"\begingroup",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{longtable}{@{}llcccccc@{}}",
        (
            r"\caption{定位覆盖率：预测点位于真实泄漏节点的0、1、2、3跳范围内。"
            r"$n$为20次运行的平均传感器数量；覆盖率数值为均值$\pm$样本标准差。}"
            r"\label{tab:localization}\label{tab:external_localization}\\"
        ),
        r"\toprule",
        r"$K$ & 算法 & $n$ & 精确命中 & $\le1$跳 & $\le2$跳 & $\le3$跳\\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"$K$ & 算法 & $n$ & 精确命中 & $\le1$跳 & $\le2$跳 & $\le3$跳\\",
        r"\midrule",
        r"\endhead",
        r"\bottomrule",
        r"\endlastfoot",
    ]

    for net_idx, (dataset, net) in enumerate(NETWORKS.items()):
        lines.extend(
            [
                r"\midrule",
                rf"\multicolumn{{7}}{{@{{}}l}}{{\textbf{{{net['display']}}}}}\\",
                r"\midrule",
                r"$K$ & 算法 & $n$ & 精确命中 & $\le1$跳 & $\le2$跳 & $\le3$跳\\",
                r"\midrule",
            ]
        )
        for k_idx, k in enumerate(net["k_list"]):
            for alg_idx, alg in enumerate(ALG_ORDER):
                row = localization[
                    (localization["Dataset"] == dataset)
                    & (localization["K"] == k)
                    & (localization["Algorithm"] == ALG_DISPLAY[alg])
                ]
                if len(row) != 1:
                    raise RuntimeError(f"Missing localization row for {dataset}, K={k}, {alg}")
                row = row.iloc[0]
                k_cell = str(k) if alg_idx == 0 else ""
                lines.append(
                    f"{k_cell} & {ALG_DISPLAY[alg]} & {row.MeanN:.3f} & "
                    f"{pm(row.MeanHop0, row.StdHop0)} & "
                    f"{pm(row.MeanHop1, row.StdHop1)} & "
                    f"{pm(row.MeanHop2, row.StdHop2)} & "
                    f"{pm(row.MeanHop3, row.StdHop3)}\\\\"
                )
            if k_idx < len(net["k_list"]) - 1:
                lines.append(r"\cmidrule(lr){1-7}")
    lines.extend([r"\end{longtable}", r"\endgroup", ""])
    (OUT_TABLE_DIR / "localization_coverage.tex").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    OUT_TABLE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_CSV_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(COMPARISON_DIR / "merged_summary_entropy.csv")
    coverage = detection_coverage_table()
    localization = localization_coverage_table()

    write_combined_fitness_table(summary)
    write_detection_table(coverage)
    write_localization_table(localization)

    print(f"Wrote paper tables to {OUT_TABLE_DIR}")


if __name__ == "__main__":
    main()
