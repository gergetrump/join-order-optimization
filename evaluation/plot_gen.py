from turtle import Shape

from evaluation.evaluation import Result
from pathlib import Path
import csv
from collections import defaultdict
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.figure import Figure
import numpy as np
from matplotlib.ticker import LogLocator, FuncFormatter, NullLocator, FormatStrFormatter
import re
import matplotlib
from evaluation.plot_job import group1, group2, alias, color_map, color_map_for_group1, color_map_for_group2, excluded_strats




matplotlib.rcParams.update({
    "font.family": "serif",
    "font.serif": ["CMU Serif", "Computer Modern", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "text.usetex": False,

    "font.size": 11,
    "axes.titlesize": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,

    "lines.linewidth": 1.0,
    "axes.linewidth": 0.8,
    "grid.linewidth": 0.5,
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
})

def make_display_label(lbl: str, group: int) -> str:
    if group == 1:
        return (lbl
            .replace("TD_GOO_Exhaustive_", "TD_GOO_E_")
            .replace("TD_GOO_Heuristic_AllSeeds_", "TD_GOO_H_AS_")
            .replace("TD_GOO_Heuristic_", "TD_GOO_H_"))
    return alias.get(lbl, lbl)

class ShapeResult(Result):
    def __init__(self, query_name, strategy, runtime, cost, num_rels, root, sub_opt_fact, shape):
        super().__init__(query_name, strategy, runtime, cost, num_rels, root, sub_opt_fact)
        self.shape = shape


def shape_from_query_name(qname: str) -> str:
    base = Path(qname).stem  # remove ".json"
    return base.split("_", 1)[0]


def _load_csv_results(filename: str) -> (list[Result], str):
    results: list[ShapeResult] = []
    csv_path = Path(__file__).parent / filename
    with csv_path.open() as f:
        reader = csv.DictReader(f)
        for row in reader:
            strat_name = row["strat_name"]
            qname = row["query_name"]
            runtime = float(row["time_ns"])
            cost = float(row["cost"])
            sub_opt_fact = float(row["sub_opt_fact"])
            nr = int(row["num_rels"])
            shape = shape_from_query_name(qname)
            results.append(ShapeResult(qname, strat_name, runtime, cost, nr, None, sub_opt_fact, shape))
    return results


def iter_csvs(dataset: str, pattern: str = "*.csv") -> list[Path]:
    # Returns CSV Paths under ./results/<dataset_rel>.
    eval_dir = Path(__file__).parent
    folder = eval_dir / "results" / dataset
    return sorted(
        p for p in folder.glob(pattern)
        if p.is_file()
    )


def figure_setup(figsize=(8, 4)) -> (Figure, Axes):
    fig, ax = plt.subplots(figsize=figsize)
    ax.grid(True, axis="both", which="major", linestyle="--", linewidth=0.5)
    return fig, ax


def _marker_for_algo(name: str) -> str:
    if name in excluded_strats:
        return "X"
    if name.startswith("TD_"):  # all top-down algos
        return "D"  # diamond
    return "o"  # circle



def style_log_yaxis(ax, values: list[float]) -> None:
    pos_vals = [v for v in values if v > 0 and np.isfinite(v)]
    if not pos_vals:
        return  # nothing to scale; leave default axis
    y_min = 10 ** np.floor(np.log10(min(pos_vals)))
    y_max = 10 ** np.ceil(np.log10(max(pos_vals)))
    ax.set_ylim(y_min, y_max)
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.yaxis.set_major_formatter(FuncFormatter(_decade_1e_formatter))
    ax.yaxis.set_minor_locator(NullLocator())


def style_integer_xaxis(ax: Axes) -> None:
    ax.xaxis.set_major_formatter(FormatStrFormatter("%d"))


def _add_grouped_legend(fig, ax) -> None:
    """
    Add a grouped legend at the bottom of the figure.

    Groups:
      - GJO1–3
      - TD_GJO1–3
      - GOO
      - TD_GOO variants (all)
    """

    handles, labels = ax.get_legend_handles_labels()

    def _bucket(lbl: str) -> str | None:
        l = lbl.lower()
        if l.startswith("gjo") and not l.startswith("td_gjo"):
            return "GJO1–3"
        if l.startswith("td_gjo"):
            return "TD_GJO1–3"
        if l == "goo":
            return "GOO"
        if l.startswith("td_goo"):
            return "TD_GOO variants"
        return None

    # order you want in the legend
    order = ["GJO1–3", "TD_GJO1–3", "GOO", "TD_GOO variants"]

    # group handles+labels
    groups = {k: [] for k in order}
    for h, l in zip(handles, labels):
        b = _bucket(l)
        if b in groups:
            groups[b].append((h, l))

    # place groups in columns
    n_groups = sum(bool(groups[k]) for k in order)
    xs = np.linspace(0.15, 0.85, n_groups)  # column positions

    for x, key in zip(xs, order):
        if not groups[key]:
            continue
        hs, ls = zip(*groups[key])
        fig.legend(
            hs, ls,
            title=None,
            loc="lower center",
            bbox_to_anchor=(x, -0.05),  # adjust vertical placement
            ncol=1,
            frameon=False,
            fontsize=9,
            title_fontsize=9,
            handlelength=1.2,
            labelspacing=0.3,
            columnspacing=1.0,
        )

    fig.subplots_adjust(bottom=0.25)  # make space for legend


def _decade_1e_formatter(y, pos):
    if y <= 0:
        return ""
    exp = int(np.round(np.log10(y)))
    if np.isclose(y, 10**exp):
        return "1" if exp == 0 else f"1e{exp}"
    return ""


def plot_line_plots_subopt_nrels_shape(in_path: str, out_file: str, shape: str | None = None) -> None:
    excluded_strats = {
        "TD_GOO_Exhaustive_high",
        "TD_GOO_Heuristic_high_high",
        "TD_GOO_Heuristic_low_high",
        "TD_GOO_Heuristic_low_low",
        "TD_GOO_Heuristic_AllSeeds_high"
    }

    per_algo: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    for csv_file in iter_csvs(in_path):
        results: list[ShapeResult] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy
        if strat in excluded_strats:
            continue
        if strat == "TD_GOO_Exhaustive_low":
            strat = "TD_GOO_E"
        if strat == "TD_GOO_Heuristic_high_low":
            strat = "TD_GOO_H"
        if strat == "TD_GOO_Heuristic_AllSeeds_low":
            strat = "TD_GOO_H_AS"
        for r in results:
            if shape is not None:
                if r.shape == shape:
                    per_algo[strat][r.num_rels].append(r.sub_opt_fact)
            else:
                per_algo[strat][r.num_rels].append(r.sub_opt_fact)

    fig, ax = figure_setup()

    geo_means: list[float] = []  # for y axis range
    for strat, buckets in sorted(per_algo.items()):
        x, y = [], []
        for num_rels in sorted(buckets.keys()):
            vals = [v for v in buckets[num_rels] if v > 0 and np.isfinite(v)]
            if vals:
                geo_mean = float(np.exp(np.mean(np.log(vals))))  # geometric mean
                x.append(num_rels)
                y.append(geo_mean)
                geo_means.append(geo_mean)

        if not x:
            continue

        color = None
        if color_map and strat in color_map:
            color = color_map[strat]

        ax.plot(
            x, y,
            marker=_marker_for_algo(strat),
            markersize=3,
            linewidth=1,
            label=strat,
            color=color,
        )

    style_log_yaxis(ax, geo_means)
    style_integer_xaxis(ax)

    ax.set_xlabel("Number of relations")
    if shape == "chain":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{B}_{n, \mathrm{chain}})}$")
    elif shape == "cycle":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{B}_{n, \mathrm{cycle}})}$")
    elif shape == "star":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{B}_{n, \mathrm{star}})}$")
    elif shape == "grid":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{B}_{n, \mathrm{grid}})}$")
    else:
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{B}_n)}$")

    _add_grouped_legend(fig, ax)

    out = Path(out_file)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_line_plots_runtime_nrels_shape(in_path: str, out_file: str, shape: str | None = None) -> None:
    excluded_strats = {
        "TD_GOO_Exhaustive_high",
        "TD_GOO_Heuristic_high_high",
        "TD_GOO_Heuristic_low_high",
        "TD_GOO_Heuristic_low_low",
        "TD_GOO_Heuristic_AllSeeds_high"
    }

    per_algo: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    '''
        for csv_file in iter_csvs(in_path):
        results: list[ShapeResult] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy
        if strat in excluded_strats:
            continue
        if strat == "TD_GOO_Exhaustive_low":
            strat = "TD_GOO_E"
        if strat == "TD_GOO_Heuristic_high_low":
            strat = "TD_GOO_H"
        if strat == "TD_GOO_Heuristic_AllSeeds_low":
            strat = "TD_GOO_H_AS"
        for r in results:
            if shape is not None:
                if r.shape == shape:
                    per_algo[strat][r.num_rels].append(r.runtime)
            else:
                per_algo[strat][r.num_rels].append(r.runtime)
    '''

    for csv_file in iter_csvs(in_path + "_raw"):
        results: list[ShapeResult] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy
        if strat in excluded_strats:
            continue
        if strat == "TD_GOO_Exhaustive_low":
            strat = "TD_GOO_E"
        if strat == "TD_GOO_Heuristic_high_low":
            strat = "TD_GOO_H"
        if strat == "TD_GOO_Heuristic_AllSeeds_low":
            strat = "TD_GOO_H_AS"
        for r in results:
            if shape is not None:
                if r.shape == shape:
                    per_algo[strat][r.num_rels].append(r.runtime)
            else:
                per_algo[strat][r.num_rels].append(r.runtime)


    fig, ax = figure_setup()

    medians: list[float] = []  # for y axis range
    for strat, buckets in sorted(per_algo.items()):
        x, y = [], []
        for num_rels in sorted(buckets.keys()):
            vals = [v for v in buckets[num_rels]]
            if vals:
                med = float(np.median(vals))
                x.append(num_rels)
                y.append(med)
                medians.append(med)

        if not x:
            continue

        color = None
        if color_map and strat in color_map:
            color = color_map[strat]

        ax.plot(
            x, y,
            marker=_marker_for_algo(strat),
            markersize=3,
            linewidth=1,
            label=strat,
            color=color,
        )

    style_log_yaxis(ax, medians)
    style_integer_xaxis(ax)

    ax.set_xlabel("Number of relations")
    ax.set_ylabel("Median runtime [ns]")

    _add_grouped_legend(fig, ax)

    out = Path(out_file)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_summary_subopt_runtime_shape(
        in_path: str,
        out_file: str,
        group: int,  # 1 -> TD_GOO removal; 2 -> Algos used in the work
        shape: str | None = None
) -> None:
    per_algo_logs: dict[str, list[float]] = defaultdict(list)
    per_algo_rt: dict[str, list[float]] = defaultdict(list)
    label_for_color: dict[str, str] = {}

    for csv_file in iter_csvs(in_path):
        results: list[ShapeResult] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy

        if group == 1:
            if strat not in group1:
                continue
            label = strat
        else:  # group 2
            if strat not in group2:
                continue
            label = alias.get(strat, strat)

        label_for_color[label] = strat

        for r in results:
            if shape:
                if r.shape == shape:
                    per_algo_logs[label].append(np.log(r.sub_opt_fact))
                    # per_algo_rt[label].append(r.runtime)
            else:
                per_algo_logs[label].append(np.log(r.sub_opt_fact))
                # per_algo_rt[label].append(r.runtime)

    # --- for correct runtime median in total aggregation over synthetic queries

    in_path_raw = in_path + "_raw"
    for csv_file in iter_csvs(in_path_raw):
        results: list[ShapeResult] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy
        if group == 1:
            if strat not in group1:
                continue
            label = strat
        else:  # group 2
            if strat not in group2:
                continue
            label = alias.get(strat, strat)

        for r in results:
            if shape:
                if r.shape == shape:
                    per_algo_rt[label].append(r.runtime)
            else:
                per_algo_rt[label].append(r.runtime)

    # ---

    # aggregate to points
    points: list[tuple[str, float, float]] = []
    for algo in sorted(per_algo_logs.keys()):
        logs = per_algo_logs[algo]
        rts = per_algo_rt.get(algo, [])
        if not logs or not rts:
            continue
        gm_subopt = float(np.exp(np.mean(logs)))  # Y
        med_rt = float(np.median(rts))  # X

        assert gm_subopt is not None
        assert med_rt is not None

        points.append((algo, med_rt, gm_subopt))

    if not points:
        print("No valid data to plot.")
        return

    labels = [p[0] for p in points]
    xs = np.array([p[1] for p in points], dtype=float)
    ys = np.array([p[2] for p in points], dtype=float)

    fig, ax = figure_setup()
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, axis="both", which="major", linestyle="--", linewidth=0.5)

    x_min = 10 ** np.floor(np.log10(xs.min()))
    x_max = 10 ** np.ceil(np.log10(xs.max()))
    y_min = 10 ** np.floor(np.log10(ys.min()))
    y_max = 10 ** np.ceil(np.log10(ys.max()))
    ax.set_xlim(x_min, x_max);
    ax.set_ylim(y_min, y_max)

    ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.xaxis.set_major_formatter(FuncFormatter(_decade_1e_formatter))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0,)))
    ax.yaxis.set_major_formatter(FuncFormatter(_decade_1e_formatter))
    ax.yaxis.set_minor_locator(NullLocator())

    ax.set_xlabel("Median runtime [ns]")
    if shape == "chain":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{G}_{\mathrm{chain}})}$")
    elif shape == "cycle":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{G}_{\mathrm{cycle}})}$")
    elif shape == "star":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{G}_{\mathrm{star}})}$")
    elif shape == "grid":
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{G}_{\mathrm{grid}})}$")
    else:
        ax.set_ylabel("Suboptimality factor " + r"$\mathrm{SF_A(\mathcal{G})}$")


    handle_by_label = {}
    for lbl, x, y in points:
        color_key = label_for_color.get(lbl, lbl)
        color = (color_map_for_group1 if group == 1 else color_map_for_group2).get(color_key)
        marker = _marker_for_algo(label_for_color.get(lbl, lbl))
        disp = make_display_label(lbl, group)  # NEW
        h = ax.scatter([x], [y], s=50, marker=marker,
                   facecolors=color, edgecolors="black", linewidths=0.8,
                   label=disp)
        handle_by_label[lbl] = h

    handles, lbls = ax.get_legend_handles_labels()

    def _bucket_g1(l: str) -> str | None:
        if l.startswith("TD_GOO_E_"):    return "Exhaustive"
        if l.startswith("TD_GOO_H_AS_"): return "All seeds"
        if l.startswith("TD_GOO_H_"):    return "Heuristic"
        return None

    def _bucket_g2(l: str) -> str | None:
        s = l.lower()
        if s.startswith("gjo"): return "GJO"
        if s.startswith("td_gjo"): return "TD_GJO"
        if s.startswith("goo"): return "GOO"
        if l in {"TD_GOO_E", "TD_GOO_H", "TD_GOO_H_AS"} or s.startswith("td_goo"):
            return "TD_GOO"
        return None

    bucket = _bucket_g1 if group == 1 else _bucket_g2

    groups = defaultdict(list)
    for h, l in zip(handles, lbls):
        b = bucket(l)
        if b:
            groups[b].append((h, l))

    order_cols = ["Exhaustive", "Heuristic", "All seeds"] if group == 1 \
        else ["GJO", "TD_GJO", "GOO", "TD_GOO"]

    cols = [k for k in order_cols if groups.get(k)]
    xs = np.linspace(0.18, 0.82, len(cols))  # bottom anchors
    for x, key in zip(xs, cols):
        hs, ls = zip(*groups[key])
        fig.legend(hs, ls, loc="lower center", bbox_to_anchor=(x, 0.03),
                   ncol=1, frameon=False, fontsize=9,
                   handlelength=1.2, labelspacing=0.3, columnspacing=1.0)

    fig.subplots_adjust(bottom=0.36, left=0.14, right=0.98, top=0.98)

    out = Path(out_file).with_suffix("")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_line_plots_ceerror_nrels(in_path_true: str, in_path_error: str, out_file: str, shape: str | None = None) -> \
        None:
    per_algo_true: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    per_algo_error: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

    fig, ax = figure_setup()

    for csv_file in iter_csvs(in_path_true):
        results: list[ShapeResult] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy
        if strat in excluded_strats:
            continue
        if strat == "TD_GOO_Exhaustive_low":
            strat = "TD_GOO_E"
        if strat == "TD_GOO_Heuristic_high_low":
            strat = "TD_GOO_H"
        if strat == "TD_GOO_Heuristic_AllSeeds_low":
            strat = "TD_GOO_H_AS"
        for r in results:
            if shape is None:
                per_algo_true[strat][r.num_rels].append(r.sub_opt_fact)
            else:
                if shape == r.shape:
                    per_algo_true[strat][r.num_rels].append(r.sub_opt_fact)

    for csv_file in iter_csvs(in_path_error):
        results: list[ShapeResult] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy
        if strat in excluded_strats:
            continue
        if strat == "TD_GOO_Exhaustive_low":
            strat = "TD_GOO_E"
        if strat == "TD_GOO_Heuristic_high_low":
            strat = "TD_GOO_H"
        if strat == "TD_GOO_Heuristic_AllSeeds_low":
            strat = "TD_GOO_H_AS"
        for r in results:
            if shape is None:
                per_algo_true[strat][r.num_rels].append(r.sub_opt_fact)
            else:
                if shape == r.shape:
                    per_algo_true[strat][r.num_rels].append(r.sub_opt_fact)

    ratio_vals: list[float] = []
    for strat in sorted(set(per_algo_true) | set(per_algo_error)):
        x, y = [], []
        n_rels_keys = sorted(set(per_algo_true[strat].keys()) | set(per_algo_error[strat].keys()))
        for n_rels in n_rels_keys:
            t_vals = per_algo_true[strat].get(n_rels, [])
            c_vals = per_algo_error[strat].get(n_rels, [])
            error_ratios: list[float] = []
            for i in range(len(t_vals)):
                error_ratios.append(c_vals[i] / t_vals[i])
            gm = float(np.exp(np.mean(np.log(error_ratios))))
            x.append(n_rels)
            y.append(gm)
            ratio_vals.append(gm)

        if not x:
            continue

        color = None
        if color_map and strat in color_map:
            color = color_map[strat]

        ax.plot(
            x, y,
            marker=_marker_for_algo(strat),
            markersize=3,
            linewidth=1,
            label=strat,
            color=color,
        )

    style_log_yaxis(ax, ratio_vals)
    style_integer_xaxis(ax)

    ax.set_xlabel("Number of relations")
    ax.set_ylabel("Relative cost inflation " + r"$\mathrm{FF_A(\mathcal{B}_n)}$")

    _add_grouped_legend(fig, ax)

    out = Path(out_file)
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)



def plot_ce_error_gamma_agg(in_path_true: str, out_file: str, shape: str | None = None):

    excluded_strats = {
        "TD_GOO_Exhaustive_high",
        "TD_GOO_Heuristic_high_high",
        "TD_GOO_Heuristic_low_high",
        "TD_GOO_Heuristic_low_low",
        "TD_GOO_Heuristic_AllSeeds_high"
    }


    def get_ceerror_gamma_results() -> dict[str, dict[int, list[float]]]:
        # algo -> gamma -> list of suboptfactor of each line

        path = Path(__file__).parent.parent / "evaluation" / "results" / "gen" / "gen_greedy_ceerrors_gamma"

        name_rx = re.compile(r"^(?P<strat>.+)_gamma(?P<gamma>\d+)\.csv$", re.IGNORECASE)
        out: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))

        for path in sorted(path.glob("*.csv")):
            m = name_rx.match(path.name)
            if not m:
                continue
            strat = m.group("strat")
            if strat in excluded_strats:
                continue
            if strat == "TD_GOO_Exhaustive_low":
                strat = "TD_GOO_E"
            if strat == "TD_GOO_Heuristic_high_low":
                strat = "TD_GOO_H"
            if strat == "TD_GOO_Heuristic_AllSeeds_low":
                strat = "TD_GOO_H_AS"
            gamma = int(m.group("gamma"))

            with path.open(newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if shape is not None:
                        qn = row.get("query_name", "")
                        if not qn.startswith(f"{shape}_"):
                            continue
                    try:
                        v = float(row["sub_opt_fact"])
                        out[strat][gamma].append(v)
                    except (KeyError, ValueError):
                        continue
        return {s: dict(gmap) for s, gmap in out.items()}


    per_algo_true: dict[str, list[float]] = defaultdict(list)
    per_algo_error: dict[str, dict[int, list[float]]] = get_ceerror_gamma_results()

    fig, ax = figure_setup()

    for csv_file in iter_csvs(in_path_true):
        results: list[Result] = _load_csv_results(str(csv_file))
        if not results:
            continue
        strat = results[0].strategy
        if strat in excluded_strats:
            continue
        if strat == "TD_GOO_Exhaustive_low":
            strat = "TD_GOO_E"
        if strat == "TD_GOO_Heuristic_high_low":
            strat = "TD_GOO_H"
        if strat == "TD_GOO_Heuristic_AllSeeds_low":
            strat = "TD_GOO_H_AS"
        for r in results:
            if shape is not None:
                if not r.query_name.startswith(f"{shape}_"):
                    continue
            per_algo_true[strat].append(r.sub_opt_fact)

    for strat in sorted(set(per_algo_true) | set(per_algo_error)):
        x, y = [], []
        true_subopt_list: list[float] = per_algo_true[strat]
        for gamma in range(1, 11):
            error_subopt_list: list[float] = per_algo_error[strat][gamma]
            x.append(gamma)
            error_ratios: list[float] = []
            for i in range(len(true_subopt_list)):
                error_ratios.append(np.log(error_subopt_list[i] / true_subopt_list[i]))
            gm = np.exp(np.mean(error_ratios))
            y.append(gm)


        if not x:
            continue

        color = None
        if color_map and strat in color_map:
            color = color_map[strat]

        ax.plot(
            x, y,
            marker=_marker_for_algo(strat),
            markersize=3,
            linewidth=1,
            label=strat,
            color=color,
        )

    style_integer_xaxis(ax)
    ax.set_yscale("linear")
    ax.set_xlabel(r"$\gamma$ (per-join increase of lognormal $\sigma$)")
    if shape == "chain":
        ax.set_ylabel("Relative cost inflation " + r"$\mathrm{FF}_A(\mathcal{G}_{\mathrm{chain}})$")
    elif shape == "cycle":
        ax.set_ylabel("Relative cost inflation " + r"$\mathrm{FF}_A(\mathcal{G}_{\mathrm{cycle}})$")
    elif shape == "star":
        ax.set_ylabel("Relative cost inflation " + r"$\mathrm{FF}_A(\mathcal{G}_{\mathrm{star}})$")
    elif shape == "grid":
        ax.set_ylabel("Relative cost inflation " + r"$\mathrm{FF}_A(\mathcal{G}_{\mathrm{grid}})$")
    else:
        ax.set_ylabel("Relative cost inflation " + r"$\mathrm{FF}_A(\mathcal{G})$")

    _add_grouped_legend(fig, ax)

    out = Path(out_file)
    if shape is not None:
        fig.savefig(f"{out}_{shape}.pdf", bbox_inches="tight")
    else:
        fig.savefig(f"{out}.pdf", bbox_inches="tight")
    plt.close(fig)



