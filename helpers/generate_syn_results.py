from evaluation.evaluation import Evaluation, OptimalCosts
from join_ordering_strategies.td_goo_heuristic import *
from join_ordering_strategies.td_goo_exhaustive import *
from join_ordering_strategies.td_goo_heuristic_allseeds import TD_GOO_Heuristic_AllSeeds
from join_ordering_strategies.td_linear import *
from join_ordering_strategies.bu_greedy import *
from join_ordering_strategies.dp import *
from evaluation.plot_gen import *
import statistics
import math


def gen_all_queries(in_dir: str = "gen_details", shape: str | None = None, gamma: float | None = None) -> list[Query]:
    queries = []
    proj_root = Path(__file__).parent.parent
    gen_dir = proj_root / "query_details" / in_dir
    for path in sorted(gen_dir.iterdir()):
        shape_filename = path.stem.split("_", 1)[0]
        if shape is not None:
            if path.suffix.lower() == ".json" and shape_filename == shape:
                queries.append(Query(in_dir, path.name, gamma=gamma))
        else:
            if path.suffix.lower() == ".json":
                queries.append(Query(in_dir, path.name, gamma=gamma))
    return queries


def run_dp(in_dir: str = "gen_details", out_dir: str = "gen_opt_costs_raw"):
    queries = gen_all_queries(in_dir)
    optimal = OptimalCosts()
    s = None
    for q in queries:
        print(q.name)
        root, s = optimal.run_dp(q)
    optimal.write_csv(f"results/gen/{out_dir}/{s.name}.csv")


def run_heuristics(in_dir_opt: str = "gen_opt_costs_raw", out_dir: str = "gen_greedy_raw"):
    strats = [
        GJO1,
        GJO2,
        GJO3,
        GOO,
        TD_GJO1,
        TD_GJO2,
        TD_GJO2,
        TD_GJO3,
        TD_GOO_Exhaustive,
        TD_GOO_Heuristic,
        TD_GOO_Heuristic_AllSeeds
    ]
    exhaustive_configs = [
        {"priority_exhaustive": "high"},
        {"priority_exhaustive": "low"},
    ]
    heuristic_configs = [
        {"priority_seed": "high", "priority_growth": "high"},
        {"priority_seed": "high", "priority_growth": "low"},
        {"priority_seed": "low", "priority_growth": "high"},
        {"priority_seed": "low", "priority_growth": "low"},
    ]


    queries = gen_all_queries()
    in_path_opt = f"gen/{in_dir_opt}/DPsize.csv"

    for strat in strats:
        if strat is TD_GOO_Exhaustive:
            for config in exhaustive_configs:
                e = Evaluation(in_path_opt)
                s = None
                for q in queries:
                    print(q.name)
                    root, s = e.evaluate(q, TD_GOO_Exhaustive, **config)
                e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")
        elif strat is TD_GOO_Heuristic:
            for config in heuristic_configs:
                e = Evaluation(in_path_opt)
                s = None
                for q in queries:
                    print(q.name)
                    root, s = e.evaluate(q, TD_GOO_Heuristic, **config)
                e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")
        elif strat is TD_GOO_Heuristic_AllSeeds:
            for config in exhaustive_configs:
                e = Evaluation(in_path_opt)
                s = None
                for q in queries:
                    print(q.name)
                    root, s = e.evaluate(q, TD_GOO_Heuristic_AllSeeds, **config)
                e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")
        else:
            e = Evaluation(in_path_opt)
            s = None
            for q in queries:
                print(q.name)
                root, s = e.evaluate(q, strat)
            e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")


def run_heuristics_with_ceerrors(in_dir_opt: str = "gen_opt_costs_raw", out_dir: str = "gen_greedy_ceerrors_raw"):
    strats = [
        GJO1,
        GJO2,
        GJO3,
        GOO,
        TD_GJO1,
        TD_GJO2,
        TD_GJO3,
        TD_GOO_Exhaustive,
        TD_GOO_Heuristic,
        TD_GOO_Heuristic_AllSeeds
    ]
    exhaustive_configs = [
        {"priority_exhaustive": "high"},
        {"priority_exhaustive": "low"},
    ]
    heuristic_configs = [
        {"priority_seed": "high", "priority_growth": "high"},
        {"priority_seed": "high", "priority_growth": "low"},
        {"priority_seed": "low", "priority_growth": "high"},
        {"priority_seed": "low", "priority_growth": "low"},
    ]

    queries = gen_all_queries(gamma=10)
    in_path_opt = f"gen/{in_dir_opt}/DPsize.csv"

    for strat in strats:
        if strat is TD_GOO_Exhaustive:
            for config in exhaustive_configs:
                e = Evaluation(in_path_opt)
                s = None
                for q in queries:
                    print(q.name)
                    root, s = e.evaluate(q, TD_GOO_Exhaustive, **config, use_ceerrors=True)
                e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")
        elif strat is TD_GOO_Heuristic:
            for config in heuristic_configs:
                e = Evaluation(in_path_opt)
                s = None
                for q in queries:
                    print(q.name)
                    root, s = e.evaluate(q, TD_GOO_Heuristic, **config, use_ceerrors=True)
                e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")
        elif strat is TD_GOO_Heuristic_AllSeeds:
            for config in exhaustive_configs:
                e = Evaluation(in_path_opt)
                s = None
                for q in queries:
                    print(q.name)
                    root, s = e.evaluate(q, TD_GOO_Heuristic_AllSeeds, **config, use_ceerrors=True)
                e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")
        else:
            print(in_path_opt)
            e = Evaluation(in_path_opt)
            s = None
            for q in queries:
                print(q.name)
                root, s = e.evaluate(q, strat, use_ceerrors=True)
            e.write_csv(f"results/gen/{out_dir}/{s.name}.csv")


def generate_ceerror_gamma_results(shape: str | None = None):
    strats = [
        GJO1,
        GJO2,
        GJO3,
        GOO,
        TD_GJO1,
        TD_GJO2,
        TD_GJO3,
        TD_GOO_Exhaustive,
        TD_GOO_Heuristic,
        TD_GOO_Heuristic_AllSeeds
    ]
    exhaustive_configs = [
        {"priority_exhaustive": "high"},
        {"priority_exhaustive": "low"},
    ]
    heuristic_configs = [
        {"priority_seed": "high", "priority_growth": "high"},
        {"priority_seed": "high", "priority_growth": "low"},
        {"priority_seed": "low", "priority_growth": "high"},
        {"priority_seed": "low", "priority_growth": "low"},
    ]
    opt_gen = "gen/gen_opt_costs_raw/DPsize.csv"

    queries: dict[int, list[Query]] = defaultdict(list)
    for gamma in range(1, 11):
        queries[gamma] = gen_all_queries(shape=shape, gamma=gamma)

    for gamma in range(1, 11):
        for strat in strats:
            print(gamma, str(strat))
            if strat is TD_GOO_Exhaustive:
                for config in exhaustive_configs:
                    e = Evaluation(opt_gen)
                    s = None
                    for q in queries[gamma]:
                        root, s = e.evaluate(q, TD_GOO_Exhaustive, **config, use_ceerrors=True)
                    e.write_csv(f"results/gen/gen_greedy_ceerrors_gamma_raw/{s.name}_gamma{gamma}_{shape}.csv")
            elif strat is TD_GOO_Heuristic:
                for config in heuristic_configs:
                    e = Evaluation(opt_gen)
                    s = None
                    for q in queries[gamma]:
                        root, s = e.evaluate(q, TD_GOO_Heuristic, **config, use_ceerrors=True)
                    e.write_csv(f"results/gen/gen_greedy_ceerrors_gamma_raw/{s.name}_gamma{gamma}_{shape}.csv")
            elif strat is TD_GOO_Heuristic_AllSeeds:
                for config in exhaustive_configs:
                    e = Evaluation(opt_gen)
                    s = None
                    for q in queries[gamma]:
                        root, s = e.evaluate(q, TD_GOO_Heuristic_AllSeeds, **config, use_ceerrors=True)
                    e.write_csv(f"results/gen/gen_greedy_ceerrors_gamma_raw/{s.name}_gamma{gamma}_{shape}.csv")
            else:
                e = Evaluation(opt_gen)
                s = None
                for q in queries[gamma]:
                    root, s = e.evaluate(q, strat, use_ceerrors=True)
                e.write_csv(f"results/gen/gen_greedy_ceerrors_gamma_raw/{s.name}_gamma{gamma}_{shape}.csv")


def raw_to_actual(input_dir: str, output_dir: str):
    base = Path(__file__).parent.parent / "evaluation" / "results" / "gen"
    in_dir = base / input_dir
    out_dir = base / output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    name_re = re.compile(r'^(?P<shape>[^_]+)_(?P<num>\d+)rel_\d+\.json$')
    for csv_file in in_dir.glob("*.csv"):
        groups = defaultdict(lambda: {"time": [], "cost": [], "sub": [],
                                      "strat": "", "num_rels": 0})
        with csv_file.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                m = name_re.match(row["query_name"])
                if not m:
                    continue
                shape = m.group("shape")
                num_rels = int(m.group("num"))
                key = (shape, num_rels)
                g = groups[key]
                g["time"].append(float(row["time_ns"]))
                g["cost"].append(float(row["cost"]))
                g["sub"].append(float(row["sub_opt_fact"]))
                g["strat"] = row["strat_name"]
                g["num_rels"] = num_rels
        out_file = out_dir / (csv_file.stem + ".csv")
        with out_file.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["strat_name", "query_name", "time_ns", "cost", "sub_opt_fact", "num_rels"])
            for (shape, nrels), g in sorted(groups.items()):
                med_time = statistics.median(g["time"])
                gm_sub = math.exp(sum(math.log(x) for x in g["sub"]) / len(g["sub"]))
                query_name = f"{shape}_{nrels}rel.json"
                writer.writerow(
                    [g["strat"], query_name, f"{med_time:.2f}", "0", f"{gm_sub:.2f}", g["num_rels"]]
                )


def plot():
    eval_root = (Path(__file__).parent.parent / "evaluation").resolve()
    out_dir = eval_root / "visuals" / "gen"

    plot_line_plots_subopt_nrels_shape("gen/gen_greedy", str(out_dir / "line_subopt_nrels"))
    plot_line_plots_runtime_nrels_shape("gen/gen_greedy", str(out_dir / "line_runtime_nrels"))

    plot_line_plots_subopt_nrels_shape("gen/gen_greedy", str(out_dir / "line_subopt_nrels_chain"), "chain")
    plot_line_plots_subopt_nrels_shape("gen/gen_greedy", str(out_dir / "line_subopt_nrels_cycle"), "cycle")
    plot_line_plots_subopt_nrels_shape("gen/gen_greedy", str(out_dir / "line_subopt_nrels_star"), "star")
    plot_line_plots_subopt_nrels_shape("gen/gen_greedy", str(out_dir / "line_subopt_nrels_grid"), "grid")

    plot_line_plots_runtime_nrels_shape("gen/gen_greedy", str(out_dir / "line_runtime_nrels_chain"), "chain")
    plot_line_plots_runtime_nrels_shape("gen/gen_greedy", str(out_dir / "line_runtime_nrels_cycle"), "cycle")
    plot_line_plots_runtime_nrels_shape("gen/gen_greedy", str(out_dir / "line_runtime_nrels_star"), "star")
    plot_line_plots_runtime_nrels_shape("gen/gen_greedy", str(out_dir / "line_runtime_nrels_grid"), "grid")

    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir / "plot_summary_subopt_runtime_gen_group1"), 1)
    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir / "plot_summary_subopt_runtime_gen_group2"), 2)

    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group1_chain"), 1, "chain")
    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group2_chain"), 2, "chain")

    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group1_cycle"), 1, "cycle")
    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group2_cycle"), 2, "cycle")

    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group1_star"), 1, "star")
    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group2_star"), 2, "star")

    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group1_grid"), 1, "grid")
    plot_summary_subopt_runtime_shape("gen/gen_greedy", str(out_dir /
                                                            "plot_summary_subopt_runtime_gen_group2_grid"), 2, "grid")

    plot_ce_error_gamma_agg("gen/gen_greedy", "../evaluation/visuals/gen_ceerror/line_plot_ceerror_gamma_agg")
    plot_ce_error_gamma_agg("gen/gen_greedy", "../evaluation/visuals/gen_ceerror/line_plot_ceerror_gamma_agg", "chain")
    plot_ce_error_gamma_agg("gen/gen_greedy", "../evaluation/visuals/gen_ceerror/line_plot_ceerror_gamma_agg", "cycle")
    plot_ce_error_gamma_agg("gen/gen_greedy", "../evaluation/visuals/gen_ceerror/line_plot_ceerror_gamma_agg", "star")
    plot_ce_error_gamma_agg("gen/gen_greedy", "../evaluation/visuals/gen_ceerror/line_plot_ceerror_gamma_agg", "grid")


def combine_gamma_results(input_dir: str, output_dir: str):
    RX = re.compile(r'^(?P<algo>.+)_(?P<gamma>gamma\d+)_(?P<shape>[^_]+)$')

    base = Path(__file__).parent.parent / "evaluation" / "results" / "gen"
    in_dir = base / input_dir
    out_dir = base / output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    groups: dict[str, list[Path]] = {}
    for f in in_dir.glob("*.csv"):
        m = RX.match(f.stem)
        if not m:
            continue
        key = f"{m.group('algo')}_{m.group('gamma')}"
        groups.setdefault(key, []).append(f)

    for key, files in groups.items():
        files.sort()
        out_path = out_dir / f"{key}.csv"
        writer = None
        with out_path.open("w", newline="") as out_f:
            for f in files:
                with f.open(newline="") as in_f:
                    reader = csv.reader(in_f)
                    header = next(reader, None)
                    if header is None:
                        continue
                    if writer is None:
                        writer = csv.writer(out_f)
                        writer.writerow(header)
                    for row in reader:
                        writer.writerow(row)


if __name__ == "__main__":
    # run_dp("gen_details")
    # run_heuristics(out_dir="gen_greedy_raw_test", in_dir_q="gen_details_test")
    # run_heuristics_with_ceerrors()

    # raw_to_actual("gen_greedy_raw", "gen_greedy")
    # raw_to_actual("gen_greedy_ceerrors_raw", "gen_greedy_ceerrors")
    # raw_to_actual("gen_greedy_ceerrors_gamma_raw", "gen_greedy_ceerrors_gamma_notcombined")
    # raw_to_actual("gen_greedy_raw_test", "gen_greedy_test")
    # combine_gamma_results("gen_greedy_ceerrors_gamma_notcombined", "gen_greedy_ceerrors_gamma")

    # plot()
    # generate_ceerror_gamma_results("chain")
    # generate_ceerror_gamma_results("cycle")
    # generate_ceerror_gamma_results("star")
    # generate_ceerror_gamma_results("grid")


    pass


















