from join_ordering_strategies.td_goo_heuristic import TD_GOO_Heuristic
from join_ordering_strategies.td_goo_exhaustive import TD_GOO_Exhaustive
from join_ordering_strategies.td_goo_heuristic_allseeds import TD_GOO_Heuristic_AllSeeds
from join_ordering_strategies.td_linear import TD_GJO1, TD_GJO2, TD_GJO3
from join_ordering_strategies.bu_greedy import GJO1, GJO2, GJO3, GOO
from evaluation.evaluation import Evaluation, OptimalCosts
from evaluation.plot_job import *
from structures.structures import Query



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


def run_heuristics(queries: list[Query], opt_file: str, out_dir: str, use_ceerrors: bool = False) -> None:
    for strat in strats:
        if strat is TD_GOO_Exhaustive:
            for config in exhaustive_configs:
                e = Evaluation(opt_file)
                s = None
                for q in queries:
                    root, s = e.evaluate(q, TD_GOO_Exhaustive, **config, use_ceerrors=use_ceerrors)
                e.write_csv(f"{out_dir}{s.name}.csv")
        elif strat is TD_GOO_Heuristic:
            for config in heuristic_configs:
                e = Evaluation(opt_file)
                s = None
                for q in queries:
                    root, s = e.evaluate(q, TD_GOO_Heuristic, **config, use_ceerrors=use_ceerrors)
                e.write_csv(f"{out_dir}{s.name}.csv")
        elif strat is TD_GOO_Heuristic_AllSeeds:
            for config in exhaustive_configs:
                e = Evaluation(opt_file)
                s = None
                for q in queries:
                    root, s = e.evaluate(q, TD_GOO_Heuristic_AllSeeds, **config, use_ceerrors=use_ceerrors)
                e.write_csv(f"{out_dir}{s.name}.csv")
        else:
            e = Evaluation(opt_file)
            s = None
            for q in queries:
                root, s = e.evaluate(q, strat, use_ceerrors=use_ceerrors)
            e.write_csv(f"{out_dir}{s.name}.csv")




def job_all_queries(gamma: float | None = None) -> list[Query]:
    queries = []
    for i in range(1, 114):
        query = Query("job_details", "q" + str(i), gamma=gamma)
        queries.append(query)
    return queries


def run_dp():
    queries = job_all_queries()
    optimal = OptimalCosts()
    s = None
    for q in queries:
        root, s = optimal.run_dp(q)
    optimal.write_csv(f"results/job/job_opt_costs/{s.name}.csv")



def plot() -> None:
    eval_root = (Path(__file__).parent.parent / "evaluation").resolve()

    out_dir = eval_root / "visuals" / "job"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_summary_subopt_runtime("job/job_greedy", str(out_dir / "summary_quality_vs_runtime_group1"), 1)
    plot_summary_subopt_runtime("job/job_greedy", str(out_dir / "summary_quality_vs_runtime_group2"), 2)
    plot_line_plots_subopt_nrels("job/job_greedy", str(out_dir / "line_subopt_nrels"))
    plot_line_plots_runtime_nrels("job/job_greedy", str(out_dir / "line_runtime_nrels"))


def plot_ceerrors() -> None:
    eval_root = (Path(__file__).parent.parent / "evaluation").resolve()

    out_dir = eval_root / "visuals" / "job_ceerror"
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_line_plots_subopt_nrels("job/job_greedy_ceerrors", str(out_dir / "line_subopt_nrels_ceerror"))
    plot_line_plots_runtime_nrels("job/job_greedy_ceerrors", str(out_dir / "line_runtime_nrels_ceerror"))

    plot_line_plots_ceerror_nrels("job/job_greedy",
                                  "job/job_greedy_ceerrors",
                                  str(out_dir / "line_plot_ceerror_nrels_delta"))

    plot_ceerror_gamma_agg("job/job_greedy", str(out_dir / "line_plot_ceerror_gamma_agg"))


def run_heuristics_gamma():

    opt_job = "job/job_opt_costs/DPsize.csv"

    queries: dict[int, list[Query]] = defaultdict(list)
    for gamma in range(1, 11):
        queries_gamma: list[Query] = []
        for i in range(1, 114):
            query = Query("job_details", "q" + str(i), gamma=gamma)
            queries_gamma.append(query)
        queries[gamma] = queries_gamma

    for gamma in range(1, 11):
        for strat in strats:
            if strat is TD_GOO_Exhaustive:
                for config in exhaustive_configs:
                    e = Evaluation(opt_job)
                    s = None
                    for q in queries[gamma]:
                        root, s = e.evaluate(q, TD_GOO_Exhaustive, **config, use_ceerrors=True)
                    e.write_csv(f"results/job/job_greedy_ceerrors_gamma/{s.name}_gamma{gamma}.csv")
            elif strat is TD_GOO_Heuristic:
                for config in heuristic_configs:
                    e = Evaluation(opt_job)
                    s = None
                    for q in queries[gamma]:
                        root, s = e.evaluate(q, TD_GOO_Heuristic, **config, use_ceerrors=True)
                    e.write_csv(f"results/job/job_greedy_ceerrors_gamma/{s.name}_gamma{gamma}.csv")
            elif strat is TD_GOO_Heuristic_AllSeeds:
                for config in exhaustive_configs:
                    e = Evaluation(opt_job)
                    s = None
                    for q in queries[gamma]:
                        root, s = e.evaluate(q, TD_GOO_Heuristic_AllSeeds, **config, use_ceerrors=True)
                    e.write_csv(f"results/job/job_greedy_ceerrors_gamma/{s.name}_gamma{gamma}.csv")
            else:
                e = Evaluation(opt_job)
                s = None
                for q in queries[gamma]:
                    root, s = e.evaluate(q, strat, use_ceerrors=True)
                e.write_csv(f"results/job/job_greedy_ceerrors_gamma/{s.name}_gamma{gamma}.csv")



if __name__ == "__main__":

    # generate DPsize results for JOB
    # run_dp()

    # generate Greedy Heuristic results for JOB
    run_heuristics(
        job_all_queries(),
        "job/job_opt_costs/DPsize.csv",
        "results/job/job_greedy/"
    )

    # generate Greedy Heuristic results for JOB with CE errors with gamma=10
    run_heuristics(
        job_all_queries(gamma=10),
        "job/job_opt_costs/DPsize.csv",
        "results/job/job_greedy_ceerrors/",
        use_ceerrors=True
    )

    # generate Greedy Heuristic results for JOB with CE errors with different gammas; takes long
    run_heuristics_gamma()


    # plot functions for JOB
    plot()
    plot_ceerrors()









