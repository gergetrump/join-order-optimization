from __future__ import annotations
from join_ordering_strategies.dp import DPsize
from join_ordering_strategies.bu_greedy import *
import csv
from time import perf_counter_ns
from typing import Type
from pathlib import Path
from statistics import median
from join_ordering_strategies.td_goo_exhaustive import TD_GOO_Exhaustive
from join_ordering_strategies.td_goo_heuristic import TD_GOO_Heuristic
from join_ordering_strategies.td_goo_heuristic_allseeds import TD_GOO_Heuristic_AllSeeds


class Result:
    def __init__(self, query_name, strategy, runtime, cost, num_rels, root, sub_opt_fact):
        self.query_name: str = query_name
        self.strategy: str = strategy
        self.runtime: int = runtime
        self.cost: int = cost
        self.num_rels: int = num_rels
        self.root: JoinTreeNode = root
        self.sub_opt_fact: float = sub_opt_fact


class Evaluation:
    def __init__(self, opt_costs_csv_filename: str | None, opt: bool = True):
        if opt_costs_csv_filename is None and opt is True:
            raise RuntimeError("need opt file")
        self.results: list[Result] = []
        self.opt: bool = opt
        if self.opt:
            self.optimal_costs: dict[str, float] = {}
            self._load_opt_costs(opt_costs_csv_filename)

    def _load_opt_costs(self, path_to_opt_cost_csv: str):
        eval_dir = Path(__file__).parent
        opt_costs_csv = eval_dir / "results" / path_to_opt_cost_csv
        with opt_costs_csv.open(newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                self.optimal_costs[row["query_name"]] = int(row["cost"])

    def evaluate(self,
                 q: Query,
                 strategy_class: Type[JoinOrderingStrategy],
                 runs: int = 10,
                 warmup: int = 3,
                 priority_exhaustive: str = None,  # 'high', 'low'
                 priority_seed: str = None,  # 'high', 'low'
                 priority_growth: str = None,  # 'high', 'low'
                 use_ceerrors: bool = False,
                 ) -> (JoinTreeNode, JoinOrderingStrategy):

        if use_ceerrors:
            true_cards = q.cards
            q.cards = q.cards_ce_error  # overwrite cards with error_cards

        def make_strategy():
            if strategy_class is TD_GOO_Exhaustive:
                strategy = TD_GOO_Exhaustive(
                    q,
                    priority=priority_exhaustive,
                )
            elif strategy_class is TD_GOO_Heuristic:
                strategy = TD_GOO_Heuristic(
                    q,
                    priority_seed=priority_seed,
                    priority_growth=priority_growth,
                )
            elif strategy_class is TD_GOO_Heuristic_AllSeeds:
                strategy = TD_GOO_Heuristic_AllSeeds(
                    q,
                    priority_growth=priority_exhaustive,
                )
            else:
                strategy = strategy_class(q)
            return strategy

        runs = max(1, int(runs))
        warmup = max(0, int(warmup))

        for _ in range(warmup):
            s = make_strategy()
            _ = s.run()

        time_list: list[float] = []
        cost_list: list[int] = []
        last_root: JoinTreeNode | None = None
        last_strat: JoinOrderingStrategy | None = None

        for _ in range(runs):
            s = make_strategy()
            t0 = perf_counter_ns()
            root: JoinTreeNode = s.run()
            runtime = (perf_counter_ns() - t0)
            time_list.append(runtime)
            if use_ceerrors:
                c = root.cost_out_with_true_cards(true_cards)
            else:
                c = root.cost_out()
            cost_list.append(c)
            last_root = root
            last_strat = s

        if use_ceerrors:
            q.cards = true_cards  # restore q.cards in case we evaluated error cards

        runtime_median: float = float(median(time_list))
        actual_cost: int = cost_list[0]

        if self.opt:
            optimal_cost = self.optimal_costs.get(q.name)

            if optimal_cost == 0:
                sub_opt_fact = -1
            else:
                sub_opt_fact = actual_cost / optimal_cost

            self.results.append(
                Result(
                    q.name,
                    last_strat.name,
                    runtime_median,
                    actual_cost,
                    len(q.aliases),
                    last_root,
                    sub_opt_fact,
                )
            )
        else:
            self.results.append(
                Result(
                    q.name,
                    last_strat.name,
                    runtime_median,
                    actual_cost,
                    len(q.aliases),
                    last_root,
                    0,  # we do not use it
                )
            )
        return last_root, last_strat

    def visualize_jt(self, query, algo):
        for result in self.results:
            if result.query_name == query.name and result.strategy == algo:
                JoinTreeNode.visualize(result.root)
                break

    def write_csv(self, filename: str):
        eval_dir = Path(__file__).parent
        out_path = eval_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with out_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["strat_name", "query_name", "time_ns", "cost", "sub_opt_fact", "num_rels"])
            for r in self.results:
                writer.writerow([r.strategy, r.query_name, f"{r.runtime:.2f}", f"{r.cost:.0f}", f"{r.sub_opt_fact:.2f}",
                                 f"{r.num_rels:.0f}"])


class OptimalCosts:
    def __init__(self):
        self.results: list[Result] = []

    def run_dp(self, q: Query) -> (JoinTreeNode, JoinOrderingStrategy):
        s = DPsize(q)
        t0 = perf_counter_ns()
        root: JoinTreeNode = s.run()
        runtime = (perf_counter_ns() - t0)
        cost = root.cost_out()
        self.results.append(
            Result(
                q.name,
                s.name,
                runtime,
                cost,
                len(q.aliases),
                root,
                1.00,
            )
        )
        return root, s

    def write_csv(self, filename: str):
        eval_dir = Path(__file__).parent
        out_path = eval_dir / filename
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with out_path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["strat_name", "query_name", "time_ns", "cost", "sub_opt_fact", "num_rels"])
            for r in self.results:
                writer.writerow([r.strategy, r.query_name, f"{r.runtime:.2f}", f"{r.cost:.0f}", f"{r.sub_opt_fact:.2f}",
                                 f"{r.num_rels:.0f}"])
