"""Compare greedy join orders against optimal plans on a small synthetic workload."""

from pathlib import Path
from statistics import geometric_mean
from tempfile import TemporaryDirectory

from helpers.generate_syn_queries import generate_n_queries
from join_ordering_strategies.bu_greedy import GJO2
from join_ordering_strategies.dp import DPsize
from join_ordering_strategies.td_linear import TD_GJO2
from structures.structures import Query


def compare(shape: str) -> tuple[float, float]:
    bottom_up = []
    top_down = []
    with TemporaryDirectory() as tmp:
        generate_n_queries(shape, n_rels=6, samples=10, seed=42, out_base=Path(tmp))
        inputs = Path(tmp) / "query_details" / "gen_details"
        for path in sorted(inputs.glob("*.json")):
            query = Query(str(inputs), path.name)
            optimum = DPsize(query).run().cost_out()
            bottom_up.append(GJO2(query).run().cost_out() / optimum)
            top_down.append(TD_GJO2(query).run().cost_out() / optimum)
    return geometric_mean(bottom_up), geometric_mean(top_down)


if __name__ == "__main__":
    print("Geometric mean of plan cost / optimal cost (lower is better)")
    print(f"{'Shape':<10}{'DPsize':>10}{'GJO2':>12}{'TD_GJO2':>12}")
    for shape in ("chain", "cycle", "star", "grid"):
        bottom_up, top_down = compare(shape)
        print(f"{shape:<10}{1.0:>10.2f}{bottom_up:>12.2f}{top_down:>12.2f}")
