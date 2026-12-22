import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from helpers.generate_syn_queries import generate_n_queries
from join_ordering_strategies.bu_greedy import GJO2
from join_ordering_strategies.dp import DPsize
from join_ordering_strategies.td_linear import TD_GJO2
from structures.structures import Query


class JoinOrderTests(unittest.TestCase):
    def test_chain_with_known_optimum(self):
        # A is smallest, but starting with B join C costs less.
        data = {
            "relations": [
                {"name": "A", "cardinality": 10},
                {"name": "B", "cardinality": 20},
                {"name": "C", "cardinality": 30},
            ],
            "joins": [{"relations": ["A", "B"]}, {"relations": ["B", "C"]}],
            "sizes": [
                {"relations": ["A", "B"], "cardinality": 100},
                {"relations": ["B", "C"], "cardinality": 5},
                {"relations": ["A", "B", "C"], "cardinality": 15},
            ],
        }
        with TemporaryDirectory() as tmp:
            Path(tmp, "chain.json").write_text(json.dumps(data))
            query = Query(tmp, "chain.json")
        self.assertEqual(DPsize(query).run().cost_out(), 20)
        self.assertEqual(GJO2(query).run().cost_out(), 115)
        self.assertEqual(TD_GJO2(query).run().cost_out(), 20)

    def test_plans_cover_every_relation_once_without_cross_products(self):
        def check(node, query):
            if node.is_leaf():
                self.assertEqual(len(node.aliases), 1)
                return
            left, right = node.left.aliases, node.right.aliases
            self.assertTrue(left.isdisjoint(right))
            self.assertEqual(node.aliases, left | right)
            self.assertTrue(query.is_connected(left, right))
            check(node.left, query)
            check(node.right, query)

        with TemporaryDirectory() as tmp:
            for shape in ("chain", "cycle", "star", "grid"):
                generate_n_queries(shape, 6, 1, out_base=Path(tmp))
            inputs = Path(tmp) / "query_details" / "gen_details"
            for shape in ("chain", "cycle", "star", "grid"):
                query = Query(str(inputs), f"{shape}_6rel_0.json")
                for strategy in (DPsize, GJO2, TD_GJO2):
                    with self.subTest(shape=shape, strategy=strategy):
                        tree = strategy(query).run()
                        self.assertEqual(tree.aliases, query.aliases)
                        check(tree, query)


if __name__ == "__main__":
    unittest.main()
