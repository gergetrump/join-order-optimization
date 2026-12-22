from structures.structures import *
from itertools import combinations
import math
from join_ordering_strategies.strategy import JoinOrderingStrategy


class GJO1(JoinOrderingStrategy):
    #  book version allows cross products but we do not
    def __init__(self, q: Query):
        super().__init__(q)
        self.name = "GJO1"

    def weight_func_gjo1(self, remaining: set[str], picked: frozenset[str]) -> str:
        sorted_remaining = sorted(remaining)
        min_rel: str | None = None
        min_card: float = math.inf
        for candidate in sorted_remaining:
            join_aliases: frozenset[str] = picked | {candidate}
            if self.q.cards.get(join_aliases) is None:
                continue
            right_card: float = self.q.cards.get(frozenset({candidate}))
            if right_card < min_card:
                min_card = right_card
                min_rel = candidate
        return min_rel

    def run(self) -> JoinTreeNode:
        remaining = set(self.q.aliases)
        picked: frozenset[str] = frozenset()
        left_tree: JoinTreeNode | None = None
        while remaining:
            min_rel: str = self.weight_func_gjo1(remaining, picked)
            remaining.remove(min_rel)
            right_child = JoinTreeNode(frozenset({min_rel}), None, None, self.q.cards.get(frozenset({min_rel})))

            if left_tree is None:
                left_tree = right_child
            else:
                union = frozenset(left_tree.aliases | {min_rel})
                card = self.q.cards.get(union)
                left_tree = JoinTreeNode(union, left_tree, right_child, card)

            picked = left_tree.aliases

        return left_tree


class GJO2(JoinOrderingStrategy):
    def __init__(self, q: Query):
        super().__init__(q)
        self.name = "GJO2"

    def weight_func_gjo2(self, remaining: set[str], picked: frozenset[str]) -> str:
        min_rel: str | None = None
        min_card: float = math.inf
        sorted_remaining = sorted(remaining)
        for candidate in sorted_remaining:
            join_aliases: frozenset[str] = picked | {candidate}
            join_card = self.q.cards.get(join_aliases)
            if join_card is None:
                continue  # no cross products
            if join_card < min_card:
                min_card = join_card
                min_rel = candidate
        return min_rel

    def run(self) -> JoinTreeNode:
        remaining = set(self.q.aliases)
        picked: frozenset[str] = frozenset()
        left_tree: JoinTreeNode | None = None
        while remaining:
            min_rel: str = self.weight_func_gjo2(remaining, picked)
            remaining.remove(min_rel)
            right_child = JoinTreeNode(frozenset({min_rel}), None, None, self.q.cards.get(frozenset({min_rel})))

            if left_tree is None:
                left_tree = right_child
            else:
                union = frozenset(left_tree.aliases | {min_rel})
                card = self.q.cards.get(union)
                left_tree = JoinTreeNode(union, left_tree, right_child, card)

            picked = left_tree.aliases

        return left_tree


class GJO3(JoinOrderingStrategy):
    def __init__(self, q: Query):
        super().__init__(q)
        self.name = "GJO3"

    def weight_func_gjo3(self, remaining: set[str], picked: frozenset[str]) -> str:
        min_rel: str | None = None
        min_card: float = math.inf
        sorted_remaining = sorted(remaining)
        for candidate in sorted_remaining:
            join_aliases: frozenset[str] = picked | {candidate}
            join_card = self.q.cards.get(join_aliases)
            if join_card is None:
                continue  # no cross products
            if join_card < min_card:
                min_card = join_card
                min_rel = candidate
        return min_rel

    def run(self) -> JoinTreeNode:
        best_root: JoinTreeNode | None = None
        best_cost: float = math.inf

        for start in self.q.aliases:
            start_fs: frozenset[str] = frozenset({start})
            if self.q.cards.get(self.q.aliases - start_fs) is None:
                continue

            remaining = set(self.q.aliases - start_fs)
            picked: frozenset[str] = start_fs
            left_tree = JoinTreeNode(start_fs, None, None, self.q.cards.get(start_fs))

            while remaining:
                min_rel: str = self.weight_func_gjo3(remaining, picked)
                min_rel_fs: frozenset[str] = frozenset({min_rel})
                remaining.remove(min_rel)
                right_child = JoinTreeNode(min_rel_fs, None, None, self.q.cards.get(min_rel_fs))
                union = frozenset(left_tree.aliases | {min_rel})
                card = self.q.cards.get(union)
                left_tree = JoinTreeNode(union, left_tree, right_child, card)
                picked = left_tree.aliases

            left_tree_cost = left_tree.cost_out()
            if left_tree_cost < best_cost:
                best_cost = left_tree_cost
                best_root = left_tree

        return best_root


class GOO(JoinOrderingStrategy):
    def __init__(self, q: Query):
        super().__init__(q)
        self.name = "GOO"

    def weight_func_fegaras(self, trees: set[JoinTreeNode]) -> ((JoinTreeNode, JoinTreeNode), float):  # min join card
        best_card = math.inf
        best_pair = None
        sorted_trees = sorted(trees, key=lambda n: tuple(sorted(n.aliases)))
        for left, right in combinations(sorted_trees, 2):
            key = left.aliases | right.aliases
            card = self.q.cards.get(key)
            if card is None:
                continue  # no cross products
            if card <= best_card:
                best_card = card
                best_pair = (left, right)
        return best_pair, best_card

    def run(self) -> JoinTreeNode:
        trees: set[JoinTreeNode] = set(
            JoinTreeNode(frozenset({alias}), None, None, self.q.cards.get(frozenset({alias})))
            for alias in self.q.aliases)

        while len(trees) > 1:
            (best_pair, card) = self.weight_func_fegaras(trees)
            trees.remove(best_pair[0])
            trees.remove(best_pair[1])
            aliases: frozenset[str] = best_pair[0].aliases | best_pair[1].aliases
            trees.add(JoinTreeNode(aliases, best_pair[0], best_pair[1], card))
        return trees.pop()






















