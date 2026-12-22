from join_ordering_strategies.strategy import JoinOrderingStrategy
from structures.structures import *
from itertools import combinations
import math


class TD_GOO_Exhaustive(JoinOrderingStrategy):
    def __init__(self, q: Query, priority: str):
        super().__init__(q)
        self.priority = priority
        self.all_aliases: frozenset[str] = frozenset(alias for alias in q.aliases)
        self.root: JoinTreeNode = JoinTreeNode(self.all_aliases, None, None, q.cards.get(self.all_aliases))
        self.name: str = f"TD_GOO_Exhaustive_{priority}"

    def _get_weight(self, cl: int, cr: int) -> float:
        if self.priority == "high":
            return -(cl + cr)
        elif self.priority == "low":
            return cl + cr

    def _best_split(self, node: JoinTreeNode) -> (JoinTreeNode, JoinTreeNode):
        scope: frozenset[str] = node.aliases
        scope_sorted: list[str] = sorted(scope)
        best_split_aliases: (frozenset[str], frozenset[str]) = None
        lowest_weight: float = math.inf

        for size in range(1, len(scope) // 2 + 1):
            for left_tuple in combinations(scope_sorted, size):
                if size * 2 == len(scope):
                    if left_tuple[0] > scope_sorted[0]:
                        continue

                left_aliases: frozenset[str] = frozenset(left_tuple)
                right_aliases: frozenset[str] = scope - left_aliases

                cl: int | None = self.q.cards.get(left_aliases)
                cr: int | None = self.q.cards.get(right_aliases)

                if cl is None or cr is None:
                    continue  # no cross products

                weight: float = self._get_weight(cl, cr)
                if weight < lowest_weight:
                    lowest_weight = weight
                    best_split_aliases = (left_aliases, right_aliases)

        best_l_aliases = best_split_aliases[0]
        best_r_aliases = best_split_aliases[1]
        best_l_card = self.q.cards.get(best_l_aliases)
        best_r_card = self.q.cards.get(best_r_aliases)

        best_left_node = JoinTreeNode(best_l_aliases, None, None, best_l_card)
        best_right_node = JoinTreeNode(best_r_aliases, None, None, best_r_card)
        return best_left_node, best_right_node


    def run(self) -> JoinTreeNode:
        stack: list[JoinTreeNode] = [self.root]
        while stack:
            node = stack.pop()
            if len(node.aliases) == 1:
                continue

            left, right = self._best_split(node)
            node.left = left
            node.right = right
            stack.append(left)
            stack.append(right)
        return self.root

