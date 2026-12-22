from join_ordering_strategies.strategy import JoinOrderingStrategy
from structures.structures import *
from itertools import combinations


class DPsize(JoinOrderingStrategy):
    def __init__(self, q: Query):
        super().__init__(q)
        self.name = "DPsize"

    def create_join_tree(self, left: JoinTreeNode, right: JoinTreeNode) -> JoinTreeNode:
        key = left.get_aliases() | right.get_aliases()
        card_join = self.q.cards.get(key)
        return JoinTreeNode(key, left, right, card_join)


    def run(self) -> JoinTreeNode:
        aliases = sorted(self.q.aliases)
        best: dict[frozenset[str], JoinTreeNode] = {}

        for alias in aliases:
            best[frozenset({alias})] = JoinTreeNode(frozenset({alias}), None, None, self.q.cards[frozenset({alias})])

        for subset_size in range(2, len(aliases) + 1):
            for subset_aliases in combinations(aliases, subset_size):
                for left_split_size in range(1, subset_size // 2 + 1):
                    for left_split in combinations(subset_aliases, left_split_size):
                        left_set = frozenset(left_split)
                        right_set = frozenset(subset_aliases) - left_set

                        if not self.q.is_connected(left_set, right_set):
                            continue

                        if left_set not in best or right_set not in best:
                            continue
                        best_left = best[left_set]
                        best_right = best[right_set]
                        candidate = self.create_join_tree(best_left, best_right)

                        subset_aliases_set = frozenset(subset_aliases)

                        if subset_aliases_set not in best or best[left_set | right_set].cost_out() > candidate.cost_out():
                            best[left_set | right_set] = candidate

        return best[frozenset(aliases)]
