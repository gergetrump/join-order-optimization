from join_ordering_strategies.strategy import JoinOrderingStrategy
from structures.structures import *
import math


class TD_GOO_Heuristic(JoinOrderingStrategy):
    def __init__(self, q: Query, priority_seed: str = None, priority_growth: str = None):
        super().__init__(q)
        self.priority_seed = priority_seed
        self.priority_growth = priority_growth
        self.all_aliases: frozenset[str] = frozenset(alias for alias in q.aliases)
        self.root: JoinTreeNode = JoinTreeNode(self.all_aliases, None, None, q.cards.get(self.all_aliases))
        self.name = f"TD_GOO_Heuristic_{priority_seed}_{priority_growth}"

    def _get_weight_seed(self, cl: int, cr: int) -> float:
        if self.priority_seed == "high":
            return -(cl + cr)
        elif self.priority_seed == "low":
            return cl + cr

    def _get_weight_growth(self, cl: int, cr: int) -> float:
        if self.priority_growth == "high":
            return -(cl + cr)
        elif self.priority_growth == "low":
            return cl + cr

    def _best_split(self, node: JoinTreeNode) -> (JoinTreeNode, JoinTreeNode):
        best_seed: (str, str) = None
        lowest_seed_weight: float = math.inf
        sorted_edges: list[(str, str)] = (
            sorted(tuple(sorted((a, b))) for (a, b) in self.q.joins if a in node.aliases and b in node.aliases)
        )
        for (a, b) in sorted_edges:
            ca: int = self.q.cards.get(frozenset({a}))
            cb: int = self.q.cards.get(frozenset({b}))
            seed_weight: float = self._get_weight_seed(ca, cb)
            if seed_weight < lowest_seed_weight:
                lowest_seed_weight = seed_weight
                best_seed = (a, b)
        # growth

        l: set[str] = {best_seed[0]}
        r: set[str] = {best_seed[1]}
        placed: set[str] = l | r
        frontier: set[str] = set()

        for a in placed:
            frontier |= ((self.q.neighbors.get(a) & node.aliases) - placed)  # neighbors have to be in current scope

        while frontier:
            f: str = min(frontier)
            frontier.remove(f)

            clf: int = self.q.cards.get(frozenset(l | {f}))
            crf: int = self.q.cards.get(frozenset(r | {f}))
            cl: int = self.q.cards.get(frozenset(l))
            cr: int = self.q.cards.get(frozenset(r))

            if clf is None and crf is None:
                raise Exception("it is impossible for f to be disconnected from both l or r")
            elif clf is not None and crf is None:
                l.add(f)
            elif clf is None and crf is not None:
                r.add(f)
            else:
                weight_growth_clf: float = self._get_weight_growth(clf, cr)
                weight_growth_crf: float = self._get_weight_growth(cl, crf)

                if weight_growth_clf <= weight_growth_crf:
                    l.add(f)
                else:
                    r.add(f)

            placed.add(f)
            frontier |= ((self.q.neighbors.get(f) & node.aliases) - placed)

        best_left_node = JoinTreeNode(frozenset(l), None, None, self.q.cards.get(frozenset(l)))
        best_right_node = JoinTreeNode(frozenset(r), None, None, self.q.cards.get(frozenset(r)))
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

