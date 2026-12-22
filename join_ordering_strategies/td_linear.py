from join_ordering_strategies.strategy import JoinOrderingStrategy
from structures.structures import *
import math


class TD_GJO1(JoinOrderingStrategy):
    def __init__(self, q: Query):
        super().__init__(q)
        self.name: str = "TD_GJO1"
        self.all_aliases: frozenset[str] = frozenset(alias for alias in q.aliases)
        self.root: JoinTreeNode = JoinTreeNode(self.all_aliases, None, None, q.cards.get(self.all_aliases))

    def _best_split(self, node: JoinTreeNode) -> (JoinTreeNode, JoinTreeNode):
        candidates: list[str] = []
        node_aliases_sorted: list[str] = sorted(node.aliases)
        for a in node_aliases_sorted:
            afs = frozenset({a})
            cl: int | None = self.q.cards.get(node.aliases - afs)  # rest
            if cl is None:
                continue
            candidates.append(a)

        best_weight_alias: str | None = None
        highest_card: int = -1
        for c in candidates:
            c_card = self.q.cards.get(frozenset({c}))
            if c_card > highest_card:
                highest_card = c_card
                best_weight_alias = c

        best_weight_alias_fs: frozenset[str] = frozenset({best_weight_alias})

        cl: int = self.q.cards.get(node.aliases - best_weight_alias_fs)
        cr: int = self.q.cards.get(best_weight_alias_fs)  # single node

        best_left_node = JoinTreeNode(node.aliases - best_weight_alias_fs, None, None, cl)
        best_right_node = JoinTreeNode(best_weight_alias_fs, None, None, cr)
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


class TD_GJO2(JoinOrderingStrategy):
    def __init__(self, q: Query):
        super().__init__(q)
        self.name: str = "TD_GJO2"
        self.all_aliases: frozenset[str] = frozenset(alias for alias in q.aliases)
        self.root: JoinTreeNode = JoinTreeNode(self.all_aliases, None, None, q.cards.get(self.all_aliases))

    def _best_split(self, node: JoinTreeNode) -> (JoinTreeNode, JoinTreeNode):
        candidates: list[str] = []
        node_aliases_sorted: list[str] = sorted(node.aliases)
        for a in node_aliases_sorted:
            afs = frozenset({a})
            cl: int | None = self.q.cards.get(node.aliases - afs)  # rest
            if cl is None:
                continue
            candidates.append(a)

        # choose right child on which split has min left child card
        best_card: float = math.inf
        best_weight_alias: str | None = None
        for c in candidates:
            left_card: int = self.q.cards.get(node.aliases - frozenset({c}))
            if left_card < best_card:
                best_card = left_card
                best_weight_alias = c
        best_weight_alias_fs: frozenset[str] = frozenset({best_weight_alias})

        cl: int = self.q.cards.get(node.aliases - best_weight_alias_fs)
        cr: int = self.q.cards.get(best_weight_alias_fs)  # single node

        best_left_node = JoinTreeNode(node.aliases - best_weight_alias_fs, None, None, cl)
        best_right_node = JoinTreeNode(best_weight_alias_fs, None, None, cr)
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


class TD_GJO3(JoinOrderingStrategy):
    def __init__(self, q: Query):
        super().__init__(q)
        self.name: str = "TD_GJO3"
        self.all_aliases: frozenset[str] = frozenset(alias for alias in q.aliases)
        self.root: JoinTreeNode = JoinTreeNode(self.all_aliases, None, None, q.cards.get(self.all_aliases))

    def _best_split(self, node: JoinTreeNode) -> (JoinTreeNode, JoinTreeNode):
        candidates: list[str] = []
        node_aliases_sorted: list[str] = sorted(node.aliases)
        for a in node_aliases_sorted:
            afs = frozenset({a})
            cl: int | None = self.q.cards.get(node.aliases - afs)  # rest
            if cl is None:
                continue
            candidates.append(a)

        # choose right child on which split has min left child card
        best_card: float = math.inf
        best_weight_alias: str | None = None
        for c in candidates:
            left_card: int = self.q.cards.get(node.aliases - frozenset({c}))
            if left_card < best_card:
                best_card = left_card
                best_weight_alias = c
        best_weight_alias_fs: frozenset[str] = frozenset({best_weight_alias})

        cl: int = self.q.cards.get(node.aliases - best_weight_alias_fs)
        cr: int = self.q.cards.get(best_weight_alias_fs)  # single node

        best_left_node = JoinTreeNode(node.aliases - best_weight_alias_fs, None, None, cl)
        best_right_node = JoinTreeNode(best_weight_alias_fs, None, None, cr)
        return best_left_node, best_right_node

    def run(self) -> JoinTreeNode:
        best_root: JoinTreeNode | None = None
        best_cost: float = math.inf
        for start in self.root.aliases:
            start_fs: frozenset[str] = frozenset({start})
            rest_fs: frozenset[str] = self.root.aliases - start_fs
            if self.q.cards.get(rest_fs) is None:
                continue

            root: JoinTreeNode = JoinTreeNode(self.all_aliases, None, None, self.q.cards.get(self.all_aliases))
            root.left = JoinTreeNode(rest_fs, None, None, self.q.cards.get(rest_fs))
            root.right = JoinTreeNode(start_fs, None, None, self.q.cards.get(start_fs))

            stack: list[JoinTreeNode] = [root.left]
            while stack:
                node = stack.pop()
                if len(node.aliases) == 1:
                    continue

                left, right = self._best_split(node)
                node.left = left
                node.right = right
                stack.append(left)
                stack.append(right)

            cost = root.cost_out()
            if cost < best_cost:
                best_cost = cost
                best_root = root

        return best_root









