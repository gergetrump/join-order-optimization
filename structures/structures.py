from __future__ import annotations
import json
from pathlib import Path
from helpers.ce_errors import *


class JoinTreeNode:
    def __init__(self, aliases: frozenset[str], left, right, card):
        self.aliases: frozenset[str] = aliases
        self.left: JoinTreeNode = left
        self.right: JoinTreeNode = right
        self.card: int = card


    def is_leaf(self) -> bool:
        if self.left is None and self.right is None:
            return True
        return False


    def cost_out(self) -> int:
        if self.is_leaf():
            return 0
        return self.card + self.left.cost_out() + self.right.cost_out()


    def cost_out_with_true_cards(self, true_cards: dict[frozenset[str], int]) -> int:
        # for evaluating trees which were built using error cards.
        if self.is_leaf():
            return 0
        key = self.get_aliases()
        return (true_cards.get(key)
                + self.left.cost_out_with_true_cards(true_cards)
                + self.right.cost_out_with_true_cards(true_cards))


    def get_aliases(self) -> frozenset[str]:
        if self.is_leaf():
            return self.aliases
        return self.left.get_aliases() | self.right.get_aliases()


    @staticmethod
    def jt_from_seq(query: Query, seq: list[str]) -> JoinTreeNode:
        root = JoinTreeNode(frozenset({seq[0]}), None, None, query.cards.get(frozenset({seq[0]})))

        for alias in seq[1:]:
            new_aliases: frozenset[str] = root.get_aliases() | frozenset({alias})

            leaf = JoinTreeNode(frozenset({alias}), None, None, query.cards.get(frozenset({alias})))
            root = JoinTreeNode(new_aliases, root, leaf, query.cards.get(new_aliases))
        return root


    @staticmethod
    def visualize(root: JoinTreeNode):
        import matplotlib.pyplot as plt
        import networkx as nx

        if root is None:
            raise RuntimeError("JoinTree is empty")

        g = nx.DiGraph()
        node_size: int = 2500
        figsize = (12, 8)

        def add(node):
            nid = id(node)
            if nid in g: return

            # always pull the leaf‐aliases out of any set/frozenset
            def fmt(a):
                if isinstance(a, (set, frozenset)):
                    a = next(iter(a))    # unwrap the singleton
                return str(a)

            # use get_aliases for both leaf & internal, then format
            aliases = node.get_aliases()
            label = ",".join(sorted(fmt(a) for a in aliases))

            g.add_node(nid,
                       lbl=label,
                       card=node.card,
                       cost=node.cost_out())
            for child in (node.left, node.right):
                if child:
                    add(child)
                    g.add_edge(nid, id(child))

        add(root)

        leaves = []

        def inorder(n):
            if n.left:
                inorder(n.left)
            leaves.append(n)
            if n.right:
                inorder(n.right)

        inorder(root)
        x_map = {id(n): i for i, n in enumerate(leaves)}

        pos = {}

        def place(n, depth=0):
            if n.is_leaf():
                pos[id(n)] = (x_map[id(n)], -depth)
            else:
                place(n.left, depth + 1)
                place(n.right, depth + 1)
                lx, _ = pos[id(n.left)]
                rx, _ = pos[id(n.right)]
                pos[id(n)] = ((lx + rx) / 2, -depth)

        place(root)

        fig, ax = plt.subplots(figsize=figsize)
        labels = {n: f"{g.nodes[n]['lbl']}\n|C|={g.nodes[n]['card']:.0f}"
                     f"\ncost={g.nodes[n]['cost']:.0f}"
                  for n in g.nodes}

        nx.draw(g, pos,
                labels=labels,
                with_labels=True,
                node_size=node_size,
                node_color="#ADD8E6",
                font_size=8,
                ax=ax)

        ax.set_title("Join Tree", pad=20)
        ax.set_axis_off()
        plt.show()



class Query:
    def __init__(self, file_name: str, query_name: str, gamma: float | None = None) -> None:
        self.file_name = file_name
        self.name = query_name
        self.aliases: frozenset[str] = frozenset()
        self.joins: frozenset[frozenset[str]] = frozenset()
        self.cards: dict[frozenset[str], int] = {}
        self.cards_ce_error: dict[frozenset[str], int] = {}
        self.neighbors: dict[str, set[str]] = {}
        self.join_sels: dict[frozenset[str], float] = {}
        self.from_file()
        self._build_neighbors()
        self._compute_join_sels()
        if gamma is not None:
            self._get_noisy_cards(gamma)

    def _build_neighbors(self):
        self.neighbors = {a: set() for a in self.aliases}
        for edge in self.joins:
            a, b = tuple(edge)
            self.neighbors[a].add(b)
            self.neighbors[b].add(a)

    def _get_noisy_cards(self, gamma: float):
        self.cards_ce_error = get_noisy_cards(self.cards, gamma=gamma)

    def from_file(self) -> None:
        base = Path(__file__).parent.parent / "query_details" / self.file_name
        path = base / self.name
        data = json.loads(Path(path).read_text())

        aliases = set()
        joins = set()

        for row in data["relations"]:
            aliases.add(row["name"])
            self.cards[frozenset({row["name"]})] = int(row["cardinality"])

        for row in data["joins"]:
            a, b = row["relations"]
            joins.add(frozenset({a, b}))

        for row in data["sizes"]:
            self.cards[frozenset(row["relations"])] = int(row["cardinality"])

        self.aliases = frozenset(aliases)
        self.joins = frozenset(joins)

    def is_connected(self, s1: frozenset[str], s2: frozenset[str]) -> bool:
        return any(self.neighbors[a] & s2 for a in s1)

    def _compute_join_sels(self) -> None:
        for edge in self.joins:
            a, b = tuple(sorted(edge))
            ca = self.cards.get(frozenset({a}))
            cb = self.cards.get(frozenset({b}))
            cab = self.cards.get(edge)
            sel = float(cab) / (float(ca) * float(cb))
            self.join_sels[edge] = sel

    def query_graph(self, save_path: str | None = None):
        import matplotlib.pyplot as plt
        import networkx as nx

        g = nx.Graph()
        for alias in self.aliases:
            g.add_node(alias, cardinality=self.cards.get(frozenset({alias})))
        for edge in self.joins:
            lo, hi = edge
            g.add_edge(lo, hi)

        pos = nx.spring_layout(g, k=2.0)
        fig, ax = plt.subplots(figsize=(12, 8))
        labels = {node: f"{node}\n{g.nodes[node]['cardinality']:.0f}" for node in g.nodes}

        nx.draw(
            g,
            pos,
            labels=labels,
            with_labels=True,
            node_size=2500,
            node_color="#ADD8E6",
            font_size=8,
            ax=ax,
        )

        ax.set_title(f"Query: {self.name}", pad=20)
        ax.set_axis_off()

        if save_path:
            base = Path(__file__).parent.parent / "query_graphs" / save_path
            base.mkdir(parents=True, exist_ok=True)
            out = base / f"{self.name}.png"
            fig.savefig(out, bbox_inches="tight")
            plt.close(fig)
        else:
            plt.show()


























