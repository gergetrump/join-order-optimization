import random
import math
import itertools
import json
from pathlib import Path
import hashlib
from typing import Iterable

card_class_range = {"S": (10, 100), "M": (100, 1_000), "L": (1_000, 10_000), "XL": (10_000, 100_000)}
card_proportions = [0.15, 0.30, 0.35, 0.20]
dom_class_range = {"S": (2, 10), "M": (10, 100), "L": (100, 500), "XL": (500, 1_000)}
dom_proportions = [0.05, 0.50, 0.30, 0.15]


def rng_for_key(aliases: frozenset[str], seed: int) -> random.Random:
    # deterministic rng. Stable noise per subplan across runs
    key = f"{seed}|{','.join(sorted(aliases))}"
    digest = hashlib.sha256(key.encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "little"))


class GenRelation:
    def __init__(self, idx: int, alias: str, base_table: str, card: int, dom_size: int):
        self.idx = idx
        self.alias = alias
        self.base_table = base_table
        self.card = card
        self.dom_size = dom_size


def _gen_relations(rand: random.Random, n_rels: int) -> list[GenRelation]:
    card_classes: list[str] = rand.choices(
        list(card_class_range),
        weights=card_proportions,
        k=n_rels
    )  # e.g. ['M','L','XL','S','L'] for k = 5

    dom_classes: list[str] = rand.choices(
        list(dom_class_range),
        weights=dom_proportions,
        k=n_rels
    )  # e.g. ['M','L','XL','S','L'] for k = 5

    rels: list[GenRelation] = []

    for i, (c_class, d_class) in enumerate(zip(card_classes, dom_classes)):
        # draw actual cardinality
        lo, hi = card_class_range[c_class]
        card = rand.randint(lo, hi)

        # draw actual domain size
        lo, hi = dom_class_range[d_class]
        dom = rand.randint(lo, hi)
        dom = min(dom, card)

        rels.append(GenRelation(i, f"r{i}", f"R{i}", card, dom))

    return rels


def _gen_joins(shape: str, n_rels: int) -> list[frozenset[int]]:
    idx = range(n_rels)
    if shape == "chain":
        pairs = [frozenset({i, i + 1}) for i in idx if i + 1 < n_rels]
    elif shape == "star":
        pairs = [frozenset({0, i}) for i in idx if i > 0]
    elif shape == "cycle":
        pairs = [frozenset({i, i + 1}) for i in idx if i + 1 < n_rels]
        pairs.append(frozenset({n_rels - 1, 0}))
    elif shape == "grid":
        k = math.ceil(math.sqrt(n_rels))
        pairs = []
        for i in idx:
            row, col = divmod(i, k)
            if col + 1 < k and i + 1 < n_rels:
                pairs.append(frozenset({i, i + 1}))
            if row + 1 < k and i + k < n_rels:
                pairs.append(frozenset({i, i + k}))
    elif shape == "clique":
        pairs = [frozenset(c) for c in itertools.combinations(idx, 2)]
    else:
        raise ValueError(f"unknown shape {shape}")
    return pairs


def _fill_intermediate_cards_with_max_child(
        sizes: dict[frozenset[int], int],
        rels: list[GenRelation],
        joins: list[frozenset[int]],
        sigma: int = 2.5,
        coverage: float = 0.8,  # per-join coverage (0, 1]
        seed: int = 42
) -> None:
    def _rng_for_scope(scope: Iterable[int], rels: list[GenRelation], seed: int) -> random.Random:
        key = f"{seed}|{','.join(sorted(rels[i].alias for i in scope))}"
        return random.Random(key)

    def _noise_factor(scope: Iterable[int]) -> float:
        if sigma <= 0:
            return 1.0
        rng = _rng_for_scope(scope, rels, seed)
        f = rng.lognormvariate(0.0, sigma)  # median = 1
        return f

    def is_connected(subset: set[int]) -> bool:
        if not subset:
            return False
        start = next(iter(subset))
        stack = [start]
        seen = {start}
        while stack:
            u = stack.pop()
            for v in adj.get(u, ()):
                if v in subset and v not in seen:
                    seen.add(v)
                    stack.append(v)
        return len(seen) == len(subset)

    nodes = {i for e in joins for i in e} or set(range(len(rels)))
    adj = {i: set() for i in nodes}
    for e in joins:
        a, b = tuple(e)
        adj[a].add(b)
        adj[b].add(a)

    for k in range(3, len(nodes) + 1):
        for subset in itertools.combinations(nodes, k):
            sub = frozenset(subset)
            if sub in sizes:
                continue
            if not is_connected(set(subset)):
                continue
            pair_keys = [
                frozenset({a, b})
                for a, b in itertools.combinations(subset, 2)
                if frozenset({a, b}) in sizes
            ]
            if pair_keys:
                base = max(sizes[p] for p in pair_keys)
                est = base * (coverage ** (k - 1))
                est = est * _noise_factor(subset)
                sizes[sub] = max(1, int(round(est)))


def _generate_synthetic_queries(rand: random.Random, shape: str, n_rels: int) -> str:
    rels: list[GenRelation] = _gen_relations(rand, n_rels)
    joins: list[frozenset[int]] = _gen_joins(shape, n_rels)
    sizes: dict[frozenset[int], int] = {}

    relations_json: list[dict[str, list[str] | int]] = [
        {
            "name": r.alias,
            "baseTable": r.base_table,
            "cardinality": r.card,
            "unfilteredCardinality": r.card
        }
        for r in rels
    ]
    joins_json: list[dict[str, list[str]]] = []
    sizes_json: list[dict[str, list[str] | int]] = []

    for join in sorted(joins, key=lambda j: tuple(sorted(j))):
        a, b = sorted(join)
        rel_a: GenRelation = rels[a]
        rel_b: GenRelation = rels[b]
        sigma: float = 1 / min(rel_a.dom_size, rel_b.dom_size)
        join_card: int = int(sigma * rel_a.card * rel_b.card)

        sizes[frozenset({a, b})] = join_card

        joins_json.append({
            "relations": [rel_a.alias, rel_b.alias]
        })

        sizes_json.append({
            "relations": [rel_a.alias, rel_b.alias],
            "cardinality": join_card
        })

    _fill_intermediate_cards_with_max_child(sizes, rels, joins)

    for aliases, card in sizes.items():
        if len(aliases) > 2:
            names = [rels[i].alias for i in sorted(aliases)]
            sizes_json.append({
                "relations": names,
                "cardinality": card
            })

    qdict = {
        "name": f"{shape}_{n_rels}rel",
        "relations": relations_json,
        "joins": joins_json,
        "sizes": sizes_json
    }

    keys = list(qdict.keys())
    lines = ["{"]

    for pos, key in enumerate(keys):
        val = qdict[key]
        is_last = pos == len(keys) - 1
        comma = "," if not is_last else ""

        if isinstance(val, list):
            lines.append(f' "{key}": [')
            for j, el in enumerate(val):
                el_comma = "," if j < len(val) - 1 else ""
                lines.append(f'  {json.dumps(el, separators=(", ", ": "))}{el_comma}')
            lines.append(f' ]{comma}')
        else:
            lines.append(f' "{key}": {json.dumps(val)}{comma}')

    lines.append("}")
    return "\n".join(lines)


def generate_n_queries(
        shape: str,
        n_rels: int,
        samples: int,
        seed: int = 42,
        out_base: Path | None = None,
        out_dir: str = "gen_details",
):
    if out_base is None:
        out_base = Path(__file__).parent.parent
    out_dir = out_base / "query_details" / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rand = random.Random(seed)
    for i in range(samples):
        txt = _generate_synthetic_queries(rand, shape, n_rels)
        filename = f"{shape}_{n_rels}rel_{i}.json"
        file_path = out_dir / filename  # <-- join filename
        file_path.write_text(txt)  # <-- write to that file


if __name__ == "__main__":
    for s in ["chain", "cycle", "star", "grid"]:
        for n in range(5, 18):
            print(s, n)
            generate_n_queries(s, n, 30, 42)
