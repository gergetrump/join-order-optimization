# Join order optimization with top-down greedy heuristics

My bachelor's thesis at the Technical University of Munich (2025) compares six top-down heuristics with bottom-up join ordering. On the Join Order Benchmark, top-down GJO2 reduced estimated plan cost but was more sensitive to cardinality errors than bottom-up GJO2.

## Try it

Run from the repository root with Python 3.10+ and the standard library.

```sh
python3 main.py
python3 -m unittest
```

The demo generates ten six-table queries per shape with seed 42. Each number is the geometric mean of plan cost divided by the dynamic programming optimum. Cost counts rows produced by joins. Lower is better.

| Join graph | Optimal (DPsize) | Bottom-up GJO2 | Top-down GJO2 |
| --- | ---: | ---: | ---: |
| Chain | 1.00 | 6.58 | 5.63 |
| Cycle | 1.00 | 1.59 | 1.14 |
| Star | 1.00 | 1.22 | 1.08 |
| Grid | 1.00 | 1.33 | 1.07 |

The [original experiments](helpers/) and [plots](evaluation/) use the optional packages in `requirements.txt`. The external Join Order Benchmark cardinality files are omitted.
