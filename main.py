from __future__ import annotations

import argparse
from statistics import mean

from optimisation.knapsack import (
    KnapsackInstance,
    greedy_knapsack,
    local_search_knapsack,
    simulated_annealing_knapsack,
)
from optimisation.tsp import TSPInstance, greedy_tsp, local_search_tsp, simulated_annealing_tsp


def run_tsp(n: int, seed: int) -> dict[str, float]:
    instance = TSPInstance.random_instance(n, seed=seed)
    greedy_tour, greedy_cost = greedy_tsp(instance, start=0)
    _, local_cost = local_search_tsp(instance, greedy_tour)
    _, sa_cost = simulated_annealing_tsp(instance, greedy_tour, seed=seed)
    return {"greedy": greedy_cost, "local_search": local_cost, "simulated_annealing": sa_cost}


def run_knapsack(n: int, seed: int) -> dict[str, int]:
    instance = KnapsackInstance.random_instance(n, seed=seed)
    greedy_solution, greedy_profit = greedy_knapsack(instance)
    _, local_profit = local_search_knapsack(instance, greedy_solution)
    _, sa_profit = simulated_annealing_knapsack(instance, greedy_solution, seed=seed)
    return {"greedy": greedy_profit, "local_search": local_profit, "simulated_annealing": sa_profit}


def benchmark(sizes: list[int], repeats: int, seed: int) -> None:
    print("TSP")
    for n in sizes:
        rows = [run_tsp(n, seed + r) for r in range(repeats)]
        print(
            f"n={n:4d} | greedy={mean([r['greedy'] for r in rows]):.2f} | "
            f"local={mean([r['local_search'] for r in rows]):.2f} | "
            f"sa={mean([r['simulated_annealing'] for r in rows]):.2f}"
        )
    print()
    print("Knapsack")
    for n in sizes:
        rows = [run_knapsack(n, seed + r) for r in range(repeats)]
        print(
            f"n={n:4d} | greedy={mean([r['greedy'] for r in rows]):.2f} | "
            f"local={mean([r['local_search'] for r in rows]):.2f} | "
            f"sa={mean([r['simulated_annealing'] for r in rows]):.2f}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark(args.sizes, args.repeats, args.seed)


if __name__ == "__main__":
    main()
