from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class KnapsackInstance:
    weights: list[int]
    profits: list[int]
    capacity: int

    @staticmethod
    def random_instance(
        n: int,
        seed: int | None = None,
        w_min: int = 1,
        w_max: int = 10,
        p_min: int = 1,
        p_max: int = 10,
        capacity_ratio: float = 1.25,
    ) -> "KnapsackInstance":
        rng = random.Random(seed)
        weights = [rng.randint(w_min, w_max) for _ in range(n)]
        profits = [rng.randint(p_min, p_max) for _ in range(n)]
        capacity = max(1, int(capacity_ratio * n))
        return KnapsackInstance(weights, profits, capacity)

    def evaluate(self, solution: list[int]) -> tuple[int, int]:
        total_weight = sum(w * x for w, x in zip(self.weights, solution))
        total_profit = sum(p * x for p, x in zip(self.profits, solution))
        return total_weight, total_profit


def greedy_knapsack(instance: KnapsackInstance) -> tuple[list[int], int]:
    n = len(instance.weights)
    order = sorted(
        range(n),
        key=lambda i: instance.profits[i] / instance.weights[i],
        reverse=True,
    )
    solution = [0] * n
    total_weight = 0
    total_profit = 0
    for i in order:
        if total_weight + instance.weights[i] <= instance.capacity:
            solution[i] = 1
            total_weight += instance.weights[i]
            total_profit += instance.profits[i]
    return solution, total_profit


def local_search_knapsack(instance: KnapsackInstance, initial_solution: list[int]) -> tuple[list[int], int]:
    current = initial_solution[:]
    _, current_profit = instance.evaluate(current)
    n = len(current)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            candidate = current[:]
            candidate[i] = 1 - candidate[i]
            weight, profit = instance.evaluate(candidate)
            if weight <= instance.capacity and profit > current_profit:
                current = candidate
                current_profit = profit
                improved = True
                break
        if improved:
            continue
        for i in range(n):
            if current[i] == 1:
                for j in range(n):
                    if current[j] == 0:
                        candidate = current[:]
                        candidate[i] = 0
                        candidate[j] = 1
                        weight, profit = instance.evaluate(candidate)
                        if weight <= instance.capacity and profit > current_profit:
                            current = candidate
                            current_profit = profit
                            improved = True
                            break
                if improved:
                    break
    return current, current_profit


def _repair(solution: list[int], instance: KnapsackInstance, rng: random.Random) -> list[int]:
    repaired = solution[:]
    weight, _ = instance.evaluate(repaired)
    selected = [i for i, x in enumerate(repaired) if x == 1]
    while weight > instance.capacity and selected:
        i = rng.choice(selected)
        repaired[i] = 0
        weight -= instance.weights[i]
        selected.remove(i)
    return repaired


def simulated_annealing_knapsack(
    instance: KnapsackInstance,
    initial_solution: list[int],
    initial_temp: float = 200.0,
    cooling: float = 0.995,
    min_temp: float = 1e-3,
    iterations_per_temp: int = 100,
    seed: int | None = None,
) -> tuple[list[int], int]:
    rng = random.Random(seed)
    current = _repair(initial_solution, instance, rng)
    _, current_profit = instance.evaluate(current)
    best = current[:]
    best_profit = current_profit
    n = len(current)
    temp = initial_temp
    while temp > min_temp:
        for _ in range(iterations_per_temp):
            candidate = current[:]
            flips = 1 if rng.random() < 0.8 else 2
            for idx in rng.sample(range(n), flips):
                candidate[idx] = 1 - candidate[idx]
            candidate = _repair(candidate, instance, rng)
            _, candidate_profit = instance.evaluate(candidate)
            delta = candidate_profit - current_profit
            if delta > 0 or rng.random() < math.exp(delta / temp):
                current = candidate
                current_profit = candidate_profit
                if current_profit > best_profit:
                    best = current[:]
                    best_profit = current_profit
        temp *= cooling
    return best, best_profit
