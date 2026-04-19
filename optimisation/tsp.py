from __future__ import annotations

import math
import random
from dataclasses import dataclass


@dataclass
class TSPInstance:
    coords: list[tuple[float, float]]

    @staticmethod
    def random_instance(n: int, seed: int | None = None, scale: float = 1000.0) -> "TSPInstance":
        rng = random.Random(seed)
        coords = [(rng.uniform(0, scale), rng.uniform(0, scale)) for _ in range(n)]
        return TSPInstance(coords)

    def distance(self, i: int, j: int) -> float:
        x1, y1 = self.coords[i]
        x2, y2 = self.coords[j]
        return math.dist((x1, y1), (x2, y2))

    def tour_length(self, tour: list[int]) -> float:
        n = len(tour)
        return sum(self.distance(tour[i], tour[(i + 1) % n]) for i in range(n))


def greedy_tsp(instance: TSPInstance, start: int = 0) -> tuple[list[int], float]:
    n = len(instance.coords)
    unvisited = set(range(n))
    unvisited.remove(start)
    tour = [start]
    current = start
    while unvisited:
        nxt = min(unvisited, key=lambda city: instance.distance(current, city))
        unvisited.remove(nxt)
        tour.append(nxt)
        current = nxt
    return tour, instance.tour_length(tour)


def _two_opt_swap(tour: list[int], i: int, k: int) -> list[int]:
    return tour[:i] + tour[i : k + 1][::-1] + tour[k + 1 :]


def local_search_tsp(instance: TSPInstance, initial_tour: list[int]) -> tuple[list[int], float]:
    best = initial_tour[:]
    best_cost = instance.tour_length(best)
    n = len(best)
    improved = True
    while improved:
        improved = False
        for i in range(1, n - 1):
            for k in range(i + 1, n):
                candidate = _two_opt_swap(best, i, k)
                candidate_cost = instance.tour_length(candidate)
                if candidate_cost < best_cost:
                    best = candidate
                    best_cost = candidate_cost
                    improved = True
                    break
            if improved:
                break
    return best, best_cost


def simulated_annealing_tsp(
    instance: TSPInstance,
    initial_tour: list[int],
    initial_temp: float = 1000.0,
    cooling: float = 0.995,
    min_temp: float = 1e-3,
    iterations_per_temp: int = 50,
    seed: int | None = None,
) -> tuple[list[int], float]:
    rng = random.Random(seed)
    current = initial_tour[:]
    current_cost = instance.tour_length(current)
    best = current[:]
    best_cost = current_cost
    temp = initial_temp
    n = len(current)
    while temp > min_temp:
        for _ in range(iterations_per_temp):
            i, k = sorted(rng.sample(range(1, n), 2))
            candidate = _two_opt_swap(current, i, k)
            candidate_cost = instance.tour_length(candidate)
            delta = candidate_cost - current_cost
            if delta < 0 or rng.random() < math.exp(-delta / temp):
                current = candidate
                current_cost = candidate_cost
                if current_cost < best_cost:
                    best = current[:]
                    best_cost = current_cost
        temp *= cooling
    return best, best_cost
