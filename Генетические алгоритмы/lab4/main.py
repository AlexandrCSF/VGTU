import argparse
import json
import random
import statistics
import time
from pathlib import Path


def load_problem(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    supply = data["supply"]
    demand = data["demand"]
    costs = data["cost_matrix"]
    if len(supply) < 2 or len(demand) < 2:
        raise ValueError("Нужно не менее двух поставщиков и двух потребителей.")
    if any(not isinstance(x, (int, float)) or x <= 0 for x in supply + demand):
        raise ValueError("Объемы supply и demand должны быть положительными числами.")
    if abs(sum(supply) - sum(demand)) > 1e-9:
        raise ValueError("Задача несбалансирована: суммы supply и demand различаются.")
    if len(costs) != len(supply) or any(len(row) != len(demand) for row in costs):
        raise ValueError("Размер cost_matrix должен быть len(supply) x len(demand).")
    if any(not isinstance(x, (int, float)) or x < 0 for row in costs for x in row):
        raise ValueError("Стоимость перевозки должна быть неотрицательной.")
    return supply, demand, costs


def northwest_corner(supply, demand):
    """Формирование допустимого плана методом северо-западного угла."""
    a, b = supply[:], demand[:]
    x = [[0.0] * len(b) for _ in a]
    i = j = 0
    while i < len(a) and j < len(b):
        amount = min(a[i], b[j])
        x[i][j] = amount
        a[i] -= amount
        b[j] -= amount
        if abs(a[i]) < 1e-9:
            i += 1
        if j < len(b) and abs(b[j]) < 1e-9:
            j += 1
    return x


def objective(x, costs):
    return sum(x[i][j] * costs[i][j]
               for i in range(len(x)) for j in range(len(x[0])))


def valid(x, supply, demand, eps=1e-7):
    for i, amount in enumerate(supply):
        if abs(sum(x[i]) - amount) > eps:
            return False
    for j, amount in enumerate(demand):
        if abs(sum(x[i][j] for i in range(len(supply))) - amount) > eps:
            return False
    return all(v >= -eps for row in x for v in row)


def neighbor(center, rng):
    """2x2-перераспределение, сохраняющее все балансы."""
    rows, cols = len(center), len(center[0])
    if rows < 2 or cols < 2:
        return [r[:] for r in center]
    for _ in range(30):
        i1, i2 = rng.sample(range(rows), 2)
        j1, j2 = rng.sample(range(cols), 2)
        # +delta на главной диагонали, -delta на побочной
        limit = min(center[i1][j2], center[i2][j1])
        if limit > 1e-9:
            delta = rng.uniform(0.01, limit)
            result = [r[:] for r in center]
            result[i1][j1] += delta
            result[i2][j2] += delta
            result[i1][j2] -= delta
            result[i2][j1] -= delta
            return result
        # Обратное направление
        limit = min(center[i1][j1], center[i2][j2])
        if limit > 1e-9:
            delta = rng.uniform(0.01, limit)
            result = [r[:] for r in center]
            result[i1][j1] -= delta
            result[i2][j2] -= delta
            result[i1][j2] += delta
            result[i2][j1] += delta
            return result
    return [r[:] for r in center]


def bee_colony(supply, demand, costs, s=20, n=2, m=3,
               elite_bees=8, promising_bees=3, iterations=100, seed=None):
    if not (s > n + m):
        raise ValueError("Параметр s должен быть больше n + m.")
    if not (elite_bees > promising_bees >= 1):
        raise ValueError("Требуется elite_bees > promising_bees >= 1.")
    rng = random.Random(seed)
    best_plan = northwest_corner(supply, demand)
    best_cost = objective(best_plan, costs)
    population = [northwest_corner(supply, demand)]
    # Создаем разные допустимые планы случайными 2x2-преобразованиями
    while len(population) < s:
        candidate = [r[:] for r in population[rng.randrange(len(population))]]
        for _ in range(rng.randint(1, 8)):
            candidate = neighbor(candidate, rng)
        population.append(candidate)
    history = [best_cost]
    evaluations = len(population)

    for _ in range(iterations):
        population.sort(key=lambda x: objective(x, costs))
        elite = population[:n]
        promising = population[n:n + m]
        next_population = []
        for centers, bee_count in ((elite, elite_bees), (promising, promising_bees)):
            for center in centers:
                candidates = [center]
                for _ in range(bee_count):
                    candidate = neighbor(center, rng)
                    evaluations += 1
                    if valid(candidate, supply, demand):
                        candidates.append(candidate)
                next_population.append(min(candidates, key=lambda x: objective(x, costs)))
        while len(next_population) < s:
            candidate = northwest_corner(supply, demand)
            for _ in range(rng.randint(1, 10)):
                candidate = neighbor(candidate, rng)
            next_population.append(candidate)
            evaluations += 1
        population = next_population
        current = min(population, key=lambda x: objective(x, costs))
        current_cost = objective(current, costs)
        if current_cost < best_cost:
            best_plan, best_cost = current, current_cost
        history.append(best_cost)
    return best_plan, best_cost, history, evaluations


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", default="problem.json")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--s", type=int, default=20)
    parser.add_argument("--n", type=int, default=2)
    parser.add_argument("--m", type=int, default=3)
    parser.add_argument("--elite-bees", type=int, default=8)
    parser.add_argument("--promising-bees", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    supply, demand, costs = load_problem(args.problem)
    results = []
    for run in range(args.runs):
        plan, cost, history, evaluations = bee_colony(
            supply, demand, costs, args.s, args.n, args.m,
            args.elite_bees, args.promising_bees, args.iterations,
            args.seed + run)
        results.append((cost, plan, history, evaluations))
        print(f"Запуск {run + 1}: стоимость = {cost:.4f}; оценок = {evaluations}")
    best = min(results, key=lambda r: r[0])
    print("\\nЛучший план:")
    for row in best[1]:
        print("  " + "  ".join(f"{v:.2f}" for v in row))
    print(f"Минимальная стоимость: {best[0]:.4f}")
    print(f"Средняя стоимость: {statistics.mean(r[0] for r in results):.4f}")
    print(f"Проверка допустимости: {valid(best[1], supply, demand)}")


if __name__ == "__main__":
    main()
