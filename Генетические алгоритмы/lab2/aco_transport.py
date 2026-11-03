#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Лабораторная работа № 2 по дисциплине «Генетические алгоритмы». Вариант 4.

Решение сбалансированной транспортной задачи муравьиным алгоритмом (ACO).

Требования варианта 4:
  * решение — план перевозок x_ij (матрица m×n), муравей строит его,
    последовательно выбирая пары «поставщик i — потребитель j»;
  * вероятностный выбор пары: p_ij ~ (tau_ij)^alpha * (eta_ij)^beta,
    эвристическая привлекательность eta_ij = 1/(c_ij + eps);
  * по выбранной паре перевозится максимально возможный объём
    x_ij = min(остаток запаса i, остаток потребности j);
  * феромон хранится на парах «поставщик–потребитель»; после каждой итерации
    выполняется испарение и отложение Q/L_k на парах с ненулевой перевозкой;
  * проверка: размеры матрицы, положительность запасов и потребностей,
    неотрицательность стоимостей, равенство суммарных запасов и потребностей.

Исходные данные задачи читаются из problem.json, параметры алгоритма —
из отдельного aco_params.json (по условию они не смешиваются).

Примеры запуска:
    python aco_transport.py
    python aco_transport.py problem.json --verbose --plot
    python aco_transport.py problem.json --runs 5 --plot
    python aco_transport.py problem.json --experiments
    python aco_transport.py problem2.json --exact
"""

import argparse
import json
import math
import random
import statistics
import sys
import time

EPS = 1e-9

DEFAULT_PARAMS = {
    "ants": 20,          # M — число муравьёв
    "iterations": 60,    # K — число итераций
    "alpha": 1.0,        # влияние феромона
    "beta": 2.0,         # влияние эвристической привлекательности
    "rho": 0.1,          # коэффициент испарения (0 < rho < 1)
    "Q": 100.0,          # масштаб дополнительного феромона
    "tau0": 1.0,         # начальный уровень феромона
}


# --------------------------------------------------------------------------
# Чтение и проверка исходных данных
# --------------------------------------------------------------------------

def _is_number(value):
    """True для конечного int/float (bool не считается числом)."""
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def load_problem(path):
    """Читает и проверяет JSON-файл задачи. Возвращает (supply, demand, cost)."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        raise SystemExit(f"Ошибка: файл задачи не найден: {path}")
    except json.JSONDecodeError as e:
        raise SystemExit(f"Ошибка: файл {path} не является корректным JSON: {e}")

    errors = []
    if not isinstance(data, dict):
        raise SystemExit("Ошибка: содержимое файла задачи должно быть JSON-объектом")

    supply = data.get("supply")
    demand = data.get("demand")
    cost = data.get("cost_matrix")

    for name, values in (("supply", supply), ("demand", demand)):
        if not isinstance(values, list) or len(values) == 0:
            errors.append(f'поле "{name}" должно быть непустым массивом чисел')
        else:
            for i, v in enumerate(values):
                if not _is_number(v) or v <= 0:
                    errors.append(f"{name}[{i}] = {v!r}: ожидается положительное число")

    m = len(supply) if isinstance(supply, list) else 0
    n = len(demand) if isinstance(demand, list) else 0

    if not isinstance(cost, list) or len(cost) != m:
        expected = m if m else "равное длине supply"
        errors.append(f'поле "cost_matrix" должно быть массивом из {expected} строк')
    else:
        for i, row in enumerate(cost):
            if not isinstance(row, list) or len(row) != n:
                errors.append(f"cost_matrix[{i}]: ожидается строка длины {n} "
                              f"(по числу потребителей)")
                continue
            for j, c in enumerate(row):
                if not _is_number(c) or c < 0:
                    errors.append(f"cost_matrix[{i}][{j}] = {c!r}: ожидается "
                                  f"неотрицательное число")

    if (isinstance(supply, list) and isinstance(demand, list)
            and supply and demand
            and all(_is_number(v) for v in supply + demand)):
        total_a = sum(supply)
        total_b = sum(demand)
        if abs(total_a - total_b) > 1e-7:
            errors.append(f"задача не сбалансирована: сумма запасов {total_a:g} "
                          f"не равна сумме потребностей {total_b:g}")

    if errors:
        print("Файл задачи не прошёл проверку корректности:")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)

    return supply, demand, cost


def load_params(path):
    """Читает JSON-файл параметров ACO, недостающие берёт из DEFAULT_PARAMS."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        print(f"Файл параметров {path} не найден — используются параметры по умолчанию")
        return dict(DEFAULT_PARAMS)
    except json.JSONDecodeError as e:
        raise SystemExit(f"Ошибка: файл {path} не является корректным JSON: {e}")

    if not isinstance(data, dict):
        raise SystemExit("Ошибка: файл параметров должен содержать JSON-объект")

    unknown = set(data) - set(DEFAULT_PARAMS)
    if unknown:
        raise SystemExit(
            "Ошибка: неизвестные параметры: " + ", ".join(sorted(unknown))
            + "\nДопустимые имена: " + ", ".join(sorted(DEFAULT_PARAMS)))

    errors = []
    params = dict(DEFAULT_PARAMS)

    int_limits = {"ants": 1, "iterations": 1}
    for key, low in int_limits.items():
        if key in data:
            v = data[key]
            if not isinstance(v, int) or isinstance(v, bool) or v < low:
                errors.append(f"{key}: ожидается целое число не меньше {low}")
            else:
                params[key] = v

    nonnegative = {"alpha": 0.0, "beta": 0.0}
    for key, low in nonnegative.items():
        if key in data:
            v = data[key]
            if not _is_number(v) or v < low:
                errors.append(f"{key}: ожидается число не меньше {low:g}")
            else:
                params[key] = v

    if "rho" in data:
        v = data["rho"]
        if not _is_number(v) or not 0.0 < v < 1.0:
            errors.append("rho: ожидается число строго между 0 и 1")
        else:
            params["rho"] = v

    for key in ("Q", "tau0"):
        if key in data:
            v = data[key]
            if not _is_number(v) or v <= 0:
                errors.append(f"{key}: ожидается положительное число")
            else:
                params[key] = v

    if errors:
        print("Файл параметров не прошёл проверку корректности:")
        for e in errors:
            print("  -", e)
        raise SystemExit(1)

    return params


# --------------------------------------------------------------------------
# Муравьиный алгоритм
# --------------------------------------------------------------------------

class AntColonyTransport:
    """Муравьиный алгоритм для сбалансированной транспортной задачи (вариант 4)."""

    def __init__(self, supply, demand, cost, params, rng):
        self.supply = supply
        self.demand = demand
        self.cost = cost
        self.m = len(supply)          # число поставщиков
        self.n = len(demand)          # число потребителей

        self.ants = params["ants"]
        self.iterations = params["iterations"]
        self.alpha = params["alpha"]
        self.beta = params["beta"]
        self.rho = params["rho"]
        self.Q = params["Q"]
        self.tau0 = params["tau0"]

        # феромон на парах «поставщик–потребитель»
        self.tau = [[self.tau0] * self.n for _ in range(self.m)]
        # эвристическая привлекательность: eta_ij = 1/(c_ij + eps)
        self.eta = [[1.0 / (self.cost[i][j] + EPS) for j in range(self.n)]
                    for i in range(self.m)]
        self.rng = rng

    # --- построение решения одним муравьём ---------------------------------

    def construct_solution(self):
        """Один муравей последовательно строит допустимый план перевозок.

        На каждом шаге среди поставщиков с остатком запаса и потребителей
        с неудовлетворённой потребностью вероятностно выбирается пара (i, j),
        по которой перевозится максимально возможный объём.
        """
        rem_a = list(self.supply)
        rem_b = list(self.demand)
        plan = [[0] * self.n for _ in range(self.m)]
        total_cost = 0
        while True:
            suppliers = [i for i in range(self.m) if rem_a[i] > EPS]
            consumers = [j for j in range(self.n) if rem_b[j] > EPS]
            if not suppliers or not consumers:
                break
            i, j = self._choose_pair(suppliers, consumers)
            volume = min(rem_a[i], rem_b[j])
            plan[i][j] += volume
            total_cost += self.cost[i][j] * volume
            rem_a[i] -= volume
            rem_b[j] -= volume
        return plan, total_cost

    def _choose_pair(self, suppliers, consumers):
        """Вероятностный выбор пары (i, j) по формуле (2.1) — рулетка."""
        weights = []
        total = 0.0
        for i in suppliers:
            tau_i = self.tau[i]
            eta_i = self.eta[i]
            for j in consumers:
                w = (tau_i[j] ** self.alpha) * (eta_i[j] ** self.beta)
                weights.append(((i, j), w))
                total += w
        if total <= 0.0:
            return weights[self.rng.randrange(len(weights))][0]
        r = self.rng.random()
        acc = 0.0
        for pair, w in weights:
            acc += w / total
            if r < acc:
                return pair
        return weights[-1][0]

    # --- обновление феромона -------------------------------------------------

    def _update_pheromone(self, solutions):
        """Формула (2.2): испарение на всех парах + отложение Q/L_k (2.3)."""
        for i in range(self.m):
            tau_row = self.tau[i]
            keep = 1.0 - self.rho
            for j in range(self.n):
                tau_row[j] *= keep
        for plan, cost_value in solutions:
            # при L_k = 0 добавка Q/(1 + L_k) = Q
            deposit = self.Q / cost_value if cost_value > EPS else self.Q
            for i in range(self.m):
                plan_row = plan[i]
                tau_row = self.tau[i]
                for j in range(self.n):
                    if plan_row[j] > EPS:
                        tau_row[j] += deposit

    # --- основной цикл -----------------------------------------------------

    def run(self, verbose=False):
        best_plan = None
        best_cost = None
        best_iter = 0
        history = []               # лучшее за всё время по итерациям
        iter_best_history = []     # лучшее за итерацию

        for it in range(1, self.iterations + 1):
            solutions = [self.construct_solution() for _ in range(self.ants)]
            costs = [c for _plan, c in solutions]
            it_best = min(costs)
            iter_best_history.append(it_best)
            if best_cost is None or it_best < best_cost - EPS:
                best_cost = it_best
                best_idx = costs.index(it_best)
                best_plan = [row[:] for row in solutions[best_idx][0]]
                best_iter = it
            history.append(best_cost)

            if verbose and (it == 1 or it % 10 == 0):
                print(f"  итерация {it:3d}: лучшее за итерацию = {it_best:g}, "
                      f"лучшее за всё время = {best_cost:g}")

            self._update_pheromone(solutions)

        return {
            "plan": best_plan,
            "cost": best_cost,
            "iterations": self.iterations,
            "best_iter": best_iter,
            "history": history,
            "iter_best_history": iter_best_history,
        }


# --------------------------------------------------------------------------
# Точное решение (LP) и график сходимости
# --------------------------------------------------------------------------

def exact_solution(supply, demand, cost):
    """Точное решение транспортной задачи линейного программирования.

    Требует установленного scipy; при его отсутствии возвращает None.
    """
    try:
        from scipy.optimize import linprog
    except ImportError:
        return None
    m, n = len(supply), len(demand)
    c = [cost[i][j] for i in range(m) for j in range(n)]
    A_eq, b_eq = [], []
    for i in range(m):
        row = [0.0] * (m * n)
        for j in range(n):
            row[i * n + j] = 1.0
        A_eq.append(row)
        b_eq.append(float(supply[i]))
    for j in range(n):
        row = [0.0] * (m * n)
        for i in range(m):
            row[i * n + j] = 1.0
        A_eq.append(row)
        b_eq.append(float(demand[j]))
    res = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None))
    if not res.success:
        return None
    plan = [[res.x[i * n + j] for j in range(n)] for i in range(m)]
    return {"cost": res.fun, "plan": plan}


def plot_convergence(series, filename, title):
    """Строит график лучшего за всё время значения по итерациям.

    series — список пар (подпись, список значений по итерациям).
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib не установлен — график не построен "
              "(pip install matplotlib)")
        return False
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, history in series:
        ax.plot(range(1, len(history) + 1), history, label=label)
    ax.set_xlabel("Итерация")
    ax.set_ylabel("Лучшая стоимость за всё время")
    ax.set_title(title)
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    plt.close(fig)
    print(f"График сохранён: {filename}")
    return True


# --------------------------------------------------------------------------
# Вывод результатов
# --------------------------------------------------------------------------

def print_plan(supply, demand, cost, plan, title):
    m, n = len(supply), len(demand)
    print()
    print(title)
    header = "пост./потр."[:12].ljust(12)
    for j in range(n):
        header += f"{'B' + str(j + 1):>10}"
    header += f"{'запас':>10}"
    print(header)
    for i in range(m):
        row = f"{'A' + str(i + 1):<12}"
        for j in range(n):
            row += f"{plan[i][j]:>10g}"
        row += f"{supply[i]:>10g}"
        print(row)
    footer = f"{'потребн.':<12}"
    for j in range(n):
        footer += f"{demand[j]:>10g}"
    print(footer)

    balanced = True
    for i in range(m):
        if abs(sum(plan[i]) - supply[i]) > 1e-6:
            balanced = False
    for j in range(n):
        if abs(sum(plan[i][j] for i in range(m)) - demand[j]) > 1e-6:
            balanced = False
    verdict = ("OK — суммы по строкам равны запасам, по столбцам — потребностям"
               if balanced else "НАРУШЕНО")
    print(f"Проверка балансов: {verdict}")
    total = sum(cost[i][j] * plan[i][j] for i in range(m) for j in range(n))
    print(f"Суммарная стоимость перевозок: {total:g}")


# --------------------------------------------------------------------------
# Эксперименты с параметрами
# --------------------------------------------------------------------------

def run_experiments(supply, demand, cost, params, seed, runs_per_setting=5):
    studies = [
        ("alpha", "влияние коэффициента alpha (вес феромона)",
         [0.0, 0.5, 1.0, 2.0, 3.0]),
        ("beta", "влияние коэффициента beta (вес эвристики)",
         [0.0, 1.0, 2.0, 4.0, 6.0]),
        ("rho", "влияние коэффициента испарения rho",
         [0.01, 0.1, 0.3, 0.5, 0.7]),
    ]
    for s_idx, (key, title, values) in enumerate(studies):
        print()
        print(f"Эксперимент: {title}")
        print(f"{'значение':>10} {'лучшее':>12} {'среднее':>12} "
              f"{'макс':>12} {'СКО':>10} {'время, с':>10}")
        for v_idx, value in enumerate(values):
            p = dict(params)
            p[key] = value
            costs = []
            t0 = time.perf_counter()
            for k in range(runs_per_setting):
                s = None if seed is None else seed + 100000 * s_idx + 1000 * v_idx + k
                aco = AntColonyTransport(supply, demand, cost, p, random.Random(s))
                costs.append(aco.run()["cost"])
            dt = (time.perf_counter() - t0) / runs_per_setting
            print(f"{value:>10g} {min(costs):>12g} {statistics.mean(costs):>12.3f} "
                  f"{max(costs):>12g} {statistics.pstdev(costs):>10.3f} {dt:>10.3f}")


# --------------------------------------------------------------------------
# Точка входа
# --------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Муравьиный алгоритм решения транспортной задачи (вариант 4)")
    parser.add_argument("problem", nargs="?", default="problem.json",
                        help="JSON-файл с исходными данными задачи (по умолчанию problem.json)")
    parser.add_argument("--params", default="aco_params.json",
                        help="JSON-файл с параметрами ACO (по умолчанию aco_params.json)")
    parser.add_argument("--runs", type=int, default=1,
                        help="число независимых запусков (по умолчанию 1)")
    parser.add_argument("--seed", type=int, default=None,
                        help="начальное зерно генератора случайных чисел")
    parser.add_argument("--verbose", action="store_true",
                        help="печатать прогресс по итерациям (при одном запуске)")
    parser.add_argument("--plot", action="store_true",
                        help="построить график сходимости (convergence.png, нужен matplotlib)")
    parser.add_argument("--experiments", action="store_true",
                        help="исследовать влияние alpha, beta, rho (таблицы)")
    parser.add_argument("--exact", action="store_true",
                        help="сравнить с точным решением LP (нужен scipy)")
    return parser.parse_args()


def main():
    # Чтобы кириллица не ломалась в консоли Windows.
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    args = parse_args()
    if args.runs < 1:
        raise SystemExit("Ошибка: число запусков должно быть не меньше 1")

    supply, demand, cost = load_problem(args.problem)
    params = load_params(args.params)

    if args.experiments:
        run_experiments(supply, demand, cost, params, args.seed)
        return

    print("=" * 68)
    print("Лабораторная работа № 2. Вариант 4. Транспортная задача (ACO)")
    print("=" * 68)
    print(f"Файл задачи: {args.problem}")
    print(f"Поставщиков: {len(supply)}, потребителей: {len(demand)}, "
          f"суммарный объём: {sum(supply):g}")
    print("Проверка входных данных: OK")
    print(f"Параметры ACO: муравьёв M = {params['ants']}, итераций K = "
          f"{params['iterations']}, alpha = {params['alpha']:g}, "
          f"beta = {params['beta']:g}, rho = {params['rho']:g}, "
          f"Q = {params['Q']:g}, tau0 = {params['tau0']:g}")
    print()

    results = []
    for run_no in range(1, args.runs + 1):
        seed = None if args.seed is None else args.seed + run_no - 1
        aco = AntColonyTransport(supply, demand, cost, params, random.Random(seed))
        start_time = time.perf_counter()
        result = aco.run(verbose=(args.verbose and args.runs == 1))
        result["time"] = time.perf_counter() - start_time
        results.append(result)
        print(f"Запуск {run_no:2d}: стоимость = {result['cost']:g}, "
              f"лучшая итерация = {result['best_iter']} "
              f"({result['time']:.2f} c)")

    if args.runs > 1:
        costs = [r["cost"] for r in results]
        print()
        print(f"Устойчивость по {args.runs} запускам:")
        print(f"  лучшее значение ЦФ  = {min(costs):g}")
        print(f"  среднее значение ЦФ = {statistics.mean(costs):g}")
        print(f"  максимальное значение ЦФ = {max(costs):g}")
        print(f"  СКО значений ЦФ     = {statistics.pstdev(costs):g}")

    best = min(results, key=lambda r: r["cost"])
    print_plan(supply, demand, cost, best["plan"],
               f"Лучший найденный план перевозок (стоимость {best['cost']:g}, "
               f"итерация {best['best_iter']})")

    if args.exact:
        exact = exact_solution(supply, demand, cost)
        if exact is None:
            print("\nТочное решение не получено: scipy не установлен "
                  "(pip install scipy)")
        else:
            print(f"\nТочное решение (линейное программирование): "
                  f"стоимость = {exact['cost']:g}")
            gap = best["cost"] - exact["cost"]
            if exact["cost"] > 0:
                percent = gap / exact["cost"] * 100.0
                print(f"Отклонение ACO от оптимума: {gap:g} ({percent:.2f}%)")
            else:
                print(f"Отклонение ACO от оптимума: {gap:g}")

    if args.plot:
        if args.runs == 1:
            series = [("лучшее за всё время", best["history"])]
            plot_convergence(series, "convergence.png",
                             "График сходимости муравьиного алгоритма")
        else:
            series = [(f"запуск {k + 1}", r["history"])
                      for k, r in enumerate(results)]
            plot_convergence(series, "convergence.png",
                             f"Сходимость при {args.runs} запусках")


if __name__ == "__main__":
    main()
