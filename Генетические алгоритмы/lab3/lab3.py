#!/usr/bin/env python3
"""
Имитация отжига для задачи минимизации суммарного опоздания.
Вариант 4. Законы охлаждения: Больцман и Коши.
"""

import json
import math
import random
import sys
from dataclasses import dataclass
from typing import List, Tuple, Optional
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ------------------------- Модель данных -------------------------

@dataclass
class Job:
    id: int
    duration: float
    due: float


# ------------------------- Загрузка и валидация -------------------------

def load_problem(path: str) -> List[Job]:
    """Считывает и валидирует problem.json."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        sys.exit(f"Ошибка: файл '{path}' не найден.")
    except json.JSONDecodeError as e:
        sys.exit(f"Ошибка JSON в '{path}': {e}")

    if not isinstance(data, dict) or "jobs" not in data:
        sys.exit("Ошибка структуры: ожидается объект с ключом 'jobs'.")

    raw_jobs = data["jobs"]
    if not isinstance(raw_jobs, list) or len(raw_jobs) == 0:
        sys.exit("Ошибка: 'jobs' должен быть непустым списком.")

    jobs: List[Job] = []
    seen_ids = set()
    for idx, item in enumerate(raw_jobs):
        if not isinstance(item, dict):
            sys.exit(f"Ошибка: элемент jobs[{idx}] должен быть объектом.")
        for key in ("id", "duration", "due"):
            if key not in item:
                sys.exit(f"Ошибка: jobs[{idx}] не содержит поле '{key}'.")
        jid = item["id"]
        dur = item["duration"]
        due = item["due"]

        if not isinstance(jid, int) or isinstance(jid, bool):
            sys.exit(f"Ошибка: jobs[{idx}].id должен быть целым числом.")
        if jid in seen_ids:
            sys.exit(f"Ошибка: повторяющийся id={jid}.")
        seen_ids.add(jid)

        if not isinstance(dur, (int, float)) or isinstance(dur, bool) or dur <= 0:
            sys.exit(f"Ошибка: jobs[{idx}].duration должно быть > 0.")
        if not isinstance(due, (int, float)) or isinstance(due, bool) or due < 0:
            sys.exit(f"Ошибка: jobs[{idx}].due должно быть >= 0.")

        jobs.append(Job(id=jid, duration=float(dur), due=float(due)))

    return jobs


# ------------------------- Целевая функция -------------------------

def compute_schedule(order: List[int], jobs_by_id: dict) -> Tuple[float, List[float], List[float]]:
    """
    По порядку id возвращает (F, completion_times, tardiness).
    """
    t = 0.0
    total_tardiness = 0.0
    completions: List[float] = []
    tardiness: List[float] = []
    for jid in order:
        job = jobs_by_id[jid]
        t += job.duration
        tard = max(0.0, t - job.due)
        completions.append(t)
        tardiness.append(tard)
        total_tardiness += tard
    return total_tardiness, completions, tardiness


def objective(order: List[int], jobs_by_id: dict) -> float:
    return compute_schedule(order, jobs_by_id)[0]


# ------------------------- Имитация отжига -------------------------

def simulated_annealing(
    jobs: List[Job],
    T0: float,
    K: int,
    law: str,               # "boltzmann" или "cauchy"
    rng: random.Random,
    record_history: bool = True,
) -> Tuple[List[int], float, List[float]]:
    """
    Возвращает (best_order, best_value, history_best_per_step).
    """
    jobs_by_id = {j.id: j for j in jobs}
    ids = [j.id for j in jobs]
    n = len(ids)

    # Начальное решение — случайная перестановка
    current = ids[:]
    rng.shuffle(current)
    current_val = objective(current, jobs_by_id)

    best = current[:]
    best_val = current_val

    history: List[float] = []

    for k in range(K + 1):
        # Температура: k=0 -> T0; на K-м шаге -> малое значение
        # Используем k+1 в знаменателе, чтобы избежать деления на ноль.
        if law == "boltzmann":
            T = T0 / math.log(k + 2.0)
        elif law == "cauchy":
            T = T0 / (k + 1.0)
        else:
            raise ValueError(f"Неизвестный закон охлаждения: {law}")

        if record_history:
            history.append(best_val)

        if k == K:
            break

        # Сосед: обмен двух случайных работ
        if n < 2:
            continue
        i, j = rng.sample(range(n), 2)
        neighbor = current[:]
        neighbor[i], neighbor[j] = neighbor[j], neighbor[i]
        neighbor_val = objective(neighbor, jobs_by_id)

        delta = neighbor_val - current_val
        if delta <= 0 or rng.random() < math.exp(-delta / T):
            current = neighbor
            current_val = neighbor_val
            if current_val < best_val:
                best = current[:]
                best_val = current_val

    return best, best_val, history


# ------------------------- Вывод решения -------------------------

def print_solution(order: List[int], jobs_by_id: dict, title: str = "Решение"):
    F, comps, tards = compute_schedule(order, jobs_by_id)
    print(f"\n=== {title} ===")
    print(f"{'Поз':>4} {'ID':>4} {'p':>6} {'d':>6} {'C':>8} {'Tard':>8}")
    for pos, (jid, c, t) in enumerate(zip(order, comps, tards), start=1):
        job = jobs_by_id[jid]
        print(f"{pos:>4} {jid:>4} {job.duration:>6.1f} {job.due:>6.1f} {c:>8.1f} {t:>8.1f}")
    print(f"Суммарное опоздание F = {F:.2f}")
    return F


# ------------------------- Эксперименты -------------------------

def run_single_config(
    jobs: List[Job],
    T0: float,
    K: int,
    law: str,
    seeds: List[int],
) -> dict:
    """Несколько запусков при фиксированных T0, K, законе."""
    values = []
    best_order = None
    best_val = math.inf
    history_of_best_run = None

    for seed in seeds:
        rng = random.Random(seed)
        order, val, hist = simulated_annealing(jobs, T0, K, law, rng, record_history=True)
        values.append(val)
        if val < best_val:
            best_val = val
            best_order = order
            history_of_best_run = hist

    vals = sorted(values)
    n = len(vals)
    mean_v = sum(vals) / n
    median_v = vals[n // 2] if n % 2 == 1 else 0.5 * (vals[n // 2 - 1] + vals[n // 2])

    return {
        "law": law,
        "T0": T0,
        "K": K,
        "values": values,
        "best": best_val,
        "mean": mean_v,
        "median": median_v,
        "min": vals[0],
        "max": vals[-1],
        "best_order": best_order,
        "history": history_of_best_run,
    }


def plot_convergence(results: List[dict], out_path: str):
    """График лучшего значения по шагам для двух законов."""
    # Общий диапазон по осям для честного сравнения
    max_y = 0
    max_x = 0
    for r in results:
        h = r["history"]
        if h:
            max_y = max(max_y, max(h))
            max_x = max(max_x, len(h) - 1)

    plt.figure(figsize=(10, 6))
    styles = {"boltzmann": ("tab:blue", "Больцман: T=T0/ln(k+2)"),
              "cauchy":    ("tab:red",  "Коши: T=T0/(k+1)")}
    for r in results:
        color, label = styles[r["law"]]
        plt.plot(range(len(r["history"])), r["history"],
                 color=color, label=f"{label}, T0={r['T0']}")

    plt.xlim(0, max_x)
    plt.ylim(0, max_y * 1.05 if max_y > 0 else 1)
    plt.xlabel("Шаг итерации k")
    plt.ylabel("Лучшее суммарное опоздание F")
    plt.title("Сходимость имитации отжига: Больцман vs Коши")
    plt.grid(True, alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_T0_influence(all_results: List[dict], out_path: str):
    """Зависимость среднего и лучшего F от T0 для двух законов."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, law, title in zip(
        axes,
        ["boltzmann", "cauchy"],
        ["Закон Больцмана", "Закон Коши"],
    ):
        subset = sorted([r for r in all_results if r["law"] == law], key=lambda x: x["T0"])
        T0s = [r["T0"] for r in subset]
        bests = [r["best"] for r in subset]
        means = [r["mean"] for r in subset]
        mins  = [r["min"] for r in subset]
        maxs  = [r["max"] for r in subset]

        ax.plot(T0s, bests, "o-", label="лучшее")
        ax.plot(T0s, means, "s--", label="среднее")
        ax.fill_between(T0s, mins, maxs, alpha=0.2, label="[min, max]")
        ax.set_xlabel("T0")
        ax.set_ylabel("F (суммарное опоздание)")
        ax.set_title(title)
        ax.grid(True, alpha=0.4)
        ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def plot_boxplots(all_results: List[dict], out_path: str):
    """Боксплоты распределения F по 5 запускам для двух законов при T0 из середины сетки."""
    # Возьмём конфигурацию с наименьшим средним для каждого закона
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, law, title in zip(
        axes,
        ["boltzmann", "cauchy"],
        ["Закон Больцмана", "Закон Коши"],
    ):
        subset = [r for r in all_results if r["law"] == law]
        best_config = min(subset, key=lambda r: r["mean"])
        ax.boxplot([best_config["values"]], labels=[f"T0={best_config['T0']}"])
        ax.set_ylabel("F")
        ax.set_title(title)
        ax.grid(True, alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


# ------------------------- Main -------------------------

def main():
    problem_path = sys.argv[1] if len(sys.argv) > 1 else "problem.json"
    jobs = load_problem(problem_path)

    print(f"Загружено работ: {len(jobs)}")
    print("Исходные данные:")
    for j in jobs:
        print(f"  id={j.id}, p={j.duration}, d={j.due}")

    jobs_by_id = {j.id: j for j in jobs}

    # ---- Общие настройки ----
    K = 3000                      # число шагов
    seeds = [1, 2, 3, 4, 5]       # 5 независимых запусков
    T0_grid = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]

    # ---- Часть 1: сравнение законов при одном T0 ----
    print("\n" + "=" * 70)
    print("ЧАСТЬ 1. Сравнение законов Больцмана и Коши при одинаковых T0, K")
    print("=" * 70)

    T0_main = 10.0
    results_main = []
    for law in ("boltzmann", "cauchy"):
        r = run_single_config(jobs, T0_main, K, law, seeds)
        results_main.append(r)
        print(f"\nЗакон: {law}, T0={T0_main}, K={K}")
        print(f"  Лучшее:  {r['best']:.2f}")
        print(f"  Среднее: {r['mean']:.2f}")
        print(f"  Мин:     {r['min']:.2f}")
        print(f"  Макс:    {r['max']:.2f}")
        print(f"  Медиана: {r['median']:.2f}")
        print_solution(r["best_order"], jobs_by_id,
                       title=f"Лучшее решение ({law}, T0={T0_main})")

    plot_convergence(results_main, "convergence_laws.png")
    print("\n[Сохранён график: convergence_laws.png]")

    # ---- Часть 2: влияние T0 ----
    print("\n" + "=" * 70)
    print("ЧАСТЬ 2. Влияние T0 на качество решения (5 запусков на точку)")
    print("=" * 70)

    all_results = []
    for law in ("boltzmann", "cauchy"):
        print(f"\n--- Закон: {law} ---")
        for T0 in T0_grid:
            r = run_single_config(jobs, T0, K, law, seeds)
            all_results.append(r)
            print(f"  T0={T0:>5}: best={r['best']:>7.2f}  "
                  f"mean={r['mean']:>7.2f}  min={r['min']:>7.2f}  max={r['max']:>7.2f}")

    plot_T0_influence(all_results, "T0_influence.png")
    print("\n[Сохранён график: T0_influence.png]")

    plot_boxplots(all_results, "boxplots.png")
    print("[Сохранён график: boxplots.png]")

    # ---- Часть 3: лучшие параметры ----
    print("\n" + "=" * 70)
    print("ЧАСТЬ 3. Лучшие конфигурации по среднему F")
    print("=" * 70)
    for law in ("boltzmann", "cauchy"):
        subset = [r for r in all_results if r["law"] == law]
        best_cfg = min(subset, key=lambda r: r["mean"])
        print(f"\nЗакон {law}: T0={best_cfg['T0']}")
        print(f"  Лучшее={best_cfg['best']:.2f}, Среднее={best_cfg['mean']:.2f}, "
              f"Мин={best_cfg['min']:.2f}, Макс={best_cfg['max']:.2f}")
        print_solution(best_cfg["best_order"], jobs_by_id,
                       title=f"Лучшее решение ({law}, T0={best_cfg['T0']})")

    # Простая проверка «эталонного» решения: EDD
    edd_order = [j.id for j in sorted(jobs, key=lambda x: x.due)]
    edd_val = objective(edd_order, jobs_by_id)
    print("\n" + "=" * 70)
    print("Для справки: правило EDD (сортировка по сроку)")
    print("=" * 70)
    print_solution(edd_order, jobs_by_id, title="EDD")
    print(f"\nF_EDD = {edd_val:.2f}")
    for law in ("boltzmann", "cauchy"):
        subset = [r for r in all_results if r["law"] == law]
        best_cfg = min(subset, key=lambda r: r["mean"])
        improvement = (edd_val - best_cfg["best"]) / edd_val * 100 if edd_val > 0 else 0
        print(f"SA/{law}: F={best_cfg['best']:.2f} "
              f"(улучшение к EDD: {improvement:+.2f}%)")


if __name__ == "__main__":
    main()