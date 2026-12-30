"""
Large Neighbourhood Search on top of the CP model in CP.py.

Destroy operators (--destroy):
    random       fixes the u_i_j split variables of a random 40-60% of the Agent A/B jobs
                 (default)
    cmax_machine picks the machine whose last Agent A/B job ends latest (ties broken at random)
                 and frees every order with a part on it, on every machine; the u_i_j of all
                 other orders are fixed
    max_tardiness picks the Agent A order with the highest tardiness (ties broken at random)
                 and frees its u_i_j; the u_i_j of all other orders are fixed
    targeted     cmax_machine or max_tardiness, chosen at random (50/50) every iteration
    cmax_tardiness frees the orders of cmax_machine and max_tardiness together every iteration
    alns         adaptive LNS (Ropke & Pisinger 2006) over random and cmax_tardiness: roulette-wheel
                 choice by weight; scores 10 (new best), 2 (equal objective, different u_i_j),
                 0 (otherwise); every 25 iterations w = 0.9 w + 0.1 (score sum / uses); each
                 operator keeps a selection probability of at least 10%
    alns_cap     alns, but when cmax_tardiness would free more than 50% of the u_i_j, a random
                 50% of all u_i_j is drawn from the variables it would free (the rest are fixed)
Fixed u_i_j keep their incumbent values. All other variables (intervals, sequences, DC choice,
tardiness, makespan) stay free and are re-optimised by CP Optimizer, starting from
the incumbent. A neighbour is accepted when it is at least as good as the incumbent.

Stops at time_limit (1800 s) or max_iterations (500), whichever comes first. lns() also has an
optional `patience` stop (after that many consecutive non-improving iterations); it is disabled
(None) in every reported run.

Settings of the reported runs (LNS_SETTINGS): 500 iterations, 1800 s, seed 0, no patience.
    sub-limited runs ("ALNS sub"):     every neighbourhood solve at most 5 s (small),
                                       10 s (medium), 60 s (large)  -> default of this script
    runs without a sub-solve limit:    --sub 1800 (a solve may use the whole remaining time)

Usage: python LNS.py [small|medium|large ...] [--append] [--sub SECONDS] [--out FILE]
                    [--destroy random|cmax_machine|max_tardiness|targeted|
                                                                    cmax_tardiness|alns|alns_cap]
    --sub  overrides sub_time_limit for every selected size class (e.g. --sub 1800 = no sub limit)
    --out  results file (default results_lns.txt)
    --destroy  destroy operator (default random)
Examples: python LNS.py --destroy alns              ALNS with sub-solve limits 5/10/60 s
          python LNS.py --destroy alns --sub 1800   ALNS without a sub-solve limit
          python LNS.py --sub 1800                  LNS random without a sub-solve limit
"""
import csv
import sys
import time
from itertools import chain

import numpy as np
from docplex.cp.solution import CpoModelSolution

from CP import CP_opt, CPO_PATH, load_benchmark
from data import SIZE_CLASSES

FIX_RANGE = (0.4, 0.6)  # Share of u_i_j variables fixed per iteration (random destroy)
DESTROY_OPERATORS = ("random", "cmax_machine", "max_tardiness", "targeted", "cmax_tardiness", "alns", "alns_cap")
# ALNS (destroy="alns")
ALNS_OPERATORS = ("random", "cmax_tardiness")
ALNS_SCORES = {"best": 10, "sideways": 2, "none": 0}  # New best / equal objective, other u_i_j / else
ALNS_SEGMENT = 25  # Iterations between weight updates
ALNS_REACTION = 0.1  # Weight of the last segment in the update
ALNS_MIN_PROB = 0.1  # Lower bound on every operator's selection probability
TARGETED_MAX_FREE = 0.5  # alns_cap: max share of u_i_j a targeted destroy may leave free
# Per size class. LNS stops at time_limit (s) or max_iterations, whichever comes first; every
# neighbourhood solve gets at most sub_time_limit (s). The sub-solve limits were derived from the
# repair times of the pilot run without a sub-solve limit (lns_pilot.py): 99% of the repairs took
# at most 0.5 s (small), 2.9 s (medium) and 26 s (large); the limits cover 100% / 99.99% / 99.8%
# of all repairs. patience=None: no stop on non-improving iterations (as in all reported runs).
LNS_SETTINGS = {
    "small": {"time_limit": 1800, "max_iterations": 500, "patience": None, "sub_time_limit": 5},
    "medium": {"time_limit": 1800, "max_iterations": 500, "patience": None, "sub_time_limit": 10},
    "large": {"time_limit": 1800, "max_iterations": 500, "patience": None, "sub_time_limit": 60},
}


def objective(sol):
    return sol.get_objective_values()[0]


def starting_point(sol):
    """Variable values of sol only; passing a whole solve result also carries its timing info."""
    point = CpoModelSolution()
    for var_solution in sol.get_all_var_solutions():
        point.add_var_solution(var_solution)
    return point


def cmax_machine_orders(sol, job_list, machines, rng):
    """
    Orders (1-indexed) with a part on the machine whose last Agent A/B job ends latest in sol.
    Agent C jobs are left out: their end times are fixed, so freeing orders cannot move them.
    """
    machine_end = {}
    for j in range(1, machines + 1):
        ends = [sol.get_var_solution(f"x_{i}_{j}").get_end()
                for i in range(1, len(job_list) + 1)
                if job_list[i - 1].agent != "C" and sol.get_var_solution(f"x_{i}_{j}").is_present()]
        machine_end[j] = max(ends, default=0)
    latest = max(machine_end.values())
    candidates = [j for j in machine_end if machine_end[j] == latest]
    k = candidates[rng.integers(len(candidates))]
    return {i for i in range(1, len(job_list) + 1)
            if job_list[i - 1].agent != "C" and sol.get_var_solution(f"x_{i}_{k}").is_present()}


def max_tardiness_orders(sol, job_list, rng):
    """The Agent A order (1-indexed) with the highest tardiness in sol, as a one-element set."""
    tardiness = {i: sol.get_value(f"T_{i}") for i in range(1, len(job_list) + 1)
                 if job_list[i - 1].agent == "A"}
    latest = max(tardiness.values())
    candidates = [i for i in tardiness if tardiness[i] == latest]
    return {candidates[rng.integers(len(candidates))]}


def alns_probabilities(weights):
    """Selection probabilities from the weights, each at least ALNS_MIN_PROB."""
    total = sum(weights.values())
    free = 1 - ALNS_MIN_PROB * len(weights)
    return {op: ALNS_MIN_PROB + free * w / total for op, w in weights.items()}


def lns(job_list, setup_time, machines, tc_matrix, time_limit, max_iterations, sub_time_limit, rng,
        patience=None, destroy="random"):
    """Runs LNS until time_limit, max_iterations or patience; returns the best solution and statistics."""
    model, tar, c_b = CP_opt(job_list, setup_time, machines,
                             list(chain.from_iterable(tc_matrix)), len(tc_matrix))

    # u_i_j of Agent A/B jobs; Agent C jobs are pre-booked, their u has no meaning
    u_vars = {var.get_name(): var for var in model.get_all_variables()
              if var.get_name().startswith("u_")
              and job_list[int(var.get_name().split("_")[1]) - 1].agent != "C"}
    u_names = sorted(u_vars)

    start = time.time()

    # Initial solution: first feasible schedule
    best = model.solve(SolutionLimit=1, TimeLimit=time_limit, LogVerbosity='Quiet', execfile=CPO_PATH)
    if not best:
        return None, {}
    stats = {"initial_obj": objective(best), "iterations": 0, "improvements": 0,
             "time_to_best": round(time.time() - start, 1),
             "improvement_log": [],  # (iteration, elapsed s, new best obj) per strict improvement
             "iteration_log": [],  # (elapsed s at end, neighbourhood solve s, solve status) per iteration
             "free_share_log": [],  # Share of u_i_j variables left free per iteration
             "operator_log": [],  # ALNS: (operator, score) per iteration
             "weight_log": [],  # ALNS: (iteration, {operator: weight}) at start and after every update
             "last_improvement": 0}  # Iteration of the last strict improvement

    adaptive = destroy in ("alns", "alns_cap")
    if adaptive:
        weights = {op: 1.0 for op in ALNS_OPERATORS}
        segment = {op: [0, 0] for op in ALNS_OPERATORS}  # Score sum, uses in the current segment
        stats["weight_log"].append((0, dict(weights)))

    while True:
        remaining = time_limit - (time.time() - start)
        if stats["iterations"] >= max_iterations:
            stats["stop_reason"] = "max iterations"
            break
        if patience and stats["iterations"] - stats["last_improvement"] >= patience:
            stats["stop_reason"] = "patience"
            break
        if remaining <= 1:
            stats["stop_reason"] = "time limit"
            break
        stats["iterations"] += 1

        operator = destroy
        if adaptive:
            probs = alns_probabilities(weights)
            operator = ALNS_OPERATORS[min(np.searchsorted(np.cumsum(list(probs.values())), rng.random()),
                                          len(ALNS_OPERATORS) - 1)]
        elif operator == "targeted":
            operator = ("cmax_machine", "max_tardiness")[rng.integers(2)]
        if operator in ("cmax_machine", "max_tardiness", "cmax_tardiness"):
            # Destroy: free the selected orders, fix the u_i_j of all others. Intervals, sequences,
            # DC choice (transport), tardiness and makespan stay free for every order.
            freed = set()
            if operator in ("cmax_machine", "cmax_tardiness"):
                freed |= cmax_machine_orders(best, job_list, machines, rng)
            if operator in ("max_tardiness", "cmax_tardiness"):
                freed |= max_tardiness_orders(best, job_list, rng)
            fixed = [name for name in u_names if int(name.split("_")[1]) not in freed]
            max_free = int(TARGETED_MAX_FREE * len(u_names))
            if destroy == "alns_cap" and len(u_names) - len(fixed) > max_free:
                # Too large a neighbourhood: keep a random max_free of the freed u_i_j free
                fixed_set = set(fixed)
                free_names = [name for name in u_names if name not in fixed_set]
                keep = set(rng.choice(len(free_names), size=max_free, replace=False).tolist())
                fixed += [name for k, name in enumerate(free_names) if k not in keep]
        else:
            # Destroy: free everything except a random 40-60% of the u_i_j variables
            num_fixed = round(rng.uniform(*FIX_RANGE) * len(u_names))
            # Pick by index: docplex does not resolve numpy.str_ names
            fixed = [u_names[k] for k in rng.choice(len(u_names), size=num_fixed, replace=False)]
        stats["free_share_log"].append(round(1 - len(fixed) / len(u_names), 3))
        fix_constraints = [u_vars[name] == best.get_value(name) for name in fixed]
        for constraint in fix_constraints:
            model.add(constraint)

        # Repair: re-optimise the free variables, starting from the incumbent
        model.set_starting_point(starting_point(best))
        solve_start = time.time()
        candidate = model.solve(TimeLimit=min(sub_time_limit, remaining),
                                LogVerbosity='Quiet', execfile=CPO_PATH)
        stats["iteration_log"].append((round(time.time() - start, 2), round(time.time() - solve_start, 2),
                                       str(candidate.get_solve_status())))

        for constraint in fix_constraints:
            model.remove(constraint)

        if adaptive:
            if candidate and objective(candidate) < objective(best):
                score = ALNS_SCORES["best"]
            elif candidate and abs(objective(candidate) - objective(best)) < 1e-6 and \
                    any(candidate.get_value(name) != best.get_value(name) for name in u_names):
                score = ALNS_SCORES["sideways"]
            else:
                score = ALNS_SCORES["none"]
            stats["operator_log"].append((operator, score))
            segment[operator][0] += score
            segment[operator][1] += 1
            if stats["iterations"] % ALNS_SEGMENT == 0:
                for op, (total, uses) in segment.items():
                    if uses:
                        weights[op] = (1 - ALNS_REACTION) * weights[op] + ALNS_REACTION * total / uses
                segment = {op: [0, 0] for op in ALNS_OPERATORS}
                stats["weight_log"].append((stats["iterations"], dict(weights)))

        if candidate and objective(candidate) <= objective(best):
            if objective(candidate) < objective(best):
                stats["improvements"] += 1
                stats["last_improvement"] = stats["iterations"]
                stats["time_to_best"] = round(time.time() - start, 1)
                stats["improvement_log"].append((stats["iterations"], stats["time_to_best"],
                                                 objective(candidate)))
            best = candidate

    stats["total_time"] = round(time.time() - start, 1)
    stats["tardiness"] = sum(best.get_value(tar[i + 1])
                             for i, job in enumerate(job_list) if job.agent == "A")
    stats["makespan"] = best.get_value(c_b)
    return best, stats


def main(selected_sizes, seed=0, append=False, sub_time_limit=None, file_path="results_lns.txt",
         destroy="random"):
    """
    Runs LNS on the selected size classes; append=True adds rows to an existing results file,
    sub_time_limit overrides the per-class value, destroy picks the destroy operator.
    """
    rng = np.random.default_rng(seed)
    sizes, instances, s, tc, machines = load_benchmark()

    fieldnames = ["Instance", "Size", "Order", "Machine No", "DC", "Initial Obj", "Obj", "Tardiness",
                  "Makespan", "Iterations", "Improvements", "Last Improvement Iteration", "Time to Best",
                  "Total Time", "Stop Reason", "Patience", "Sub Time Limit", "Sub Time Max",
                  "Sub Not Optimal", "Destroy", "Mean Free Share"]
    with open(file_path, "a" if append else "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, delimiter="\t")
        if not append:
            writer.writeheader()

        for idx, ins in enumerate(instances):
            size = sizes[idx]
            if size not in selected_sizes:
                continue
            settings = dict(LNS_SETTINGS[size])
            if sub_time_limit:
                settings["sub_time_limit"] = sub_time_limit
            print(f"LNS instance {idx + 1}/{len(instances)} ({size}, limit {settings['time_limit']}s, "
                  f"{settings['max_iterations']} iterations, patience {settings['patience']}, "
                  f"sub {settings['sub_time_limit']}s)...")

            best, stats = lns(ins, s[idx], machines[idx], tc[idx], rng=rng, destroy=destroy, **settings)
            if best:
                print(f"  obj {stats['initial_obj']:.2f} -> {objective(best):.2f} "
                      f"({stats['iterations']} iterations, {stats['improvements']} improvements, "
                      f"stop: {stats['stop_reason']})", flush=True)
            sub_log = stats.get("iteration_log", [])

            # Write each row as soon as it is solved, so a long run never loses finished work
            writer.writerow({
                "Instance": idx + 1,
                "Size": size,
                "Order": sum(job.agent != "C" for job in ins),
                "Machine No": machines[idx],
                "DC": len(tc[idx]),
                "Initial Obj": round(stats["initial_obj"], 2) if best else None,
                "Obj": round(objective(best), 2) if best else None,
                "Tardiness": stats.get("tardiness"),
                "Makespan": stats.get("makespan"),
                "Iterations": stats.get("iterations"),
                "Improvements": stats.get("improvements"),
                "Last Improvement Iteration": stats.get("last_improvement"),
                "Time to Best": stats.get("time_to_best"),
                "Total Time": stats.get("total_time"),
                "Stop Reason": stats.get("stop_reason"),
                "Patience": settings["patience"],
                "Sub Time Limit": settings["sub_time_limit"],
                "Sub Time Max": max((sub for _, sub, _ in sub_log), default=None),
                "Sub Not Optimal": sum(status != "Optimal" for _, _, status in sub_log),
                "Destroy": destroy,
                "Mean Free Share": round(float(np.mean(stats["free_share_log"])), 3)
                if stats.get("free_share_log") else None,
            })
            file.flush()

    print(f"\nResults written to {file_path}")


if __name__ == '__main__':
    # --append keeps the rows already in the results file
    args = sys.argv[1:]
    options = {}
    for flag, key, cast in (("--sub", "sub_time_limit", float), ("--out", "file_path", str),
                            ("--destroy", "destroy", str)):
        if flag in args:
            i = args.index(flag)
            options[key] = cast(args[i + 1])
            del args[i:i + 2]
    if options.get("destroy", "random") not in DESTROY_OPERATORS:
        sys.exit(f"--destroy must be one of {DESTROY_OPERATORS}")
    append = "--append" in args
    args = [a for a in args if a != "--append"]
    main(args or list(SIZE_CLASSES), append=append, **options)
