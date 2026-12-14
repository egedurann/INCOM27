"""
The CP.py scheduling model in Google OR-Tools CP-SAT, plus ALNS on top of it.

Model (same problem as CP.CP_opt):
    p_i_j  order i has a part on facility j;  u_i_j units of i on j (u >= p, u <= U_i p, sum_j u = U_i)
    start/end of every part, end = start + p_ij * u_ij; Agent C parts fixed on their facility, end fixed
    per facility an AddCircuit over a dummy node (first, time 0) and all parts: arc a -> b forces
    start_b >= end_a + setup[a][b] (direct successors only, like no_overlap(is_direct=True)),
    plus a redundant NoOverlap over the optional intervals
    y_i_d  order i is shipped through DC d (exactly one); T_i >= end_ij + tc[d][j] - due_i and
    c_b >= end_ij + tc[d][j] whenever p_ij and y_id
    objective 0.8 sum T_i + 0.2 c_b, solved as 4 sum T_i + c_b (integer), reported divided by 5

ALNS (alns): same rules as LNS.py --destroy alns (random 40-60% fixed u_i_j / cmax_tardiness, roulette
wheel, scores 10/2/0, segment 25, reaction 0.1, min probability 10%); fixed u_i_j keep their incumbent
values, every other variable is re-optimised by CP-SAT with the incumbent as solution hint.
"""
import os
import time

import numpy as np
from ortools.sat.python import cp_model

from LNS import (ALNS_MIN_PROB, ALNS_OPERATORS, ALNS_REACTION, ALNS_SCORES, ALNS_SEGMENT, FIX_RANGE,
                 alns_probabilities)

SCALE = 5  # 0.8 T + 0.2 C = (4 T + C) / 5
THREADS = os.cpu_count()


class OrtModel:
    def __init__(self, job_list, setup_time, machines, tc):
        self.jobs, self.machines, self.tc = job_list, machines, tc
        n, dcs = len(job_list), len(tc)
        horizon = (max([job.completion_time for job in job_list if job.agent == "C"], default=0)
                   + sum(int(max(job.total_time)) for job in job_list if job.agent != "C")
                   + 3 * (n + 1) + 1)
        m = self.model = cp_model.CpModel()
        self.p, self.u, self.start, self.end, self.T, self.y = {}, {}, {}, {}, {}, {}
        self.ab = [i for i in range(1, n + 1) if job_list[i - 1].agent != "C"]
        self.c_b = m.NewIntVar(0, horizon + 20, "c_b")

        for i in self.ab:
            job = job_list[i - 1]
            for j in range(1, machines + 1):
                pt = int(job.process_time[j - 1])
                p = self.p[i, j] = m.NewBoolVar(f"p_{i}_{j}")
                u = self.u[i, j] = m.NewIntVar(0, job.amount, f"u_{i}_{j}")
                s = self.start[i, j] = m.NewIntVar(0, horizon, f"s_{i}_{j}")
                e = self.end[i, j] = m.NewIntVar(0, horizon, f"e_{i}_{j}")
                m.Add(u >= p)
                m.Add(u <= job.amount * p)
                m.Add(e == s + pt * u)
                m.Add(s == 0).OnlyEnforceIf(p.Not())  # Absent parts sit at 0 (no symmetry)
            m.Add(sum(self.u[i, j] for j in range(1, machines + 1)) == job.amount)
            self.y[i] = [m.NewBoolVar(f"y_{i}_{d}") for d in range(dcs)]
            m.AddExactlyOne(self.y[i])
            if job.agent == "A":
                self.T[i] = m.NewIntVar(0, horizon + 20, f"T_{i}")
            for j in range(1, machines + 1):
                for d in range(dcs):
                    arrival = self.end[i, j] + int(tc[d][j - 1])
                    lits = [self.p[i, j], self.y[i][d]]
                    if job.agent == "A":
                        m.Add(self.T[i] >= arrival - job.due_date).OnlyEnforceIf(lits)
                    else:
                        m.Add(self.c_b >= arrival).OnlyEnforceIf(lits)

        for j in range(1, machines + 1):
            nodes = []  # (setup index, start expr, end expr, presence literal or None)
            intervals = []
            for i in self.ab:
                pt = int(job_list[i - 1].process_time[j - 1])
                size = m.NewIntVar(0, job_list[i - 1].amount * pt, f"d_{i}_{j}")
                m.Add(size == pt * self.u[i, j])
                intervals.append(m.NewOptionalIntervalVar(self.start[i, j], size, self.end[i, j],
                                                          self.p[i, j], f"x_{i}_{j}"))
                nodes.append((i, self.start[i, j], self.end[i, j], self.p[i, j]))
            for i in range(1, n + 1):
                job = job_list[i - 1]
                if job.agent == "C" and job.assigned_machine == j:
                    end = job.completion_time
                    start = end - int(job.process_time[j - 1])
                    intervals.append(m.NewFixedSizeIntervalVar(start, end - start, f"x_{i}_{j}"))
                    nodes.append((i, start, end, None))
            m.AddNoOverlap(intervals)

            arcs = []
            empty = m.NewBoolVar(f"empty_{j}") if all(lit is not None for *_, lit in nodes) else None
            if empty is not None:
                arcs.append((0, 0, empty))
                for *_, lit in nodes:
                    m.AddImplication(empty, lit.Not())
            for a, (ia, sa, ea, la) in enumerate(nodes, 1):
                if la is not None:
                    arcs.append((a, a, la.Not()))
                first = m.NewBoolVar("")
                arcs.append((0, a, first))
                m.Add(sa >= int(setup_time[j - 1][0][ia])).OnlyEnforceIf(first)
                arcs.append((a, 0, m.NewBoolVar("")))
                for b, (ib, sb, eb, lb) in enumerate(nodes, 1):
                    if a != b:
                        lit = m.NewBoolVar("")
                        arcs.append((a, b, lit))
                        m.Add(sb >= ea + int(setup_time[j - 1][ia][ib])).OnlyEnforceIf(lit)
            m.AddCircuit(arcs)

        self.objective = 4 * sum(self.T.values()) + self.c_b
        m.Minimize(self.objective)
        self.u_names = sorted(f"u_{i}_{j}" for i, j in self.u)
        self.u_by_name = {f"u_{i}_{j}": v for (i, j), v in self.u.items()}

    def extract(self, solver, response_values):
        """Solution dict: obj, u, ends of A/B parts, T, schedule (checker format), all variable values."""
        v = solver.Value
        sol = {"obj": solver.ObjectiveValue() / SCALE, "values": list(response_values),
               "u": {name: v(var) for name, var in self.u_by_name.items()},
               "T": {i: v(t) for i, t in self.T.items()},
               "ends": {(i, j): v(self.end[i, j]) for (i, j) in self.p if v(self.p[i, j])}}
        schedule = []
        for j in range(1, self.machines + 1):
            rows = [(self.jobs[i - 1].job_id, v(self.start[i, j]), v(self.end[i, j]), v(self.u[i, j]))
                    for i in self.ab if v(self.p[i, j])]
            rows += [(job.job_id, job.completion_time - int(job.process_time[j - 1]), job.completion_time, 1)
                     for job in self.jobs if job.agent == "C" and job.assigned_machine == j]
            schedule.append(sorted(rows, key=lambda r: r[1]))
        sol["schedule"] = schedule
        sol["tardiness"] = sum(sol["T"].values())
        sol["makespan"] = v(self.c_b)
        return sol


class _Logger(cp_model.CpSolverSolutionCallback):
    def __init__(self, t0):
        super().__init__()
        self.t0, self.log = t0, []

    def on_solution_callback(self):
        self.log.append((round(time.time() - self.t0, 2), self.ObjectiveValue() / SCALE))


def solve(ort, time_limit, first_only=False, hint=None, threads=THREADS, log=False):
    """Returns (solution dict or None, status name, solver, improvement log)."""
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(time_limit, 0.01)
    solver.parameters.num_workers = threads
    if first_only:
        solver.parameters.stop_after_first_solution = True
    proto = ort.model.Proto()
    proto.solution_hint.vars.clear()
    proto.solution_hint.values.clear()
    if hint is not None:
        proto.solution_hint.vars.extend(range(len(hint)))
        proto.solution_hint.values.extend(hint)
    logger = _Logger(time.time()) if log else None
    status = solver.Solve(ort.model, logger)
    name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None, name, solver, logger.log if logger else []
    return ort.extract(solver, solver.ResponseProto().solution), name, solver, logger.log if logger else []


def _fix(ort, fixed, values):
    """Fixes the named u variables to values (proto domains); returns the old domains."""
    proto = ort.model.Proto()
    old = {}
    for name in fixed:
        idx = ort.u_by_name[name].Index()
        old[idx] = list(proto.variables[idx].domain)
        proto.variables[idx].domain.clear()
        proto.variables[idx].domain.extend([values[name], values[name]])
    return old


def _restore(ort, old):
    proto = ort.model.Proto()
    for idx, domain in old.items():
        proto.variables[idx].domain.clear()
        proto.variables[idx].domain.extend(domain)


def cmax_machine_orders(ort, sol, rng):
    machine_end = {j: max([e for (i, jj), e in sol["ends"].items() if jj == j], default=0)
                   for j in range(1, ort.machines + 1)}
    latest = max(machine_end.values())
    candidates = [j for j in machine_end if machine_end[j] == latest]
    k = candidates[rng.integers(len(candidates))]
    return {i for (i, j) in sol["ends"] if j == k}


def max_tardiness_orders(sol, rng):
    latest = max(sol["T"].values())
    candidates = [i for i in sol["T"] if sol["T"][i] == latest]
    return {candidates[rng.integers(len(candidates))]}


def alns(job_list, setup_time, machines, tc, time_limit, max_iterations, sub_time_limit, rng):
    """ALNS over random and cmax_tardiness with CP-SAT repairs; returns the best solution and statistics."""
    start = time.time()
    ort = OrtModel(job_list, setup_time, machines, tc)
    best, *_ = solve(ort, time_limit, first_only=True)
    if best is None:
        return None, {}
    u_names = ort.u_names
    stats = {"initial_obj": best["obj"], "iterations": 0, "improvements": 0,
             "time_to_best": round(time.time() - start, 1), "improvement_log": [], "iteration_log": [],
             "free_share_log": [], "operator_log": [], "weight_log": [], "last_improvement": 0}
    weights = {op: 1.0 for op in ALNS_OPERATORS}
    segment = {op: [0, 0] for op in ALNS_OPERATORS}
    stats["weight_log"].append((0, dict(weights)))

    while True:
        remaining = time_limit - (time.time() - start)
        if stats["iterations"] >= max_iterations:
            stats["stop_reason"] = "max iterations"
            break
        if remaining <= 1:
            stats["stop_reason"] = "time limit"
            break
        stats["iterations"] += 1

        probs = alns_probabilities(weights)
        operator = ALNS_OPERATORS[min(np.searchsorted(np.cumsum(list(probs.values())), rng.random()),
                                      len(ALNS_OPERATORS) - 1)]
        if operator == "cmax_tardiness":
            freed = cmax_machine_orders(ort, best, rng) | max_tardiness_orders(best, rng)
            fixed = [name for name in u_names if int(name.split("_")[1]) not in freed]
        else:
            num_fixed = round(rng.uniform(*FIX_RANGE) * len(u_names))
            fixed = [u_names[k] for k in rng.choice(len(u_names), size=num_fixed, replace=False)]
        stats["free_share_log"].append(round(1 - len(fixed) / len(u_names), 3))

        old = _fix(ort, fixed, best["u"])
        solve_start = time.time()
        candidate, status, *_ = solve(ort, min(sub_time_limit, remaining), hint=best["values"])
        _restore(ort, old)
        stats["iteration_log"].append((round(time.time() - start, 2), round(time.time() - solve_start, 2),
                                       status))

        if candidate and candidate["obj"] < best["obj"] - 1e-9:
            score = ALNS_SCORES["best"]
        elif candidate and abs(candidate["obj"] - best["obj"]) < 1e-9 and candidate["u"] != best["u"]:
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

        if candidate and candidate["obj"] <= best["obj"] + 1e-9:
            if candidate["obj"] < best["obj"] - 1e-9:
                stats["improvements"] += 1
                stats["last_improvement"] = stats["iterations"]
                stats["time_to_best"] = round(time.time() - start, 1)
                stats["improvement_log"].append((stats["iterations"], stats["time_to_best"], candidate["obj"]))
            best = candidate

    stats["total_time"] = round(time.time() - start, 1)
    stats["tardiness"], stats["makespan"] = best["tardiness"], best["makespan"]
    return best, stats
