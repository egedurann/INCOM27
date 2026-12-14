"""
Native Hexaly model for the MaaS multi-agent scheduling problem
(Duran, Ozturk et al., IJPR 2026) - proposed by the Hexaly team.

Same data interface as the repository scripts:
    hexaly_opt(job_list, setup_time, machines, tc, dc, time_limit)
    job_list   : list of data.Job (agents A, B, C; C jobs have assigned_machine
                 (1-based) and an exact completion_time)
    setup_time : per machine, (n+1)x(n+1) matrix, row/col 0 = initial (dummy) state
    tc         : transit times, shape (dc, machines)

Modeling choices (why it scales better than the interval formulation):
  1. Each machine sequences ALL A/B orders plus its own C jobs: the list is a
     permutation (count == size). Moving an order to another machine never
     requires touching the list, so list moves and quantity moves are decoupled.
  2. The a_j units of order j are split across machines with a partition of
     sets: u_jm = count(set_jm). "sum_m u_jm = a_j" holds by construction,
     there is no equality constraint for the local search to repair.
  3. An order with 0 unit on a machine has duration 0 and is skipped in the
     setup chain (recursive "last real job" array).
  4. Start times are not decisions: each job starts as soon as the previous
     real job is finished plus the setup (optimal for a regular objective once
     the sequence is fixed). C jobs keep their fixed completion time and only
     "machine ready <= fixed start" is constrained.
  5. The distribution-center choice is not a decision either: each order uses
     the DC minimizing its own arrival time (exact, since tardiness and
     makespan are non-decreasing in arrival times).
  6. Tardiness and makespan are plain expressions (max / min), no auxiliary
     integer variables, and no artificial upper bounds (the published model's
     t <= 100, makespan <= 1000 and horizon 2000 make large instances infeasible).
  7. A trivial feasible solution is given as starting point (C jobs first).
"""
import os
import time

# Academic license kept outside the project (default location /opt/hexaly_15_0 needs admin rights)
os.environ.setdefault("HX_LICENSE_PATH", os.path.expanduser("~/.hexaly/license.dat"))
import hexaly.optimizer


def hexaly_opt(job_list, setup_time, machines, tc, dc, time_limit=60, nb_threads=0, verbosity=1, seed=0):
    """Added for the benchmark (model unchanged): seed, solve status, bound, gap, improvement log."""
    n = len(job_list)
    M = machines
    tcT = [[tc[d][m] for d in range(dc)] for m in range(M)]  # machines x dc
    AB = [k for k in range(n) if job_list[k].agent != "C"]

    with hexaly.optimizer.HexalyOptimizer() as optimizer:
        model = optimizer.model

        # --- quantities: partition of the a_j units of each order over machines
        units, set_vars = {}, {}
        for k in AB:
            sets = [model.set(job_list[k].amount) for _ in range(M)]
            model.constraint(model.partition(sets))
            for m in range(M):
                set_vars[k, m] = sets[m]
                units[k, m] = model.count(sets[m])

        # --- one permutation per machine over (A/B orders + C jobs of this machine)
        lists, doms, ends = [], [], []
        for m in range(M):
            dom = AB + [k for k in range(n) if job_list[k].agent == "C" and job_list[k].assigned_machine == m + 1]
            L = len(dom)
            seq = model.list(L)
            model.constraint(model.count(seq) == L)
            dur = model.array([units[k, m] * int(job_list[k].process_time[m]) if job_list[k].agent != "C"
                               else int(job_list[k].process_time[m]) for k in dom])
            is_c = model.array([1 if job_list[k].agent == "C" else 0 for k in dom])
            c_end = model.array([int(job_list[k].completion_time) if job_list[k].agent == "C" else 0 for k in dom])
            setup = model.array([[int(setup_time[m][a + 1][b + 1]) for b in dom] for a in dom])
            setup0 = model.array([int(setup_time[m][0][b + 1]) for b in dom])

            # last non-empty job up to position i (-1 if none)
            last = model.array(model.range(0, L), model.lambda_function(
                lambda i, prev: model.iif(model.at(dur, seq[i]) > 0, seq[i], model.iif(i == 0, -1, prev))))

            def ready_time(i, prev_end):
                p = model.iif(i == 0, -1, model.at(last, i - 1))
                return model.iif(p < 0, model.at(setup0, seq[i]), prev_end + model.at(setup, model.max(p, 0), seq[i]))

            # end time at position i (an empty job carries the previous end)
            end = model.array(model.range(0, L), model.lambda_function(
                lambda i, prev: model.iif(model.at(dur, seq[i]) == 0, model.iif(i == 0, 0, prev),
                                          model.iif(model.at(is_c, seq[i]) == 1, model.at(c_end, seq[i]),
                                                    ready_time(i, prev) + model.at(dur, seq[i])))))
            # fixed (agent C) jobs: the machine must be ready before their fixed start
            model.constraint(model.and_(model.range(0, L), model.lambda_function(
                lambda i: model.iif(model.at(is_c, seq[i]) == 1,
                                    ready_time(i, model.iif(i == 0, 0, model.at(end, i - 1)))
                                    <= model.at(c_end, seq[i]) - model.at(dur, seq[i]), 1))))
            lists.append(seq); doms.append(dom); ends.append(end)

        # --- arrival time of each order at its best distribution center
        arrival = {}
        for k in AB:
            comp = [model.iif(units[k, m] > 0, model.at(ends[m], model.index(lists[m], doms[m].index(k))), 0)
                    for m in range(M)]
            per_dc = [model.max([model.iif(units[k, m] > 0, comp[m] + tcT[m][d], 0) for m in range(M)])
                      for d in range(dc)]
            arrival[k] = model.min(per_dc) if dc > 1 else per_dc[0]

        tardiness = model.sum([model.max(0, arrival[k] - job_list[k].due_date) for k in AB if job_list[k].agent == "A"])
        makespan = model.max([arrival[k] for k in AB if job_list[k].agent == "B"])
        obj = 0.8 * tardiness + 0.2 * makespan
        model.minimize(obj)
        model.close()

        # --- feasible starting point (essential on very large instances):
        # fixed C jobs first on their machine (by completion time), then all
        # A/B orders; each order entirely on one machine, round robin.
        for m in range(M):
            dom = doms[m]
            v = lists[m].value
            v.clear()
            for loc in sorted([i for i, k in enumerate(dom) if job_list[k].agent == "C"],
                              key=lambda i: job_list[dom[i]].completion_time):
                v.add(loc)
            for loc, k in enumerate(dom):
                if job_list[k].agent != "C":
                    v.add(loc)
        for r, k in enumerate(AB):
            for m in range(M):
                sv = set_vars[k, m].value
                sv.clear()
                if m == r % M:
                    for x in range(job_list[k].amount):
                        sv.add(x)

        optimizer.param.time_limit = time_limit
        optimizer.param.nb_threads = nb_threads
        optimizer.param.verbosity = verbosity
        optimizer.param.seed = seed

        # (elapsed s, best obj) at every change of the incumbent, checked once per second
        improvement_log = []

        def log_best(opt, cb_type):
            if obj.value is not None and (not improvement_log or obj.value < improvement_log[-1][1] - 1e-9):
                improvement_log.append((round(time.time() - start, 1), obj.value))

        optimizer.param.time_between_ticks = 1
        optimizer.add_callback(hexaly.optimizer.HxCallbackType.TIME_TICKED, log_best)
        start = time.time()
        optimizer.solve()
        solve_time = round(time.time() - start, 1)
        log_best(optimizer, None)

        # --- solution: per machine, ordered (job_id, start, end, units), plus chosen DC
        schedule = []
        for m in range(M):
            ev = ends[m].value
            rows = []
            for pos, loc in enumerate(lists[m].value):
                k = doms[m][loc]
                if job_list[k].agent == "C":
                    d, u = int(job_list[k].process_time[m]), 1
                else:
                    u = units[k, m].value
                    if u == 0:
                        continue
                    d = u * int(job_list[k].process_time[m])
                rows.append((job_list[k].job_id, int(ev[pos]) - d, int(ev[pos]), u))
            schedule.append(rows)
        return dict(obj=obj.value, tardiness=tardiness.value, makespan=makespan.value,
                    arrival={job_list[k].job_id: arrival[k].value for k in AB}, schedule=schedule,
                    status=str(optimizer.solution.status).split(".")[-1],
                    bound=optimizer.solution.get_objective_bound(0),
                    gap=optimizer.solution.get_objective_gap(0),
                    solve_time=solve_time, improvement_log=improvement_log)


if __name__ == "__main__":
    import numpy as np
    from data import data_read
    np.random.seed(0)
    instances, s, tc, machines = data_read()
    for idx, ins in enumerate(instances):
        tcm = np.array(tc[idx]).tolist()
        res = hexaly_opt(ins, s[idx], machines[idx], tcm, len(tcm), time_limit=60, verbosity=0)
        print(f"Instance {idx + 1}: obj={res['obj']:.1f}  tardiness={res['tardiness']}  makespan={res['makespan']}")
