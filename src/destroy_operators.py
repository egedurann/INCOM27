"""
Destroy operators and adaptive operator selection (ALNS) for the split-scheduling LNS.

Solver independent: works on plain Python data, so the same code drives the CP Optimizer and the
OR-Tools CP-SAT repair step. Same logic and parameters as the benchmark runs (LNS.py, ortools_model.py).

Decision variables that are destroyed/fixed: the split quantities u_ij (units of order i on facility j)
of the Agent A and B orders. A destroy operator returns the u_ij to FIX at their incumbent values; all other
u_ij and all other variables (sequences, start times, DC choice, tardiness, makespan) are re-optimised by
the repair solver.

Operators
    random          fix a random 40-60% of the u_ij
    cmax_tardiness  free every order with a part on the facility whose last A/B part ends latest, plus the
                    most tardy Agent A order; fix the u_ij of all other orders
                    (optional cap: free at most a given share of the u_ij -> "ALNS cap")

ALNS (Ropke & Pisinger 2006): roulette wheel over the operators, P(k) = p_min + (1 - K p_min) w_k / sum w;
score 10 for a new best, 2 for the same objective with a different split, 0 otherwise; every SEGMENT
iterations w_k = (1 - r) w_k + r (score sum / uses of k in the segment).

lns() below is the full loop; plug in a solver through the four callbacks.
"""
import time

import numpy as np

FIX_RANGE = (0.4, 0.6)  # Random destroy: share of the u_ij that is fixed
OPERATORS = ("random", "cmax_tardiness")
SCORES = {"best": 10, "sideways": 2, "none": 0}  # New best / same objective, other split / otherwise
SEGMENT = 25  # Iterations between weight updates
REACTION = 0.1  # Weight of the last segment in the update
MIN_PROB = 0.1  # Lower bound on every operator's selection probability
CAP_SHARE = 0.5  # ALNS cap: max share of the u_ij a cmax_tardiness destroy may leave free


# ---------------------------------------------------------------------------------------------------------
# Destroy operators. split_vars: list of (order, facility) keys of the u_ij, in a fixed order.
# ---------------------------------------------------------------------------------------------------------
def random_destroy(split_vars, rng, fix_range=FIX_RANGE):
    """A random fix_range share of the split variables, to be fixed."""
    num_fixed = round(rng.uniform(*fix_range) * len(split_vars))
    return [split_vars[k] for k in rng.choice(len(split_vars), size=num_fixed, replace=False)]


def cmax_facility_orders(part_ends, n_facilities, rng):
    """
    Orders with a part on the facility whose last A/B part ends latest (ties broken at random).
    part_ends: {(order, facility): end time} of the parts present in the incumbent (facilities 1..n).
    """
    facility_end = {j: max([end for (i, jj), end in part_ends.items() if jj == j], default=0)
                    for j in range(1, n_facilities + 1)}
    latest = max(facility_end.values())
    candidates = [j for j in facility_end if facility_end[j] == latest]
    k = candidates[rng.integers(len(candidates))]
    return {i for (i, j) in part_ends if j == k}


def max_tardiness_order(tardiness, rng):
    """The Agent A order with the highest tardiness (ties broken at random). tardiness: {order: T_i}."""
    latest = max(tardiness.values())
    candidates = [i for i in tardiness if tardiness[i] == latest]
    return {candidates[rng.integers(len(candidates))]}


def cmax_tardiness_destroy(split_vars, part_ends, tardiness, n_facilities, rng, cap_share=None):
    """
    Split variables to fix: those of every order not freed by cmax_facility_orders / max_tardiness_order.
    cap_share (ALNS cap): if more than cap_share of the split variables would be free, only a random
    cap_share of them stays free and the rest of the freed ones is fixed too.
    """
    freed = cmax_facility_orders(part_ends, n_facilities, rng) | max_tardiness_order(tardiness, rng)
    fixed = [key for key in split_vars if key[0] not in freed]
    if cap_share is not None:
        max_free = int(cap_share * len(split_vars))
        if len(split_vars) - len(fixed) > max_free:
            fixed_set = set(fixed)
            free = [key for key in split_vars if key not in fixed_set]
            keep = set(rng.choice(len(free), size=max_free, replace=False).tolist())
            fixed += [key for k, key in enumerate(free) if k not in keep]
    return fixed


# ---------------------------------------------------------------------------------------------------------
# Adaptive operator selection
# ---------------------------------------------------------------------------------------------------------
class OperatorSelector:
    """Roulette-wheel selection with segment-wise adaptive weights."""

    def __init__(self, operators=OPERATORS, scores=SCORES, segment=SEGMENT, reaction=REACTION,
                 min_prob=MIN_PROB):
        self.operators, self.scores, self.segment, self.reaction = operators, scores, segment, reaction
        self.min_prob = min_prob
        self.weights = {op: 1.0 for op in operators}
        self._segment = {op: [0, 0] for op in operators}  # Score sum, uses in the current segment
        self.weight_log = [(0, dict(self.weights))]

    def probabilities(self):
        total = sum(self.weights.values())
        free = 1 - self.min_prob * len(self.weights)
        return {op: self.min_prob + free * w / total for op, w in self.weights.items()}

    def select(self, rng):
        cumulative = np.cumsum(list(self.probabilities().values()))
        return self.operators[min(np.searchsorted(cumulative, rng.random()), len(self.operators) - 1)]

    def score(self, candidate_obj, best_obj, split_changed, eps=1e-9):
        if candidate_obj is not None and candidate_obj < best_obj - eps:
            return self.scores["best"]
        if candidate_obj is not None and abs(candidate_obj - best_obj) <= eps and split_changed:
            return self.scores["sideways"]
        return self.scores["none"]

    def record(self, operator, score, iteration):
        """Adds the score; at the end of a segment updates the weights and starts a new segment."""
        self._segment[operator][0] += score
        self._segment[operator][1] += 1
        if iteration % self.segment == 0:
            for op, (total, uses) in self._segment.items():
                if uses:
                    self.weights[op] = (1 - self.reaction) * self.weights[op] + self.reaction * total / uses
            self._segment = {op: [0, 0] for op in self.operators}
            self.weight_log.append((iteration, dict(self.weights)))


# ---------------------------------------------------------------------------------------------------------
# LNS / ALNS loop
# ---------------------------------------------------------------------------------------------------------
def lns(split_vars, n_facilities, initial, repair, objective, details, rng, destroy="alns",
        time_limit=1800, max_iterations=500, sub_time_limit=1800):
    """
    destroy: "random" (random LNS), "alns" (random + cmax_tardiness) or "alns_cap" (ALNS with CAP_SHARE).

    Callbacks
        initial(time_limit)                      -> first feasible solution
        repair(incumbent, fixed, time_limit)     -> best solution found with the u_ij in `fixed` fixed to
                                                    their values in incumbent (warm start = incumbent), or None
        objective(solution)                      -> objective value (lower is better)
        details(solution)                        -> (split, part_ends, tardiness):
                                                    split     {(order, facility): u_ij}
                                                    part_ends {(order, facility): end} of present A/B parts
                                                    tardiness {order: T_i} of the Agent A orders
    Returns the best solution and a log dict.
    """
    start = time.time()
    best = initial(time_limit)
    selector = OperatorSelector() if destroy in ("alns", "alns_cap") else None
    log = {"initial_obj": objective(best), "improvements": [], "operators": [], "free_share": []}
    iteration = 0
    while iteration < max_iterations and time_limit - (time.time() - start) > 1:
        iteration += 1
        remaining = time_limit - (time.time() - start)
        operator = selector.select(rng) if selector else "random"
        split, part_ends, tardiness = details(best)
        if operator == "cmax_tardiness":
            fixed = cmax_tardiness_destroy(split_vars, part_ends, tardiness, n_facilities, rng,
                                           cap_share=CAP_SHARE if destroy == "alns_cap" else None)
        else:
            fixed = random_destroy(split_vars, rng)
        log["free_share"].append(round(1 - len(fixed) / len(split_vars), 3))

        candidate = repair(best, fixed, min(sub_time_limit, remaining))
        cand_obj = objective(candidate) if candidate is not None else None
        if selector:
            changed = candidate is not None and details(candidate)[0] != split
            score = selector.score(cand_obj, objective(best), changed)
            selector.record(operator, score, iteration)
            log["operators"].append((operator, score))
        if cand_obj is not None and cand_obj <= objective(best) + 1e-9:  # Accept: at least as good
            if cand_obj < objective(best) - 1e-9:
                log["improvements"].append((iteration, round(time.time() - start, 1), cand_obj))
            best = candidate
    log.update(iterations=iteration, total_time=round(time.time() - start, 1), final_obj=objective(best),
               weights=selector.weight_log if selector else None)
    return best, log


if __name__ == "__main__":
    # Tiny demo of the destroy operators on a made-up incumbent (no solver needed)
    rng = np.random.default_rng(0)
    split_vars = [(i, j) for i in range(1, 9) for j in range(1, 4)]
    part_ends = {(1, 1): 8, (2, 2): 15, (3, 1): 5, (3, 2): 9, (4, 3): 12, (5, 2): 11, (6, 1): 14, (8, 3): 10}
    tardiness = {1: 0, 2: 3, 3: 0, 4: 6}
    print("random fixes        ", sorted(random_destroy(split_vars, rng)))
    print("cmax_tardiness fixes", sorted(cmax_tardiness_destroy(split_vars, part_ends, tardiness, 3, rng)))
    sel = OperatorSelector()
    print("ALNS probabilities  ", sel.probabilities(), "-> picked", sel.select(rng))
