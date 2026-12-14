from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd


# Instance size classes, calibrated on CP Optimizer (CP.py model):
#   small : optimal within 5 min
#   medium: optimal within 30 min, some only near-optimal
#   large : optimality not proven within 30 min
# Every combination of orders x facilities x DCs in a class is one configuration.
SIZE_CLASSES = {
    "small": {"orders": (6, 8, 10), "facilities": (2,), "dcs": (1, 2), "time_limit": 300},
    "medium": {"orders": (12, 14), "facilities": (2, 3), "dcs": (2, 3), "time_limit": 1800},
    "large": {"orders": (18, 20), "facilities": (3, 4), "dcs": (3, 4), "time_limit": 1800},
}

BIG_M = 100  # Setup time that forbids a transition (job after itself, back to dummy)


@dataclass
class Job:
    """Represents a job in the scheduling system."""
    job_id: str
    amount: int
    process_time: np.ndarray  # Unit process time per facility (p_ik)
    total_time: np.ndarray  # Total time per facility (U_i * p_ik)
    due_date: int
    agent: str
    assigned_machine: int  # 1-indexed facility for Agent C, 0 otherwise
    completion_time: int  # Fixed end time for Agent C, 0 otherwise

    def __repr__(self):
        return f'Job(id={self.job_id}, agent={self.agent}, machine={self.assigned_machine})'


@dataclass(frozen=True)
class Params:
    """Instance generation parameters. All ranges are inclusive."""
    instances_per_config: int = 5
    amount_range: tuple = (1, 4)  # U_i
    pt_range: tuple = (1, 3)  # p_ik
    tc_range: tuple = (5, 15)  # Transport time DC <-> facility
    setup_range: tuple = (1, 3)
    c_offset_range: tuple = (5, 19)  # Random buffer on Agent C completion times


def randint(rng, bounds, size=None):
    """Discrete uniform on the inclusive range bounds = (low, high)."""
    return rng.integers(bounds[0], bounds[1] + 1, size=size)


def generate_due_dates(amounts, process_times, tc_matrix, rng):
    """
    Due dates taking facility process times and transport times into account.

        p_bar_i = max_k(U_i * p_ik) / K                      (definition from the spec)
        e_ik    = U_i * p_ik + min_dc tc[dc, k]              (earliest delivery if fully done at k)
        tau_i   = transport of the facility with smallest e_ik
        d_i     ~ U(floor(p_bar_i), floor(2 * p_bar_i)) + tau_i

    A due date is never below the fastest possible delivery of a single unit,
    min_k(p_ik + min_dc tc[dc, k]), and never below 1.
    """
    num_facilities = process_times.shape[1]
    total_times = amounts[:, None] * process_times

    p_bar = total_times.max(axis=1) / num_facilities

    best_transport = tc_matrix.min(axis=0)  # Closest DC for each facility
    fastest_facility = np.argmin(total_times + best_transport, axis=1)
    tau = best_transport[fastest_facility]

    low = np.floor(p_bar).astype(int)
    high = np.floor(2 * p_bar).astype(int)
    due_dates = rng.integers(low, high + 1) + tau

    lower_bound = (process_times + best_transport).min(axis=1)
    return np.maximum(np.maximum(due_dates, lower_bound), 1)


def generate_ab_jobs(num_orders, num_facilities, tc_matrix, params, rng):
    """Agent A (tardiness) and Agent B (makespan) jobs, half each."""
    n_a = num_orders // 2
    amounts = randint(rng, params.amount_range, size=num_orders)
    process_times = randint(rng, params.pt_range, size=(num_orders, num_facilities))
    due_dates = generate_due_dates(amounts[:n_a], process_times[:n_a], tc_matrix, rng)

    jobs = []
    for i in range(num_orders):
        is_a = i < n_a
        jobs.append(Job(
            job_id=f"{i + 1}_A" if is_a else f"{i - n_a + 1}_B",
            amount=int(amounts[i]),
            process_time=process_times[i],
            total_time=amounts[i] * process_times[i],
            due_date=int(due_dates[i]) if is_a else 0,  # Agent B has no due date
            agent="A" if is_a else "B",
            assigned_machine=0,
            completion_time=0
        ))
    return jobs


def generate_c_jobs(num_orders, num_facilities, facility_load, params, rng):
    """
    Agent C jobs: pre-booked on a fixed facility with an exact completion time.
    Consecutive bookings on a facility are spaced by more than the largest setup
    time plus the process time, so they never conflict.
    """
    max_per_facility = num_orders // num_facilities // 2 + 1
    scheduled = randint(rng, (1, max_per_facility), size=num_facilities)

    jobs = []
    for facility, count in enumerate(scheduled):
        avg_load = facility_load[facility] / num_facilities
        prev_end = 0
        for position in range(1, count + 1):
            process_time = randint(rng, params.pt_range, size=num_facilities)

            # Earlier jobs get earlier completion times, with a buffer
            target_end = int(avg_load * position / count * 1.2 +
                             randint(rng, params.c_offset_range))
            min_end = prev_end + params.setup_range[1] + 1 + int(process_time[facility])
            prev_end = max(target_end, min_end)

            jobs.append(Job(
                job_id=f"{len(jobs) + 1}_C",
                amount=1,
                process_time=process_time,
                total_time=process_time,  # For Agent C, total_time = process_time
                due_date=0,
                agent="C",
                assigned_machine=facility + 1,
                completion_time=prev_end
            ))
    return jobs


def generate_setup_times(num_facilities, num_jobs, params, rng):
    """One (num_jobs + 1) x (num_jobs + 1) matrix per facility; index 0 is the dummy job."""
    setup = randint(rng, params.setup_range,
                    size=(num_facilities, num_jobs + 1, num_jobs + 1))
    diagonal = np.arange(num_jobs + 1)
    setup[:, diagonal, diagonal] = BIG_M  # A job cannot follow itself
    setup[:, :, 0] = BIG_M  # Nothing goes back to the dummy job
    return setup.tolist()


def class_configs(size):
    """All (orders, facilities, DCs) combinations of a size class."""
    c = SIZE_CLASSES[size]
    return list(product(c["orders"], c["facilities"], c["dcs"]))


def data_read(seed=None, size="small", configs=None, params=Params()):
    """
    Generate scheduling instances, params.instances_per_config for each
    (orders, facilities, DCs) in configs (default: every combination of the size class).

    Returns:
        instances: List of job lists
        setup_instances: Setup time matrices for each instance
        tc: Transportation time matrices (dc x facility)
        machines: Number of facilities per instance
    """
    rng = np.random.default_rng(seed)
    instances, setup_instances, tc, machines = [], [], [], []

    for num_orders, num_facilities, num_dcs in configs or class_configs(size):
        for _ in range(params.instances_per_config):
            tc_matrix = randint(rng, params.tc_range, size=(num_dcs, num_facilities))

            ab_jobs = generate_ab_jobs(num_orders, num_facilities, tc_matrix, params, rng)
            facility_load = sum(job.total_time for job in ab_jobs)
            c_jobs = generate_c_jobs(num_orders, num_facilities, facility_load, params, rng)
            jobs = ab_jobs + c_jobs

            instances.append(jobs)
            setup_instances.append(generate_setup_times(num_facilities, len(jobs), params, rng))
            tc.append(tc_matrix)
            machines.append(num_facilities)

    return instances, setup_instances, tc, machines


def export_to_excel(instances, tc, filename="output.xlsx"):
    """One sheet per instance: job table, transport matrix to its right."""
    with pd.ExcelWriter(filename) as writer:
        for ins_idx, (jobs, tc_matrix) in enumerate(zip(instances, tc)):
            sheet = f"Instance {ins_idx + 1}"

            rows = []
            for job in jobs:
                row = {"Job ID": job.job_id, "Amount": job.amount}
                if job.agent == "C":
                    row["Completion Time"] = job.completion_time
                    row["Assigned Machine"] = job.assigned_machine
                else:
                    row["Due Date"] = job.due_date
                    row["Assigned Machine"] = "None"
                row.update({f"p {k + 1}": t for k, t in enumerate(job.process_time)})
                row.update({f"pt {k + 1}": t for k, t in enumerate(job.total_time)})
                rows.append(row)

            df_jobs = pd.DataFrame(rows)
            df_jobs.to_excel(writer, sheet_name=sheet, index=False)

            df_tc = pd.DataFrame(
                tc_matrix,
                index=[f"DC {d + 1}" for d in range(tc_matrix.shape[0])],
                columns=[f"F {k + 1}" for k in range(tc_matrix.shape[1])]
            )
            df_tc.to_excel(writer, sheet_name=sheet, startcol=len(df_jobs.columns) + 2)


if __name__ == '__main__':
    for size in SIZE_CLASSES:
        instances, setup_instances, tc, machines = data_read(seed=0, size=size)
        export_to_excel(instances, tc, filename=f"{size}.xlsx")
        print(f"{size}: {len(instances)} instances written to {size}.xlsx")
