"""
Pilot run to choose the LNS stopping rule: every instance with up to 500 iterations,
logging each improvement and each neighbourhood (sub) solve.

Outputs (rows written as soon as an instance finishes):
    lns_pilot.jsonl        full logs per instance (improvement_log, iteration_log)
    lns_pilot_summary.txt  one row per instance, incl. sub solve times
With --destroy other than random the files are lns_pilot_<destroy>.jsonl and
lns_pilot_<destroy>_summary.txt, so the random pilot is never overwritten.

Usage: python lns_pilot.py [small|medium|large ...] [--destroy OPERATOR] [--append] [--sub]
    (default: every size class, random destroy; operators in LNS.DESTROY_OPERATORS)
    --append keeps the rows already in the output files and skips instances already in them
    --sub    per-size sub solve limits of LNS.LNS_SETTINGS (small 5 s, medium 10 s, large 60 s)
             instead of the remaining time; output prefix gets "_sub" (e.g. lns_pilot_alns_sub)
"""
import csv
import json
import os
import sys

import numpy as np

import LNS
from CP import load_benchmark
from data import SIZE_CLASSES

MAX_ITERATIONS = 500
# Settings of the original pilot: no patience stop, sub solves limited only by the total time
PILOT_SETTINGS = {"time_limit": 1800, "max_iterations": MAX_ITERATIONS, "sub_time_limit": 1800,
                  "patience": None}


def main(selected_sizes, seed=0, destroy="random", append=False, sub=False):
    rng = np.random.default_rng(seed)
    sizes, instances, s, tc, machines = load_benchmark()

    fieldnames = ["Instance", "Size", "Initial Obj", "Obj", "Iterations", "Improvements",
                  "Last Improvement Iteration", "Time to Best", "Total Time",
                  "Sub Time Mean", "Sub Time Max", "Sub Not Optimal"]
    prefix = ("lns_pilot" if destroy == "random" else f"lns_pilot_{destroy}") + ("_sub" if sub else "")
    mode = "a" if append else "w"
    done = set()
    if append and os.path.exists(f"{prefix}.jsonl"):
        done = {json.loads(line)["instance"] for line in open(f"{prefix}.jsonl")}
    new_file = not append or not os.path.exists(f"{prefix}_summary.txt") or not os.path.getsize(f"{prefix}_summary.txt")
    with open(f"{prefix}.jsonl", mode) as log_file, \
            open(f"{prefix}_summary.txt", mode, newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames, delimiter="\t")
        if new_file:
            writer.writeheader()

        for idx, ins in enumerate(instances):
            size = sizes[idx]
            if size not in selected_sizes or idx + 1 in done:
                continue
            settings = dict(PILOT_SETTINGS)
            if sub:
                settings["sub_time_limit"] = LNS.LNS_SETTINGS[size]["sub_time_limit"]
            best, stats = LNS.lns(ins, s[idx], machines[idx], tc[idx], rng=rng, destroy=destroy, **settings)

            sub_times = [sub for _, sub, _ in stats["iteration_log"]]
            improvements = stats["improvement_log"]
            row = {
                "Instance": idx + 1,
                "Size": size,
                "Initial Obj": round(stats["initial_obj"], 2),
                "Obj": round(LNS.objective(best), 2),
                "Iterations": stats["iterations"],
                "Improvements": stats["improvements"],
                "Last Improvement Iteration": improvements[-1][0] if improvements else 0,
                "Time to Best": stats["time_to_best"],
                "Total Time": stats["total_time"],
                "Sub Time Mean": round(float(np.mean(sub_times)), 2) if sub_times else None,
                "Sub Time Max": max(sub_times) if sub_times else None,
                "Sub Not Optimal": sum(status != "Optimal" for _, _, status in stats["iteration_log"]),
            }
            writer.writerow(row)
            summary_file.flush()
            log_file.write(json.dumps({"instance": idx + 1, "size": size, "settings": settings,
                                       "destroy": destroy,
                                       "final_obj": LNS.objective(best), **stats}) + "\n")
            log_file.flush()
            print(f"{idx + 1} {size}: {row['Initial Obj']} -> {row['Obj']}, {row['Iterations']} it, "
                  f"{row['Total Time']} s, sub max {row['Sub Time Max']} s", flush=True)


if __name__ == '__main__':
    args = sys.argv[1:]
    destroy = "random"
    if "--destroy" in args:
        i = args.index("--destroy")
        destroy = args[i + 1]
        del args[i:i + 2]
    if destroy not in LNS.DESTROY_OPERATORS:
        sys.exit(f"--destroy must be one of {LNS.DESTROY_OPERATORS}")
    append = "--append" in args
    sub = "--sub" in args
    args = [a for a in args if a not in ("--append", "--sub")]
    main(args or list(SIZE_CLASSES), destroy=destroy, append=append, sub=sub)
