"""re-measure the batch-1 latency of every result entry, interleaved, in one process per task.

the latencies written by run_eval.py were taken under different loads of a shared gpu, so they
are not comparable across entries. here each round times one predict_action call of every
entry in turn, so a change of load hits all entries alike, and the median over rounds is
stored as latency_ms_rerun.

usage (from code/): python flowmap/latency.py --task pusht_lowdim --out ../results/pusht_lowdim.json \
        --student flowmap=/mnt/dpram/work/students/pusht_lowdim_flowmap_v4.pt ...
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fm  # noqa: E402
from run_eval import TEACHERS, example_obs  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TEACHERS))
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=30, help="interleaved rounds")
    parser.add_argument("--student", nargs="*", default=[],
                        help="label=path; the label is the result-name prefix of that student ('' for none)")
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg, policy = fm.load_teacher(TEACHERS[args.task], device)
    obs = example_obs(cfg, policy, device)
    students = {}
    for item in args.student:
        label, path = item.split("=")
        students[label] = fm.load_student(path, policy, device)

    out_path = pathlib.Path(args.out)
    results = json.loads(out_path.read_text())
    entries = []
    for name, entry in results.items():
        kind, steps = name.split(":")
        prefix = kind[:-len(entry["sampler"])] if kind.endswith(entry["sampler"]) else ""
        kind = entry["sampler"]
        student, precond = students.get(prefix, (None, "v"))
        if kind == "flowmap" and student is None:
            continue
        entries.append((name, kind, int(steps), student, precond))

    def install(kind, steps, student, precond):
        if "conditional_sample" in policy.__dict__:
            del policy.conditional_sample
        fm.install_sampler(policy, kind, n_steps=steps, student=student, precond=precond)

    times = {name: [] for name, *_ in entries}
    with torch.no_grad():
        for name, kind, steps, student, precond in entries:      # warmup
            install(kind, steps, student, precond)
            for _ in range(3):
                policy.predict_action(obs)
        for _ in range(args.repeats):
            for name, kind, steps, student, precond in entries:
                install(kind, steps, student, precond)
                torch.cuda.synchronize()
                begin = time.perf_counter()
                policy.predict_action(obs)
                torch.cuda.synchronize()
                times[name].append((time.perf_counter() - begin) * 1000.0)
    for name in times:
        results[name]["latency_ms_rerun"] = statistics.median(times[name])
        print(json.dumps({name: round(results[name]["latency_ms_rerun"], 1)}), flush=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
