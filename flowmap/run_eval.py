"""evaluate samplers of a pusht teacher or student with the repo's own env runner.

usage (from the code/ directory):
    python flowmap/run_eval.py --task pusht_lowdim --configs ddpm:100 ddim:1 ddim:4 \
        --student /mnt/dpram/work/students/pusht_lowdim_flowmap.pt --out ../results/x.json
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import hydra
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fm  # noqa: E402

TEACHERS = {"pusht_lowdim": "/mnt/dpram/teachers/pusht_lowdim.pt",
            "pusht_image": "/mnt/dpram/teachers/pusht_image.pt",
            "square_ph_lowdim": "/mnt/dpram/teachers/square_ph_lowdim.pt",
            "transport_ph_lowdim": "/mnt/dpram/teachers/transport_ph_lowdim.pt"}


def example_obs(cfg, policy, device):
    """one observation window from the dataset, shaped like the env runner's input."""
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    item = dataset[0]
    n_obs = policy.n_obs_steps
    if torch.is_tensor(item["obs"]):
        return {"obs": item["obs"][None, :n_obs].to(device)}
    obs = {}
    for key, value in item["obs"].items():
        obs[key] = value[None, :n_obs].to(device)
    return obs


def latency_ms(policy, obs, repeats=50, warmup=10):
    """median wall time of one predict_action call (one action chunk) at batch size 1."""
    times = []
    with torch.no_grad():
        for index in range(warmup + repeats):
            torch.cuda.synchronize()
            start = time.perf_counter()
            policy.predict_action(obs)
            torch.cuda.synchronize()
            if index >= warmup:
                times.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TEACHERS))
    parser.add_argument("--configs", nargs="+", required=True, help="kind:steps, e.g. ddim:4 flowmap:1")
    parser.add_argument("--student", default=None)
    parser.add_argument("--label", default="", help="prefix for flowmap result names")
    parser.add_argument("--out", required=True)
    parser.add_argument("--n_envs", type=int, default=None,
                        help="parallel simulator processes (default: the task config); each robomimic worker takes about 1.4 GB of host memory")
    args = parser.parse_args()

    device = torch.device("cuda")
    cfg, policy = fm.load_teacher(TEACHERS[args.task], device)
    student = None
    precond = "v"
    if args.student:
        student, precond = fm.load_student(args.student, policy, device)

    runner = hydra.utils.instantiate(
        cfg.task.env_runner, output_dir=f"/mnt/dpram/work/eval_{args.task}",
        n_train=0, n_train_vis=0, n_test_vis=0,
        **({"n_envs": args.n_envs} if args.n_envs else {}))
    obs = example_obs(cfg, policy, device)

    out_path = pathlib.Path(args.out)
    results = json.loads(out_path.read_text()) if out_path.exists() else {}
    for config in args.configs:
        kind, steps = config.split(":")
        steps = int(steps)
        # restore the class sampler before installing the next one
        if "conditional_sample" in policy.__dict__:
            del policy.conditional_sample
        fm.install_sampler(policy, kind, n_steps=steps, student=student, precond=precond)
        torch.manual_seed(0)
        start = time.time()
        log = runner.run(policy)
        wall = time.time() - start
        name = f"{args.label}{kind}:{steps}"
        scores = [float(v) for k, v in log.items() if k.startswith("test/sim_max_reward")]
        results[name] = {
            "task": args.task, "sampler": kind, "nfe": steps,
            "test_mean_score": float(log["test/mean_score"]),
            "n_rollouts": len(scores),
            "latency_ms_batch1": latency_ms(policy, obs),
            "eval_wall_s": round(wall, 1),
        }
        print(json.dumps({name: results[name]}), flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
