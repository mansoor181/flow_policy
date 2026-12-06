"""distill the pusht teacher into a flow-map student by trajectory regression.

1. build a bank of deterministic teacher ddim trajectories over all 101 noise levels,
   for the observation windows of the demonstration data and fresh noise;
2. train X_{s,t}(x_s) to land on the teacher state x_t for pairs s > t.

mode 'flowmap' samples pairs over the whole triangle s > t; mode 'onestep' uses only the
pair (100, 0), the direct one-step regression baseline.

usage (from code/): python flowmap/distill.py --task pusht_lowdim --mode flowmap --steps 20000
"""
import argparse
import copy
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fm  # noqa: E402
from run_eval import TEACHERS  # noqa: E402


@torch.no_grad()
def build_bank(policy, levels, cond_data, cond_mask, global_cond, noise_per_cond, batch_size=2048,
               keep=None):
    """teacher ddim trajectories (with the teacher's inpainting), stored at the levels in keep
    (default: all 101 levels, so that bank[:, level] is the state at that level).

    returns states (N, len(keep), T, D) and the per-trajectory conditioning (cond_data or
    global_cond, whichever the teacher uses)."""
    keep = list(range(levels.top + 1)) if keep is None else sorted(keep)
    slot = {level: index for index, level in enumerate(keep)}
    source = cond_data if cond_data is not None else global_cond
    n_traj = source.shape[0] * noise_per_cond
    if cond_data is not None:
        cond_data = cond_data.repeat_interleave(noise_per_cond, dim=0)
    if global_cond is not None:
        global_cond = global_cond.repeat_interleave(noise_per_cond, dim=0)
    horizon, dim = cond_mask.shape
    device = cond_mask.device
    bank = torch.empty(n_traj, len(keep), horizon, dim, device=device, dtype=torch.float32)
    for start in range(0, n_traj, batch_size):
        stop = min(start + batch_size, n_traj)
        batch = stop - start
        data = cond_data[start:stop].float() if cond_data is not None else None
        g = global_cond[start:stop] if global_cond is not None else None
        x = torch.randn(batch, horizon, dim, device=device)
        for level in range(levels.top, 0, -1):
            if data is not None:
                x[:, cond_mask] = data[:, cond_mask]
            if level in slot:
                bank[start:stop, slot[level]] = x
            s = torch.full((batch,), level, device=device, dtype=torch.long)
            eps = fm.teacher_eps(policy, x, s, g)
            x = fm.ddim_step(levels, eps, x, s, s - 1)
        if data is not None:
            x[:, cond_mask] = data[:, cond_mask]
        bank[start:stop, slot[0]] = x
    return bank, cond_data, global_cond


def sample_pairs(batch, mode, top, device):
    """source and target levels (s > t) for one training batch."""
    if mode == "onestep":
        s = torch.full((batch,), top, device=device, dtype=torch.long)
        t = torch.zeros(batch, device=device, dtype=torch.long)
        return s, t
    s = torch.randint(1, top + 1, (batch,), device=device)
    t = torch.zeros(batch, device=device, dtype=torch.long)
    choice = torch.rand(batch, device=device)
    # 40%: jump all the way to clean data from a random level
    # 30%: uniform pairs over the triangle s > t
    uniform = (choice >= 0.4) & (choice < 0.7)
    t_uniform = (torch.rand(batch, device=device) * s.float()).long()
    t = torch.where(uniform, t_uniform, t)
    # 30%: one jump of a uniform k-step schedule, k in {1, 2, 4, 8}
    on_schedule = choice >= 0.7
    k = torch.tensor([1, 2, 4, 8], device=device)[torch.randint(0, 4, (batch,), device=device)]
    j = (torch.rand(batch, device=device) * k.float()).long()
    s_sched = torch.round(top * (k - j).float() / k.float()).long()
    t_sched = torch.round(top * (k - j - 1).float() / k.float()).long()
    s = torch.where(on_schedule, s_sched, s)
    t = torch.where(on_schedule, t_sched, t)
    return s, t


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", required=True, choices=list(TEACHERS))
    parser.add_argument("--mode", default="flowmap", choices=["flowmap", "onestep"])
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--noise_per_cond", type=int, default=2)
    parser.add_argument("--out_dir", default="/mnt/dpram/work/students")
    parser.add_argument("--tag", default="")
    parser.add_argument("--max_cond", type=int, default=0, help="subsample the training windows (0 = all)")
    parser.add_argument("--gate_c", type=float, default=0.1, help="input gate constant (0 = off)")
    parser.add_argument("--weighting", default="endpoint", choices=["endpoint", "output"])
    parser.add_argument("--weight_floor", type=float, default=0.1)
    args = parser.parse_args()
    torch.manual_seed(0)
    device = torch.device("cuda")

    cfg, policy = fm.load_teacher(TEACHERS[args.task], device)
    policy.requires_grad_(False)
    levels = fm.Levels(policy.noise_scheduler, device)

    # 1. the teacher trajectory bank
    start = time.time()
    cond_data, cond_mask, global_cond = fm.dataset_conditioning(cfg, policy, device)
    n_cond = (cond_data if cond_data is not None else global_cond).shape[0]
    if args.max_cond and n_cond > args.max_cond:
        # a random subset of the training windows keeps the bank within gpu memory
        pick = torch.randperm(n_cond, device=device)[:args.max_cond]
        cond_data = cond_data[pick] if cond_data is not None else None
        global_cond = global_cond[pick] if global_cond is not None else None
    # the one-step student only needs the pure-noise and the clean level of each trajectory
    keep = [0, levels.top] if args.mode == "onestep" else None
    bank, bank_data, bank_global = build_bank(policy, levels, cond_data, cond_mask, global_cond,
                                              args.noise_per_cond, keep=keep)
    slot = torch.full((levels.top + 1,), -1, dtype=torch.long, device=device)
    kept = torch.tensor(keep, device=device) if keep is not None else torch.arange(levels.top + 1, device=device)
    slot[kept] = torch.arange(bank.shape[1], device=device)
    free = (~cond_mask).float()          # loss only on entries the model predicts
    print(json.dumps({"bank_trajectories": bank.shape[0], "state_shape": list(bank.shape[2:]),
                      "conditioning": "inpainting" if bank_data is not None else "global",
                      "bank_gb": round(bank.numel() * 4 / 1e9, 2), "bank_s": round(time.time() - start, 1)}), flush=True)

    # 2. the student, initialized from the teacher u-net
    options = {"precond": "v", "obs_encoder": bank_data is not None, "gate_c": args.gate_c}
    mask = fm.inpainting_mask(policy) if options["obs_encoder"] else None
    student = fm.FlowMapNet(policy.model, cond_mask=mask, gate_c=args.gate_c).to(device)
    student.train()
    ema = copy.deepcopy(student).eval()
    ema.requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-6)
    n_traj = bank.shape[0]
    start = time.time()
    for step in range(1, args.steps + 1):
        index = torch.randint(0, n_traj, (args.batch,), device=device)
        s, t = sample_pairs(args.batch, args.mode, levels.top, device)
        x_s = bank[index, slot[s]]
        x_t = bank[index, slot[t]]
        g = bank_global[index] if bank_global is not None else None
        pred = fm.flow_map_jump(student, levels, x_s, s, t, g)
        # the jump moves by endpoint_gain per unit of its endpoint D. 'endpoint' measures the
        # error in units of D, with a floor so that short jumps near pure noise (whose targets
        # carry the teacher's clipped, 2000x amplified residual) do not dominate the loss;
        # 'output' measures it in units of the network output F (run v2 used floor 1e-4, which
        # let short jumps near pure noise dominate; under 'endpoint' the output drifts at low noise)
        alpha_s, sigma_s = levels.coef(s)
        alpha_t, sigma_t = levels.coef(t)
        endpoint_gain = alpha_t - sigma_t * alpha_s / sigma_s
        if args.weighting == "output":
            weight = free / ((sigma_s * endpoint_gain) ** 2 + args.weight_floor)
        else:
            weight = free / (endpoint_gain ** 2 + args.weight_floor)
        loss = (weight * (pred - x_t) ** 2).sum() / (free.sum() * args.batch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            decay = min(0.999, (1 + step) / (10 + step))
            for p_ema, p in zip(ema.parameters(), student.parameters()):
                p_ema.mul_(decay).add_(p.detach(), alpha=1 - decay)
        if step % 1000 == 0 or step == 1:
            print(json.dumps({"step": step, "loss": round(loss.item(), 5),
                              "elapsed_s": round(time.time() - start, 1)}), flush=True)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{args.task}_{args.mode}{args.tag}.pt"
    torch.save({"state_dict": ema.state_dict(), **options}, path)
    print(json.dumps({"saved": str(path), "train_s": round(time.time() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
