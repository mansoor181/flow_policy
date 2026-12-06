"""flow-map distillation of a pretrained diffusion policy.

the teacher is the published ddpm (100 levels, epsilon prediction, clip_sample). we index
noise levels l = 0..100: level 0 is clean data (alpha_bar = 1) and level l >= 1 is the
teacher's timestep l - 1. the student is a two-time network that jumps from level s to
any lower level t in one evaluation.
"""
from __future__ import annotations

import copy
import types

import dill
import einops
import hydra
import torch
import torch.nn as nn
from diffusers.schedulers.scheduling_dpmsolver_multistep import DPMSolverMultistepScheduler

from diffusion_policy.model.diffusion.positional_embedding import SinusoidalPosEmb


# ------------------------------------------------------------------ teacher and levels

def load_teacher(path, device):
    """load the published teacher (ema weights) and its hydra config."""
    payload = torch.load(open(path, "rb"), pickle_module=dill, map_location="cpu")
    cfg = payload["cfg"]
    policy = hydra.utils.instantiate(cfg.policy)
    policy.load_state_dict(payload["ema_model"])
    policy.to(device)
    policy.eval()
    return cfg, policy


class Levels:
    """alpha and sigma of every noise level, with level 0 = clean data."""

    def __init__(self, scheduler, device):
        alphas_cumprod = scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
        one = torch.ones(1, device=device)
        self.abar = torch.cat([one, alphas_cumprod])          # (101,)
        self.alpha = self.abar.sqrt()
        self.sigma = (1.0 - self.abar).sqrt()
        self.top = len(alphas_cumprod)                         # 100

    def coef(self, levels, ndim=3):
        """alpha and sigma of per-sample levels, shaped to broadcast over (B, T, D)."""
        shape = (-1,) + (1,) * (ndim - 1)
        alpha = self.alpha[levels].reshape(shape)
        sigma = self.sigma[levels].reshape(shape)
        return alpha, sigma


def uniform_schedule(n_steps, top=100):
    """levels top -> 0 in n_steps equal jumps (trailing spacing, starts at pure noise)."""
    levels = torch.linspace(top, 0, n_steps + 1).round().long()
    return levels.tolist()


def teacher_eps(policy, x, level, global_cond):
    """teacher noise prediction at level >= 1 (its timestep is level - 1)."""
    timestep = level - 1
    return policy.model(x, timestep, local_cond=None, global_cond=global_cond)


def ddim_step(levels, eps, x, s, t):
    """the teacher's deterministic ddim update s -> t (diffusers 0.11 semantics):
    x0 is clipped to [-1, 1], the noise direction uses the unclipped epsilon."""
    alpha_s, sigma_s = levels.coef(s)
    alpha_t, sigma_t = levels.coef(t)
    x0 = (x - sigma_s * eps) / alpha_s
    x0 = x0.clamp(-1.0, 1.0)
    return alpha_t * x0 + sigma_t * eps


# ------------------------------------------------------------------ student

class FlowMapNet(nn.Module):
    """the teacher u-net with a second (target-level) embedding.

    output F is used in the v-style endpoint D = alpha_s * x - sigma_s * F, and the jump
    X_{s,t}(x) = alpha_t * D + (sigma_t / sigma_s) * (x - alpha_s * D) satisfies X_{s,s} = x
    exactly for any network output.

    an inpainting teacher sees its observation only as clean entries of x, which a
    convolution cannot tell apart from noise at high levels. with cond_mask given, the
    student also reads those entries as a conditioning vector (zero-initialized embedding).
    """

    def __init__(self, teacher_unet, cond_mask=None, gate_c=None):
        super().__init__()
        self.unet = copy.deepcopy(teacher_unet)
        # with gate_c set, the noisy input entries are scaled by alpha_s / sqrt(alpha_s^2 + c^2):
        # near pure noise (alpha_s -> 0) the u-net cannot learn to ignore its input, and the
        # jump keeps its dependence on x through the analytic skip term anyway
        self.gate_c = gate_c
        embed_dim = self.unet.diffusion_step_encoder[1].in_features
        self.target_encoder = nn.Sequential(
            SinusoidalPosEmb(embed_dim),
            nn.Linear(embed_dim, embed_dim * 4),
            nn.Mish(),
            nn.Linear(embed_dim * 4, embed_dim),
        )
        # the target embedding starts at zero, so the student starts from the teacher trunk
        nn.init.zeros_(self.target_encoder[-1].weight)
        nn.init.zeros_(self.target_encoder[-1].bias)
        self.obs_encoder = None
        if cond_mask is not None:
            self.register_buffer("cond_mask", cond_mask.clone())
            n_cond = int(cond_mask.sum())
            self.obs_encoder = nn.Sequential(
                nn.Linear(n_cond, embed_dim * 4), nn.Mish(), nn.Linear(embed_dim * 4, embed_dim))
            nn.init.zeros_(self.obs_encoder[-1].weight)
            nn.init.zeros_(self.obs_encoder[-1].bias)

    def forward(self, x, s_level, t_level, global_cond, gate=None):
        unet = self.unet
        source_feature = unet.diffusion_step_encoder((s_level - 1).float())
        target_feature = self.target_encoder(t_level.float())
        feature = source_feature + target_feature
        if self.obs_encoder is not None:
            feature = feature + self.obs_encoder(x[:, self.cond_mask])
        if gate is not None:
            scaled = x * gate
            # the clean observation entries of an inpainting teacher stay unscaled
            x = torch.where(self.cond_mask, x, scaled) if self.obs_encoder is not None else scaled
        if global_cond is not None:
            feature = torch.cat([feature, global_cond], dim=-1)

        # same body as ConditionalUnet1D.forward (global conditioning only)
        h = einops.rearrange(x, "b h t -> b t h")
        skips = []
        for resnet, resnet2, downsample in unet.down_modules:
            h = resnet(h, feature)
            h = resnet2(h, feature)
            skips.append(h)
            h = downsample(h)
        for mid_module in unet.mid_modules:
            h = mid_module(h, feature)
        for resnet, resnet2, upsample in unet.up_modules:
            h = torch.cat((h, skips.pop()), dim=1)
            h = resnet(h, feature)
            h = resnet2(h, feature)
            h = upsample(h)
        h = unet.final_conv(h)
        return einops.rearrange(h, "b t h -> b h t")


def flow_map_jump(net, levels, x, s, t, global_cond, precond="v", sigma_data=0.5):
    """X_{s,t}(x); s, t are (B,) level tensors.

    precond 'v':   endpoint D = alpha_s x - sigma_s F
    precond 'edm': endpoint D = c_skip (x / alpha_s) - c_out F with nu = sigma_s / alpha_s,
                   c_skip = sd^2 / (nu^2 + sd^2), c_out = nu sd / sqrt(nu^2 + sd^2) (karras et al.);
                   a fresh student (F = teacher epsilon) then matches the teacher at low noise
    """
    alpha_s, sigma_s = levels.coef(s)
    alpha_t, sigma_t = levels.coef(t)
    gate = None
    if getattr(net, "gate_c", None):
        gate = alpha_s / (alpha_s ** 2 + net.gate_c ** 2).sqrt()
    raw = net(x, s, t, global_cond, gate)
    if precond == "edm":
        nu = sigma_s / alpha_s
        c_skip = sigma_data ** 2 / (nu ** 2 + sigma_data ** 2)
        c_out = nu * sigma_data / (nu ** 2 + sigma_data ** 2).sqrt()
        endpoint = c_skip * (x / alpha_s) - c_out * raw
    else:
        endpoint = alpha_s * x - sigma_s * raw
    noise_part = x - alpha_s * endpoint
    return alpha_t * endpoint + (sigma_t / sigma_s) * noise_part


def inpainting_mask(policy):
    """(T, D) mask of the clean observation entries of an inpainting teacher, else None."""
    if getattr(policy, "obs_as_global_cond", True) or getattr(policy, "obs_as_local_cond", False):
        return None
    mask = torch.zeros(policy.horizon, policy.action_dim + policy.obs_dim, dtype=torch.bool,
                       device=policy.device)
    mask[:policy.n_obs_steps, policy.action_dim:] = True
    return mask


# ------------------------------------------------------------------ samplers patched into the policy

def load_student(path, policy, device):
    """a saved student: a bare state_dict (v1, v2) or a dict with its construction options."""
    saved = torch.load(path, map_location=device)
    options = {"precond": "v", "obs_encoder": False, "gate_c": None}
    if "state_dict" in saved:
        options.update({k: v for k, v in saved.items() if k != "state_dict"})
        saved = saved["state_dict"]
    mask = inpainting_mask(policy) if options["obs_encoder"] else None
    student = FlowMapNet(policy.model, cond_mask=mask, gate_c=options["gate_c"]).to(device)
    student.load_state_dict(saved)
    student.eval()
    return student, options["precond"]


def install_sampler(policy, kind, n_steps=None, student=None, precond="v"):
    """replace policy.conditional_sample by one of: 'ddpm' (the paper's 100-step default),
    'ddim', 'dpmsolver', 'flowmap'. the env runner and predict_action stay unchanged."""
    levels = Levels(policy.noise_scheduler, policy.device)

    if kind == "ddpm":
        policy.num_inference_steps = 100
        return policy

    dpm = None
    if kind in ("dpmsolver", "dpmsolverclip"):
        # 'dpmsolverclip' clips the predicted clean action to [-1, 1] like the teacher's own
        # sampler: dynamic thresholding with sample_max_value = 1 is exactly that clip
        clip = kind == "dpmsolverclip"
        dpm = DPMSolverMultistepScheduler(
            num_train_timesteps=100, beta_schedule="squaredcos_cap_v2",
            prediction_type="epsilon", algorithm_type="dpmsolver++", solver_order=2,
            lower_order_final=True, thresholding=clip, dynamic_thresholding_ratio=0.995,
            sample_max_value=1.0)

    @torch.no_grad()
    def conditional_sample(self, condition_data, condition_mask, local_cond=None,
                           global_cond=None, generator=None, **kwargs):
        x = torch.randn(size=condition_data.shape, dtype=condition_data.dtype,
                        device=condition_data.device, generator=generator)
        batch = x.shape[0]
        if kind in ("dpmsolver", "dpmsolverclip"):
            dpm.set_timesteps(n_steps, device=x.device)
            for timestep in dpm.timesteps:
                # inpainting: the known observation entries are rewritten before each call
                x[condition_mask] = condition_data[condition_mask]
                eps = self.model(x, timestep, local_cond=None, global_cond=global_cond)
                x = dpm.step(eps, timestep, x).prev_sample
            x[condition_mask] = condition_data[condition_mask]
            return x.clamp(-1.0, 1.0)
        schedule = uniform_schedule(n_steps, levels.top)
        for s_value, t_value in zip(schedule[:-1], schedule[1:]):
            s = torch.full((batch,), s_value, device=x.device, dtype=torch.long)
            t = torch.full((batch,), t_value, device=x.device, dtype=torch.long)
            x[condition_mask] = condition_data[condition_mask]
            if kind == "ddim":
                eps = teacher_eps(self, x, s, global_cond)
                x = ddim_step(levels, eps, x, s, t)
            else:
                x = flow_map_jump(student, levels, x, s, t, global_cond, precond=precond)
        x[condition_mask] = condition_data[condition_mask]
        return x.clamp(-1.0, 1.0)

    policy.conditional_sample = types.MethodType(conditional_sample, policy)
    return policy


# ------------------------------------------------------------------ observation conditioning for distillation

@torch.no_grad()
def dataset_conditioning(cfg, policy, device, batch_size=256):
    """the conditioning of every training window, built exactly as predict_action does.

    returns cond_data (N, T, D) or None, cond_mask (T, D), global_cond (N, G) or None.
    the low-dim pusht teacher inpaints the first n_obs observations into its trajectory
    (D = action_dim + obs_dim); the square teacher and the image teacher use a global
    observation vector.
    """
    from diffusion_policy.common.pytorch_util import dict_apply
    dataset = hydra.utils.instantiate(cfg.task.dataset)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4)
    n_obs = policy.n_obs_steps
    horizon = policy.horizon
    action_dim = policy.action_dim
    cond_data_list = []
    global_list = []
    cond_mask = None
    for batch in loader:
        batch = dict_apply(batch, lambda v: v.to(device))
        if torch.is_tensor(batch["obs"]) and policy.obs_as_global_cond:
            # low-dim global conditioning: the flattened normalized observations of the first n_obs steps
            nobs = policy.normalizer["obs"].normalize(batch["obs"])
            global_list.append(nobs[:, :n_obs].reshape(nobs.shape[0], -1).float())
            if cond_mask is None:
                cond_mask = torch.zeros(horizon, action_dim, dtype=torch.bool, device=device)
        elif torch.is_tensor(batch["obs"]):
            # low-dim inpainting: clean normalized observations of the first n_obs steps
            nobs = policy.normalizer["obs"].normalize(batch["obs"])
            obs_dim = nobs.shape[-1]
            data = torch.zeros(nobs.shape[0], horizon, action_dim + obs_dim, device=device)
            data[:, :n_obs, action_dim:] = nobs[:, :n_obs]
            cond_data_list.append(data.half())
            if cond_mask is None:
                cond_mask = torch.zeros(horizon, action_dim + obs_dim, dtype=torch.bool, device=device)
                cond_mask[:n_obs, action_dim:] = True
        else:
            # image policy: shared observation encoder on the first n_obs steps
            nobs = policy.normalizer.normalize(batch["obs"])
            first = dict_apply(nobs, lambda v: v[:, :n_obs].reshape(-1, *v.shape[2:]))
            features = policy.obs_encoder(first)
            global_list.append(features.reshape(batch["action"].shape[0], -1).float())
            if cond_mask is None:
                cond_mask = torch.zeros(horizon, action_dim, dtype=torch.bool, device=device)
    cond_data = torch.cat(cond_data_list) if cond_data_list else None
    global_cond = torch.cat(global_list) if global_list else None
    return cond_data, cond_mask, global_cond
