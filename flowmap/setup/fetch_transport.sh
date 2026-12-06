#!/bin/bash
# download the robomimic transport (ph) state data (absolute actions) and the train_0 teacher into ram
set -euo pipefail
base=https://diffusion-policy.cs.columbia.edu/data
cd /mnt/dpram/downloads
curl -sL -o robomimic_lowdim.zip $base/training/robomimic_lowdim.zip
unzip -l robomimic_lowdim.zip | grep -i "transport/ph"
mkdir -p /mnt/dpram/data/robomimic/datasets/transport/ph
unzip -q -j robomimic_lowdim.zip 'robomimic/datasets/transport/ph/low_dim_abs.hdf5' -d /mnt/dpram/data/robomimic/datasets/transport/ph/
rm robomimic_lowdim.zip
ls -la /mnt/dpram/data/robomimic/datasets/transport/ph/
curl -sL -o /mnt/dpram/downloads/ckpt.tmp "$base/experiments/low_dim/transport_ph/diffusion_policy_cnn/train_0/checkpoints/epoch%3D2100-test_mean_score%3D0.955.ckpt"
PYTHONNOUSERSITE=1 /mnt/dpram/venv/bin/python - /mnt/dpram/teachers/transport_ph_lowdim.pt <<'PY'
import sys, torch, dill
payload = torch.load(open('/mnt/dpram/downloads/ckpt.tmp', 'rb'), pickle_module=dill, map_location='cpu')
small = {'cfg': payload['cfg'], 'ema_model': payload['state_dicts']['ema_model']}
torch.save(small, sys.argv[1], pickle_module=dill)
c = small['cfg']
print('saved', sys.argv[1], 'abs_action', c.task.abs_action, 'dataset', c.task.dataset_path, 'global_cond', c.policy.obs_as_global_cond, 'test_start_seed', c.task.env_runner.test_start_seed, 'max_steps', c.task.env_runner.max_steps)
PY
rm -f /mnt/dpram/downloads/ckpt.tmp
du -sh /mnt/dpram
echo "FETCH DONE"
