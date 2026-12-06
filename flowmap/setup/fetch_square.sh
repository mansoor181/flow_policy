#!/bin/bash
# download the robomimic square (ph) state data and the train_0 teacher into ram; keep only cfg + ema weights
set -euo pipefail
base=https://diffusion-policy.cs.columbia.edu/data
mkdir -p /mnt/dpram/data/robomimic
cd /mnt/dpram/downloads
curl -sL -o robomimic_lowdim.zip $base/training/robomimic_lowdim.zip
unzip -l robomimic_lowdim.zip | grep -i "square" | head
unzip -q robomimic_lowdim.zip '*square/ph/low_dim.hdf5' -d /mnt/dpram/data/robomimic_tmp
rm robomimic_lowdim.zip
find /mnt/dpram/data/robomimic_tmp -name low_dim.hdf5
echo "data done"
curl -sL -o /mnt/dpram/downloads/ckpt.tmp "$base/experiments/low_dim/square_ph/diffusion_policy_cnn/train_0/checkpoints/epoch%3D1750-test_mean_score%3D1.000.ckpt"
PYTHONNOUSERSITE=1 /mnt/dpram/venv/bin/python - /mnt/dpram/teachers/square_ph_lowdim.pt <<'PY'
import sys, torch, dill
payload = torch.load(open('/mnt/dpram/downloads/ckpt.tmp', 'rb'), pickle_module=dill, map_location='cpu')
small = {'cfg': payload['cfg'], 'ema_model': payload['state_dicts']['ema_model']}
torch.save(small, sys.argv[1], pickle_module=dill)
print('saved', sys.argv[1], 'keys', len(small['ema_model']))
PY
rm -f /mnt/dpram/downloads/ckpt.tmp
ls -la /mnt/dpram/teachers; du -sh /mnt/dpram
echo "FETCH DONE"
