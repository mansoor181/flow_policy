#!/bin/bash
# download the pusht data and the two train_0 teachers into ram; keep only cfg + ema weights
set -euo pipefail
base=https://diffusion-policy.cs.columbia.edu/data
cd /mnt/dpram/data
curl -sL -o pusht.zip $base/training/pusht.zip && unzip -q pusht.zip && rm pusht.zip
echo "data done: $(du -sh /mnt/dpram/data | cut -f1)"
extract() {
    local url=$1 out=$2
    curl -sL -o /mnt/dpram/downloads/ckpt.tmp "$url"
    PYTHONNOUSERSITE=1 /mnt/dpram/venv/bin/python - "$out" <<'PY'
import sys, torch, dill
payload = torch.load(open('/mnt/dpram/downloads/ckpt.tmp', 'rb'), pickle_module=dill, map_location='cpu')
small = {'cfg': payload['cfg'], 'ema_model': payload['state_dicts']['ema_model']}
torch.save(small, sys.argv[1], pickle_module=dill)
print('saved', sys.argv[1], 'keys', len(small['ema_model']))
PY
    rm -f /mnt/dpram/downloads/ckpt.tmp
}
extract "$base/experiments/low_dim/pusht/diffusion_policy_cnn/train_0/checkpoints/epoch%3D0550-test_mean_score%3D0.969.ckpt" /mnt/dpram/teachers/pusht_lowdim.pt
extract "$base/experiments/image/pusht/diffusion_policy_cnn/train_0/checkpoints/epoch%3D0500-test_mean_score%3D0.884.ckpt" /mnt/dpram/teachers/pusht_image.pt
ls -la /mnt/dpram/teachers; du -sh /mnt/dpram
echo "FETCH DONE"
