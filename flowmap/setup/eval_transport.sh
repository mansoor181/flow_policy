#!/bin/bash
# transport evaluations one at a time with 10 simulator workers (about 14 GB of host memory)
source /mnt/dpram/work/mujoco_env.sh
cd /home/exouser/gen/hands-on/drl/project/code && export PYTHONPATH=/home/exouser/gen/hands-on/drl/project/code
run() {
    local avail=$(free -g | awk '/^Mem:/ {print $7}')
    while [ "$avail" -lt 30 ]; do echo "waiting: only ${avail} GB available"; sleep 60; avail=$(free -g | awk '/^Mem:/ {print $7}'); done
    /mnt/dpram/venv/bin/python flowmap/run_eval.py --task transport_ph_lowdim --n_envs 10 "$@"
}
run --configs ddpm:100 ddim:8 ddim:4 ddim:2 ddim:1 dpmsolverclip:8 dpmsolverclip:4 dpmsolverclip:2 dpmsolverclip:1 --out ../results/transport_ph_lowdim.json
run --configs flowmap:1 flowmap:2 flowmap:4 flowmap:8 --label v4_ --student /mnt/dpram/work/students/transport_ph_lowdim_flowmap_v4.pt --out ../results/transport_ph_lowdim.json
run --configs flowmap:1 --label onestep_v3_sub30k_ --student /mnt/dpram/work/students/transport_ph_lowdim_onestep_v3.pt --out ../results/transport_ph_lowdim.json
until grep -q '"saved"' /mnt/dpram/work/logs/distill_transport_onestep_v3full.log; do sleep 10; done
run --configs flowmap:1 --label onestep_v3_ --student /mnt/dpram/work/students/transport_ph_lowdim_onestep_v3full.pt --out ../results/transport_ph_lowdim.json
echo "CHAIN DONE"
