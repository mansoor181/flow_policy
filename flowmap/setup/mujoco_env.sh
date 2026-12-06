# source before running robomimic tasks: mujoco 2.1 and osmesa live on the ram disk.
# mujoco-py's builder treats LD_LIBRARY_PATH as one directory, so osmesa is copied into mujoco210/bin
export MUJOCO_PY_MUJOCO_PATH=/mnt/dpram/mujoco/mujoco210
export C_INCLUDE_PATH=/mnt/dpram/sysroot/usr/include
export LD_LIBRARY_PATH=/mnt/dpram/mujoco/mujoco210/bin
export PATH=/mnt/dpram/venv/bin:$PATH
export PYTHONNOUSERSITE=1
