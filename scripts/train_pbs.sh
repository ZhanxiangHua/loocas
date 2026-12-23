#!/bin/bash
# Example for a batch system with a 12-hour limit (PBS). Submit it again until the log says that every stage is finished:
# training continues where the last job stopped. Change the resource lines for your system.
#PBS -N loocas
#PBS -l select=1:ncpus=64:ngpus=4:mem=400GB
#PBS -l walltime=12:00:00
#PBS -j oe
cd "$PBS_O_WORKDIR" || exit 1
export OMP_NUM_THREADS=8
uv run torchrun --standalone --nproc_per_node=4 -m loocas train --data-dir data/era5 --out-dir runs/loocas --hours 11.5
