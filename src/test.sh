#!/bin/bash -l
#SBATCH --job-name=test_block
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out
# check knn_block against a plain triple loop, on one core
source /mnt/apps/share/pds-data/sw/env.sh
srun ./test_block 3000 20
srun ./test_block 2500 784
