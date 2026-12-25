#!/bin/bash -l
#SBATCH --job-name=test_knn3
#SBATCH --partition=batch
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
# Τεστ ορθότητας του Part 3: ίδια checksum ΚΑΙ idx με τα Parts 1 και 2.
#   personal n = 20000:  checksum 4.8623013037e+05, idx 10963329386
#   ties:                checksum 1.3891841421e+05, idx 4693255512
#   personal n = 20002:  checksum 4.8627458002e+05, idx 10966245497
#   make && sbatch test_knn3.sh      μετά: grep checksum test_knn3-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=0
for p in 1 2 3 4 7 8; do srun -n $p ./knn3 personal -n 20000; done
for p in 1 2 4 8;     do srun -n $p ./knn3 ties; done
for p in 2 4;         do srun -n $p ./knn3 personal -n 20002; done
export MPIR_CVAR_ASYNC_PROGRESS=1
srun -n 4 ./knn3 personal -n 20000         # με progress thread
