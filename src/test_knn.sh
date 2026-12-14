#!/bin/bash -l
#SBATCH --job-name=test_knn
#SBATCH --partition=batch
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out
# Τεστ του δακτυλίου: το ίδιο πρόβλημα με 1 και με 4 διεργασίες.
# Με p = 1 δεν υπάρχει επικοινωνία (μόνο το knn_block, ήδη ελεγμένο).
# Τα checksums των normal πρέπει να είναι ίδια: με και χωρίς thread, tile 256 και 1024.
# Τα comm και comp απλώς πρέπει να τρέχουν.
#   make && sbatch test_knn.sh       μετά: cat test_knn-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=0
srun -n 1 ./knn personal -n 20000
srun -n 4 ./knn personal -n 20000
srun -n 4 ./knn personal -n 20000 -m comm
srun -n 4 ./knn personal -n 20000 -m comp
srun -n 4 ./knn1024 personal -n 20000     # tile 1024: ίδιο checksum
export MPIR_CVAR_ASYNC_PROGRESS=1
srun -n 4 ./knn personal -n 20000
