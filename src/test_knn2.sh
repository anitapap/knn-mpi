#!/bin/bash -l
#SBATCH --job-name=test_knn2
#SBATCH --partition=batch
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out
# Τεστ ορθότητας του Part 2: πρέπει να βγάλει ΤΟ ΙΔΙΟ checksum με το Part 1
# (4.8623013037e+05 για personal, n = 20000), για κάθε p:
#   p = 2, 4, 8: άρτιο, άρα το τελευταίο βήμα μοιράζεται στη μέση
#   p = 3, 7:    περιττό, άνισα μερίδια
#   make && sbatch test_knn2.sh      μετά: grep checksum test_knn2-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=0
srun -n 1 ./knn  personal -n 20000        # Part 1: η αναφορά
for p in 1 2 3 4 7 8; do
  srun -n $p ./knn2 personal -n 20000
done
export MPIR_CVAR_ASYNC_PROGRESS=1
srun -n 4 ./knn2 personal -n 20000        # με progress thread
