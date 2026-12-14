#!/bin/bash -l
#SBATCH --job-name=test_ties
#SBATCH --partition=batch
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out
# (α) Ισοπαλίες: δεδομένα "ties" (συντεταγμένες 0, 1, 2 σε d = 8, n = 20000):
#     πολλές ΑΚΡΙΒΕΙΣ ισοπαλίες και διπλά σημεία. Με τη σειρά (απόσταση, id)
#     όλα πρέπει να δίνουν ΚΑΙ ίδιο checksum ΚΑΙ ίδιο idx:
#     checksum 1.3891841421e+05, idx 4693255512
# (β) Περιττό μερίδιο στο τελευταίο βήμα του Part 2: n = 20002, p = 2 και 4
#     (μερίδια 10001 / 5000-5001). Ίδια με το p = 1 του Part 1:
#     checksum 4.8627458002e+05, idx 10966245497
#   make && sbatch test_ties.sh      μετά: grep checksum test_ties-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=0
for p in 1 4 7;     do srun -n $p ./knn  ties; done
for p in 1 2 3 4 8; do srun -n $p ./knn2 ties; done
srun -n 1 ./knn  personal -n 20002
for p in 2 4;       do srun -n $p ./knn2 personal -n 20002; done
