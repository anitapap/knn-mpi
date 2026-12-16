#!/bin/bash -l
#SBATCH --job-name=test_uneven
#SBATCH --partition=batch
#SBATCH --ntasks=7
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:10:00
#SBATCH --output=%x-%j.out
# Τεστ ορθότητας με ΑΝΙΣΑ μερίδια: n = 20000 δεν διαιρείται με 3 ούτε με 7.
#   p = 3: 6666, 6667, 6667 σημεία      p = 7: 2857 x 6 και 2858
# Ελέγχει maxm, cm, counts/displs του Gatherv, και το calloc στο comp.
# Όλα τα normal πρέπει να δώσουν checksum 4.8623013037e+05, όπως το p = 1.
#   make && sbatch test_uneven.sh      μετά: grep checksum test_uneven-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
export MPIR_CVAR_ASYNC_PROGRESS=0
srun -n 1 ./knn personal -n 20000                 # η αναφορά
srun -n 3 ./knn personal -n 20000                 # άνισα, 3
srun -n 7 ./knn personal -n 20000                 # άνισα, 7
srun -n 3 ./knn1024 personal -n 20000             # άνισα + tile 1024 (άλλες άκρες tiles)
srun -n 3 ./knn personal -n 20000 -m comm         # πρέπει απλώς να τρέξει
srun -n 3 ./knn personal -n 20000 -m comp         # το cur έχει 6666 σημεία, το cm 6667: calloc
export MPIR_CVAR_ASYNC_PROGRESS=1
srun -n 3 ./knn personal -n 20000                 # άνισα, με progress thread
