#!/bin/bash -l
#SBATCH --job-name=test_knn
#SBATCH --partition=batch
#SBATCH --ntasks=4
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out
# Τεστ του δακτυλίου: το ίδιο πρόβλημα με 1 και με 4 διεργασίες.
# Με p = 1 δεν υπάρχει επικοινωνία (μόνο το knn_block, ήδη ελεγμένο).
# Αν τα δύο checksums είναι ίδια, ο δακτύλιος είναι σωστός.
#   make && sbatch test_knn.sh       μετά: cat test_knn-<job>.out
source /mnt/apps/share/pds-data/sw/env.sh
srun -n 1 ./knn personal 20000
srun -n 4 ./knn personal 20000
