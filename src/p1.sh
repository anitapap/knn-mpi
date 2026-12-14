#!/bin/bash -l
#SBATCH --job-name=p1
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Part 1: πόση επικοινωνία κρύβεται. Τρεις λειτουργίες (normal, comm, comp),
# με το progress thread ανοιχτό και κλειστό, στους ίδιους 128 πυρήνες:
#
#   sbatch p1.sh                                   64 διεργασίες x 2 πυρήνες: thread 1 και 0
#   sbatch --ntasks=128 --cpus-per-task=1 p1.sh    128 διεργασίες x 1 πυρήνα: thread 0
#   sbatch p1.sh mnist                             άλλα δεδομένα (default: personal)
#   sbatch p1.sh personal ./knn1024                άλλο εκτελέσιμο (default: ./knn, tile 256)
#   sbatch p1.sh personal ./knn "0 1"              σειρά του thread: πρώτα χωρίς, μετά με
#                                                  (default "1 0": πρώτα με, μετά χωρίς)
#
# Οι επιλογές του sbatch στη γραμμή εντολών νικούν τις #SBATCH, άρα ένα script
# κάνει και για τα δύο. Μετά:  grep -h '^[0-9]*,[0-9]*,' p1-*.out >> ../times.csv
source /mnt/apps/share/pds-data/sw/env.sh
DATA=${1:-personal}
BIN=${2:-./knn}
CPT=${SLURM_CPUS_PER_TASK:-1}
echo "job $SLURM_JOB_ID: $SLURM_NTASKS tasks x $CPT cpus on $SLURM_JOB_NODELIST, $BIN $DATA"

# το thread θέλει δικό του πυρήνα: με 1 πυρήνα ανά διεργασία, μόνο χωρίς thread
# Το 3ο όρισμα αλλάζει τη σειρά, για να φανεί αν μετράει η σειρά και όχι το thread.
if [ "$CPT" -ge 2 ]; then THREADS=${3:-"1 0"}; else THREADS="0"; fi
echo "thread order: $THREADS"

for th in $THREADS; do
  export MPIR_CVAR_ASYNC_PROGRESS=$th
  for mode in normal comm comp; do
    srun $BIN $DATA -m $mode          # ένα run ανά job step
  done
done

# μνήμη ανά step (MaxRSS): για την αναφορά
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
