#!/bin/bash -l
#SBATCH --job-name=p2
#SBATCH --partition=rome
#SBATCH --ntasks=64
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Part 2 στα σύνολα δεδομένων: 64 διεργασίες x 2 πυρήνες, thread ON, tile 256.
#   sbatch p2.sh                                 personal, mnist, sift1m (default)
#   sbatch p2.sh personal                        μόνο personal
#   for p in 8 16 32; do sbatch --ntasks=$p p2.sh personal; done      κλιμάκωση
# Μνήμη: κάθε διεργασία κρατά n x 160 bytes (personal 84 MB, sift1m 160 MB),
# η 0 και άλλα ~3 x n x 160 bytes για την έξοδο. Το sacct στο τέλος δίνει MaxRSS.
# Μετά:  grep -h '^[0-9]*,[0-9]*,' p2-<job>.out >> ../times.csv
source /mnt/apps/share/pds-data/sw/env.sh
CPT=${SLURM_CPUS_PER_TASK:-1}
if [ "$CPT" -ge 2 ]; then TH=1; else TH=0; fi
export MPIR_CVAR_ASYNC_PROGRESS=$TH
DATASETS=${1:-"personal mnist sift1m"}
echo "job $SLURM_JOB_ID: $SLURM_NTASKS tasks x $CPT cpus on $SLURM_JOB_NODELIST, thread $TH, $DATASETS"
for data in $DATASETS; do
  srun ./knn2 $data                     # ένα run ανά job step
done
sacct -j $SLURM_JOB_ID -o JobID,NTasks,AllocCPUS,Elapsed,MaxRSS,State
