#!/bin/bash -l
# Οι γραμμές #SBATCH είναι οδηγίες προς το Slurm (για το bash είναι σχόλια):
#SBATCH --job-name=test_block
#SBATCH --partition=batch
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=1G
#SBATCH --time=00:05:00
#SBATCH --output=%x-%j.out
# job-name: το όνομα του job. partition: batch (το rome δεν δέχτηκε job με 1 πυρήνα: QOSMinCpuNotSatisfied).
# ntasks=1, cpus-per-task=1: μία διεργασία με έναν πυρήνα (το τεστ είναι σειριακό).
# mem-per-cpu: μνήμη ανά πυρήνα. time: μετά από 5 λεπτά το Slurm το σταματά.
# output: %x = job-name, %j = αριθμός job -> test_block-<job>.out
#
# check knn_block against a plain triple loop, on one core
#   make && sbatch test.sh
source /mnt/apps/share/pds-data/sw/env.sh   # compiler, MPI, OpenBLAS (1 thread)
srun ./test_block 3000 20     # κάθε srun είναι ένα job step
srun ./test_block 2500 784    # d του MNIST
