#!/bin/bash
# submit_all.sh -- στέλνει ΟΛΕΣ τις μετρήσεις που λείπουν, με μία εντολή.
# Τρέχει στο login node (ΟΧΙ με sbatch):   bash submit_all.sh
#
#  1. ελέγχει ότι δεν τρέχει κανένα job σου (για να μην αλλάξει το make
#     εκτελέσιμο που χρησιμοποιεί κάποιο job)
#  2. make
#  3. test_knn3 στο batch: το τεστ ορθότητας του Part 3
#  4. Part 3 στο rome, ΜΟΝΟ αν περάσει το τεστ (--dependency=afterok):
#       personal + mnist + sift1m (64x2), κλιμάκωση p = 8, 16, 32,
#       personal 5 φορές (64x2), και gist1m μία φορά, ΜΕΤΑ από τα άλλα
#  5. Part 1 με Part 2 στο ίδιο job (p12.sh), για p = 8, 16, 32, 64:
#     καθαρή σύγκριση χρόνου, και η μνήμη τους με getrusage
# Μετά: bash collect_all.sh
set -e
cd "$(dirname "$0")"
source /mnt/apps/share/pds-data/sw/env.sh

running=$(squeue -u $USER -h -t R | wc -l)
if [ "$running" -gt 0 ]; then
  echo "Τρέχουν $running jobs σου: περίμενε να τελειώσουν (squeue -u \$USER) και ξανατρέξε."
  exit 1
fi

make

T=$(sbatch --parsable test_knn3.sh)
echo "test_knn3 (batch):                 $T"
AFTER_TEST="--dependency=afterok:$T"

D=$(sbatch --parsable $AFTER_TEST p3.sh)
echo "p3 personal mnist sift1m (64x2):   $D"
for p in 8 16 32; do
  J=$(sbatch --parsable $AFTER_TEST --ntasks=$p p3.sh personal)
  echo "p3 personal p = $p:                 $J"
done
J=$(sbatch --parsable $AFTER_TEST p3.sh personal 5)
echo "p3 personal x 5 (64x2):            $J"
G=$(sbatch --parsable --dependency=afterok:$D --time=00:40:00 p3.sh gist1m)
echo "p3 gist1m (64x2, after $D):   $G"

for p in 8 16 32 64; do
  if [ $p -eq 8 ]; then TIME="--time=00:30:00"; else TIME=""; fi
  J=$(sbatch --parsable --ntasks=$p $TIME p12.sh)
  echo "p12 Part 1 vs 2, p = $p:            $J"
done

echo
echo "Παρακολούθηση: squeue -u \$USER"
echo "Αν το test_knn3 αποτύχει, τα p3 μένουν με (DependencyNeverSatisfied): scancel τα, και στείλε μου το test_knn3-$T.out"
