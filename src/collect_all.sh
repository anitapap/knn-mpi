#!/bin/bash
# collect_all.sh -- όταν τελειώσουν όλα τα jobs του submit_all.sh:
#   bash collect_all.sh
# Προσθέτει τις γραμμές CSV στο times.csv, τυπώνει μνήμη και checksums,
# και μετακινεί τα .out στο done/ (για να μην ξαναπροστεθούν).
set -e
cd "$(dirname "$0")"
if [ "$(squeue -u $USER -h | wc -l)" -gt 0 ]; then
  echo "Υπάρχουν ακόμα jobs στην ουρά (squeue -u \$USER): περίμενε."; exit 1
fi
mkdir -p done
FILES=$(ls p3-*.out p12-*.out 2>/dev/null || true)
if [ -z "$FILES" ]; then echo "Δεν βρέθηκαν p3-*.out ή p12-*.out."; exit 1; fi

echo "== τεστ ορθότητας";  tail -5 test_knn3-*.out 2>/dev/null || true
echo; echo "== checksums";   grep -h checksum $FILES
echo; echo "== μνήμη (πριν την έξοδο)"
for f in $FILES; do echo "-- $f"; grep -h "before output\|^# part\|^personal\|^mnist\|^sift1m\|^gist1m" $f | grep -v wrote; done
echo; echo "== γραμμές CSV που προστίθενται στο ../times.csv"
grep -h '^[0-9]*,[0-9]*,' $FILES | tee -a ../times.csv
mv $FILES test_knn3-*.out done/ 2>/dev/null || true
echo; echo "Έτοιμο. Τα .out είναι στο done/."
