# Tables from times.csv

## Scaling, personal (median time in s, 2 cores per process, progress thread on, tile 256)

| p | Part 1 | Part 2 | Part 3 |
|---|---|---|---|
| 8 | 199.79 | 110.01 | 104.09 |
| 16 | 101.98 | 55.08 | 55.11 |
| 32 | 54.23 | 29.43 | 28.44 |
| 64 | 26.81 | 14.82 | 13.96 |

## Merging the answers at the end (median, s)

| p | Part 2: Reduce_scatter | Part 3: return |
|---|---|---|
| 8 | 0.052 | 0.014 |
| 16 | 0.064 | 0.012 |
| 32 | 0.124 | 0.008 |
| 64 | 0.322 | 0.006 |

## Data sets, 64 processes x 2 cores, progress thread on (median, s)

| data | Part 1 | Part 2 | Part 3 | FAISS (128 processes) |
|---|---|---|---|---|
| gist1m |  |  | 496.64 | 381.00 |
| mnist | 4.22 | 2.35 | 2.29 | 1.90 |
| personal | 26.81 | 14.82 | 13.96 |  |
| sift1m | 157.40 | 85.36 | 82.06 | 171.00 |

## Part 1 with 128 processes x 1 core (median, s)

| data | Part 1, 128 x 1, thread off | FAISS (128 processes) |
|---|---|---|
| mnist | 3.22 | 1.90 |
| personal | 14.74 |  |
| sift1m | 88.74 | 171.00 |

## Part 1: fraction of communication hidden, (comp + comm - normal) / comm

Values outside [0, 1] mean the run-to-run noise is larger than the communication itself.

| job | data | p | thread | tile | normal | comm | comp | hidden | comm_share |
|---|---|---|---|---|---|---|---|---|---|
| 2823820 | personal | 64 | 0 | 1024 | 32.97 | 0.55 | 32.65 | 0.42 | 0.02 |
| 2823820 | personal | 64 | 1 | 1024 | 33.83 | 0.55 | 33.88 | 1.09 | 0.02 |
| 2823821 | personal | 128 | 0 | 1024 | 84.50 | 2.48 | 84.33 | 0.93 | 0.03 |
| 2823835 | personal | 128 | 0 | 256 | 14.06 | 1.12 | 13.85 | 0.81 | 0.08 |
| 2823836 | personal | 128 | 0 | 1024 | 38.73 | 0.63 | 41.14 | 4.83 | 0.02 |
| 2823837 | personal | 64 | 0 | 256 | 25.35 | 0.55 | 25.22 | 0.76 | 0.02 |
| 2823837 | personal | 64 | 1 | 256 | 26.04 | 0.55 | 25.69 | 0.36 | 0.02 |
| 2823838 | personal | 64 | 0 | 1024 | 30.02 | 0.32 | 29.48 | -0.69 | 0.01 |
| 2823838 | personal | 64 | 1 | 1024 | 31.08 | 0.32 | 31.08 | 1.01 | 0.01 |
| 2823839 | mnist | 64 | 0 | 1024 | 4.25 | 0.89 | 4.16 | 0.89 | 0.21 |
| 2823839 | mnist | 64 | 1 | 1024 | 4.39 | 0.90 | 4.29 | 0.89 | 0.20 |
| 2823842 | personal | 128 | 0 | 256 | 14.30 | 1.47 | 13.91 | 0.73 | 0.10 |
| 2823843 | personal | 128 | 0 | 1024 | 48.98 | 1.10 | 53.53 | 5.12 | 0.02 |
| 2823844 | personal | 64 | 0 | 256 | 24.66 | 1.24 | 24.17 | 0.60 | 0.05 |
| 2823844 | personal | 64 | 1 | 256 | 27.11 | 1.24 | 28.29 | 1.95 | 0.05 |
| 2823845 | personal | 64 | 0 | 1024 | 29.38 | 0.74 | 30.36 | 2.32 | 0.03 |
| 2823845 | personal | 64 | 1 | 1024 | 33.98 | 0.74 | 33.06 | -0.24 | 0.02 |
| 2823846 | mnist | 64 | 0 | 1024 | 4.37 | 0.90 | 4.16 | 0.77 | 0.21 |
| 2823846 | mnist | 64 | 1 | 1024 | 4.39 | 0.90 | 4.31 | 0.91 | 0.20 |
| 2827274 | personal | 64 | 0 | 256 | 23.59 | 0.98 | 23.70 | 1.10 | 0.04 |
| 2827274 | personal | 64 | 1 | 256 | 25.81 | 0.98 | 25.76 | 0.95 | 0.04 |
| 2827275 | mnist | 128 | 0 | 256 | 3.22 | 3.18 | 2.60 | 0.80 | 0.99 |

## Part 3, personal, p = 64: run-to-run variation

6 runs: mean 13.96 s, standard deviation 0.07 s (0.5%), min 13.88, max 14.03

## Part 1, personal, 64 x 2: with and without the progress thread, same job (s)

| job | thread 0 | thread 1 | thread 1 / thread 0 |
|---|---|---|---|
| 2823820 | 32.97 | 33.83 | 1.03 |
| 2823837 | 25.35 | 26.04 | 1.03 |
| 2823838 | 30.02 | 31.08 | 1.04 |
| 2823844 | 24.66 | 27.11 | 1.10 |
| 2823845 | 29.38 | 33.98 | 1.16 |
| 2827274 | 23.59 | 25.81 | 1.09 |

## Peak memory of a typical process (not rank 0), personal (MB, before output)

| p | Part 1 | Part 2 | Part 3 |
|---|---|---|---|
| 1 |  |  | 0 |
| 2 |  |  | 124 |
| 3 |  |  | 121 |
| 4 |  |  | 117 |
| 7 |  |  | 115 |
| 8 | 134 | 215 | 140 |
| 16 | 82 | 163 | 98 |
| 32 | 56 | 142 | 66 |
| 64 | 46 | 135 | 50 |
