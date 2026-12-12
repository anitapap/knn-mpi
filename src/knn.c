/* knn.c -- Part 1: all-kNN με MPI, δακτύλιος με blocking MPI_Sendrecv.
 *   srun ./knn mnist|sift1m|gist1m|personal [n]
 * Κάθε διεργασία κρατά τα δικά της σημεία και τις λίστες τους. Τα blocks
 * περνούν από όλους σε p βήματα: στο βήμα s κρατάω το block της rank-s.
 */
#include "knnblock.h"
#include "knnio.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define K   10
#define AEM 11323

/* το μερίδιο της διεργασίας r από p: σημεία first .. first+m-1 */
static void share(int64_t n, int r, int p, int64_t *first, int64_t *m) {
  *first = n * r / p;
  *m = n * (r + 1) / p - *first;
}

int main(int argc, char **argv) {
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  int rank, p;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);
  /* το MPI μπορεί να δώσει χαμηλότερο επίπεδο από αυτό που ζητήσαμε */
  if (provided < MPI_THREAD_MULTIPLE && rank == 0)
    fprintf(stderr, "warning: MPI gave thread level %d, not MPI_THREAD_MULTIPLE\n", provided);
  if (argc < 2) {
    if (rank == 0) fprintf(stderr, "usage: knn mnist|sift1m|gist1m|personal [n]\n");
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  /* 1. το μερίδιό μου */
  int64_t n, d, first, m;
  double *X;
  if (strcmp(argv[1], "personal") == 0) {
    n = argc > 2 ? atoll(argv[2]) : 524288;    /* μικρό n για τεστ */
    d = 64;
    share(n, rank, p, &first, &m);
    X = personal_share(AEM, n, d, first, m);
  } else {
    char file[256];
    snprintf(file, sizeof file, "/mnt/apps/share/pds-data/%s.mat", argv[1]);
    if (read_share(file, rank, p, &n, &d, &first, &m, &X)) MPI_Abort(MPI_COMM_WORLD, 1);
  }

  /* 2. μνήμη */
  int64_t maxm = (n + p - 1) / p;                       /* το μεγαλύτερο μερίδιο */
  double *nx   = malloc(sizeof(double) * m);            /* νόρμες των δικών μου */
  double *ny   = malloc(sizeof(double) * maxm);         /* νόρμες του cur */
  double *cur  = malloc(sizeof(double) * maxm * d);
  double *next = malloc(sizeof(double) * maxm * d);
  double *G    = malloc(sizeof(double) * TILE * TILE);
  double *bd   = malloc(sizeof(double) * m * K);
  int64_t *bi  = malloc(sizeof(int64_t) * m * K);
  sq_norms(X, m, d, nx);
  knn_init(m, K, bd, bi);
  memcpy(cur, X, sizeof(double) * m * d);               /* βήμα 0: το δικό μου block */

  /* 3. ο δακτύλιος */
  int right = (rank + 1) % p, left = (rank - 1 + p) % p;
  MPI_Barrier(MPI_COMM_WORLD);                          /* όλοι ξεκινούν μαζί */
  double t0 = MPI_Wtime();
  for (int s = 0; s < p; s++) {
    int src = (rank - s + p) % p;                       /* από πού ξεκίνησε το cur */
    int64_t cfirst, cm;
    share(n, src, p, &cfirst, &cm);

    sq_norms(cur, cm, d, ny);                           /* νόρμες του cur */
    knn_block(X, nx, m, first, cur, ny, cm, cfirst, d, K, bd, bi, G);

    if (s < p - 1) {
      MPI_Sendrecv(cur,  (int)(cm * d),   MPI_DOUBLE, right, 0,
                   next, (int)(maxm * d), MPI_DOUBLE, left,  0,
                   MPI_COMM_WORLD, MPI_STATUS_IGNORE);
      double *tmp = cur; cur = next; next = tmp;        /* ό,τι ήρθε γίνεται το cur */
    }
  }
  double t = MPI_Wtime() - t0, tmax;
  MPI_Reduce(&t, &tmax, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

  /* 4. έξοδος: η διεργασία 0 μαζεύει τα πάντα με MPI_Gatherv */
  int *counts = malloc(sizeof(int) * p), *displs = malloc(sizeof(int) * p);
  for (int r = 0; r < p; r++) {
    int64_t fr, mr;
    share(n, r, p, &fr, &mr);
    counts[r] = (int)(mr * K);
    displs[r] = (int)(fr * K);
  }
  double *D = NULL;
  int64_t *I = NULL;
  if (rank == 0) {
    D = malloc(sizeof(double) * n * K);
    I = malloc(sizeof(int64_t) * n * K);
  }
  MPI_Gatherv(bd, (int)(m * K), MPI_DOUBLE,  D, counts, displs, MPI_DOUBLE,  0, MPI_COMM_WORLD);
  MPI_Gatherv(bi, (int)(m * K), MPI_INT64_T, I, counts, displs, MPI_INT64_T, 0, MPI_COMM_WORLD);

  if (rank == 0) {
    double checksum = 0;
    for (int64_t t2 = 0; t2 < n * K; t2++) { D[t2] = sqrt(D[t2]); checksum += D[t2]; }
    const char *dir = getenv("SCRATCH");
    char out[512];
    /* τεστ με δικό τους n: άλλο όνομα, για να μη μπερδευτεί με το πραγματικό */
    if (argc > 2)
      snprintf(out, sizeof out, "%s/knn-%s-%lld.mat", dir ? dir : ".", argv[1], (long long)n);
    else
      snprintf(out, sizeof out, "%s/knn-%s.mat", dir ? dir : ".", argv[1]);
    if (write_knn(out, n, K, I, D)) fprintf(stderr, "could not write %s\n", out);
    printf("%s: n = %lld, d = %lld, p = %d, checksum %.10e\n", argv[1],
           (long long)n, (long long)d, p, checksum);
    printf("point 0: neighbors %lld %lld %lld ..., distances %.6f %.6f %.6f ...\n",
           (long long)I[0], (long long)I[1], (long long)I[2], D[0], D[1], D[2]);
    printf("wrote %s\n", out);

    const char *job = getenv("SLURM_JOB_ID"), *step = getenv("SLURM_STEP_ID");
    const char *async = getenv("MPIR_CVAR_ASYNC_PROGRESS");
    int thread = async && atoi(async) == 1;
    printf("%s,%s,%s,1,%d,%d,%.3f\n", job ? job : "-", step ? step : "-", argv[1],
           p, thread, tmax);
    free(D); free(I);
  }

  free(counts); free(displs);
  free(X); free(nx); free(ny); free(cur); free(next); free(G); free(bd); free(bi);
  MPI_Finalize();
  return 0;
}
 