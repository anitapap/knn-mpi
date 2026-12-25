/* knn2.c -- Part 2: κάθε απόσταση μία φορά, ο απλός τρόπος.
 *
 *   srun ./knn2 mnist|sift1m|gist1m|personal [-n N]
 *
 * Μισός γύρος στον δακτύλιο: στο βήμα s η διεργασία r κρατά το block της
 * r-s, και το ζεύγος {r, r-s} το υπολογίζει ΜΟΝΟ αυτή (η r-s θα το έβλεπε
 * στο βήμα p-s, που δεν φτάνουμε ποτέ). Από κάθε απόσταση ενημερώνονται οι
 * σελίδες και των δύο σημείων, σε ένα "τετράδιο" για όλα τα n σημεία.
 * Στο τέλος, το MPI_Reduce_scatter δίνει σε κάθε διεργασία τις τελικές
 * σελίδες των δικών της σημείων.
 */
#include "knnblock.h"
#include "knnsym.h"
#include "knnio.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/resource.h>

#define AEM 11323

static void share(int64_t n, int r, int p, int64_t *first, int64_t *m) {
  *first = n * r / p;
  *m = n * (r + 1) / p - *first;
}

static void usage(int rank) {
  if (rank == 0) fprintf(stderr, "usage: knn2 mnist|sift1m|gist1m|personal|ties [-n N]\n");
  MPI_Abort(MPI_COMM_WORLD, 1);
}

/* Μνήμη: η μέγιστη (peak RSS) που έχει χρησιμοποιήσει ΜΕΧΡΙ ΤΩΡΑ η διεργασία,
 * από το λειτουργικό (getrusage, σε KB στο Linux). Μετριέται ΜΕΣΑ στο
 * πρόγραμμα, σε κάθε διεργασία, γιατί το sacct δειγματοληπτεί κάθε ~30 s
 * (χάνει τα σύντομα steps) και δίνει μόνο τη χειρότερη διεργασία.
 * Τυπώνει min / μέσο όρο / max σε όλες, το max ΧΩΡΙΣ τη 0 (μια "τυπική"
 * διεργασία) και τη 0 (που κρατά επιπλέον την έξοδο). Περιέχει και τη
 * μνήμη του MPI και του OpenBLAS, όχι μόνο τους δικούς μας πίνακες. */
static void report_mem(const char *when, int rank, int p) {
  struct rusage u;
  getrusage(RUSAGE_SELF, &u);
  double me = u.ru_maxrss / 1024.0, other = rank ? me : 0, mn, mx, sum, omx;
  MPI_Reduce(&me,    &mn,  1, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(&me,    &mx,  1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(&me,    &sum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  MPI_Reduce(&other, &omx, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  if (rank == 0)
    printf("# memory %-13s MB: min %7.1f  avg %7.1f  max %7.1f  | others max %7.1f  rank 0 %7.1f\n",
           when, mn, sum / p, mx, omx, me);
}

int main(int argc, char **argv) {
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  int rank, p;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);
  const char *async = getenv("MPIR_CVAR_ASYNC_PROGRESS");
  int thread = async && atoi(async) == 1;
  if (provided < MPI_THREAD_MULTIPLE) {
    if (rank == 0)
      fprintf(stderr, "%s: MPI gave thread level %d, not MPI_THREAD_MULTIPLE (%d)\n",
              thread ? "error" : "warning", provided, MPI_THREAD_MULTIPLE);
    if (thread) MPI_Abort(MPI_COMM_WORLD, 1);
  }

  if (argc < 2) usage(rank);
  const char *data = argv[1];
  int64_t n_arg = 0;
  for (int a = 2; a < argc; a++) {
    if (!strcmp(argv[a], "-n") && a + 1 < argc) n_arg = atoll(argv[++a]);
    else usage(rank);
  }

  /* 1. το μερίδιό μου (όπως στο Part 1) */
  int64_t n, d, first, m;
  double *X;
  if (strcmp(data, "personal") == 0) {
    n = n_arg > 0 ? n_arg : 524288;
    d = 64;
    share(n, rank, p, &first, &m);
    X = personal_share(AEM, n, d, first, m);
  } else if (strcmp(data, "ties") == 0) {
    /* τεστ ισοπαλιών: συντεταγμένες 0, 1, 2 σε d = 8. Οι αποστάσεις είναι
     * μικροί ακέραιοι, υπολογίζονται ΑΚΡΙΒΩΣ με κάθε σειρά πράξεων, και
     * υπάρχουν πολλές ακριβείς ισοπαλίες (και διπλά σημεία, απόσταση 0). */
    n = n_arg > 0 ? n_arg : 20000;
    d = 8;
    share(n, rank, p, &first, &m);
    X = personal_share(AEM, n, d, first, m);
    for (int64_t t = 0; t < m * d; t++) X[t] = floor(3 * X[t]);
  } else {
    char file[256];
    snprintf(file, sizeof file, "/mnt/apps/share/pds-data/%s.mat", data);
    if (read_share(file, rank, p, &n, &d, &first, &m, &X)) MPI_Abort(MPI_COMM_WORLD, 1);
  }

  /* 2. μνήμη. Το τετράδιο E: n σελίδες των 160 bytes, σε ΚΑΘΕ διεργασία.
   * Αυτό είναι το κόστος του "απλού τρόπου": O(n), όχι O(n/p). */
  int64_t maxm = (n + p - 1) / p;
  double *nx   = malloc(sizeof(double) * m);
  double *ny   = malloc(sizeof(double) * maxm);
  double *cur  = calloc(maxm * d, sizeof(double));
  double *next = calloc(maxm * d, sizeof(double));
  double *G    = malloc(sizeof(double) * TILE * TILE);
  knn_entry *E = malloc(sizeof(knn_entry) * n);
  if (!E) { fprintf(stderr, "rank %d: no memory for %lld entries\n", rank, (long long)n);
            MPI_Abort(MPI_COMM_WORLD, 1); }
  sq_norms(X, m, d, nx);
  entry_init(n, E);
  memcpy(cur, X, sizeof(double) * m * d);

  /* 3. μισός γύρος: βήματα s = 0 .. S, με S = p/2 (ακέραια διαίρεση) */
  int S = p / 2;
  int right = (rank + 1) % p, left = (rank - 1 + p) % p;
  double t_comp = 0, t_wait = 0;
  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();
  for (int s = 0; s <= S; s++) {
    int src = (rank - s + p) % p;
    int64_t cfirst, cm;
    share(n, src, p, &cfirst, &cm);

    /* (α) το επόμενο block έρχεται όσο υπολογίζω (όπως στο Part 1).
     * Στο τελευταίο βήμα, s = S, δεν χρειάζεται άλλο. */
    MPI_Request req[2];
    MPI_Status st[2];
    int nreq = 0;
    if (s < S) {
      MPI_Irecv(next, (int)(maxm * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &req[nreq++]);
      MPI_Isend(cur,  (int)(cm * d),   MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[nreq++]);
    }

    /* (β) υπολογισμός */
    double tc = MPI_Wtime();
    sq_norms(cur, cm, d, ny);
    if (s == 0) {
      /* το δικό μου block με τον εαυτό του: μόνο γραμμές, όπως στο Part 1
       * (με both = 1 κάθε ζεύγος θα έμπαινε δύο φορές) */
      knn_block_sym(X, nx, m, first, cur, ny, cm, cfirst, d, E, 0, G);
    } else if (2 * s < p) {
      /* κανονικό βήμα: το ζεύγος {rank, src} το βλέπω μόνο εγώ */
      knn_block_sym(X, nx, m, first, cur, ny, cm, cfirst, d, E, 1, G);
    } else {
      /* s = p/2 με άρτιο p: το ζεύγος {rank, src} το έχουν ΚΑΙ ΟΙ ΔΥΟ.
       * Το μοιράζουμε στη μέση, για να δουλεύουν και οι δύο από μισή δουλειά:
       * lo = η μικρότερη από τις δύο, hi = η μεγαλύτερη.
       *   lo: τις ΠΡΩΤΕΣ m_lo/2 γραμμές του δικού της block  x  όλο το block της hi
       *   hi: όλο το δικό της block  x  τις ΤΕΛΕΥΤΑΙΕΣ m_lo - m_lo/2 του block της lo
       * Μαζί καλύπτουν όλο το block lo x hi, κάθε απόσταση ακριβώς μία φορά. */
      if (rank < src) {
        knn_block_sym(X, nx, m / 2, first, cur, ny, cm, cfirst, d, E, 1, G);
      } else {
        int64_t h = cm / 2;          /* = m_lo/2 της lo: ίδιος υπολογισμός, ίδιο αποτέλεσμα */
        knn_block_sym(X, nx, m, first, cur + h * d, ny + h, cm - h, cfirst + h, d, E, 1, G);
      }
    }
    t_comp += MPI_Wtime() - tc;

    /* (γ) αναμονή, (δ) swap */
    double tw = MPI_Wtime();
    MPI_Waitall(nreq, req, st);
    t_wait += MPI_Wtime() - tw;
    if (nreq > 0) { double *tmp = cur; cur = next; next = tmp; }
  }

  /* Barrier: ο χρόνος του δακτυλίου είναι μέχρι να τελειώσει ΚΑΙ ο πιο αργός.
   * Χωρίς αυτό, ο χρόνος της reduction στις γρήγορες διεργασίες θα περιείχε
   * και την αναμονή τους για τις αργές, και η σύγκριση δακτύλιος/reduction
   * δεν θα ήταν καθαρή. Το συνολικό δεν αλλάζει: η reduction περιμένει
   * ούτως ή άλλως όλους. */
  MPI_Barrier(MPI_COMM_WORLD);
  double t_ring = MPI_Wtime() - t0;

  /* 4. η συγχώνευση: κάθε διεργασία στέλνει όλο το τετράδιο (n σελίδες) και
   * παίρνει πίσω, συγχωνευμένες από όλους, τις m σελίδες των δικών της
   * σημείων. counts[r] = πόσες σελίδες παίρνει η διεργασία r: με τη σειρά
   * των rank, όπως είναι και τα σημεία στο τετράδιο. */
  MPI_Datatype T = entry_type();
  MPI_Op OP = merge_op();
  int *counts = malloc(sizeof(int) * p), *displs = malloc(sizeof(int) * p);
  for (int r = 0; r < p; r++) {
    int64_t fr, mr;
    share(n, r, p, &fr, &mr);
    counts[r] = (int)mr;
    displs[r] = (int)fr;
  }
  knn_entry *Eown = malloc(sizeof(knn_entry) * (m > 0 ? m : 1));
  double tr = MPI_Wtime();
  MPI_Reduce_scatter(E, Eown, counts, T, OP, MPI_COMM_WORLD);
  double t_reduce = MPI_Wtime() - tr;
  double t_total = MPI_Wtime() - t0;
  free(E);                                   /* το τετράδιο δεν χρειάζεται πια */

  double mine[5] = { t_total, t_comp, t_wait, t_ring, t_reduce }, mx[5], mn[5], sum[5];
  MPI_Reduce(mine, mx,  5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(mine, mn,  5, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(mine, sum, 5, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  report_mem("before output", rank, p);   /* ο αλγόριθμος μόνος του (μαζί με το τετράδιο) */

  /* 5. έξοδος: οι σελίδες μου -> πίνακες idx, dist -> Gatherv στη 0, όπως στο
   * Part 1. Εδώ το Gatherv παίρνει σελίδες (τύπος T) και η 0 τις χωρίζει. */
  knn_entry *Eall = NULL;
  if (rank == 0) Eall = malloc(sizeof(knn_entry) * n);
  MPI_Gatherv(Eown, (int)m, T, Eall, counts, displs, T, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    double *D = malloc(sizeof(double) * n * KNN_K);
    int64_t *I = malloc(sizeof(int64_t) * n * KNN_K);
    double checksum = 0;
    int64_t idxsum = 0;            /* checksum και της ΣΕΙΡΑΣ των ids, όπως στο knn.c */
    for (int64_t g = 0; g < n; g++)
      for (int t = 0; t < KNN_K; t++) {
        D[g * KNN_K + t] = sqrt(Eall[g].d[t]);
        I[g * KNN_K + t] = Eall[g].i[t];
        checksum += D[g * KNN_K + t];
        idxsum += I[g * KNN_K + t] * (t + 1);
      }
    const char *dir = getenv("SCRATCH");
    char out[512];
    if (n_arg > 0) snprintf(out, sizeof out, "%s/knn-%s-%lld-part2.mat", dir ? dir : ".", data, (long long)n);
    else           snprintf(out, sizeof out, "%s/knn-%s-part2.mat", dir ? dir : ".", data);
    if (write_knn(out, n, KNN_K, I, D)) fprintf(stderr, "could not write %s\n", out);
    printf("%s: n = %lld, d = %lld, p = %d, checksum %.10e, idx %lld\n", data,
           (long long)n, (long long)d, p, checksum, (long long)idxsum);
    printf("point 0: neighbors %lld %lld %lld ..., distances %.6f %.6f %.6f ...\n",
           (long long)I[0], (long long)I[1], (long long)I[2], D[0], D[1], D[2]);
    printf("wrote %s\n", out);
    free(D); free(I); free(Eall);

    /* 6. χρόνοι και CSV:
     * job,step,data,part,p,thread,total,mode,wait,comp,tile,comp_min,comp_avg,wait_min,wait_avg,ring,reduce */
    const char *job = getenv("SLURM_JOB_ID"), *step = getenv("SLURM_STEP_ID");
    printf("# part 2, tile %d, thread %d, %d steps, table %.1f MB per process\n",
           TILE, thread, S + 1, sizeof(knn_entry) * (double)n / 1e6);
    printf("#                             min       avg       max  (seconds, over %d processes)\n", p);
    printf("#   total                 %9.3f %9.3f %9.3f\n", mn[0], sum[0] / p, mx[0]);
    printf("#   ring (until barrier)  %9.3f %9.3f %9.3f\n", mn[3], sum[3] / p, mx[3]);
    printf("#     compute             %9.3f %9.3f %9.3f\n", mn[1], sum[1] / p, mx[1]);
    printf("#     waiting (Waitall)   %9.3f %9.3f %9.3f\n", mn[2], sum[2] / p, mx[2]);
    printf("#   Reduce_scatter        %9.3f %9.3f %9.3f\n", mn[4], sum[4] / p, mx[4]);
    printf("%s,%s,%s,2,%d,%d,%.3f,normal,%.3f,%.3f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
           job ? job : "-", step ? step : "-", data, p, thread, mx[0],
           mx[2], mx[1], TILE, mn[1], sum[1] / p, mn[2], sum[2] / p, mx[3], mx[4]);
  }

  MPI_Op_free(&OP);
  MPI_Type_free(&T);
  free(counts); free(displs); free(Eown);
  free(X); free(nx); free(ny); free(cur); free(next); free(G);
  report_mem("at end", rank, p);          /* + η έξοδος (μετρά στη 0) */
  MPI_Finalize();
  return 0;
}
