/* knn.c -- Part 1: all-kNN με MPI, η επικοινωνία κρυμμένη πίσω από τον υπολογισμό.
 *
 *   srun ./knn mnist|sift1m|gist1m|personal [-n N] [-m normal|comp|comm]
 *
 *   -n N     μόνο για το personal: N σημεία αντί για 2^19 (για τεστ)
 *   -m mode  normal: κανονικά (υπολογισμός + επικοινωνία μαζί)
 *            comp:   μόνο υπολογισμός, ο δακτύλιος δεν στέλνει τίποτα
 *            comm:   μόνο επικοινωνία, ο δακτύλιος δεν υπολογίζει τίποτα
 *            Στα comp και comm τα αποτελέσματα δεν είναι σωστά: μόνο χρόνοι.
 *
 * Κάθε διεργασία κρατά τα δικά της σημεία και τις λίστες k-best τους. Τα
 * blocks περνούν από όλους σε p βήματα: στο βήμα s κρατάω το block που
 * ξεκίνησε από τη διεργασία rank-s. Όσο υπολογίζω πάνω στο cur, το επόμενο
 * block έρχεται στο next.
 */
#include "knnblock.h"
#include "knnio.h"
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <sys/resource.h>

#define K   10
#define AEM 11323

enum { NORMAL, COMP_ONLY, COMM_ONLY };
static const char *mode_name[] = { "normal", "comp", "comm" };

/* το μερίδιο της διεργασίας r από p: σημεία first .. first+m-1 */
static void share(int64_t n, int r, int p, int64_t *first, int64_t *m) {
  *first = n * r / p;
  *m = n * (r + 1) / p - *first;
}

static void usage(int rank) {
  if (rank == 0)
    fprintf(stderr, "usage: knn mnist|sift1m|gist1m|personal|ties [-n N] [-m normal|comp|comm]\n");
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
  /* MPI_THREAD_MULTIPLE: το progress thread του MPI καλεί τη βιβλιοθήκη
   * παράλληλα με το δικό μας thread, άρα πρέπει να το επιτρέπει */
  int provided;
  MPI_Init_thread(&argc, &argv, MPI_THREAD_MULTIPLE, &provided);
  int rank, p;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &p);

  /* το progress thread ανοίγει με MPIR_CVAR_ASYNC_PROGRESS=1 (στο batch script) */
  const char *async = getenv("MPIR_CVAR_ASYNC_PROGRESS");
  int thread = async && atoi(async) == 1;
  if (provided < MPI_THREAD_MULTIPLE) {
    /* χωρίς thread δεν μας πειράζει. Με thread η μέτρηση δεν θα σήμαινε
     * αυτό που νομίζουμε: σταματάμε. */
    if (rank == 0)
      fprintf(stderr, "%s: MPI gave thread level %d, not MPI_THREAD_MULTIPLE (%d)\n",
              thread ? "error" : "warning", provided, MPI_THREAD_MULTIPLE);
    if (thread) MPI_Abort(MPI_COMM_WORLD, 1);
  }

  /* ορίσματα */
  if (argc < 2) usage(rank);
  const char *data = argv[1];
  int64_t n_arg = 0;
  int mode = NORMAL;
  for (int a = 2; a < argc; a++) {
    if (!strcmp(argv[a], "-n") && a + 1 < argc) n_arg = atoll(argv[++a]);
    else if (!strcmp(argv[a], "-m") && a + 1 < argc) {
      const char *v = argv[++a];
      if      (!strcmp(v, "normal")) mode = NORMAL;
      else if (!strcmp(v, "comp"))   mode = COMP_ONLY;
      else if (!strcmp(v, "comm"))   mode = COMM_ONLY;
      else usage(rank);
    } else usage(rank);
  }

  /* 1. το μερίδιό μου */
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

  /* 2. μνήμη. cur, next με calloc: στο comp δεν έρχεται τίποτα, και οι
   * γραμμές πέρα από τα m δικά μου σημεία πρέπει να έχουν κάτι ορισμένο (0) */
  int64_t maxm = (n + p - 1) / p;                         /* το μεγαλύτερο μερίδιο */
  double *nx   = malloc(sizeof(double) * m);              /* νόρμες των δικών μου */
  double *ny   = malloc(sizeof(double) * maxm);           /* νόρμες του cur */
  double *cur  = calloc(maxm * d, sizeof(double));        /* block που υπολογίζω */
  double *next = calloc(maxm * d, sizeof(double));        /* block που έρχεται */
  double *G    = malloc(sizeof(double) * TILE * TILE);
  double *bd   = malloc(sizeof(double) * m * K);
  int64_t *bi  = malloc(sizeof(int64_t) * m * K);
  sq_norms(X, m, d, nx);
  knn_init(m, K, bd, bi);
  memcpy(cur, X, sizeof(double) * m * d);                 /* βήμα 0: το δικό μου block */

  /* 3. ο δακτύλιος */
  int right = (rank + 1) % p, left = (rank - 1 + p) % p;
  double t_comp = 0, t_wait = 0;                          /* χρόνοι αυτής της διεργασίας */
  MPI_Barrier(MPI_COMM_WORLD);                            /* όλοι ξεκινούν μαζί */
  double t0 = MPI_Wtime();
  for (int s = 0; s < p; s++) {
    int src = (rank - s + p) % p;                         /* από πού ξεκίνησε το cur */
    int64_t cfirst, cm;
    share(n, src, p, &cfirst, &cm);

    /* (α) "παραγγέλνω" τη μεταφορά ΠΡΙΝ υπολογίσω. Δεν περιμένουν: απλώς
     * την ξεκινούν. Πρώτα το Irecv, ώστε όταν φτάσει το μήνυμα του left να
     * υπάρχει ήδη θέση γι' αυτό (στο next). */
    MPI_Request req[2];
    MPI_Status st[2];           /* πραγματικός πίνακας: χωρίς το ψευδές warning του gcc 14 */
    int nreq = 0;
    if (s < p - 1 && mode != COMP_ONLY) {
      MPI_Irecv(next, (int)(maxm * d), MPI_DOUBLE, left,  0, MPI_COMM_WORLD, &req[nreq++]);
      MPI_Isend(cur,  (int)(cm * d),   MPI_DOUBLE, right, 0, MPI_COMM_WORLD, &req[nreq++]);
    }

    /* (β) υπολογισμός πάνω στο cur, όσο η μεταφορά (ελπίζουμε) προχωρά.
     * Το cur το διαβάζουμε ενώ στέλνεται: επιτρέπεται (MPI-3), αρκεί να μην
     * το ΓΡΑΦΟΥΜΕ. Το next δεν το αγγίζουμε καθόλου. */
    if (mode != COMM_ONLY) {
      double tc = MPI_Wtime();
      sq_norms(cur, cm, d, ny);
      knn_block(X, nx, m, first, cur, ny, cm, cfirst, d, K, bd, bi, G);
      t_comp += MPI_Wtime() - tc;
    }

    /* (γ) περιμένω να τελειώσουν και οι δύο μεταφορές. Ό,τι χρόνο περάσω
     * εδώ είναι επικοινωνία που ΔΕΝ κρύφτηκε (ή αναμονή για πιο αργό γείτονα). */
    double tw = MPI_Wtime();
    MPI_Waitall(nreq, req, st);
    t_wait += MPI_Wtime() - tw;

    /* (δ) ό,τι ήρθε γίνεται το cur. Το παλιό cur έχει πια σταλεί, άρα
     * μπορεί να γίνει το next του επόμενου βήματος. */
    if (nreq > 0) { double *tmp = cur; cur = next; next = tmp; }
  }
  /* min, μέσος όρος, max σε όλες τις διεργασίες. Ο συνολικός χρόνος είναι
   * του πιο αργού (max). Το min και ο μέσος όρος δείχνουν την ανισορροπία:
   * αν min comp << max comp, κάποιες διεργασίες υπολογίζουν πολύ πιο αργά
   * από άλλες, και οι γρήγορες τις περιμένουν μέσα στο MPI_Waitall. */
  double mine[3] = { MPI_Wtime() - t0, t_comp, t_wait }, mx[3], mn[3], sum[3];
  MPI_Reduce(mine, mx,  3, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(mine, mn,  3, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(mine, sum, 3, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  report_mem("before output", rank, p);   /* ο αλγόριθμος μόνος του */

  /* 4. έξοδος: μόνο στο normal, αλλιώς οι λίστες δεν είναι σωστές */
  if (mode == NORMAL) {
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
      int64_t idxsum = 0;          /* checksum και της ΣΕΙΡΑΣ των ids: θέση r μετρά (r+1) φορές */
      for (int64_t t = 0; t < n * K; t++) {
        D[t] = sqrt(D[t]); checksum += D[t];
        idxsum += I[t] * (t % K + 1);
      }
      const char *dir = getenv("SCRATCH");
      char out[512];
      /* τεστ με δικό τους n: άλλο όνομα, για να μη μπερδευτεί με το πραγματικό */
      if (n_arg > 0)
        snprintf(out, sizeof out, "%s/knn-%s-%lld.mat", dir ? dir : ".", data, (long long)n);
      else
        snprintf(out, sizeof out, "%s/knn-%s.mat", dir ? dir : ".", data);
      if (write_knn(out, n, K, I, D)) fprintf(stderr, "could not write %s\n", out);
      printf("%s: n = %lld, d = %lld, p = %d, checksum %.10e, idx %lld\n", data,
             (long long)n, (long long)d, p, checksum, (long long)idxsum);
      printf("point 0: neighbors %lld %lld %lld ..., distances %.6f %.6f %.6f ...\n",
             (long long)I[0], (long long)I[1], (long long)I[2], D[0], D[1], D[2]);
      printf("wrote %s\n", out);
      free(D); free(I);
    }
    free(counts); free(displs);
  }

  /* 5. οι χρόνοι, και η γραμμή για το times.csv:
   *    job,step,data,part,p,thread,total,mode,wait,comp,tile,comp_min,comp_avg,wait_min,wait_avg
   *    (total, wait, comp: max σε όλες τις διεργασίες) */
  if (rank == 0) {
    const char *job = getenv("SLURM_JOB_ID"), *step = getenv("SLURM_STEP_ID");
    printf("# mode %s, tile %d, thread %d       min       avg       max  (seconds, over %d processes)\n",
           mode_name[mode], TILE, thread, p);
    printf("#   total                     %9.3f %9.3f %9.3f\n", mn[0], sum[0] / p, mx[0]);
    printf("#   compute                   %9.3f %9.3f %9.3f\n", mn[1], sum[1] / p, mx[1]);
    printf("#   waiting in MPI_Waitall    %9.3f %9.3f %9.3f\n", mn[2], sum[2] / p, mx[2]);
    printf("%s,%s,%s,1,%d,%d,%.3f,%s,%.3f,%.3f,%d,%.3f,%.3f,%.3f,%.3f\n",
           job ? job : "-", step ? step : "-", data, p, thread, mx[0], mode_name[mode],
           mx[2], mx[1], TILE, mn[1], sum[1] / p, mn[2], sum[2] / p);
  }

  free(X); free(nx); free(ny); free(cur); free(next); free(G); free(bd); free(bi);
  report_mem("at end", rank, p);          /* + η έξοδος (μετρά στη 0) */
  MPI_Finalize();
  return 0;
}
