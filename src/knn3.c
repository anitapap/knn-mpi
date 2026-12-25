/* knn3.c -- Part 3: κάθε απόσταση μία φορά, και οι απαντήσεις ταξιδεύουν
 * μαζί με τα δεδομένα. Μνήμη O(n/p) σε κάθε διεργασία.
 *
 *   srun ./knn3 mnist|sift1m|gist1m|personal|ties [-n N]
 *
 * Μισός γύρος όπως στο Part 2. Η διαφορά: κάθε διεργασία ΔΕΝ έχει σελίδες
 * για όλα τα n σημεία. Έχει:
 *   mine:          τις σελίδες των δικών της m σημείων (από τις γραμμές)
 *   curL, nextL:   τις σελίδες του block που ταξιδεύει (από τις στήλες),
 *                  που ταξιδεύουν ΜΑΖΙ με τις συντεταγμένες curX, nextX
 * Στο τέλος κάθε curL γυρίζει στον κάτοχο των σημείων του, που το
 * συγχωνεύει στο δικό του mine.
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
  if (rank == 0) fprintf(stderr, "usage: knn3 mnist|sift1m|gist1m|personal|ties [-n N]\n");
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

  /* 2. μνήμη: όλα O(n/p). maxm = το μεγαλύτερο μερίδιο (buffers για ό,τι έρθει) */
  int64_t maxm = (n + p - 1) / p;
  double *nx    = malloc(sizeof(double) * m);             /* νόρμες των δικών μου */
  double *ny    = malloc(sizeof(double) * maxm);          /* νόρμες του curX */
  double *curX  = calloc(maxm * d, sizeof(double));       /* συντεταγμένες του block που ταξιδεύει */
  double *nextX = calloc(maxm * d, sizeof(double));
  double *G     = malloc(sizeof(double) * TILE * TILE);
  knn_entry *mine  = malloc(sizeof(knn_entry) * (m > 0 ? m : 1));   /* οι σελίδες μου */
  knn_entry *curL  = malloc(sizeof(knn_entry) * maxm);    /* οι σελίδες του block που ταξιδεύει */
  knn_entry *nextL = malloc(sizeof(knn_entry) * maxm);
  knn_entry *back  = malloc(sizeof(knn_entry) * (m > 0 ? m : 1));   /* οι σελίδες μου, όταν γυρίσουν */
  sq_norms(X, m, d, nx);
  entry_init(m, mine);
  /* το curL του βήματος 0 ΞΕΚΙΝΑ ΑΔΕΙΟ, όχι αντίγραφο του mine: θα μαζέψει
   * ΜΟΝΟ ό,τι βρουν οι άλλοι στις στήλες τους, ώστε στο τέλος mine και
   * curL να μην έχουν κοινούς γείτονες (αλλιώς η συγχώνευση θα έβγαζε
   * διπλούς) */
  entry_init(maxm, curL);
  memcpy(curX, X, sizeof(double) * m * d);
  MPI_Datatype T = entry_type();                          /* ο τύπος μιας σελίδας */

  /* 3. μισός γύρος: βήματα s = 0 .. S, με S = p/2 */
  int S = p / 2;
  int right = (rank + 1) % p, left = (rank - 1 + p) % p;
  enum { TAG_X = 0, TAG_L = 1, TAG_BACK = 2 };            /* διαφορετικό tag για κάθε είδος μηνύματος */
  double t_comp = 0, t_wait = 0;
  MPI_Barrier(MPI_COMM_WORLD);
  double t0 = MPI_Wtime();
  for (int s = 0; s <= S; s++) {
    int src = (rank - s + p) % p;                         /* από πού ξεκίνησε το block */
    int64_t cfirst, cm;
    share(n, src, p, &cfirst, &cm);

    /* (α) ΠΡΙΝ τον υπολογισμό: λήψεις nextX, nextL από τον αριστερό, και
     * αποστολή του curX (δεν αλλάζει όσο υπολογίζω) στον δεξιό */
    MPI_Request req[4];
    MPI_Status st[4];
    int nreq = 0;
    if (s < S) {
      MPI_Irecv(nextX, (int)(maxm * d), MPI_DOUBLE, left,  TAG_X, MPI_COMM_WORLD, &req[nreq++]);
      MPI_Irecv(nextL, (int)maxm,       T,          left,  TAG_L, MPI_COMM_WORLD, &req[nreq++]);
      MPI_Isend(curX,  (int)(cm * d),   MPI_DOUBLE, right, TAG_X, MPI_COMM_WORLD, &req[nreq++]);
    }

    /* (β) υπολογισμός: γραμμές -> mine, στήλες -> curL (τοπικοί δείκτες) */
    double tc = MPI_Wtime();
    sq_norms(curX, cm, d, ny);
    if (s == 0) {
      /* το δικό μου block με τον εαυτό του: μόνο γραμμές */
      knn_block_lists(X, nx, m, first, curX, ny, cm, cfirst, d, mine, NULL, G);
    } else if (2 * s < p) {
      knn_block_lists(X, nx, m, first, curX, ny, cm, cfirst, d, mine, curL, G);
    } else {
      /* s = p/2 με άρτιο p: μοιρασμένο στη μέση, όπως στο Part 2.
       * lo: τις πρώτες m/2 γραμμές μου x όλο το block της hi
       * hi: όλες τις γραμμές μου x τις τελευταίες cm - h του block της lo,
       *     και οι στήλες τους είναι οι σελίδες curL[h ..] */
      if (rank < src) {
        knn_block_lists(X, nx, m / 2, first, curX, ny, cm, cfirst, d, mine, curL, G);
      } else {
        int64_t h = cm / 2;
        knn_block_lists(X, nx, m, first, curX + h * d, ny + h, cm - h, cfirst + h, d,
                        mine, curL + h, G);
      }
    }
    t_comp += MPI_Wtime() - tc;

    /* (γ) ΜΕΤΑ τον υπολογισμό: το curL μόλις ενημερώθηκε, τώρα φεύγει */
    if (s < S)
      MPI_Isend(curL, (int)cm, T, right, TAG_L, MPI_COMM_WORLD, &req[nreq++]);

    /* (δ) αναμονή για τις 4 μεταφορές, (ε) swap X και L */
    double tw = MPI_Wtime();
    MPI_Waitall(nreq, req, st);
    t_wait += MPI_Wtime() - tw;
    if (nreq > 0) {
      double *tx = curX; curX = nextX; nextX = tx;
      knn_entry *tl = curL; curL = nextL; nextL = tl;
    }
  }
  MPI_Barrier(MPI_COMM_WORLD);                            /* όπως στο Part 2: καθαρός χρόνος δακτυλίου */
  double t_ring = MPI_Wtime() - t0;

  /* 4. επιστροφή: το curL ανήκει στο block της (rank - S), εκεί το στέλνω.
   * Οι δικές μου σελίδες βρίσκονται στη (rank + S), από εκεί τις παίρνω.
   * Sendrecv: όλοι στέλνουν και λαμβάνουν μαζί, χωρίς deadlock. */
  double tr = MPI_Wtime();
  int owner = (rank - S + p) % p, holder = (rank + S) % p;
  int64_t ofirst, om;
  share(n, owner, p, &ofirst, &om);
  MPI_Sendrecv(curL, (int)om, T, owner,  TAG_BACK,
               back, (int)m,  T, holder, TAG_BACK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  entries_merge(back, mine, m);                           /* γραμμές + στήλες = η τελική απάντηση */
  double t_return = MPI_Wtime() - tr;
  double t_total = MPI_Wtime() - t0;

  double mine_t[5] = { t_total, t_comp, t_wait, t_ring, t_return }, mx[5], mn[5], sum[5];
  MPI_Reduce(mine_t, mx,  5, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
  MPI_Reduce(mine_t, mn,  5, MPI_DOUBLE, MPI_MIN, 0, MPI_COMM_WORLD);
  MPI_Reduce(mine_t, sum, 5, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
  report_mem("before output", rank, p);   /* ο αλγόριθμος μόνος του: O(n/p) */

  /* 5. έξοδος: όπως στο Part 2, Gatherv των σελίδων στη 0 (μόνο εδώ O(n)) */
  int *counts = malloc(sizeof(int) * p), *displs = malloc(sizeof(int) * p);
  for (int r = 0; r < p; r++) {
    int64_t fr, mr;
    share(n, r, p, &fr, &mr);
    counts[r] = (int)mr;
    displs[r] = (int)fr;
  }
  knn_entry *Eall = NULL;
  if (rank == 0) Eall = malloc(sizeof(knn_entry) * n);
  MPI_Gatherv(mine, (int)m, T, Eall, counts, displs, T, 0, MPI_COMM_WORLD);
  if (rank == 0) {
    double *D = malloc(sizeof(double) * n * KNN_K);
    int64_t *I = malloc(sizeof(int64_t) * n * KNN_K);
    double checksum = 0;
    int64_t idxsum = 0;
    for (int64_t g = 0; g < n; g++)
      for (int t = 0; t < KNN_K; t++) {
        D[g * KNN_K + t] = sqrt(Eall[g].d[t]);
        I[g * KNN_K + t] = Eall[g].i[t];
        checksum += D[g * KNN_K + t];
        idxsum += I[g * KNN_K + t] * (t + 1);
      }
    const char *dir = getenv("SCRATCH");
    char out[512];
    if (n_arg > 0) snprintf(out, sizeof out, "%s/knn-%s-%lld-part3.mat", dir ? dir : ".", data, (long long)n);
    else           snprintf(out, sizeof out, "%s/knn-%s-part3.mat", dir ? dir : ".", data);
    if (write_knn(out, n, KNN_K, I, D)) fprintf(stderr, "could not write %s\n", out);
    printf("%s: n = %lld, d = %lld, p = %d, checksum %.10e, idx %lld\n", data,
           (long long)n, (long long)d, p, checksum, (long long)idxsum);
    printf("point 0: neighbors %lld %lld %lld ..., distances %.6f %.6f %.6f ...\n",
           (long long)I[0], (long long)I[1], (long long)I[2], D[0], D[1], D[2]);
    printf("wrote %s\n", out);
    free(D); free(I); free(Eall);

    /* 6. χρόνοι και CSV: ίδιες στήλες με το Part 2, η τελευταία είναι η επιστροφή
     * job,step,data,part,p,thread,total,mode,wait,comp,tile,comp_min,comp_avg,wait_min,wait_avg,ring,reduce */
    const char *job = getenv("SLURM_JOB_ID"), *step = getenv("SLURM_STEP_ID");
    printf("# part 3, tile %d, thread %d, %d steps, pages per process %.1f MB (own + 2 travelling + back)\n",
           TILE, thread, S + 1, sizeof(knn_entry) * (double)(2 * maxm + 2 * m) / 1e6);
    printf("#                             min       avg       max  (seconds, over %d processes)\n", p);
    printf("#   total                 %9.3f %9.3f %9.3f\n", mn[0], sum[0] / p, mx[0]);
    printf("#   ring (until barrier)  %9.3f %9.3f %9.3f\n", mn[3], sum[3] / p, mx[3]);
    printf("#     compute             %9.3f %9.3f %9.3f\n", mn[1], sum[1] / p, mx[1]);
    printf("#     waiting (Waitall)   %9.3f %9.3f %9.3f\n", mn[2], sum[2] / p, mx[2]);
    printf("#   return + merge        %9.3f %9.3f %9.3f\n", mn[4], sum[4] / p, mx[4]);
    printf("%s,%s,%s,3,%d,%d,%.3f,normal,%.3f,%.3f,%d,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f\n",
           job ? job : "-", step ? step : "-", data, p, thread, mx[0],
           mx[2], mx[1], TILE, mn[1], sum[1] / p, mn[2], sum[2] / p, mx[3], mx[4]);
  }

  MPI_Type_free(&T);
  free(counts); free(displs);
  free(X); free(nx); free(ny); free(curX); free(nextX); free(G);
  free(mine); free(curL); free(nextL); free(back);
  report_mem("at end", rank, p);          /* + η έξοδος (μετρά στη 0) */
  MPI_Finalize();
  return 0;
}
