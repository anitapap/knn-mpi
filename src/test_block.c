/* test_block.c -- έλεγχος της knn_block απέναντι σε τριπλό loop.
 *
 *   ./test_block [n] [d]
 *
 * Φτιάχνει n τυχαία σημεία σε d διαστάσεις, βρίσκει τους K γείτονες:
 *   (f) γρήγορα: με την knn_block (BLAS + tiles), σε blocks
 *   (s) αργά:    όλες οι αποστάσεις με τριπλό loop (η αναφορά)
 * και συγκρίνει τις αποστάσεις.
 */
#include "knnblock.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define K 10

int main(int argc, char **argv) {
  int64_t n = argc > 1 ? atoll(argv[1]) : 3000;
  int64_t d = argc > 2 ? atoll(argv[2]) : 20;

  /* τυχαία σημεία στο [0,1]^d. srand(1): κάθε εκτέλεση βγάζει τα ίδια */
  srand(1);
  double *X = malloc(sizeof(double) * n * d);
  for (int64_t t = 0; t < n * d; t++) X[t] = (double)rand() / RAND_MAX;

  double *nrm = malloc(sizeof(double) * n);
  double *G = malloc(sizeof(double) * TILE * TILE);   /* ο buffer του tile */
  double *fd = malloc(sizeof(double) * n * K);        /* f: fast, knn_block */
  int64_t *fi = malloc(sizeof(int64_t) * n * K);
  sq_norms(X, n, d, nrm);
  knn_init(n, K, fd, fi);

  /* Queries ΚΑΙ υποψήφιοι σε δύο blocks, όπως στο MPI: σημεία 0..h-1
   * (first = 0) και h..n-1 (first = h, τα X και nrm μετατοπισμένα κατά h).
   * Με queries που δεν ξεκινούν από το 0 ελέγχεται και το x_first. */
  int64_t h = n / 2;
  for (int q = 0; q < 2; q++) {
    int64_t xf = q ? h : 0, xm = q ? n - h : h;   /* block queries: xf .. xf+xm-1 */
    /* η λίστα του block ξεκινά στο fd + xf*K: η knn_block μετρά τοπικά */
    knn_block(X + xf * d, nrm + xf, xm, xf, X, nrm, h, 0,
              d, K, fd + xf * K, fi + xf * K, G);
    knn_block(X + xf * d, nrm + xf, xm, xf, X + h * d, nrm + h, n - h, h,
              d, K, fd + xf * K, fi + xf * K, G);
  }

  /* η αναφορά (s: slow): η απόσταση με τον ορισμό, χωρίς τον τύπο με τις
   * νόρμες, και η ίδια εισαγωγή σε ταξινομημένη λίστα. */
  double *sd = malloc(sizeof(double) * n * K);
  int64_t *si = malloc(sizeof(int64_t) * n * K);
  knn_init(n, K, sd, si);
  for (int64_t i = 0; i < n; i++)
    for (int64_t j = 0; j < n; j++) {
      if (i == j) continue;
      double s = 0;
      for (int64_t t = 0; t < d; t++) {
        double diff = X[i * d + t] - X[j * d + t];
        s += diff * diff;
      }
      double *bd = sd + i * K; int64_t *bi = si + i * K;
      if (s >= bd[K - 1]) continue;
      int t = K - 1;
      while (t > 0 && bd[t - 1] > s) { bd[t] = bd[t - 1]; bi[t] = bi[t - 1]; t--; }
      bd[t] = s; bi[t] = j;
    }

  /* Σύγκριση. Μετράει ΜΟΝΟ η απόσταση: σε ισοπαλία τα ids μπορεί να
   * διαφέρουν νόμιμα, οπότε τα διαφορετικά ids μόνο τα τυπώνουμε.
   * TODO (βελτίωση 2): έλεγξε και τις ιδιότητες κάθε λίστας (id στο
   * [0, n), όχι ο εαυτός, όχι διπλό, αύξουσα), γιατί η αναφορά
   * χρησιμοποιεί την ίδια λογική εισαγωγής με την knn_block.
   * Συγκρίνουμε ΤΕΤΡΑΓΩΝΑ με σχετικό σφάλμα: η ρίζα κοντά στο 0 μεγεθύνει
   * τα σφάλματα στρογγυλοποίησης (ίδια σημεία: 1e-15 -> 3e-8). */
  double maxerr = 0;
  int64_t idx_diff = 0;
  for (int64_t t = 0; t < n * K; t++) {
    double e = fabs(fd[t] - sd[t]) / (1.0 + sd[t]);
    if (e > maxerr) maxerr = e;
    if (fi[t] != si[t]) idx_diff++;
  }
  printf("n = %lld, d = %lld, k = %d\n", (long long)n, (long long)d, K);
  printf("point 0: neighbors %lld %lld %lld ..., distances %.4f %.4f %.4f ...\n",
         (long long)fi[0], (long long)fi[1], (long long)fi[2],
         sqrt(fd[0]), sqrt(fd[1]), sqrt(fd[2]));
  printf("largest relative difference in squared distance: %.2e\n", maxerr);
  printf("different indices: %lld of %lld\n", (long long)idx_diff, (long long)(n * K));
  printf(maxerr < 1e-9 ? "OK\n" : "WRONG\n");
  return maxerr < 1e-9 ? 0 : 1;   /* exit code: 0 = πέρασε (χρήσιμο σε scripts) */
}
