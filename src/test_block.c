/* test_block.c -- check knn_block against a plain triple loop.
 * n random points in d dimensions. The fast way sees Y in two pieces
 * (as in the ring: one block, then another), the slow way all at once.
 *   ./test_block [n] [d]
 */
#include "knnblock.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#define K 10

int main(int argc, char **argv) {
  int64_t n = argc > 1 ? atoll(argv[1]) : 3000;
  int64_t d = argc > 2 ? atoll(argv[2]) : 20;
  srand(1);
  double *X = malloc(sizeof(double) * n * d);
  for (int64_t t = 0; t < n * d; t++) X[t] = (double)rand() / RAND_MAX;

  /* fast: the n points against Y = first half, then Y = second half */
  double *nrm = malloc(sizeof(double) * n);
  double *G = malloc(sizeof(double) * TILE * TILE);
  double *fd = malloc(sizeof(double) * n * K);
  int64_t *fi = malloc(sizeof(int64_t) * n * K);
  sq_norms(X, n, d, nrm);
  knn_init(n, K, fd, fi);
  int64_t h = n / 2;
  knn_block(X, nrm, n, 0, X, nrm, h, 0, d, K, fd, fi, G);
  knn_block(X, nrm, n, 0, X + h * d, nrm + h, n - h, h, d, K, fd, fi, G);

  /* slow: every pair, distance by its definition */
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
      /* the same insertion as in knnblock.c, written out again */
      double *bd = sd + i * K; int64_t *bi = si + i * K;
      if (s >= bd[K - 1]) continue;
      int t = K - 1;
      while (t > 0 && bd[t - 1] > s) { bd[t] = bd[t - 1]; bi[t] = bi[t - 1]; t--; }
      bd[t] = s; bi[t] = j;
    }

  /* compare */
  double maxerr = 0;
  int64_t idx_diff = 0;
  for (int64_t t = 0; t < n * K; t++) {
    double e = fabs(sqrt(fd[t]) - sqrt(sd[t]));
    if (e > maxerr) maxerr = e;
    if (fi[t] != si[t]) idx_diff++;
  }
  printf("n = %lld, d = %lld, k = %d\n", (long long)n, (long long)d, K);
  printf("point 0: neighbors %lld %lld %lld ..., distances %.4f %.4f %.4f ...\n",
         (long long)fi[0], (long long)fi[1], (long long)fi[2],
         sqrt(fd[0]), sqrt(fd[1]), sqrt(fd[2]));
  printf("largest difference in distance: %.2e\n", maxerr);
  printf("different indices: %lld of %lld\n", (long long)idx_diff, (long long)(n * K));
  printf(maxerr < 1e-9 ? "OK\n" : "WRONG\n");
  return maxerr < 1e-9 ? 0 : 1;
}
