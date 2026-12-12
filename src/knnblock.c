/* knnblock.c -- see knnblock.h */
#include "knnblock.h"
#include <cblas.h>
#include <math.h>

void knn_init(int64_t m, int k, double *best_d, int64_t *best_i) {
  for (int64_t t = 0; t < m * k; t++) { best_d[t] = INFINITY; best_i[t] = -1; }
}

void sq_norms(const double *X, int64_t m, int64_t d, double *nrm) {
  for (int64_t i = 0; i < m; i++) {
    const double *x = X + i * d;          /* point i */
    double s = 0;
    for (int64_t t = 0; t < d; t++) s += x[t] * x[t];
    nrm[i] = s;
  }
}

/* put (dist, j) in the sorted list bd/bi of length k, if it is better than
 * the worst one there. Insertion sort: shift the worse ones one place right. */
static inline void insert(double *bd, int64_t *bi, int k, double dist, int64_t j) {
  if (dist >= bd[k - 1]) return;          /* not better than the k-th: ignore */
  int t = k - 1;
  while (t > 0 && bd[t - 1] > dist) {     /* shift right the ones worse than dist */
    bd[t] = bd[t - 1];
    bi[t] = bi[t - 1];
    t--;
  }
  bd[t] = dist;
  bi[t] = j;
}

void knn_block(const double *X, const double *nx, int64_t m, int64_t x_first,
               const double *Y, const double *ny, int64_t c, int64_t y_first,
               int64_t d, int k, double *best_d, int64_t *best_i, double *G) {
  for (int64_t i0 = 0; i0 < m; i0 += TILE) {          /* tile of X: rows i0 .. i0+mi-1 */
    int64_t mi = (m - i0 < TILE) ? m - i0 : TILE;
    for (int64_t j0 = 0; j0 < c; j0 += TILE) {        /* tile of Y: cols j0 .. j0+cj-1 */
      int64_t cj = (c - j0 < TILE) ? c - j0 : TILE;

      /* G = -2 * Y_tile^T * X_tile, a cj x mi column-major matrix:
       *   G[jj + ii*cj] = -2 * (y_{j0+jj} . x_{i0+ii})
       * so the row of point ii is G + ii*cj, contiguous in memory. */
      cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                  (int)cj, (int)mi, (int)d,
                  -2.0, Y + j0 * d, (int)d,
                        X + i0 * d, (int)d,
                   0.0, G, (int)cj);

      for (int64_t ii = 0; ii < mi; ii++) {
        int64_t i = i0 + ii;                          /* local index in X */
        int64_t gi = x_first + i;                     /* global index */
        double *bd = best_d + i * k;
        int64_t *bi = best_i + i * k;
        const double *g = G + ii * cj;
        for (int64_t jj = 0; jj < cj; jj++) {
          int64_t gj = y_first + j0 + jj;
          if (gj == gi) continue;                     /* not its own neighbor */
          double dist = nx[i] + ny[j0 + jj] + g[jj];  /* ||x||^2 + ||y||^2 - 2 x.y */
          if (dist < 0) dist = 0;                     /* rounding error */
          insert(bd, bi, k, dist, gj);
        }
      }
    }
  }
}
