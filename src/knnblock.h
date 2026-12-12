/* knnblock.h -- the kernel shared by Parts 1, 2 and 3:
 * distances between a block X of "my" points and a block Y of candidate
 * points, and the update of the k best neighbors of every point of X.
 *
 * Points are stored as in knnio.h: point i is x[i*d .. i*d+d-1].
 * The k best of point i are kept sorted, smallest first:
 *   best_d[i*k .. i*k+k-1]  squared distances
 *   best_i[i*k .. i*k+k-1]  global indices (0-based), -1 while empty
 */
#ifndef HW2_KNNBLOCK_H
#define HW2_KNNBLOCK_H
#include <stdint.h>

/* side of the square tiles of the distance matrix: TILE x TILE doubles */
#define TILE 1024

/* fill the k-best lists of m points with "empty" (infinite distance, index -1) */
void knn_init(int64_t m, int k, double *best_d, int64_t *best_i);

/* squared norms ||x_i||^2 of the m points of X, into nrm[0..m-1] */
void sq_norms(const double *X, int64_t m, int64_t d, double *nrm);

/* update the k best of the m points of X (global indices x_first ..) with
 * the c points of Y (global indices y_first ..). nx, ny: their squared
 * norms. G: a work buffer of TILE*TILE doubles. A point is never its own
 * neighbor. */
void knn_block(const double *X, const double *nx, int64_t m, int64_t x_first,
               const double *Y, const double *ny, int64_t c, int64_t y_first,
               int64_t d, int k, double *best_d, int64_t *best_i, double *G);

#endif
