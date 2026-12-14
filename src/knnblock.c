/* knnblock.c -- βλ. knnblock.h */
#include "knnblock.h"
#include <cblas.h>
#include <math.h>

/* m λίστες των k = m*k θέσεις συνολικά, άρα αρκεί ένα loop */
void knn_init(int64_t m, int k, double *best_d, int64_t *best_i) {
  for (int64_t t = 0; t < m * k; t++) { best_d[t] = INFINITY; best_i[t] = -1; }
}

/* ||x||^2 = x_1^2 + ... + x_d^2. Μία φορά ανά σημείο: O(m*d),
 * αμελητέο μπροστά στις m*c αποστάσεις της knn_block. */
void sq_norms(const double *X, int64_t m, int64_t d, double *nrm) {
  for (int64_t i = 0; i < m; i++) {
    const double *x = X + i * d;          /* η στήλη του σημείου i */
    double s = 0;
    for (int64_t t = 0; t < d; t++) s += x[t] * x[t];
    nrm[i] = s;
  }
}

/* Βάζει το (dist, j) σε μια ταξινομημένη λίστα k θέσεων (bd, bi).
 * - Αν dist >= bd[k-1] (το κατώφλι: ο χειρότερος από τους k καλούς), δεν
 *   μπαίνει. Αυτό συμβαίνει για τους περισσότερους υποψήφιους, οπότε
 *   συνήθως η συνάρτηση τελειώνει εδώ, με μία σύγκριση. Το `inline` αφήνει
 *   τον compiler να την ενσωματώσει στο loop, χωρίς κόστος κλήσης.
 * - Αλλιώς, ξεκινάμε από το τέλος και μετακινούμε μία θέση δεξιά όσα
 *   είναι μεγαλύτερα από το dist (ο τελευταίος πέφτει έξω), όπως στο
 *   insertion sort. Ό,τι κάνουμε στο bd το κάνουμε και στο bi.
 * - Ισοπαλίες: κατά (απόσταση, id), βλ. παρακάτω. */
static inline void insert(double *bd, int64_t *bi, int k, double dist, int64_t j) {
  /* Η σειρά είναι κατά (απόσταση, id): σε ΑΚΡΙΒΗ ισοπαλία μπαίνει μπροστά
   * το μικρότερο id. Έτσι το αποτέλεσμα δεν εξαρτάται από τη σειρά με την
   * οποία βρέθηκαν οι γείτονες (ούτε από το p, ούτε από το Part). */
  if (dist > bd[k - 1] || (dist == bd[k - 1] && j >= bi[k - 1])) return;
  int t = k - 1;
  while (t > 0 && (bd[t - 1] > dist || (bd[t - 1] == dist && bi[t - 1] > j))) {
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
  /* Tiling: ο πλήρης πίνακας m x c αποστάσεων δεν χωράει στη μνήμη (στο
   * sift1m με p = 64: 15625^2 * 8 bytes ~ 1.95 GB). Τον υπολογίζουμε ανά
   * κομμάτια TILE x TILE, πάντα στον ίδιο buffer G (8 MB).
   * Το τελευταίο tile σε κάθε κατεύθυνση μπορεί να είναι μικρότερο
   * (mi < TILE ή cj < TILE): γι' αυτό τα min παρακάτω. */
  for (int64_t i0 = 0; i0 < m; i0 += TILE) {            /* tile queries: i0 .. i0+mi-1 */
    int64_t mi = (m - i0 < TILE) ? m - i0 : TILE;
    for (int64_t j0 = 0; j0 < c; j0 += TILE) {          /* tile υποψηφίων: j0 .. j0+cj-1 */
      int64_t cj = (c - j0 < TILE) ? c - j0 : TILE;

      /* G = -2 * Yt^T * Xt   (cj x d) * (d x mi) = cj x mi, column-major,
       * δηλαδή G[jj + ii*cj] = -2 * (y_jj . x_ii).
       *  - ColMajor: κάθε σημείο (στήλη) είναι συνεχόμενο στη μνήμη
       *  - Trans στο Y: το Yt είναι d x cj, το θέλουμε cj x d
       *  - lda = ldb = d: πόσα doubles απέχουν δύο διαδοχικές στήλες
       *  - alpha = -2: ο συντελεστής του τύπου μπαίνει "δωρεάν"
       *  - beta = 0: ό,τι είχε πριν το G αγνοείται
       *  - ldc = cj: η στήλη ii του G έχει cj στοιχεία
       * Γιατί Y^T X και όχι X^T Y: έτσι η στήλη ii του G (όλοι οι υποψήφιοι
       * για το query ii) είναι συνεχόμενη και το loop παρακάτω τη διαβάζει
       * σειριακά. */
      cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                  (int)cj, (int)mi, (int)d,
                  -2.0, Y + j0 * d, (int)d,
                        X + i0 * d, (int)d,
                   0.0, G, (int)cj);

      for (int64_t ii = 0; ii < mi; ii++) {
        int64_t i = i0 + ii;                 /* query: τοπικός δείκτης στο X */
        int64_t gi = x_first + i;            /* query: global id             */
        double *bd = best_d + i * k;         /* η λίστα του query i          */
        int64_t *bi = best_i + i * k;
        const double *g = G + ii * cj;       /* στήλη ii του G               */
        for (int64_t jj = 0; jj < cj; jj++) {
          int64_t gj = y_first + j0 + jj;    /* υποψήφιος: global id         */
          /* όχι ο εαυτός μου. Συγκρίνουμε GLOBAL ids, γιατί τα X και Y
           * μπορεί να είναι το ίδιο block ή διαφορετικά. */
          if (gj == gi) continue;
          /* ||x - y||^2 = ||x||^2 + ||y||^2 - 2 y.x  (το -2 είναι ήδη στο G) */
          double dist = nx[i] + ny[j0 + jj] + g[jj];
          /* για σχεδόν ίσα σημεία ο τύπος αφαιρεί σχεδόν ίσους αριθμούς και
           * μπορεί να δώσει π.χ. -1e-15: η απόσταση δεν είναι ποτέ αρνητική */
          if (dist < 0) dist = 0;
          /* τετράγωνο απόστασης: η ρίζα δεν αλλάζει τη σειρά, την παίρνουμε
           * μόνο στην έξοδο */
          insert(bd, bi, k, dist, gj);
        }
      }
    }
  }
}
