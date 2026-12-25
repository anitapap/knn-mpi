/* knnsym.c -- βλ. knnsym.h */
#include "knnsym.h"
#include "knnblock.h"      /* TILE */
#include <cblas.h>
#include <math.h>
#include <stddef.h>        /* offsetof */

void entry_init(int64_t n, knn_entry *E) {
  for (int64_t g = 0; g < n; g++)
    for (int t = 0; t < KNN_K; t++) { E[g].d[t] = INFINITY; E[g].i[t] = -1; }
}

/* Η διάταξη των γειτόνων: κατά (απόσταση, id). Σε ΑΚΡΙΒΗ ισοπαλία
 * μπροστά το μικρότερο id. Ίδια στην insert, στη merge και στο Part 1:
 * έτσι τα idx δεν εξαρτώνται από τη σειρά που βρέθηκαν οι γείτονες, ούτε
 * από τη σειρά που το MPI συγχωνεύει τις σελίδες. */
static inline int before(double d1, int64_t i1, double d2, int64_t i2) {
  return d1 < d2 || (d1 == d2 && i1 < i2);
}

/* το (dist, j) σε ταξινομημένη λίστα KNN_K, αν χωράει */
static inline void insert(double *bd, int64_t *bi, double dist, int64_t j) {
  if (!before(dist, j, bd[KNN_K - 1], bi[KNN_K - 1])) return;
  int t = KNN_K - 1;
  while (t > 0 && before(dist, j, bd[t - 1], bi[t - 1])) {
    bd[t] = bd[t - 1];
    bi[t] = bi[t - 1];
    t--;
  }
  bd[t] = dist;
  bi[t] = j;
}

/* Ο υπολογισμός για Part 2 ΚΑΙ Part 3: όλες οι αποστάσεις X (m σημεία, ids
 * x_first..) με Y (c σημεία, ids y_first..). Οι λίστες δίνονται με ΤΟΠΙΚΟ
 * δείκτη: rowL[i] είναι η σελίδα του σημείου i του X, colL[j] του σημείου j
 * του Y. colL = NULL: μόνο γραμμές (το block με τον εαυτό του).
 * Τα global ids χρειάζονται μόνο για το ποιος είναι ο γείτονας, και για να
 * μη γίνει ένα σημείο γείτονας του εαυτού του. */
void knn_block_lists(const double *X, const double *nx, int64_t m, int64_t x_first,
                     const double *Y, const double *ny, int64_t c, int64_t y_first,
                     int64_t d, knn_entry *rowL, knn_entry *colL, double *G) {
  for (int64_t i0 = 0; i0 < m; i0 += TILE) {
    int64_t mi = (m - i0 < TILE) ? m - i0 : TILE;
    for (int64_t j0 = 0; j0 < c; j0 += TILE) {
      int64_t cj = (c - j0 < TILE) ? c - j0 : TILE;

      /* G = -2 Yt^T Xt, cj x mi: ακριβώς όπως στην knn_block */
      cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                  (int)cj, (int)mi, (int)d,
                  -2.0, Y + j0 * d, (int)d,
                        X + i0 * d, (int)d,
                   0.0, G, (int)cj);

      for (int64_t ii = 0; ii < mi; ii++) {
        int64_t i = i0 + ii;                    /* τοπικός δείκτης στο X */
        int64_t gi = x_first + i;               /* global id */
        knn_entry *ei = &rowL[i];               /* η σελίδα του */
        const double *g = G + ii * cj;
        for (int64_t jj = 0; jj < cj; jj++) {
          int64_t j = j0 + jj;                  /* τοπικός δείκτης στο Y */
          int64_t gj = y_first + j;             /* global id */
          double dist = nx[i] + ny[j] + g[jj];
          if (dist < 0) dist = 0;

          /* γραμμή: το y_j είναι υποψήφιος γείτονας του x_i */
          if (dist <= ei->d[KNN_K - 1] && gj != gi)      /* <=: ισοπαλία, αποφασίζει το id */
            insert(ei->d, ei->i, dist, gj);

          /* στήλη: ΚΑΙ το x_i είναι υποψήφιος γείτονας του y_j (συμμετρία) */
          if (colL) {
            knn_entry *ej = &colL[j];
            if (dist <= ej->d[KNN_K - 1] && gj != gi)
              insert(ej->d, ej->i, dist, gi);
          }
        }
      }
    }
  }
}

/* Part 2: οι σελίδες είναι σε ένα τετράδιο για ΟΛΑ τα n, με δείκτη το global
 * id. Η σελίδα του σημείου i του X είναι η E[x_first + i]: αρκεί να δώσουμε
 * στην knn_block_lists τα E + x_first και E + y_first. */
void knn_block_sym(const double *X, const double *nx, int64_t m, int64_t x_first,
                   const double *Y, const double *ny, int64_t c, int64_t y_first,
                   int64_t d, knn_entry *E, int both, double *G) {
  knn_block_lists(X, nx, m, x_first, Y, ny, c, y_first, d,
                  E + x_first, both ? E + y_first : NULL, G);
}

/* Ο τύπος MPI μιας σελίδας. Το MPI πρέπει να ξέρει τι είναι μέσα σε μία
 * knn_entry: ένα μπλοκ KNN_K double στη θέση offsetof(d), ένα μπλοκ KNN_K int64
 * στη θέση offsetof(i). Το create_resized ορίζει ότι η επόμενη σελίδα
 * αρχίζει sizeof(knn_entry) bytes μετά: αν ο compiler έβαζε κενό στο τέλος
 * της struct, το MPI δεν θα το ήξερε αλλιώς. */
MPI_Datatype entry_type(void) {
  int          len[2]  = { KNN_K, KNN_K };
  MPI_Aint     disp[2] = { offsetof(knn_entry, d), offsetof(knn_entry, i) };
  MPI_Datatype type[2] = { MPI_DOUBLE, MPI_INT64_T };
  MPI_Datatype t, T;
  MPI_Type_create_struct(2, len, disp, type, &t);
  MPI_Type_create_resized(t, 0, sizeof(knn_entry), &T);
  MPI_Type_free(&t);
  MPI_Type_commit(&T);
  return T;
}

/* Η συγχώνευση (για τον τελεστή του MPI στο Part 2, και για την επιστροφή
 * στο Part 3): δύο πίνακες από count σελίδες, in και
 * io, και το αποτέλεσμα στο io: io[e] = in[e] (+) io[e].
 * Για κάθε σελίδα: συγχώνευση δύο ταξινομημένων λιστών (όπως στο merge
 * sort), αλλά σταματάμε στα πρώτα KNN_K. Ο ίδιος γείτονας δεν εμφανίζεται
 * και στις δύο λίστες: κάθε ζεύγος υπολογίστηκε από ΜΙΑ διεργασία. */
void entries_merge(const knn_entry *in, knn_entry *io, int64_t count) {
  for (int64_t e = 0; e < count; e++) {
    knn_entry r;
    int a = 0, b = 0;                         /* a: θέση στο in, b: στο io */
    for (int t = 0; t < KNN_K; t++) {         /* a + b = t < KNN_K: ποτέ εκτός ορίων */
      if (before(in[e].d[a], in[e].i[a], io[e].d[b], io[e].i[b])) { r.d[t] = in[e].d[a]; r.i[t] = in[e].i[a]; a++; }
      else                                                          { r.d[t] = io[e].d[b]; r.i[t] = io[e].i[b]; b++; }
    }
    io[e] = r;
  }
}

/* Η μορφή που θέλει το MPI για έναν δικό μας τελεστή: void*, και το πλήθος
 * σε int*. Απλώς καλεί την entries_merge. */
static void merge(void *in_, void *inout_, int *len, MPI_Datatype *dt) {
  (void)dt;
  entries_merge((const knn_entry *)in_, (knn_entry *)inout_, *len);
}

/* commute = 1: η συγχώνευση είναι αντιμεταθετική (και προσεταιριστική),
 * οπότε το MPI μπορεί να συνδυάζει τις σελίδες με όποια σειρά τον βολεύει */
MPI_Op merge_op(void) {
  MPI_Op op;
  MPI_Op_create(merge, 1, &op);
  return op;
}
