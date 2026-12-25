/* knnsym.h -- Part 2: κάθε απόσταση μία φορά, και η συγχώνευση των απαντήσεων.
 *
 * Κάθε διεργασία κρατά ένα "τετράδιο" με μία σελίδα (knn_entry) για ΚΑΘΕ
 * ένα από τα n σημεία, με index το global id. Η knn_block_sym γράφει εκεί
 * ό,τι μαθαίνει και για τα δικά της σημεία (γραμμές) και για τα ξένα
 * (στήλες). Στο τέλος, το MPI_Reduce_scatter με τον δικό μας τύπο και τον
 * δικό μας τελεστή συγχωνεύει τις σελίδες όλων των διεργασιών.
 */
#ifndef HW2_KNNSYM_H
#define HW2_KNNSYM_H
#include <stdint.h>
#include <mpi.h>

/* KNN_K και όχι K: το cblas.h έχει παραμέτρους με όνομα K, που ένα
 * #define K θα τις χαλούσε (το είδαμε: error μέσα στο cblas.h) */
#define KNN_K 10

/* Η σελίδα ενός σημείου: οι KNN_K καλύτεροι, ταξινομημένοι κατά αύξουσα
 * απόσταση. d: ΤΕΤΡΑΓΩΝΑ αποστάσεων (+INFINITY = κενό), i: global ids (-1).
 * 10 doubles + 10 int64 = 160 bytes, χωρίς κενά ανάμεσα. */
typedef struct {
  double  d[KNN_K];
  int64_t i[KNN_K];
} knn_entry;

/* n άδειες σελίδες */
void entry_init(int64_t n, knn_entry *E);

/* Όλες οι αποστάσεις ανάμεσα στα m σημεία του X (ids x_first..) και στα c
 * του Y (ids y_first..), με BLAS και tiles, όπως η knn_block.
 * Ενημερώνει τη σελίδα E[gi] κάθε σημείου του X (γραμμές) και, αν both,
 * και τη σελίδα E[gj] κάθε σημείου του Y (στήλες), από την ΙΔΙΑ απόσταση.
 * Το E έχει σελίδες για όλα τα n σημεία: index = global id.
 * both = 0 για το block με τον εαυτό του (αλλιώς κάθε ζεύγος δύο φορές). */
void knn_block_sym(const double *X, const double *nx, int64_t m, int64_t x_first,
                   const double *Y, const double *ny, int64_t c, int64_t y_first,
                   int64_t d, knn_entry *E, int both, double *G);

/* Ο ίδιος υπολογισμός με λίστες σε ΤΟΠΙΚΟΥΣ δείκτες (Part 3): rowL[i] η
 * σελίδα του σημείου i του X, colL[j] του σημείου j του Y, ή colL = NULL
 * για μόνο γραμμές. Η knn_block_sym είναι αυτή, με rowL = E + x_first. */
void knn_block_lists(const double *X, const double *nx, int64_t m, int64_t x_first,
                     const double *Y, const double *ny, int64_t c, int64_t y_first,
                     int64_t d, knn_entry *rowL, knn_entry *colL, double *G);

/* io[e] = οι KNN_K καλύτεροι από in[e] και io[e], για e = 0 .. count-1
 * (η ίδια συγχώνευση που κάνει ο τελεστής του MPI) */
void entries_merge(const knn_entry *in, knn_entry *io, int64_t count);

/* ο τύπος MPI μιας σελίδας: KNN_K MPI_DOUBLE και μετά KNN_K MPI_INT64_T */
MPI_Datatype entry_type(void);

/* ο τελεστής MPI: συγχωνεύει δύο σελίδες στους KNN_K καλύτερους */
MPI_Op merge_op(void);

#endif
