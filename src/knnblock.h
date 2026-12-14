/* knnblock.h -- οι k πλησιέστεροι γείτονες ανάμεσα σε δύο blocks σημείων.
 *
 * Είναι το κομμάτι που χρησιμοποιούν και τα 3 parts της εργασίας: μια
 * διεργασία έχει τα δικά της σημεία (τα queries, X) και παίρνει ένα block
 * άλλων σημείων (τους υποψήφιους, Y). Η knn_block υπολογίζει όλες τις
 * αποστάσεις ανάμεσά τους και κρατά για κάθε query τους k καλύτερους.
 *
 * Διάταξη στη μνήμη (ίδια με το starter/knnio.h):
 *   - το σημείο i είναι X[i*d .. i*d+d-1]: πίνακας d x m, column-major,
 *     δηλαδή κάθε σημείο είναι μία συνεχόμενη στήλη
 *   - το global id του σημείου i ενός block είναι first + i (0-based)
 *   - οι k καλύτεροι του query i: best_d[i*k .. i*k+k-1] (ΤΕΤΡΑΓΩΝΑ
 *     αποστάσεων, αύξουσα σειρά) και best_i[i*k .. i*k+k-1] (global ids)
 */
#ifndef HW2_KNNBLOCK_H
#define HW2_KNNBLOCK_H
#include <stdint.h>

/* πλευρά του tile: υπολογίζουμε το πολύ TILE x TILE αποστάσεις τη φορά.
 * Ο buffer G που δίνει ο caller πρέπει να έχει TILE*TILE doubles
 * (256: 512 KB, χωράει στην L2 ενός πυρήνα· 1024: 8 MB). Αλλάζει από τη
 * μεταγλώττιση: -DTILE=1024. Το #ifndef κρατά το 256 μόνο αν δεν δόθηκε
 * άλλη τιμή. Default 256: στις μετρήσεις του Part 1 ήταν ταχύτερο παντού,
 * και με 128 διεργασίες σε έναν κόμβο 3-6 φορές ταχύτερο από το 1024. */
#ifndef TILE
#define TILE 256
#endif

/* άδειες λίστες για m σημεία: αποστάσεις +INFINITY, ids -1, ώστε οι
 * πρώτοι k υποψήφιοι να μπαίνουν σίγουρα */
void knn_init(int64_t m, int k, double *best_d, int64_t *best_i);

/* nrm[i] = ||x_i||^2 για τα m σημεία του X (d x m) */
void sq_norms(const double *X, int64_t m, int64_t d, double *nrm);

/* Σύγκρινε κάθε query του X (m σημεία, ids x_first..) με κάθε υποψήφιο
 * του Y (c σημεία, ids y_first..) και ενημέρωσε τις λίστες των queries.
 * nx, ny: οι νόρμες από τη sq_norms. G: buffer TILE*TILE doubles.
 * Ένα σημείο δεν γίνεται ποτέ γείτονας του εαυτού του (ίδιο global id). */
void knn_block(const double *X, const double *nx, int64_t m, int64_t x_first,
               const double *Y, const double *ny, int64_t c, int64_t y_first,
               int64_t d, int k, double *best_d, int64_t *best_i, double *G);

#endif
