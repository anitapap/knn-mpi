# Στο Aristotle πρώτα:  source /mnt/apps/share/pds-data/sw/env.sh
#   make            (χτίζει knn και test_block)
#   sbatch test.sh  (τεστ του knn_block)    sbatch test_knn.sh  (τεστ του δακτυλίου)
# CC = mpicc: ο compiler του MPI (gcc + τα headers/βιβλιοθήκες του MPI).
CC = mpicc
CFLAGS = -O3 -Wall
# matio + hdf5: τα .mat αρχεία. openblas: cblas_dgemm. m: sqrt, fabs, INFINITY
LIBS = -lmatio -lhdf5 -lopenblas -lm

# ο πρώτος στόχος είναι αυτός που χτίζει το σκέτο `make`
all: knn knn2 knn3 knn128 knn512 knn1024 test_block

# στόχος: εξαρτήσεις. Αν αλλάξει κάποια, ξαναχτίζεται.
# $@ = το όνομα του στόχου. Οι γραμμές εντολών ξεκινούν με TAB.
SRC = knn.c knnblock.c knnblock.h knnio.c knnio.h

# το κανονικό πρόγραμμα: tile 256 (το default του knnblock.h)
knn: $(SRC)
	$(CC) $(CFLAGS) -o $@ knn.c knnblock.c knnio.c $(LIBS)

# το ίδιο πρόγραμμα με άλλο tile, για τη σάρωση (tiles.sh).
# -DTILE=128: σαν να γράφαμε #define TILE 128 πριν το knnblock.h
knn128: $(SRC)
	$(CC) $(CFLAGS) -DTILE=128 -o $@ knn.c knnblock.c knnio.c $(LIBS)
knn512: $(SRC)
	$(CC) $(CFLAGS) -DTILE=512 -o $@ knn.c knnblock.c knnio.c $(LIBS)
knn1024: $(SRC)
	$(CC) $(CFLAGS) -DTILE=1024 -o $@ knn.c knnblock.c knnio.c $(LIBS)

# Part 2: κάθε απόσταση μία φορά, τετράδιο για όλα τα n, Reduce_scatter
knn2: knn2.c knnsym.c knnsym.h knnblock.c knnblock.h knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ knn2.c knnsym.c knnblock.c knnio.c $(LIBS)

# Part 3: οι λίστες ταξιδεύουν με τα δεδομένα, μνήμη O(n/p)
knn3: knn3.c knnsym.c knnsym.h knnblock.c knnblock.h knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ knn3.c knnsym.c knnblock.c knnio.c $(LIBS)

test_block: test_block.c knnblock.c knnblock.h
	$(CC) $(CFLAGS) -o $@ test_block.c knnblock.c $(LIBS)

clean:
	rm -f knn knn2 knn3 knn128 knn256 knn512 knn1024 test_block
.PHONY: all clean
