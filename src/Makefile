# Στο Aristotle πρώτα:  source /mnt/apps/share/pds-data/sw/env.sh
#   make            (χτίζει knn και test_block)
#   sbatch test.sh  (τεστ του knn_block)    sbatch test_knn.sh  (τεστ του δακτυλίου)
# CC = mpicc: ο compiler του MPI (gcc + τα headers/βιβλιοθήκες του MPI).
CC = mpicc
CFLAGS = -O3 -Wall
# matio + hdf5: τα .mat αρχεία. openblas: cblas_dgemm. m: sqrt, fabs, INFINITY
LIBS = -lmatio -lhdf5 -lopenblas -lm

# ο πρώτος στόχος είναι αυτός που χτίζει το σκέτο `make`
all: knn test_block

# στόχος: εξαρτήσεις. Αν αλλάξει κάποια, ξαναχτίζεται.
# $@ = το όνομα του στόχου. Οι γραμμές εντολών ξεκινούν με TAB.
knn: knn.c knnblock.c knnblock.h knnio.c knnio.h
	$(CC) $(CFLAGS) -o $@ knn.c knnblock.c knnio.c $(LIBS)

test_block: test_block.c knnblock.c knnblock.h
	$(CC) $(CFLAGS) -o $@ test_block.c knnblock.c $(LIBS)

clean:
	rm -f knn test_block
.PHONY: all clean
