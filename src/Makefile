CC = mpicc
CFLAGS = -O3 -Wall
LIBS = -lmatio -lhdf5 -lopenblas -lm

test_block: test_block.c knnblock.c knnblock.h
	$(CC) $(CFLAGS) -o $@ test_block.c knnblock.c $(LIBS)

clean:
	rm -f test_block
