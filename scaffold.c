/*
 * Parallel Matrix Multiplication using MPI:  C (N x P) = A (N x M) * B (M x P)
 *
 * Complete the three TODO blocks in main(). Input, output and the setup of
 * the full matrices on rank 0 are already done for you.
 *
 * Compile:  mpicc -O2 -o matmul scaffold.c
 * Run:      mpirun -np 4 ./matmul < sample_input.txt
 */
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>

/*
 * Allocates a zero-filled rows x cols matrix, accessed as m[i][j].
 * The elements are contiguous in memory, so &m[0][0] can be used as an MPI
 * buffer for the whole matrix (and &m[i][0] for a block of rows from row i).
 * rows may be 0 (e.g. a process that receives no work).
 */
static int **alloc_matrix(int rows, int cols)
{
    size_t count = (size_t)rows * (size_t)cols;
    int **m = malloc((rows > 0 ? rows : 1) * sizeof *m);
    int *data = calloc(count > 0 ? count : 1, sizeof *data);

    if (m == NULL || data == NULL) {
        fprintf(stderr, "Memory allocation failed\n");
        MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
    }

    m[0] = data;
    for (int i = 1; i < rows; i++)
        m[i] = data + (size_t)i * cols;
    return m;
}

/* Frees a matrix created by alloc_matrix. Passing NULL is safe. */
static void free_matrix(int **m)
{
    if (m != NULL) {
        free(m[0]);
        free(m);
    }
}

static void read_matrix(int **m, int rows, int cols)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            if (scanf("%d", &m[i][j]) != 1) {
                fprintf(stderr, "Invalid or incomplete input\n");
                MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
            }
}

static void print_matrix(int **m, int rows, int cols)
{
    for (int i = 0; i < rows; i++)
        for (int j = 0; j < cols; j++)
            printf("%d%c", m[i][j], j == cols - 1 ? '\n' : ' ');
}

int main(int argc, char *argv[])
{
    int rank, size;
    int N = 0, M = 0, P = 0;               /* known only by rank 0 at first */
    int **A = NULL, **B = NULL, **C = NULL; /* allocated only on rank 0     */

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (rank == 0) {
        if (scanf("%d %d %d", &N, &M, &P) != 3 || N <= 0 || M <= 0 || P <= 0) {
            fprintf(stderr, "Invalid dimensions\n");
            MPI_Abort(MPI_COMM_WORLD, EXIT_FAILURE);
        }
        A = alloc_matrix(N, M);
        B = alloc_matrix(M, P);
        C = alloc_matrix(N, P);
        read_matrix(A, N, M);
        read_matrix(B, M, P);
    }

    /* ================================================================
     * TODO 1: Data Distribution
     * Send each process the dimensions and the data it needs.
     * Your code must work with any number of processes, including
     * uneven splits and more processes than there is work.
     * ================================================================ */
    MPI_Bcast(&N, 1, MPI_INT, 0,MPI_COMM_WORLD) ;
    MPI_Bcast(&M, 1, MPI_INT, 0,MPI_COMM_WORLD);
    MPI_Bcast(&P, 1, MPI_INT,0 ,MPI_COMM_WORLD);

    if (rank != 0)
        B = alloc_matrix(M, P);
    MPI_Bcast(&B[0][0], M*P, MPI_INT,0 ,MPI_COMM_WORLD);

    int rows_per_proc= N /size;
    int extra = N %size;
    int local_rows= rows_per_proc +(rank < extra ? 1 : 0);
    int *send_counts= NULL,*send_displs= NULL;
    int *recv_counts= NULL,*recv_displs = NULL ;

    if (rank == 0){
        send_counts= malloc(size * sizeof(int)) ;
        send_displs = malloc(size * sizeof(int)) ;
        recv_counts = malloc(size*sizeof(int)) ;
        recv_displs =malloc(size*sizeof(int));

        int offset= 0;

        for (int i = 0; i < size; i++)
        {
            int r = rows_per_proc + (i < extra ? 1 : 0);
            send_counts[i]= r * M ;
            send_displs[i]= offset * M;
            recv_counts[i]= r*P;
            recv_displs[i]= offset * P ;
            offset +=r;
        }
    }
    int **local_A=alloc_matrix(local_rows,M);
    int **local_C=alloc_matrix(local_rows,P) ;

    MPI_Scatterv(rank == 0 ? &A[0][0] : NULL,send_counts,send_displs,MPI_INT,
                 &local_A[0][0],local_rows*M, MPI_INT,0,MPI_COMM_WORLD) ;


    /* ================================================================
     * TODO 2: Processing
     * Each process computes its assigned part of the result.
     * ================================================================ */

    for (int i = 0; i < local_rows; i++) 
    {
        for (int k = 0; k < M; k++) {
            for(int j = 0; j < P; j++){
                local_C[i][j] +=local_A[i][k]*B[k][j] ;
            }
        }
    }


    /* ================================================================
     * TODO 3: Data Collection
     * Gather the partial results into C on rank 0.
     * Free any memory that you allocated.
     * ================================================================ */

    MPI_Gatherv(&local_C[0][0],local_rows * P,MPI_INT,
                rank== 0 ? &C[0][0] : NULL ,recv_counts,recv_displs,MPI_INT ,
                0, MPI_COMM_WORLD);
    free_matrix(local_A) ;
    free_matrix(local_C) ;
    free(send_counts) ;
    free(send_displs);
    free(recv_counts);
    free(recv_displs);


    if (rank == 0)
        print_matrix(C, N, P);

    free_matrix(A);
    free_matrix(B);
    free_matrix(C);

    MPI_Finalize();
    return 0;
}
