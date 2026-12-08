
#include <stdio.h>
#include <mpi.h>

#define N 3

int main(int argc, char *argv[]) {

    int rank, size;
    int A[N][N], B[N][N], C[N][N];

    MPI_Init(&argc, &argv);

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (size != N) {
        if (rank == 0) {
            printf("Please run with 3 processes.\n");
        }
        MPI_Finalize();
        return 0;
    }

    int local_A[N];
    int local_C[N];

    // Master process initializes matrices
    if (rank == 0) {

        int temp_A[N][N] = {
            {2, 5, 3},
            {4, 1, 6},
            {7, 3, 2}
        };

        int temp_B[N][N] = {
            {3, 2, 4},
            {1, 5, 2},
            {6, 3, 1}
        };

        // Copy values into matrices
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                A[i][j] = temp_A[i][j];
                B[i][j] = temp_B[i][j];
            }
        }

        printf("Matrix A:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                printf("%d ", A[i][j]);
            }
            printf("\n");
        }

        printf("\nMatrix B:\n");
        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                printf("%d ", B[i][j]);
            }
            printf("\n");
        }
    }

    // Distribute rows of A among processes
    MPI_Scatter(
        A, N, MPI_INT,
        local_A, N, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Send complete matrix B to all processes
    MPI_Bcast(
        B, N * N, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Each process calculates one row of C
    for (int j = 0; j < N; j++) {

        local_C[j] = 0;

        for (int k = 0; k < N; k++) {
            local_C[j] += local_A[k] * B[k][j];
        }
    }

    // Collect results from all processes
    MPI_Gather(
        local_C, N, MPI_INT,
        C, N, MPI_INT,
        0, MPI_COMM_WORLD
    );

    // Display final result
    if (rank == 0) {

        printf("\nResult Matrix C (A x B):\n");

        for (int i = 0; i < N; i++) {
            for (int j = 0; j < N; j++) {
                printf("%d ", C[i][j]);
            }
            printf("\n");
        }
    }

    MPI_Finalize();

    return 0;
}

