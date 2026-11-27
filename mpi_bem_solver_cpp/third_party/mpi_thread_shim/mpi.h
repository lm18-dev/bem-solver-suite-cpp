#pragma once

/**
 * @file mpi.h (bundled multi-threaded in-process MPI-3 test shim)
 * @brief Minimal standard-compliant MPI C interface backed by real std::thread worker
 *        ranks, used ONLY when no system MPI (OpenMPI / MPICH / MS-MPI) is detected by CMake.
 *
 * All BEM solver source files use standard MPI calls (MPI_Init, MPI_Finalize,
 * MPI_Comm_rank, MPI_Comm_size, MPI_Allreduce, MPI_Bcast, MPI_Barrier, MPI_Wtime)
 * identically with either a real system MPI library or this test shim.
 */

#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

typedef int MPI_Comm;
typedef int MPI_Datatype;
typedef int MPI_Op;

#define MPI_SUCCESS        0
#define MPI_ERR_ARG        1
#define MPI_COMM_WORLD     1
#define MPI_COMM_SELF      2

#define MPI_INT            1
#define MPI_DOUBLE         2
#define MPI_CXX_DOUBLE_COMPLEX 3

#define MPI_SUM            1
#define MPI_MAX            2
#define MPI_MIN            3

#define MPI_IN_PLACE       ((void*)0x1)

int MPI_Init(int* argc, char*** argv);
int MPI_Finalize(void);
int MPI_Initialized(int* flag);
int MPI_Comm_rank(MPI_Comm comm, int* rank);
int MPI_Comm_size(MPI_Comm comm, int* size);
int MPI_Barrier(MPI_Comm comm);
int MPI_Bcast(void* buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm);
int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count,
                  MPI_Datatype datatype, MPI_Op op, MPI_Comm comm);
double MPI_Wtime(void);

#ifdef __cplusplus
}

#include <functional>

namespace bem_mpi_shim {
/// Runs `fn()` concurrently across `num_ranks` real OS threads, each with its own
/// thread-local MPI rank in [0, num_ranks) and synchronized collectives on MPI_COMM_WORLD!
void run_in_parallel_ranks(int num_ranks, const std::function<void()>& fn);
}  // namespace bem_mpi_shim
#endif
