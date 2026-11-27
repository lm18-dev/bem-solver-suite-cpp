#include "mpi.h"

#include <algorithm>
#include <chrono>
#include <complex>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

struct WorldContext {
    int num_ranks = 1;
    std::mutex mtx;
    std::condition_variable cv;

    // Reusable sense-reversing barrier state
    int arrived = 0;
    int generation = 0;

    // Shared collective staging buffer
    std::vector<double> dbl_acc;
    std::vector<int> int_acc;
    std::vector<unsigned char> bcast_buf;
};

WorldContext g_world;
bool g_initialized = false;
thread_local int tl_rank = 0;
thread_local int tl_size = 1;

void barrier_impl(WorldContext& ctx) {
    if (ctx.num_ranks <= 1) return;
    std::unique_lock<std::mutex> lock(ctx.mtx);
    const int gen = ctx.generation;
    if (++ctx.arrived == ctx.num_ranks) {
        ctx.arrived = 0;
        ++ctx.generation;
        ctx.cv.notify_all();
    } else {
        ctx.cv.wait(lock, [&] { return ctx.generation != gen; });
    }
}

std::size_t datatype_size(MPI_Datatype dt) {
    switch (dt) {
        case MPI_INT: return sizeof(int);
        case MPI_DOUBLE: return sizeof(double);
        case MPI_CXX_DOUBLE_COMPLEX: return sizeof(std::complex<double>);
        default: return 0;
    }
}

}  // namespace

extern "C" {

int MPI_Init(int*, char***) {
    g_initialized = true;
    return MPI_SUCCESS;
}

int MPI_Finalize(void) {
    g_initialized = false;
    return MPI_SUCCESS;
}

int MPI_Initialized(int* flag) {
    *flag = g_initialized ? 1 : 0;
    return MPI_SUCCESS;
}

int MPI_Comm_rank(MPI_Comm comm, int* rank) {
    *rank = (comm == MPI_COMM_SELF) ? 0 : tl_rank;
    return MPI_SUCCESS;
}

int MPI_Comm_size(MPI_Comm comm, int* size) {
    *size = (comm == MPI_COMM_SELF) ? 1 : tl_size;
    return MPI_SUCCESS;
}

int MPI_Barrier(MPI_Comm comm) {
    if (comm == MPI_COMM_SELF || tl_size <= 1) return MPI_SUCCESS;
    barrier_impl(g_world);
    return MPI_SUCCESS;
}

int MPI_Bcast(void* buffer, int count, MPI_Datatype datatype, int root, MPI_Comm comm) {
    if (count <= 0 || comm == MPI_COMM_SELF || tl_size <= 1) return MPI_SUCCESS;
    const std::size_t nbytes = static_cast<std::size_t>(count) * datatype_size(datatype);
    if (tl_rank == root) {
        std::lock_guard<std::mutex> lock(g_world.mtx);
        g_world.bcast_buf.resize(nbytes);
        std::memcpy(g_world.bcast_buf.data(), buffer, nbytes);
    }
    barrier_impl(g_world);
    if (tl_rank != root) {
        std::memcpy(buffer, g_world.bcast_buf.data(), nbytes);
    }
    barrier_impl(g_world);
    return MPI_SUCCESS;
}

int MPI_Allreduce(const void* sendbuf, void* recvbuf, int count,
                  MPI_Datatype datatype, MPI_Op op, MPI_Comm comm) {
    if (count <= 0) return MPI_SUCCESS;
    const void* src = (sendbuf == MPI_IN_PLACE) ? recvbuf : sendbuf;
    const std::size_t nbytes = static_cast<std::size_t>(count) * datatype_size(datatype);

    if (comm == MPI_COMM_SELF || tl_size <= 1) {
        if (src != recvbuf) std::memcpy(recvbuf, src, nbytes);
        return MPI_SUCCESS;
    }

    const int n_dbl = (datatype == MPI_CXX_DOUBLE_COMPLEX) ? (2 * count) : count;

    // Phase 1: Rank 0 resets shared accumulator; all ranks sync before accumulating.
    if (tl_rank == 0) {
        if (datatype == MPI_DOUBLE || datatype == MPI_CXX_DOUBLE_COMPLEX) {
            const double init_v = (op == MPI_SUM) ? 0.0 : (op == MPI_MAX ? -1e300 : 1e300);
            g_world.dbl_acc.assign(static_cast<std::size_t>(n_dbl), init_v);
        } else if (datatype == MPI_INT) {
            const int init_v = (op == MPI_SUM) ? 0 : (op == MPI_MAX ? -2147483647 : 2147483647);
            g_world.int_acc.assign(static_cast<std::size_t>(count), init_v);
        }
    }
    barrier_impl(g_world);

    // Phase 2: Each rank folds its local contribution into the shared accumulator.
    {
        std::lock_guard<std::mutex> lock(g_world.mtx);
        if (datatype == MPI_DOUBLE || datatype == MPI_CXX_DOUBLE_COMPLEX) {
            const auto* in = static_cast<const double*>(src);
            for (int i = 0; i < n_dbl; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                if (op == MPI_SUM) g_world.dbl_acc[idx] += in[i];
                else if (op == MPI_MAX) g_world.dbl_acc[idx] = std::max(g_world.dbl_acc[idx], in[i]);
                else if (op == MPI_MIN) g_world.dbl_acc[idx] = std::min(g_world.dbl_acc[idx], in[i]);
            }
        } else if (datatype == MPI_INT) {
            const auto* in = static_cast<const int*>(src);
            for (int i = 0; i < count; ++i) {
                const std::size_t idx = static_cast<std::size_t>(i);
                if (op == MPI_SUM) g_world.int_acc[idx] += in[i];
                else if (op == MPI_MAX) g_world.int_acc[idx] = std::max(g_world.int_acc[idx], in[i]);
                else if (op == MPI_MIN) g_world.int_acc[idx] = std::min(g_world.int_acc[idx], in[i]);
            }
        }
    }
    barrier_impl(g_world);

    // Phase 3: Every rank copies the reduced result into its local recvbuf.
    if (datatype == MPI_DOUBLE || datatype == MPI_CXX_DOUBLE_COMPLEX) {
        std::memcpy(recvbuf, g_world.dbl_acc.data(), nbytes);
    } else if (datatype == MPI_INT) {
        std::memcpy(recvbuf, g_world.int_acc.data(), nbytes);
    }
    barrier_impl(g_world);
    return MPI_SUCCESS;
}

double MPI_Wtime(void) {
    using Clock = std::chrono::steady_clock;
    static const auto t0 = Clock::now();
    return std::chrono::duration<double>(Clock::now() - t0).count();
}

}  // extern "C"

namespace bem_mpi_shim {

void run_in_parallel_ranks(int num_ranks, const std::function<void()>& fn) {
    if (num_ranks <= 1) {
        g_world.num_ranks = 1;
        tl_rank = 0;
        tl_size = 1;
        fn();
        return;
    }

    g_world.num_ranks = num_ranks;
    g_world.arrived = 0;
    g_world.generation = 0;

    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(num_ranks));
    std::exception_ptr first_err = nullptr;
    std::mutex err_mtx;

    for (int r = 0; r < num_ranks; ++r) {
        workers.emplace_back([r, num_ranks, &fn, &first_err, &err_mtx]() {
            tl_rank = r;
            tl_size = num_ranks;
            try {
                fn();
            } catch (...) {
                std::lock_guard<std::mutex> lk(err_mtx);
                if (!first_err) first_err = std::current_exception();
            }
        });
    }
    for (auto& th : workers) {
        th.join();
    }
    g_world.num_ranks = 1;
    tl_rank = 0;
    tl_size = 1;
    if (first_err) {
        std::rethrow_exception(first_err);
    }
}

}  // namespace bem_mpi_shim
