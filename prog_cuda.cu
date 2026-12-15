#include <mpi.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <malloc.h>
#include <sys/time.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t err = (call);                                         \
        if (err != cudaSuccess) {                                               \
            std::fprintf(stderr, "CUDA error at line %d: %s: %s\n",            \
                         __LINE__, #call, cudaGetErrorString(err));             \
            MPI_Abort(MPI_COMM_WORLD, 1);                                       \
        }                                                                       \
    } while (0)

const double A1 = -3.5, B1 = 3.5;
const double A2 = -5.5, B2 = 5.5;

const double R = 3.0;

const int BLOCK_SIZE = 256;

enum {
    TIME_INIT, TIME_COEFFICIENTS, TIME_GRAD, TIME_COPY_W, TIME_FINALIZE, TIME_TOTAL,
    TIME_RESTART, TIME_AP, TIME_UPDATE, TIME_ROLLBACK, TIME_Z, TIME_P,
    TIME_REDUCE, TIME_HALO_COPY, TIME_HALO_MPI, TIME_ALLREDUCE, TIME_OTHER,
    TIME_COUNT
};

double wall_time() {
    timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + 1e-6 * tv.tv_usec;
}

struct Solver {
    int M, N;
    double h1, h2, eps, inv_eps2;
    double *d_Q, *d_B;
    int n_blocks;

    int rank, n_procs;
    int procs_x, procs_y;
    int coord_x, coord_y;
    int i_first, n_x;
    int j_first, n_y;
    int i_begin, i_end, j_begin, j_end;
    int rank_left, rank_right, rank_down, rank_up;
    MPI_Comm comm;
};

void build_decomposition(Solver &s) {
    const int nodes_x = s.M + 1, nodes_y = s.N + 1;

    int best_procs_x = 0;
    double best_ratio = 0.0;
    for (int procs_x = 1; procs_x <= s.n_procs; ++procs_x) {
        if (s.n_procs % procs_x != 0) {
            continue;
        }
        const int procs_y = s.n_procs / procs_x;
        const int n_x_min = nodes_x / procs_x;
        const int n_y_min = nodes_y / procs_y;
        if (n_x_min == 0 || n_y_min == 0) {
            continue;
        }
        const int n_x_max = n_x_min + (nodes_x % procs_x != 0 ? 1 : 0);
        const int n_y_max = n_y_min + (nodes_y % procs_y != 0 ? 1 : 0);
        const double ratio = std::max((double)n_x_max / n_y_min, (double)n_y_max / n_x_min);
        if (best_procs_x == 0 || ratio < best_ratio) {
            best_procs_x = procs_x;
            best_ratio = ratio;
        }
    }
    if (best_procs_x == 0) {
        if (s.rank == 0) {
            std::fprintf(stderr, "grid %d x %d is too small for %d processes\n", s.M, s.N, s.n_procs);
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    s.procs_x = best_procs_x;
    s.procs_y = s.n_procs / best_procs_x;

    int dims[2] = {s.procs_x, s.procs_y};
    int periods[2] = {0, 0};
    MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &s.comm);
    int coords[2];
    MPI_Cart_coords(s.comm, s.rank, 2, coords);
    s.coord_x = coords[0];
    s.coord_y = coords[1];

    const int base_x = nodes_x / s.procs_x, extra_x = nodes_x % s.procs_x;
    const int base_y = nodes_y / s.procs_y, extra_y = nodes_y % s.procs_y;
    s.n_x = base_x + (s.coord_x < extra_x ? 1 : 0);
    s.i_first = s.coord_x * base_x + std::min(s.coord_x, extra_x);
    s.n_y = base_y + (s.coord_y < extra_y ? 1 : 0);
    s.j_first = s.coord_y * base_y + std::min(s.coord_y, extra_y);

    s.i_begin = (s.i_first == 0 ? 2 : 1);
    s.i_end = (s.i_first + s.n_x - 1 == s.M ? s.n_x - 1 : s.n_x);
    s.j_begin = (s.j_first == 0 ? 2 : 1);
    s.j_end = (s.j_first + s.n_y - 1 == s.N ? s.n_y - 1 : s.n_y);

    MPI_Cart_shift(s.comm, 0, 1, &s.rank_left, &s.rank_right);
    MPI_Cart_shift(s.comm, 1, 1, &s.rank_down, &s.rank_up);

    if (s.rank == 0) {
        std::printf("MPI processes = %d, grid %d x %d\n", s.n_procs, s.procs_x, s.procs_y);
        if (best_ratio > 2.0) {
            std::printf("warning: node ratio in a domain = %.3f > 2\n", best_ratio);
        }
    }
}

__global__ void coefficients_kernel(const Solver s, double *partial) {
    const int M = s.M, N = s.N;
    const int local_stride = s.n_y + 2;
    const double h1 = s.h1, h2 = s.h2;
    const double cell = h1 * h2;
    const int width = s.j_end - s.j_begin + 1;
    const int n_inner = (s.i_end - s.i_begin + 1) * width;

    double sumS = 0.0, n_in = 0.0, n_part = 0.0, n_out = 0.0;

    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < n_inner; node += gridDim.x * blockDim.x) {
        const int il = s.i_begin + node / width;
        const int jl = s.j_begin + node % width;
        const int i = s.i_first + il - 1;
        const int j = s.j_first + jl - 1;
        const double x_i = A1 + i * h1;
        const double y_j = A2 + j * h2;
        const double x_left = x_i - 0.5 * h1, x_right = x_i + 0.5 * h1;
        const double y_lo = y_j - 0.5 * h2, y_hi = y_j + 0.5 * h2;

        double S = 0.0;
        for (int part = 0; part < 2; ++part) {
            double y_bottom, y_top, center_circle_y;
            if (part == 0) {
                y_bottom = fmax(y_lo, 0.0);
                y_top = y_hi;
                center_circle_y = 2.0;
            } else {
                y_bottom = y_lo;
                y_top = fmin(y_hi, 0.0);
                center_circle_y = -2.0;
            }
            if (y_top <= y_bottom) continue;

            const double corner_x[4] = {x_left, x_right, x_right, x_left};
            const double corner_y[4] = {y_bottom, y_bottom, y_top, y_top};

            double peak_x[8], peak_y[8];
            int n = 0;
            for (int k = 0; k < 4; ++k) {
                const double begin_x = corner_x[k], begin_y = corner_y[k];
                const double end_x = corner_x[(k + 1) % 4], end_y = corner_y[(k + 1) % 4];

                if (begin_x * begin_x + (begin_y - center_circle_y) * (begin_y - center_circle_y) <= R * R) {
                    peak_x[n] = begin_x;
                    peak_y[n] = begin_y;
                    ++n;
                }

                const double d_x = end_x - begin_x, d_y = end_y - begin_y;
                const double r_x = begin_x, r_y = begin_y - center_circle_y;
                const double coeff_t_2 = d_x * d_x + d_y * d_y;
                const double coeff_t_1 = d_x * r_x + d_y * r_y;
                const double coeff_t_0 = r_x * r_x + r_y * r_y - R * R;
                const double D1 = coeff_t_1 * coeff_t_1 - coeff_t_2 * coeff_t_0;
                if (D1 > 0.0) {
                    const double sqrt_D1 = sqrt(D1);
                    const double t1 = (-coeff_t_1 - sqrt_D1) / coeff_t_2;
                    const double t2 = (-coeff_t_1 + sqrt_D1) / coeff_t_2;
                    if (t1 > 0.0 && t1 < 1.0) {
                        peak_x[n] = begin_x + t1 * d_x;
                        peak_y[n] = begin_y + t1 * d_y; ++n;
                    }
                    if (t2 > 0.0 && t2 < 1.0) {
                        peak_x[n] = begin_x + t2 * d_x;
                        peak_y[n] = begin_y + t2 * d_y; ++n;
                    }
                }
            }

            double double_area = 0.0;
            for (int k = 0; k < n; ++k) {
                const int k1 = (k + 1) % n;
                double_area += (peak_x[k] - x_left) * (peak_y[k1] - y_bottom) - (peak_x[k1] - x_left) * (peak_y[k] - y_bottom);

            }
            S += 0.5 * fabs(double_area);
        }

        const int index = il * local_stride + jl;
        const double Q = (1.0 - S / cell) * s.inv_eps2;
        const double F = S / cell;

        double B = F + Q * sin(x_i + y_j);
        if (i == 1) {
            B += sin(A1 + y_j) / (h1 * h1);
        }
        if (i == M - 1) {
            B += sin(B1 + y_j) / (h1 * h1);
        }
        if (j == 1) {
            B += sin(x_i + A2) / (h2 * h2);
        }
        if (j == N - 1) {
            B += sin(x_i + B2) / (h2 * h2);
        }
        s.d_Q[index] = Q;
        s.d_B[index] = B;

        sumS += S;
        if (S >= cell * (1.0 - 1e-12)) {
            n_in += 1.0;
        } else if (S <= cell * 1e-12) {
            n_out += 1.0;
        } else {
            n_part += 1.0;
        }
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        sumS += __shfl_down_sync(0xffffffff, sumS, offset);
        n_in += __shfl_down_sync(0xffffffff, n_in, offset);
        n_part += __shfl_down_sync(0xffffffff, n_part, offset);
        n_out += __shfl_down_sync(0xffffffff, n_out, offset);
    }
    if (threadIdx.x % 32 == 0) {
        const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        partial[warp * 4 + 0] = sumS;
        partial[warp * 4 + 1] = n_in;
        partial[warp * 4 + 2] = n_part;
        partial[warp * 4 + 3] = n_out;
    }
}

__global__ void reduce_kernel(const double *partial, int n_warps, int n_values, double *result) {
    for (int v = 0; v < n_values; ++v) {
        double sum = 0.0;
        for (int w = threadIdx.x; w < n_warps; w += 32) {
            sum += partial[w * n_values + v];
        }
        for (int offset = 16; offset > 0; offset /= 2) {
            sum += __shfl_down_sync(0xffffffff, sum, offset);
        }
        if (threadIdx.x == 0) {
            result[v] = sum;
        }
    }
}

void build_coefficients(Solver &s, double *timer) {
    const int M = s.M, N = s.N;
    s.h1 = (B1 - A1) / M;
    s.h2 = (B2 - A2) / N;
    double h = std::max(s.h1, s.h2);
    s.eps = h * h;
    s.inv_eps2 = 1.0 / (s.eps * s.eps);

    double t = wall_time();
    const int local_stride = s.n_y + 2;
    const int local_size = (s.n_x + 2) * local_stride;
    CUDA_CHECK(cudaMalloc(&s.d_Q, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&s.d_B, local_size * sizeof(double)));
    CUDA_CHECK(cudaMemset(s.d_Q, 0, local_size * sizeof(double)));
    CUDA_CHECK(cudaMemset(s.d_B, 0, local_size * sizeof(double)));

    const int n_inner = (s.i_end - s.i_begin + 1) * (s.j_end - s.j_begin + 1);
    const int n_blocks = std::max(1, std::min(s.n_blocks, (n_inner + BLOCK_SIZE - 1) / BLOCK_SIZE));
    const int n_warps = n_blocks * BLOCK_SIZE / 32;
    double *partial = NULL;
    double *result = NULL;
    CUDA_CHECK(cudaMalloc(&partial, n_warps * 4 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&result, 4 * sizeof(double)));
    timer[TIME_INIT] += wall_time() - t;

    t = wall_time();
    coefficients_kernel<<<n_blocks, BLOCK_SIZE>>>(s, partial);
    CUDA_CHECK(cudaGetLastError());
    reduce_kernel<<<1, 32>>>(partial, n_warps, 4, result);
    CUDA_CHECK(cudaGetLastError());

    double sums[4];
    CUDA_CHECK(cudaMemcpy(sums, result, 4 * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(partial));
    CUDA_CHECK(cudaFree(result));

    double sumS_total = 0.0;
    MPI_Reduce(&sums[0], &sumS_total, 1, MPI_DOUBLE, MPI_SUM, 0, s.comm);
    int cells_local[3] = {(int)sums[1], (int)sums[2], (int)sums[3]};
    int cells_total[3] = {0, 0, 0};
    MPI_Reduce(cells_local, cells_total, 3, MPI_INT, MPI_SUM, 0, s.comm);
    timer[TIME_COEFFICIENTS] += wall_time() - t;

    if (s.rank == 0) {
        const double h1 = s.h1, h2 = s.h2;
        const double exact = 18.0 * M_PI - (18.0 * std::acos(2.0 / 3.0) - 2.0 * std::sqrt(20.0));
        std::printf("M = %d, N = %d, h1 = %.6f, h2 = %.6f, eps = %.6e\n", M, N, h1, h2, s.eps);
        std::printf("sum S_ij = %.6f (exact area of D = %.6f, diff = %.3e)\n", sumS_total, exact, sumS_total - exact);
        std::printf("cells: inside = %d, partial = %d, outside = %d\n", cells_total[0], cells_total[1], cells_total[2]);
    }
}

__global__ void pack_column_kernel(const double *u, int local_stride, int n_x, int jl, double *buffer) {
    const int il = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (il <= n_x) {
        buffer[il - 1] = u[il * local_stride + jl];
    }
}

__global__ void unpack_column_kernel(double *u, int local_stride, int n_x, int jl, const double *buffer) {
    const int il = blockIdx.x * blockDim.x + threadIdx.x + 1;
    if (il <= n_x) {
        u[il * local_stride + jl] = buffer[il - 1];
    }
}

void exchange_halo(const Solver &s, double *d_u, double *send_buffer, double *recv_buffer, double *d_buffer,
                   double *timer) {
    const int local_stride = s.n_y + 2;
    const int column_blocks = (s.n_x + BLOCK_SIZE - 1) / BLOCK_SIZE;
    double t = 0.0;

    if (s.rank_right != MPI_PROC_NULL) {
        t = wall_time();
        CUDA_CHECK(cudaMemcpy(send_buffer, &d_u[s.n_x * local_stride + 1], s.n_y * sizeof(double), cudaMemcpyDeviceToHost));
        timer[TIME_HALO_COPY] += wall_time() - t;
    }
    t = wall_time();
    MPI_Sendrecv(send_buffer, s.n_y, MPI_DOUBLE, s.rank_right, 0,
                 recv_buffer, s.n_y, MPI_DOUBLE, s.rank_left, 0,
                 s.comm, MPI_STATUS_IGNORE);
    timer[TIME_HALO_MPI] += wall_time() - t;
    if (s.rank_left != MPI_PROC_NULL) {
        t = wall_time();
        CUDA_CHECK(cudaMemcpy(&d_u[0 * local_stride + 1], recv_buffer, s.n_y * sizeof(double), cudaMemcpyHostToDevice));
        timer[TIME_HALO_COPY] += wall_time() - t;
    }

    if (s.rank_left != MPI_PROC_NULL) {
        t = wall_time();
        CUDA_CHECK(cudaMemcpy(send_buffer, &d_u[1 * local_stride + 1], s.n_y * sizeof(double), cudaMemcpyDeviceToHost));
        timer[TIME_HALO_COPY] += wall_time() - t;
    }
    t = wall_time();
    MPI_Sendrecv(send_buffer, s.n_y, MPI_DOUBLE, s.rank_left, 1,
                 recv_buffer, s.n_y, MPI_DOUBLE, s.rank_right, 1,
                 s.comm, MPI_STATUS_IGNORE);
    timer[TIME_HALO_MPI] += wall_time() - t;
    if (s.rank_right != MPI_PROC_NULL) {
        t = wall_time();
        CUDA_CHECK(cudaMemcpy(&d_u[(s.n_x + 1) * local_stride + 1], recv_buffer, s.n_y * sizeof(double), cudaMemcpyHostToDevice));
        timer[TIME_HALO_COPY] += wall_time() - t;
    }

    if (s.rank_up != MPI_PROC_NULL) {
        t = wall_time();
        pack_column_kernel<<<column_blocks, BLOCK_SIZE>>>(d_u, local_stride, s.n_x, s.n_y, d_buffer);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(send_buffer, d_buffer, s.n_x * sizeof(double), cudaMemcpyDeviceToHost));
        timer[TIME_HALO_COPY] += wall_time() - t;
    }
    t = wall_time();
    MPI_Sendrecv(send_buffer, s.n_x, MPI_DOUBLE, s.rank_up, 2,
                 recv_buffer, s.n_x, MPI_DOUBLE, s.rank_down, 2,
                 s.comm, MPI_STATUS_IGNORE);
    timer[TIME_HALO_MPI] += wall_time() - t;
    if (s.rank_down != MPI_PROC_NULL) {
        t = wall_time();
        CUDA_CHECK(cudaMemcpy(d_buffer, recv_buffer, s.n_x * sizeof(double), cudaMemcpyHostToDevice));
        unpack_column_kernel<<<column_blocks, BLOCK_SIZE>>>(d_u, local_stride, s.n_x, 0, d_buffer);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        timer[TIME_HALO_COPY] += wall_time() - t;
    }

    if (s.rank_down != MPI_PROC_NULL) {
        t = wall_time();
        pack_column_kernel<<<column_blocks, BLOCK_SIZE>>>(d_u, local_stride, s.n_x, 1, d_buffer);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(send_buffer, d_buffer, s.n_x * sizeof(double), cudaMemcpyDeviceToHost));
        timer[TIME_HALO_COPY] += wall_time() - t;
    }
    t = wall_time();
    MPI_Sendrecv(send_buffer, s.n_x, MPI_DOUBLE, s.rank_down, 3,
                 recv_buffer, s.n_x, MPI_DOUBLE, s.rank_up, 3,
                 s.comm, MPI_STATUS_IGNORE);
    timer[TIME_HALO_MPI] += wall_time() - t;
    if (s.rank_up != MPI_PROC_NULL) {
        t = wall_time();
        CUDA_CHECK(cudaMemcpy(d_buffer, recv_buffer, s.n_x * sizeof(double), cudaMemcpyHostToDevice));
        unpack_column_kernel<<<column_blocks, BLOCK_SIZE>>>(d_u, local_stride, s.n_x, s.n_y + 1, d_buffer);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        timer[TIME_HALO_COPY] += wall_time() - t;
    }
}

__global__ void restart_kernel(const Solver s, const double *w, double *r, double *z, double *p, double *partial) {
    const int local_stride = s.n_y + 2;
    const double ih1 = 1.0 / (s.h1 * s.h1), ih2 = 1.0 / (s.h2 * s.h2);
    const int width = s.j_end - s.j_begin + 1;
    const int n_inner = (s.i_end - s.i_begin + 1) * width;

    double zr = 0.0;
    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < n_inner; node += gridDim.x * blockDim.x) {
        const int il = s.i_begin + node / width;
        const int jl = s.j_begin + node % width;
        const int index = il * local_stride + jl;
        const double Aw = -(w[index + local_stride] - 2.0 * w[index] + w[index - local_stride]) * ih1
                          - (w[index + 1] - 2.0 * w[index] + w[index - 1]) * ih2
                          + s.d_Q[index] * w[index];
        r[index] = s.d_B[index] - Aw;
        z[index] = r[index] / (2.0 * ih1 + 2.0 * ih2 + s.d_Q[index]);
        p[index] = z[index];
        zr += z[index] * r[index];
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        zr += __shfl_down_sync(0xffffffff, zr, offset);
    }
    if (threadIdx.x % 32 == 0) {
        partial[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = zr;
    }
}

__global__ void ap_kernel(const Solver s, const double *p, double *Ap, double *partial) {
    const int local_stride = s.n_y + 2;
    const double ih1 = 1.0 / (s.h1 * s.h1), ih2 = 1.0 / (s.h2 * s.h2);
    const int width = s.j_end - s.j_begin + 1;
    const int n_inner = (s.i_end - s.i_begin + 1) * width;

    double pAp = 0.0;
    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < n_inner; node += gridDim.x * blockDim.x) {
        const int il = s.i_begin + node / width;
        const int jl = s.j_begin + node % width;
        const int index = il * local_stride + jl;
        Ap[index] = -(p[index + local_stride] - 2.0 * p[index] + p[index - local_stride]) * ih1
                    - (p[index + 1] - 2.0 * p[index] + p[index - 1]) * ih2
                    + s.d_Q[index] * p[index];
        pAp += Ap[index] * p[index];
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        pAp += __shfl_down_sync(0xffffffff, pAp, offset);
    }
    if (threadIdx.x % 32 == 0) {
        partial[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = pAp;
    }
}

__global__ void update_kernel(const Solver s, double alpha, double *w, double *r, const double *p, const double *Ap,
                              double *partial) {
    const int local_stride = s.n_y + 2;
    const int width = s.j_end - s.j_begin + 1;
    const int n_inner = (s.i_end - s.i_begin + 1) * width;

    double brw = 0.0, brw_abs = 0.0, pp = 0.0;
    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < n_inner; node += gridDim.x * blockDim.x) {
        const int il = s.i_begin + node / width;
        const int jl = s.j_begin + node % width;
        const int index = il * local_stride + jl;
        w[index] += alpha * p[index];
        r[index] -= alpha * Ap[index];
        const double t = (s.d_B[index] + r[index]) * w[index];
        brw += t;
        brw_abs += fabs(t);
        pp += p[index] * p[index];
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        brw += __shfl_down_sync(0xffffffff, brw, offset);
        brw_abs += __shfl_down_sync(0xffffffff, brw_abs, offset);
        pp += __shfl_down_sync(0xffffffff, pp, offset);
    }
    if (threadIdx.x % 32 == 0) {
        const int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
        partial[warp * 3 + 0] = brw;
        partial[warp * 3 + 1] = brw_abs;
        partial[warp * 3 + 2] = pp;
    }
}

__global__ void rollback_kernel(const Solver s, double alpha, double *w, const double *p) {
    const int local_stride = s.n_y + 2;
    const int width = s.j_end - s.j_begin + 1;
    const int n_inner = (s.i_end - s.i_begin + 1) * width;

    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < n_inner; node += gridDim.x * blockDim.x) {
        const int il = s.i_begin + node / width;
        const int jl = s.j_begin + node % width;
        w[il * local_stride + jl] -= alpha * p[il * local_stride + jl];
    }
}

__global__ void z_kernel(const Solver s, const double *r, double *z, double *partial) {
    const int local_stride = s.n_y + 2;
    const double ih1 = 1.0 / (s.h1 * s.h1), ih2 = 1.0 / (s.h2 * s.h2);
    const int width = s.j_end - s.j_begin + 1;
    const int n_inner = (s.i_end - s.i_begin + 1) * width;

    double zr = 0.0;
    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < n_inner; node += gridDim.x * blockDim.x) {
        const int il = s.i_begin + node / width;
        const int jl = s.j_begin + node % width;
        const int index = il * local_stride + jl;
        z[index] = r[index] / (2.0 * ih1 + 2.0 * ih2 + s.d_Q[index]);
        zr += z[index] * r[index];
    }

    for (int offset = 16; offset > 0; offset /= 2) {
        zr += __shfl_down_sync(0xffffffff, zr, offset);
    }
    if (threadIdx.x % 32 == 0) {
        partial[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = zr;
    }
}

__global__ void p_kernel(const Solver s, double beta, const double *z, double *p) {
    const int local_stride = s.n_y + 2;
    const int width = s.j_end - s.j_begin + 1;
    const int n_inner = (s.i_end - s.i_begin + 1) * width;

    for (int node = blockIdx.x * blockDim.x + threadIdx.x; node < n_inner; node += gridDim.x * blockDim.x) {
        const int il = s.i_begin + node / width;
        const int jl = s.j_begin + node % width;
        p[il * local_stride + jl] = z[il * local_stride + jl] + beta * p[il * local_stride + jl];
    }
}

void solve_cg(const Solver &s, double delta, int max_iter, double *w, double *timer) {
    const int M = s.M, N = s.N;
    const int local_stride = s.n_y + 2;
    const int local_size = (s.n_x + 2) * local_stride;
    const double h1 = s.h1, h2 = s.h2;
    const double weight = h1 * h2;

    int trace_step = 0;
    if (M >= 800) {
        trace_step = 300;
    } else if (M >= 400) {
        trace_step = 100;
    }

    double t = wall_time();
    double *d_w = NULL, *d_r = NULL, *d_z = NULL, *d_p = NULL, *d_Ap = NULL;
    CUDA_CHECK(cudaMalloc(&d_w, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_r, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_z, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_p, local_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_Ap, local_size * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_w, 0, local_size * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_r, 0, local_size * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_z, 0, local_size * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_p, 0, local_size * sizeof(double)));
    CUDA_CHECK(cudaMemset(d_Ap, 0, local_size * sizeof(double)));

    const int buffer_size = std::max(s.n_x, s.n_y);
    double *send_buffer = NULL, *recv_buffer = NULL, *d_buffer = NULL;
    CUDA_CHECK(cudaMallocHost(&send_buffer, buffer_size * sizeof(double)));
    CUDA_CHECK(cudaMallocHost(&recv_buffer, buffer_size * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_buffer, s.n_x * sizeof(double)));

    const int n_inner = (s.i_end - s.i_begin + 1) * (s.j_end - s.j_begin + 1);
    const int n_blocks = std::max(1, std::min(s.n_blocks, (n_inner + BLOCK_SIZE - 1) / BLOCK_SIZE));
    const int n_warps = n_blocks * BLOCK_SIZE / 32;
    double *partial = NULL, *result = NULL;
    CUDA_CHECK(cudaMalloc(&partial, n_warps * 3 * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&result, 3 * sizeof(double)));
    timer[TIME_INIT] += wall_time() - t;

    size_t free_memory = 0, total_memory = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_memory, &total_memory));
    if (s.rank == 0) {
        std::printf("GPU memory used = %.2f GB of %.2f GB\n",
                    (total_memory - free_memory) / 1e9, total_memory / 1e9);
    }

    int iter = 0, restarts = 0;
    bool restart = true;
    bool just_restarted = false;
    double zr = 0.0;
    double J_old = 0.0;
    double diff = 0.0;
    const char *reason = "max iterations reached";

    const double t_grad = wall_time();
    while (iter < max_iter) {
        if (restart) {
            exchange_halo(s, d_w, send_buffer, recv_buffer, d_buffer, timer);
            t = wall_time();
            restart_kernel<<<n_blocks, BLOCK_SIZE>>>(s, d_w, d_r, d_z, d_p, partial);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            timer[TIME_RESTART] += wall_time() - t;
            t = wall_time();
            reduce_kernel<<<1, 32>>>(partial, n_warps, 1, result);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaMemcpy(&zr, result, sizeof(double), cudaMemcpyDeviceToHost));
            timer[TIME_REDUCE] += wall_time() - t;
            t = wall_time();
            MPI_Allreduce(MPI_IN_PLACE, &zr, 1, MPI_DOUBLE, MPI_SUM, s.comm);
            timer[TIME_ALLREDUCE] += wall_time() - t;
            zr *= weight;
            restart = false;
            just_restarted = true;
        }

        exchange_halo(s, d_p, send_buffer, recv_buffer, d_buffer, timer);
        t = wall_time();
        ap_kernel<<<n_blocks, BLOCK_SIZE>>>(s, d_p, d_Ap, partial);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        timer[TIME_AP] += wall_time() - t;
        t = wall_time();
        reduce_kernel<<<1, 32>>>(partial, n_warps, 1, result);
        CUDA_CHECK(cudaGetLastError());
        double pAp = 0.0;
        CUDA_CHECK(cudaMemcpy(&pAp, result, sizeof(double), cudaMemcpyDeviceToHost));
        timer[TIME_REDUCE] += wall_time() - t;
        t = wall_time();
        MPI_Allreduce(MPI_IN_PLACE, &pAp, 1, MPI_DOUBLE, MPI_SUM, s.comm);
        timer[TIME_ALLREDUCE] += wall_time() - t;
        pAp *= weight;
        const double alpha = zr / pAp;

        t = wall_time();
        update_kernel<<<n_blocks, BLOCK_SIZE>>>(s, alpha, d_w, d_r, d_p, d_Ap, partial);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        timer[TIME_UPDATE] += wall_time() - t;
        t = wall_time();
        reduce_kernel<<<1, 32>>>(partial, n_warps, 3, result);
        CUDA_CHECK(cudaGetLastError());
        double sums[3];
        CUDA_CHECK(cudaMemcpy(sums, result, 3 * sizeof(double), cudaMemcpyDeviceToHost));
        timer[TIME_REDUCE] += wall_time() - t;
        t = wall_time();
        MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM, s.comm);
        timer[TIME_ALLREDUCE] += wall_time() - t;
        const double brw = sums[0];
        const double brw_abs = sums[1];
        const double pp = sums[2];
        const double J = -0.5 * weight * brw;
        const double J_tol = 1e-12 * 0.5 * weight * brw_abs;
        diff = std::fabs(alpha) * std::sqrt(weight * pp);
        ++iter;

        if (J > J_old + J_tol) {
            t = wall_time();
            rollback_kernel<<<n_blocks, BLOCK_SIZE>>>(s, alpha, d_w, d_p);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            timer[TIME_ROLLBACK] += wall_time() - t;
            if (just_restarted) {
                reason = "J stopped decreasing";
                break;
            }
            ++restarts;
            restart = true;
            continue;
        }
        J_old = J;
        just_restarted = false;

        if (s.rank == 0 && trace_step > 0 && iter % trace_step == 0) {
            std::printf("iter = %d, diff = %.6e\n", iter, diff);
        }

        if (diff < delta) {
            if (s.rank == 0 && trace_step > 0 && iter % trace_step != 0) {
                std::printf("iter = %d, diff = %.6e\n", iter, diff);
            }
            reason = "delta";
            break;
        }

        t = wall_time();
        z_kernel<<<n_blocks, BLOCK_SIZE>>>(s, d_r, d_z, partial);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        timer[TIME_Z] += wall_time() - t;
        t = wall_time();
        reduce_kernel<<<1, 32>>>(partial, n_warps, 1, result);
        CUDA_CHECK(cudaGetLastError());
        double zr_new = 0.0;
        CUDA_CHECK(cudaMemcpy(&zr_new, result, sizeof(double), cudaMemcpyDeviceToHost));
        timer[TIME_REDUCE] += wall_time() - t;
        t = wall_time();
        MPI_Allreduce(MPI_IN_PLACE, &zr_new, 1, MPI_DOUBLE, MPI_SUM, s.comm);
        timer[TIME_ALLREDUCE] += wall_time() - t;
        zr_new *= weight;
        const double beta = zr_new / zr;
        zr = zr_new;
        t = wall_time();
        p_kernel<<<n_blocks, BLOCK_SIZE>>>(s, beta, d_z, d_p);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());
        timer[TIME_P] += wall_time() - t;
    }
    timer[TIME_GRAD] += wall_time() - t_grad;

    t = wall_time();
    CUDA_CHECK(cudaMemcpy(w, d_w, local_size * sizeof(double), cudaMemcpyDeviceToHost));
    timer[TIME_COPY_W] += wall_time() - t;

    t = wall_time();

    if (s.j_first == 0) {
        for (int il = 1; il <= s.n_x; ++il) {
            const double x = A1 + (s.i_first + il - 1) * h1;
            w[il * local_stride + 1] = std::sin(x + A2);
        }
    }
    if (s.j_first + s.n_y - 1 == N) {
        for (int il = 1; il <= s.n_x; ++il) {
            const double x = A1 + (s.i_first + il - 1) * h1;
            w[il * local_stride + s.n_y] = std::sin(x + B2);
        }
    }
    if (s.i_first == 0) {
        for (int jl = 1; jl <= s.n_y; ++jl) {
            const double y = A2 + (s.j_first + jl - 1) * h2;
            w[1 * local_stride + jl] = std::sin(A1 + y);
        }
    }
    if (s.i_first + s.n_x - 1 == M) {
        for (int jl = 1; jl <= s.n_y; ++jl) {
            const double y = A2 + (s.j_first + jl - 1) * h2;
            w[s.n_x * local_stride + jl] = std::sin(B1 + y);
        }
    }

    CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_r));
    CUDA_CHECK(cudaFree(d_z));
    CUDA_CHECK(cudaFree(d_p));
    CUDA_CHECK(cudaFree(d_Ap));
    CUDA_CHECK(cudaFreeHost(send_buffer));
    CUDA_CHECK(cudaFreeHost(recv_buffer));
    CUDA_CHECK(cudaFree(d_buffer));
    CUDA_CHECK(cudaFree(partial));
    CUDA_CHECK(cudaFree(result));
    timer[TIME_FINALIZE] += wall_time() - t;

    if (s.rank == 0) {
        std::printf("Grad: iterations = %d (max %d), restarts = %d, stop: %s\n",
                    iter, max_iter, restarts, reason);
    }
}

int main(int argc, char **argv) {
    const double t_start = wall_time();
    double timer[TIME_COUNT];
    for (int k = 0; k < TIME_COUNT; ++k) {
        timer[k] = 0.0;
    }

    MPI_Init(&argc, &argv);

    Solver s;
    MPI_Comm_rank(MPI_COMM_WORLD, &s.rank);
    MPI_Comm_size(MPI_COMM_WORLD, &s.n_procs);

    if (mallopt(M_MMAP_THRESHOLD, 32 * 1024 * 1024) == 0 && s.rank == 0) {
        std::fprintf(stderr, "warning: mallopt failed\n");
    }

    if (argc < 3) {
        if (s.rank == 0) {
            std::fprintf(stderr, "usage: %s M N [max_iter]\n", argv[0]);
        }
        MPI_Finalize();
        return 1;
    }
    s.M = std::atoi(argv[1]);
    s.N = std::atoi(argv[2]);
    const double delta = 1e-6;
    if (s.M < 2 || s.N < 2) {
        if (s.rank == 0) {
            std::fprintf(stderr, "bad arguments\n");
        }
        MPI_Finalize();
        return 1;
    }
    int max_iter = (s.M - 1) * (s.N - 1);
    if (argc >= 4 && std::atoi(argv[3]) > 0) {
        max_iter = std::atoi(argv[3]);
    }

    build_decomposition(s);

    MPI_Comm node_comm;
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, s.rank, MPI_INFO_NULL, &node_comm);
    int local_rank = 0;
    MPI_Comm_rank(node_comm, &local_rank);
    MPI_Comm_free(&node_comm);

    int device_count = 0;
    CUDA_CHECK(cudaGetDeviceCount(&device_count));
    int device = local_rank % device_count;
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaFree(0));
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    s.n_blocks = prop.multiProcessorCount * (prop.maxThreadsPerMultiProcessor / BLOCK_SIZE);

    int *devices = NULL;
    if (s.rank == 0) {
        devices = new int[s.n_procs];
    }
    MPI_Gather(&device, 1, MPI_INT, devices, 1, MPI_INT, 0, MPI_COMM_WORLD);
    if (s.rank == 0) {
        std::printf("GPUs on node = %d (%s), device of each process:", device_count, prop.name);
        for (int k = 0; k < s.n_procs; ++k) {
            std::printf(" %d", devices[k]);
        }
        std::printf("\n");
        delete[] devices;
    }

    const int local_stride = s.n_y + 2;
    const int local_size = (s.n_x + 2) * local_stride;
    double *w = new double[local_size];
    MPI_Barrier(s.comm);
    timer[TIME_INIT] += wall_time() - t_start;

    build_coefficients(s, timer);
    solve_cg(s, delta, max_iter, w, timer);

    double t = wall_time();
    const int ic = s.M / 2, jc = s.N / 2;
    double wmax = 0.0, wsum2 = 0.0, wcenter = 0.0;
    for (int il = 1; il <= s.n_x; ++il) {
        for (int jl = 1; jl <= s.n_y; ++jl) {
            const int index = il * local_stride + jl;
            wmax = std::max(wmax, std::fabs(w[index]));
            wsum2 += w[index] * w[index];
            if (s.i_first + il - 1 == ic && s.j_first + jl - 1 == jc) {
                wcenter = w[index];
            }
        }
    }
    double wmax_total = 0.0;
    MPI_Reduce(&wmax, &wmax_total, 1, MPI_DOUBLE, MPI_MAX, 0, s.comm);
    double sums_local[2] = {wsum2, wcenter};
    double sums_total[2] = {0.0, 0.0};
    MPI_Reduce(sums_local, sums_total, 2, MPI_DOUBLE, MPI_SUM, 0, s.comm);
    delete[] w;
    CUDA_CHECK(cudaFree(s.d_Q));
    CUDA_CHECK(cudaFree(s.d_B));
    timer[TIME_FINALIZE] += wall_time() - t;
    timer[TIME_TOTAL] = wall_time() - t_start;
    timer[TIME_OTHER] = timer[TIME_GRAD]
                        - (timer[TIME_RESTART] + timer[TIME_AP] + timer[TIME_UPDATE] + timer[TIME_ROLLBACK]
                           + timer[TIME_Z] + timer[TIME_P] + timer[TIME_REDUCE] + timer[TIME_HALO_COPY]
                           + timer[TIME_HALO_MPI] + timer[TIME_ALLREDUCE]);
    double timer_max[TIME_COUNT];
    MPI_Reduce(timer, timer_max, TIME_COUNT, MPI_DOUBLE, MPI_MAX, 0, s.comm);

    if (s.rank == 0) {
        const double wnorm = std::sqrt(s.h1 * s.h2 * sums_total[0]);
        std::printf("max|w| = %.10f, w(%.4f, %.4f) = %.10f\n",
                    wmax_total, A1 + ic * s.h1, A2 + jc * s.h2, sums_total[1]);
        std::printf("||w|| (all nodes) = %.10f\n", wnorm);
        std::printf("time: init = %.4f s, coefficients = %.4f s, Grad = %.4f s, copy w = %.4f s, "
                    "finalize = %.4f s, total = %.4f s\n",
                    timer_max[TIME_INIT], timer_max[TIME_COEFFICIENTS], timer_max[TIME_GRAD],
                    timer_max[TIME_COPY_W], timer_max[TIME_FINALIZE], timer_max[TIME_TOTAL]);
        std::printf("time Grad loops: restart = %.4f s, Ap = %.4f s, update = %.4f s, rollback = %.4f s, "
                    "z = %.4f s, p = %.4f s\n",
                    timer_max[TIME_RESTART], timer_max[TIME_AP], timer_max[TIME_UPDATE],
                    timer_max[TIME_ROLLBACK], timer_max[TIME_Z], timer_max[TIME_P]);
        std::printf("time Grad comm: reduce = %.4f s, halo copy = %.4f s, halo MPI = %.4f s, "
                    "allreduce = %.4f s, other = %.4f s\n",
                    timer_max[TIME_REDUCE], timer_max[TIME_HALO_COPY], timer_max[TIME_HALO_MPI],
                    timer_max[TIME_ALLREDUCE], timer_max[TIME_OTHER]);
    }

    MPI_Comm_free(&s.comm);
    MPI_Finalize();
    return 0;
}
