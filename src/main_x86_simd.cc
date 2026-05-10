/**
 * x86 SSE/AVX 高斯消去实验代码
 **/

#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <functional>
#include <string>
#include <cstdint>
#include <algorithm>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
namespace timing_detail {
    static inline double qpc_freq_hz() {
        LARGE_INTEGER f;
        QueryPerformanceFrequency(&f);
        return static_cast<double>(f.QuadPart);
    }
    struct TimePoint { long long ticks; };
    static inline TimePoint now() {
        LARGE_INTEGER c;
        QueryPerformanceCounter(&c);
        return {c.QuadPart};
    }
    static inline double ms_between(TimePoint a, TimePoint b) {
        static const double freq = qpc_freq_hz();
        return static_cast<double>(b.ticks - a.ticks) * 1000.0 / freq;
    }
}
#else
namespace timing_detail {
    using TimePoint = std::chrono::high_resolution_clock::time_point;
    static inline TimePoint now() { return std::chrono::high_resolution_clock::now(); }
    static inline double ms_between(TimePoint a, TimePoint b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    }
}
#endif

// ------------------------------------------------------------
// 内存管理
// ------------------------------------------------------------

static float* mat_alloc(int n) {
    return static_cast<float*>(_mm_malloc(static_cast<size_t>(n) * n * sizeof(float), 32));
}

static float* vec_alloc(int n) {
    return static_cast<float*>(_mm_malloc(static_cast<size_t>(n) * sizeof(float), 32));
}

static void aligned_free_float(float* p) {
    _mm_free(p);
}

struct UnalignedMat {
    void* raw = nullptr;
    float* ptr = nullptr;
};

// 故意偏移 4 字节，用来测未对齐访存。
static UnalignedMat mat_alloc_forced_unaligned(int n) {
    const size_t bytes = static_cast<size_t>(n) * n * sizeof(float);
    void* raw = std::malloc(bytes + 64);
    if (!raw) return {};
    uintptr_t base = reinterpret_cast<uintptr_t>(raw);
    uintptr_t aligned = (base + 31u) & ~static_cast<uintptr_t>(31u);
    float* ptr = reinterpret_cast<float*>(aligned + 4u);
    return {raw, ptr};
}

static void mat_free_forced_unaligned(UnalignedMat m) {
    std::free(m.raw);
}

static inline bool is_aligned(const void* p, size_t align) {
    return (reinterpret_cast<uintptr_t>(p) & static_cast<uintptr_t>(align - 1)) == 0;
}

static inline bool can_align_pair(const void* a, const void* b, size_t align) {
    return ((reinterpret_cast<uintptr_t>(a) ^ reinterpret_cast<uintptr_t>(b)) &
            static_cast<uintptr_t>(align - 1)) == 0;
}

// ------------------------------------------------------------
// 测试矩阵生成与正确性检查
// ------------------------------------------------------------

static unsigned lcg_state = 42u;
static inline float rand_small_float() {
    lcg_state = 1664525u * lcg_state + 1013904223u;
    return static_cast<float>((lcg_state % 10u) + 1u);
}

// 用严格对角占优矩阵，避免无选主元时数值跑飞。
static void mat_init(float* A, int n) {
    lcg_state = 42u;
    for (int i = 0; i < n; ++i) {
        float row_sum = 0.0f;
        for (int j = 0; j < n; ++j) {
            if (i == j) {
                A[static_cast<size_t>(i) * n + j] = 0.0f;  // 后面填对角线
            } else {
                // 小扰动让矩阵保持稠密。
                lcg_state = 1664525u * lcg_state + 1013904223u;
                float v = static_cast<float>(static_cast<int>(lcg_state % 1001u) - 500) * 1e-5f;
                A[static_cast<size_t>(i) * n + j] = v;
                row_sum += std::fabs(v);
            }
        }
        // 对角线略大于本行其他元素之和。
        A[static_cast<size_t>(i) * n + i] = row_sum + 1.0f;
    }
}

static bool mat_check_close(const float* A, const float* Ref, int n) {
    const float abs_eps = 5e-3f;
    const float rel_eps = 1e-3f;
    const size_t total = static_cast<size_t>(n) * n;
    for (size_t idx = 0; idx < total; ++idx) {
        float a = A[idx];
        float b = Ref[idx];
        if (!std::isfinite(a) || !std::isfinite(b)) return false;
        float diff = std::fabs(a - b);
        float tol = abs_eps + rel_eps * std::fabs(b);
        if (diff > tol) return false;
    }
    return true;
}

// ------------------------------------------------------------
// 标量与自动向量化版本
// ------------------------------------------------------------

static void gauss_serial(float* A, int n) {
    // 基础串行版本，用来做正确性和加速比参考。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        for (int j = k + 1; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            for (int j = k + 1; j < n; ++j) {
                row[j] -= coeff * pvt[j];
            }
            row[k] = 0.0f;
        }
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((optimize("no-tree-vectorize")))
#endif
static void gauss_scalar_only(float* A, int n) {
    // 禁自动向量化，和普通串行分开对照。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        for (int j = k + 1; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            for (int j = k + 1; j < n; ++j) {
                row[j] -= coeff * pvt[j];
            }
            row[k] = 0.0f;
        }
    }
}

static void gauss_auto_plain(float* A, int n) {
    // 普通写法，交给编译器自己判断是否向量化。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        for (int j = k + 1; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            for (int j = k + 1; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}

static void gauss_auto_restrict(float* __restrict__ A, int n) {
    // restrict 版本，减少别名分析的干扰。
    for (int k = 0; k < n; ++k) {
        float* __restrict__ pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        for (int j = k + 1; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* __restrict__ row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            for (int j = k + 1; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}

static void gauss_auto_ivdep(float* A, int n) {
    // ivdep 版本，提示编译器忽略循环相关性。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
#pragma GCC ivdep
        for (int j = k + 1; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
#pragma GCC ivdep
            for (int j = k + 1; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}

// Cache 对照：把第 k 列系数先放到连续缓冲区。
static void gauss_cache_opt(float* A, int n) {
    float* buf = vec_alloc(n);
    if (!buf) return;

    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
#pragma GCC ivdep
        for (int j = k + 1; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            buf[i] = A[static_cast<size_t>(i) * n + k];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }

        for (int i = k + 1; i < n; ++i) {
            if (i + 1 < n) {
                __builtin_prefetch(&A[static_cast<size_t>(i + 1) * n + k + 1], 1, 1);
            }
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = buf[i];
#pragma GCC ivdep
            for (int j = k + 1; j < n; ++j) row[j] -= coeff * pvt[j];
        }
    }

    aligned_free_float(buf);
}

// ------------------------------------------------------------
// SSE：128-bit，4 路 float
// ------------------------------------------------------------

#if defined(__SSE__)
static void gauss_sse_loadu(float* A, int n) {
    // SSE loadu：归一化和消元主体向量化，尾部用标量补。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        __m128 v_inv = _mm_set1_ps(inv_pvt);

        int j = k + 1;
        for (; j + 4 <= n; j += 4) {
            __m128 v = _mm_loadu_ps(pvt + j);
            v = _mm_mul_ps(v, v_inv);
            _mm_storeu_ps(pvt + j, v);
        }
        for (; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            __m128 v_c = _mm_set1_ps(coeff);

            j = k + 1;
            for (; j + 4 <= n; j += 4) {
                __m128 v_pvt = _mm_loadu_ps(pvt + j);
                __m128 v_row = _mm_loadu_ps(row + j);
                __m128 prod = _mm_mul_ps(v_c, v_pvt);
                v_row = _mm_sub_ps(v_row, prod);
                _mm_storeu_ps(row + j, v_row);
            }
            for (; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}

static void gauss_sse_aligned(float* A, int n) {
    // SSE aligned：先走到 16B 对齐，不能同时对齐时退回 loadu。
    constexpr size_t ALIGN = 16;
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        __m128 v_inv = _mm_set1_ps(inv_pvt);

        int j = k + 1;
        while (j < n && !is_aligned(pvt + j, ALIGN)) {
            pvt[j] *= inv_pvt;
            ++j;
        }
        for (; j + 4 <= n; j += 4) {
            __m128 v = _mm_load_ps(pvt + j);
            v = _mm_mul_ps(v, v_inv);
            _mm_store_ps(pvt + j, v);
        }
        for (; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            __m128 v_c = _mm_set1_ps(coeff);

            j = k + 1;
            if (can_align_pair(row + j, pvt + j, ALIGN)) {
                while (j < n && (!is_aligned(row + j, ALIGN) || !is_aligned(pvt + j, ALIGN))) {
                    row[j] -= coeff * pvt[j];
                    ++j;
                }
                for (; j + 4 <= n; j += 4) {
                    __m128 v_pvt = _mm_load_ps(pvt + j);
                    __m128 v_row = _mm_load_ps(row + j);
                    __m128 prod = _mm_mul_ps(v_c, v_pvt);
                    v_row = _mm_sub_ps(v_row, prod);
                    _mm_store_ps(row + j, v_row);
                }
            } else {
                // 两行对不齐时，用 loadu 保底。
                for (; j + 4 <= n; j += 4) {
                    __m128 v_pvt = _mm_loadu_ps(pvt + j);
                    __m128 v_row = _mm_loadu_ps(row + j);
                    __m128 prod = _mm_mul_ps(v_c, v_pvt);
                    v_row = _mm_sub_ps(v_row, prod);
                    _mm_storeu_ps(row + j, v_row);
                }
            }
            for (; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}
#endif

// ------------------------------------------------------------
// AVX/FMA：256-bit，8 路 float
// ------------------------------------------------------------

#if defined(__AVX__)
static inline __m256 avx_row_minus_coeff_pvt(__m256 row, __m256 coeff, __m256 pvt) {
#if defined(__FMA__)
    return _mm256_fnmadd_ps(coeff, pvt, row);  // 等价于 row - coeff * pvt
#else
    return _mm256_sub_ps(row, _mm256_mul_ps(coeff, pvt));
#endif
}

static void gauss_avx_loadu(float* A, int n) {
    // AVX loadu：8 个 float 一组，尾部仍然标量处理。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        __m256 v_inv = _mm256_set1_ps(inv_pvt);

        int j = k + 1;
        for (; j + 8 <= n; j += 8) {
            __m256 v = _mm256_loadu_ps(pvt + j);
            v = _mm256_mul_ps(v, v_inv);
            _mm256_storeu_ps(pvt + j, v);
        }
        for (; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            __m256 v_c = _mm256_set1_ps(coeff);

            j = k + 1;
            for (; j + 8 <= n; j += 8) {
                __m256 v_pvt = _mm256_loadu_ps(pvt + j);
                __m256 v_row = _mm256_loadu_ps(row + j);
                v_row = avx_row_minus_coeff_pvt(v_row, v_c, v_pvt);
                _mm256_storeu_ps(row + j, v_row);
            }
            for (; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}

static void gauss_avx_aligned(float* A, int n) {
    // AVX aligned：先处理到 32B 对齐，再用 aligned load/store。
    constexpr size_t ALIGN = 32;
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        __m256 v_inv = _mm256_set1_ps(inv_pvt);

        int j = k + 1;
        while (j < n && !is_aligned(pvt + j, ALIGN)) {
            pvt[j] *= inv_pvt;
            ++j;
        }
        for (; j + 8 <= n; j += 8) {
            __m256 v = _mm256_load_ps(pvt + j);
            v = _mm256_mul_ps(v, v_inv);
            _mm256_store_ps(pvt + j, v);
        }
        for (; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            __m256 v_c = _mm256_set1_ps(coeff);

            j = k + 1;
            if (can_align_pair(row + j, pvt + j, ALIGN)) {
                while (j < n && (!is_aligned(row + j, ALIGN) || !is_aligned(pvt + j, ALIGN))) {
                    row[j] -= coeff * pvt[j];
                    ++j;
                }
                for (; j + 8 <= n; j += 8) {
                    __m256 v_pvt = _mm256_load_ps(pvt + j);
                    __m256 v_row = _mm256_load_ps(row + j);
                    v_row = avx_row_minus_coeff_pvt(v_row, v_c, v_pvt);
                    _mm256_store_ps(row + j, v_row);
                }
            } else {
                // 两行对不齐时，用 loadu 保底。
                for (; j + 8 <= n; j += 8) {
                    __m256 v_pvt = _mm256_loadu_ps(pvt + j);
                    __m256 v_row = _mm256_loadu_ps(row + j);
                    v_row = avx_row_minus_coeff_pvt(v_row, v_c, v_pvt);
                    _mm256_storeu_ps(row + j, v_row);
                }
            }
            for (; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}

static void gauss_cache_avx(float* A, int n) {
    // Cache + AVX：系数先缓存，行更新用 AVX。
    float* buf = vec_alloc(n);
    if (!buf) return;

    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        __m256 v_inv = _mm256_set1_ps(inv_pvt);

        int j = k + 1;
        for (; j + 8 <= n; j += 8) {
            __m256 v = _mm256_loadu_ps(pvt + j);
            v = _mm256_mul_ps(v, v_inv);
            _mm256_storeu_ps(pvt + j, v);
        }
        for (; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            buf[i] = A[static_cast<size_t>(i) * n + k];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }

        for (int i = k + 1; i < n; ++i) {
            if (i + 1 < n) {
                __builtin_prefetch(&A[static_cast<size_t>(i + 1) * n + k + 1], 1, 1);
            }
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = buf[i];
            __m256 v_c = _mm256_set1_ps(coeff);

            j = k + 1;
            for (; j + 8 <= n; j += 8) {
                __m256 v_pvt = _mm256_loadu_ps(pvt + j);
                __m256 v_row = _mm256_loadu_ps(row + j);
                v_row = avx_row_minus_coeff_pvt(v_row, v_c, v_pvt);
                _mm256_storeu_ps(row + j, v_row);
            }
            for (; j < n; ++j) row[j] -= coeff * pvt[j];
        }
    }

    aligned_free_float(buf);
}

static void gauss_avx_div_only(float* A, int n) {
    // div_only：只把主元行归一化做成 AVX。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        __m256 v_inv = _mm256_set1_ps(inv_pvt);

        int j = k + 1;
        for (; j + 8 <= n; j += 8) {
            __m256 v = _mm256_loadu_ps(pvt + j);
            v = _mm256_mul_ps(v, v_inv);
            _mm256_storeu_ps(pvt + j, v);
        }
        for (; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        // 消元保持标量，方便单独对比归一化部分。
        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            for (int jj = k + 1; jj < n; ++jj) row[jj] -= coeff * pvt[jj];
            row[k] = 0.0f;
        }
    }
}

static void gauss_avx_elim_only(float* A, int n) {
    // elim_only：归一化保持标量，只向量化消元。
    for (int k = 0; k < n; ++k) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];

        // 归一化保持标量，方便单独对比消元部分。
        for (int j = k + 1; j < n; ++j) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; ++i) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            __m256 v_c = _mm256_set1_ps(coeff);

            int j = k + 1;
            for (; j + 8 <= n; j += 8) {
                __m256 v_pvt = _mm256_loadu_ps(pvt + j);
                __m256 v_row = _mm256_loadu_ps(row + j);
                v_row = avx_row_minus_coeff_pvt(v_row, v_c, v_pvt);
                _mm256_storeu_ps(row + j, v_row);
            }
            for (; j < n; ++j) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}
#endif

// ------------------------------------------------------------
// 计时框架
// ------------------------------------------------------------

using Kernel = void(*)(float*, int);

static int repeats_for_size(int n) {
    if (n <= 128) return 101;
    if (n <= 256) return 51;
    if (n <= 512) return 21;
    if (n <= 1024) return 5;
    return 3;
}

// 每个版本先 warmup，再计时 repeats 次，取中位数。
static double run_kernel_median(Kernel fn, const float* base, float* work, int n, int repeats) {
    const size_t bytes = static_cast<size_t>(n) * n * sizeof(float);
    // warmup 不计入结果。
    std::memcpy(work, base, bytes);
    fn(work, n);

    std::vector<double> samples;
    samples.reserve(repeats);
    for (int r = 0; r < repeats; ++r) {
        std::memcpy(work, base, bytes);
        auto t0 = timing_detail::now();
        fn(work, n);
        auto t1 = timing_detail::now();
        samples.push_back(timing_detail::ms_between(t0, t1));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static double run_kernel_median_unaligned(Kernel fn, const float* base, UnalignedMat work, int n, int repeats) {
    const size_t bytes = static_cast<size_t>(n) * n * sizeof(float);
    std::memcpy(work.ptr, base, bytes);
    fn(work.ptr, n);

    std::vector<double> samples;
    samples.reserve(repeats);
    for (int r = 0; r < repeats; ++r) {
        std::memcpy(work.ptr, base, bytes);
        auto t0 = timing_detail::now();
        fn(work.ptr, n);
        auto t1 = timing_detail::now();
        samples.push_back(timing_detail::ms_between(t0, t1));
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

static void print_result(int n, const char* name, double ms, double base_ms, bool ok) {
    double speedup = (ms > 0.0 && base_ms > 0.0) ? (base_ms / ms) : 0.0;
    std::printf("%d,%s,%.3f,%.3f,%s\n", n, name, ms, speedup, ok ? "PASS" : "FAIL");
}

struct KernelEntry {
    const char* name;
    Kernel fn;
};

static const KernelEntry* find_kernel_entry(const char* name) {
    static const KernelEntry entries[] = {
        {"serial_baseline", gauss_serial},
        {"serial", gauss_serial},
        {"scalar_no_vectorize", gauss_scalar_only},
        {"scalar_only", gauss_scalar_only},
        {"auto_plain", gauss_auto_plain},
        {"auto_restrict", gauss_auto_restrict},
        {"auto_ivdep", gauss_auto_ivdep},
        {"cache_opt", gauss_cache_opt},
#if defined(__SSE__)
        {"sse_loadu", gauss_sse_loadu},
        {"sse_aligned_load", gauss_sse_aligned},
        {"sse_aligned", gauss_sse_aligned},
#endif
#if defined(__AVX__)
        {"avx_loadu", gauss_avx_loadu},
        {"avx_aligned_load", gauss_avx_aligned},
        {"avx_aligned", gauss_avx_aligned},
        {"cache_avx", gauss_cache_avx},
        {"avx_div_only", gauss_avx_div_only},
        {"avx_elim_only", gauss_avx_elim_only},
#endif
    };

    for (const auto& entry : entries) {
        if (std::strcmp(name, entry.name) == 0) return &entry;
    }
    return nullptr;
}

static bool is_positive_int_arg(const char* s) {
    if (!s || *s == '\0') return false;
    for (const char* p = s; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
    }
    return std::atoi(s) > 0;
}

static void print_single_usage() {
    std::fprintf(stderr, "single-version usage: ./main_x86_simd.exe <size> <version> [--check]\n");
    std::fprintf(stderr, "examples: ./main_x86_simd.exe 1024 scalar_only\n");
    std::fprintf(stderr, "          ./main_x86_simd.exe 1024 avx_elim_only --check\n");
}

static int run_single_version(int n, const char* version, bool check) {
    const KernelEntry* entry = find_kernel_entry(version);
    if (!entry) {
        std::fprintf(stderr, "unknown version: %s\n", version);
        print_single_usage();
        return 1;
    }

    int repeats = repeats_for_size(n);

    float* base = mat_alloc(n);
    float* work = mat_alloc(n);
    if (!base || !work) {
        std::fprintf(stderr, "memory allocation failed for n=%d\n", n);
        std::exit(1);
    }

    mat_init(base, n);

    double base_ms = 0.0;
    bool ok = true;
    float* ref = nullptr;
    if (check) {
        ref = mat_alloc(n);
        if (!ref) {
            std::fprintf(stderr, "memory allocation failed for n=%d\n", n);
            std::exit(1);
        }
        base_ms = run_kernel_median(gauss_serial, base, ref, n, repeats);
    }

    double ms = run_kernel_median(entry->fn, base, work, n, repeats);
    if (check) ok = mat_check_close(work, ref, n);

    std::printf("size,version,time_ms,speedup,correctness\n");
    if (check) {
        print_result(n, entry->name, ms, base_ms, ok);
    } else {
        std::printf("%d,%s,%.3f,%.3f,%s\n", n, entry->name, ms, 0.0, "SKIP");
    }

    if (ref) aligned_free_float(ref);
    aligned_free_float(base);
    aligned_free_float(work);
    return ok ? 0 : 2;
}

static void run_one_size(int n) {
    int repeats = repeats_for_size(n);

    float* base = mat_alloc(n);
    float* ref = mat_alloc(n);
    float* work = mat_alloc(n);
    if (!base || !ref || !work) {
        std::fprintf(stderr, "memory allocation failed for n=%d\n", n);
        std::exit(1);
    }

    mat_init(base, n);

    // 串行结果作为正确性参考，也作为加速比基准。
    double serial_ms = run_kernel_median(gauss_serial, base, ref, n, repeats);
    print_result(n, "serial_baseline", serial_ms, serial_ms, true);

    auto run_and_print = [&](const char* name, Kernel fn) {
        double ms = run_kernel_median(fn, base, work, n, repeats);
        bool ok = mat_check_close(work, ref, n);
        print_result(n, name, ms, serial_ms, ok);
    };

    run_and_print("scalar_no_vectorize", gauss_scalar_only);
    run_and_print("auto_plain", gauss_auto_plain);
    run_and_print("auto_restrict", gauss_auto_restrict);
    run_and_print("auto_ivdep", gauss_auto_ivdep);
    run_and_print("cache_opt", gauss_cache_opt);

#if defined(__SSE__)
    run_and_print("sse_loadu", gauss_sse_loadu);
    run_and_print("sse_aligned_load", gauss_sse_aligned);
#else
    std::fprintf(stderr, "SSE not enabled at compile time.\n");
#endif

#if defined(__AVX__)
    run_and_print("avx_loadu", gauss_avx_loadu);
    run_and_print("avx_aligned_load", gauss_avx_aligned);
    run_and_print("cache_avx", gauss_cache_avx);
    run_and_print("avx_div_only", gauss_avx_div_only);
    run_and_print("avx_elim_only", gauss_avx_elim_only);

    // 单独测一次强制未对齐的 loadu 情况。
    UnalignedMat uw = mat_alloc_forced_unaligned(n);
    if (!uw.ptr) {
        std::fprintf(stderr, "forced unaligned allocation failed for n=%d\n", n);
        std::exit(1);
    }
    double ms = run_kernel_median_unaligned(gauss_avx_loadu, base, uw, n, repeats);
    bool ok = mat_check_close(uw.ptr, ref, n);
    std::fprintf(stderr, "[info] n=%d forced_unaligned ptr offset mod 32 = %d bytes\n",
                 n, static_cast<int>(reinterpret_cast<uintptr_t>(uw.ptr) & 31u));
    print_result(n, "avx_forced_unaligned", ms, serial_ms, ok);
    mat_free_forced_unaligned(uw);
#else
    std::fprintf(stderr, "AVX not enabled at compile time; AVX versions skipped.\n");
#endif

    aligned_free_float(base);
    aligned_free_float(ref);
    aligned_free_float(work);
}

int main(int argc, char** argv) {
    // CSV 可以直接重定向保存。
    // ./main_x86_simd [sizes...] > results.csv 2>run.log
    if (argc >= 3 && is_positive_int_arg(argv[1]) && !is_positive_int_arg(argv[2])) {
        bool check = false;
        for (int i = 3; i < argc; ++i) {
            if (std::strcmp(argv[i], "--check") == 0) {
                check = true;
            } else {
                print_single_usage();
                return 1;
            }
        }
        return run_single_version(std::atoi(argv[1]), argv[2], check);
    }

    std::vector<int> sizes;
    if (argc > 1) {
        for (int i = 1; i < argc; ++i) {
            int n = std::atoi(argv[i]);
            if (n > 0) sizes.push_back(n);
        }
    } else {
        sizes = {128, 256, 384, 512, 768, 1024, 1536, 2048};
    }

    std::printf("size,version,time_ms,speedup,correctness\n");
    for (int n : sizes) {
        run_one_size(n);
    }
    return 0;
}
