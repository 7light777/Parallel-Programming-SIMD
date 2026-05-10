
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <vector>
#include <string>
#include <functional>

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif

// 分配 n×n 矩阵内存，行优先存储，32字节对齐，满足NEON 16字节对齐，
float* mat_alloc(int n) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 32, static_cast<size_t>(n) * n * sizeof(float)) != 0) {
        return nullptr;
    }
    return static_cast<float*>(ptr);
}

void mat_free(float* A) {
    free(A);
}

// 分配长度为 n 的一维向量缓冲区。注意：Cache优化中的 buf 只需要 n 个 float，
// 不能复用 mat_alloc(n)，否则会误分配 n×n 个 float，影响内存占用和计时结果。
float* vec_alloc(int n) {
    void* ptr = nullptr;
    if (posix_memalign(&ptr, 32, static_cast<size_t>(n) * sizeof(float)) != 0) {
        return nullptr;
    }
    return static_cast<float*>(ptr);
}

void vec_free(float* v) {
    free(v);
}

static inline bool is_aligned_16(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & static_cast<uintptr_t>(15)) == 0;
}

static inline bool is_aligned_32(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & static_cast<uintptr_t>(31)) == 0;
}

// 制造未对齐矩阵：先按 32 字节边界对齐，再偏移 4 字节。

struct ForcedUnalignedMat {
    void* raw;
    float* ptr;
};

static ForcedUnalignedMat mat_alloc_forced_unaligned(int n) {
    size_t bytes = static_cast<size_t>(n) * n * sizeof(float);
    void* raw = malloc(bytes + 64);
    if (!raw) return {nullptr, nullptr};

    uintptr_t base = reinterpret_cast<uintptr_t>(raw);
    uintptr_t aligned32 = (base + 31) & ~static_cast<uintptr_t>(31);

    // 偏移一个 float，使地址既不是16字节对齐，也不是32字节对齐。
    float* ptr = reinterpret_cast<float*>(aligned32 + sizeof(float));
    return {raw, ptr};
}

static void mat_free_forced_unaligned(ForcedUnalignedMat m) {
    free(m.raw);
}

void mat_copy(float* dst, const float* src, int n) {
    memcpy(dst, src, static_cast<size_t>(n) * n * sizeof(float));
}

// 构造测试矩阵：先生成对角占优上三角阵，再做行加变换使其稠密
// 保证矩阵满秩且无零主元，适合无选主元高斯消去
void mat_init(float* A, int n, unsigned seed = 42) {
    srand(seed);
    for (int r = 0; r < n; r++) {
        for (int c = 0; c < n; c++) A[static_cast<size_t>(r) * n + c] = 0.0f;
        A[static_cast<size_t>(r) * n + r] = static_cast<float>(n);  // 对角元设为n，保证对角占优
        for (int c = r + 1; c < n; c++)
            A[static_cast<size_t>(r) * n + c] = static_cast<float>(rand() % 10 + 1);
    }
    // 行加变换：每行累加前面所有行，矩阵变稠密但满秩性质不变
    for (int k = 0; k < n; k++)
        for (int i = k + 1; i < n; i++)
            for (int c = 0; c < n; c++)
                A[static_cast<size_t>(i) * n + c] += A[static_cast<size_t>(k) * n + c];
}

bool mat_check(const float* ref, const float* tgt, int n, float tol = 1e-3f) {
    const int total = n * n;
    for (int idx = 0; idx < total; idx++) {
        float absDiff = fabsf(ref[idx] - tgt[idx]);
        float base    = fabsf(ref[idx]);
        float relDiff = (base > 1e-6f) ? absDiff / base : absDiff;
        if (absDiff > tol && relDiff > tol) return false;
    }
    return true;
}

inline double wall_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(
        high_resolution_clock::now().time_since_epoch()).count();
}


// 串行基准版本，用乘倒数代替除法以减少浮点除法次数
void gauss_serial(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float inv_pvt = 1.0f / A[static_cast<size_t>(k) * n + k];
        for (int j = k + 1; j < n; j++)
            A[static_cast<size_t>(k) * n + j] *= inv_pvt;
        A[static_cast<size_t>(k) * n + k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            float mul = A[static_cast<size_t>(i) * n + k];
            for (int j = k + 1; j < n; j++)
                A[static_cast<size_t>(i) * n + j] -= mul * A[static_cast<size_t>(k) * n + j];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }
    }
}

// 禁用编译器自动向量化，用于和串行版对比
// 差值反映编译器隐式SIMD优化的贡献
__attribute__((optimize("no-tree-vectorize")))
void gauss_scalar_only(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float inv_pvt = 1.0f / A[static_cast<size_t>(k) * n + k];
        for (int j = k + 1; j < n; j++)
            A[static_cast<size_t>(k) * n + j] *= inv_pvt;
        A[static_cast<size_t>(k) * n + k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            float mul = A[static_cast<size_t>(i) * n + k];
            for (int j = k + 1; j < n; j++)
                A[static_cast<size_t>(i) * n + j] -= mul * A[static_cast<size_t>(k) * n + j];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }
    }
}

// 普通写法，允许编译器自动向量化
void gauss_auto_plain(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float inv_pvt = 1.0f / A[static_cast<size_t>(k) * n + k];
        for (int j = k + 1; j < n; j++)
            A[static_cast<size_t>(k) * n + j] *= inv_pvt;
        A[static_cast<size_t>(k) * n + k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            float mul = A[static_cast<size_t>(i) * n + k];
            for (int j = k + 1; j < n; j++)
                A[static_cast<size_t>(i) * n + j] -= mul * A[static_cast<size_t>(k) * n + j];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }
    }
}

// __restrict__ 声明指针无别名，消除编译器的保守内存依赖假设，有助于向量化
void gauss_auto_restrict(float* __restrict__ A, int n) {
    for (int k = 0; k < n; k++) {
        float inv_pvt = 1.0f / A[static_cast<size_t>(k) * n + k];
        for (int j = k + 1; j < n; j++)
            A[static_cast<size_t>(k) * n + j] *= inv_pvt;
        A[static_cast<size_t>(k) * n + k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            float mul = A[static_cast<size_t>(i) * n + k];
            for (int j = k + 1; j < n; j++)
                A[static_cast<size_t>(i) * n + j] -= mul * A[static_cast<size_t>(k) * n + j];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }
    }
}

// #pragma GCC ivdep 提示编译器忽略循环间假依赖，强制自动向量化
void gauss_auto_pragma(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float inv_pvt = 1.0f / A[static_cast<size_t>(k) * n + k];
#pragma GCC ivdep
        for (int j = k + 1; j < n; j++)
            A[static_cast<size_t>(k) * n + j] *= inv_pvt;
        A[static_cast<size_t>(k) * n + k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            float mul = A[static_cast<size_t>(i) * n + k];
#pragma GCC ivdep
            for (int j = k + 1; j < n; j++)
                A[static_cast<size_t>(i) * n + j] -= mul * A[static_cast<size_t>(k) * n + j];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }
    }
}

// Cache优化版本：消元时访问第k列步长为n，易产生cache miss
// 提前将第k列系数收集到连续数组buf，内层循环改为顺序访问
void gauss_cache_opt(float* A, int n) {
    float* buf = vec_alloc(n);  // 只分配 n 个 float 的消元系数缓冲区
    if (!buf) return;

    for (int k = 0; k < n; k++) {
        float inv_pvt = 1.0f / A[static_cast<size_t>(k) * n + k];
        for (int j = k + 1; j < n; j++)
            A[static_cast<size_t>(k) * n + j] *= inv_pvt;
        A[static_cast<size_t>(k) * n + k] = 1.0f;

        // 收集第k列消元系数到buf，同时将原列清零
        for (int i = k + 1; i < n; i++) {
            buf[i] = A[static_cast<size_t>(i) * n + k];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }

        for (int i = k + 1; i < n; i++) {
            if (i + 1 < n) __builtin_prefetch(&A[static_cast<size_t>(i + 1) * n + k + 1], 1, 1);
            float f = buf[i];
#pragma GCC ivdep
            for (int j = k + 1; j < n; j++)
                A[static_cast<size_t>(i) * n + j] -= f * A[static_cast<size_t>(k) * n + j];
        }
    }

    vec_free(buf);
}


// 手写NEON intrinsics版本，每次处理4个float
// vld1q/vst1q负责读写，vmlsq_f32实现 row -= coeff * pvt
#if defined(__aarch64__) || defined(__ARM_NEON)
void gauss_neon_intrinsics(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        float32x4_t v_inv = vdupq_n_f32(inv_pvt);

        // 主元行归一化：4路NEON并行乘以inv_pvt
        int j = k + 1;
        for (; j + 4 <= n; j += 4) {
            float32x4_t v = vld1q_f32(pvt + j);
            v = vmulq_f32(v, v_inv);
            vst1q_f32(pvt + j, v);
        }
        for (; j < n; j++) {
            pvt[j] *= inv_pvt;
        }
        pvt[k] = 1.0f;

        // 消元阶段：对每行用NEON向量化计算 row[j] -= coeff * pvt[j]
        for (int i = k + 1; i < n; i++) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            float32x4_t v_coeff = vdupq_n_f32(coeff);

            j = k + 1;
            for (; j + 4 <= n; j += 4) {
                float32x4_t v_pvt = vld1q_f32(pvt + j);
                float32x4_t v_row = vld1q_f32(row + j);
                v_row = vmlsq_f32(v_row, v_coeff, v_pvt);  // row -= coeff * pvt
                vst1q_f32(row + j, v_row);
            }
            for (; j < n; j++) {
                row[j] -= coeff * pvt[j];
            }
            row[k] = 0.0f;
        }
    }
}
#endif

// Cache优化 + 手写NEON：先将第k列收集到buf，再用NEON向量化消元循环
#if defined(__aarch64__) || defined(__ARM_NEON)
void gauss_cache_neon(float* A, int n) {
    float* buf = vec_alloc(n);
    if (!buf) return;

    for (int k = 0; k < n; k++) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        float32x4_t v_inv = vdupq_n_f32(inv_pvt);

        int j = k + 1;
        for (; j + 4 <= n; j += 4) {
            float32x4_t v = vld1q_f32(pvt + j);
            v = vmulq_f32(v, v_inv);
            vst1q_f32(pvt + j, v);
        }
        for (; j < n; j++) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            buf[i] = A[static_cast<size_t>(i) * n + k];
            A[static_cast<size_t>(i) * n + k] = 0.0f;
        }

        for (int i = k + 1; i < n; i++) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = buf[i];
            float32x4_t v_coeff = vdupq_n_f32(coeff);

            j = k + 1;
            for (; j + 4 <= n; j += 4) {
                float32x4_t v_pvt = vld1q_f32(pvt + j);
                float32x4_t v_row = vld1q_f32(row + j);
                v_row = vmlsq_f32(v_row, v_coeff, v_pvt);
                vst1q_f32(row + j, v_row);
            }
            for (; j < n; j++) row[j] -= coeff * pvt[j];
        }
    }

    vec_free(buf);
}
#endif

// 循环对齐版NEON：标量peel到4元素边界，再做对齐SIMD，最后标量尾部
// 与 gauss_neon_intrinsics 对比，体现循环对齐对性能的影响
#if defined(__aarch64__) || defined(__ARM_NEON)
void gauss_neon_loop_aligned(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        float32x4_t v_inv = vdupq_n_f32(inv_pvt);

        int j = k + 1;
        // 标量 peel 到真实的 16 字节地址边界，而不是只判断 j % 4。
        while (j < n && !is_aligned_16(pvt + j)) {
            pvt[j] *= inv_pvt;
            j++;
        }
        for (; j + 4 <= n; j += 4) {
            vst1q_f32(pvt + j, vmulq_f32(vld1q_f32(pvt + j), v_inv));
        }
        for (; j < n; j++) pvt[j] *= inv_pvt;  // 尾部
        pvt[k] = 1.0f;

        for (int i = k + 1; i < n; i++) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            float32x4_t v_c = vdupq_n_f32(coeff);
            j = k + 1;

            // 消元阶段同时读取 pvt+j 和 row+j。为保证“循环对齐版”含义严格，
            // peel 到两个地址都满足 16 字节对齐；若当前规模下二者无法同时对齐，则退化为标量。
            while (j < n && (!is_aligned_16(row + j) || !is_aligned_16(pvt + j))) {
                row[j] -= coeff * pvt[j];
                j++;
            }
            if (j + 4 <= n && is_aligned_16(row + j) && is_aligned_16(pvt + j)) {
                for (; j + 4 <= n; j += 4) {
                    vst1q_f32(row + j, vmlsq_f32(vld1q_f32(row + j), v_c, vld1q_f32(pvt + j)));
                }
            }
            for (; j < n; j++) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}
#endif

// 仅除法步骤用NEON，消元步骤保持标量，用于分析两部分各自贡献
#if defined(__aarch64__) || defined(__ARM_NEON)
void gauss_neon_div_only(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        float32x4_t v_inv = vdupq_n_f32(inv_pvt);
        int j = k + 1;
        for (; j + 4 <= n; j += 4) {
            float32x4_t v = vld1q_f32(pvt + j);
            vst1q_f32(pvt + j, vmulq_f32(v, v_inv));
        }
        for (; j < n; j++) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        // 消元部分保持标量
        for (int i = k + 1; i < n; i++) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            for (int jj = k + 1; jj < n; jj++)
                row[jj] -= coeff * pvt[jj];
            row[k] = 0.0f;
        }
    }
}
#endif

// 仅消元步骤用NEON，除法步骤保持标量
#if defined(__aarch64__) || defined(__ARM_NEON)
void gauss_neon_elim_only(float* A, int n) {
    for (int k = 0; k < n; k++) {
        float* pvt = A + static_cast<size_t>(k) * n;
        float inv_pvt = 1.0f / pvt[k];
        // 除法部分保持标量
        for (int j = k + 1; j < n; j++) pvt[j] *= inv_pvt;
        pvt[k] = 1.0f;

        // NEON向量化消元
        for (int i = k + 1; i < n; i++) {
            float* row = A + static_cast<size_t>(i) * n;
            float coeff = row[k];
            float32x4_t v_coeff = vdupq_n_f32(coeff);
            int j = k + 1;
            for (; j + 4 <= n; j += 4) {
                float32x4_t v_row = vld1q_f32(row + j);
                float32x4_t v_pvt = vld1q_f32(pvt + j);
                vst1q_f32(row + j, vmlsq_f32(v_row, v_coeff, v_pvt));
            }
            for (; j < n; j++) row[j] -= coeff * pvt[j];
            row[k] = 0.0f;
        }
    }
}
#endif

// 未对齐内存实验使用 mat_alloc_forced_unaligned()，而不是普通 malloc。

static double timed_run(
    std::function<void(float*, int)> fn,
    const float* orig, const float* ref,
    int n, int reps, bool& ok)
{
    float* work = mat_alloc(n);
    if (!work) {
        ok = false;
        return 0.0;
    }

    double elapsed = 0.0;
    for (int r = 0; r < reps; r++) {
        mat_copy(work, orig, n);
        double t0 = wall_ms();
        fn(work, n);
        elapsed += wall_ms() - t0;
    }

    ok = mat_check(ref, work, n);
    mat_free(work);
    return elapsed / reps;
}

static void print_sep(int w) {
    for (int i = 0; i < w; i++) putchar('-');
    putchar('\n');
}

static void run_size(int n, FILE* csv) {
    int reps = (n <= 512) ? 6 : (n <= 2048) ? 3 : 1;

    printf("\n《 N = %-4d  重复 %d 轮 》\n", n, reps);
    printf("  %-26s  %10s  %9s  %s\n", "版本", "耗时(ms)", "加速比", "结果");
    print_sep(62);

    float* orig = mat_alloc(n);
    float* ref  = mat_alloc(n);
    if (!orig || !ref) {
        fprintf(stderr, "内存分配失败: n=%d\n", n);
        mat_free(orig);
        mat_free(ref);
        return;
    }

    mat_init(orig, n);
    mat_copy(ref, orig, n);

    double t_ref = 0.0;
    {
        double t0 = wall_ms();
        gauss_serial(ref, n);
        t_ref = wall_ms() - t0;

        for (int r = 1; r < reps; r++) {
            float* tmp = mat_alloc(n);
            if (!tmp) continue;
            mat_copy(tmp, orig, n);
            double t1 = wall_ms();
            gauss_serial(tmp, n);
            t_ref += wall_ms() - t1;
            mat_free(tmp);
        }
        t_ref /= reps;
    }

    printf("  %-26s  %10.3f  %9.2fx  PASS(基准)\n", "串行基准", t_ref, 1.0);
    if (csv) fprintf(csv, "%d,串行基准,%.3f,1.000,PASS\n", n, t_ref);

#define BENCH(label, fn_call)                                           \
    do {                                                                \
        bool  _ok  = false;                                             \
        double _ms = timed_run((fn_call), orig, ref, n, reps, _ok);     \
        const char* _st = _ok ? "PASS" : "FAIL";                       \
        if (_ms > 1e-9)                                                 \
            printf("  %-26s  %10.3f  %9.2fx  %s\n",                    \
                   (label), _ms, t_ref / _ms, _st);                    \
        else                                                            \
            printf("  %-26s  %10.3f  %9s  %s\n",                       \
                   (label), _ms, "<0.001ms", _st);                    \
        if (csv) fprintf(csv, "%d,%s,%.3f,%.3f,%s\n",                  \
                n, (label), _ms, (_ms > 1e-9 ? t_ref / _ms : 0.0), _st);\
    } while (0)

    BENCH("纯标量(禁向量化)",    gauss_scalar_only);
    BENCH("自动向量化-普通",     gauss_auto_plain);
    BENCH("自动向量化-restrict", gauss_auto_restrict);
    BENCH("自动向量化-ivdep",    gauss_auto_pragma);
    BENCH("Cache优化",            gauss_cache_opt);

#if defined(__aarch64__) || defined(__ARM_NEON)
    BENCH("手写NEON",              gauss_neon_intrinsics);
    BENCH("手写NEON(循环对齐)",    gauss_neon_loop_aligned);
    BENCH("Cache+手写NEON",        gauss_cache_neon);
    BENCH("NEON-仅除法",           gauss_neon_div_only);
    BENCH("NEON-仅消元",           gauss_neon_elim_only);
#endif

#undef BENCH

    // 对齐 vs 未对齐内存访问性能对比
#if defined(__aarch64__) || defined(__ARM_NEON)
    {
        // 用“强制未对齐”内存跑手写NEON，与默认32字节对齐版对比。
        ForcedUnalignedMat uorig = mat_alloc_forced_unaligned(n);
        ForcedUnalignedMat uref  = mat_alloc_forced_unaligned(n);
        if (uorig.ptr && uref.ptr) {
            memcpy(uorig.ptr, orig, static_cast<size_t>(n) * n * sizeof(float));
            memcpy(uref.ptr,  orig, static_cast<size_t>(n) * n * sizeof(float));
            gauss_serial(uref.ptr, n);

            // 先做一次正确性验证，并在输出中标明真实地址是否未对齐。
            ForcedUnalignedMat ucheck = mat_alloc_forced_unaligned(n);
            bool uok = false;
            if (ucheck.ptr) {
                memcpy(ucheck.ptr, uorig.ptr, static_cast<size_t>(n) * n * sizeof(float));
                gauss_neon_intrinsics(ucheck.ptr, n);
                uok = mat_check(uref.ptr, ucheck.ptr, n);
                mat_free_forced_unaligned(ucheck);
            }

            double uelapsed = 0.0;
            int done = 0;
            for (int r = 0; r < reps; r++) {
                ForcedUnalignedMat utmp = mat_alloc_forced_unaligned(n);
                if (!utmp.ptr) continue;
                memcpy(utmp.ptr, uorig.ptr, static_cast<size_t>(n) * n * sizeof(float));
                double t0 = wall_ms();
                gauss_neon_intrinsics(utmp.ptr, n);
                uelapsed += wall_ms() - t0;
                done++;
                mat_free_forced_unaligned(utmp);
            }
            if (done > 0) uelapsed /= done;

            const bool really_unaligned = !is_aligned_16(uorig.ptr) && !is_aligned_32(uorig.ptr);
            printf("  %-26s  %10.3f  %9.2fx  %s%s\n",
                   "手写NEON(强制未对齐)", uelapsed,
                   (uelapsed > 1e-9 ? t_ref / uelapsed : 0.0),
                   uok ? "PASS" : "FAIL",
                   really_unaligned ? "" : "(地址仍对齐)");
            if (csv) fprintf(csv, "%d,手写NEON(强制未对齐),%.3f,%.3f,%s\n",
                    n, uelapsed, (uelapsed > 1e-9 ? t_ref / uelapsed : 0.0), uok ? "PASS" : "FAIL");
        }
        mat_free_forced_unaligned(uorig);
        mat_free_forced_unaligned(uref);
    }
#endif

    mat_free(orig);
    mat_free(ref);
}

int main(int argc, char* argv[]) {
    std::vector<int> sizes;
    for (int i = 1; i < argc; i++) {
        int s = atoi(argv[i]);
        if (s > 0) sizes.push_back(s);
    }

    if (sizes.empty())
        sizes = {128, 256, 384, 512, 768, 1024, 1536, 2048};

    FILE* csv = fopen("files/gauss_results_4.csv", "w");
    if (!csv) csv = fopen("gauss_results.csv", "w");  
    if (csv) fprintf(csv, "规模,版本,耗时ms,加速比,正确性\n");

    printf("高斯消去 ARM SIMD/自动向量化/Cache 优化对比测试\n");
    printf("测试规模:");
    for (int s : sizes) printf(" %d", s);
    printf("\n");

    for (int n : sizes)
        run_size(n, csv);

    if (csv) {
        fclose(csv);
        printf("\n结果已写入 CSV 文件\n");
    }
    return 0;
}
