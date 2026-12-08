#include <immintrin.h>
#include <omp.h>

// Fixed replay ABI. The caller validates the 128 distinct IDs and buffer shapes.
extern "C" __declspec(dllexport) int plan(const int* blocks, bool join,
                                          long long* indices, int* spans) {
    bool mask[256] = {};
    for (int b = 0; b < 128; ++b) mask[blocks[b]] = true;
    int count = 0, packed = 0;
    for (int row = 0; row < 64; ++row) {
        for (int col = 0; col < 16;) {
            if (!mask[(row / 4) * 16 + col]) { ++col; continue; }
            const int first = col++;
            while (join && col < 16 && mask[(row / 4) * 16 + col]) ++col;
            const int source = row * 64 + first * 4, length = (col - first) * 4;
            spans[3 * count] = source;
            spans[3 * count + 1] = packed;
            spans[3 * count + 2] = length;
            ++count;
            for (int k = 0; k < length; ++k) indices[packed++] = source + k;
        }
    }
    return count;
}

template<int Rows, bool FixedFour = false>
int conditional_pv(const float* prob, int stride, const float* values,
                   const int* spans, int count, float* output) {
    int team = 0;
    #pragma omp parallel num_threads(4)
    {
        #pragma omp single nowait
        team = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (int query = 0; query < 4096; query += Rows) {
            for (int channel = 0; channel < 256; channel += 16) {
                __m256 low[Rows], high[Rows];
                for (int r = 0; r < Rows; ++r) low[r] = high[r] = _mm256_setzero_ps();
                for (int segment = 0; segment < count; ++segment) {
                    const int* span = spans + 3 * segment;
                    const int length = FixedFour ? 4 : span[2];
                    for (int k = 0; k < length; ++k) {
                        const float* v = values + (span[0] + k) * 256 + channel;
                        const __m256 a = _mm256_loadu_ps(v), b = _mm256_loadu_ps(v + 8);
                        for (int r = 0; r < Rows; ++r) {
                            const __m256 p = _mm256_set1_ps(prob[(query + r) * stride + span[1] + k]);
                            low[r] = _mm256_fmadd_ps(p, a, low[r]);
                            high[r] = _mm256_fmadd_ps(p, b, high[r]);
                        }
                    }
                }
                for (int r = 0; r < Rows; ++r) {
                    float* dest = output + (query + r) * 256 + channel;
                    _mm256_storeu_ps(dest, low[r]);
                    _mm256_storeu_ps(dest + 8, high[r]);
                }
            }
        }
    }
    return team;
}

extern "C" __declspec(dllexport) int pv_fixed4(const float* p, int stride, const float* v,
                                               const int* spans, int count, float* out) {
    return conditional_pv<4, true>(p, stride, v, spans, count, out);
}

extern "C" __declspec(dllexport) int pv(int rows, const float* p, int stride,
                                        const float* v, const int* spans, int count,
                                        float* out) {
    return rows == 4 ? conditional_pv<4>(p, stride, v, spans, count, out)
                     : conditional_pv<1>(p, stride, v, spans, count, out);
}

