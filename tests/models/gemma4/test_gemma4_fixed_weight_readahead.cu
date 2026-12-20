// Test-only L2 read-ahead kernel for the fixed projection-weight probe (2026-12-14). This is the
// competitor's actual fetch form, not a prefetch hint: one 128-byte line per thread with a real
// `ld.global.cg.L2::256B` load and a data-dependent sink store, so kernel completion means the bytes
// were read. Grid share 4 of the multiprocessors, 128 threads, one line in flight per thread.
#include <cuda_runtime.h>

namespace {

__global__ void __launch_bounds__(128) l2_read_kernel(const unsigned char* base, unsigned long long lines,
                                                      unsigned* sink) {
    const unsigned long long stride =
        static_cast<unsigned long long>(gridDim.x) * static_cast<unsigned long long>(blockDim.x);
    unsigned acc = 0;
    for (unsigned long long line = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         line < lines; line += stride) {
        unsigned v;
        asm volatile("ld.global.cg.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(base + line * 128ULL));
        acc ^= v;
    }
    if (acc == 0x9E3779B9u) { *sink = acc; }
}

} // namespace

extern "C" cudaError_t fwra_read_l2(const void* base, unsigned long long bytes, int multiprocessors,
                                    unsigned* sink, cudaStream_t stream) {
    if (base == nullptr || bytes < 128) { return cudaSuccess; }
    const auto lines = (bytes + 127ULL) / 128ULL;
    const int blocks = (multiprocessors > 0 ? multiprocessors : 32) / 4;
    l2_read_kernel<<<(blocks > 0 ? blocks : 1), 128, 0, stream>>>(
        static_cast<const unsigned char*>(base), lines, sink);
    return cudaGetLastError();
}
