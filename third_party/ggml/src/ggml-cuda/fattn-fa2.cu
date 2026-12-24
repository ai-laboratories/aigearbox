/*
 * AIGearbox (GOLDEN-RULES/AIGEARBOX-FINAL step 7.5): FlashAttention 2's forward pass inside ggml, as stable-diffusion.cpp runs
 * it (src/core/cuda/cute_attention.cu at 0915ceb), which adapted it from FlashAttention v2.8.3, on NVIDIA's CuTe (CUTLASS 3.9.2,
 * BSD 3-Clause, third_party/cutlass). Changed for ggml: the keys and the values read where they lie, through their row, head and
 * batch strides (stable-diffusion.cpp packs them first when they are views), the output written as float straight into ggml's
 * [D, heads, rows, batch], chosen inside ggml's own choice of kernel (fattn.cu); the queries read as float, scaled and made half
 * precision on their way into shared memory (stable-diffusion.cpp does it as a pass of its own before the kernel: the same values),
 * the result rounded to half before it is widened, as stable-diffusion.cpp does.
 *
 * stable-diffusion.cpp:
 *
 * MIT License
 *
 * Copyright (c) 2023 leejet
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * FlashAttention, as stable-diffusion.cpp credits it:
 *
 * Adapted from FlashAttention v2.8.3:
 * https://github.com/Dao-AILab/flash-attention/tree/v2.8.3/csrc/flash_attn/src
 * Sources: kernel_traits.h, utils.h, softmax.h, flash_fwd_kernel.h.
 * Copyright (c) 2023-2024, Tri Dao.
 *
 * BSD 3-Clause License
 *
 * Copyright (c) 2022, the respective contributors, as shown by the AUTHORS file.
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * * Redistributions of source code must retain the above copyright notice, this
 *   list of conditions and the following disclaimer.
 *
 * * Redistributions in binary form must reproduce the above copyright notice,
 *   this list of conditions and the following disclaimer in the documentation
 *   and/or other materials provided with the distribution.
 *
 * * Neither the name of the copyright holder nor the names of its
 *   contributors may be used to endorse or promote products derived from
 *   this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
 * DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
 * SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 * CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
 * OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
#include <cute/tensor.hpp>
#include <cutlass/numeric_conversion.h>

#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "fattn-fa2.cuh"

namespace ggml_fa2 {
    using namespace cute;
    template <bool A_in_regs = false, bool B_in_regs = false, typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename Tensor4, typename TiledMma, typename TiledCopyA, typename TiledCopyB, typename ThrCopyA, typename ThrCopyB>
    __forceinline__ __device__ void gemm(Tensor0& acc, Tensor1& tCrA, Tensor2& tCrB, Tensor3 const& tCsA, Tensor4 const& tCsB, TiledMma tiled_mma, TiledCopyA smem_tiled_copy_A, TiledCopyB smem_tiled_copy_B, ThrCopyA smem_thr_copy_A, ThrCopyB smem_thr_copy_B) {
        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));
        Tensor tCrA_copy_view = smem_thr_copy_A.retile_D(tCrA);
        CUTE_STATIC_ASSERT_V(size<1>(tCsA) == size<1>(tCrA_copy_view));
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
        if (!A_in_regs) {
            cute::copy(smem_tiled_copy_A, tCsA(_, _, _0{}), tCrA_copy_view(_, _, _0{}));
        }
        if (!B_in_regs) {
            cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
        }
#pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (i < size<2>(tCrA) - 1) {
                if (!A_in_regs) {
                    cute::copy(smem_tiled_copy_A, tCsA(_, _, i + 1), tCrA_copy_view(_, _, i + 1));
                }
                if (!B_in_regs) {
                    cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
                }
            }
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
    }

    template <typename Tensor0, typename Tensor1, typename Tensor2, typename Tensor3, typename TiledMma, typename TiledCopy, typename ThrCopy>
    __forceinline__ __device__ void gemm_rs(Tensor0& acc, Tensor1& tCrA, Tensor2& tCrB, Tensor3 const& tCsB, TiledMma tiled_mma, TiledCopy smem_tiled_copy_B, ThrCopy smem_thr_copy_B) {
        CUTE_STATIC_ASSERT_V(size<1>(tCrA) == size<1>(acc));
        CUTE_STATIC_ASSERT_V(size<1>(tCrB) == size<2>(acc));
        CUTE_STATIC_ASSERT_V(size<2>(tCrA) == size<2>(tCrB));
        Tensor tCrB_copy_view = smem_thr_copy_B.retile_D(tCrB);
        CUTE_STATIC_ASSERT_V(size<1>(tCsB) == size<1>(tCrB_copy_view));
        cute::copy(smem_tiled_copy_B, tCsB(_, _, _0{}), tCrB_copy_view(_, _, _0{}));
#pragma unroll
        for (int i = 0; i < size<2>(tCrA); ++i) {
            if (i < size<2>(tCrA) - 1) {
                cute::copy(smem_tiled_copy_B, tCsB(_, _, i + 1), tCrB_copy_view(_, _, i + 1));
            }
            cute::gemm(tiled_mma, tCrA(_, _, i), tCrB(_, _, i), acc);
        }
    }

    template <typename Layout>
    __forceinline__ __device__ auto convert_layout_acc_rowcol(Layout acc_layout) {
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        auto l = logical_divide(acc_layout, Shape<_2>{});
        return make_layout(make_layout(get<0, 1>(l), get<1>(l)), make_layout(get<0, 0>(l), get<2>(l)));
    };

    template <typename MMA_traits, typename Layout>
    __forceinline__ __device__ auto convert_layout_acc_Aregs(Layout acc_layout) {
        using X = Underscore;
        static_assert(decltype(size<0>(acc_layout))::value == 4);
        static_assert(decltype(rank(acc_layout))::value == 3);
        constexpr int mma_shape_K = get<2>(typename MMA_traits::Shape_MNK{});
        static_assert(mma_shape_K == 8 || mma_shape_K == 16);
        if constexpr (mma_shape_K == 8) {
            return acc_layout;
        } else {
            auto l = logical_divide(acc_layout, Shape<X, X, _2>{});
            return make_layout(make_layout(get<0>(l), get<2, 0>(l)), get<1>(l), get<2, 1>(l));
        }
    };

    template <typename TensorT>
    __device__ __forceinline__ auto to_half(const TensorT& src) {
        constexpr int count = decltype(size(src))::value;
        auto dst            = make_tensor<cutlass::half_t>(src.layout());
        cutlass::NumericArrayConverter<cutlass::half_t, float, count> convert;
        *reinterpret_cast<cutlass::Array<cutlass::half_t, count>*>(dst.data()) =
            convert(*reinterpret_cast<const cutlass::Array<float, count>*>(src.data()));
        return dst;
    }

    template <bool Full, bool Clear, bool FullCols = true, typename Copy, typename Src, typename Dst, typename Id>
    __device__ __forceinline__ void copy_rows(Copy copier, const Src& src, Dst& dst, const Id& id, int rows, int cols = 0) {
#pragma unroll
        for (int m = 0; m < size<1>(src); ++m) {
#pragma unroll
            for (int k = 0; k < size<2>(src); ++k) {
                if ((Full || get<0>(id(0, m, k)) < rows) && (FullCols || get<1>(id(0, m, k)) < cols)) {
                    cute::copy(copier, src(_, m, k), dst(_, m, k));
                } else if constexpr (Clear) {
                    cute::clear(dst(_, m, k));
                }
            }
        }
    }

    template <int Rows, bool Masked = false>
    struct Softmax {
        decltype(make_tensor<float>(Shape<Int<Rows>>{})) maximum, sum;
        template <bool First, typename Scores, typename Output>
        __device__ __forceinline__ void update(Scores& acc_s, Output& acc_o) {
            auto scores = make_tensor(acc_s.data(), convert_layout_acc_rowcol(acc_s.layout()));
            auto output = make_tensor(acc_o.data(), convert_layout_acc_rowcol(acc_o.layout()));
#pragma unroll
            for (int m = 0; m < Rows; ++m) {
                const float old_max = First ? -INFINITY : maximum(m);
                float next_max      = First ? scores(m, 0) : fmaxf(old_max, scores(m, 0));
#pragma unroll
                for (int n = 1; n < size<1>(scores); ++n)
                    next_max = fmaxf(next_max, scores(m, n));
                next_max      = fmaxf(next_max, __shfl_xor_sync(0xffffffff, next_max, 2));
                next_max      = fmaxf(next_max, __shfl_xor_sync(0xffffffff, next_max, 1));
                maximum(m)    = next_max;
                float row_sum = 0.f;
                if constexpr (!First) {
                    row_sum = sum(m);
                    if (old_max != next_max) {
                        const float factor = exp2f((old_max - next_max) * 1.4426950408889634f);
                        row_sum *= factor;
#pragma unroll
                        for (int n = 0; n < size<1>(output); ++n)
                            output(m, n) *= factor;
                    }
                }
#pragma unroll
                for (int n = 0; n < size<1>(scores); ++n) {
                    const float safe_max = Masked && next_max == -INFINITY ? 0.f : next_max;
                    const float value    = exp2f(scores(m, n) * 1.4426950408889634f - safe_max * 1.4426950408889634f);
                    scores(m, n)         = value;
                    row_sum += value;
                }
                // Defer the four-lane sum reduction until the final output normalization.
                sum(m) = row_sum;
            }
        }
        template <typename Output>
        __device__ __forceinline__ void normalize(Output& acc_o) {
            auto output = make_tensor(acc_o.data(), convert_layout_acc_rowcol(acc_o.layout()));
#pragma unroll
            for (int m = 0; m < Rows; ++m) {
                float total = sum(m);
                total += __shfl_xor_sync(0xffffffff, total, 2);
                total += __shfl_xor_sync(0xffffffff, total, 1);
                const float inverse = Masked && total == 0.f ? 0.f : 1.f / total;
#pragma unroll
                for (int n = 0; n < size<1>(output); ++n)
                    output(m, n) *= inverse;
            }
        }
    };

    template <int BM, int BN, int D = 128, int Warps = 4>
    struct Traits {
        using Element                    = cutlass::half_t;
        static constexpr int Threads     = Warps * 32;
        using Mma                        = TiledMMA<MMA_Atom<SM80_16x8x16_F32F16F16F32_TN>,
                                                    Layout<Shape<Int<Warps>, _1, _1>>,
                                                    Tile<Int<16 * Warps>, _16, _16>>;
        static constexpr int SmemWidth   = D % 64 == 0 ? 64 : D % 32 == 0 ? 32
                                                                          : 16;
        static constexpr int SwizzleBits = SmemWidth == 64 ? 3 : SmemWidth == 32 ? 2
                                                                                 : 1;
        using SmemAtom                   = decltype(composition(Swizzle<SwizzleBits, 3, 3>{},
                                                                Layout<Shape<_8, Int<SmemWidth>>, Stride<Int<SmemWidth>, _1>>{}));
        using QLayout                    = decltype(tile_to_shape(SmemAtom{}, Shape<Int<BM>, Int<D>>{}));
        using KVLayout                   = decltype(tile_to_shape(SmemAtom{}, Shape<Int<BN>, Int<D>>{}));
        using VtLayout                   = decltype(composition(KVLayout{}, make_layout(Shape<Int<D>, Int<BN>>{}, GenRowMajor{})));
        using CopyAtom                   = Copy_Atom<SM75_U32x4_LDSM_N, Element>;
        using CopyAtomT                  = Copy_Atom<SM75_U16x8_LDSM_T, Element>;
        using GlobalLayout               = Layout<Shape<Int<Threads / (SmemWidth / 8)>, Int<SmemWidth / 8>>, Stride<Int<SmemWidth / 8>, _1>>;
        using GlobalCopy                 = decltype(make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEGLOBAL<cute::uint128_t>, Element>{},
                                                                    GlobalLayout{},
                                                                    Layout<Shape<_1, _8>>{}));
        using OutputCopy                 = decltype(make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{},
                                                                    GlobalLayout{},
                                                                    Layout<Shape<_1, _8>>{}));
        static constexpr int SharedBytes = (BM + 2 * BN) * D * sizeof(Element);
    };

    // every stride in elements: a row of D values, then the next row, head and batch; the queries float, scaled by q_scale
    struct Params {
        const float* q;
        const cutlass::half_t *k, *v;
        float* o;
        float q_scale;
        int nq, nk, heads, kv_heads, dim;
        int64_t q_row, q_head, q_batch;
        int64_t k_row, k_head, k_batch;
        int64_t v_row, v_head, v_batch;
        int64_t o_row, o_head, o_batch;
    };

    template <int BM, int BN, int D = 128, bool FullDim = true, int Warps = 4, bool QRegs = false>
    __global__ __launch_bounds__(Warps * 32) void kernel(const Params p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
        using T       = Traits<BM, BN, D, Warps>;
        using Element = typename T::Element;
        extern __shared__ char storage[];
        const int tid = threadIdx.x, m_block = blockIdx.x, batch = blockIdx.y, head = blockIdx.z;
        const int kv_head       = head / (p.heads / p.kv_heads);
        auto mK                 = make_tensor(make_gmem_ptr(p.k + batch * p.k_batch + kv_head * p.k_head), make_shape(p.nk, p.dim), make_stride(p.k_row, _1{}));
        auto mV                 = make_tensor(make_gmem_ptr(p.v + batch * p.v_batch + kv_head * p.v_head), make_shape(p.nk, p.dim), make_stride(p.v_row, _1{}));
        auto gK                 = local_tile(mK, Shape<Int<BN>, Int<D>>{}, make_coord(_, 0));
        auto gV                 = local_tile(mV, Shape<Int<BN>, Int<D>>{}, make_coord(_, 0));
        auto sQ                 = make_tensor(make_smem_ptr(reinterpret_cast<Element*>(storage)), typename T::QLayout{});
        auto sK                 = make_tensor(sQ.data() + size(sQ), typename T::KVLayout{});
        auto sV                 = make_tensor(sK.data() + size(sK), typename T::KVLayout{});
        auto sVt                = make_tensor(sV.data(), typename T::VtLayout{});
        auto sVplain            = make_tensor(sV.data().get(), get_nonswizzle_portion(typename T::VtLayout{}));
        typename T::GlobalCopy global_copy;
        auto thread_copy = global_copy.get_thread_slice(tid);
        auto tKgK        = thread_copy.partition_S(gK);
        auto tKsK        = thread_copy.partition_D(sK);
        auto tVgV        = thread_copy.partition_S(gV);
        auto tVsV        = thread_copy.partition_D(sV);
        auto tKVcKV      = thread_copy.partition_S(make_identity_tensor(Shape<Int<BN>, Int<D>>{}));
        typename T::Mma mma;
        auto thread_mma = mma.get_thread_slice(tid);
        auto rQ         = thread_mma.partition_fragment_A(sQ);
        auto rK         = thread_mma.partition_fragment_B(sK);
        auto rV         = thread_mma.partition_fragment_B(sVplain);
        auto acc_o      = partition_fragment_C(mma, Shape<Int<BM>, Int<D>>{});
        auto copyQ      = make_tiled_copy_A(typename T::CopyAtom{}, mma);
        auto copyK      = make_tiled_copy_B(typename T::CopyAtom{}, mma);
        auto copyV      = make_tiled_copy_B(typename T::CopyAtomT{}, mma);
        auto threadQ    = copyQ.get_thread_slice(tid);
        auto threadK    = copyK.get_thread_slice(tid);
        auto threadV    = copyV.get_thread_slice(tid);
        auto tSsQ       = threadQ.partition_S(sQ);
        auto tSsK       = threadK.partition_S(sK);
        auto tOsV       = threadV.partition_S(sVt);
        auto score_id   = thread_mma.partition_C(make_identity_tensor(Shape<Int<BM>, Int<BN>>{}));
        // Process the partial K/V tile first; subsequent tiles need no score masking.
        int block = (p.nk - 1) / BN;
        // the queries: eight values a thread at a time read as float, scaled, made half precision and stored as 16 bytes (a swizzle
        // moves eight values together), the rows past the last zero
        {
            const float* q_base = p.q + batch * p.q_batch + head * p.q_head;
            for (int c = tid; c < BM * D / 8; c += T::Threads) {
                const int m = c / (D / 8), d0 = c % (D / 8) * 8, row = m_block * BM + m;
                cutlass::half_t h[8];
                if (row < p.nq) {
                    const float4 a = *reinterpret_cast<const float4*>(q_base + row * p.q_row + d0);
                    const float4 b = *reinterpret_cast<const float4*>(q_base + row * p.q_row + d0 + 4);
                    const float f[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        h[j] = cutlass::half_t(__float2half_rn(f[j] * p.q_scale));
                } else {
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        h[j] = cutlass::half_t(0.f);
                }
                *reinterpret_cast<uint4*>(&sQ(m, d0)) = *reinterpret_cast<const uint4*>(h);
            }
        }
        auto last_k = tKgK(_, _, _, block);
        copy_rows<false, true, FullDim>(global_copy, last_k, tKsK, tKVcKV, p.nk - block * BN, p.dim);
        cute::cp_async_fence();
        clear(acc_o);
        if constexpr (QRegs) {
            cute::cp_async_wait<0>();
            __syncthreads();
            cute::copy(copyQ, tSsQ, threadQ.retile_D(rQ));
        }
        Softmax<2 * size<1>(acc_o)> softmax;
        auto step = [&](auto first_flag, int n) {
            constexpr bool First = decltype(first_flag)::value;
            auto acc_s           = partition_fragment_C(mma, Shape<Int<BM>, Int<BN>>{});
            clear(acc_s);
            cute::cp_async_wait<0>();
            __syncthreads();
            auto v_tile = tVgV(_, _, _, n);
            copy_rows<!First, First, FullDim>(global_copy, v_tile, tVsV, tKVcKV, p.nk - n * BN, p.dim);
            cute::cp_async_fence();
            gemm<QRegs>(acc_s, rQ, rK, tSsQ, tSsK, mma, copyQ, copyK, threadQ, threadK);
            if constexpr (First) {
#pragma unroll
                for (int i = 0; i < size(acc_s); ++i) {
                    if (get<1>(score_id(i)) >= p.nk - n * BN)
                        acc_s(i) = -INFINITY;
                }
            }
            cute::cp_async_wait<0>();
            __syncthreads();
            // Do not commit an empty async group: the next iteration waits for this K tile.
            if (n > 0) {
                auto next_k = tKgK(_, _, _, n - 1);
                copy_rows<true, false, FullDim>(global_copy, next_k, tKsK, tKVcKV, 0, p.dim);
                cute::cp_async_fence();
            }
            softmax.template update<First>(acc_s, acc_o);
            auto rP   = to_half(acc_s);
            auto tOrP = make_tensor(rP.data(), convert_layout_acc_Aregs<typename T::Mma>(rP.layout()));
            gemm_rs(acc_o, tOrP, rV, tOsV, mma, copyV, threadV);
        };
        step(std::true_type{}, block);
        for (--block; block >= 0; --block)
            step(std::false_type{}, block);
        softmax.normalize(acc_o);
        auto rO      = to_half(acc_o);
        auto sO      = make_tensor(sQ.data(), typename T::QLayout{});
        auto copyO   = make_tiled_copy_C(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, Element>{}, mma);
        auto threadO = copyO.get_thread_slice(tid);
        auto tOrO    = threadO.retile_S(rO);
        auto tOsO    = threadO.partition_D(sO);
        cute::copy(copyO, tOrO, tOsO);
        typename T::OutputCopy output_copy;
        auto global_threadO = output_copy.get_thread_slice(tid);
        auto from_sO        = global_threadO.partition_S(sO);
        auto output_id      = global_threadO.partition_D(make_identity_tensor(Shape<Int<BM>, Int<D>>{}));
        __syncthreads();
        auto output_regs = make_tensor<Element>(shape(from_sO));
        cute::copy(output_copy, from_sO, output_regs);
        auto float_copy = make_tiled_copy(Copy_Atom<AutoVectorizingCopyWithAssumedAlignment<128>, float>{},
                                          typename T::GlobalLayout{}, Layout<Shape<_1, _8>>{});
        auto mO         = make_tensor(make_gmem_ptr(p.o + batch * p.o_batch + head * p.o_head), make_shape(p.nq, p.dim), make_stride(p.o_row, _1{}));
        auto gO         = local_tile(mO, Shape<Int<BM>, Int<D>>{}, make_coord(m_block, 0));
        auto to_gO      = float_copy.get_thread_slice(tid).partition_D(gO);
        auto values     = make_tensor<float>(shape(output_regs));
#pragma unroll
        for (int i = 0; i < size(values); ++i) {
            // the half-rounded attention result, widened
            values(i) = float(output_regs(i));
        }
        copy_rows<false, false, FullDim>(float_copy, values, to_gO, output_id, p.nq - m_block * BM, p.dim);
#else
        GGML_UNUSED(p);
        NO_DEVICE_CODE;
#endif // defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    }
}

static float fa2_op_param(const ggml_tensor * t, const int i) {
    float v;
    memcpy(&v, (const float *) t->op_params + i, sizeof(v));
    return v;
}

static bool fa2_aligned(const ggml_tensor * t) {
    // a tensor not yet placed (its size asked before the graph is laid out) is judged by its strides alone
    return (uintptr_t) t->data % 16 == 0 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0;
}

bool ggml_cuda_flash_attn_ext_fa2_applies(const int cc, const ggml_tensor * dst) {
    static const bool off = getenv("GGML_CUDA_NO_FA2") != nullptr;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    // asked for by its family (ggml_flash_attn_ext_set_fa2: an engine whose upstream runs FlashAttention 2, Z-Image's); a family proved
    // against llama.cpp keeps ggml's own kernels, else a long attention parts from llama.cpp's (Gemma 4 E2B's tower over 9,576 patches)
    if (ggml_get_op_params_i32(dst, 6) != 1) {
        return false;
    }
    // no mask, no sinks, no ALiBi, no softcap: the kernel has none of them
    if (off || !ampere_mma_available(cc) || !Q || !K || !V || dst->src[3] || dst->src[4] ||
            fa2_op_param(dst, 1) != 0.0f || fa2_op_param(dst, 2) != 0.0f) {
        return false;
    }
    const int64_t D = Q->ne[0];
    if ((D != 64 && D != 128) || K->ne[0] != D || V->ne[0] != D) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32 ||
            Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) || !ggml_is_contiguous(dst) ||
            !fa2_aligned(Q) || !fa2_aligned(K) || !fa2_aligned(V)) {
        return false;
    }
    if (K->ne[1] != V->ne[1] || K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0 || Q->ne[3] != K->ne[3] || V->ne[3] != K->ne[3] ||
            Q->ne[2] > 65535 || Q->ne[3] > 65535 || Q->ne[1] > INT_MAX || K->ne[1] > INT_MAX) {
        return false;
    }
    // where stable-diffusion.cpp finds it faster than ggml's own: 2048 queries and keys at a head of 128, 4096 at 64
    const int64_t minimum = D == 128 ? 2048 : 4096;
    return Q->ne[1] >= minimum && K->ne[1] >= minimum;
}

template <int D, bool QRegs>
static void fa2_launch(const ggml_fa2::Params & p, const int64_t batches, cudaStream_t stream) {
    constexpr int BM = 64, BN = 64, warps = 4;
    constexpr int shared_bytes = ggml_fa2::Traits<BM, BN, D, warps>::SharedBytes;
    auto kernel = ggml_fa2::kernel<BM, BN, D, true, warps, QRegs>;
    CUDA_SET_SHARED_MEMORY_LIMIT(kernel, shared_bytes);
    kernel<<<dim3((p.nq + BM - 1) / BM, batches, p.heads), warps * 32, shared_bytes, stream>>>(p);
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_flash_attn_ext_fa2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    cudaStream_t stream = ctx.stream();

    const int64_t D = Q->ne[0], nq = Q->ne[1], heads = Q->ne[2], batches = Q->ne[3];

    ggml_fa2::Params p = {};
    p.q        = (const float *) Q->data;
    p.q_scale  = fa2_op_param(dst, 0);
    p.k        = reinterpret_cast<const cutlass::half_t *>(K->data);
    p.v        = reinterpret_cast<const cutlass::half_t *>(V->data);
    p.o        = (float *) dst->data;
    p.nq       = (int) nq;
    p.nk       = (int) K->ne[1];
    p.heads    = (int) heads;
    p.kv_heads = (int) K->ne[2];
    p.dim      = (int) D;
    p.q_row    = Q->nb[1] / sizeof(float);
    p.q_head   = Q->nb[2] / sizeof(float);
    p.q_batch  = Q->nb[3] / sizeof(float);
    p.k_row    = K->nb[1] / sizeof(half);
    p.k_head   = K->nb[2] / sizeof(half);
    p.k_batch  = K->nb[3] / sizeof(half);
    p.v_row    = V->nb[1] / sizeof(half);
    p.v_head   = V->nb[2] / sizeof(half);
    p.v_batch  = V->nb[3] / sizeof(half);
    p.o_row    = dst->nb[2] / sizeof(float);    // dst [D, heads, rows, batch]
    p.o_head   = dst->nb[1] / sizeof(float);
    p.o_batch  = dst->nb[3] / sizeof(float);

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (D == 64) {
        fa2_launch<64, false>(p, batches, stream);
    } else if (nq >= 4096 && p.nk >= 4096 && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        fa2_launch<128, true>(p, batches, stream);    // the queries held in registers, as stable-diffusion.cpp does on Ada
    } else {
        fa2_launch<128, false>(p, batches, stream);
    }
}
