/*
 * Copyright (c) 2011-2026, NVIDIA CORPORATION.  All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include <cuda.h>
#include "FmhaCascadeMerge.h"
#ifdef TLLM_FMHA_TRTLLM_COMPAT
#include "trtllmGenExportCompat.h"
#else
#include "CudaCheck.h"
#endif
#include <trtllm/dev/Fp8Utils.h>
#include <trtllm/dev/ReduceMultiCtasKvUtils.h>
#include <trtllm/dev/Utils.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <float.h>
#include <type_traits>

namespace fmha {

////////////////////////////////////////////////////////////////////////////////////////////////////

// Each thread owns 8 consecutive elements (one 16B vector of the 16-bit inputs) of one row.
static int32_t constexpr NumEltsPerThread = 8;
static int32_t constexpr NumThreadsPerCtaMerge = 256;

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename DtypeIn>
inline __device__ void loadAsFloat8(float (&out)[NumEltsPerThread], uint4 const& vec) {
  if constexpr (std::is_same_v<DtypeIn, cutlass::half_t>) {
#pragma unroll
    for (int32_t ii = 0; ii < 4; ++ii) {
      float2 f2 = __half22float2(reinterpret_cast<__half2 const*>(&vec)[ii]);
      out[2 * ii] = f2.x;
      out[2 * ii + 1] = f2.y;
    }
  } else {
    static_assert(std::is_same_v<DtypeIn, cutlass::bfloat16_t>, "Not implemented");
#pragma unroll
    for (int32_t ii = 0; ii < 4; ++ii) {
      float2 f2 = __bfloat1622float2(reinterpret_cast<__nv_bfloat162 const*>(&vec)[ii]);
      out[2 * ii] = f2.x;
      out[2 * ii + 1] = f2.y;
    }
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename DtypeIn, typename DtypeOut, bool IsMxE4m3Output>
__global__ void __launch_bounds__(NumThreadsPerCtaMerge)
  fmhaCascadeMergeKernel(int32_t numRows,
                         int32_t numHeadsQ,
                         int32_t headDimV,
                         DtypeIn const* o0,
                         float2 const* stats0,
                         DtypeIn const* o1,
                         float2 const* stats1,
                         DtypeOut* oOut,
                         char* oSfOut,
                         int32_t startTokenIdxSfO,
                         float2* statsOut) {

  // Wait for the producer kernels (PDL).
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaGridDependencySynchronize();
#endif

  // The number of 8-element chunks per row.
  int32_t const numChunksPerRow{headDimV / NumEltsPerThread};
  // The global chunk index. Consecutive lanes cover consecutive chunks of a row, so the 4 lanes
  // that share one 32-element MxE4m3 block are adjacent lanes of the same warp.
  int64_t const chunkIdx{static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x};
  int64_t const numChunks{static_cast<int64_t>(numRows) * numChunksPerRow};
  bool const isValid{chunkIdx < numChunks};
  // Clamp so that the inactive lanes still take part in the warp shuffles of MxE4m3.
  int64_t const safeChunkIdx{isValid ? chunkIdx : numChunks - 1};
  int32_t const rowIdx{static_cast<int32_t>(safeChunkIdx / numChunksPerRow)};
  int32_t const colIdx{static_cast<int32_t>(safeChunkIdx % numChunksPerRow) * NumEltsPerThread};

  // Load the stats of both partial results.
  float2 const s0{stats0[rowIdx]};
  float2 const s1{stats1[rowIdx]};
  // The merged max. The weights are zero for empty partial results (l == 0).
  float const maxVal{fmaxf(s0.x, s1.x)};
  float const w0{s0.y > 0.f ? s0.y * expf(s0.x - maxVal) : 0.f};
  float const w1{s1.y > 0.f ? s1.y * expf(s1.x - maxVal) : 0.f};
  float const sumVal{w0 + w1};
  float const invSum{sumVal > 0.f ? 1.f / sumVal : 0.f};
  float const a0{w0 * invSum};
  float const a1{w1 * invSum};

  // Load the partial outputs (16B per thread).
  int64_t const eltOffset{static_cast<int64_t>(rowIdx) * headDimV + colIdx};
  uint4 const vec0{*reinterpret_cast<uint4 const*>(o0 + eltOffset)};
  uint4 const vec1{*reinterpret_cast<uint4 const*>(o1 + eltOffset)};
  float vals0[NumEltsPerThread], vals1[NumEltsPerThread], out[NumEltsPerThread];
  loadAsFloat8<DtypeIn>(vals0, vec0);
  loadAsFloat8<DtypeIn>(vals1, vec1);
#pragma unroll
  for (int32_t ii = 0; ii < NumEltsPerThread; ++ii) {
    out[ii] = a0 * vals0[ii] + a1 * vals1[ii];
  }

  // Store the merged output.
  if constexpr (IsMxE4m3Output) {
    int32_t constexpr NumEltsPerSf = 32;
    // The O tensor is [numTokens, numHeadsQ * headDimV]; the SF rows are tokens.
    int32_t const hiddenDim{numHeadsQ * headDimV};
    int32_t const sfRowIdx{static_cast<int32_t>(eltOffset / hiddenDim) + startTokenIdxSfO};
    int32_t const sfColIdx{static_cast<int32_t>(eltOffset % hiddenDim) / NumEltsPerSf};
    int64_t const sfOffset{trtllm::dev::getSfOffset(sfRowIdx, sfColIdx, hiddenDim / NumEltsPerSf)};
    trtllm::dev::convertAndStoreToGmemAsMxE4m3(reinterpret_cast<char*>(oOut + eltOffset),
                                               oSfOut + sfOffset,
                                               out,
                                               isValid,
                                               (eltOffset % NumEltsPerSf) == 0);
  } else if (isValid) {
    trtllm::dev::convertAndStoreToGmem<DtypeOut>(reinterpret_cast<char*>(oOut + eltOffset), out);
  }

  // Store the merged stats (one thread per row).
  if (statsOut != nullptr && isValid && colIdx == 0) {
    statsOut[rowIdx] = make_float2(maxVal, sumVal);
  }

  // Trigger the dependent kernel (PDL).
#if (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900))
  cudaTriggerProgrammaticLaunchCompletion();
#endif
}

////////////////////////////////////////////////////////////////////////////////////////////////////

template <typename DtypeIn>
static void launchFmhaCascadeMerge(int32_t numRows,
                                   int32_t numHeadsQ,
                                   int32_t headDimV,
                                   void const* o0,
                                   float2 const* stats0,
                                   void const* o1,
                                   float2 const* stats1,
                                   tg::Dtype dtypeOut,
                                   void* oOut,
                                   void* oSfOut,
                                   int32_t startTokenIdxSfO,
                                   float2* statsOut,
                                   cudaStream_t stream) {
  int64_t const numChunks{static_cast<int64_t>(numRows) * (headDimV / NumEltsPerThread)};
  dim3 const grid(
    static_cast<uint32_t>((numChunks + NumThreadsPerCtaMerge - 1) / NumThreadsPerCtaMerge));
  dim3 const block(NumThreadsPerCtaMerge);
  auto const* in0 = reinterpret_cast<DtypeIn const*>(o0);
  auto const* in1 = reinterpret_cast<DtypeIn const*>(o1);
  auto* sfOut = reinterpret_cast<char*>(oSfOut);
  if (dtypeOut == tg::Dtype::Bfloat16) {
    fmhaCascadeMergeKernel<DtypeIn, cutlass::bfloat16_t, false>
      <<<grid, block, 0, stream>>>(numRows,
                                   numHeadsQ,
                                   headDimV,
                                   in0,
                                   stats0,
                                   in1,
                                   stats1,
                                   reinterpret_cast<cutlass::bfloat16_t*>(oOut),
                                   sfOut,
                                   startTokenIdxSfO,
                                   statsOut);
  } else if (dtypeOut == tg::Dtype::Fp16) {
    fmhaCascadeMergeKernel<DtypeIn, cutlass::half_t, false>
      <<<grid, block, 0, stream>>>(numRows,
                                   numHeadsQ,
                                   headDimV,
                                   in0,
                                   stats0,
                                   in1,
                                   stats1,
                                   reinterpret_cast<cutlass::half_t*>(oOut),
                                   sfOut,
                                   startTokenIdxSfO,
                                   statsOut);
  } else if (dtypeOut == tg::Dtype::E4m3) {
    fmhaCascadeMergeKernel<DtypeIn, cutlass::float_e4m3_t, false>
      <<<grid, block, 0, stream>>>(numRows,
                                   numHeadsQ,
                                   headDimV,
                                   in0,
                                   stats0,
                                   in1,
                                   stats1,
                                   reinterpret_cast<cutlass::float_e4m3_t*>(oOut),
                                   sfOut,
                                   startTokenIdxSfO,
                                   statsOut);
  } else if (dtypeOut == tg::Dtype::MxE4m3) {
    TLLM_CHECK_ERROR(oSfOut != nullptr, "MxE4m3 output requires the SF output pointer.");
    fmhaCascadeMergeKernel<DtypeIn, cutlass::float_e4m3_t, true>
      <<<grid, block, 0, stream>>>(numRows,
                                   numHeadsQ,
                                   headDimV,
                                   in0,
                                   stats0,
                                   in1,
                                   stats1,
                                   reinterpret_cast<cutlass::float_e4m3_t*>(oOut),
                                   sfOut,
                                   startTokenIdxSfO,
                                   statsOut);
  } else {
    TLLM_CHECK_ERROR(false, "Cascade merge: output dtype not implemented.");
  }
  cudaError_t const err{cudaGetLastError()};
  TLLM_CHECK_ERROR(err == cudaSuccess, "Cascade merge launch failed: ", cudaGetErrorString(err));
}

////////////////////////////////////////////////////////////////////////////////////////////////////

void runFmhaCascadeMerge(int32_t numRows,
                         int32_t numHeadsQ,
                         int32_t headDimV,
                         tg::Dtype dtypeIn,
                         void const* o0,
                         float2 const* stats0,
                         void const* o1,
                         float2 const* stats1,
                         tg::Dtype dtypeOut,
                         void* oOut,
                         void* oSfOut,
                         int32_t startTokenIdxSfO,
                         float2* statsOut,
                         cudaStream_t stream) {
  // 16B vectors of the 16-bit inputs and whole 32-element MxE4m3 blocks per row.
  TLLM_CHECK_ERROR(headDimV % 32 == 0, "Cascade merge requires headDimV % 32 == 0.");
  if (numRows <= 0) {
    return;
  }
  if (dtypeIn == tg::Dtype::Bfloat16) {
    launchFmhaCascadeMerge<cutlass::bfloat16_t>(numRows,
                                                numHeadsQ,
                                                headDimV,
                                                o0,
                                                stats0,
                                                o1,
                                                stats1,
                                                dtypeOut,
                                                oOut,
                                                oSfOut,
                                                startTokenIdxSfO,
                                                statsOut,
                                                stream);
  } else if (dtypeIn == tg::Dtype::Fp16) {
    launchFmhaCascadeMerge<cutlass::half_t>(numRows,
                                            numHeadsQ,
                                            headDimV,
                                            o0,
                                            stats0,
                                            o1,
                                            stats1,
                                            dtypeOut,
                                            oOut,
                                            oSfOut,
                                            startTokenIdxSfO,
                                            statsOut,
                                            stream);
  } else {
    TLLM_CHECK_ERROR(false, "Cascade merge: intermediate dtype must be Bfloat16 or Fp16.");
  }
}

////////////////////////////////////////////////////////////////////////////////////////////////////

} // namespace fmha
