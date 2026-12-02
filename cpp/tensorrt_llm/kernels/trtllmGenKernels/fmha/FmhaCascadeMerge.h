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

#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <trtllm/gen/DtypeDecl.h>
#include <vector_types.h>

namespace fmha {

namespace tg = trtllm::gen;

////////////////////////////////////////////////////////////////////////////////////////////////////
//
// Cascade (shared-prefix) attention: merge two partial attention results.
//
// Kernel 1 attends every query row to the shared KV prefix and kernel 2 attends it to the
// request's own KV suffix. Each produces, per (token, headQ) row,
//   - a normalized output O_i (already multiplied by the output scale), and
//   - softmax stats {m_i, l_i} in the format written by `storesSoftmaxStats`: m_i is the row max
//     of the scaled logits (natural-log domain) and l_i = sum_j exp(s_ij - m_i) (the E4M3 P
//     quantization factor of 448 is already removed).
// The merged result is
//   M = max(m_0, m_1), w_i = l_i * exp(m_i - M), O = (w_0 * O_0 + w_1 * O_1) / (w_0 + w_1),
// with merged stats {M, w_0 + w_1}.
//
// Layouts (rows = sumOfSeqLensQ * numHeadsQ, row = tokenIdx * numHeadsQ + headIdxQ):
//   o0, o1    : [rows, headDimV] in dtypeIn (Bfloat16 or Fp16).
//   stats0/1  : [rows] float2.
//   oOut      : [rows, headDimV] in dtypeOut (Bfloat16, Fp16, E4m3 or MxE4m3).
//   oSfOut    : MxE4m3 only, UE8M0 scales in the R128c4 layout (one per 32 elements), indexed by
//               (tokenIdx + startTokenIdxSfO, (headIdxQ * headDimV + col) / 32).
//   statsOut  : optional [rows] float2 merged stats (nullptr to skip).
//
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
                         cudaStream_t stream);

} // namespace fmha
