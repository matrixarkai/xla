/* Copyright 2025 The OpenXLA Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/

#ifndef XLA_BACKENDS_GPU_RUNTIME_RAGGED_ALL_TO_ALL_TRANSFER_PLAN_H_
#define XLA_BACKENDS_GPU_RUNTIME_RAGGED_ALL_TO_ALL_TRANSFER_PLAN_H_

#include <cstdint>
#include <vector>

#include "absl/container/inlined_vector.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace xla::gpu {

// A payload operation in element units. Metadata is peer-major, while the
// launch order is update-major to preserve per-peer NCCL matching.
struct RaggedPayloadTransfer {
  enum class Kind { kSend, kRecv };

  Kind kind;
  int32_t peer;
  uint64_t offset;
  uint64_t count;
};

using RaggedPayloadPlan = absl::InlinedVector<RaggedPayloadTransfer, 16>;

// Output offsets have already been exchanged and address the local output.
// Empty updates are ignored independently on each side. Buffer capacities are
// in elements and include only memory accessible through the buffer slices.
absl::StatusOr<RaggedPayloadPlan> BuildRaggedPayloadPlan(
    int32_t num_ranks, uint64_t row_elements, uint64_t input_elements,
    uint64_t output_elements, absl::Span<const int64_t> input_offsets,
    absl::Span<const int64_t> send_sizes,
    absl::Span<const int64_t> local_output_offsets,
    absl::Span<const int64_t> recv_sizes);

// Source offsets are relative to the input slice. Destination offsets are
// relative to the symmetric window and include the output slice base.
struct RaggedPut {
  int32_t peer;
  uint64_t source_offset;
  uint64_t destination_offset;
  uint64_t bytes;
};

struct RaggedPutPlan {
  absl::InlinedVector<RaggedPut, 16> puts;
  std::vector<int> expected_signals;
};

struct RaggedPutBuffers {
  uint64_t row_bytes;
  uint64_t input_bytes;
  uint64_t output_bytes;
  uint64_t output_base;
  uint64_t window_bytes;
};

absl::StatusOr<RaggedPutPlan> BuildRaggedPutPlan(
    int32_t num_ranks, RaggedPutBuffers buffers,
    absl::Span<const int64_t> input_offsets,
    absl::Span<const int64_t> send_sizes,
    absl::Span<const int64_t> remote_output_offsets,
    absl::Span<const int64_t> recv_sizes);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_RAGGED_ALL_TO_ALL_TRANSFER_PLAN_H_
