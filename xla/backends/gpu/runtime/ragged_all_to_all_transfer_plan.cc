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

#include "xla/backends/gpu/runtime/ragged_all_to_all_transfer_plan.h"

#include <cstddef>
#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"

namespace xla::gpu {
namespace {

absl::Status AppendTransfer(RaggedPayloadPlan& plan,
                            RaggedPayloadTransfer::Kind kind, int32_t peer,
                            size_t update, int64_t offset, int64_t count,
                            uint64_t row_elements, uint64_t capacity) {
  if (count == 0) {
    return absl::OkStatus();
  }

  const uint64_t rows = capacity / row_elements;
  // Validate in row units before multiplying and avoid offset + count
  // overflowing on malformed metadata.
  if (offset < 0 || count < 0 || static_cast<uint64_t>(offset) > rows ||
      static_cast<uint64_t>(count) > rows - static_cast<uint64_t>(offset)) {
    return absl::InvalidArgumentError(absl::StrCat(
        "RaggedAllToAll ", kind == RaggedPayloadTransfer::Kind::kSend
                               ? "send"
                               : "receive",
        " range is outside its buffer: peer=", peer, ", update=", update,
        ", offset=", offset, ", count=", count, ", capacity in rows=", rows));
  }

  plan.push_back({kind, peer, offset * row_elements, count * row_elements});
  return absl::OkStatus();
}

}  // namespace

absl::StatusOr<RaggedPayloadPlan> BuildRaggedPayloadPlan(
    int32_t num_ranks, uint64_t row_elements, uint64_t input_elements,
    uint64_t output_elements, absl::Span<const int64_t> input_offsets,
    absl::Span<const int64_t> send_sizes,
    absl::Span<const int64_t> local_output_offsets,
    absl::Span<const int64_t> recv_sizes) {
  const size_t total_updates = input_offsets.size();
  if (num_ranks <= 0 || total_updates % num_ranks != 0 ||
      send_sizes.size() != total_updates ||
      local_output_offsets.size() != total_updates ||
      recv_sizes.size() != total_updates) {
    return absl::InvalidArgumentError(
        "RaggedAllToAll requires equally sized metadata arrays with the same "
        "number of updates per rank");
  }

  RaggedPayloadPlan plan;
  if (row_elements == 0) {
    return plan;
  }

  const size_t updates_per_peer = total_updates / num_ranks;
  for (size_t update = 0; update < updates_per_peer; ++update) {
    for (int32_t peer = 0; peer < num_ranks; ++peer) {
      const size_t index = peer * updates_per_peer + update;
      ABSL_RETURN_IF_ERROR(AppendTransfer(
          plan, RaggedPayloadTransfer::Kind::kSend, peer, update,
          input_offsets[index], send_sizes[index], row_elements,
          input_elements));
      ABSL_RETURN_IF_ERROR(AppendTransfer(
          plan, RaggedPayloadTransfer::Kind::kRecv, peer, update,
          local_output_offsets[index], recv_sizes[index], row_elements,
          output_elements));
    }
  }
  return plan;
}

}  // namespace xla::gpu
