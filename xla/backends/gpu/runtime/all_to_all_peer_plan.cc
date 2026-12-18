/* Copyright 2019 The OpenXLA Authors.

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

#include "xla/backends/gpu/runtime/all_to_all_peer_plan.h"

#include <cstdint>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace xla::gpu {

absl::StatusOr<AllToAllPeerPlan> MakeAllToAllPeerPlan(
    absl::Span<const AllToAllPeerDestinations> receivers, int32_t sender) {
  const int64_t ranks = receivers.size();
  if (sender < 0 || sender >= ranks) {
    return absl::InvalidArgumentError("All-to-all sender rank is out of range");
  }
  AllToAllPeerPlan plan;
  plan.destinations.resize(ranks);
  plan.before.resize(ranks, nullptr);
  plan.after.resize(ranks, nullptr);
  for (const auto& receiver : receivers) {
    const int32_t rank = receiver.receiver;
    if (rank < 0 || rank >= ranks ||
        static_cast<int64_t>(receiver.by_sender.size()) != ranks ||
        receiver.before == nullptr || receiver.after == nullptr ||
        receiver.before == receiver.after || plan.before[rank] != nullptr) {
      return absl::InvalidArgumentError(
          "All-to-all exchange returned invalid receiver metadata");
    }
    plan.destinations[rank] = receiver.by_sender[sender];
    plan.before[rank] = receiver.before;
    plan.after[rank] = receiver.after;
  }
  return plan;
}

}  // namespace xla::gpu
