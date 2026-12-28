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
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace xla::gpu {

absl::Status ValidateAllToAllPeerExchange(
    absl::Span<const AllToAllPeerDestinations> participants) {
  const int64_t ranks = participants.size();
  if (ranks == 0) {
    return absl::InvalidArgumentError(
        "All-to-all exchange has no participants");
  }
  std::vector<const AllToAllPeerDestinations*> by_rank(ranks, nullptr);
  for (const auto& participant : participants) {
    const int32_t rank = participant.receiver;
    if (rank < 0 || rank >= ranks || by_rank[rank] != nullptr ||
        participant.by_sender.size() != participants.size() ||
        participant.by_receiver.size() != participants.size() ||
        participant.before == nullptr || participant.after == nullptr ||
        participant.before == participant.after) {
      return absl::InvalidArgumentError(
          "All-to-all exchange returned invalid participant metadata");
    }
    by_rank[rank] = &participant;
  }
  for (int64_t sender = 0; sender < ranks; ++sender) {
    for (int64_t receiver = 0; receiver < ranks; ++receiver) {
      const auto& source = by_rank[sender]->by_receiver[receiver];
      const auto& destination = by_rank[receiver]->by_sender[sender];
      if (source.size() != destination.size() ||
          (source.size() != 0 &&
           (source.opaque() == nullptr || destination.opaque() == nullptr))) {
        return absl::InvalidArgumentError(
            "All-to-all peer copy has incompatible source and destination "
            "buffers");
      }
    }
  }
  return absl::OkStatus();
}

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
