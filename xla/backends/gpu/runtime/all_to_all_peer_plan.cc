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

absl::StatusOr<AllToAllPeerSchedule> BuildAllToAllPeerSchedule(
    absl::Span<const AllToAllPeerDestinations* const> participants,
    bool rotate_by_sender) {
  const int64_t ranks = participants.size();
  if (ranks == 0) {
    return absl::InvalidArgumentError(
        "All-to-all exchange has no participants");
  }
  std::vector<const AllToAllPeerDestinations*> by_rank(ranks, nullptr);
  AllToAllPeerSchedule schedule;
  schedule.copies.resize(ranks);
  schedule.before.resize(ranks);
  schedule.after.resize(ranks);
  for (const auto* participant : participants) {
    if (participant == nullptr) {
      return absl::InvalidArgumentError("All-to-all participant is missing");
    }
    const auto rank = participant->receiver;
    if (rank < 0 || rank >= ranks || by_rank[rank] != nullptr ||
        participant->by_sender.size() != participants.size() ||
        participant->by_receiver.size() != participants.size() ||
        participant->before == nullptr || participant->after == nullptr ||
        participant->before == participant->after) {
      return absl::InvalidArgumentError(
          "All-to-all exchange returned invalid participant metadata");
    }
    by_rank[rank] = participant;
    schedule.before[rank] = participant->before;
    schedule.after[rank] = participant->after;
  }
  for (int64_t sender = 0; sender < ranks; ++sender) {
    auto& copies = schedule.copies[sender];
    for (int64_t index = 0; index < ranks; ++index) {
      const int64_t receiver =
          rotate_by_sender ? (sender + index) % ranks : index;
      const auto& source = by_rank[sender]->by_receiver[receiver];
      const auto& destination = by_rank[receiver]->by_sender[sender];
      if (source.size() != destination.size() ||
          (source.size() != 0 &&
           (source.opaque() == nullptr || destination.opaque() == nullptr))) {
        return absl::InvalidArgumentError(
            "All-to-all peer copy has incompatible source and destination "
            "buffers");
      }
      if (source.size() != 0) {
        copies.push_back({source, destination});
      }
    }
  }
  return schedule;
}

absl::StatusOr<AllToAllPeerPhase> MergeAllToAllPeerProgress(
    absl::Span<const AllToAllPeerProgress* const> participants) {
  const int64_t ranks = participants.size();
  std::vector<const AllToAllPeerProgress*> by_rank(ranks, nullptr);
  for (const auto* participant : participants) {
    if (participant == nullptr || participant->rank < 0 ||
        participant->rank >= ranks || by_rank[participant->rank] != nullptr ||
        (participant->status.ok() && !participant->event_recorded)) {
      return absl::InvalidArgumentError(
          "All-to-all exchange returned invalid phase progress");
    }
    by_rank[participant->rank] = participant;
  }
  AllToAllPeerPhase phase;
  phase.recorded_ranks.reserve(ranks);
  for (const auto* participant : by_rank) {
    phase.status.Update(participant->status);
    if (participant->event_recorded) {
      phase.recorded_ranks.push_back(participant->rank);
    }
  }
  return phase;
}

}  // namespace xla::gpu
