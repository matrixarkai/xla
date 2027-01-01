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

#ifndef XLA_BACKENDS_GPU_RUNTIME_ALL_TO_ALL_PEER_PLAN_H_
#define XLA_BACKENDS_GPU_RUNTIME_ALL_TO_ALL_PEER_PLAN_H_

#include <cstdint>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"

namespace xla::gpu {

// A receiver publishes the destination of each sender and one event for its
// compute stream. The exchange can return receiver records in any order.
struct AllToAllPeerDestinations {
  int32_t receiver;
  std::vector<stream_executor::DeviceAddressBase> by_sender;
  stream_executor::Event* before;
  stream_executor::Event* after;
  std::vector<stream_executor::DeviceAddressBase> by_receiver;
};

struct AllToAllPeerCopy {
  stream_executor::DeviceAddressBase source;
  stream_executor::DeviceAddressBase destination;
};

// One immutable schedule per run. Each rank owns its events through its
// execution state and submits only its own copy list.
struct AllToAllPeerSchedule {
  std::vector<std::vector<AllToAllPeerCopy>> copies;
  std::vector<stream_executor::Event*> before;
  std::vector<stream_executor::Event*> after;
};

absl::StatusOr<AllToAllPeerSchedule> BuildAllToAllPeerSchedule(
    absl::Span<const AllToAllPeerDestinations* const> participants,
    bool rotate_by_sender);

struct AllToAllPeerProgress {
  int64_t rank;
  absl::Status status;
  bool event_recorded;
};

struct AllToAllPeerPhase {
  absl::Status status;
  // Ranks whose events must be waited on, even when a peer failed after
  // enqueueing some work.
  std::vector<int64_t> recorded_ranks;
};

absl::StatusOr<AllToAllPeerPhase> MergeAllToAllPeerProgress(
    absl::Span<const AllToAllPeerProgress* const> participants);

}  // namespace xla::gpu

#endif  // XLA_BACKENDS_GPU_RUNTIME_ALL_TO_ALL_PEER_PLAN_H_
