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

#include <array>
#include <cstdint>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include "absl/status/status.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"

namespace xla::gpu {
namespace {

TEST(AllToAllPeerPlanTest, TransposesThreeWayExchangeInRankOrder) {
  constexpr int kRanks = 3;
  std::array<std::array<int, kRanks>, kRanks> buffers{};
  std::array<stream_executor::Event, kRanks> before, after;
  std::vector<AllToAllPeerDestinations> receivers;
  // The order in which participants reach the rendezvous is immaterial.
  for (int32_t rank : {2, 0, 1}) {
    AllToAllPeerDestinations receiver{
        rank, {}, &before[rank], &after[rank], {}};
    for (int sender = 0; sender < kRanks; ++sender) {
      receiver.by_sender.emplace_back(&buffers[rank][sender], sizeof(int));
    }
    receivers.push_back(std::move(receiver));
  }

  for (int32_t sender = 0; sender < kRanks; ++sender) {
    const auto plan = MakeAllToAllPeerPlan(receivers, sender);
    ASSERT_TRUE(plan.ok()) << plan.status();
    ASSERT_EQ(plan->destinations.size(), kRanks);
    ASSERT_EQ(plan->before.size(), kRanks);
    ASSERT_EQ(plan->after.size(), kRanks);
    for (int peer = 0; peer < kRanks; ++peer) {
      EXPECT_EQ(plan->destinations[peer].opaque(), &buffers[peer][sender]);
      EXPECT_EQ(plan->destinations[peer].size(), sizeof(int));
      EXPECT_EQ(plan->before[peer], &before[peer]);
      EXPECT_EQ(plan->after[peer], &after[peer]);
    }
  }
}

TEST(AllToAllPeerPlanTest, RejectsDuplicateRankWrongArityAndMissingEvent) {
  stream_executor::Event before[2], after[2];
  std::vector<AllToAllPeerDestinations> receivers{
      {0,
       std::vector<stream_executor::DeviceAddressBase>(2),
       &before[0],
       &after[0],
       {}},
      {1,
       std::vector<stream_executor::DeviceAddressBase>(2),
       &before[1],
       &after[1],
       {}},
  };
  EXPECT_EQ(MakeAllToAllPeerPlan(receivers, -1).status().code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(MakeAllToAllPeerPlan(receivers, 2).status().code(),
            absl::StatusCode::kInvalidArgument);

  receivers[1].receiver = 0;
  EXPECT_EQ(MakeAllToAllPeerPlan(receivers, 0).status().code(),
            absl::StatusCode::kInvalidArgument);
  receivers[1].receiver = 1;
  receivers[1].by_sender.pop_back();
  EXPECT_EQ(MakeAllToAllPeerPlan(receivers, 0).status().code(),
            absl::StatusCode::kInvalidArgument);
  receivers[1].by_sender.emplace_back();
  receivers[1].after = nullptr;
  EXPECT_EQ(MakeAllToAllPeerPlan(receivers, 0).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(AllToAllPeerPlanTest, ValidatesTransposedCopySizesBeforeLaunch) {
  stream_executor::Event before[2], after[2];
  int storage[2][2]{};
  using Address = stream_executor::DeviceAddressBase;
  const Address first(&storage[0][0], sizeof(int));
  const Address second(&storage[1][1], sizeof(int));
  std::vector<AllToAllPeerDestinations> participants{
      {1, {Address{}, second}, &before[1], &after[1], {Address{}, second}},
      {0, {first, Address{}}, &before[0], &after[0], {first, Address{}}},
  };
  EXPECT_TRUE(ValidateAllToAllPeerExchange(participants).ok());

  participants[1].by_receiver[1] = first;
  EXPECT_EQ(ValidateAllToAllPeerExchange(participants).code(),
            absl::StatusCode::kInvalidArgument);
  participants[0].by_sender[0] = Address(nullptr, sizeof(int));
  EXPECT_EQ(ValidateAllToAllPeerExchange(participants).code(),
            absl::StatusCode::kInvalidArgument);
  participants[0].by_sender[0] = second;
  EXPECT_TRUE(ValidateAllToAllPeerExchange(participants).ok());
}

}  // namespace
}  // namespace xla::gpu
