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

TEST(AllToAllPeerScheduleTest, BuildsSparseRotatedCopiesFromUnorderedRanks) {
  using Address = stream_executor::DeviceAddressBase;
  stream_executor::Event before[3], after[3];
  int send[3][3]{};
  int recv[3][3]{};
  // Sender one has three candidates, including a zero-length self copy.
  AllToAllPeerDestinations zero{
      0,
      {Address{}, Address(&recv[0][1], sizeof(int)), Address{}},
      &before[0],
      &after[0],
      {Address{}, Address{}, Address{}}};
  AllToAllPeerDestinations one{1,
                               {Address{}, Address{}, Address{}},
                               &before[1],
                               &after[1],
                               {Address(&send[1][0], sizeof(int)), Address{},
                                Address(&send[1][2], sizeof(int))}};
  AllToAllPeerDestinations two{
      2,
      {Address{}, Address(&recv[2][1], sizeof(int)), Address{}},
      &before[2],
      &after[2],
      {Address{}, Address{}, Address{}}};
  const AllToAllPeerDestinations* arrivals[] = {&two, &zero, &one};
  const auto rotated = BuildAllToAllPeerSchedule(arrivals, true);
  ASSERT_TRUE(rotated.ok()) << rotated.status();
  EXPECT_TRUE(rotated->copies[0].empty());
  EXPECT_TRUE(rotated->copies[2].empty());
  ASSERT_EQ(rotated->copies[1].size(), 2);
  EXPECT_EQ(rotated->copies[1][0].source.opaque(), &send[1][2]);
  EXPECT_EQ(rotated->copies[1][0].destination.opaque(), &recv[2][1]);
  EXPECT_EQ(rotated->copies[1][1].destination.opaque(), &recv[0][1]);
  EXPECT_EQ(rotated->before[0], &before[0]);
  EXPECT_EQ(rotated->after[2], &after[2]);

  const auto straight = BuildAllToAllPeerSchedule(arrivals, false);
  ASSERT_TRUE(straight.ok()) << straight.status();
  EXPECT_EQ(straight->copies[1][0].destination.opaque(), &recv[0][1]);
  one.by_receiver[2] = Address{};
  EXPECT_EQ(BuildAllToAllPeerSchedule(arrivals, false).status().code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(AllToAllPeerScheduleTest, RejectsInvalidParticipantMetadata) {
  using Address = stream_executor::DeviceAddressBase;
  stream_executor::Event before[2], after[2];
  AllToAllPeerDestinations zero{
      0, {Address{}, Address{}}, &before[0], &after[0], {Address{}, Address{}}};
  AllToAllPeerDestinations one{
      1, {Address{}, Address{}}, &before[1], &after[1], {Address{}, Address{}}};
  const AllToAllPeerDestinations* arrivals[] = {&one, &zero};
  ASSERT_TRUE(BuildAllToAllPeerSchedule(arrivals, true).ok());
  one.receiver = 0;
  EXPECT_FALSE(BuildAllToAllPeerSchedule(arrivals, true).ok());
  one.receiver = 1;
  one.by_sender.pop_back();
  EXPECT_FALSE(BuildAllToAllPeerSchedule(arrivals, true).ok());
  one.by_sender.emplace_back();
  one.after = one.before;
  EXPECT_FALSE(BuildAllToAllPeerSchedule(arrivals, true).ok());
  arrivals[0] = nullptr;
  EXPECT_FALSE(BuildAllToAllPeerSchedule(arrivals, true).ok());
}

}  // namespace
}  // namespace xla::gpu
