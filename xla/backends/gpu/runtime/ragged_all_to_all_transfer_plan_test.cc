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

#include <cstdint>
#include <limits>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include "absl/status/status.h"

namespace xla::gpu {
namespace {

using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using Kind = RaggedPayloadTransfer::Kind;

auto TransferIs(Kind kind, int32_t peer, uint64_t offset, uint64_t count) {
  return AllOf(Field(&RaggedPayloadTransfer::kind, kind),
               Field(&RaggedPayloadTransfer::peer, peer),
               Field(&RaggedPayloadTransfer::offset, offset),
               Field(&RaggedPayloadTransfer::count, count));
}

TEST(RaggedPayloadPlanTest, KeepsUpdateMajorOrderWithIndependentHoles) {
  const int64_t input_offsets[] = {0, -1, 4, 6, -1, 8};
  const int64_t send_sizes[] = {2, 0, 1, 2, 0, 1};
  const int64_t output_offsets[] = {-1, 2, 4, -1, 5, -1};
  const int64_t recv_sizes[] = {0, 2, 1, 0, 3, 0};
  auto plan = BuildRaggedPayloadPlan(3, 2, 20, 20, input_offsets, send_sizes,
                                    output_offsets, recv_sizes);
  ASSERT_TRUE(plan.ok()) << plan.status();
  EXPECT_THAT(*plan, ElementsAre(TransferIs(Kind::kSend, 0, 0, 4),
                                TransferIs(Kind::kSend, 1, 8, 2),
                                TransferIs(Kind::kRecv, 1, 8, 2),
                                TransferIs(Kind::kRecv, 2, 10, 6),
                                TransferIs(Kind::kRecv, 0, 4, 4),
                                TransferIs(Kind::kSend, 1, 12, 4),
                                TransferIs(Kind::kSend, 2, 16, 2)));
}

TEST(RaggedPayloadPlanTest, SkipsEmptyTransfersWithUnusedOffsets) {
  const int64_t offsets[] = {-1, std::numeric_limits<int64_t>::max()};
  const int64_t empty_sizes[] = {0, 0};
  auto plan = BuildRaggedPayloadPlan(2, 2, 0, 0, offsets, empty_sizes, offsets,
                                    empty_sizes);
  ASSERT_TRUE(plan.ok()) << plan.status();
  EXPECT_TRUE(plan->empty());

  const int64_t sizes[] = {1, 1};
  plan = BuildRaggedPayloadPlan(2, 0, 0, 0, offsets, sizes, offsets, sizes);
  ASSERT_TRUE(plan.ok()) << plan.status();
  EXPECT_TRUE(plan->empty());
}

TEST(RaggedPayloadPlanTest, ValidatesArrayLengthsAndRankCount) {
  const int64_t one[] = {0};
  const int64_t two[] = {0, 0};
  EXPECT_EQ(BuildRaggedPayloadPlan(0, 1, 2, 2, two, two, two, two)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(BuildRaggedPayloadPlan(3, 1, 2, 2, two, two, two, two)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(BuildRaggedPayloadPlan(2, 1, 2, 2, two, two, one, two)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(RaggedPayloadPlanTest, ChecksEachBufferIndependently) {
  const int64_t starts[] = {2};
  const int64_t sizes[] = {1};
  auto plan = BuildRaggedPayloadPlan(1, 2, 6, 6, starts, sizes, starts, sizes);
  ASSERT_TRUE(plan.ok()) << plan.status();
  EXPECT_THAT(*plan, ElementsAre(TransferIs(Kind::kSend, 0, 4, 2),
                                TransferIs(Kind::kRecv, 0, 4, 2)));

  for (const bool short_input : {false, true}) {
    plan = BuildRaggedPayloadPlan(1, 2, short_input ? 5 : 6,
                                  short_input ? 6 : 5, starts, sizes, starts,
                                  sizes);
    EXPECT_EQ(plan.status().code(), absl::StatusCode::kInvalidArgument);
    EXPECT_THAT(plan.status().message(),
                ::testing::HasSubstr(short_input ? "send" : "receive"));
  }
}

TEST(RaggedPayloadPlanTest, RejectsNegativeAndOverflowingRanges) {
  const int64_t zero[] = {0};
  const int64_t one[] = {1};
  const int64_t negative[] = {-1};
  EXPECT_EQ(BuildRaggedPayloadPlan(1, 1, 1, 1, zero, negative, zero, zero)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
  EXPECT_EQ(BuildRaggedPayloadPlan(1, 1, 1, 1, negative, one, zero, zero)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);

  const int64_t max[] = {std::numeric_limits<int64_t>::max()};
  const uint64_t capacity = std::numeric_limits<uint64_t>::max();
  EXPECT_EQ(BuildRaggedPayloadPlan(1, 2, capacity, 0, max, one, zero, zero)
                .status()
                .code(),
            absl::StatusCode::kInvalidArgument);
}

TEST(RaggedPutPlanTest, ProducesWindowRelativeOffsetsAndPeerSignalCounts) {
  const int64_t source[] = {1, -1, 2, 0};
  const int64_t destination[] = {4, -1, 1, 0};
  const int64_t send[] = {2, 0, 3, 1};
  const int64_t recv[] = {0, 1, 4, 0};
  const auto plan = BuildRaggedPutPlan(2, {8, 64, 64, 32, 96}, source, send,
                                       destination, recv);
  ASSERT_TRUE(plan.ok()) << plan.status();
  ASSERT_EQ(plan->puts.size(), 3);
  EXPECT_EQ(plan->puts[0].peer, 0);
  EXPECT_EQ(plan->puts[0].source_offset, 8);
  EXPECT_EQ(plan->puts[0].destination_offset, 64);
  EXPECT_EQ(plan->puts[0].bytes, 16);
  EXPECT_EQ(plan->puts[1].peer, 1);
  EXPECT_EQ(plan->puts[1].destination_offset, 40);
  EXPECT_EQ(plan->puts[2].bytes, 8);
  EXPECT_EQ(plan->expected_signals, (std::vector<int>{1, 1}));
}

TEST(RaggedPutPlanTest, RejectsOutOfBoundsPutBeforeSubmission) {
  const int64_t zero[] = {0};
  const int64_t one[] = {1};
  EXPECT_FALSE(
      BuildRaggedPutPlan(1, {8, 8, 8, 8, 16}, one, one, zero, zero).ok());
  EXPECT_FALSE(
      BuildRaggedPutPlan(1, {8, 8, 8, 8, 16}, zero, one, one, zero).ok());
  EXPECT_FALSE(
      BuildRaggedPutPlan(1, {8, 8, 8, 9, 16}, zero, one, zero, zero).ok());
  EXPECT_FALSE(BuildRaggedPutPlan(1, {8, 8, 8, UINT64_MAX, UINT64_MAX}, zero,
                                  one, zero, zero)
                   .ok());
}

TEST(RaggedPutPlanTest, ZeroWidthRowsDoNotIssuePutsOrWaitForSignals) {
  const int64_t zero[] = {0};
  const int64_t one[] = {1};
  const auto plan =
      BuildRaggedPutPlan(1, {0, 0, 0, 0, 0}, zero, one, zero, one);
  ASSERT_TRUE(plan.ok()) << plan.status();
  EXPECT_TRUE(plan->puts.empty());
  EXPECT_EQ(plan->expected_signals, (std::vector<int>{0}));
}

}  // namespace
}  // namespace xla::gpu
