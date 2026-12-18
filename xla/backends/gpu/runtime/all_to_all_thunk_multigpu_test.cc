/* Copyright 2026 The OpenXLA Authors.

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

// Multi-GPU integration tests for AllToAllThunk through NCCL. Requires at
// least kNumDevices GPUs. Command-buffer tests additionally require CUDA 12.9+
// driver/toolkit for CreateChildCommand / UpdateChildCommand support.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <cstdint>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/str_format.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/runtime/all_to_all_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk_multigpu_test_utils.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk_test_utils.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/device_assignment.h"
#include "xla/service/gpu/buffer_allocations.h"
#include "xla/service/shaped_slice.h"
#include "xla/shape_util.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/stream.h"
#include "xla/xla_data.pb.h"

namespace xla::gpu {
namespace {

static constexpr int kNumDevices = 2;
static constexpr int kNumBuffers = kNumDevices;

static AllToAllConfig MakeAllToAllConfig(int num_devices) {
  ReplicaGroup replica_group;
  for (int i = 0; i < num_devices; ++i) {
    replica_group.add_replica_ids(i);
  }

  AllToAllConfig config;
  config.config.operand_element_type =
      std::vector<PrimitiveType>(num_devices, F32);
  config.config.replica_groups = {replica_group};
  config.config.group_mode = COLLECTIVE_OP_GROUP_MODE_CROSS_REPLICA;
  config.has_split_dimension = false;
  return config;
}

static std::vector<BufferAllocation> MakeThunkBufferAllocations(
    int num_devices = kNumDevices) {
  std::vector<BufferAllocation> allocations;
  allocations.reserve(2 * num_devices);
  for (int i = 0; i < 2 * num_devices; ++i) {
    allocations.emplace_back(/*index=*/i, kFloatByteLength, /*color=*/0);
  }
  return allocations;
}

static AllToAllThunk MakeThunk(absl::Span<const BufferAllocation> allocations,
                               bool p2p_memcpy_enabled = false,
                               int num_devices = kNumDevices) {
  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(num_devices);
  for (int i = 0; i < num_devices; ++i) {
    ShapedSlice src_slice{
        BufferAllocation::Slice(&allocations[i], 0, kFloatByteLength),
        ShapeUtil::MakeShape(F32, {kNumElements})};
    ShapedSlice dst_slice{BufferAllocation::Slice(&allocations[num_devices + i],
                                                  0, kFloatByteLength),
                          ShapeUtil::MakeShape(F32, {kNumElements})};
    buffers.push_back(CollectiveThunk::Buffer{.element_count = kNumElements,
                                              .source_buffer = src_slice,
                                              .destination_buffer = dst_slice,
                                              .source_memory_space = 0,
                                              .destination_memory_space = 0});
  }

  return AllToAllThunk(Thunk::ThunkInfo(), MakeAllToAllConfig(num_devices),
                       std::move(buffers), p2p_memcpy_enabled,
                       /*devices_per_host=*/num_devices);
}

using DeviceTestSlot = CollectiveThunkMultiGpuTestState;

static std::vector<int64_t> DeviceBufferSizes(int num_devices) {
  return std::vector<int64_t>(2 * num_devices, kFloatByteLength);
}

static std::vector<BufferAllocation::Index> AllAllocationIndices() {
  std::vector<BufferAllocation::Index> indices;
  indices.reserve(2 * kNumBuffers);
  for (int i = 0; i < 2 * kNumBuffers; ++i) {
    indices.push_back(i);
  }
  return indices;
}

static absl::Span<const se::DeviceAddressBase> SourceBuffers(
    absl::Span<const se::DeviceAddressBase> buffers) {
  return buffers.first(buffers.size() / 2);
}

static absl::Span<const se::DeviceAddressBase> DestinationBuffers(
    absl::Span<const se::DeviceAddressBase> buffers) {
  return buffers.subspan(buffers.size() / 2);
}

static float SourceValue(int source_rank, int target_rank, int phase) {
  return static_cast<float>(phase * 100 + source_rank * 10 + target_rank);
}

static absl::Status FillDeviceBufferWithValue(se::Stream& stream,
                                              se::DeviceAddressBase buffer,
                                              float value) {
  std::vector<float> data(kNumElements, value);
  return FillDeviceBuffer(stream, buffer, data);
}

static absl::Status FillSourceBuffers(
    se::Stream& stream, absl::Span<const se::DeviceAddressBase> src,
    int device_ordinal, int phase) {
  for (int target_rank = 0; target_rank < static_cast<int>(src.size());
       ++target_rank) {
    ABSL_RETURN_IF_ERROR(FillDeviceBufferWithValue(
        stream, src[target_rank],
        SourceValue(/*source_rank=*/device_ordinal, target_rank, phase)));
  }
  return absl::OkStatus();
}

static absl::Status FillDestinationBuffers(
    se::Stream& stream, absl::Span<const se::DeviceAddressBase> dst,
    float value) {
  for (se::DeviceAddressBase buffer : dst) {
    ABSL_RETURN_IF_ERROR(FillDeviceBufferWithValue(stream, buffer, value));
  }
  return absl::OkStatus();
}

static absl::Status PrepareInputs(
    se::Stream& stream, absl::Span<const se::DeviceAddressBase> buffers,
    int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      FillSourceBuffers(stream, SourceBuffers(buffers), device_ordinal, phase));
  return FillDestinationBuffers(stream, DestinationBuffers(buffers), -1.0f);
}

static absl::Status VerifyOutput(se::Stream& stream,
                                 absl::Span<const se::DeviceAddressBase> dst,
                                 int device_ordinal, int phase) {
  for (int source_rank = 0; source_rank < static_cast<int>(dst.size());
       ++source_rank) {
    float expected =
        SourceValue(source_rank, /*target_rank=*/device_ordinal, phase);
    ABSL_ASSIGN_OR_RETURN(
        std::vector<float> output,
        ReadDeviceBuffer(stream, dst[source_rank], kNumElements));
    for (int i = 0; i < kNumElements; ++i) {
      if (output[i] != expected) {
        return absl::InternalError(absl::StrFormat(
            "dst[%d][%d] on device %d = %g, expected %g", source_rank, i,
            device_ordinal, output[i], expected));
      }
    }
  }
  return absl::OkStatus();
}

static absl::Status SetupDeviceSlot(int device_ordinal, DeviceTestSlot& slot,
                                    AllToAllThunk& thunk,
                                    const DeviceAssignment& device_assignment,
                                    int num_devices = kNumDevices) {
  std::vector<int64_t> buffer_sizes = DeviceBufferSizes(num_devices);
  return SetupCollectiveThunkDevice(device_ordinal, num_devices, buffer_sizes,
                                    thunk, device_assignment, slot);
}

static absl::Status RunExecuteOnStreamPhase(
    DeviceTestSlot& slot, AllToAllThunk& thunk, int device_ordinal, int phase,
    TestThunkParams* second_execution = nullptr) {
  const auto& buffers =
      second_execution ? slot.update_buffers : slot.create_buffers;
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, buffers, device_ordinal, phase));

  BufferAllocations allocations =
      MakeBufferAllocations(slot, buffers);
  Thunk::ExecuteParams execute_params = second_execution
      ? Thunk::ExecuteParams::CloneWithNewAllocations(
            second_execution->ExecuteParams(), allocations)
      : MakeExecuteParams(slot, allocations);

  ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, execute_params));
  return VerifyOutput(*slot.stream, DestinationBuffers(buffers),
                      device_ordinal, phase);
}

static absl::Status RunCreatePhase(DeviceTestSlot& slot, AllToAllThunk& thunk,
                                   int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.create_buffers, device_ordinal, phase));

  BufferAllocations allocations =
      MakeBufferAllocations(slot, slot.create_buffers);
  Thunk::ExecuteParams execute_params = MakeExecuteParams(slot, allocations);

  // Warm up NCCL outside stream capture. Reset destination buffers afterward so
  // correctness is verified from command-buffer execution, not from warm-up.
  ABSL_RETURN_IF_ERROR(ExecuteOnStreamAndBlock(thunk, execute_params));
  ABSL_RETURN_IF_ERROR(FillDestinationBuffers(
      *slot.stream, DestinationBuffers(slot.create_buffers), -1.0f));

  ABSL_RETURN_IF_ERROR(RecordCommandBufferCreate(slot, thunk, execute_params));
  ABSL_RETURN_IF_ERROR(SubmitCommandBuffer(slot));
  return VerifyOutput(*slot.stream, DestinationBuffers(slot.create_buffers),
                      device_ordinal, phase);
}

static absl::Status RunUpdatePhase(DeviceTestSlot& slot, AllToAllThunk& thunk,
                                   int device_ordinal, int phase) {
  ABSL_RETURN_IF_ERROR(
      PrepareInputs(*slot.stream, slot.update_buffers, device_ordinal, phase));

  BufferAllocations allocations =
      MakeBufferAllocations(slot, slot.update_buffers);
  Thunk::ExecuteParams execute_params = MakeExecuteParams(slot, allocations);

  ABSL_RETURN_IF_ERROR(RecordCommandBufferUpdate(slot, thunk, execute_params,
                                                 AllAllocationIndices()));
  ABSL_RETURN_IF_ERROR(SubmitCommandBuffer(slot));
  return VerifyOutput(*slot.stream, DestinationBuffers(slot.update_buffers),
                      device_ordinal, phase);
}

TEST(AllToAllThunkMultiGpuTest, ExecuteOnStream) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk = MakeThunk(buffer_allocations);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "alltoall_execute", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunExecuteOnStreamPhase(slots[d], thunk, d,
                                       /*phase=*/1);
      }));
}

class AllToAllP2PMemcpyTest : public ::testing::TestWithParam<int> {};

TEST_P(AllToAllP2PMemcpyTest, ExecuteOnStream) {
  const int num_devices = GetParam();
  if (!HasEnoughGpus(num_devices)) {
    GTEST_SKIP() << "Test requires at least " << num_devices << " GPUs";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(num_devices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations(num_devices);
  AllToAllThunk thunk =
      MakeThunk(buffer_allocations, /*p2p_memcpy_enabled=*/true, num_devices);
  std::vector<DeviceTestSlot> slots(num_devices);

  ASSERT_OK(RunOnDevices(
      num_devices, "alltoall_p2p_execute", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment, num_devices));
        BufferAllocations allocations =
            MakeBufferAllocations(slots[d], slots[d].update_buffers);
        TestThunkParams thunk_params(slots[d].executor, &allocations,
                                     slots[d].stream.get());
        thunk_params.WithCommandBufferTraceStream(slots[d].stream.get())
            .WithCollectiveParams(&*slots[d].collective_params)
            .WithCollectiveCliques(&slots[d].collective_cliques)
            .WithLocalDeviceCount(num_devices);
        ABSL_RETURN_IF_ERROR(thunk.Initialize(thunk_params.InitializeParams()));
        // The first execution must still use its own buffers after the second
        // execution has exchanged a different set of peer addresses.
        ABSL_RETURN_IF_ERROR(
            RunExecuteOnStreamPhase(slots[d], thunk, d, /*phase=*/1));

        return RunExecuteOnStreamPhase(
            slots[d], thunk, d, /*phase=*/2, &thunk_params);
      }));
}

INSTANTIATE_TEST_SUITE_P(AllToAllThunkMultiGpuTest, AllToAllP2PMemcpyTest,
                         ::testing::Values(2, 3));

TEST(AllToAllThunkMultiGpuTest, RecordCommandBufferCreate) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (!IsAtLeastCuda12900(GetGpuExecutor(0))) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk = MakeThunk(buffer_allocations);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "alltoall_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d,
                              /*phase=*/2);
      }));
}

TEST(AllToAllThunkMultiGpuTest, RecordCommandBufferUpdate) {
  if (!HasEnoughGpus(kNumDevices)) {
    GTEST_SKIP() << "Test requires at least " << kNumDevices << " GPUs";
  }
  if (!IsAtLeastCuda12900(GetGpuExecutor(0))) {
    GTEST_SKIP() << "Child command nodes require CUDA 12.9+";
  }

  DeviceAssignment device_assignment = MakeDeviceAssignment(kNumDevices);
  std::vector<BufferAllocation> buffer_allocations =
      MakeThunkBufferAllocations();
  AllToAllThunk thunk = MakeThunk(buffer_allocations);
  std::vector<DeviceTestSlot> slots(kNumDevices);

  ASSERT_OK(
      RunOnDevices(kNumDevices, "alltoall_create", [&](int d) -> absl::Status {
        ABSL_RETURN_IF_ERROR(
            SetupDeviceSlot(d, slots[d], thunk, device_assignment));
        return RunCreatePhase(slots[d], thunk, d,
                              /*phase=*/2);
      }));

  ASSERT_OK(RunOnDevices(kNumDevices, "alltoall_update", [&](int d) {
    return RunUpdatePhase(slots[d], thunk, d, /*phase=*/3);
  }));
}

}  // namespace
}  // namespace xla::gpu
