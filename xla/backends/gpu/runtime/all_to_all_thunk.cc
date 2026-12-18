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

#include "xla/backends/gpu/runtime/all_to_all_thunk.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/base/casts.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_macros.h"
#include "absl/strings/string_view.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "xla/backends/gpu/collectives/gpu_clique_key.h"
#include "xla/backends/gpu/collectives/gpu_collectives.h"
#include "xla/backends/gpu/collectives/gpu_communicator.h"
#include "xla/backends/gpu/runtime/all_to_all_peer_plan.h"
#include "xla/backends/gpu/runtime/collective_execution.h"
#include "xla/backends/gpu/runtime/collective_params.h"
#include "xla/backends/gpu/runtime/collective_thunk.h"
#include "xla/backends/gpu/runtime/collective_thunk.pb.h"
#include "xla/backends/gpu/runtime/thunk.h"
#include "xla/backends/gpu/runtime/thunk.pb.h"
#include "xla/backends/gpu/transforms/collectives/collective_ops_utils.h"
#include "xla/core/collectives/communicator.h"
#include "xla/core/collectives/rank_id.h"
#include "xla/executable_run_options.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_instructions.h"
#include "xla/service/buffer_assignment.h"
#include "xla/service/rendezvous.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/status_macros.h"
#include "xla/stream_executor/device_address.h"
#include "xla/stream_executor/event.h"
#include "xla/stream_executor/stream.h"
#include "xla/tsl/platform/logging.h"
#include "xla/tsl/util/unique_any.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace xla {
namespace gpu {
namespace {

AllToAllConfig GetAllToAllConfig(const HloAllToAllInstruction* instr) {
  AllToAllConfig config;
  config.config = GetCollectiveConfig(instr, std::nullopt);
  config.has_split_dimension = instr->split_dimension().has_value();
  return config;
}

using AllToAllExchangeKey = std::tuple<GpuCliqueKey, RunId, uint64_t>;

absl::Status RunMemCpyAllToAll(
    bool has_split_dimension, std::vector<DeviceBufferPair>& buffers,
    se::Stream& stream, Communicator& comm,
    absl::Span<const se::DeviceAddressBase> destinations,
    const AllToAllExchangeKey& key, RankId rank, se::Event* before,
    se::Event* after, absl::Span<se::Event* const> peer_before,
    absl::Span<se::Event* const> peer_after);

}  // namespace

AllToAllThunk::AllToAllThunk(ThunkInfo thunk_info, const AllToAllConfig& config,
                             std::vector<CollectiveThunk::Buffer> buffers,
                             bool p2p_memcpy_enabled, int /*devices_per_host*/)
    : CollectiveThunk(Thunk::kAllToAll, thunk_info, std::move(buffers)),
      config_(config),
      p2p_memcpy_enabled_(p2p_memcpy_enabled) {
  CHECK_EQ(config_.config.operand_element_type.size(), this->buffers().size());
}

AllToAllThunk::AllToAllThunk(ThunkInfo thunk_info,
                             const HloAllToAllInstruction* instr,
                             std::vector<CollectiveThunk::Buffer> buffers,
                             bool p2p_memcpy_enabled, int /*devices_per_host*/)
    : CollectiveThunk(Thunk::kAllToAll, thunk_info, std::move(buffers)),
      config_(GetAllToAllConfig(instr)),
      p2p_memcpy_enabled_(p2p_memcpy_enabled) {
  CHECK_EQ(config_.config.operand_element_type.size(), this->buffers().size());
}

/*static*/ absl::Status AllToAllThunk::CheckImplementable(
    const HloAllToAllInstruction* instr, int64_t replica_count,
    int64_t partition_count) {
  auto status = [&instr]() -> absl::Status {
    std::optional<uint64_t> split_dim = instr->split_dimension();
    for (HloInstruction* operand : instr->operands()) {
      Shape shape = operand->shape();
      ABSL_RETURN_IF_ERROR(IsValidOperand(shape, Thunk::kAllToAll));
      if (split_dim &&
          !ShapeUtil::IsEffectivelyMostMajorDimension(shape, *split_dim)) {
        return absl::UnimplementedError(absl::Substitute(
            "all-to-all split dim $0 is not the most major in input shape $1",
            *split_dim, shape.ToString(/*print_layout=*/true)));
      }
    }
    return absl::OkStatus();
  };
  return AddOpDescription<AllToAllThunk>(status(), instr, replica_count,
                                         partition_count);
}

/*static*/ CollectiveOpGroupMode AllToAllThunk::GetGroupMode(
    const HloAllToAllInstruction* instr) {
  return GetAllToAllConfig(instr).config.group_mode;
}

absl::Status AllToAllThunk::Initialize(const InitializeParams& params) {
  CHECK_GT(params.local_device_count, 0);
  XLA_VLOG_DEVICE(5, params.executor->device_ordinal())
      << "Local device count : " << params.local_device_count;

  if (IsAllReplicasLocal(params.local_device_count,
                         config_.config.replica_groups,
                         config_.config.group_mode) &&
      p2p_memcpy_enabled_) {
    ABSL_ASSIGN_OR_RETURN(
        GpuCliqueKey clique_key,
        GetGpuCliqueKey(*params.collective_params, config().replica_groups,
                        config().group_mode, communication_id()));

    ABSL_ASSIGN_OR_RETURN(
        Communicator * comm,
        params.collective_cliques->GetComm(
            clique_key, params.collective_params->global_device_id));

    ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm->NumRanks());

    auto* execution = params.execution_scoped_state;
    TF_RET_CHECK(execution != nullptr);
    auto inserted = execution->try_emplace(
        thunk_info().thunk_id, std::in_place_type<DeviceState>);
    auto* state = tsl::any_cast<DeviceState>(&inserted.first->second);
    TF_RET_CHECK(state != nullptr);
    if (!state->before) {
      ABSL_ASSIGN_OR_RETURN(state->before, params.executor->CreateEvent());
    }
    if (!state->after) {
      ABSL_ASSIGN_OR_RETURN(state->after, params.executor->CreateEvent());
    }
    std::optional<RankId> rank =
        clique_key.rank(params.collective_params->global_device_id);
    TF_RET_CHECK(num_ranks > 0 && rank.has_value() && rank->value() < num_ranks);
    ABSL_ASSIGN_OR_RETURN(
        std::vector<DeviceBufferPair> device_buffers,
        ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                               config_.config.operand_element_type));
    AllToAllPeerDestinations local{
        static_cast<int32_t>(rank->value()), {}, state->before.get(),
        state->after.get()};
    local.by_sender.reserve(num_ranks);
    if (config_.has_split_dimension) {
      TF_RET_CHECK(device_buffers.size() == 1);
      const auto& buffer = device_buffers.front();
      TF_RET_CHECK(buffer.element_count % num_ranks == 0);
      const auto count = buffer.element_count / num_ranks;
      for (int sender = 0; sender < num_ranks; ++sender) {
        local.by_sender.push_back(GpuCollectives::Slice(
            buffer.destination_buffer, buffer.element_type, sender * count,
            count));
      }
    } else {
      TF_RET_CHECK(device_buffers.size() == num_ranks);
      for (const auto& buffer : device_buffers) {
        local.by_sender.push_back(buffer.destination_buffer);
      }
    }

    const AllToAllExchangeKey key{clique_key, params.collective_params->run_id,
                                 thunk_info().thunk_id.value()};
    ABSL_ASSIGN_OR_RETURN(
        auto receivers,
        Rendezvous<std::vector<AllToAllPeerDestinations>>(
            "memcpy all-to-all address population", key, local, num_ranks,
            [](absl::Span<const AllToAllPeerDestinations* const> values) {
              std::vector<AllToAllPeerDestinations> result;
              result.reserve(values.size());
              for (const auto* value : values) {
                result.push_back(*value);
              }
              return result;
            }));
    ABSL_ASSIGN_OR_RETURN(auto peer_plan,
                          MakeAllToAllPeerPlan(*receivers, rank->value()));
    state->receive_pointer_map = std::move(peer_plan.destinations);
    state->peer_before = std::move(peer_plan.before);
    state->peer_after = std::move(peer_plan.after);
  }
  return absl::OkStatus();
}

absl::Status AllToAllThunk::RunCollective(const ExecuteParams& params,
                                          const GpuCliqueKey& clique_key,
                                          se::Stream& stream,
                                          Communicator& comm) {
  ABSL_ASSIGN_OR_RETURN(
      std::vector<DeviceBufferPair> device_buffers,
      ConvertToDeviceBuffers(params.buffer_allocations, buffers(),
                             config_.config.operand_element_type));

  if (IsAllReplicasLocal(params.collective_params->local_device_count,
                         config_.config.replica_groups,
                         config_.config.group_mode) &&
      p2p_memcpy_enabled_) {
    auto* execution = params.execution_scoped_state;
    TF_RET_CHECK(execution != nullptr);
    auto state_it = execution->find(thunk_info().thunk_id);
    TF_RET_CHECK(state_it != execution->end());
    auto* state = tsl::any_cast<DeviceState>(&state_it->second);
    TF_RET_CHECK(state != nullptr && state->before && state->after);
    std::optional<RankId> rank =
        clique_key.rank(params.collective_params->global_device_id);
    TF_RET_CHECK(rank.has_value());
    const AllToAllExchangeKey key{clique_key, params.collective_params->run_id,
                                 thunk_info().thunk_id.value()};
    return RunMemCpyAllToAll(
        config_.has_split_dimension, device_buffers, stream, comm,
        state->receive_pointer_map, key, *rank, state->before.get(),
        state->after.get(), state->peer_before, state->peer_after);
  }
  return xla::gpu::RunAllToAll(config_.has_split_dimension, device_buffers,
                               stream, comm);
}

absl::StatusOr<std::unique_ptr<AllToAllThunk>> AllToAllThunk::FromProto(
    ThunkInfo thunk_info, const AllToAllThunkProto& thunk_proto,
    absl::Span<const BufferAllocation> buffer_allocations,
    int /*devices_per_host*/) {
  std::vector<CollectiveThunk::Buffer> buffers;
  buffers.reserve(thunk_proto.buffers_size());
  for (const CollectiveBufferProto& proto : thunk_proto.buffers()) {
    ABSL_ASSIGN_OR_RETURN(
        CollectiveThunk::Buffer buffer,
        CollectiveThunk::Buffer::FromProto(proto, buffer_allocations));
    buffers.push_back(buffer);
  }

  CollectiveConfig config =
      CollectiveConfig::FromProto(thunk_proto.collective_config());

  return std::make_unique<AllToAllThunk>(
      std::move(thunk_info),
      AllToAllConfig{config, thunk_proto.has_split_dimension()}, buffers,
      thunk_proto.p2p_memcpy_enabled(), devices_per_host);
}

absl::StatusOr<ThunkProto> AllToAllThunk::ToProto() const {
  ThunkProto proto;
  *proto.mutable_thunk_info() = thunk_info().ToProto();

  AllToAllThunkProto* thunk_proto = proto.mutable_all_to_all_thunk();

  for (const Buffer& buffer : buffers()) {
    ABSL_ASSIGN_OR_RETURN(*thunk_proto->add_buffers(), buffer.ToProto());
  }

  *thunk_proto->mutable_collective_config() = config_.config.ToProto();

  thunk_proto->set_has_split_dimension(has_split_dimension());
  thunk_proto->set_p2p_memcpy_enabled(p2p_memcpy_enabled_);

  return proto;
}

absl::Status RunAllToAll(bool has_split_dimension,
                         std::vector<DeviceBufferPair>& buffers,
                         se::Stream& stream, Communicator& comm) {
  int device_ordinal = stream.parent()->device_ordinal();
  XLA_VLOG_DEVICE(3, device_ordinal)
      << "Performing all-to-all, has_split_dimension: " << has_split_dimension;

  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());

  PrimitiveType element_type = buffers[0].element_type;
  int64_t element_count = buffers[0].element_count;

  // All buffers must have the same element type and count.
  bool all_buffers_match = absl::c_all_of(buffers, [&](const auto& buffer) {
    return buffer.element_type == element_type &&
           buffer.element_count == element_count;
  });

  if (!all_buffers_match) {
    return InvalidArgument(
        "All buffers must have the same element type and count");
  }

  // AllToAll can operate in two modes. Either it specifies a split dimension,
  // in which case inputs are split and outputs concatenated in that dimension
  // (here, we only support dimension 0), or it takes a list of inputs
  // and produces a tuple of outputs.
  absl::InlinedVector<se::DeviceAddressBase, 4> send_buffers;
  absl::InlinedVector<se::DeviceAddressBase, 4> recv_buffers;

  bool is_rma = absl::c_all_of(
      buffers, [](const DeviceBufferPair& buffer) { return buffer.IsRMA(); });

  auto* gpu_comm = absl::down_cast<GpuCommunicator*>(&comm);
  if (has_split_dimension) {
    TF_RET_CHECK(element_count % num_ranks == 0)
        << "Buffer element count must be an exact multiple of the number of "
           "participants";
    size_t chunk_element_count = element_count / num_ranks;

    for (const DeviceBufferPair& buffer : buffers) {
      for (int peer = 0; peer < num_ranks; ++peer) {
        send_buffers.push_back(GpuCollectives::Slice(
            buffer.source_buffer, element_type, peer * chunk_element_count,
            chunk_element_count));
        recv_buffers.push_back(GpuCollectives::Slice(
            buffer.destination_buffer, element_type, peer * chunk_element_count,
            chunk_element_count));
      }
    }

    auto future = gpu_comm->GroupExecute([&]() -> absl::Status {
      return gpu_comm->LaunchAllToAll(
          std::move(send_buffers), std::move(recv_buffers), element_type,
          chunk_element_count, GpuCollectives::On(stream), is_rma);
    });
    ABSL_RETURN_IF_ERROR(future.Await());
  } else {
    for (const DeviceBufferPair& buffer : buffers) {
      send_buffers.push_back(buffer.source_buffer);
      recv_buffers.push_back(buffer.destination_buffer);
    }

    auto future = gpu_comm->GroupExecute([&]() -> absl::Status {
      return gpu_comm->LaunchAllToAll(
          std::move(send_buffers), std::move(recv_buffers), element_type,
          element_count, GpuCollectives::On(stream), is_rma);
    });
    ABSL_RETURN_IF_ERROR(future.Await());
  }

  return absl::OkStatus();
}

namespace {

// Syncs one phase without mixing concurrent runs or reusing the event from
// the other phase of the collective.
absl::Status SyncProgress(absl::string_view name, bool after,
                          const AllToAllExchangeKey& key, int64_t num_ranks,
                          se::Stream& stream, se::Event* event,
                          absl::Span<se::Event* const> events) {
  ABSL_RETURN_IF_ERROR(stream.RecordEvent(event));
  ABSL_RETURN_IF_ERROR(Rendezvous(name, std::tuple_cat(key, std::tuple{after}),
                                  num_ranks));

  // Wait for all devices to reach the corresponding events.
  for (se::Event* e : events) {
    ABSL_RETURN_IF_ERROR(stream.WaitFor(e));
  }
  return absl::OkStatus();
}

absl::Status RunMemCpyAllToAll(
    bool has_split_dimension, std::vector<DeviceBufferPair>& buffers,
    se::Stream& stream, Communicator& comm,
    absl::Span<const se::DeviceAddressBase> destinations,
    const AllToAllExchangeKey& key, RankId rank, se::Event* before,
    se::Event* after, absl::Span<se::Event* const> peer_before,
    absl::Span<se::Event* const> peer_after) {
  int device_ordinal = stream.parent()->device_ordinal();
  XLA_VLOG_DEVICE(3, device_ordinal) << "Performing mem-copy-all-to-all";
  ABSL_ASSIGN_OR_RETURN(int32_t num_ranks, comm.NumRanks());
  TF_RET_CHECK(destinations.size() == num_ranks);
  ABSL_RETURN_IF_ERROR(SyncProgress("before memcpy all-to-all", false, key,
                                    num_ranks, stream, before, peer_before));

  // AllToAll can operate in two modes. Either it specifies a split dimension,
  // in which case inputs are split and outputs concatenated in that dimension
  // (here, we only support dimension 0), or it takes a list of inputs
  // and produces a tuple of outputs.
  if (has_split_dimension) {
    for (DeviceBufferPair& buffer : buffers) {
      TF_RET_CHECK(buffer.element_count % num_ranks == 0)
          << "Buffer was not an exact multiple of the number of participants.";
      size_t chunk_element_count = buffer.element_count / num_ranks;

      for (int peer = 0; peer < num_ranks; ++peer) {
        se::DeviceAddressBase send_slice = GpuCollectives::Slice(
            buffer.source_buffer, buffer.element_type,
            peer * chunk_element_count, chunk_element_count);
        se::DeviceAddressBase dst_addr = destinations[peer];
        ABSL_RETURN_IF_ERROR(
            stream.MemcpyD2D(&dst_addr, send_slice, send_slice.size()));
      }
    }
  } else {
    TF_RET_CHECK(buffers.size() == num_ranks)
        << "Number of inputs didn't match the number of participants.";

    for (int peer = 0; peer < num_ranks; ++peer) {
      auto buffer_idx = (rank.value() + peer) % num_ranks;
      // double buffer, exchange data with peer
      se::DeviceAddressBase dst_addr = destinations[buffer_idx];
      ABSL_RETURN_IF_ERROR(
          stream.MemcpyD2D(&dst_addr, buffers[buffer_idx].source_buffer,
                           buffers[buffer_idx].source_buffer.size()));
    }
  }

  ABSL_RETURN_IF_ERROR(SyncProgress("after memcpy all-to-all", true, key,
                                    num_ranks, stream, after, peer_after));

  return absl::OkStatus();
}

}  // namespace
}  // namespace gpu
}  // namespace xla
