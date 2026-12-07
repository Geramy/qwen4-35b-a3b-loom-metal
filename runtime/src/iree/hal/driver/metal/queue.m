// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/queue.h"

#include <inttypes.h>
#include <string.h>

#include "iree/async/frontier.h"
#include "iree/async/frontier_tracker.h"
#include "iree/async/operation.h"
#include "iree/async/operations/semaphore.h"
#include "iree/async/proactor.h"
#include "iree/base/threading/thread.h"
#include "iree/hal/driver/metal/command_buffer.h"
#include "iree/hal/driver/metal/queue_policy.h"
#include "iree/hal/driver/metal/recording.h"
#include "iree/hal/driver/metal/semaphore.h"
#include "iree/hal/driver/metal/slab_provider.h"
#include "iree/hal/driver/metal/transient_buffer.h"
#include "iree/hal/pool_wait.h"
#include "iree/hal/utils/file_transfer.h"
#include "iree/hal/utils/resource_set.h"

//===----------------------------------------------------------------------===//
// Queue operation records
//===----------------------------------------------------------------------===//

typedef struct iree_hal_metal_queue_op_t {
  // Must be first: the proactor completes this operation.
  iree_async_semaphore_wait_operation_t wait_operation;
  iree_hal_metal_queue_t* queue;
  iree_hal_metal_queue_op_type_t type;
  // Epoch reserved at submission; published to the frontier tracker at
  // completion.
  uint64_t epoch;
  // One reference for the operation and one held across GPU commit.
  iree_atomic_int32_t reference_count;
  // Storage for semaphore lists and captured payloads.
  iree_arena_allocator_t arena;
  // Retains buffers, executables, command buffers, and host-call resources.
  iree_hal_resource_set_t* resource_set;
  // Retained semaphore lists stored in |arena|.
  iree_hal_semaphore_list_t wait_semaphore_list;
  iree_hal_semaphore_list_t signal_semaphore_list;
  // Waits were encoded as GPU event waits and must be checked for failure when
  // the command buffer retires.
  bool waits_encoded;
  // Status published once the waits are reached on the host, when an
  // operation with encodable waits must complete without a command buffer.
  iree_status_t deferred_status;
  // Time the operation was deferred to the proactor; journal only.
  iree_time_t journal_defer_time;
  union {
    struct {
      // Transient recording owned by queue-level operations.
      iree_hal_metal_recording_t recording;
      bool owns_recording;
      // Retained command buffer executed by queue_execute, or NULL.
      iree_hal_command_buffer_t* command_buffer;
      // Binding table copy stored in |arena|; buffers retained.
      iree_hal_buffer_binding_table_t binding_table;
      // Per-execution staging memory for binding tables and update payloads.
      id<MTLBuffer> staging;
    } gpu;
    struct {
      iree_host_size_t count;
      // Operations with captured regions, patterns, and update payloads.
      iree_hal_transfer_operation_t* operations;
    } transfer;
    struct {
      iree_hal_host_call_t call;
      uint64_t args[4];
      iree_hal_host_call_flags_t flags;
    } host_call;
    struct {
      iree_hal_pool_t* pool;
      iree_host_size_t count;
      iree_hal_pool_reservation_request_t* requests;
      iree_hal_buffer_t** transient_buffers;
      iree_hal_pool_reservation_t* reservations;
      iree_hal_pool_acquire_info_t* acquire_infos;
      iree_hal_buffer_t** backing_buffers;
      // Joins inline and asynchronous acquisition completion.
      iree_atomic_int32_t pending;
      iree_status_t acquire_status;
      iree_hal_pool_acquire_result_t acquire_result;
      bool reservations_held;
      // Capacity observation reused across retries.
      iree_hal_pool_wait_t* capacity_wait;
      bool capacity_prepared;
      // Reuse frontier wait for OK_NEEDS_WAIT acquisitions.
      iree_async_frontier_t* wait_frontier;
      iree_async_frontier_waiter_t frontier_waiter;
      bool frontier_wait_pending;
    } alloca;
    struct {
      iree_hal_pool_t* pool;
      iree_host_size_t count;
      iree_hal_buffer_t** buffers;
      iree_hal_pool_reservation_t* reservations;
      // Deallocation captures were taken and must be aborted if unissued.
      bool marks_owned;
    } dealloca;
    struct {
      // Captured bindings and descriptions stored in |arena|; files, buffers
      // and indirect metadata buffers are retained by |resource_set|.
      iree_hal_file_transfer_batch_t batch;
      // READ moves file bytes into buffers; WRITE moves buffers into files.
      iree_hal_memory_access_t access;
    } file;
    struct {
      // Retained by |resource_set|; the tick is stored at |target_offset|.
      iree_hal_buffer_t* target_buffer;
      iree_device_size_t target_offset;
    } timestamp;
  };
} iree_hal_metal_queue_op_t;

static void iree_hal_metal_queue_wait_completion(void* user_data,
                                                 iree_async_operation_t* base_operation,
                                                 iree_status_t status,
                                                 iree_async_completion_flags_t flags);

static const iree_async_frontier_t* iree_hal_metal_queue_build_frontier(
    iree_hal_metal_queue_t* queue, uint64_t epoch, iree_async_single_frontier_t* out_frontier) {
  if (!queue->frontier_tracker) {
    return NULL;
  }
  iree_async_single_frontier_initialize(out_frontier, queue->axis, epoch);
  return iree_async_single_frontier_as_const_frontier(out_frontier);
}

static void iree_hal_metal_queue_advance_tracker(iree_hal_metal_queue_t* queue, uint64_t epoch) {
  if (!queue->frontier_tracker) {
    return;
  }
  iree_async_frontier_tracker_advance(queue->frontier_tracker, queue->axis, epoch);
}

static iree_status_t iree_hal_metal_queue_clone_semaphore_list(
    iree_arena_allocator_t* arena, iree_hal_semaphore_list_t source,
    iree_hal_semaphore_list_t* out_list) {
  *out_list = iree_hal_semaphore_list_empty();
  if (!source.count) {
    return iree_ok_status();
  }
  iree_hal_semaphore_t** semaphores = NULL;
  uint64_t* values = NULL;
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, source.count, sizeof(*semaphores), (void**)&semaphores));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate_array(arena, source.count, sizeof(*values), (void**)&values));
  for (iree_host_size_t i = 0; i < source.count; ++i) {
    semaphores[i] = source.semaphores[i];
    iree_hal_semaphore_retain(semaphores[i]);
    values[i] = source.payload_values[i];
  }
  out_list->count = source.count;
  out_list->semaphores = semaphores;
  out_list->payload_values = values;
  return iree_ok_status();
}

static void iree_hal_metal_queue_op_release_waits(iree_hal_metal_queue_op_t* op) {
  iree_hal_semaphore_list_release(op->wait_semaphore_list);
  op->wait_semaphore_list = iree_hal_semaphore_list_empty();
}

static void iree_hal_metal_queue_op_free(iree_hal_metal_queue_op_t* op) {
  iree_allocator_t host_allocator = op->queue->host_allocator;
  switch (op->type) {
    case IREE_HAL_METAL_QUEUE_OP_GPU:
      if (op->gpu.owns_recording) {
        iree_hal_metal_recording_deinitialize(&op->gpu.recording);
      }
      [op->gpu.staging release];
      break;
    case IREE_HAL_METAL_QUEUE_OP_ALLOCA:
      if (op->alloca.capacity_prepared) {
        iree_hal_pool_wait_abort(op->alloca.capacity_wait);
      }
      if (op->alloca.capacity_wait) {
        iree_hal_pool_wait_free(op->alloca.capacity_wait);
      }
      for (iree_host_size_t i = 0; op->alloca.reservations_held && i < op->alloca.count; ++i) {
        iree_hal_pool_release_reservations(op->alloca.pool, 1, &op->alloca.reservations[i],
                                           op->alloca.acquire_infos[i].reuse_frontier);
      }
      for (iree_host_size_t i = 0; op->alloca.backing_buffers && i < op->alloca.count; ++i) {
        iree_hal_buffer_release(op->alloca.backing_buffers[i]);
      }
      break;
    case IREE_HAL_METAL_QUEUE_OP_DEALLOCA:
      if (op->dealloca.marks_owned) {
        for (iree_host_size_t i = 0; i < op->dealloca.count; ++i) {
          iree_hal_buffer_allocation_abort_dealloca(op->dealloca.buffers[i]);
        }
      }
      break;
    default:
      break;
  }
  if (op->resource_set) {
    iree_hal_resource_set_free(op->resource_set);
  }
  iree_status_free(op->deferred_status);
  iree_hal_metal_queue_op_release_waits(op);
  iree_hal_semaphore_list_release(op->signal_semaphore_list);
  iree_arena_deinitialize(&op->arena);
  iree_allocator_free(host_allocator, op);
}

static void iree_hal_metal_queue_op_release(iree_hal_metal_queue_op_t* op) {
  if (iree_atomic_fetch_sub(&op->reference_count, 1, iree_memory_order_acq_rel) == 1) {
    iree_hal_metal_queue_op_free(op);
  }
}

// Publishes the operation's completion: signals (or fails with |status|) the
// signal semaphores, advances the frontier tracker, and drops the operation
// reference.
static void iree_hal_metal_queue_op_release_resources(iree_hal_metal_queue_op_t* op) {
  if (op->type == IREE_HAL_METAL_QUEUE_OP_GPU && op->gpu.owns_recording) {
    iree_hal_metal_recording_deinitialize(&op->gpu.recording);
    op->gpu.owns_recording = false;
  }
  if (op->resource_set) {
    iree_hal_resource_set_free(op->resource_set);
    op->resource_set = NULL;
  }
  iree_hal_metal_queue_op_release_waits(op);
}

static void iree_hal_metal_queue_op_complete(iree_hal_metal_queue_op_t* op, iree_status_t status) {
  iree_hal_metal_queue_op_release_resources(op);
  if (iree_status_is_ok(status)) {
    iree_async_single_frontier_t frontier_storage;
    const iree_async_frontier_t* frontier =
        iree_hal_metal_queue_build_frontier(op->queue, op->epoch, &frontier_storage);
    status = iree_hal_semaphore_list_signal(op->signal_semaphore_list, frontier);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_semaphore_list_fail(op->signal_semaphore_list, status);
  }
  iree_hal_metal_queue_advance_tracker(op->queue, op->epoch);
  iree_hal_metal_queue_op_release(op);
}

static iree_status_t iree_hal_metal_queue_op_allocate(
    iree_hal_metal_queue_t* queue, iree_hal_metal_queue_op_type_t type,
    iree_hal_semaphore_list_t wait_semaphore_list, iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_metal_queue_op_t** out_op) {
  *out_op = NULL;
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(queue->host_allocator, sizeof(*op), (void**)&op));
  memset(op, 0, sizeof(*op));
  op->queue = queue;
  op->type = type;
  iree_atomic_store(&op->reference_count, 1, iree_memory_order_relaxed);
  iree_arena_initialize(&queue->block_pool, &op->arena);
  iree_status_t status = iree_hal_resource_set_allocate(&queue->block_pool, &op->resource_set);
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_queue_clone_semaphore_list(&op->arena, wait_semaphore_list,
                                                       &op->wait_semaphore_list);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_metal_queue_clone_semaphore_list(&op->arena, signal_semaphore_list,
                                                       &op->signal_semaphore_list);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  op->epoch = (uint64_t)iree_atomic_fetch_add(&queue->epoch, 1, iree_memory_order_acq_rel) + 1;
  *out_op = op;
  return iree_ok_status();
}

static const char* iree_hal_metal_queue_op_type_name(iree_hal_metal_queue_op_type_t type) {
  switch (type) {
    case IREE_HAL_METAL_QUEUE_OP_BARRIER:
      return "barrier";
    case IREE_HAL_METAL_QUEUE_OP_GPU:
      return "gpu";
    case IREE_HAL_METAL_QUEUE_OP_HOST_TRANSFER:
      return "host_transfer";
    case IREE_HAL_METAL_QUEUE_OP_HOST_CALL:
      return "host_call";
    case IREE_HAL_METAL_QUEUE_OP_ALLOCA:
      return "alloca";
    case IREE_HAL_METAL_QUEUE_OP_DEALLOCA:
      return "dealloca";
    case IREE_HAL_METAL_QUEUE_OP_HOST_FILE:
      return "host_file";
    case IREE_HAL_METAL_QUEUE_OP_HOST_TIMESTAMP:
      return "host_timestamp";
  }
  return "unknown";
}

// Journals that |op| is waiting before it can issue. Call before handing the
// operation to a waiter that may complete it inline.
static void iree_hal_metal_queue_journal_defer(iree_hal_metal_queue_op_t* op, const char* reason) {
  iree_hal_metal_journal_t* journal = op->queue->journal;
  if (!journal) {
    return;
  }
  op->journal_defer_time = iree_time_now();
  iree_hal_metal_journal_record_defer(journal, op->epoch,
                                      iree_hal_metal_queue_op_type_name(op->type), reason,
                                      (uint32_t)op->wait_semaphore_list.count);
}

// Journals that a deferred |op| resumed with |status|.
static void iree_hal_metal_queue_journal_resume(iree_hal_metal_queue_op_t* op,
                                                iree_status_t status) {
  iree_hal_metal_journal_t* journal = op->queue->journal;
  if (!journal || !op->journal_defer_time) {
    return;
  }
  iree_hal_metal_journal_record_resume(journal, op->epoch, iree_time_now() - op->journal_defer_time,
                                       iree_status_code(status));
  op->journal_defer_time = 0;
}

//===----------------------------------------------------------------------===//
// GPU execution
//===----------------------------------------------------------------------===//

static const char* iree_hal_metal_command_buffer_status_name(MTLCommandBufferStatus status) {
  switch (status) {
    case MTLCommandBufferStatusNotEnqueued:
      return "not_enqueued";
    case MTLCommandBufferStatusEnqueued:
      return "enqueued";
    case MTLCommandBufferStatusCommitted:
      return "committed";
    case MTLCommandBufferStatusScheduled:
      return "scheduled";
    case MTLCommandBufferStatusCompleted:
      return "completed";
    case MTLCommandBufferStatusError:
      return "error";
  }
  return "unknown";
}

static const char* iree_hal_metal_encoder_error_state_name(MTLCommandEncoderErrorState state) {
  switch (state) {
    case MTLCommandEncoderErrorStateUnknown:
      return "unknown";
    case MTLCommandEncoderErrorStateCompleted:
      return "completed";
    case MTLCommandEncoderErrorStateAffected:
      return "affected";
    case MTLCommandEncoderErrorStatePending:
      return "pending";
    case MTLCommandEncoderErrorStateFaulted:
      return "faulted";
  }
  return "unknown";
}

// Formats the per-encoder execution states Metal attaches to a failed command
// buffer created with MTLCommandBufferErrorOptionEncoderExecutionStatus as
// "label:state[debug group>...];...". With journal debug groups the debug
// groups name the dispatch that was executing.
static void iree_hal_metal_queue_format_encoder_states(NSError* error, char* buffer,
                                                       iree_host_size_t capacity) {
  buffer[0] = 0;
  NSArray* infos = error.userInfo[MTLCommandBufferEncoderInfoErrorKey];
  iree_host_size_t length = 0;
  for (id<MTLCommandBufferEncoderInfo> info in infos) {
    if (length + 1 >= capacity) {
      break;
    }
    NSString* signposts = [info.debugSignposts componentsJoinedByString:@">"];
    const int n = iree_snprintf(buffer + length, capacity - length, "%s%s:%s[%s]",
                                length ? ";" : "", info.label ? info.label.UTF8String : "",
                                iree_hal_metal_encoder_error_state_name(info.errorState),
                                signposts ? signposts.UTF8String : "");
    if (n < 0) {
      break;
    }
    length = iree_min(length + (iree_host_size_t)n, capacity - 1);
  }
}

static void iree_hal_metal_queue_journal_complete(iree_hal_metal_journal_t* journal,
                                                  const iree_hal_metal_journal_ticket_t* ticket,
                                                  id<MTLCommandBuffer> buffer,
                                                  iree_status_code_t status_code) {
  @autoreleasepool {
    iree_hal_metal_journal_completion_t completion;
    memset(&completion, 0, sizeof(completion));
    completion.status = iree_hal_metal_command_buffer_status_name(buffer.status);
    completion.status_code = status_code;
    char encoder_states[512];
    NSError* error = buffer.error;
    if (error) {
      completion.error_domain = error.domain.UTF8String;
      completion.error_code = (int64_t)error.code;
      completion.error_description = error.localizedDescription.UTF8String;
      iree_hal_metal_queue_format_encoder_states(error, encoder_states, sizeof(encoder_states));
      completion.encoder_states = encoder_states[0] ? encoder_states : NULL;
    }
    completion.gpu_start_seconds = buffer.GPUStartTime;
    completion.gpu_end_seconds = buffer.GPUEndTime;
    completion.kernel_start_seconds = buffer.kernelStartTime;
    completion.kernel_end_seconds = buffer.kernelEndTime;
    iree_hal_metal_journal_record_complete(journal, ticket, &completion);
  }
}

static void iree_hal_metal_queue_dealloca_release(iree_hal_metal_queue_op_t* op);

// |journal_ticket| is NULL when journaling is off.
static void iree_hal_metal_queue_gpu_completed(
    iree_hal_metal_queue_op_t* op, id<MTLCommandBuffer> buffer,
    const iree_hal_metal_journal_ticket_t* journal_ticket) {
  iree_status_t status = iree_ok_status();
  if (buffer.status == MTLCommandBufferStatusError) {
    NSError* error = buffer.error;
    status = iree_make_status(IREE_STATUS_INTERNAL, "Metal command buffer failed: %s",
                              error ? [[error localizedDescription] UTF8String] : "unknown error");
  }
  // GPU event waits are released when a producer fails; the producer's failure
  // must then propagate instead of this submission's results.
  for (iree_host_size_t i = 0;
       iree_status_is_ok(status) && op->waits_encoded && i < op->wait_semaphore_list.count; ++i) {
    uint64_t value = 0;
    status = iree_hal_semaphore_query(op->wait_semaphore_list.semaphores[i], &value);
  }
  if (iree_status_is_ok(status) && op->type == IREE_HAL_METAL_QUEUE_OP_DEALLOCA) {
    // The encoded waits retired every prior use of the storage: release it
    // now, before the signals publish. A failed wait leaves the storage
    // allocated exactly as a failed host wait does.
    iree_hal_metal_queue_dealloca_release(op);
  }
  iree_hal_metal_queue_t* queue = op->queue;
  if (journal_ticket) {
    iree_hal_metal_queue_journal_complete(queue->journal, journal_ticket, buffer,
                                          iree_status_code(status));
  }
  iree_hal_metal_queue_op_complete(op, status);
  iree_atomic_fetch_sub(&queue->gpu_inflight_count, 1, iree_memory_order_release);
}

static const iree_hal_metal_recording_t* iree_hal_metal_queue_op_recording(
    iree_hal_metal_queue_op_t* op) {
  return op->gpu.command_buffer ? iree_hal_metal_command_buffer_recording(op->gpu.command_buffer)
                                : &op->gpu.recording;
}

static void iree_hal_metal_queue_journal_summarize(
    iree_hal_metal_queue_op_t* op, const iree_hal_metal_recording_t* recording,
    iree_hal_metal_journal_submission_t* submission) {
  iree_hal_metal_journal_submission_initialize("execute", submission);
  iree_hal_metal_recording_summarize(recording, op->gpu.binding_table, submission);
  if (!op->gpu.command_buffer) {
    submission->origin = submission->dispatch_count ? "dispatch" : "transfer";
  }
  submission->epoch = op->epoch;
  submission->wait_count = (uint32_t)op->wait_semaphore_list.count;
  submission->encoded_wait_count = op->waits_encoded ? submission->wait_count : 0;
  submission->signal_count = (uint32_t)op->signal_semaphore_list.count;
}

//===----------------------------------------------------------------------===//
// Profiling
//===----------------------------------------------------------------------===//

struct iree_hal_metal_queue_profile_t {
  // Borrowed from the device for the session lifetime.
  iree_hal_metal_profile_recorder_t* recorder;
  iree_hal_metal_profile_stage_mode_t stage_mode;
  // Retained timestamp counter set sampled at encoder boundaries.
  id<MTLCounterSet> counter_set;
  // Guards |free_sample_buffers|.
  iree_slim_mutex_t mutex;
  // Resolved sample buffers available for reuse; creating one per submission
  // would put a driver allocation on every profiled commit.
  NSMutableArray<id<MTLCounterSampleBuffer>>* free_sample_buffers;
};

// Returns a new shared-storage sample buffer, or nil with |out_status| set.
static id<MTLCounterSampleBuffer> iree_hal_metal_queue_profile_new_sample_buffer(
    iree_hal_metal_queue_t* queue, iree_hal_metal_queue_profile_t* profile,
    iree_status_t* out_status) {
  *out_status = iree_ok_status();
  MTLCounterSampleBufferDescriptor* descriptor =
      [[MTLCounterSampleBufferDescriptor new] autorelease];
  descriptor.counterSet = profile->counter_set;
  descriptor.storageMode = MTLStorageModeShared;
  descriptor.sampleCount = IREE_HAL_METAL_PROFILE_SAMPLES_PER_BUFFER;
  descriptor.label = @"iree.hal.metal.profile";
  NSError* error = nil;
  id<MTLCounterSampleBuffer> buffer = [queue->device newCounterSampleBufferWithDescriptor:descriptor
                                                                                    error:&error];
  if (!buffer) {
    *out_status = iree_make_status(
        IREE_STATUS_RESOURCE_EXHAUSTED, "Metal counter sample buffer creation failed: %s",
        error ? error.localizedDescription.UTF8String : "unknown error");
  }
  return buffer;
}

id<MTLCounterSet> iree_hal_metal_stage_timestamp_counter_set(id<MTLDevice> device) {
  if (![device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) {
    return nil;
  }
  for (id<MTLCounterSet> candidate in device.counterSets) {
    if ([candidate.name isEqualToString:MTLCommonCounterSetTimestamp]) {
      return candidate;
    }
  }
  return nil;
}

iree_status_t iree_hal_metal_queue_profiling_begin(iree_hal_metal_queue_t* queue,
                                                   iree_hal_metal_profile_recorder_t* recorder,
                                                   iree_hal_metal_profile_stage_mode_t stage_mode) {
  if (queue->profile) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "Metal queue profiling is already active");
  }
  id<MTLCounterSet> counter_set = nil;
  if (iree_hal_metal_profile_recorder_captures_dispatches(recorder)) {
    counter_set = iree_hal_metal_stage_timestamp_counter_set(queue->device);
    if (!counter_set) {
      return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                              "Metal device cannot sample timestamps at encoder boundaries");
    }
  }
  iree_hal_metal_queue_profile_t* profile = NULL;
  IREE_RETURN_IF_ERROR(
      iree_allocator_malloc(queue->host_allocator, sizeof(*profile), (void**)&profile));
  memset(profile, 0, sizeof(*profile));
  profile->recorder = recorder;
  profile->stage_mode = stage_mode;
  profile->counter_set = [counter_set retain];
  iree_slim_mutex_initialize(&profile->mutex);
  profile->free_sample_buffers = [NSMutableArray new];
  iree_status_t status = iree_ok_status();
  if (counter_set) {
    // Creating the first buffer up front fails begin instead of the first
    // profiled submission when the device refuses timestamp sampling.
    @autoreleasepool {
      id<MTLCounterSampleBuffer> buffer =
          iree_hal_metal_queue_profile_new_sample_buffer(queue, profile, &status);
      if (buffer) {
        [profile->free_sample_buffers addObject:buffer];
        [buffer release];
      }
    }
  }
  if (iree_status_is_ok(status)) {
    queue->profile = profile;
  } else {
    queue->profile = profile;
    iree_hal_metal_queue_profiling_end(queue);
  }
  return status;
}

void iree_hal_metal_queue_profiling_end(iree_hal_metal_queue_t* queue) {
  iree_hal_metal_queue_profile_t* profile = queue->profile;
  if (!profile) {
    return;
  }
  queue->profile = NULL;
  // Completion handlers of profiled submissions use |profile| until just
  // before they retire.
  while (iree_atomic_load(&queue->gpu_inflight_count, iree_memory_order_acquire) != 0) {
    iree_thread_yield();
  }
  [profile->free_sample_buffers release];
  [profile->counter_set release];
  iree_slim_mutex_deinitialize(&profile->mutex);
  iree_allocator_free(queue->host_allocator, profile);
}

// Appends |count| sample buffers to |out_buffers|, reusing resolved ones.
static iree_status_t iree_hal_metal_queue_profile_acquire_sample_buffers(
    iree_hal_metal_queue_t* queue, iree_hal_metal_queue_profile_t* profile, uint32_t count,
    NSMutableArray<id<MTLCounterSampleBuffer>>* out_buffers) {
  iree_slim_mutex_lock(&profile->mutex);
  while (out_buffers.count < count && profile->free_sample_buffers.count) {
    [out_buffers addObject:profile->free_sample_buffers.lastObject];
    [profile->free_sample_buffers removeLastObject];
  }
  iree_slim_mutex_unlock(&profile->mutex);
  iree_status_t status = iree_ok_status();
  while (iree_status_is_ok(status) && out_buffers.count < count) {
    id<MTLCounterSampleBuffer> buffer =
        iree_hal_metal_queue_profile_new_sample_buffer(queue, profile, &status);
    if (buffer) {
      [out_buffers addObject:buffer];
      [buffer release];
    }
  }
  return status;
}

static void iree_hal_metal_queue_profile_release_sample_buffers(
    iree_hal_metal_queue_profile_t* profile, NSArray<id<MTLCounterSampleBuffer>>* buffers) {
  iree_slim_mutex_lock(&profile->mutex);
  [profile->free_sample_buffers addObjectsFromArray:buffers];
  iree_slim_mutex_unlock(&profile->mutex);
}

// Writes the executable and command-buffer metadata naming |recording|'s
// commands. Command-buffer metadata is written once per session; direct queue
// operations only need their executables.
static iree_status_t iree_hal_metal_queue_profile_record_metadata(
    iree_hal_metal_queue_profile_t* profile, iree_hal_metal_queue_op_t* op,
    const iree_hal_metal_recording_t* recording) {
  iree_hal_metal_profile_recorder_t* recorder = profile->recorder;
  if (!iree_hal_metal_profile_recorder_emits_metadata(recorder)) {
    return iree_ok_status();
  }
  iree_hal_command_buffer_t* command_buffer = op->gpu.command_buffer;
  if (!command_buffer) {
    return iree_hal_metal_recording_record_profile_executables(recording, recorder);
  }
  const uint64_t command_buffer_id = iree_hal_command_buffer_profile_id(command_buffer);
  if (iree_hal_metal_profile_recorder_has_command_buffer(recorder, command_buffer_id)) {
    return iree_ok_status();
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_recording_record_profile_executables(recording, recorder));
  iree_hal_profile_command_buffer_record_t record =
      iree_hal_profile_command_buffer_record_default();
  record.command_buffer_id = command_buffer_id;
  record.mode = iree_hal_command_buffer_mode(command_buffer);
  record.command_categories = iree_hal_command_buffer_allowed_categories(command_buffer);
  record.queue_family_ordinal = 0;
  record.physical_device_ordinal = 0;
  iree_host_size_t operation_count = 0;
  iree_hal_profile_command_operation_record_t* operations = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_recording_profile_operations(
      recording, command_buffer_id, op->queue->host_allocator, &operation_count, &operations));
  iree_status_t status = iree_hal_metal_profile_recorder_record_command_buffer(
      recorder, &record, operation_count, operations);
  iree_allocator_free(op->queue->host_allocator, operations);
  return status;
}

// Resolves the stage timestamps of a completed profiled submission and
// appends one dispatch event per stage. Returns the sample buffers to the
// pool. Failures are dropped: profiling never fails the workload.
static void iree_hal_metal_queue_profile_complete(
    iree_hal_metal_queue_profile_t* profile, const iree_hal_metal_profile_submission_t* submission,
    iree_host_size_t stage_count, const iree_hal_metal_profile_stage_t* stages,
    NSArray<id<MTLCounterSampleBuffer>>* sample_buffers, iree_allocator_t host_allocator,
    id<MTLCommandBuffer> buffer) {
  uint64_t* timestamps = NULL;
  iree_status_t status = iree_ok_status();
  if (buffer.status == MTLCommandBufferStatusCompleted && stage_count) {
    status = iree_allocator_malloc_array(host_allocator, stage_count * 2, sizeof(*timestamps),
                                         (void**)&timestamps);
  }
  if (iree_status_is_ok(status) && timestamps) {
    @autoreleasepool {
      const uint32_t stages_per_buffer = IREE_HAL_METAL_PROFILE_SAMPLES_PER_BUFFER / 2;
      for (iree_host_size_t i = 0; i < stage_count; i += stages_per_buffer) {
        const iree_host_size_t chunk = iree_min(stage_count - i, (iree_host_size_t)stages_per_buffer);
        const iree_host_size_t buffer_index = i / stages_per_buffer;
        NSData* data = [sample_buffers[buffer_index] resolveCounterRange:NSMakeRange(0, chunk * 2)];
        const MTLCounterResultTimestamp* samples =
            data && data.length >= chunk * 2 * sizeof(MTLCounterResultTimestamp)
                ? (const MTLCounterResultTimestamp*)data.bytes
                : NULL;
        for (iree_host_size_t j = 0; j < chunk * 2; ++j) {
          // Unresolvable samples read as zero and are dropped as truncation.
          timestamps[i * 2 + j] = samples ? samples[j].timestamp : 0;
        }
      }
    }
    status = iree_hal_metal_profile_recorder_append_stages(profile->recorder, submission,
                                                           stage_count, stages, timestamps);
  }
  iree_allocator_free(host_allocator, timestamps);
  iree_status_ignore(status);
  iree_hal_metal_queue_profile_release_sample_buffers(profile, sample_buffers);
}

// Commits slower than this are journaled: commit normally returns in
// microseconds, and a commit that blocks means the GPU submission path is
// stalled.
#define IREE_HAL_METAL_QUEUE_JOURNAL_SLOW_COMMIT_MS 10

// Returns a new autoreleased command buffer, or nil with |out_status| set.
static id<MTLCommandBuffer> iree_hal_metal_queue_new_command_buffer(iree_hal_metal_queue_t* queue,
                                                                    NSString* journal_label,
                                                                    iree_status_t* out_status) {
  *out_status = iree_ok_status();
  id<MTLCommandBuffer> command_buffer = nil;
  if (queue->journal) {
    // Encoder execution status lets a failed command buffer report which
    // encoder (and debug group) faulted.
    MTLCommandBufferDescriptor* descriptor = [[MTLCommandBufferDescriptor new] autorelease];
    descriptor.retainedReferences = NO;
    descriptor.errorOptions = MTLCommandBufferErrorOptionEncoderExecutionStatus;
    command_buffer = [queue->command_queue commandBufferWithDescriptor:descriptor];
    command_buffer.label = journal_label;
  } else {
    command_buffer = [queue->command_queue commandBufferWithUnretainedReferences];
  }
  if (!command_buffer) {
    *out_status =
        iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED, "Metal failed to create a command buffer");
  }
  return command_buffer;
}

// Encodes a GPU event wait for every wait of |op| not yet reached on the host.
// Only valid when classification found every unsatisfied wait encodable.
static iree_status_t iree_hal_metal_queue_encode_waits(iree_hal_metal_queue_op_t* op,
                                                       id<MTLCommandBuffer> command_buffer) {
  for (iree_host_size_t i = 0; i < op->wait_semaphore_list.count; ++i) {
    iree_hal_semaphore_t* semaphore = op->wait_semaphore_list.semaphores[i];
    const uint64_t value = op->wait_semaphore_list.payload_values[i];
    uint64_t current_value = 0;
    IREE_RETURN_IF_ERROR(iree_hal_semaphore_query(semaphore, &current_value));
    if (current_value < value) {
      [command_buffer encodeWaitForEvent:iree_hal_metal_semaphore_event(semaphore) value:value];
    }
  }
  return iree_ok_status();
}

// Encodes the device-side signals of |op|. Semaphores of other devices are
// signaled on the host by the completion handler.
static void iree_hal_metal_queue_encode_signals(iree_hal_metal_queue_op_t* op,
                                                id<MTLCommandBuffer> command_buffer) {
  for (iree_host_size_t i = 0; i < op->signal_semaphore_list.count; ++i) {
    iree_hal_semaphore_t* semaphore = op->signal_semaphore_list.semaphores[i];
    if (iree_hal_metal_semaphore_is_on_device(semaphore, op->queue->device)) {
      [command_buffer encodeSignalEvent:iree_hal_metal_semaphore_event(semaphore)
                                  value:op->signal_semaphore_list.payload_values[i]];
    }
  }
}

// Commits |command_buffer|, whose completion handler is already installed and
// completes |op|, then publishes its signals as committed so later
// submissions may encode GPU waits on them.
static void iree_hal_metal_queue_commit(iree_hal_metal_queue_op_t* op,
                                        id<MTLCommandBuffer> command_buffer,
                                        const iree_hal_metal_journal_ticket_t* journal_ticket,
                                        iree_time_t commit_start_time) {
  iree_hal_metal_queue_t* queue = op->queue;
  // Hold the operation across commit: completion may run before the
  // committed signals below are published.
  iree_atomic_fetch_add(&op->reference_count, 1, iree_memory_order_relaxed);
  iree_atomic_fetch_add(&queue->gpu_inflight_count, 1, iree_memory_order_relaxed);
  iree_hal_metal_slab_provider_note_use(queue->slab_provider);
  iree_slim_mutex_lock(&queue->commit_mutex);
  [command_buffer commit];
  for (iree_host_size_t i = 0; i < op->signal_semaphore_list.count; ++i) {
    iree_hal_metal_semaphore_mark_committed_signal(op->signal_semaphore_list.semaphores[i],
                                                   op->signal_semaphore_list.payload_values[i]);
  }
  iree_slim_mutex_unlock(&queue->commit_mutex);
  if (queue->journal) {
    const iree_duration_t commit_duration = iree_time_now() - commit_start_time;
    if (commit_duration >= iree_make_duration_ms(IREE_HAL_METAL_QUEUE_JOURNAL_SLOW_COMMIT_MS)) {
      iree_hal_metal_journal_record_commit_slow(queue->journal, journal_ticket, commit_duration);
    }
  }
  iree_hal_metal_queue_op_release(op);
}

static void iree_hal_metal_queue_deferred_wait_completion(void* user_data,
                                                          iree_async_operation_t* base_operation,
                                                          iree_status_t status,
                                                          iree_async_completion_flags_t flags) {
  iree_hal_metal_queue_op_t* op = (iree_hal_metal_queue_op_t*)base_operation;
  iree_hal_metal_queue_journal_resume(op, status);
  iree_hal_metal_queue_op_release_waits(op);
  iree_status_t deferred_status = op->deferred_status;
  op->deferred_status = iree_ok_status();
  if (!iree_status_is_ok(status)) {
    iree_status_free(deferred_status);
    deferred_status = status;
  }
  if (iree_status_is_ok(deferred_status) && op->type == IREE_HAL_METAL_QUEUE_OP_DEALLOCA) {
    iree_hal_metal_queue_dealloca_release(op);
  }
  iree_hal_metal_queue_op_complete(op, deferred_status);
}

// Completes an |op| whose waits were classified encodable with |status| once
// those waits are reached on the host. Signals (including failures) never
// overtake the waits: publishing a failure early would raise every GPU waiter
// on the failed timeline while its producers still run.
static void iree_hal_metal_queue_complete_after_waits(iree_hal_metal_queue_op_t* op,
                                                      iree_status_t status) {
  op->deferred_status = status;
  op->waits_encoded = false;
  op->wait_operation.semaphores = (iree_async_semaphore_t**)op->wait_semaphore_list.semaphores;
  op->wait_operation.values = op->wait_semaphore_list.payload_values;
  op->wait_operation.count = op->wait_semaphore_list.count;
  op->wait_operation.mode = IREE_ASYNC_WAIT_MODE_ALL;
  op->wait_operation.satisfied_index = 0;
  iree_async_operation_initialize(
      &op->wait_operation.base, IREE_ASYNC_OPERATION_TYPE_SEMAPHORE_WAIT,
      IREE_ASYNC_OPERATION_FLAG_NONE, iree_hal_metal_queue_deferred_wait_completion,
      /*user_data=*/NULL);
  iree_hal_metal_queue_journal_defer(op, "signal_order");
  iree_status_t submit_status =
      iree_async_proactor_submit_one(op->queue->proactor, &op->wait_operation.base);
  if (!iree_status_is_ok(submit_status)) {
    // No ordered completion path remains; fail rather than signal early.
    op->deferred_status = iree_ok_status();
    iree_status_free(status);
    iree_hal_metal_queue_op_complete(op, submit_status);
  }
}

// Orders the signals of a payload-free |op| (barrier, allocation transaction)
// behind its waits on the GPU: one command buffer holding only encoded event
// waits and signals, so no host round trip separates the GPU work on either
// side. Its completion handler publishes the host timeline and, for a
// deallocation, releases the storage once the waits have retired. When no
// command buffer can be committed the op completes after a host wait instead.
static void iree_hal_metal_queue_issue_gpu_signal(iree_hal_metal_queue_op_t* op) {
  iree_hal_metal_queue_t* queue = op->queue;
  iree_hal_metal_journal_t* journal = queue->journal;
  iree_hal_metal_journal_submission_t journal_submission;
  iree_hal_metal_journal_ticket_t journal_ticket = {0, -1, 0};
  NSString* journal_label = nil;
  if (journal) {
    iree_hal_metal_journal_submission_initialize(iree_hal_metal_queue_op_type_name(op->type),
                                                 &journal_submission);
    journal_submission.epoch = op->epoch;
    journal_submission.wait_count = (uint32_t)op->wait_semaphore_list.count;
    journal_submission.encoded_wait_count = journal_submission.wait_count;
    journal_submission.signal_count = (uint32_t)op->signal_semaphore_list.count;
    journal_ticket = iree_hal_metal_journal_begin(journal);
    char label[128];
    iree_hal_metal_journal_format_label(&journal_ticket, &journal_submission, label, sizeof(label));
    journal_label = [[NSString alloc] initWithUTF8String:label];
  }
  iree_status_t status = iree_ok_status();
  bool committed = false;
  @autoreleasepool {
    id<MTLCommandBuffer> command_buffer =
        iree_hal_metal_queue_new_command_buffer(queue, journal_label, &status);
    if (iree_status_is_ok(status)) {
      status = iree_hal_metal_queue_encode_waits(op, command_buffer);
    }
    if (iree_status_is_ok(status)) {
      iree_hal_metal_queue_encode_signals(op, command_buffer);
      iree_time_t commit_start_time = 0;
      if (journal) {
        journal_submission.inflight_count =
            iree_atomic_load(&queue->gpu_inflight_count, iree_memory_order_relaxed);
        iree_hal_metal_journal_record_commit(journal, &journal_ticket, &journal_submission);
        commit_start_time = iree_time_now();
      }
      const iree_hal_metal_journal_ticket_t completion_ticket = journal_ticket;
      [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
        iree_hal_metal_queue_gpu_completed(op, buffer, journal ? &completion_ticket : NULL);
      }];
      iree_hal_metal_queue_commit(op, command_buffer, &completion_ticket, commit_start_time);
      committed = true;
    }
  }
  [journal_label release];
  if (committed) {
    return;
  }
  if (journal) {
    iree_hal_metal_journal_record_abandon(journal, &journal_ticket, status);
  }
  // Either command buffer creation failed or a wait already failed; the host
  // wait orders the signals behind the waits and propagates any wait failure.
  iree_status_free(status);
  iree_hal_metal_queue_complete_after_waits(op, iree_ok_status());
}

static iree_status_t iree_hal_metal_queue_issue_gpu(iree_hal_metal_queue_op_t* op) {
  iree_hal_metal_queue_t* queue = op->queue;
  const iree_hal_metal_recording_t* recording = iree_hal_metal_queue_op_recording(op);
  iree_status_t status = iree_ok_status();
  bool committed = false;
  NSMutableArray<id<MTLBuffer>>* transient_buffers = nil;
  iree_hal_metal_journal_t* journal = queue->journal;
  iree_hal_metal_journal_submission_t journal_submission;
  iree_hal_metal_journal_ticket_t journal_ticket = {0, -1, 0};
  NSString* journal_label = nil;
  // Profiled submissions time each stage; none of this runs when no session
  // captures dispatches.
  iree_hal_metal_queue_profile_t* profile = queue->profile;
  const bool profiled = profile && recording->command_count &&
                        iree_hal_metal_profile_recorder_captures_dispatches(profile->recorder);
  NSMutableArray<id<MTLCounterSampleBuffer>>* profile_sample_buffers = nil;
  // Orders profiled stages; Metal does not retain events used by encoded
  // signals and waits, so it lives until the command buffer completes.
  id<MTLEvent> profile_stage_event = nil;
  iree_hal_metal_profile_stage_t* profile_stages = NULL;
  iree_host_size_t profile_stage_count = 0;
  const iree_hal_metal_profile_submission_t profile_submission = {
      .submission_id = op->epoch,
      .command_buffer_id =
          op->gpu.command_buffer ? iree_hal_command_buffer_profile_id(op->gpu.command_buffer) : 0,
  };
  if (profile) {
    status = iree_hal_metal_queue_profile_record_metadata(profile, op, recording);
  }
  if (journal) {
    iree_hal_metal_queue_journal_summarize(op, recording, &journal_submission);
    journal_ticket = iree_hal_metal_journal_begin(journal);
    char label[128];
    iree_hal_metal_journal_format_label(&journal_ticket, &journal_submission, label, sizeof(label));
    journal_label = [[NSString alloc] initWithUTF8String:label];
  }
  @autoreleasepool {
    if (iree_status_is_ok(status) && recording->staging_length) {
      op->gpu.staging = [queue->device newBufferWithLength:recording->staging_length
                                                   options:MTLResourceStorageModeShared |
                                                           MTLResourceHazardTrackingModeUntracked];
      if (!op->gpu.staging) {
        status =
            iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                             "Metal failed to allocate %" PRIhsz " bytes of submission staging",
                             recording->staging_length);
      }
    }
    id<MTLCommandBuffer> command_buffer = nil;
    if (iree_status_is_ok(status)) {
      command_buffer = iree_hal_metal_queue_new_command_buffer(queue, journal_label, &status);
    }
    if (iree_status_is_ok(status) && op->waits_encoded) {
      status = iree_hal_metal_queue_encode_waits(op, command_buffer);
    }
    if (iree_status_is_ok(status) && profiled) {
      const uint32_t stage_capacity =
          iree_hal_metal_recording_count_stages(recording, profile->stage_mode);
      status = iree_arena_allocate_array(&op->arena, stage_capacity, sizeof(*profile_stages),
                                         (void**)&profile_stages);
      if (iree_status_is_ok(status)) {
        profile_sample_buffers = [NSMutableArray new];
        status = iree_hal_metal_queue_profile_acquire_sample_buffers(
            queue, profile,
            iree_hal_metal_profile_sample_buffer_count(stage_capacity,
                                                       IREE_HAL_METAL_PROFILE_SAMPLES_PER_BUFFER),
            profile_sample_buffers);
      }
      if (iree_status_is_ok(status)) {
        profile_stage_event = [queue->device newEvent];
        if (!profile_stage_event) {
          status = iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                                    "Metal failed to create a profiling stage event");
        }
      }
      if (iree_status_is_ok(status)) {
        transient_buffers = [NSMutableArray new];
        const iree_hal_metal_resolver_t resolver = {
            .slab_provider = queue->slab_provider,
            .binding_table = op->gpu.binding_table,
            .device = queue->command_queue.device,
            .encoder = nil,
            .transient_buffers = transient_buffers,
        };
        const iree_hal_metal_recording_stage_params_t params = {
            .command_buffer = command_buffer,
            .mode = profile->stage_mode,
            .sample_buffers = profile_sample_buffers,
            .event = profile_stage_event,
            .label = journal_label,
        };
        status = iree_hal_metal_recording_encode_stages(
            recording, &resolver, queue->builtins, op->gpu.staging, 0,
            iree_hal_metal_journal_debug_groups(journal)
                ? IREE_HAL_METAL_RECORDING_ENCODE_FLAG_DEBUG_GROUPS
                : IREE_HAL_METAL_RECORDING_ENCODE_FLAG_NONE,
            &params, stage_capacity, profile_stages, &profile_stage_count);
      }
    } else if (iree_status_is_ok(status) && recording->command_count) {
      id<MTLComputeCommandEncoder> encoder =
          [command_buffer computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
      if (journal_label) {
        encoder.label = journal_label;
      }
      if (op->gpu.staging) {
        [encoder useResource:op->gpu.staging usage:MTLResourceUsageRead | MTLResourceUsageWrite];
      }
      transient_buffers = [NSMutableArray new];
      const iree_hal_metal_resolver_t resolver = {
          .slab_provider = queue->slab_provider,
          .binding_table = op->gpu.binding_table,
          .device = queue->command_queue.device,
          .encoder = encoder,
          .transient_buffers = transient_buffers,
      };
      status = iree_hal_metal_recording_encode(
          recording, &resolver, queue->builtins, encoder, op->gpu.staging, 0,
          iree_hal_metal_journal_debug_groups(journal)
              ? IREE_HAL_METAL_RECORDING_ENCODE_FLAG_DEBUG_GROUPS
              : IREE_HAL_METAL_RECORDING_ENCODE_FLAG_NONE);
      [encoder endEncoding];
    }
    if (iree_status_is_ok(status)) {
      iree_hal_metal_queue_encode_signals(op, command_buffer);
      iree_time_t commit_start_time = 0;
      if (journal) {
        // Written before commit so a commit that never returns, or work that
        // never retires, is still identified.
        journal_submission.inflight_count =
            iree_atomic_load(&queue->gpu_inflight_count, iree_memory_order_relaxed);
        iree_hal_metal_journal_record_commit(journal, &journal_ticket, &journal_submission);
        if (journal_submission.kernel_count > IREE_HAL_METAL_JOURNAL_MAX_KERNELS - 1 ||
            journal_submission.overflow_dispatch_count) {
          // The histogram is diagnostic; failing to record it never fails work.
          iree_status_ignore(iree_hal_metal_recording_journal_kernels(
              (iree_hal_metal_recording_t*)recording, journal, journal_ticket.sequence,
              queue->host_allocator));
        }
        commit_start_time = iree_time_now();
      }
      const iree_hal_metal_journal_ticket_t completion_ticket = journal_ticket;
      [command_buffer addCompletedHandler:^(id<MTLCommandBuffer> buffer) {
        [transient_buffers release];
        if (profile_sample_buffers) {
          // Before completion is published, so a flush the caller issues after
          // observing it sees these events.
          iree_hal_metal_queue_profile_complete(profile, &profile_submission, profile_stage_count,
                                                profile_stages, profile_sample_buffers,
                                                queue->host_allocator, buffer);
          [profile_sample_buffers release];
        }
        [profile_stage_event release];
        iree_hal_metal_queue_gpu_completed(op, buffer, journal ? &completion_ticket : NULL);
      }];
      transient_buffers = nil;
      profile_sample_buffers = nil;
      profile_stage_event = nil;
      iree_hal_metal_queue_commit(op, command_buffer, &completion_ticket, commit_start_time);
      committed = true;
    }
  }
  [journal_label release];
  if (committed) {
    return iree_ok_status();
  }
  if (journal) {
    iree_hal_metal_journal_record_abandon(journal, &journal_ticket, status);
  }
  [transient_buffers release];
  [profile_stage_event release];
  if (profile_sample_buffers) {
    iree_hal_metal_queue_profile_release_sample_buffers(profile, profile_sample_buffers);
    [profile_sample_buffers release];
  }
  iree_hal_metal_queue_op_complete(op, iree_status_clone(status));
  return status;
}

//===----------------------------------------------------------------------===//
// Host execution
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_metal_queue_host_pointer(iree_hal_buffer_t* buffer,
                                                       iree_device_size_t offset,
                                                       uint8_t** out_ptr) {
  iree_byte_span_t span = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(
      iree_hal_buffer_native_host_span(buffer, offset, IREE_HAL_WHOLE_BUFFER, &span));
  *out_ptr = span.data;
  return iree_ok_status();
}

static void iree_hal_metal_queue_fill_host(uint8_t* target, const iree_hal_fill_region_t* region,
                                           const uint8_t* pattern,
                                           iree_host_size_t pattern_length) {
  for (uint64_t z = 0; z < region->slice_count; ++z) {
    for (uint64_t y = 0; y < region->row_count; ++y) {
      uint8_t* row =
          target + z * region->target_strides.slice_stride + y * region->target_strides.row_stride;
      if (pattern_length == 1) {
        memset(row, pattern[0], (size_t)region->row_length);
        continue;
      }
      for (uint64_t x = 0; x < region->row_length; x += pattern_length) {
        memcpy(row + x, pattern, pattern_length);
      }
    }
  }
}

static iree_status_t iree_hal_metal_queue_execute_host_transfer(iree_hal_metal_queue_op_t* op) {
  for (iree_host_size_t i = 0; i < op->transfer.count; ++i) {
    const iree_hal_transfer_operation_t* operation = &op->transfer.operations[i];
    if (iree_hal_transfer_operation_length(operation) == 0) {
      continue;
    }
    uint8_t* source = NULL;
    uint8_t* target = NULL;
    switch (operation->type) {
      case IREE_HAL_TRANSFER_OPERATION_TYPE_FILL: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_queue_host_pointer(
            operation->fill.target_buffer, operation->fill.target_offset, &target));
        iree_hal_metal_queue_fill_host(target, operation->fill.region,
                                       (const uint8_t*)operation->fill.pattern,
                                       operation->fill.pattern_length);
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_queue_host_pointer(
            operation->update.target_buffer, operation->update.target_offset, &target));
        iree_hal_transfer_copy_host(
            (const uint8_t*)operation->update.source_buffer + operation->update.source_offset,
            target, operation->update.region);
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_COPY: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_queue_host_pointer(
            operation->copy.source_buffer, operation->copy.source_offset, &source));
        IREE_RETURN_IF_ERROR(iree_hal_metal_queue_host_pointer(
            operation->copy.target_buffer, operation->copy.target_offset, &target));
        iree_hal_transfer_copy_host(source, target, operation->copy.region);
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_queue_host_pointer(
            operation->upload.target_buffer, operation->upload.target_offset, &target));
        iree_hal_transfer_copy_host(operation->upload.source, target, operation->upload.region);
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_queue_host_pointer(
            operation->download.source_buffer, operation->download.source_offset, &source));
        iree_hal_transfer_copy_host(source, operation->download.target, operation->download.region);
        break;
      }
    }
  }
  return iree_ok_status();
}

// Moves one range between a file and the host-visible storage that backs every
// Metal buffer. Apple GPUs share memory with the host, so no staging is needed.
static iree_status_t iree_hal_metal_queue_transfer_file_range(
    iree_hal_metal_queue_op_t* op, const iree_hal_file_transfer_range_t* range,
    uint64_t* out_length) {
  const iree_hal_file_binding_t* file = &op->file.batch.files.bindings[range->file_binding];
  const iree_hal_buffer_binding_t* buffer = &op->file.batch.buffers.bindings[range->buffer_binding];
  const uint64_t length = iree_min(range->length, (uint64_t)(UINT32_C(1) << 30));
  iree_byte_span_t span = iree_byte_span_empty();
  IREE_RETURN_IF_ERROR(iree_hal_buffer_native_host_span(
      buffer->buffer, buffer->offset + range->buffer_offset, (iree_device_size_t)length, &span));
  const uint64_t file_offset = file->offset + range->file_offset;
  if (op->file.access == IREE_HAL_MEMORY_ACCESS_READ) {
    IREE_RETURN_IF_ERROR(iree_hal_file_read(file->file, file_offset, span));
  } else {
    IREE_RETURN_IF_ERROR(
        iree_hal_file_write(file->file, file_offset, iree_const_cast_byte_span(span)));
  }
  *out_length = length;
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_queue_execute_host_file(iree_hal_metal_queue_op_t* op) {
  const iree_hal_file_transfer_list_t* list = &op->file.batch.transfers;
  uint64_t count = 0;
  if (list->type == IREE_HAL_FILE_TRANSFER_LIST_TYPE_INDIRECT) {
    iree_byte_span_t count_span = iree_byte_span_empty();
    IREE_RETURN_IF_ERROR(iree_hal_buffer_native_host_span(
        list->indirect.count_buffer, list->indirect.count_offset, 8, &count_span));
    count = iree_unaligned_load_le_u64(count_span.data);
  } else {
    count = list->host.count;
  }
  iree_hal_file_transfer_iterator_t iterator;
  IREE_RETURN_IF_ERROR(
      iree_hal_file_transfer_iterator_initialize(&op->file.batch, count, NULL, &iterator));
  if (count && list->type == IREE_HAL_FILE_TRANSFER_LIST_TYPE_INDIRECT) {
    const iree_hal_buffer_binding_t binding = list->indirect.records;
    iree_byte_span_t record_span = iree_byte_span_empty();
    IREE_RETURN_IF_ERROR(iree_hal_buffer_native_host_span(
        binding.buffer, binding.offset,
        (iree_device_size_t)(count * sizeof(iree_hal_file_transfer_record_t)), &record_span));
    iree_hal_file_transfer_iterator_acquire(
        &iterator, (const iree_hal_file_transfer_record_t*)record_span.data,
        (iree_host_size_t)count);
  }
  for (;;) {
    iree_hal_file_transfer_range_t range;
    IREE_RETURN_IF_ERROR(iree_hal_file_transfer_iterator_peek(&iterator, &range));
    if (!range.length) {
      return iree_ok_status();
    }
    uint64_t length = 0;
    IREE_RETURN_IF_ERROR(iree_hal_metal_queue_transfer_file_range(op, &range, &length));
    iree_hal_file_transfer_iterator_advance(&iterator, length);
  }
}

// Writes the device's current GPU-domain tick once the timestamp's waits are
// reached. Metal exposes no queue-ordered timestamp write outside counter
// sample buffers, so the tick is read with sampleTimestamps:gpuTimestamp: and
// stored through the host mapping every Metal buffer has on Apple GPUs. The
// tick trails the completion of the awaited work by the host's wake-up latency.
// This runs no caller code and never blocks, so the queue may publish its
// signal as committed (queue_policy.h) and later GPU work need not wait for it
// on the host before being encoded.
static iree_status_t iree_hal_metal_queue_execute_host_timestamp(iree_hal_metal_queue_op_t* op) {
  uint8_t* target = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_host_pointer(op->timestamp.target_buffer,
                                                         op->timestamp.target_offset, &target));
  MTLTimestamp cpu_timestamp = 0;
  MTLTimestamp gpu_timestamp = 0;
  [op->queue->device sampleTimestamps:&cpu_timestamp gpuTimestamp:&gpu_timestamp];
  const uint64_t tick = gpu_timestamp;
  memcpy(target, &tick, sizeof(tick));
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_queue_issue_host_call(iree_hal_metal_queue_op_t* op) {
  iree_hal_metal_queue_t* queue = op->queue;
  iree_async_single_frontier_t frontier_storage;
  const iree_async_frontier_t* frontier =
      iree_hal_metal_queue_build_frontier(queue, op->epoch, &frontier_storage);
  iree_status_t status = iree_ok_status();
  iree_hal_metal_queue_op_release_waits(op);
  if (op->host_call.flags & IREE_HAL_HOST_CALL_FLAG_NON_BLOCKING) {
    status = iree_hal_semaphore_list_signal(op->signal_semaphore_list, frontier);
    iree_hal_host_call_context_t context = {
        .queue = &queue->base,
        .signal_semaphore_list = iree_hal_semaphore_list_empty(),
    };
    iree_status_free(
        op->host_call.call.fn(op->host_call.call.user_data, op->host_call.args, &context));
  } else {
    iree_hal_host_call_context_t context = {
        .queue = &queue->base,
        .signal_semaphore_list = op->signal_semaphore_list,
    };
    status = op->host_call.call.fn(op->host_call.call.user_data, op->host_call.args, &context);
    iree_hal_metal_queue_op_release_resources(op);
    if (iree_status_is_ok(status)) {
      status = iree_hal_semaphore_list_signal(op->signal_semaphore_list, frontier);
    } else if (iree_status_code(status) == IREE_STATUS_DEFERRED) {
      // The callback cloned the signal list and signals it later.
      iree_status_free(status);
      status = iree_ok_status();
    } else {
      iree_hal_semaphore_list_fail(op->signal_semaphore_list, iree_status_clone(status));
    }
  }
  iree_hal_metal_queue_advance_tracker(queue, op->epoch);
  iree_hal_metal_queue_op_release(op);
  return status;
}

//===----------------------------------------------------------------------===//
// Allocation transactions
//===----------------------------------------------------------------------===//

static iree_status_t iree_hal_metal_queue_alloca_materialize(iree_hal_metal_queue_op_t* op) {
  iree_status_t status = iree_hal_pool_materialize_reservations(
      op->alloca.pool, op->alloca.count, op->alloca.requests, op->alloca.reservations,
      IREE_HAL_POOL_MATERIALIZE_FLAG_NONE, op->alloca.backing_buffers);
  // Unscoped pools are caller-supplied; their backing must be host storage
  // that the slab registry can resolve to a GPU address.
  for (iree_host_size_t i = 0;
       !op->alloca.pool->memory_contract && i < op->alloca.count && iree_status_is_ok(status);
       ++i) {
    iree_byte_span_t span;
    status = iree_hal_buffer_native_host_span(
        op->alloca.backing_buffers[i], 0,
        iree_hal_buffer_byte_length(op->alloca.transient_buffers[i]), &span);
  }
  if (!iree_status_is_ok(status)) {
    return status;
  }
  iree_hal_pool_advise_asan_reservations(op->alloca.pool, op->alloca.count, op->alloca.reservations,
                                         IREE_HAL_ASAN_RANGE_ADVICE_FLAG_ALLOCATED);
  for (iree_host_size_t i = 0; i < op->alloca.count; ++i) {
    iree_hal_metal_transient_buffer_attach_reservation(
        op->alloca.transient_buffers[i], op->alloca.pool, &op->alloca.reservations[i]);
  }
  op->alloca.reservations_held = false;
  for (iree_host_size_t i = 0; i < op->alloca.count; ++i) {
    iree_hal_metal_transient_buffer_stage_backing(op->alloca.transient_buffers[i],
                                                  op->alloca.backing_buffers[i]);
    iree_hal_buffer_release(op->alloca.backing_buffers[i]);
    op->alloca.backing_buffers[i] = NULL;
  }
  for (iree_host_size_t i = 0; i < op->alloca.count; ++i) {
    iree_hal_metal_transient_buffer_commit(op->alloca.transient_buffers[i]);
  }
  return iree_ok_status();
}

// Publishes a materialized (or failed) allocation. With encoded waits the
// backing was acquired before the waits were reached; the signals must still
// follow them, so they are ordered behind the waits on the GPU.
static void iree_hal_metal_queue_alloca_finish(iree_hal_metal_queue_op_t* op,
                                               iree_status_t status) {
  if (!op->waits_encoded) {
    iree_hal_metal_queue_op_complete(op, status);
  } else if (iree_status_is_ok(status)) {
    iree_hal_metal_queue_issue_gpu_signal(op);
  } else {
    iree_hal_metal_queue_complete_after_waits(op, status);
  }
}

static iree_status_t iree_hal_metal_queue_alloca_acquire(iree_hal_metal_queue_op_t* op);

// Resumes an allocation after a capacity notification or reuse frontier.
static void iree_hal_metal_queue_alloca_wait_resolved(void* user_data, iree_status_t status) {
  iree_hal_metal_queue_op_t* op = (iree_hal_metal_queue_op_t*)user_data;
  iree_hal_metal_queue_journal_resume(op, status);
  if (!iree_status_is_ok(status)) {
    op->alloca.frontier_wait_pending = false;
    iree_hal_metal_queue_alloca_finish(op, status);
    return;
  }
  if (op->alloca.frontier_wait_pending) {
    op->alloca.frontier_wait_pending = false;
    iree_hal_metal_queue_alloca_finish(op, iree_hal_metal_queue_alloca_materialize(op));
    return;
  }
  iree_status_t acquire_status = iree_hal_metal_queue_alloca_acquire(op);
  if (!iree_status_is_ok(acquire_status)) {
    iree_hal_metal_queue_alloca_finish(op, acquire_status);
  }
}

// Waits until every reuse frontier returned by acquisition is reached, then
// materializes the reservations.
static iree_status_t iree_hal_metal_queue_alloca_wait_for_frontier(iree_hal_metal_queue_op_t* op) {
  iree_async_frontier_tracker_t* tracker = op->queue->frontier_tracker;
  if (!tracker) {
    return iree_make_status(IREE_STATUS_FAILED_PRECONDITION,
                            "allocation reuse requires a frontier tracker; the device has no "
                            "topology assigned");
  }
  iree_host_size_t frontier_size = 0;
  IREE_RETURN_IF_ERROR(iree_async_frontier_size(UINT8_MAX, &frontier_size));
  IREE_RETURN_IF_ERROR(
      iree_arena_allocate(&op->arena, frontier_size, (void**)&op->alloca.wait_frontier));
  iree_async_frontier_initialize(op->alloca.wait_frontier, /*entry_count=*/0);
  for (iree_host_size_t i = 0; i < op->alloca.count; ++i) {
    if (op->alloca.acquire_infos[i].result != IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT) {
      continue;
    }
    if (!iree_async_frontier_merge(op->alloca.wait_frontier, UINT8_MAX,
                                   op->alloca.acquire_infos[i].reuse_frontier)) {
      return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                              "allocation transaction dependency frontier exceeds %u axes",
                              UINT8_MAX);
    }
  }
  op->alloca.frontier_wait_pending = true;
  iree_hal_metal_queue_journal_defer(op, "pool_reuse_frontier");
  // The callback may run inline and complete the operation.
  iree_status_t status = iree_async_frontier_tracker_wait(tracker, op->alloca.wait_frontier,
                                                          iree_hal_metal_queue_alloca_wait_resolved,
                                                          op, &op->alloca.frontier_waiter);
  if (!iree_status_is_ok(status)) {
    op->alloca.frontier_wait_pending = false;
  }
  return status;
}

// Consumes one acquisition result. Exhaustion first prepares a capacity
// observation and retries once; a second exhaustion commits the observation
// and retries when the pool publishes capacity. Errors are returned without
// completing the operation.
static iree_status_t iree_hal_metal_queue_alloca_acquired(iree_hal_metal_queue_op_t* op) {
  iree_status_t status = op->alloca.acquire_status;
  op->alloca.acquire_status = iree_ok_status();
  const iree_hal_pool_acquire_result_t result = op->alloca.acquire_result;
  const bool needs_capacity =
      iree_status_is_ok(status) &&
      (result == IREE_HAL_POOL_ACQUIRE_EXHAUSTED || result == IREE_HAL_POOL_ACQUIRE_OVER_BUDGET);
  if (op->alloca.capacity_prepared && !needs_capacity) {
    iree_hal_pool_wait_abort(op->alloca.capacity_wait);
    op->alloca.capacity_prepared = false;
  }
  IREE_RETURN_IF_ERROR(status);
  switch (result) {
    case IREE_HAL_POOL_ACQUIRE_OK:
    case IREE_HAL_POOL_ACQUIRE_OK_FRESH:
      op->alloca.reservations_held = true;
      iree_hal_metal_queue_alloca_finish(op, iree_hal_metal_queue_alloca_materialize(op));
      return iree_ok_status();
    case IREE_HAL_POOL_ACQUIRE_OK_NEEDS_WAIT:
      op->alloca.reservations_held = true;
      return iree_hal_metal_queue_alloca_wait_for_frontier(op);
    case IREE_HAL_POOL_ACQUIRE_EXHAUSTED:
    case IREE_HAL_POOL_ACQUIRE_OVER_BUDGET:
      if (op->alloca.capacity_prepared) {
        op->alloca.capacity_prepared = false;
        iree_hal_metal_queue_journal_defer(op, "pool_capacity");
        // The callback may run inline and complete the operation.
        iree_hal_pool_wait_commit(op->alloca.capacity_wait, iree_infinite_timeout(),
                                  (iree_hal_pool_wait_callback_t){
                                      .fn = iree_hal_metal_queue_alloca_wait_resolved,
                                      .user_data = op,
                                  });
        return iree_ok_status();
      }
      if (!op->alloca.capacity_wait) {
        IREE_RETURN_IF_ERROR(iree_hal_pool_wait_allocate(op->alloca.pool, op->queue->host_allocator,
                                                         &op->alloca.capacity_wait));
      }
      iree_hal_pool_wait_prepare(op->alloca.capacity_wait);
      op->alloca.capacity_prepared = true;
      return iree_hal_metal_queue_alloca_acquire(op);
    default:
      return iree_make_status(IREE_STATUS_INTERNAL, "pool acquisition produced no terminal result");
  }
}

static void iree_hal_metal_queue_alloca_acquire_callback(void* user_data, iree_status_t status,
                                                         iree_hal_pool_acquire_result_t result) {
  iree_hal_metal_queue_op_t* op = (iree_hal_metal_queue_op_t*)user_data;
  op->alloca.acquire_status = status;
  op->alloca.acquire_result = result;
  if (iree_atomic_fetch_sub(&op->alloca.pending, 1, iree_memory_order_acq_rel) == 1) {
    status = iree_hal_metal_queue_alloca_acquired(op);
    if (!iree_status_is_ok(status)) {
      iree_hal_metal_queue_alloca_finish(op, status);
    }
  }
}

// Starts one acquisition attempt. Errors are returned without completing the
// operation; the caller completes it.
static iree_status_t iree_hal_metal_queue_alloca_acquire(iree_hal_metal_queue_op_t* op) {
  // The second count keeps an inline callback from consuming the result
  // before this function's final access.
  iree_atomic_store(&op->alloca.pending, 2, iree_memory_order_relaxed);
  iree_status_t status = iree_hal_pool_acquire_reservations(
      op->alloca.pool, op->alloca.count, op->alloca.requests,
      /*requester_frontier=*/NULL,
      (iree_hal_pool_acquire_callback_t){
          .fn = iree_hal_metal_queue_alloca_acquire_callback,
          .user_data = op,
      },
      IREE_HAL_POOL_RESERVE_FLAG_NONE, op->alloca.reservations, op->alloca.acquire_infos);
  if (!iree_status_is_ok(status)) {
    // Rejected capture did not invoke the callback.
    if (op->alloca.capacity_prepared) {
      iree_hal_pool_wait_abort(op->alloca.capacity_wait);
      op->alloca.capacity_prepared = false;
    }
    return status;
  }
  if (iree_atomic_fetch_sub(&op->alloca.pending, 1, iree_memory_order_acq_rel) == 1) {
    return iree_hal_metal_queue_alloca_acquired(op);
  }
  return iree_ok_status();
}

static void iree_hal_metal_queue_issue_alloca(iree_hal_metal_queue_op_t* op) {
  iree_status_t status = iree_hal_metal_queue_alloca_acquire(op);
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_alloca_finish(op, status);
  }
}

// Returns the storage to its pool. Only valid once every wait of |op| has been
// reached: the NULL death frontier makes it reusable immediately.
static void iree_hal_metal_queue_dealloca_release(iree_hal_metal_queue_op_t* op) {
  for (iree_host_size_t i = 0; i < op->dealloca.count; ++i) {
    iree_hal_pool_t* source_pool = NULL;
    iree_hal_buffer_allocation_take_dealloca_reservation(op->dealloca.buffers[i], &source_pool,
                                                         &op->dealloca.reservations[i]);
  }
  op->dealloca.marks_owned = false;
  for (iree_host_size_t i = 0; i < op->dealloca.count; ++i) {
    iree_hal_buffer_allocation_decommit(op->dealloca.buffers[i]);
  }
  iree_hal_pool_advise_asan_reservations(op->dealloca.pool, op->dealloca.count,
                                         op->dealloca.reservations,
                                         IREE_HAL_ASAN_RANGE_ADVICE_FLAG_RELEASED);
  iree_hal_pool_release_reservations(op->dealloca.pool, op->dealloca.count,
                                     op->dealloca.reservations,
                                     /*death_frontier=*/NULL);
}

static void iree_hal_metal_queue_issue_dealloca(iree_hal_metal_queue_op_t* op) {
  if (op->waits_encoded) {
    // The release runs in the completion handler, after the waits retire.
    iree_hal_metal_queue_issue_gpu_signal(op);
    return;
  }
  iree_hal_metal_queue_dealloca_release(op);
  iree_hal_metal_queue_op_complete(op, iree_ok_status());
}

//===----------------------------------------------------------------------===//
// Submission
//===----------------------------------------------------------------------===//

// Executes an operation whose waits are satisfied (or encoded as GPU waits).
// Failures are published to the signal semaphores; the returned status reports
// the same failure to inline submitters.
static iree_status_t iree_hal_metal_queue_issue(iree_hal_metal_queue_op_t* op) {
  switch (op->type) {
    case IREE_HAL_METAL_QUEUE_OP_BARRIER:
      if (op->waits_encoded) {
        iree_hal_metal_queue_issue_gpu_signal(op);
      } else {
        iree_hal_metal_queue_op_complete(op, iree_ok_status());
      }
      return iree_ok_status();
    case IREE_HAL_METAL_QUEUE_OP_GPU:
      return iree_hal_metal_queue_issue_gpu(op);
    case IREE_HAL_METAL_QUEUE_OP_HOST_TRANSFER: {
      iree_status_t status = iree_hal_metal_queue_execute_host_transfer(op);
      iree_hal_metal_queue_op_complete(op, iree_status_clone(status));
      return status;
    }
    case IREE_HAL_METAL_QUEUE_OP_HOST_CALL:
      return iree_hal_metal_queue_issue_host_call(op);
    case IREE_HAL_METAL_QUEUE_OP_HOST_FILE: {
      iree_status_t status = iree_hal_metal_queue_execute_host_file(op);
      iree_hal_metal_queue_op_complete(op, iree_status_clone(status));
      return status;
    }
    case IREE_HAL_METAL_QUEUE_OP_HOST_TIMESTAMP: {
      iree_status_t status = iree_hal_metal_queue_execute_host_timestamp(op);
      iree_hal_metal_queue_op_complete(op, iree_status_clone(status));
      return status;
    }
    case IREE_HAL_METAL_QUEUE_OP_ALLOCA:
      iree_hal_metal_queue_issue_alloca(op);
      return iree_ok_status();
    case IREE_HAL_METAL_QUEUE_OP_DEALLOCA:
      iree_hal_metal_queue_issue_dealloca(op);
      return iree_ok_status();
  }
  IREE_BUILTIN_UNREACHABLE();
}

static iree_hal_metal_wait_readiness_t iree_hal_metal_queue_classify_waits(
    iree_hal_metal_queue_op_t* op) {
  bool encodable = false;
  for (iree_host_size_t i = 0; i < op->wait_semaphore_list.count; ++i) {
    iree_hal_semaphore_t* semaphore = op->wait_semaphore_list.semaphores[i];
    const uint64_t value = op->wait_semaphore_list.payload_values[i];
    uint64_t current_value = 0;
    iree_status_t status = iree_hal_semaphore_query(semaphore, &current_value);
    if (!iree_status_is_ok(status)) {
      // Failure propagates through the proactor completion path.
      iree_status_free(status);
      return IREE_HAL_METAL_WAIT_DEFER;
    }
    if (current_value >= value) {
      continue;
    }
    if (iree_hal_metal_semaphore_has_committed_signal(semaphore, op->queue->device, value)) {
      encodable = true;
      continue;
    }
    return IREE_HAL_METAL_WAIT_DEFER;
  }
  return encodable ? IREE_HAL_METAL_WAIT_ENCODABLE : IREE_HAL_METAL_WAIT_READY;
}

// Takes ownership of |op|. Synchronous rejection (before acceptance) frees the
// operation without touching caller semaphores.
static iree_status_t iree_hal_metal_queue_submit(iree_hal_metal_queue_op_t* op) {
  if (op->type == IREE_HAL_METAL_QUEUE_OP_GPU &&
      iree_hal_metal_queue_op_recording(op)->command_count == 0) {
    // Nothing to encode: order the signals after the waits only.
    if (op->gpu.owns_recording) {
      iree_hal_metal_recording_deinitialize(&op->gpu.recording);
      op->gpu.owns_recording = false;
    }
    op->type = IREE_HAL_METAL_QUEUE_OP_BARRIER;
  }
  // Once accepted, failures are published through the signal semaphores.
  const iree_hal_metal_wait_action_t action =
      iree_hal_metal_queue_wait_action(op->type, iree_hal_metal_queue_classify_waits(op));
  switch (action) {
    case IREE_HAL_METAL_WAIT_ACTION_ISSUE:
      iree_hal_metal_queue_op_release_waits(op);
      iree_status_free(iree_hal_metal_queue_issue(op));
      return iree_ok_status();
    case IREE_HAL_METAL_WAIT_ACTION_ENCODE:
      op->waits_encoded = true;
      iree_status_free(iree_hal_metal_queue_issue(op));
      return iree_ok_status();
    case IREE_HAL_METAL_WAIT_ACTION_DEFER_COMMITTED:
    case IREE_HAL_METAL_WAIT_ACTION_DEFER:
      break;
  }
  const bool commits_signals = action == IREE_HAL_METAL_WAIT_ACTION_DEFER_COMMITTED;
  op->wait_operation.semaphores = (iree_async_semaphore_t**)op->wait_semaphore_list.semaphores;
  op->wait_operation.values = op->wait_semaphore_list.payload_values;
  op->wait_operation.count = op->wait_semaphore_list.count;
  op->wait_operation.mode = IREE_ASYNC_WAIT_MODE_ALL;
  op->wait_operation.satisfied_index = 0;
  iree_async_operation_initialize(
      &op->wait_operation.base, IREE_ASYNC_OPERATION_TYPE_SEMAPHORE_WAIT,
      IREE_ASYNC_OPERATION_FLAG_NONE, iree_hal_metal_queue_wait_completion,
      /*user_data=*/NULL);
  iree_hal_metal_queue_journal_defer(op, "semaphore_wait");
  if (commits_signals) {
    // Keeps the signal list alive past an inline completion until the signals
    // are published as committed below.
    iree_atomic_fetch_add(&op->reference_count, 1, iree_memory_order_relaxed);
  }
  iree_status_t status =
      iree_async_proactor_submit_one(op->queue->proactor, &op->wait_operation.base);
  if (!iree_status_is_ok(status)) {
    // Rejected before acceptance: nothing else references the operation and
    // no signal was published as committed.
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  if (commits_signals) {
    // Accepted: the operation now signals or fails its semaphores once waits
    // that are themselves committed are reached, so later GPU submissions may
    // encode waits on these values.
    for (iree_host_size_t i = 0; i < op->signal_semaphore_list.count; ++i) {
      iree_hal_metal_semaphore_mark_committed_signal(op->signal_semaphore_list.semaphores[i],
                                                     op->signal_semaphore_list.payload_values[i]);
    }
    iree_hal_metal_queue_op_release(op);
  }
  return iree_ok_status();
}

static void iree_hal_metal_queue_wait_completion(void* user_data,
                                                 iree_async_operation_t* base_operation,
                                                 iree_status_t status,
                                                 iree_async_completion_flags_t flags) {
  iree_hal_metal_queue_op_t* op = (iree_hal_metal_queue_op_t*)base_operation;
  iree_hal_metal_queue_journal_resume(op, status);
  iree_hal_metal_queue_op_release_waits(op);
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_complete(op, status);
    return;
  }
  iree_status_free(iree_hal_metal_queue_issue(op));
}

//===----------------------------------------------------------------------===//
// iree_hal_queue_t vtable
//===----------------------------------------------------------------------===//

static iree_hal_metal_queue_t* iree_hal_metal_queue_cast(iree_hal_queue_t* base_queue) {
  return (iree_hal_metal_queue_t*)base_queue;
}

static iree_status_t iree_hal_metal_queue_validate_barriers(
    const iree_hal_queue_barriers_t* barriers) {
  if (!barriers) {
    return iree_ok_status();
  }
  const iree_hal_barrier_list_t* lists[2] = {barriers->before, barriers->after};
  for (iree_host_size_t boundary = 0; boundary < 2; ++boundary) {
    if (!lists[boundary]) {
      continue;
    }
    for (iree_host_size_t i = 0; i < lists[boundary]->count; ++i) {
      if (iree_hal_memory_effects_requires_resources(lists[boundary]->values[i].effects)) {
        return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                                "Metal queues do not support ranged memory transitions");
      }
    }
  }
  return iree_ok_status();
}

static void iree_hal_metal_queue_destroy(iree_hal_queue_t* base_queue) {
  iree_hal_metal_queue_deinitialize(iree_hal_metal_queue_cast(base_queue));
}

static iree_status_t iree_hal_metal_queue_submit_simple(
    iree_hal_metal_queue_t* queue, iree_hal_metal_queue_op_type_t type,
    const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list) {
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(queue, type, wait_semaphore_list,
                                                        signal_semaphore_list, &op));
  return iree_hal_metal_queue_submit(op);
}

static iree_status_t iree_hal_metal_queue_barrier(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    const iree_hal_queue_barriers_t* barriers, iree_hal_queue_barrier_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_validate_barriers(barriers));
  return iree_hal_metal_queue_submit_simple(iree_hal_metal_queue_cast(base_queue),
                                            IREE_HAL_METAL_QUEUE_OP_BARRIER, wait_semaphore_list,
                                            signal_semaphore_list);
}

static iree_status_t iree_hal_metal_queue_allocate_gpu_op(
    iree_hal_metal_queue_t* queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_metal_queue_op_t** out_op) {
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(
      queue, IREE_HAL_METAL_QUEUE_OP_GPU, wait_semaphore_list, signal_semaphore_list, &op));
  iree_status_t status = iree_hal_metal_recording_initialize(
      &queue->block_pool, /*retain_resources=*/true, &op->gpu.recording);
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  op->gpu.owns_recording = true;
  *out_op = op;
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_queue_execute(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list,
    iree_hal_command_buffer_t* command_buffer, iree_hal_buffer_binding_table_t binding_table,
    iree_hal_queue_execute_flags_t flags) {
  iree_hal_metal_queue_t* queue = iree_hal_metal_queue_cast(base_queue);
  if (!command_buffer) {
    return iree_hal_metal_queue_submit_simple(queue, IREE_HAL_METAL_QUEUE_OP_BARRIER,
                                              wait_semaphore_list, signal_semaphore_list);
  }
  if (!iree_hal_metal_command_buffer_isa(command_buffer)) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "command buffer was not created by the Metal driver");
  }
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(
      queue, IREE_HAL_METAL_QUEUE_OP_GPU, wait_semaphore_list, signal_semaphore_list, &op));
  op->gpu.command_buffer = command_buffer;
  iree_status_t status = iree_hal_resource_set_insert(op->resource_set, 1, &command_buffer);
  if (iree_status_is_ok(status) && binding_table.count) {
    iree_hal_buffer_binding_t* bindings = NULL;
    status = iree_arena_allocate_array(&op->arena, binding_table.count, sizeof(*bindings),
                                       (void**)&bindings);
    if (iree_status_is_ok(status)) {
      memcpy(bindings, binding_table.bindings, binding_table.count * sizeof(*bindings));
      op->gpu.binding_table.count = binding_table.count;
      op->gpu.binding_table.bindings = bindings;
      status = iree_hal_resource_set_insert_strided(op->resource_set, binding_table.count, bindings,
                                                    offsetof(iree_hal_buffer_binding_t, buffer),
                                                    sizeof(*bindings));
    }
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  return iree_hal_metal_queue_submit(op);
}

static iree_status_t iree_hal_metal_queue_host_call(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_host_call_t call,
    const uint64_t args[4], iree_hal_host_call_flags_t flags) {
  iree_hal_metal_queue_t* queue = iree_hal_metal_queue_cast(base_queue);
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(
      queue, IREE_HAL_METAL_QUEUE_OP_HOST_CALL, wait_semaphore_list, signal_semaphore_list, &op));
  op->host_call.call = call;
  memcpy(op->host_call.args, args, sizeof(op->host_call.args));
  op->host_call.flags = flags;
  if (call.resource) {
    iree_status_t status = iree_hal_resource_set_insert(op->resource_set, 1, &call.resource);
    if (!iree_status_is_ok(status)) {
      iree_hal_metal_queue_op_free(op);
      return status;
    }
  }
  return iree_hal_metal_queue_submit(op);
}

static iree_status_t iree_hal_metal_queue_query_dispatch_concurrency(
    iree_hal_queue_t* base_queue, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function, iree_hal_queue_dispatch_concurrency_params_t params,
    iree_hal_queue_dispatch_concurrency_flags_t flags,
    iree_hal_queue_dispatch_concurrency_t* out_concurrency) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "Metal queue dispatch concurrency queries are not implemented");
}

static iree_status_t iree_hal_metal_queue_dispatch(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_executable_t* executable,
    iree_hal_executable_function_t function, const iree_hal_dispatch_config_t config,
    iree_const_byte_span_t constants, const iree_hal_buffer_ref_list_t bindings,
    const iree_hal_queue_barriers_t* barriers, iree_hal_dispatch_flags_t flags) {
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_validate_barriers(barriers));
  iree_hal_metal_queue_t* queue = iree_hal_metal_queue_cast(base_queue);
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(
      iree_hal_metal_queue_allocate_gpu_op(queue, wait_semaphore_list, signal_semaphore_list, &op));
  iree_status_t status = iree_hal_metal_recording_dispatch(&op->gpu.recording, executable, function,
                                                           &config, constants, bindings, flags);
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  return iree_hal_metal_queue_submit(op);
}

static iree_status_t iree_hal_metal_queue_atomic_wait(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_buffer_t* target_buffer,
    iree_device_size_t target_offset, iree_hal_atomic_wait_params_t params,
    const iree_hal_queue_barriers_t* barriers) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "Metal queues do not support atomic waits");
}

static iree_status_t iree_hal_metal_queue_atomic_store(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_buffer_t* target_buffer,
    iree_device_size_t target_offset, iree_hal_atomic_store_params_t params,
    const iree_hal_queue_barriers_t* barriers) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED, "Metal queues do not support atomic stores");
}

static iree_status_t iree_hal_metal_queue_atomic_rmw(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_buffer_t* target_buffer,
    iree_device_size_t target_offset, iree_hal_atomic_rmw_params_t params,
    const iree_hal_queue_barriers_t* barriers) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "Metal queues do not support atomic read-modify-write");
}

static iree_status_t iree_hal_metal_queue_timestamp(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_buffer_t* target_buffer,
    iree_device_size_t target_offset, const iree_hal_queue_barriers_t* barriers,
    iree_hal_timestamp_flags_t flags) {
  if (!iree_hal_queue_family_spec(iree_hal_queue_family(base_queue))->timestamp_frequency_hz) {
    return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                            "this Metal device publishes no timestamp domain");
  }
  if (flags != IREE_HAL_TIMESTAMP_FLAG_NONE) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "unsupported timestamp flags 0x%" PRIx64, flags);
  }
  if (!target_buffer || (target_offset % sizeof(uint64_t)) != 0) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "timestamp target must be 8-byte aligned");
  }
  const iree_device_size_t byte_length = iree_hal_buffer_byte_length(target_buffer);
  if (target_offset > byte_length || byte_length - target_offset < sizeof(uint64_t)) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "timestamp target [%" PRIu64 ", +8) exceeds buffer length %" PRIu64,
                            (uint64_t)target_offset, (uint64_t)byte_length);
  }
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_validate_barriers(barriers));
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(
      iree_hal_metal_queue_cast(base_queue), IREE_HAL_METAL_QUEUE_OP_HOST_TIMESTAMP,
      wait_semaphore_list, signal_semaphore_list, &op));
  op->timestamp.target_buffer = target_buffer;
  op->timestamp.target_offset = target_offset;
  iree_status_t status = iree_hal_resource_set_insert(op->resource_set, 1, &target_buffer);
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  return iree_hal_metal_queue_submit(op);
}

static iree_status_t iree_hal_metal_queue_flush(iree_hal_queue_t* base_queue) {
  // Submissions are committed when their waits resolve; nothing is buffered.
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_queue_validate_alloca_request(
    const iree_hal_pool_capabilities_t* capabilities, iree_host_size_t index,
    const iree_hal_pool_reservation_request_t* request) {
  if (capabilities->max_allocation_size != 0 &&
      request->allocation_size > capabilities->max_allocation_size) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "allocation request %" PRIhsz " size %" PRIdsz
                            " exceeds source pool maximum %" PRIdsz,
                            index, request->allocation_size, capabilities->max_allocation_size);
  }
  if (!iree_device_size_is_valid_alignment(request->min_alignment) ||
      request->min_alignment > capabilities->max_allocation_alignment) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "allocation request %" PRIhsz " alignment %" PRIdsz
                            " exceeds source pool maximum %" PRIdsz,
                            index, request->min_alignment, capabilities->max_allocation_alignment);
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_queue_alloca(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_hal_pool_t* pool,
    iree_host_size_t request_count, const iree_hal_pool_reservation_request_t* requests,
    iree_hal_buffer_t** IREE_RESTRICT out_buffers) {
  iree_hal_metal_queue_t* queue = iree_hal_metal_queue_cast(base_queue);
  iree_hal_pool_capabilities_t capabilities;
  iree_hal_pool_query_capabilities(pool, &capabilities);

  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(
      queue, IREE_HAL_METAL_QUEUE_OP_ALLOCA, wait_semaphore_list, signal_semaphore_list, &op));
  op->alloca.pool = pool;
  op->alloca.count = request_count;
  iree_status_t status = iree_arena_allocate_array(
      &op->arena, request_count, sizeof(*op->alloca.requests), (void**)&op->alloca.requests);
  if (iree_status_is_ok(status)) {
    status =
        iree_arena_allocate_array(&op->arena, request_count, sizeof(*op->alloca.transient_buffers),
                                  (void**)&op->alloca.transient_buffers);
  }
  if (iree_status_is_ok(status)) {
    status = iree_arena_allocate_array(&op->arena, request_count, sizeof(*op->alloca.reservations),
                                       (void**)&op->alloca.reservations);
  }
  if (iree_status_is_ok(status)) {
    status = iree_arena_allocate_array(&op->arena, request_count, sizeof(*op->alloca.acquire_infos),
                                       (void**)&op->alloca.acquire_infos);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_arena_allocate_array(&op->arena, request_count, sizeof(*op->alloca.backing_buffers),
                                  (void**)&op->alloca.backing_buffers);
  }
  if (iree_status_is_ok(status)) {
    memset(op->alloca.transient_buffers, 0, request_count * sizeof(*op->alloca.transient_buffers));
    memset(op->alloca.reservations, 0, request_count * sizeof(*op->alloca.reservations));
    memset(op->alloca.acquire_infos, 0, request_count * sizeof(*op->alloca.acquire_infos));
    memset(op->alloca.backing_buffers, 0, request_count * sizeof(*op->alloca.backing_buffers));
  }
  for (iree_host_size_t i = 0; iree_status_is_ok(status) && i < request_count; ++i) {
    op->alloca.requests[i] = requests[i];
    status = iree_hal_metal_queue_validate_alloca_request(&capabilities, i, &requests[i]);
    if (!iree_status_is_ok(status)) {
      break;
    }
    const iree_hal_buffer_placement_t placement = {
        .device = queue->hal_device,
        .queue_family_affinity = capabilities.queue_family_affinity,
        .flags = IREE_HAL_BUFFER_PLACEMENT_FLAG_ASYNCHRONOUS,
    };
    const iree_hal_memory_access_t allowed_access =
        pool->memory_contract ? pool->memory_contract->allowed_access : capabilities.allowed_access;
    const iree_hal_buffer_usage_t allowed_usage =
        pool->memory_contract ? pool->memory_contract->allowed_usage : capabilities.supported_usage;
    status = iree_hal_metal_transient_buffer_create(
        placement, capabilities.memory_type, allowed_access, allowed_usage,
        requests[i].allocation_size, requests[i].allocation_size, pool, queue->host_allocator,
        &op->alloca.transient_buffers[i]);
  }
  if (iree_status_is_ok(status)) {
    status =
        iree_hal_resource_set_insert(op->resource_set, request_count, op->alloca.transient_buffers);
  }
  if (!iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < request_count; ++i) {
      iree_hal_buffer_release(op->alloca.transient_buffers ? op->alloca.transient_buffers[i]
                                                           : NULL);
    }
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  // The caller receives the creation references; the resource set holds the
  // operation's own.
  memcpy(out_buffers, op->alloca.transient_buffers, request_count * sizeof(*out_buffers));
  status = iree_hal_metal_queue_submit(op);
  if (!iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < request_count; ++i) {
      iree_hal_buffer_release(out_buffers[i]);
    }
    memset(out_buffers, 0, request_count * sizeof(*out_buffers));
  }
  return status;
}

static iree_status_t iree_hal_metal_queue_dealloca(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_host_size_t buffer_count,
    iree_hal_buffer_t* const* buffers) {
  iree_hal_metal_queue_t* queue = iree_hal_metal_queue_cast(base_queue);
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(
      queue, IREE_HAL_METAL_QUEUE_OP_DEALLOCA, wait_semaphore_list, signal_semaphore_list, &op));
  op->dealloca.count = buffer_count;
  iree_status_t status = iree_arena_allocate_array(
      &op->arena, buffer_count, sizeof(*op->dealloca.buffers), (void**)&op->dealloca.buffers);
  if (iree_status_is_ok(status)) {
    status = iree_arena_allocate_array(&op->arena, buffer_count, sizeof(*op->dealloca.reservations),
                                       (void**)&op->dealloca.reservations);
  }
  if (iree_status_is_ok(status)) {
    memcpy(op->dealloca.buffers, buffers, buffer_count * sizeof(*buffers));
    memset(op->dealloca.reservations, 0, buffer_count * sizeof(*op->dealloca.reservations));
    status = iree_hal_resource_set_insert(op->resource_set, buffer_count, op->dealloca.buffers);
  }
  iree_host_size_t marked_count = 0;
  while (iree_status_is_ok(status) && marked_count < buffer_count) {
    iree_hal_pool_t* source_pool = NULL;
    status = iree_hal_buffer_allocation_begin_dealloca(buffers[marked_count], &source_pool);
    if (!iree_status_is_ok(status)) {
      break;
    }
    if (marked_count == 0) {
      op->dealloca.pool = source_pool;
    } else if (source_pool != op->dealloca.pool) {
      iree_hal_buffer_allocation_abort_dealloca(buffers[marked_count]);
      status = iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                                "deallocation transaction spans multiple source pools");
      break;
    }
    ++marked_count;
  }
  if (!iree_status_is_ok(status)) {
    for (iree_host_size_t i = 0; i < marked_count; ++i) {
      iree_hal_buffer_allocation_abort_dealloca(buffers[i]);
    }
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  op->dealloca.marks_owned = true;
  return iree_hal_metal_queue_submit(op);
}

// Captures a transfer batch for host execution: geometry, fill patterns, and
// update payloads are copied; buffers are retained.
static iree_status_t iree_hal_metal_queue_capture_host_transfer(
    iree_hal_metal_queue_op_t* op, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  IREE_RETURN_IF_ERROR(iree_arena_allocate_array(&op->arena, operation_count,
                                                 sizeof(*op->transfer.operations),
                                                 (void**)&op->transfer.operations));
  op->transfer.count = operation_count;
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    iree_hal_transfer_operation_t* operation = &op->transfer.operations[i];
    *operation = operations[i];
    void* region_storage = NULL;
    IREE_RETURN_IF_ERROR(
        iree_arena_allocate(&op->arena, sizeof(iree_hal_transfer_region_t), &region_storage));
    iree_hal_transfer_operation_capture_region(operation, region_storage);
    iree_hal_buffer_t* retained[2] = {NULL, NULL};
    switch (operation->type) {
      case IREE_HAL_TRANSFER_OPERATION_TYPE_FILL: {
        void* pattern = NULL;
        IREE_RETURN_IF_ERROR(
            iree_arena_allocate(&op->arena, operation->fill.pattern_length, &pattern));
        memcpy(pattern, operation->fill.pattern, operation->fill.pattern_length);
        operation->fill.pattern = pattern;
        retained[0] = operation->fill.target_buffer;
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE: {
        const uint64_t length = iree_hal_transfer_operation_length(operation);
        uint8_t* data = NULL;
        if (length) {
          IREE_RETURN_IF_ERROR(
              iree_arena_allocate(&op->arena, (iree_host_size_t)length, (void**)&data));
          iree_hal_transfer_gather_host(
              (const uint8_t*)operation->update.source_buffer + operation->update.source_offset,
              operation->update.region, 0, (iree_host_size_t)length, data);
        }
        iree_hal_transfer_region_t* region = (iree_hal_transfer_region_t*)region_storage;
        region->source_strides.row_stride = region->row_length;
        region->source_strides.slice_stride = region->row_length * region->row_count;
        operation->update.source_buffer = data;
        operation->update.source_offset = 0;
        retained[0] = operation->update.target_buffer;
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_COPY:
        retained[0] = operation->copy.source_buffer;
        retained[1] = operation->copy.target_buffer;
        break;
      case IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD:
        retained[0] = operation->upload.target_buffer;
        break;
      case IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD:
        retained[0] = operation->download.source_buffer;
        break;
    }
    IREE_RETURN_IF_ERROR(iree_hal_resource_set_insert(op->resource_set, 2, retained));
  }
  return iree_ok_status();
}

// Records device-side transfer operations into the operation's recording.
static iree_status_t iree_hal_metal_queue_record_transfer(
    iree_hal_metal_queue_op_t* op, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations) {
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    const iree_hal_transfer_operation_t* operation = &operations[i];
    if (iree_hal_transfer_operation_length(operation) == 0) {
      continue;
    }
    switch (operation->type) {
      case IREE_HAL_TRANSFER_OPERATION_TYPE_FILL: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_recording_fill(
            &op->gpu.recording,
            iree_hal_make_buffer_ref(operation->fill.target_buffer, operation->fill.target_offset,
                                     IREE_HAL_WHOLE_BUFFER),
            operation->fill.pattern, operation->fill.pattern_length, operation->fill.region));
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_UPDATE: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_recording_update(
            &op->gpu.recording, operation->update.source_buffer, operation->update.source_offset,
            iree_hal_make_buffer_ref(operation->update.target_buffer,
                                     operation->update.target_offset, IREE_HAL_WHOLE_BUFFER),
            operation->update.region));
        break;
      }
      case IREE_HAL_TRANSFER_OPERATION_TYPE_COPY: {
        IREE_RETURN_IF_ERROR(iree_hal_metal_recording_copy(
            &op->gpu.recording,
            iree_hal_make_buffer_ref(operation->copy.source_buffer, operation->copy.source_offset,
                                     IREE_HAL_WHOLE_BUFFER),
            iree_hal_make_buffer_ref(operation->copy.target_buffer, operation->copy.target_offset,
                                     IREE_HAL_WHOLE_BUFFER),
            operation->copy.region));
        break;
      }
      default:
        return iree_make_status(IREE_STATUS_INTERNAL, "host transfer routed to the GPU path");
    }
  }
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_queue_transfer(
    iree_hal_queue_t* base_queue, const iree_hal_semaphore_list_t wait_semaphore_list,
    const iree_hal_semaphore_list_t signal_semaphore_list, iree_host_size_t operation_count,
    const iree_hal_transfer_operation_t* operations, const iree_hal_queue_barriers_t* barriers) {
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_validate_barriers(barriers));
  iree_hal_metal_queue_t* queue = iree_hal_metal_queue_cast(base_queue);
  bool has_host_endpoint = false;
  for (iree_host_size_t i = 0; i < operation_count; ++i) {
    has_host_endpoint |= operations[i].type == IREE_HAL_TRANSFER_OPERATION_TYPE_UPLOAD ||
                         operations[i].type == IREE_HAL_TRANSFER_OPERATION_TYPE_DOWNLOAD;
  }
  iree_hal_metal_queue_op_t* op = NULL;
  iree_status_t status = iree_ok_status();
  if (has_host_endpoint) {
    // Shared storage is host coherent: a batch with host endpoints runs on the
    // host once its waits resolve on the host.
    IREE_RETURN_IF_ERROR(
        iree_hal_metal_queue_op_allocate(queue, IREE_HAL_METAL_QUEUE_OP_HOST_TRANSFER,
                                         wait_semaphore_list, signal_semaphore_list, &op));
    status = iree_hal_metal_queue_capture_host_transfer(op, operation_count, operations);
  } else {
    IREE_RETURN_IF_ERROR(iree_hal_metal_queue_allocate_gpu_op(queue, wait_semaphore_list,
                                                              signal_semaphore_list, &op));
    status = iree_hal_metal_queue_record_transfer(op, operation_count, operations);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  return iree_hal_metal_queue_submit(op);
}

static iree_status_t iree_hal_metal_queue_submit_file(
    iree_hal_queue_t* base, iree_hal_semaphore_list_t waits, iree_hal_semaphore_list_t signals,
    iree_hal_file_binding_table_t files, iree_hal_buffer_binding_table_t buffers,
    const iree_hal_file_transfer_list_t* transfers, const iree_hal_queue_barriers_t* barriers,
    iree_hal_memory_access_t file_access) {
  iree_hal_metal_queue_t* queue = iree_hal_metal_queue_cast(base);
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_validate_barriers(barriers));
  iree_host_size_t storage_size = 0;
  IREE_RETURN_IF_ERROR(
      iree_hal_file_transfer_batch_storage_size(files, buffers, transfers, &storage_size));
  iree_hal_metal_queue_op_t* op = NULL;
  IREE_RETURN_IF_ERROR(iree_hal_metal_queue_op_allocate(queue, IREE_HAL_METAL_QUEUE_OP_HOST_FILE,
                                                        waits, signals, &op));
  op->file.access = file_access;
  void* storage = NULL;
  iree_status_t status = iree_ok_status();
  if (storage_size) {
    status = iree_arena_allocate_aligned(&op->arena, storage_size, iree_max_align_t, &storage);
  }
  if (iree_status_is_ok(status)) {
    status = iree_hal_file_transfer_batch_capture(base, file_access, files, buffers, transfers,
                                                  storage, &op->file.batch);
  }
  const iree_hal_file_transfer_batch_t* batch = &op->file.batch;
  if (iree_status_is_ok(status) && batch->files.count) {
    status = iree_hal_resource_set_insert_strided(
        op->resource_set, batch->files.count, batch->files.bindings,
        offsetof(iree_hal_file_binding_t, file), sizeof(*batch->files.bindings));
  }
  if (iree_status_is_ok(status) && batch->buffers.count) {
    status = iree_hal_resource_set_insert_strided(
        op->resource_set, batch->buffers.count, batch->buffers.bindings,
        offsetof(iree_hal_buffer_binding_t, buffer), sizeof(*batch->buffers.bindings));
  }
  if (iree_status_is_ok(status) &&
      batch->transfers.type == IREE_HAL_FILE_TRANSFER_LIST_TYPE_INDIRECT) {
    const void* metadata[2] = {batch->transfers.indirect.records.buffer,
                               batch->transfers.indirect.count_buffer};
    status = iree_hal_resource_set_insert(op->resource_set, IREE_ARRAYSIZE(metadata), metadata);
  }
  if (!iree_status_is_ok(status)) {
    iree_hal_metal_queue_op_free(op);
    return status;
  }
  return iree_hal_metal_queue_submit(op);
}

static iree_status_t iree_hal_metal_queue_read(
    iree_hal_queue_t* base, iree_hal_semaphore_list_t waits, iree_hal_semaphore_list_t signals,
    iree_hal_file_binding_table_t files, iree_hal_buffer_binding_table_t buffers,
    const iree_hal_file_transfer_list_t* transfers, const iree_hal_queue_barriers_t* barriers,
    iree_hal_read_flags_t flags) {
  (void)flags;
  return iree_hal_metal_queue_submit_file(base, waits, signals, files, buffers, transfers, barriers,
                                          IREE_HAL_MEMORY_ACCESS_READ);
}

static iree_status_t iree_hal_metal_queue_write(
    iree_hal_queue_t* base, iree_hal_semaphore_list_t waits, iree_hal_semaphore_list_t signals,
    iree_hal_buffer_binding_table_t buffers, iree_hal_file_binding_table_t files,
    const iree_hal_file_transfer_list_t* transfers, const iree_hal_queue_barriers_t* barriers,
    iree_hal_write_flags_t flags) {
  (void)flags;
  return iree_hal_metal_queue_submit_file(base, waits, signals, files, buffers, transfers, barriers,
                                          IREE_HAL_MEMORY_ACCESS_WRITE);
}

static const iree_hal_queue_vtable_t iree_hal_metal_queue_vtable = {
    .destroy = iree_hal_metal_queue_destroy,
    .barrier = iree_hal_metal_queue_barrier,
    .execute = iree_hal_metal_queue_execute,
    .host_call = iree_hal_metal_queue_host_call,
    .query_dispatch_concurrency = iree_hal_metal_queue_query_dispatch_concurrency,
    .dispatch = iree_hal_metal_queue_dispatch,
    .atomic_wait = iree_hal_metal_queue_atomic_wait,
    .atomic_store = iree_hal_metal_queue_atomic_store,
    .atomic_rmw = iree_hal_metal_queue_atomic_rmw,
    .timestamp = iree_hal_metal_queue_timestamp,
    .flush = iree_hal_metal_queue_flush,
    .alloca = iree_hal_metal_queue_alloca,
    .dealloca = iree_hal_metal_queue_dealloca,
    .transfer = iree_hal_metal_queue_transfer,
    .read = iree_hal_metal_queue_read,
    .write = iree_hal_metal_queue_write,
    .map = NULL,
};

iree_status_t iree_hal_metal_queue_initialize(
    const iree_hal_queue_family_t* queue_family, iree_hal_device_t* hal_device,
    id<MTLDevice> device, id<MTLResidencySet> residency_set,
    const iree_hal_metal_builtins_t* builtins, iree_hal_slab_provider_t* slab_provider,
    iree_async_proactor_t* proactor, iree_hal_metal_journal_t* journal,
    iree_allocator_t host_allocator, iree_hal_metal_queue_t* out_queue) {
  memset(out_queue, 0, sizeof(*out_queue));
  id<MTLCommandQueue> command_queue = [device newCommandQueue];
  if (!command_queue) {
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "Metal failed to create a command queue");
  }
  [command_queue addResidencySet:residency_set];
  out_queue->host_allocator = host_allocator;
  out_queue->device = [device retain];
  out_queue->command_queue = command_queue;
  out_queue->builtins = builtins;
  out_queue->slab_provider = slab_provider;
  out_queue->hal_device = hal_device;
  out_queue->proactor = proactor;
  out_queue->journal = journal;
  iree_atomic_store(&out_queue->epoch, 0, iree_memory_order_relaxed);
  iree_arena_block_pool_initialize(/*total_block_size=*/32 * 1024, host_allocator,
                                   &out_queue->block_pool);
  iree_slim_mutex_initialize(&out_queue->commit_mutex);
  iree_hal_queue_params_t queue_params;
  iree_hal_queue_params_initialize(&queue_params);
  iree_hal_queue_initialize(queue_family, &queue_params, &iree_hal_metal_queue_vtable,
                            &out_queue->base);
  return iree_ok_status();
}

void iree_hal_metal_queue_deinitialize(iree_hal_metal_queue_t* queue) {
  const iree_time_t drain_start_time = queue->journal ? iree_time_now() : 0;
  if (queue->journal) {
    iree_hal_metal_journal_record_drain_begin(
        queue->journal, iree_atomic_load(&queue->gpu_inflight_count, iree_memory_order_acquire));
  }
  @autoreleasepool {
    // Drain in-flight command buffers so completion handlers never observe a
    // destroyed queue.
    id<MTLCommandBuffer> fence = [queue->command_queue commandBuffer];
    if (queue->journal) {
      fence.label = @"loom queue drain";
    }
    [fence commit];
    [fence waitUntilCompleted];
  }
  while (iree_atomic_load(&queue->gpu_inflight_count, iree_memory_order_acquire) != 0) {
    iree_thread_yield();
  }
  if (queue->journal) {
    iree_hal_metal_journal_record_drain_end(queue->journal, iree_time_now() - drain_start_time);
  }
  [queue->command_queue release];
  [queue->device release];
  iree_slim_mutex_deinitialize(&queue->commit_mutex);
  iree_arena_block_pool_deinitialize(&queue->block_pool);
}
