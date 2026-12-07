// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "iree/hal/driver/metal/slab_provider.h"

#include <inttypes.h>
#include <string.h>

#include "iree/base/threading/mutex.h"
#include "iree/hal/atomic.h"

// Slab payload alignment guaranteed by MTLBuffer.contents (one VM page).
#define IREE_HAL_METAL_SLAB_ALIGNMENT 16384

// Interval between residency requests; macOS drops idle residency within two
// seconds.
#define IREE_HAL_METAL_RESIDENCY_INTERVAL_MS 500

// How long after the last submission residency is requested.
#define IREE_HAL_METAL_RESIDENCY_KEEP_MS (180 * 1000)

typedef struct iree_hal_metal_slab_entry_t {
  // Host address of slab byte zero.
  uintptr_t base;
  // Byte length of the slab.
  uint64_t length;
  // Retained shared-storage buffer backing the slab.
  id<MTLBuffer> buffer;
} iree_hal_metal_slab_entry_t;

typedef struct iree_hal_metal_slab_provider_t {
  iree_hal_slab_provider_t base;
  // Retained device creating every slab.
  id<MTLDevice> device;
  // Retained device residency set; mutated under |mutex|.
  id<MTLResidencySet> residency_set;
  // Device working-set capacity used as the physical capacity estimate.
  uint64_t physical_capacity;
  // Largest single MTLBuffer the device creates.
  uint64_t max_buffer_length;
  // Guards |entries| and |residency_set|.
  iree_slim_mutex_t mutex;
  // Live slabs sorted by |base|.
  iree_host_size_t entry_count;
  iree_host_size_t entry_capacity;
  iree_hal_metal_slab_entry_t* entries;
  // Serial queue running |residency_timer|.
  dispatch_queue_t residency_queue;
  // Requests residency while |residency_armed|.
  dispatch_source_t residency_timer;
  // Nonzero while |residency_timer| fires.
  iree_atomic_int32_t residency_armed;
  // Time of the last submission.
  iree_atomic_int64_t last_use_time;
} iree_hal_metal_slab_provider_t;

static const iree_hal_slab_provider_vtable_t iree_hal_metal_slab_provider_vtable;

static iree_hal_metal_slab_provider_t* iree_hal_metal_slab_provider_cast(
    const iree_hal_slab_provider_t* base_provider) {
  IREE_ASSERT(base_provider->vtable == &iree_hal_metal_slab_provider_vtable);
  return (iree_hal_metal_slab_provider_t*)base_provider;
}

static bool iree_hal_metal_slab_provider_recently_used(iree_hal_metal_slab_provider_t* provider) {
  const iree_time_t last_use_time =
      iree_atomic_load(&provider->last_use_time, iree_memory_order_seq_cst);
  return iree_time_now() - last_use_time <=
         iree_make_duration_ms(IREE_HAL_METAL_RESIDENCY_KEEP_MS);
}

static void iree_hal_metal_slab_provider_arm_residency(iree_hal_metal_slab_provider_t* provider) {
  if (iree_atomic_exchange(&provider->residency_armed, 1, iree_memory_order_seq_cst) != 0) {
    return;
  }
  const int64_t interval = IREE_HAL_METAL_RESIDENCY_INTERVAL_MS * NSEC_PER_MSEC;
  dispatch_source_set_timer(provider->residency_timer, dispatch_time(DISPATCH_TIME_NOW, interval),
                            interval, interval / 10);
}

static void iree_hal_metal_slab_provider_renew_residency(void* context) {
  iree_hal_metal_slab_provider_t* provider = (iree_hal_metal_slab_provider_t*)context;
  if (iree_hal_metal_slab_provider_recently_used(provider)) {
    @autoreleasepool {
      iree_slim_mutex_lock(&provider->mutex);
      [provider->residency_set requestResidency];
      iree_slim_mutex_unlock(&provider->mutex);
    }
    return;
  }
  dispatch_source_set_timer(provider->residency_timer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER,
                            0);
  iree_atomic_store(&provider->residency_armed, 0, iree_memory_order_seq_cst);
  // A submission before the store above did not arm the timer.
  if (iree_hal_metal_slab_provider_recently_used(provider)) {
    iree_hal_metal_slab_provider_arm_residency(provider);
  }
}

void iree_hal_metal_slab_provider_note_use(iree_hal_slab_provider_t* base_provider) {
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  iree_atomic_store(&provider->last_use_time, iree_time_now(), iree_memory_order_seq_cst);
  iree_hal_metal_slab_provider_arm_residency(provider);
}

iree_status_t iree_hal_metal_slab_provider_create(id<MTLDevice> device,
                                                  id<MTLResidencySet> residency_set,
                                                  iree_allocator_t host_allocator,
                                                  iree_hal_slab_provider_t** out_provider) {
  IREE_ASSERT_ARGUMENT(out_provider);
  *out_provider = NULL;
  iree_hal_metal_slab_provider_t* provider = NULL;
  IREE_RETURN_IF_ERROR(iree_allocator_malloc(host_allocator, sizeof(*provider), (void**)&provider));
  memset(provider, 0, sizeof(*provider));
  iree_hal_slab_provider_initialize(&iree_hal_metal_slab_provider_vtable, host_allocator,
                                    &provider->base);
  provider->device = [device retain];
  provider->residency_set = [residency_set retain];
  provider->physical_capacity = device.recommendedMaxWorkingSetSize;
  provider->max_buffer_length = device.maxBufferLength;
  iree_slim_mutex_initialize(&provider->mutex);
  provider->residency_queue =
      dispatch_queue_create("iree.hal.metal.residency", DISPATCH_QUEUE_SERIAL);
  provider->residency_timer =
      dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, provider->residency_queue);
  dispatch_set_context(provider->residency_timer, provider);
  dispatch_source_set_event_handler_f(provider->residency_timer,
                                      iree_hal_metal_slab_provider_renew_residency);
  dispatch_source_set_timer(provider->residency_timer, DISPATCH_TIME_FOREVER, DISPATCH_TIME_FOREVER,
                            0);
  dispatch_resume(provider->residency_timer);
  *out_provider = &provider->base;
  return iree_ok_status();
}

static void iree_hal_metal_slab_provider_destroy(iree_hal_slab_provider_t* base_provider) {
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  iree_allocator_t host_allocator = provider->base.host_allocator;
  IREE_ASSERT(provider->entry_count == 0, "slabs outlived their provider");
  // Waits for a running handler; none starts once the source is cancelled.
  dispatch_source_cancel(provider->residency_timer);
  dispatch_sync(provider->residency_queue, ^{
                });
  dispatch_release(provider->residency_timer);
  dispatch_release(provider->residency_queue);
  iree_allocator_free(host_allocator, provider->entries);
  iree_slim_mutex_deinitialize(&provider->mutex);
  [provider->residency_set release];
  [provider->device release];
  iree_allocator_free(host_allocator, provider);
}

// Returns the index of the first entry whose base is greater than |address|.
static iree_host_size_t iree_hal_metal_slab_provider_upper_bound(
    const iree_hal_metal_slab_provider_t* provider, uintptr_t address) {
  iree_host_size_t lo = 0, hi = provider->entry_count;
  while (lo < hi) {
    iree_host_size_t mid = lo + (hi - lo) / 2;
    if (provider->entries[mid].base <= address) {
      lo = mid + 1;
    } else {
      hi = mid;
    }
  }
  return lo;
}

static iree_status_t iree_hal_metal_slab_provider_insert_locked(
    iree_hal_metal_slab_provider_t* provider, id<MTLBuffer> buffer) {
  if (provider->entry_count == provider->entry_capacity) {
    iree_host_size_t new_capacity = iree_max((iree_host_size_t)16, provider->entry_capacity * 2);
    IREE_RETURN_IF_ERROR(iree_allocator_realloc_array(provider->base.host_allocator, new_capacity,
                                                      sizeof(provider->entries[0]),
                                                      (void**)&provider->entries));
    provider->entry_capacity = new_capacity;
  }
  uintptr_t base = (uintptr_t)buffer.contents;
  iree_host_size_t index = iree_hal_metal_slab_provider_upper_bound(provider, base);
  memmove(&provider->entries[index + 1], &provider->entries[index],
          (provider->entry_count - index) * sizeof(provider->entries[0]));
  provider->entries[index] = (iree_hal_metal_slab_entry_t){
      .base = base,
      .length = buffer.length,
      .buffer = buffer,
  };
  ++provider->entry_count;
  [provider->residency_set addAllocation:buffer];
  [provider->residency_set commit];
  return iree_ok_status();
}

static id<MTLBuffer> iree_hal_metal_slab_provider_remove_locked(
    iree_hal_metal_slab_provider_t* provider, uintptr_t base) {
  iree_host_size_t index = iree_hal_metal_slab_provider_upper_bound(provider, base);
  if (index == 0 || provider->entries[index - 1].base != base) {
    return nil;
  }
  --index;
  id<MTLBuffer> buffer = provider->entries[index].buffer;
  memmove(&provider->entries[index], &provider->entries[index + 1],
          (provider->entry_count - index - 1) * sizeof(provider->entries[0]));
  --provider->entry_count;
  [provider->residency_set removeAllocation:buffer];
  [provider->residency_set commit];
  return buffer;
}

iree_status_t iree_hal_metal_slab_provider_resolve(iree_hal_slab_provider_t* base_provider,
                                                   const void* host_pointer,
                                                   iree_device_size_t length,
                                                   id<MTLBuffer>* out_buffer,
                                                   uint64_t* out_offset) {
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  const uintptr_t address = (uintptr_t)host_pointer;
  iree_slim_mutex_lock(&provider->mutex);
  iree_host_size_t index = iree_hal_metal_slab_provider_upper_bound(provider, address);
  bool found = false;
  if (index > 0) {
    const iree_hal_metal_slab_entry_t* entry = &provider->entries[index - 1];
    const uint64_t offset = address - entry->base;
    if (offset <= entry->length && length <= entry->length - offset) {
      *out_buffer = entry->buffer;
      *out_offset = offset;
      found = true;
    }
  }
  iree_slim_mutex_unlock(&provider->mutex);
  if (!found) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "host range %p+%" PRIu64
                            " is not backed by Metal device memory; buffers used by Metal "
                            "execution must be allocated from pools on the Metal device",
                            host_pointer, (uint64_t)length);
  }
  return iree_ok_status();
}

void iree_hal_metal_slab_provider_make_resident(iree_hal_slab_provider_t* base_provider,
                                                id<MTLBuffer> buffer) {
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  iree_slim_mutex_lock(&provider->mutex);
  [provider->residency_set addAllocation:buffer];
  [provider->residency_set commit];
  iree_slim_mutex_unlock(&provider->mutex);
}

void iree_hal_metal_slab_provider_evict(iree_hal_slab_provider_t* base_provider,
                                        id<MTLBuffer> buffer) {
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  iree_slim_mutex_lock(&provider->mutex);
  [provider->residency_set removeAllocation:buffer];
  [provider->residency_set commit];
  iree_slim_mutex_unlock(&provider->mutex);
}

static iree_status_t iree_hal_metal_slab_provider_query_allocation_cost(
    iree_hal_slab_provider_t* base_provider, iree_hal_slab_request_t request,
    uint64_t* out_byte_length) {
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  if (request.min_length > provider->max_buffer_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE,
                            "Metal slab length %" PRIu64
                            " exceeds the device maximum buffer length %" PRIu64,
                            (uint64_t)request.min_length, provider->max_buffer_length);
  }
  *out_byte_length = iree_device_align(request.min_length, IREE_HAL_METAL_SLAB_ALIGNMENT);
  return iree_ok_status();
}

static iree_status_t iree_hal_metal_slab_provider_acquire_slab(
    iree_hal_slab_provider_t* base_provider, iree_device_size_t min_length,
    iree_device_size_t min_alignment, iree_hal_slab_t* out_slab,
    iree_hal_slab_release_info_t* out_release_info) {
  *out_release_info = (iree_hal_slab_release_info_t){0};
  memset(out_slab, 0, sizeof(*out_slab));
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  if (min_alignment > IREE_HAL_METAL_SLAB_ALIGNMENT) {
    return iree_make_status(IREE_STATUS_INVALID_ARGUMENT,
                            "Metal slab alignment %" PRIu64 " exceeds the %u byte page alignment",
                            (uint64_t)min_alignment, IREE_HAL_METAL_SLAB_ALIGNMENT);
  }
  if (min_length == 0 || min_length > provider->max_buffer_length) {
    return iree_make_status(IREE_STATUS_OUT_OF_RANGE, "Metal slab length %" PRIu64 " is invalid",
                            (uint64_t)min_length);
  }
  IREE_TRACE_ZONE_BEGIN(z0);
  const iree_device_size_t length = iree_device_align(min_length, IREE_HAL_METAL_SLAB_ALIGNMENT);
  id<MTLBuffer> buffer = nil;
  @autoreleasepool {
    buffer = [provider->device
        newBufferWithLength:(NSUInteger)length
                    options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
  }
  if (!buffer) {
    IREE_TRACE_ZONE_END(z0);
    return iree_make_status(IREE_STATUS_RESOURCE_EXHAUSTED,
                            "Metal failed to allocate a %" PRIu64 " byte shared buffer",
                            (uint64_t)length);
  }
  iree_slim_mutex_lock(&provider->mutex);
  iree_status_t status = iree_hal_metal_slab_provider_insert_locked(provider, buffer);
  iree_slim_mutex_unlock(&provider->mutex);
  if (!iree_status_is_ok(status)) {
    [buffer release];
    IREE_TRACE_ZONE_END(z0);
    return status;
  }
  out_slab->base_ptr = (uint8_t*)buffer.contents;
  out_slab->length = length;
  out_slab->provider_handle = (uint64_t)(uintptr_t)buffer;
  out_slab->native_allocation.byte_length = length;
  out_slab->native_allocation.granularity = IREE_HAL_METAL_SLAB_ALIGNMENT;
  out_slab->maintenance_range = iree_hal_make_buffer_range(0, length);
  out_slab->host_properties =
      IREE_HAL_HOST_MEMORY_PROPERTY_READ_CACHED | IREE_HAL_HOST_MEMORY_PROPERTY_WRITE_BACK;
  out_slab->allocation_alignment = IREE_HAL_METAL_SLAB_ALIGNMENT;
  IREE_TRACE_ZONE_END(z0);
  return iree_ok_status();
}

static iree_hal_slab_release_info_t iree_hal_metal_slab_provider_release_slab(
    iree_hal_slab_provider_t* base_provider, const iree_hal_slab_t* slab) {
  iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  iree_slim_mutex_lock(&provider->mutex);
  id<MTLBuffer> buffer =
      iree_hal_metal_slab_provider_remove_locked(provider, (uintptr_t)slab->base_ptr);
  iree_slim_mutex_unlock(&provider->mutex);
  IREE_ASSERT(buffer == (id<MTLBuffer>)(uintptr_t)slab->provider_handle);
  [buffer release];
  return (iree_hal_slab_release_info_t){0};
}

static iree_status_t iree_hal_metal_slab_provider_wrap_buffer(
    iree_hal_slab_provider_t* base_provider, const iree_hal_slab_t* slab,
    iree_device_size_t slab_offset, iree_device_size_t allocation_size,
    iree_hal_memory_access_t allowed_access, iree_hal_buffer_usage_t allowed_usage,
    iree_hal_buffer_release_callback_t release_callback, iree_hal_buffer_t** out_buffer) {
  iree_byte_span_t data = {
      .data = slab->base_ptr,
      .data_length = (iree_host_size_t)slab->length,
  };
  const iree_hal_buffer_placement_t placement = {
      .queue_family_affinity = IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY,
  };
  iree_status_t status = iree_hal_heap_buffer_wrap(
      placement, IREE_HAL_METAL_SLAB_PROVIDER_MEMORY_TYPE, allowed_access, allowed_usage,
      slab->length, data, release_callback, base_provider->host_allocator, out_buffer);
  if (iree_status_is_ok(status)) {
    (*out_buffer)->byte_offset = slab_offset;
    (*out_buffer)->byte_length = allocation_size;
    (*out_buffer)->memory.binding_offset = slab_offset;
    (*out_buffer)->memory.offset = slab_offset;
  }
  return status;
}

static iree_status_t iree_hal_metal_slab_provider_validate_asan_options(
    const iree_hal_slab_provider_t* base_provider, const iree_hal_asan_pool_options_t* options) {
  return iree_make_status(IREE_STATUS_UNIMPLEMENTED,
                          "Metal slab provider does not support HAL ASAN range advice");
}

static void iree_hal_metal_slab_provider_advise_asan_range(
    iree_hal_slab_provider_t* base_provider, const iree_hal_slab_t* slab,
    iree_device_size_t backing_offset, iree_hal_asan_range_advice_flags_t advice_flags,
    const iree_hal_asan_allocation_layout_t* layout) {
  IREE_ASSERT(false, "Metal slab provider cannot advise ASAN ranges");
}

// Shared-storage allocations are committed and zeroed at creation.
static void iree_hal_metal_slab_provider_prefault(iree_hal_slab_provider_t* base_provider,
                                                  const iree_hal_slab_t* slab,
                                                  iree_device_size_t offset,
                                                  iree_device_size_t length) {}

static void iree_hal_metal_slab_provider_trim(iree_hal_slab_provider_t* base_provider,
                                              iree_hal_pool_trim_flags_t flags) {}

static void iree_hal_metal_slab_provider_query_stats(const iree_hal_slab_provider_t* base_provider,
                                                     iree_hal_slab_provider_visited_set_t* visited,
                                                     iree_hal_slab_provider_stats_t* out_stats) {
  (void)iree_hal_slab_provider_visited(visited, base_provider);
}

static void iree_hal_metal_slab_provider_query_properties(
    const iree_hal_slab_provider_t* base_provider,
    iree_hal_slab_provider_properties_t* out_properties) {
  const iree_hal_metal_slab_provider_t* provider = iree_hal_metal_slab_provider_cast(base_provider);
  out_properties->memory_type = IREE_HAL_METAL_SLAB_PROVIDER_MEMORY_TYPE;
  out_properties->physical_capacity = provider->physical_capacity;
  out_properties->max_allocation_size = provider->max_buffer_length;
  out_properties->allocation_alignment = IREE_HAL_METAL_SLAB_ALIGNMENT;
  out_properties->max_allocation_alignment = IREE_HAL_METAL_SLAB_ALIGNMENT;
  out_properties->maintenance_alignment = 1;
  out_properties->supported_usage = IREE_HAL_METAL_SLAB_PROVIDER_BUFFER_USAGE;
  out_properties->queue_family_affinity = IREE_HAL_QUEUE_FAMILY_AFFINITY_ANY;
  out_properties->atomic_operations =
      iree_hal_atomic_operation_capabilities_for_host(IREE_HAL_ATOMIC_OPERATION_FLAGS_ALL);
}

static bool iree_hal_metal_slab_provider_query_import_requirements(
    const iree_hal_slab_provider_t* base_provider, iree_hal_external_storage_class_t storage_class,
    iree_hal_pool_import_requirements_t* out_requirements) {
  memset(out_requirements, 0, sizeof(*out_requirements));
  return false;
}

static void iree_hal_metal_slab_provider_acquire_slabs(iree_hal_slab_provider_t* provider,
                                                       iree_hal_slab_acquire_request_t* request) {
  iree_hal_slab_provider_acquire_slabs_inline(provider, request,
                                              iree_hal_metal_slab_provider_acquire_slab,
                                              iree_hal_metal_slab_provider_release_slab);
}

static void iree_hal_metal_slab_provider_release_slabs(iree_hal_slab_provider_t* provider,
                                                       iree_hal_slab_release_request_t* request) {
  iree_hal_slab_provider_release_slabs_inline(provider, request,
                                              iree_hal_metal_slab_provider_release_slab);
}

static const iree_hal_slab_provider_vtable_t iree_hal_metal_slab_provider_vtable = {
    .destroy = iree_hal_metal_slab_provider_destroy,
    .query_allocation_cost = iree_hal_metal_slab_provider_query_allocation_cost,
    .acquire_slabs = iree_hal_metal_slab_provider_acquire_slabs,
    .release_slabs = iree_hal_metal_slab_provider_release_slabs,
    .wrap_buffer = iree_hal_metal_slab_provider_wrap_buffer,
    .validate_asan_options = iree_hal_metal_slab_provider_validate_asan_options,
    .advise_asan_range = iree_hal_metal_slab_provider_advise_asan_range,
    .prefault = iree_hal_metal_slab_provider_prefault,
    .trim = iree_hal_metal_slab_provider_trim,
    .query_stats = iree_hal_metal_slab_provider_query_stats,
    .query_properties = iree_hal_metal_slab_provider_query_properties,
    .import_slab = NULL,
    .query_import_requirements = iree_hal_metal_slab_provider_query_import_requirements,
};
