// Copyright 2026 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_HAL_DRIVER_METAL_SLAB_PROVIDER_H_
#define IREE_HAL_DRIVER_METAL_SLAB_PROVIDER_H_

#import <Metal/Metal.h>

#include "iree/base/api.h"
#include "iree/hal/api.h"
#include "iree/hal/memory/cpu_slab_provider.h"
#include "iree/hal/memory/slab_provider.h"

#ifdef __cplusplus
extern "C" {
#endif  // __cplusplus

// Memory type of MTLStorageModeShared allocations on unified-memory GPUs.
#define IREE_HAL_METAL_SLAB_PROVIDER_MEMORY_TYPE \
  IREE_HAL_CPU_SLAB_PROVIDER_MEMORY_TYPE

// Buffer usage supported by MTLStorageModeShared allocations.
#define IREE_HAL_METAL_SLAB_PROVIDER_BUFFER_USAGE \
  IREE_HAL_CPU_SLAB_PROVIDER_BUFFER_USAGE

// Creates a slab provider whose slabs are MTLStorageModeShared MTLBuffers.
//
// Every slab is added to |residency_set| for its lifetime so shaders can access
// it through MTLBuffer.gpuAddress without binding it. The provider records the
// host address range of each live slab so execution can translate a buffer's
// host binding back to its MTLBuffer and GPU address.
iree_status_t iree_hal_metal_slab_provider_create(
    id<MTLDevice> device, id<MTLResidencySet> residency_set,
    iree_allocator_t host_allocator, iree_hal_slab_provider_t** out_provider);

// Translates |host_pointer| inside a live slab to its MTLBuffer and byte
// offset. The returned MTLBuffer is borrowed; callers retain it while in use.
iree_status_t iree_hal_metal_slab_provider_resolve(
    iree_hal_slab_provider_t* provider, const void* host_pointer,
    iree_device_size_t length, id<MTLBuffer>* out_buffer, uint64_t* out_offset);

// Adds or removes an auxiliary driver allocation (staging, argument tables)
// from the device residency set.
void iree_hal_metal_slab_provider_make_resident(
    iree_hal_slab_provider_t* provider, id<MTLBuffer> buffer);
void iree_hal_metal_slab_provider_evict(iree_hal_slab_provider_t* provider,
                                        id<MTLBuffer> buffer);

// Notes a submission that uses the residency set.
//
// macOS drops the residency of idle allocations after one to two seconds, and
// the next submission waits while it is restored. The provider requests
// residency at intervals until some minutes after the last submission.
void iree_hal_metal_slab_provider_note_use(iree_hal_slab_provider_t* provider);

#ifdef __cplusplus
}  // extern "C"
#endif  // __cplusplus

#endif  // IREE_HAL_DRIVER_METAL_SLAB_PROVIDER_H_
