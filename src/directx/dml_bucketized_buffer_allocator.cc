// Copyright (c) Microsoft Corporation. All rights reserved.
// Licensed under the MIT License.

#include "dml_bucketized_buffer_allocator.h"

#include "common/ort_api_version.h"

#include <map>
#include <mutex>
#include <unordered_map>

namespace dml_ep {

namespace {

// The GPU allocation of one tensor inside a handle.
struct TensorAllocation {
    size_t sizeInBytes = 0;
    Microsoft::WRL::ComPtr<PluginDmlAllocationInfo> allocation;
};

// One live handle, see DmlBucketizedBufferAllocator::AllocHandle.
struct HandleRange {
    size_t size = 0;
    size_t reservedSize = 0;
    DmlBucketizedBufferAllocator* owner = nullptr;
    AllocatorRoundingMode roundingMode = AllocatorRoundingMode::Disabled;
    std::map<size_t, TensorAllocation> tensors;  // keyed by offset from the base of the range
};

// Handles of every allocator in the process. A data pointer has to be resolved without knowing which
// allocator it came from (the data transfer is shared by all sessions), so the registry is global.
struct HandleRegistry {
    std::mutex mutex;
    std::map<uintptr_t, HandleRange> ranges;  // keyed by the base address of the range
    std::unordered_map<size_t, std::vector<void*>> freeAddressRanges;  // released ranges, keyed by reserved size
};

HandleRegistry& GetHandleRegistry() {
    // Never destroyed: handles can be freed while the process is shutting down.
    static HandleRegistry* registry = new HandleRegistry();
    return *registry;
}

// Returns the handle that contains data and the offset of data inside it, or null.
HandleRange* FindRange(HandleRegistry& registry, const void* data, size_t* offset) {
    const uintptr_t address = reinterpret_cast<uintptr_t>(data);
    auto next = registry.ranges.upper_bound(address);
    if (next == registry.ranges.begin()) {
        return nullptr;
    }

    auto range = std::prev(next);
    if (address - range->first >= range->second.size) {
        return nullptr;
    }

    *offset = address - range->first;
    return &range->second;
}

}  // namespace

PluginDmlAllocationInfo::~PluginDmlAllocationInfo() {
    if (m_owner) {
        m_owner->FreeResource(this, m_pooledResourceId);
    }
}

DmlBucketizedBufferAllocator::~DmlBucketizedBufferAllocator() {
    {
        // ORT can still hold handles of this allocator. Their GPU allocations go back to the pool here,
        // while the pool still exists.
        HandleRegistry& registry = GetHandleRegistry();
        std::lock_guard<std::mutex> lock(registry.mutex);
        for (auto& range : registry.ranges) {
            if (range.second.owner == this) {
                range.second.tensors.clear();
                range.second.owner = nullptr;
            }
        }
    }

#ifdef PRINT_OUTSTANDING_ALLOCATIONS
    if (!m_outstandingAllocationsById.empty()) {
        printf("BucketizedBufferAllocator outstanding allocation indices:\n");
        for (auto& entry : m_outstandingAllocationsById) {
            printf("%u\n", static_cast<int>(entry.first));
        }
        printf("\n");
    }
#endif
}

DmlBucketizedBufferAllocator::DmlBucketizedBufferAllocator(
    const OrtMemoryInfo* memory_info,
    ID3D12Device* device,
    ExecutionContext* context,
    const D3D12_HEAP_PROPERTIES& heapProps,
    D3D12_HEAP_FLAGS heapFlags,
    D3D12_RESOURCE_FLAGS resourceFlags,
    D3D12_RESOURCE_STATES initialState,
    std::unique_ptr<DmlSubAllocator>&& subAllocator) 
    :
    OrtAllocator{NegotiatedOrtApiVersion()}
    , m_device(device)
    , m_heapProperties(heapProps)
    , m_heapFlags(heapFlags)
    , m_resourceFlags(resourceFlags)
    , m_initialState(initialState)
    , m_context(context)
    , m_subAllocator(std::move(subAllocator))
    , m_memoryInfo{memory_info}
{
    OrtAllocator::Alloc = [](OrtAllocator* this_, size_t size) -> void* {
        return reinterpret_cast<DmlBucketizedBufferAllocator*>(this_)->AllocHandle(size);
    };

    OrtAllocator::Free = [](OrtAllocator* this_, void* p) {
        reinterpret_cast<DmlBucketizedBufferAllocator*>(this_)->FreeHandle(p);
    };

    OrtAllocator::Info = [](const OrtAllocator* this_) -> const OrtMemoryInfo* {
        return reinterpret_cast<const DmlBucketizedBufferAllocator*>(this_)->m_memoryInfo;
    };

    OrtAllocator::Reserve = [](OrtAllocator* this_, size_t size) -> void* {
        // Reserve bypasses rounding/pooling if desired; here we just forward to AllocHandle.
        return reinterpret_cast<DmlBucketizedBufferAllocator*>(this_)->AllocHandle(size);
    };

    OrtAllocator::GetStats = nullptr;
    OrtAllocator::AllocOnStream = nullptr;
}

/*static*/ gsl::index DmlBucketizedBufferAllocator::GetBucketIndexFromSize(uint64_t size) {
    // Each bucket is twice as large as the previous one, in ascending order
    gsl::index index = static_cast<gsl::index>(ceil(log2(size)));

    // The smallest bucket is 2^n bytes large, where n = c_minResourceSizeExponent
    index = std::max<gsl::index>(index, c_minResourceSizeExponent);
    index -= c_minResourceSizeExponent;

    return index;
}

/*static*/ uint64_t DmlBucketizedBufferAllocator::GetBucketSizeFromIndex(gsl::index index) {
    return (1ull << (index + c_minResourceSizeExponent));
}

void* DmlBucketizedBufferAllocator::AllocImpl(size_t size) { return AllocImpl(size, m_defaultRoundingMode); }

void* DmlBucketizedBufferAllocator::AllocImpl(size_t size, AllocatorRoundingMode roundingMode) {
    // For some reason lotus likes requesting 0 bytes of memory
    size = std::max<size_t>(1, size);

    Microsoft::WRL::ComPtr<DmlResourceWrapper> resourceWrapper;
    uint64_t resourceId = 0;
    uint64_t bucketSize = 0;

    // Use a pooled resource if the size (post rounding, if requested) matches a bucket size
    if (roundingMode == AllocatorRoundingMode::Enabled ||
        size == GetBucketSizeFromIndex(GetBucketIndexFromSize(size))) {
        Bucket* bucket = nullptr;

        // Find the bucket for this allocation size
        gsl::index bucketIndex = GetBucketIndexFromSize(size);

        if (gsl::narrow_cast<gsl::index>(m_pool.size()) <= bucketIndex) {
            // Ensure there are sufficient buckets
            m_pool.resize(bucketIndex + 1);
        }

        bucket = &m_pool[bucketIndex];
        bucketSize = GetBucketSizeFromIndex(bucketIndex);

        if (bucket->resources.empty()) {
            // No more resources in this bucket - allocate a new one
            resourceWrapper = m_subAllocator->Alloc(gsl::narrow<size_t>(bucketSize));
            resourceId = ++m_currentResourceId;
        } else {
            // Retrieve a resource from the bucket
            resourceWrapper = std::move(bucket->resources.back().resource);
            resourceId = bucket->resources.back().resourceId;
            bucket->resources.pop_back();
        }
    } else {
        // The allocation will not be pooled.  Construct a new one
        bucketSize = (size + 3) & ~3;
        resourceWrapper = m_subAllocator->Alloc(gsl::narrow<size_t>(bucketSize));
        resourceId = ++m_currentResourceId;
    }

    Microsoft::WRL::ComPtr<PluginDmlAllocationInfo> allocInfo =
        wil::MakeOrThrow<PluginDmlAllocationInfo>(this, ++m_currentAllocationId, resourceId, resourceWrapper.Get(), size);

#if _DEBUG
    m_outstandingAllocationsById[allocInfo->GetId()] = allocInfo.Get();
#endif

    return allocInfo.Detach();
}

void DmlBucketizedBufferAllocator::FreeImpl(void* p) {
    // Release Lotus's reference on the allocation.  The allocation
    // also inherits IUnknown, and once its final reference reaches zero
    // it will call FreeResource
    Microsoft::WRL::ComPtr<PluginDmlAllocationInfo> allocInfo;
    allocInfo.Attach(static_cast<PluginDmlAllocationInfo*>(p));
}

void* DmlBucketizedBufferAllocator::AllocHandle(size_t size) {
    // A zero byte request still gets a handle of its own, as it does from AllocImpl
    size = std::max<size_t>(1, size);

    // Reserving a bucket size lets the address range of a freed handle serve the next handle of that bucket
    const size_t reservedSize = gsl::narrow<size_t>(GetBucketSizeFromIndex(GetBucketIndexFromSize(size)));

    HandleRegistry& registry = GetHandleRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);

    void* base = nullptr;
    std::vector<void*>& freeAddressRanges = registry.freeAddressRanges[reservedSize];
    if (!freeAddressRanges.empty()) {
        base = freeAddressRanges.back();
        freeAddressRanges.pop_back();
    } else {
        // Address space only. Nothing reads or writes through a handle, and an access faults.
        base = VirtualAlloc(nullptr, reservedSize, MEM_RESERVE, PAGE_NOACCESS);
        if (base == nullptr) {
            return nullptr;
        }
    }

    HandleRange range;
    range.size = size;
    range.reservedSize = reservedSize;
    range.owner = this;
    range.roundingMode = m_defaultRoundingMode;
    registry.ranges.emplace(reinterpret_cast<uintptr_t>(base), std::move(range));

    return base;
}

void DmlBucketizedBufferAllocator::FreeHandle(void* handle) {
    if (handle == nullptr) {
        return;
    }

    HandleRegistry& registry = GetHandleRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);

    auto range = registry.ranges.find(reinterpret_cast<uintptr_t>(handle));
    if (range == registry.ranges.end()) {
        return;
    }

    // Erasing the range releases the allocations of its tensors. As with FreeImpl, an allocation returns
    // to the pool once its last reference is gone.
    registry.freeAddressRanges[range->second.reservedSize].push_back(handle);
    registry.ranges.erase(range);
}

/*static*/ Microsoft::WRL::ComPtr<PluginDmlAllocationInfo> DmlBucketizedBufferAllocator::GetAllocationFromData(
    const void* data,
    size_t sizeInBytes) {
    if (data == nullptr || sizeInBytes == 0) {
        return nullptr;
    }

    HandleRegistry& registry = GetHandleRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);

    size_t offset = 0;
    HandleRange* range = FindRange(registry, data, &offset);
    if (range == nullptr || range->owner == nullptr || sizeInBytes > range->size - offset) {
        return nullptr;
    }

    auto existing = range->tensors.find(offset);
    if (existing != range->tensors.end() && existing->second.sizeInBytes == sizeInBytes) {
        return existing->second.allocation;
    }

    // ORT gives the bytes of a tensor to another tensor only after the last use of the first one, so
    // whatever overlaps the new tensor is no longer needed. Allocations never overlap each other, which
    // means at most one of them starts before offset.
    auto overlapping = range->tensors.lower_bound(offset);
    if (overlapping != range->tensors.begin()) {
        auto previous = std::prev(overlapping);
        if (previous->first + previous->second.sizeInBytes > offset) {
            overlapping = previous;
        }
    }
    while (overlapping != range->tensors.end() && overlapping->first < offset + sizeInBytes) {
        overlapping = range->tensors.erase(overlapping);
    }

    TensorAllocation tensor;
    tensor.sizeInBytes = sizeInBytes;
    tensor.allocation.Attach(
        static_cast<PluginDmlAllocationInfo*>(range->owner->AllocImpl(sizeInBytes, range->roundingMode)));

    Microsoft::WRL::ComPtr<PluginDmlAllocationInfo> allocation = tensor.allocation;
    range->tensors.emplace(offset, std::move(tensor));
    return allocation;
}

/*static*/ DmlBucketizedBufferAllocator* DmlBucketizedBufferAllocator::GetOwnerFromData(const void* data) {
    if (data == nullptr) {
        return nullptr;
    }

    HandleRegistry& registry = GetHandleRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);

    size_t offset = 0;
    HandleRange* range = FindRange(registry, data, &offset);
    return range != nullptr ? range->owner : nullptr;
}

void DmlBucketizedBufferAllocator::FreeResource(void* p, uint64_t pooledResourceId) {
    PluginDmlAllocationInfo* allocInfo = static_cast<PluginDmlAllocationInfo*>(p);

    if (allocInfo->GetOwner() != this) {
        // This allocation doesn't belong to this allocator!
        ORT_THROW_HR(E_INVALIDARG);
    }

    // Free the resource to the pool if its size matches a bucket size
    gsl::index bucketIndex = GetBucketIndexFromSize(allocInfo->GetRequestedSize());
    if (GetBucketSizeFromIndex(bucketIndex) == allocInfo->GetResource()->GetDesc().Width) {
        // Return the resource to the bucket
        Bucket* bucket = &m_pool[bucketIndex];

        Resource resource = {allocInfo->DetachResourceWrapper(), pooledResourceId};
        bucket->resources.push_back(resource);
    } else {
        if (!m_context->IsClosed()) {
            // Free the underlying allocation once queued work has completed.
            m_context->QueueReference(allocInfo->GetResource());
        }

        allocInfo->DetachResourceWrapper();
    }

#if _DEBUG
    m_outstandingAllocationsById.erase(allocInfo->GetId());
#endif

    // The allocation info is already destructing at this point
}


const PluginDmlAllocationInfo* DmlBucketizedBufferAllocator::DecodeDataHandle(const void* opaqueHandle) {
    if (opaqueHandle == nullptr) {
        // There is no memory allocated which needs to be decoded.
        ORT_THROW_HR(E_INVALIDARG);
    }
    const auto* allocInfo = static_cast<const PluginDmlAllocationInfo*>(opaqueHandle);
    return allocInfo;
}

void DmlBucketizedBufferAllocator::SetDefaultRoundingMode(AllocatorRoundingMode roundingMode)
{
    m_defaultRoundingMode = roundingMode;
}

}  // namespace dml_ep
