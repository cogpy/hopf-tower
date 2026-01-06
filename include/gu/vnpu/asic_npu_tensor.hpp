/**
 * @file asic_npu_tensor.hpp
 * @brief ASIC-NPU Tensor Integration for vNPU System
 * 
 * Provides tensor types and utilities for ASIC-NPU device integration,
 * following the tensor specification:
 * 
 * {
 *   "id": "beast",
 *   "name": "asic-npu",
 *   "dtype": "",
 *   "shape": [[i],[j,k],...,[m,...,n]],
 *   "device": "npu0",
 *   "memoryBytes": [*]
 * }
 */

#ifndef GU_VNPU_ASIC_NPU_TENSOR_HPP
#define GU_VNPU_ASIC_NPU_TENSOR_HPP

#include "../core/tensor.hpp"
#include "../core/config.hpp"
#include <string>
#include <vector>
#include <memory>
#include <cstdint>

namespace gu {
namespace vnpu {

// =============================================================================
// ASIC-NPU Tensor Descriptor
// =============================================================================

/**
 * @brief Descriptor for ASIC-NPU tensor following the beast specification
 */
struct ASICNPUTensorDesc {
    std::string id = "beast";
    std::string name = "asic-npu";
    DType dtype = DType::Float32;
    std::vector<std::vector<size_t>> shape;  // Nested shape [[i],[j,k],...]
    std::string device = "npu0";
    std::vector<size_t> memory_bytes;
    
    /**
     * @brief Compute total number of elements
     */
    size_t total_elements() const {
        size_t total = 1;
        for (const auto& dim_group : shape) {
            for (size_t d : dim_group) {
                total *= d;
            }
        }
        return total;
    }
    
    /**
     * @brief Compute total memory in bytes
     */
    size_t total_memory() const {
        if (!memory_bytes.empty()) {
            size_t total = 0;
            for (size_t m : memory_bytes) {
                total += m;
            }
            return total;
        }
        // Estimate from shape and dtype
        size_t elem_size = 4;  // Default float32
        switch (dtype) {
            case DType::Float16:
            case DType::BFloat16:
                elem_size = 2;
                break;
            case DType::Float64:
                elem_size = 8;
                break;
            case DType::Int8:
            case DType::UInt8:
                elem_size = 1;
                break;
            case DType::Binary:
                elem_size = 1;  // Packed bits
                break;
            default:
                elem_size = 4;
        }
        return total_elements() * elem_size;
    }
    
    /**
     * @brief Flatten nested shape to 1D
     */
    std::vector<size_t> flat_shape() const {
        std::vector<size_t> result;
        for (const auto& dim_group : shape) {
            for (size_t d : dim_group) {
                result.push_back(d);
            }
        }
        return result;
    }
};

// =============================================================================
// ASIC-NPU Tensor
// =============================================================================

/**
 * @brief Tensor allocated on ASIC-NPU device
 * 
 * This tensor type is designed for the vNPU ASIC fabric, supporting
 * the nested shape specification and device placement.
 */
template<typename T>
class ASICNPUTensor {
public:
    using Scalar = T;
    
    /**
     * @brief Construct from descriptor
     */
    explicit ASICNPUTensor(const ASICNPUTensorDesc& desc)
        : desc_(desc), data_(desc.total_elements()) {}
    
    /**
     * @brief Construct with shape
     */
    ASICNPUTensor(const std::vector<std::vector<size_t>>& shape,
                  const std::string& device = "npu0")
        : data_(compute_total(shape)) {
        desc_.shape = shape;
        desc_.device = device;
    }
    
    // Descriptor access
    const ASICNPUTensorDesc& descriptor() const { return desc_; }
    ASICNPUTensorDesc& descriptor() { return desc_; }
    
    // Shape access
    const std::vector<std::vector<size_t>>& shape() const { return desc_.shape; }
    std::vector<size_t> flat_shape() const { return desc_.flat_shape(); }
    size_t numel() const { return data_.size(); }
    
    // Data access
    T* data() { return data_.data(); }
    const T* data() const { return data_.data(); }
    
    T& operator[](size_t i) { return data_[i]; }
    const T& operator[](size_t i) const { return data_[i]; }
    
    // Device info
    const std::string& device() const { return desc_.device; }
    bool is_on_asic() const { return desc_.device.find("npu") != std::string::npos; }
    
    /**
     * @brief Convert to DynamicTensor for CPU operations
     */
    DynamicTensor<T> to_cpu() const {
        DynamicTensor<T> result(desc_.flat_shape());
        std::memcpy(result.data(), data_.data(), numel() * sizeof(T));
        return result;
    }
    
    /**
     * @brief Create from DynamicTensor
     */
    static ASICNPUTensor from_cpu(const DynamicTensor<T>& cpu_tensor,
                                   const std::string& device = "npu0") {
        std::vector<std::vector<size_t>> shape;
        for (size_t d : cpu_tensor.shape()) {
            shape.push_back({d});
        }
        ASICNPUTensor result(shape, device);
        std::memcpy(result.data(), cpu_tensor.data(), cpu_tensor.numel() * sizeof(T));
        return result;
    }
    
private:
    ASICNPUTensorDesc desc_;
    std::vector<T> data_;
    
    static size_t compute_total(const std::vector<std::vector<size_t>>& shape) {
        size_t total = 1;
        for (const auto& dim_group : shape) {
            for (size_t d : dim_group) {
                total *= d;
            }
        }
        return total;
    }
};

// =============================================================================
// ASIC-NPU Kernel Handle
// =============================================================================

/**
 * @brief Handle to a compiled ASIC kernel
 */
struct ASICKernelHandle {
    uint64_t id;
    std::string name;
    std::vector<ASICNPUTensorDesc> input_descs;
    std::vector<ASICNPUTensorDesc> output_descs;
    
    bool is_valid() const { return id != 0; }
};

// =============================================================================
// ASIC-NPU Operations
// =============================================================================

namespace ops {

/**
 * @brief Quantized matrix multiplication on ASIC
 * 
 * Dispatches to ASIC fabric for execution.
 */
template<typename T>
inline ASICNPUTensor<T> asic_matmul(const ASICNPUTensor<T>& A,
                                     const ASICNPUTensor<T>& B) {
    // This would dispatch to the vNPU scheduler in a real implementation
    // For now, perform CPU fallback
    auto A_cpu = A.to_cpu();
    auto B_cpu = B.to_cpu();
    
    auto A_shape = A.flat_shape();
    auto B_shape = B.flat_shape();
    
    // Assume 2D matrices
    size_t M = A_shape[0];
    size_t K = A_shape[1];
    size_t N = B_shape[1];
    
    std::vector<std::vector<size_t>> out_shape = {{M}, {N}};
    ASICNPUTensor<T> result(out_shape, A.device());
    
    // Simple matmul
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            T sum = T(0);
            for (size_t k = 0; k < K; ++k) {
                sum += A_cpu[i * K + k] * B_cpu[k * N + j];
            }
            result[i * N + j] = sum;
        }
    }
    
    return result;
}

/**
 * @brief Binary matrix multiplication on ASIC
 * 
 * Uses XNOR-popcount for efficient binary computation.
 */
template<typename T>
inline ASICNPUTensor<T> asic_binary_matmul(const ASICNPUTensor<T>& A,
                                            const ASICNPUTensor<T>& B) {
    // Binary matmul would use ASIC's bitwise ALUs
    // Placeholder: fall back to regular matmul
    return asic_matmul(A, B);
}

/**
 * @brief Parallel hash lookup on ASIC
 */
template<typename T>
inline ASICNPUTensor<T> asic_hash_lookup(const ASICNPUTensor<T>& keys,
                                          const ASICNPUTensor<T>& table) {
    // Would use ASIC's hash pipelines
    // Placeholder implementation
    return keys;
}

} // namespace ops

// =============================================================================
// vNPU Circuit Integration
// =============================================================================

/**
 * @brief Create a vNPU circuit node for ASIC tensor operation
 */
struct ASICCircuitNode {
    std::string op_name;
    std::vector<ASICNPUTensorDesc> inputs;
    std::vector<ASICNPUTensorDesc> outputs;
    ASICKernelHandle kernel;
    
    /**
     * @brief Serialize to JSON for vNPU scheduler
     */
    std::string to_json() const {
        // Simplified JSON output
        std::string json = "{";
        json += "\"op\": \"" + op_name + "\",";
        json += "\"device\": \"asic\",";
        json += "\"kernel_id\": " + std::to_string(kernel.id);
        json += "}";
        return json;
    }
};

} // namespace vnpu
} // namespace gu

#endif // GU_VNPU_ASIC_NPU_TENSOR_HPP
