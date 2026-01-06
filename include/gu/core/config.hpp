/**
 * @file config.hpp
 * @brief GU Library Configuration and Type Definitions
 */

#ifndef GU_CORE_CONFIG_HPP
#define GU_CORE_CONFIG_HPP

#include <cstdint>
#include <cstddef>
#include <array>
#include <type_traits>

namespace gu {

// =============================================================================
// Compile-Time Configuration
// =============================================================================

/** Default floating-point precision */
#ifndef GU_DEFAULT_SCALAR
#define GU_DEFAULT_SCALAR float
#endif

/** Enable SIMD optimizations */
#ifndef GU_ENABLE_SIMD
#define GU_ENABLE_SIMD 1
#endif

/** Enable vNPU integration */
#ifndef GU_ENABLE_VNPU
#define GU_ENABLE_VNPU 1
#endif

// =============================================================================
// Device Types
// =============================================================================

/**
 * @brief Compute device types
 */
enum class Device : uint8_t {
    CPU = 0,
    GPU = 1,
    ASIC_NPU = 2,
    MLE = 3,  // ML Engine Isolate
    AUTO = 255
};

/**
 * @brief Data types for tensors
 */
enum class DType : uint8_t {
    Float16 = 0,
    Float32 = 1,
    Float64 = 2,
    BFloat16 = 3,
    Int8 = 4,
    Int16 = 5,
    Int32 = 6,
    Int64 = 7,
    UInt8 = 8,
    Binary = 9,  // 1-bit for ASIC
    Complex64 = 10,
    Complex128 = 11
};

/**
 * @brief Structure groups for gauge transformations
 */
enum class StructureGroup : uint8_t {
    GL = 0,   // General Linear
    SO = 1,   // Special Orthogonal
    SU = 2,   // Special Unitary
    Spin = 3, // Spin group
    U = 4,    // Unitary
    O = 5,    // Orthogonal
    Sp = 6    // Symplectic
};

/**
 * @brief Activation function types
 */
enum class ActivationType : uint8_t {
    Identity = 0,
    Tanh = 1,
    ReLU = 2,
    ELU = 3,
    GELU = 4,
    Swish = 5,
    Softplus = 6,
    NormPreserving = 7,
    ChiralGate = 8,
    CliffordMix = 9,
    SpinorReLU = 10
};

// =============================================================================
// Type Traits
// =============================================================================

template<DType D>
struct dtype_traits;

template<>
struct dtype_traits<DType::Float32> {
    using type = float;
    static constexpr size_t size = 4;
    static constexpr const char* name = "float32";
};

template<>
struct dtype_traits<DType::Float64> {
    using type = double;
    static constexpr size_t size = 8;
    static constexpr const char* name = "float64";
};

template<>
struct dtype_traits<DType::Int32> {
    using type = int32_t;
    static constexpr size_t size = 4;
    static constexpr const char* name = "int32";
};

template<>
struct dtype_traits<DType::Int64> {
    using type = int64_t;
    static constexpr size_t size = 8;
    static constexpr const char* name = "int64";
};

// =============================================================================
// Compile-Time Shape Utilities
// =============================================================================

/**
 * @brief Compile-time shape representation
 */
template<size_t... Dims>
struct Shape {
    static constexpr size_t rank = sizeof...(Dims);
    static constexpr std::array<size_t, rank> dims = {Dims...};
    
    static constexpr size_t numel() {
        size_t result = 1;
        for (size_t d : dims) result *= d;
        return result;
    }
    
    static constexpr size_t dim(size_t i) {
        return dims[i];
    }
};

/**
 * @brief Dynamic shape (runtime)
 */
struct DynamicShape {
    std::vector<size_t> dims;
    
    size_t rank() const { return dims.size(); }
    size_t numel() const {
        size_t result = 1;
        for (size_t d : dims) result *= d;
        return result;
    }
    size_t dim(size_t i) const { return dims[i]; }
};

// =============================================================================
// Lie Algebra Dimension Computation
// =============================================================================

/**
 * @brief Compute Lie algebra dimension at compile time
 */
template<StructureGroup G, size_t N>
struct lie_algebra_dim;

template<size_t N>
struct lie_algebra_dim<StructureGroup::SO, N> {
    static constexpr size_t value = N * (N - 1) / 2;
};

template<size_t N>
struct lie_algebra_dim<StructureGroup::Spin, N> {
    static constexpr size_t value = N * (N - 1) / 2;
};

template<size_t N>
struct lie_algebra_dim<StructureGroup::SU, N> {
    static constexpr size_t value = N * N - 1;
};

template<size_t N>
struct lie_algebra_dim<StructureGroup::U, N> {
    static constexpr size_t value = N * N;
};

template<size_t N>
struct lie_algebra_dim<StructureGroup::GL, N> {
    static constexpr size_t value = N * N;
};

template<StructureGroup G, size_t N>
constexpr size_t lie_algebra_dim_v = lie_algebra_dim<G, N>::value;

// =============================================================================
// Global State (for vNPU integration)
// =============================================================================

namespace detail {

inline vnpu::System*& vnpu_system_ref() {
    static vnpu::System* instance = nullptr;
    return instance;
}

inline void set_vnpu_system(vnpu::System* sys) {
    vnpu_system_ref() = sys;
}

inline vnpu::System* get_vnpu_system() {
    return vnpu_system_ref();
}

} // namespace detail

} // namespace gu

#endif // GU_CORE_CONFIG_HPP
