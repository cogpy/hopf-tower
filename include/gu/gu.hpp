/**
 * @file gu.hpp
 * @brief Geometric Unity (GU) - Header-Only C++ Library
 * 
 * A header-only C++ library for gauge-equivariant neural network layers,
 * implementing concepts from gauge theory, Lie algebra, and spinor geometry.
 * 
 * This library provides:
 *   - Generalized Gauge Transformer architecture
 *   - Spinor Activation (Clifford algebra-respecting)
 *   - Parallel Transport Activation (geometry-respecting fiber-base coupling)
 *   - Lie algebra utilities (generators, matrix exponential)
 *   - Integration with vNPU for heterogeneous compute (CPU, GPU, ASIC-NPU)
 * 
 * @author Manus AI
 * @date January 6, 2026
 * @version 1.0
 */

#ifndef GU_HPP
#define GU_HPP

// Configuration
#ifndef GU_NAMESPACE
#define GU_NAMESPACE gu
#endif

// Core headers
#include "core/config.hpp"
#include "core/tensor.hpp"
#include "core/math.hpp"

// Lie algebra utilities
#include "lie/algebra.hpp"
#include "lie/group.hpp"
#include "lie/generators.hpp"

// Activation functions
#include "activations/spinor.hpp"
#include "activations/parallel_transport.hpp"
#include "activations/curvature_gate.hpp"
#include "activations/gauge_equivariant.hpp"

// Layers
#include "layers/gauge_attention.hpp"
#include "layers/structure_group.hpp"
#include "layers/connection.hpp"

// Models
#include "models/generalized_gauge_transformer.hpp"
#include "models/observerse_tensor.hpp"

// vNPU integration
#include "vnpu/circuit_builder.hpp"
#include "vnpu/asic_npu_tensor.hpp"

namespace GU_NAMESPACE {

/**
 * @brief Library version information
 */
struct Version {
    static constexpr int major = 1;
    static constexpr int minor = 0;
    static constexpr int patch = 0;
    static constexpr const char* string = "1.0.0";
    static constexpr const char* codename = "Observerse";
};

/**
 * @brief Initialize the GU library
 * @param vnpu_system Pointer to the vNPU system (optional)
 * @return true if initialization succeeded
 */
inline bool init(vnpu::System* vnpu_system = nullptr) {
    // Store global vNPU reference if provided
    if (vnpu_system) {
        detail::set_vnpu_system(vnpu_system);
    }
    return true;
}

/**
 * @brief Shutdown the GU library
 */
inline void shutdown() {
    detail::set_vnpu_system(nullptr);
}

} // namespace GU_NAMESPACE

#endif // GU_HPP
