/**
 * @file hopf.hpp
 * @brief Main header for the Hopf Fibration Daemon Hierarchy Module
 * 
 * This module provides a complete implementation of a 4-level daemon hierarchy
 * based on the Hopf fibration, integrated with a Riemannian World Grid.
 * 
 * The hierarchy consists of:
 *   - Spinor Directors [Spin(n)] - cognitive flow direction
 *   - Unitary Administrators [U(n)] - phase coherence management
 *   - Orthogonal Supervisors [SO(n)] - rotational invariance
 *   - Linear Workers [GL(n)] - tensor computation
 * 
 * The system is unified through:
 *   - Operad μKernel Field for daemon composition
 *   - Ricci Flow Orbifold for metric evolution
 *   - Gauge Invariant Manifold for observable consistency
 *   - Curvature, Swervature, and Shiab operators for geometric awareness
 */

#ifndef GU_HOPF_HPP
#define GU_HOPF_HPP

// Core components
#include "daemon.hpp"
#include "fibration.hpp"
#include "execution_context.hpp"

// Geometric structures
#include "operad.hpp"
#include "ricci_flow.hpp"
#include "world_grid.hpp"

// Complete hierarchy
#include "daemon_hierarchy.hpp"
#include "hopf_tower.hpp"

namespace gu {
namespace hopf {

/**
 * @brief Version information
 */
constexpr const char* HOPF_VERSION = "1.0.0";
constexpr const char* HOPF_BUILD_DATE = __DATE__;

/**
 * @brief Create a default daemon hierarchy with standard configuration
 */
template<typename T = float, size_t Dim = 64>
std::unique_ptr<DaemonHierarchy<T, Dim>> create_default_hierarchy() {
    return std::make_unique<DaemonHierarchy<T, Dim>>();
}

/**
 * @brief Create a full Hopf Tower with all 5 levels
 */
template<typename T = float, size_t Dim = 64>
std::unique_ptr<HopfTower<T, Dim>> create_hopf_tower() {
    return std::make_unique<HopfTower<T, Dim>>();
}

/**
 * @brief ASIC-NPU Tensor specification for integration with vNPU
 */
struct AsicNpuTensorSpec {
    std::string id;
    std::string name;
    std::string dtype;
    std::vector<std::vector<int>> shape;
    std::string device;
    std::vector<size_t> memory_bytes;
    
    /**
     * @brief Create from JSON-like specification
     */
    static AsicNpuTensorSpec from_spec(
        const std::string& id,
        const std::string& name,
        const std::string& dtype,
        const std::vector<std::vector<int>>& shape,
        const std::string& device,
        const std::vector<size_t>& memory_bytes) {
        
        return AsicNpuTensorSpec{id, name, dtype, shape, device, memory_bytes};
    }
};

} // namespace hopf
} // namespace gu

#endif // GU_HOPF_HPP
