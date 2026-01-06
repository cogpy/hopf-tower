/**
 * @file parallel_transport.hpp
 * @brief ParallelTransportActivation - Geometry-Respecting Fiber-Base Coupling
 * 
 * This activation respects the parallel transport geometry of the Observerse,
 * coupling base and fiber components according to connection coefficients.
 * 
 * Key Features:
 *   - Implements parallel transport along base space directions
 *   - Couples fiber transformations to base space geometry
 *   - Learnable connection coefficients (Christoffel-like symbols)
 *   - Preserves geometric structure of the two-space
 *   - Supports holonomy-aware non-linear transformations
 * 
 * Mathematical Formulation:
 *   Given ObserverseTensor (base, fiber) and connection Gamma:
 *   1. Compute transport direction from base: v = base / ||base||
 *   2. Compute infinitesimal transport: delta = Gamma^i_jk * v^j * fiber^k
 *   3. Apply non-linear activation: fiber' = activation(fiber + delta)
 *   4. Optionally update base based on fiber feedback
 */

#ifndef GU_ACTIVATIONS_PARALLEL_TRANSPORT_HPP
#define GU_ACTIVATIONS_PARALLEL_TRANSPORT_HPP

#include "../core/tensor.hpp"
#include "../core/math.hpp"
#include <array>
#include <cmath>

namespace gu {
namespace activations {

// =============================================================================
// Parallel Transport Configuration
// =============================================================================

/**
 * @brief Configuration for ParallelTransportActivation
 */
template<size_t FiberDim, size_t BaseDim = 4>
struct ParallelTransportConfig {
    static constexpr size_t fiber_dim = FiberDim;
    static constexpr size_t base_dim = BaseDim;
    
    ActivationType activation_type = ActivationType::Tanh;
    float transport_strength = 1.0f;
    bool bidirectional = false;  // Also update base from fiber
    bool use_holonomy = false;   // Track holonomy effects
};

// =============================================================================
// Observerse Tensor (Base + Fiber)
// =============================================================================

/**
 * @brief Two-space tensor combining base and fiber components
 */
template<typename T, size_t BaseDim, size_t FiberDim>
struct ObserverseTensor {
    Vector<T, BaseDim> base;
    Vector<T, FiberDim> fiber;
    
    ObserverseTensor() = default;
    
    ObserverseTensor(const Vector<T, BaseDim>& b, const Vector<T, FiberDim>& f)
        : base(b), fiber(f) {}
    
    ObserverseTensor clone() const {
        return ObserverseTensor(base.clone(), fiber.clone());
    }
};

// =============================================================================
// Parallel Transport Activation Layer
// =============================================================================

/**
 * @brief Parallel transport activation that respects fiber bundle geometry
 * 
 * @tparam T Scalar type
 * @tparam Config ParallelTransportConfig type
 */
template<typename T, typename Config = ParallelTransportConfig<128, 4>>
class ParallelTransportActivation {
public:
    static constexpr size_t FiberDim = Config::fiber_dim;
    static constexpr size_t BaseDim = Config::base_dim;
    
    using FiberVector = Vector<T, FiberDim>;
    using BaseVector = Vector<T, BaseDim>;
    using InputType = ObserverseTensor<T, BaseDim, FiberDim>;
    using OutputType = ObserverseTensor<T, BaseDim, FiberDim>;
    
    // Connection coefficients: Gamma^i_jk
    // For each base direction j, a FiberDim x FiberDim matrix
    using ConnectionMatrix = Matrix<T, FiberDim>;
    using ConnectionTensor = std::array<ConnectionMatrix, BaseDim>;
    
    // Reverse connection for bidirectional transport
    using ReverseConnectionMatrix = Matrix<T, BaseDim>;
    using ReverseConnectionTensor = std::array<ReverseConnectionMatrix, FiberDim>;
    
    /**
     * @brief Default constructor - initializes parameters
     */
    ParallelTransportActivation() {
        reset();
    }
    
    /**
     * @brief Reset learnable parameters
     */
    void reset() {
        // Initialize connection coefficients to small values
        for (size_t j = 0; j < BaseDim; ++j) {
            for (size_t i = 0; i < FiberDim; ++i) {
                for (size_t k = 0; k < FiberDim; ++k) {
                    // Small antisymmetric initialization
                    if (i < k) {
                        connection_[j].at(i, k) = T(0.01);
                        connection_[j].at(k, i) = T(-0.01);
                    }
                }
            }
        }
        
        // Initialize reverse connection if bidirectional
        if (config_.bidirectional) {
            for (size_t j = 0; j < FiberDim; ++j) {
                for (size_t i = 0; i < BaseDim; ++i) {
                    for (size_t k = 0; k < BaseDim; ++k) {
                        if (i < k) {
                            reverse_connection_[j].at(i, k) = T(0.01);
                            reverse_connection_[j].at(k, i) = T(-0.01);
                        }
                    }
                }
            }
        }
        
        // Initialize activation scale
        for (size_t i = 0; i < FiberDim; ++i) {
            act_scale_[i] = T(1);
        }
        
        // Initialize holonomy matrix to identity
        if (config_.use_holonomy) {
            holonomy_matrix_ = eye<T, FiberDim>();
        }
    }
    
    /**
     * @brief Forward pass
     * @param input ObserverseTensor with base and fiber components
     * @return Activated ObserverseTensor
     */
    OutputType forward(const InputType& input) {
        OutputType output;
        
        // Compute parallel transport correction
        FiberVector delta = parallel_transport(input.fiber, input.base);
        
        // Add transport to fiber
        FiberVector transported = input.fiber + delta;
        
        // Apply activation with learned scale
        FiberVector activated = apply_activation(transported);
        for (size_t i = 0; i < FiberDim; ++i) {
            activated[i] *= act_scale_[i];
        }
        output.fiber = activated;
        
        // Bidirectional: update base from fiber
        if (config_.bidirectional) {
            BaseVector base_delta = reverse_transport(input.fiber, input.base);
            output.base = input.base + base_delta;
        } else {
            output.base = input.base.clone();
        }
        
        // Update holonomy tracking
        if (config_.use_holonomy) {
            update_holonomy(input.base);
        }
        
        return output;
    }
    
    /**
     * @brief Operator() for functor interface
     */
    OutputType operator()(const InputType& input) {
        return forward(input);
    }
    
    // =========================================================================
    // Parameter Access
    // =========================================================================
    
    ConnectionTensor& connection() { return connection_; }
    const ConnectionTensor& connection() const { return connection_; }
    
    ReverseConnectionTensor& reverse_connection() { return reverse_connection_; }
    const ReverseConnectionTensor& reverse_connection() const { return reverse_connection_; }
    
    FiberVector& act_scale() { return act_scale_; }
    const FiberVector& act_scale() const { return act_scale_; }
    
    ConnectionMatrix& holonomy_matrix() { return holonomy_matrix_; }
    const ConnectionMatrix& holonomy_matrix() const { return holonomy_matrix_; }
    
    Config& config() { return config_; }
    const Config& config() const { return config_; }
    
private:
    Config config_;
    ConnectionTensor connection_;
    ReverseConnectionTensor reverse_connection_;
    FiberVector act_scale_;
    ConnectionMatrix holonomy_matrix_;
    
    // =========================================================================
    // Compute Parallel Transport
    // =========================================================================
    
    FiberVector parallel_transport(const FiberVector& fiber, const BaseVector& base) const {
        // Normalize base to get direction
        T base_norm = base.norm() + math::epsilon<T>;
        BaseVector direction;
        for (size_t i = 0; i < BaseDim; ++i) {
            direction[i] = base[i] / base_norm;
        }
        
        // Compute transport correction: delta^i = Gamma^i_jk * v^j * fiber^k
        FiberVector delta;
        
        for (size_t j = 0; j < BaseDim; ++j) {
            T v_j = direction[j];
            // Gamma[j] is a FiberDim x FiberDim matrix
            // delta += v_j * Gamma_j * fiber
            FiberVector Gamma_fiber = mv(connection_[j], fiber);
            for (size_t i = 0; i < FiberDim; ++i) {
                delta[i] += v_j * Gamma_fiber[i];
            }
        }
        
        return delta * config_.transport_strength;
    }
    
    // =========================================================================
    // Compute Reverse Transport (Base from Fiber)
    // =========================================================================
    
    BaseVector reverse_transport(const FiberVector& fiber, const BaseVector& base) const {
        if (!config_.bidirectional) {
            return BaseVector();
        }
        
        T fiber_norm = fiber.norm() + math::epsilon<T>;
        FiberVector direction;
        for (size_t i = 0; i < FiberDim; ++i) {
            direction[i] = fiber[i] / fiber_norm;
        }
        
        BaseVector delta;
        
        for (size_t j = 0; j < FiberDim; ++j) {
            T v_j = direction[j];
            BaseVector Gamma_base = mv(reverse_connection_[j], base);
            for (size_t i = 0; i < BaseDim; ++i) {
                delta[i] += v_j * Gamma_base[i];
            }
        }
        
        return delta * config_.transport_strength;
    }
    
    // =========================================================================
    // Apply Activation Function
    // =========================================================================
    
    FiberVector apply_activation(const FiberVector& x) const {
        FiberVector result;
        
        for (size_t i = 0; i < FiberDim; ++i) {
            switch (config_.activation_type) {
                case ActivationType::Tanh:
                    result[i] = std::tanh(x[i]);
                    break;
                case ActivationType::ReLU:
                    result[i] = std::max(T(0), x[i]);
                    break;
                case ActivationType::ELU:
                    result[i] = x[i] >= T(0) ? x[i] : (std::exp(x[i]) - T(1));
                    break;
                case ActivationType::GELU:
                    result[i] = math::gelu(x[i]);
                    break;
                case ActivationType::Swish:
                    result[i] = math::swish(x[i]);
                    break;
                case ActivationType::Softplus:
                    result[i] = math::softplus(x[i]);
                    break;
                default:
                    result[i] = x[i];
                    break;
            }
        }
        
        return result;
    }
    
    // =========================================================================
    // Update Holonomy
    // =========================================================================
    
    void update_holonomy(const BaseVector& base) {
        if (!config_.use_holonomy) {
            return;
        }
        
        // Approximate holonomy update: H' = exp(Gamma_j * v^j) * H
        T base_norm = base.norm() + math::epsilon<T>;
        BaseVector direction;
        for (size_t i = 0; i < BaseDim; ++i) {
            direction[i] = base[i] / base_norm;
        }
        
        // Build infinitesimal generator
        ConnectionMatrix A;
        for (size_t j = 0; j < BaseDim; ++j) {
            for (size_t i = 0; i < FiberDim; ++i) {
                for (size_t k = 0; k < FiberDim; ++k) {
                    A.at(i, k) += direction[j] * connection_[j].at(i, k);
                }
            }
        }
        
        // Simple approximation: H' = (I + epsilon * A) * H
        constexpr T epsilon = T(0.01);
        ConnectionMatrix I = eye<T, FiberDim>();
        ConnectionMatrix update;
        for (size_t i = 0; i < FiberDim; ++i) {
            for (size_t k = 0; k < FiberDim; ++k) {
                update.at(i, k) = I.at(i, k) + epsilon * A.at(i, k);
            }
        }
        
        holonomy_matrix_ = mm(update, holonomy_matrix_);
    }
};

// =============================================================================
// Type Aliases for Common Configurations
// =============================================================================

/** GU 128-fiber, 4-base parallel transport */
template<typename T = float>
using GUParallelTransport = ParallelTransportActivation<T, ParallelTransportConfig<128, 4>>;

/** 64-fiber parallel transport */
template<typename T = float>
using ParallelTransport64 = ParallelTransportActivation<T, ParallelTransportConfig<64, 4>>;

/** 32-fiber parallel transport */
template<typename T = float>
using ParallelTransport32 = ParallelTransportActivation<T, ParallelTransportConfig<32, 4>>;

} // namespace activations
} // namespace gu

#endif // GU_ACTIVATIONS_PARALLEL_TRANSPORT_HPP
