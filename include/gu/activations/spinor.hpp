/**
 * @file spinor.hpp
 * @brief SpinorActivation - Clifford Algebra-Respecting Spinor Non-Linearity
 * 
 * This activation is designed for high-dimensional spinor spaces (e.g., 128-dim
 * for GU/Cl(14)), respecting Clifford algebra structure and spin group properties.
 * 
 * Key Features:
 *   - Preserves spinor norm (inner product structure)
 *   - Respects chiral decomposition (left/right-handed spinors)
 *   - Maintains Clifford product structure
 *   - Learnable transformations within Spin(n) representation
 *   - Optional chirality-dependent processing
 * 
 * Mathematical Background:
 *   GU spinors are 128-dimensional (2^7 from Cl(14) Clifford algebra)
 *   The spinor space decomposes into chiral components: S = S_L + S_R
 *   Each chiral component is 64-dimensional
 */

#ifndef GU_ACTIVATIONS_SPINOR_HPP
#define GU_ACTIVATIONS_SPINOR_HPP

#include "../core/tensor.hpp"
#include "../core/math.hpp"
#include "../lie/generators.hpp"
#include <array>
#include <cmath>

namespace gu {
namespace activations {

// =============================================================================
// Spinor Activation Configuration
// =============================================================================

/**
 * @brief Configuration for SpinorActivation
 */
template<size_t Dim = 128, size_t NumGenerators = 16>
struct SpinorConfig {
    static constexpr size_t dim = Dim;
    static constexpr size_t chiral_dim = Dim / 2;
    static constexpr size_t num_generators = NumGenerators;
    
    ActivationType activation_type = ActivationType::NormPreserving;
    bool use_chiral_decomposition = true;
    bool use_learnable = true;
};

// =============================================================================
// Spinor Activation Layer
// =============================================================================

/**
 * @brief Spinor activation that respects Clifford algebra structure
 * 
 * @tparam T Scalar type
 * @tparam Config SpinorConfig type
 */
template<typename T, typename Config = SpinorConfig<128, 16>>
class SpinorActivation {
public:
    static constexpr size_t Dim = Config::dim;
    static constexpr size_t ChiralDim = Config::chiral_dim;
    static constexpr size_t NumGenerators = Config::num_generators;
    
    using VectorType = Vector<T, Dim>;
    using MatrixType = Matrix<T, Dim>;
    using RotationAngles = Vector<T, NumGenerators>;
    
    /**
     * @brief Default constructor - initializes parameters
     */
    SpinorActivation() {
        reset();
        build_generators();
    }
    
    /**
     * @brief Reset learnable parameters
     */
    void reset() {
        // Initialize rotation angles to small values
        for (size_t i = 0; i < NumGenerators; ++i) {
            rotation_angles_[i] = T(0.01) * (T(i % 2 == 0 ? 1 : -1));
        }
        chiral_mix_ = T(0.1);
        leak_factor_ = T(0.01);
    }
    
    /**
     * @brief Forward pass
     * @param spinor Input spinor vector
     * @return Activated spinor
     */
    VectorType forward(const VectorType& spinor) const {
        switch (config_.activation_type) {
            case ActivationType::NormPreserving:
                return norm_preserving(spinor);
            case ActivationType::ChiralGate:
                return chiral_gate(spinor);
            case ActivationType::CliffordMix:
                return clifford_mix(spinor);
            case ActivationType::SpinorReLU:
                return spinor_relu(spinor);
            default:
                return norm_preserving(spinor);
        }
    }
    
    /**
     * @brief Operator() for functor interface
     */
    VectorType operator()(const VectorType& spinor) const {
        return forward(spinor);
    }
    
    // =========================================================================
    // Parameter Access
    // =========================================================================
    
    RotationAngles& rotation_angles() { return rotation_angles_; }
    const RotationAngles& rotation_angles() const { return rotation_angles_; }
    
    T& chiral_mix() { return chiral_mix_; }
    T chiral_mix() const { return chiral_mix_; }
    
    T& leak_factor() { return leak_factor_; }
    T leak_factor() const { return leak_factor_; }
    
    Config& config() { return config_; }
    const Config& config() const { return config_; }
    
private:
    Config config_;
    RotationAngles rotation_angles_;
    T chiral_mix_;
    T leak_factor_;
    std::array<MatrixType, NumGenerators> generators_;
    
    // =========================================================================
    // Build Bivector Generators
    // =========================================================================
    
    void build_generators() {
        generators_ = lie::build_bivector_generators<T, Dim, NumGenerators>(
            config_.use_chiral_decomposition);
    }
    
    // =========================================================================
    // Build Spinor Rotation Matrix
    // =========================================================================
    
    MatrixType build_rotation() const {
        // Build rotation matrix from bivector generators
        // R = exp(sum_a theta_a * J_a)
        
        MatrixType A;
        for (size_t a = 0; a < NumGenerators; ++a) {
            for (size_t i = 0; i < Dim; ++i) {
                for (size_t j = 0; j < Dim; ++j) {
                    A.at(i, j) += rotation_angles_[a] * generators_[a].at(i, j);
                }
            }
        }
        
        // Matrix exponential
        MatrixType expA = math::matrix_exp(A);
        
        // Orthogonalize to ensure proper rotation
        return math::orthogonalize(expA);
    }
    
    // =========================================================================
    // Norm-Preserving Activation
    // =========================================================================
    
    VectorType norm_preserving(const VectorType& spinor) const {
        if (!config_.use_learnable) {
            return spinor.clone();
        }
        
        MatrixType R = build_rotation();
        return mv(R, spinor);
    }
    
    // =========================================================================
    // Chiral Gate Activation
    // =========================================================================
    
    VectorType chiral_gate(const VectorType& spinor) const {
        VectorType output = spinor.clone();
        
        // Extract chiral components
        T left_norm = T(0);
        T right_norm = T(0);
        
        for (size_t i = 0; i < ChiralDim; ++i) {
            left_norm += spinor[i] * spinor[i];
            right_norm += spinor[ChiralDim + i] * spinor[ChiralDim + i];
        }
        left_norm = std::sqrt(left_norm) + math::epsilon<T>;
        right_norm = std::sqrt(right_norm) + math::epsilon<T>;
        
        // Compute chirality measure
        T chirality = (left_norm - right_norm) / (left_norm + right_norm);
        
        // Gate function based on chirality
        T gate = math::sigmoid(chirality * T(5));
        
        // Apply different scaling to left and right
        for (size_t i = 0; i < ChiralDim; ++i) {
            output[i] *= (T(1) + gate * T(0.5));
            output[ChiralDim + i] *= (T(1) + (T(1) - gate) * T(0.5));
        }
        
        // Apply chiral mixing if enabled
        if (config_.use_learnable && config_.use_chiral_decomposition) {
            VectorType mixed = output.clone();
            for (size_t i = 0; i < ChiralDim; ++i) {
                mixed[i] = output[i] * (T(1) - chiral_mix_) + 
                           output[ChiralDim + i] * chiral_mix_;
                mixed[ChiralDim + i] = output[ChiralDim + i] * (T(1) - chiral_mix_) + 
                                       output[i] * chiral_mix_;
            }
            output = mixed;
        }
        
        return output;
    }
    
    // =========================================================================
    // Clifford Mix Activation
    // =========================================================================
    
    VectorType clifford_mix(const VectorType& spinor) const {
        VectorType output = spinor.clone();
        
        // Apply pairwise mixing (simulating Clifford multiplication structure)
        constexpr size_t BlockSize = 4;  // Cl(2) blocks
        
        for (size_t i = 0; i < Dim; i += BlockSize) {
            size_t block_end = std::min(i + BlockSize, Dim);
            if (block_end - i == BlockSize) {
                // Compute block norm
                T block_norm = T(0);
                for (size_t k = i; k < block_end; ++k) {
                    block_norm += output[k] * output[k];
                }
                block_norm = std::sqrt(block_norm) + math::epsilon<T>;
                
                // Soft quaternion-like rotation
                T angle = std::tanh(block_norm * T(0.1));
                T cos_a = std::cos(angle);
                T sin_a = std::sin(angle);
                
                // Simple 4D rotation in pairs
                T v0 = output[i];
                T v1 = output[i + 1];
                T v2 = output[i + 2];
                T v3 = output[i + 3];
                
                output[i]     = cos_a * v0 - sin_a * v1;
                output[i + 1] = sin_a * v0 + cos_a * v1;
                output[i + 2] = cos_a * v2 - sin_a * v3;
                output[i + 3] = sin_a * v2 + cos_a * v3;
            }
        }
        
        // Apply learned rotation
        if (config_.use_learnable) {
            MatrixType R = build_rotation();
            output = mv(R, output);
        }
        
        return output;
    }
    
    // =========================================================================
    // Spinor ReLU Activation
    // =========================================================================
    
    VectorType spinor_relu(const VectorType& spinor) const {
        VectorType output;
        
        // Compute spinor norm
        T norm = spinor.norm();
        
        if (norm > T(0)) {
            // Apply ReLU to norm, keep direction
            T activated_norm = std::max(norm, leak_factor_ * norm);
            T scale = activated_norm / norm;
            
            for (size_t i = 0; i < Dim; ++i) {
                output[i] = spinor[i] * scale;
            }
        } else {
            output = spinor.clone();
        }
        
        // Apply learned rotation
        if (config_.use_learnable) {
            MatrixType R = build_rotation();
            output = mv(R, output);
        }
        
        return output;
    }
};

// =============================================================================
// Type Aliases for Common Configurations
// =============================================================================

/** GU 128-dimensional spinor activation */
template<typename T = float>
using GUSpinorActivation = SpinorActivation<T, SpinorConfig<128, 16>>;

/** Smaller 64-dimensional spinor activation */
template<typename T = float>
using Spinor64Activation = SpinorActivation<T, SpinorConfig<64, 8>>;

/** 32-dimensional spinor activation */
template<typename T = float>
using Spinor32Activation = SpinorActivation<T, SpinorConfig<32, 4>>;

} // namespace activations
} // namespace gu

#endif // GU_ACTIVATIONS_SPINOR_HPP
