/**
 * @file generalized_gauge_transformer.hpp
 * @brief GeneralizedGaugeTransformer - Full Architecture for Gauge Field Transformations
 * 
 * This module implements a generalized gauge transformer architecture that
 * combines concepts from:
 *   - Gauge theory (structure groups, connections, curvature)
 *   - Transformer architectures (multi-head attention, layer normalization)
 *   - Geometric Unity (Observerse structure, tilted gauge groups)
 * 
 * The architecture treats gauge transformations as learnable operations that
 * respect the geometric structure of the underlying fiber bundle.
 * 
 * Key Components:
 *   1. Multi-Head Gauge Attention: Attention over gauge connections
 *   2. Structure Group Layer: Enforces Lie group constraints (SO, SU, Spin)
 *   3. Connection Module: Learns gauge connection coefficients
 *   4. Curvature Regularizer: Penalizes large field strength
 *   5. Parallel Transport: Moves vectors along fiber directions
 */

#ifndef GU_MODELS_GENERALIZED_GAUGE_TRANSFORMER_HPP
#define GU_MODELS_GENERALIZED_GAUGE_TRANSFORMER_HPP

#include "../core/tensor.hpp"
#include "../core/math.hpp"
#include "../core/config.hpp"
#include "../lie/generators.hpp"
#include "../activations/spinor.hpp"
#include "../activations/parallel_transport.hpp"
#include <array>
#include <cmath>
#include <optional>

namespace gu {
namespace models {

// =============================================================================
// Gauge Transformer Configuration
// =============================================================================

/**
 * @brief Configuration for GeneralizedGaugeTransformer
 */
template<
    size_t Dim,
    size_t BaseDim = 4,
    size_t NumHeads = 4,
    StructureGroup Group = StructureGroup::SO
>
struct GaugeTransformerConfig {
    static constexpr size_t dim = Dim;
    static constexpr size_t base_dim = BaseDim;
    static constexpr size_t num_heads = NumHeads;
    static constexpr size_t head_dim = Dim / NumHeads;
    static constexpr size_t hidden_dim = Dim * 2;
    static constexpr StructureGroup structure_group = Group;
    static constexpr size_t lie_dim = lie_algebra_dim_v<Group, Dim>;
    
    bool use_attention = true;
    bool use_connection = false;
    bool use_curvature_reg = false;
    bool use_residual = true;
    bool use_layernorm = true;
    float dropout_p = 0.0f;
    float curvature_weight = 0.01f;
};

// =============================================================================
// Generalized Gauge Transformer
// =============================================================================

/**
 * @brief Generalized Gauge Transformer layer
 * 
 * @tparam T Scalar type
 * @tparam Config GaugeTransformerConfig type
 */
template<typename T, typename Config>
class GeneralizedGaugeTransformer {
public:
    static constexpr size_t Dim = Config::dim;
    static constexpr size_t BaseDim = Config::base_dim;
    static constexpr size_t NumHeads = Config::num_heads;
    static constexpr size_t HeadDim = Config::head_dim;
    static constexpr size_t HiddenDim = Config::hidden_dim;
    static constexpr size_t LieDim = Config::lie_dim;
    static constexpr StructureGroup Group = Config::structure_group;
    
    using VectorType = Vector<T, Dim>;
    using BaseVectorType = Vector<T, BaseDim>;
    using MatrixType = Matrix<T, Dim>;
    using HiddenVectorType = Vector<T, HiddenDim>;
    using LieParamsType = Vector<T, LieDim>;
    using ConnectionFormType = StaticTensor<T, BaseDim, LieDim>;
    
    // Attention weight matrices
    using AttentionMatrix = Matrix<T, Dim>;
    
    // FFN weight matrices
    using FFNWeight1 = StaticTensor<T, HiddenDim, Dim>;
    using FFNWeight2 = StaticTensor<T, Dim, HiddenDim>;
    
    /**
     * @brief Default constructor - initializes parameters
     */
    GeneralizedGaugeTransformer() {
        build_generators();
        reset();
    }
    
    /**
     * @brief Reset learnable parameters
     */
    void reset() {
        // Initialize attention weights (Xavier initialization)
        T scale = std::sqrt(T(2) / T(Dim));
        initialize_matrix(W_q_, scale);
        initialize_matrix(W_k_, scale);
        initialize_matrix(W_v_, scale);
        initialize_matrix(W_o_, scale);
        
        // Initialize Lie parameters to small values
        for (size_t i = 0; i < LieDim; ++i) {
            lie_params_[i] = T(0.01) * (T(i % 2 == 0 ? 1 : -1));
        }
        
        // Initialize FFN weights
        T ffn_scale = std::sqrt(T(2) / T(Dim + HiddenDim));
        initialize_ffn(ffn_scale);
        
        // Initialize layer norm parameters
        for (size_t i = 0; i < Dim; ++i) {
            ln_gamma_fiber_[i] = T(1);
            ln_beta_fiber_[i] = T(0);
        }
        for (size_t i = 0; i < BaseDim; ++i) {
            ln_gamma_base_[i] = T(1);
            ln_beta_base_[i] = T(0);
        }
        
        // Initialize connection form if used
        if (config_.use_connection) {
            for (size_t i = 0; i < BaseDim; ++i) {
                for (size_t j = 0; j < LieDim; ++j) {
                    connection_form_.at(i, j) = T(0.01);
                }
            }
        }
    }
    
    /**
     * @brief Forward pass
     * @param fiber Input fiber vector
     * @param base Input base vector (optional)
     * @return Transformed fiber vector
     */
    VectorType forward(const VectorType& fiber, 
                       const std::optional<BaseVectorType>& base = std::nullopt) {
        VectorType x = fiber.clone();
        
        // Layer normalization (pre-norm)
        if (config_.use_layernorm) {
            x = layer_norm_fiber(x);
        }
        
        // Multi-head gauge attention
        VectorType attn_out;
        if (config_.use_attention) {
            attn_out = gauge_attention(x);
        } else {
            attn_out = x.clone();
        }
        
        // Apply gauge transformation
        VectorType gauge_out = apply_gauge_transformation(attn_out);
        
        // Residual connection
        if (config_.use_residual) {
            gauge_out = gauge_out + fiber;
        }
        
        // FFN block
        VectorType ffn_in = gauge_out;
        if (config_.use_layernorm) {
            ffn_in = layer_norm_fiber(ffn_in);
        }
        
        VectorType ffn_out = feed_forward(ffn_in);
        
        // Residual connection
        if (config_.use_residual) {
            ffn_out = ffn_out + gauge_out;
        }
        
        return ffn_out;
    }
    
    /**
     * @brief Operator() for functor interface
     */
    VectorType operator()(const VectorType& fiber,
                          const std::optional<BaseVectorType>& base = std::nullopt) {
        return forward(fiber, base);
    }
    
    /**
     * @brief Compute curvature regularization loss
     */
    T curvature_loss() const {
        if (!config_.use_curvature_reg) {
            return T(0);
        }
        
        // Compute field strength F = dA + [A, A]
        // Simplified: just penalize large connection coefficients
        T loss = T(0);
        for (size_t i = 0; i < BaseDim; ++i) {
            for (size_t j = 0; j < LieDim; ++j) {
                loss += connection_form_.at(i, j) * connection_form_.at(i, j);
            }
        }
        
        return config_.curvature_weight * loss;
    }
    
    // =========================================================================
    // Parameter Access
    // =========================================================================
    
    AttentionMatrix& W_q() { return W_q_; }
    const AttentionMatrix& W_q() const { return W_q_; }
    
    AttentionMatrix& W_k() { return W_k_; }
    const AttentionMatrix& W_k() const { return W_k_; }
    
    AttentionMatrix& W_v() { return W_v_; }
    const AttentionMatrix& W_v() const { return W_v_; }
    
    AttentionMatrix& W_o() { return W_o_; }
    const AttentionMatrix& W_o() const { return W_o_; }
    
    LieParamsType& lie_params() { return lie_params_; }
    const LieParamsType& lie_params() const { return lie_params_; }
    
    ConnectionFormType& connection_form() { return connection_form_; }
    const ConnectionFormType& connection_form() const { return connection_form_; }
    
    Config& config() { return config_; }
    const Config& config() const { return config_; }
    
private:
    Config config_;
    
    // Attention weights
    AttentionMatrix W_q_, W_k_, W_v_, W_o_;
    
    // Lie algebra parameters
    LieParamsType lie_params_;
    lie::GeneratorSet<T, Dim, LieDim> generators_;
    
    // Connection form (if used)
    ConnectionFormType connection_form_;
    
    // FFN weights
    FFNWeight1 ffn_w1_;
    FFNWeight2 ffn_w2_;
    HiddenVectorType ffn_b1_;
    VectorType ffn_b2_;
    
    // Layer norm parameters
    VectorType ln_gamma_fiber_, ln_beta_fiber_;
    BaseVectorType ln_gamma_base_, ln_beta_base_;
    
    // =========================================================================
    // Build Lie Algebra Generators
    // =========================================================================
    
    void build_generators() {
        generators_ = lie::build_generators<Group, T, Dim>();
    }
    
    // =========================================================================
    // Initialize Matrices
    // =========================================================================
    
    void initialize_matrix(AttentionMatrix& M, T scale) {
        for (size_t i = 0; i < Dim; ++i) {
            for (size_t j = 0; j < Dim; ++j) {
                // Simple random initialization (would use proper RNG in production)
                M.at(i, j) = scale * (T((i * 7 + j * 13) % 100) / T(100) - T(0.5));
            }
        }
    }
    
    void initialize_ffn(T scale) {
        for (size_t i = 0; i < HiddenDim; ++i) {
            for (size_t j = 0; j < Dim; ++j) {
                ffn_w1_.at(i, j) = scale * (T((i * 11 + j * 17) % 100) / T(100) - T(0.5));
            }
            ffn_b1_[i] = T(0);
        }
        for (size_t i = 0; i < Dim; ++i) {
            for (size_t j = 0; j < HiddenDim; ++j) {
                ffn_w2_.at(i, j) = scale * (T((i * 19 + j * 23) % 100) / T(100) - T(0.5));
            }
            ffn_b2_[i] = T(0);
        }
    }
    
    // =========================================================================
    // Layer Normalization
    // =========================================================================
    
    VectorType layer_norm_fiber(const VectorType& x) const {
        return math::layer_norm(x, ln_gamma_fiber_, ln_beta_fiber_);
    }
    
    // =========================================================================
    // Multi-Head Gauge Attention
    // =========================================================================
    
    VectorType gauge_attention(const VectorType& x) const {
        // Project to Q, K, V
        VectorType Q = mv(W_q_, x);
        VectorType K = mv(W_k_, x);
        VectorType V = mv(W_v_, x);
        
        // Compute attention scores (simplified single-head for demo)
        // In full implementation, would split into heads
        T scale = T(1) / std::sqrt(T(HeadDim));
        
        // Self-attention: score = Q^T K / sqrt(d)
        T score = dot(Q, K) * scale;
        T attn_weight = math::sigmoid(score);  // Simplified softmax
        
        // Apply attention
        VectorType attn_out = V * attn_weight;
        
        // Output projection
        return mv(W_o_, attn_out);
    }
    
    // =========================================================================
    // Apply Gauge Transformation
    // =========================================================================
    
    VectorType apply_gauge_transformation(const VectorType& x) const {
        // Build gauge element from Lie algebra parameters
        MatrixType g = build_gauge_element();
        
        // Apply gauge transformation: x' = g * x
        return mv(g, x);
    }
    
    // =========================================================================
    // Build Gauge Element from Lie Algebra
    // =========================================================================
    
    MatrixType build_gauge_element() const {
        // Construct Lie algebra element: A = sum_a theta^a T_a
        MatrixType A;
        for (size_t a = 0; a < LieDim; ++a) {
            for (size_t i = 0; i < Dim; ++i) {
                for (size_t j = 0; j < Dim; ++j) {
                    A.at(i, j) += lie_params_[a] * generators_[a].at(i, j);
                }
            }
        }
        
        // Compute matrix exponential: g = exp(A)
        return math::matrix_exp(A);
    }
    
    // =========================================================================
    // Feed-Forward Network
    // =========================================================================
    
    VectorType feed_forward(const VectorType& x) const {
        // First linear layer
        HiddenVectorType h;
        for (size_t i = 0; i < HiddenDim; ++i) {
            T sum = ffn_b1_[i];
            for (size_t j = 0; j < Dim; ++j) {
                sum += ffn_w1_.at(i, j) * x[j];
            }
            // GELU activation
            h[i] = math::gelu(sum);
        }
        
        // Second linear layer
        VectorType out;
        for (size_t i = 0; i < Dim; ++i) {
            T sum = ffn_b2_[i];
            for (size_t j = 0; j < HiddenDim; ++j) {
                sum += ffn_w2_.at(i, j) * h[j];
            }
            out[i] = sum;
        }
        
        return out;
    }
};

// =============================================================================
// Type Aliases for Common Configurations
// =============================================================================

/** GU 128-dim SO gauge transformer */
template<typename T = float>
using GUGaugeTransformer = GeneralizedGaugeTransformer<T, 
    GaugeTransformerConfig<128, 4, 4, StructureGroup::SO>>;

/** 64-dim SU gauge transformer */
template<typename T = float>
using SUGaugeTransformer64 = GeneralizedGaugeTransformer<T,
    GaugeTransformerConfig<64, 4, 4, StructureGroup::SU>>;

/** 32-dim Spin gauge transformer */
template<typename T = float>
using SpinGaugeTransformer32 = GeneralizedGaugeTransformer<T,
    GaugeTransformerConfig<32, 4, 2, StructureGroup::Spin>>;

// =============================================================================
// Combined Gauge Transformer with Spinor and Parallel Transport
// =============================================================================

/**
 * @brief Full Gauge Transformer combining all activation types
 */
template<typename T, typename GaugeConfig, typename SpinorConfig, typename PTConfig>
class FullGaugeTransformer {
public:
    using GaugeLayer = GeneralizedGaugeTransformer<T, GaugeConfig>;
    using SpinorAct = activations::SpinorActivation<T, SpinorConfig>;
    using PTAct = activations::ParallelTransportActivation<T, PTConfig>;
    
    static constexpr size_t Dim = GaugeConfig::dim;
    static constexpr size_t BaseDim = GaugeConfig::base_dim;
    
    using VectorType = Vector<T, Dim>;
    using BaseVectorType = Vector<T, BaseDim>;
    using InputType = activations::ObserverseTensor<T, BaseDim, Dim>;
    using OutputType = activations::ObserverseTensor<T, BaseDim, Dim>;
    
    FullGaugeTransformer() = default;
    
    /**
     * @brief Forward pass through full transformer
     */
    OutputType forward(const InputType& input) {
        // Apply parallel transport activation
        auto pt_out = pt_activation_(input);
        
        // Apply gauge transformer
        auto gauge_out = gauge_layer_.forward(pt_out.fiber);
        
        // Apply spinor activation
        auto spinor_out = spinor_activation_(gauge_out);
        
        return OutputType(pt_out.base, spinor_out);
    }
    
    OutputType operator()(const InputType& input) {
        return forward(input);
    }
    
    // Component access
    GaugeLayer& gauge_layer() { return gauge_layer_; }
    SpinorAct& spinor_activation() { return spinor_activation_; }
    PTAct& pt_activation() { return pt_activation_; }
    
private:
    GaugeLayer gauge_layer_;
    SpinorAct spinor_activation_;
    PTAct pt_activation_;
};

} // namespace models
} // namespace gu

#endif // GU_MODELS_GENERALIZED_GAUGE_TRANSFORMER_HPP
