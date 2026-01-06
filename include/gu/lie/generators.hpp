/**
 * @file generators.hpp
 * @brief Lie Algebra Generators for Various Structure Groups
 * 
 * Provides compile-time and runtime generation of Lie algebra basis elements
 * for SO(n), SU(n), Spin(n), U(n), and GL(n) groups.
 */

#ifndef GU_LIE_GENERATORS_HPP
#define GU_LIE_GENERATORS_HPP

#include "../core/tensor.hpp"
#include "../core/config.hpp"
#include <array>
#include <vector>
#include <cmath>

namespace gu {
namespace lie {

// =============================================================================
// Generator Storage
// =============================================================================

/**
 * @brief Storage for Lie algebra generators
 */
template<typename T, size_t N, size_t LieDim>
struct GeneratorSet {
    std::array<Matrix<T, N>, LieDim> generators;
    
    const Matrix<T, N>& operator[](size_t i) const {
        return generators[i];
    }
    
    Matrix<T, N>& operator[](size_t i) {
        return generators[i];
    }
    
    static constexpr size_t dim() { return LieDim; }
    static constexpr size_t matrix_dim() { return N; }
};

// =============================================================================
// SO(n) Generators - Antisymmetric Matrices
// =============================================================================

/**
 * @brief Build SO(n) Lie algebra generators
 * 
 * The generators are antisymmetric matrices J_ij with:
 *   (J_ij)_kl = delta_ik * delta_jl - delta_il * delta_jk
 */
template<typename T, size_t N>
inline GeneratorSet<T, N, lie_algebra_dim_v<StructureGroup::SO, N>> 
build_so_generators() {
    constexpr size_t LieDim = lie_algebra_dim_v<StructureGroup::SO, N>;
    GeneratorSet<T, N, LieDim> result;
    
    size_t idx = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            Matrix<T, N> J;
            J.at(i, j) = T(1);
            J.at(j, i) = T(-1);
            result[idx++] = J;
        }
    }
    
    return result;
}

// =============================================================================
// SU(n) Generators - Traceless Hermitian Matrices (Gell-Mann like)
// =============================================================================

/**
 * @brief Build SU(n) Lie algebra generators
 * 
 * For SU(n), we have n^2 - 1 generators:
 *   - (n^2 - n)/2 symmetric off-diagonal
 *   - (n^2 - n)/2 antisymmetric off-diagonal
 *   - n - 1 diagonal traceless
 */
template<typename T, size_t N>
inline GeneratorSet<T, N, lie_algebra_dim_v<StructureGroup::SU, N>>
build_su_generators() {
    constexpr size_t LieDim = lie_algebra_dim_v<StructureGroup::SU, N>;
    GeneratorSet<T, N, LieDim> result;
    
    size_t idx = 0;
    
    // Off-diagonal symmetric
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            Matrix<T, N> T_sym;
            T_sym.at(i, j) = T(1);
            T_sym.at(j, i) = T(1);
            result[idx++] = T_sym;
        }
    }
    
    // Off-diagonal antisymmetric
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = i + 1; j < N; ++j) {
            Matrix<T, N> T_asym;
            T_asym.at(i, j) = T(-1);
            T_asym.at(j, i) = T(1);
            result[idx++] = T_asym;
        }
    }
    
    // Diagonal traceless
    for (size_t i = 0; i < N - 1; ++i) {
        Matrix<T, N> T_diag;
        T norm = std::sqrt(T(2) / T((i + 1) * (i + 2)));
        for (size_t j = 0; j <= i; ++j) {
            T_diag.at(j, j) = norm;
        }
        T_diag.at(i + 1, i + 1) = -T(i + 1) * norm;
        result[idx++] = T_diag;
    }
    
    return result;
}

// =============================================================================
// Spin(n) Generators - Same as SO(n) in spinor representation
// =============================================================================

/**
 * @brief Build Spin(n) Lie algebra generators
 * 
 * For the spinor representation, we use the same generators as SO(n)
 * but they act on spinor space (dimension 2^(n/2) for even n).
 */
template<typename T, size_t N>
inline GeneratorSet<T, N, lie_algebra_dim_v<StructureGroup::Spin, N>>
build_spin_generators() {
    // For simplicity, use the same structure as SO(n)
    // In a full implementation, these would be gamma matrix products
    return build_so_generators<T, N>();
}

// =============================================================================
// GL(n) Generators - All n x n matrices
// =============================================================================

/**
 * @brief Build GL(n) Lie algebra generators
 * 
 * Standard basis e_ij matrices
 */
template<typename T, size_t N>
inline GeneratorSet<T, N, lie_algebra_dim_v<StructureGroup::GL, N>>
build_gl_generators() {
    constexpr size_t LieDim = lie_algebra_dim_v<StructureGroup::GL, N>;
    GeneratorSet<T, N, LieDim> result;
    
    size_t idx = 0;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            Matrix<T, N> E;
            E.at(i, j) = T(1);
            result[idx++] = E;
        }
    }
    
    return result;
}

// =============================================================================
// U(n) Generators - Hermitian matrices
// =============================================================================

/**
 * @brief Build U(n) Lie algebra generators
 * 
 * All Hermitian n x n matrices (n^2 generators)
 */
template<typename T, size_t N>
inline GeneratorSet<T, N, lie_algebra_dim_v<StructureGroup::U, N>>
build_u_generators() {
    // Same as GL(n) for real case
    return build_gl_generators<T, N>();
}

// =============================================================================
// Generator Factory
// =============================================================================

/**
 * @brief Build generators for specified structure group
 */
template<StructureGroup G, typename T, size_t N>
inline auto build_generators() {
    if constexpr (G == StructureGroup::SO) {
        return build_so_generators<T, N>();
    } else if constexpr (G == StructureGroup::SU) {
        return build_su_generators<T, N>();
    } else if constexpr (G == StructureGroup::Spin) {
        return build_spin_generators<T, N>();
    } else if constexpr (G == StructureGroup::GL) {
        return build_gl_generators<T, N>();
    } else if constexpr (G == StructureGroup::U) {
        return build_u_generators<T, N>();
    } else {
        return build_gl_generators<T, N>();
    }
}

// =============================================================================
// Bivector Generators for Spinor Rotations
// =============================================================================

/**
 * @brief Build bivector generators for spinor space rotations
 * 
 * These are block-diagonal transformations that respect spinor structure.
 * Used in SpinorActivation for Spin(14) representation.
 */
template<typename T, size_t SpinorDim, size_t NumGenerators>
inline std::array<Matrix<T, SpinorDim>, NumGenerators>
build_bivector_generators(bool use_chiral = true) {
    std::array<Matrix<T, SpinorDim>, NumGenerators> generators;
    
    size_t chiral_dim = SpinorDim / 2;
    
    for (size_t g = 0; g < NumGenerators; ++g) {
        Matrix<T, SpinorDim> J;
        
        if (use_chiral && g < NumGenerators / 2) {
            // Left-chiral generators (first half of dimensions)
            size_t i = (g * 2) % chiral_dim;
            size_t j = (i + 1) % chiral_dim;
            J.at(i, j) = T(1);
            J.at(j, i) = T(-1);
        } else if (use_chiral) {
            // Right-chiral generators (second half of dimensions)
            size_t idx = g - NumGenerators / 2;
            size_t i = chiral_dim + (idx * 2) % chiral_dim;
            size_t j = chiral_dim + ((idx * 2 + 1) % chiral_dim);
            J.at(i, j) = T(1);
            J.at(j, i) = T(-1);
        } else {
            // Non-chiral: rotation in 2D subspace
            size_t i = (g * 2) % SpinorDim;
            size_t j = (i + 1) % SpinorDim;
            J.at(i, j) = T(1);
            J.at(j, i) = T(-1);
        }
        
        generators[g] = J;
    }
    
    return generators;
}

} // namespace lie
} // namespace gu

#endif // GU_LIE_GENERATORS_HPP
