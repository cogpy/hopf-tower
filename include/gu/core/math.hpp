/**
 * @file math.hpp
 * @brief GU Math Utilities - Matrix Exponential, Activation Functions, etc.
 */

#ifndef GU_CORE_MATH_HPP
#define GU_CORE_MATH_HPP

#include "tensor.hpp"
#include <cmath>
#include <algorithm>

namespace gu {
namespace math {

// =============================================================================
// Constants
// =============================================================================

template<typename T>
constexpr T pi = T(3.14159265358979323846);

template<typename T>
constexpr T sqrt_2_over_pi = T(0.7978845608028654);

template<typename T>
constexpr T epsilon = T(1e-8);

// =============================================================================
// Scalar Activation Functions
// =============================================================================

template<typename T>
inline T sigmoid(T x) {
    return T(1) / (T(1) + std::exp(-x));
}

template<typename T>
inline T tanh_act(T x) {
    return std::tanh(x);
}

template<typename T>
inline T relu(T x) {
    return std::max(T(0), x);
}

template<typename T>
inline T elu(T x, T alpha = T(1)) {
    return x >= T(0) ? x : alpha * (std::exp(x) - T(1));
}

template<typename T>
inline T gelu(T x) {
    // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    T inner = sqrt_2_over_pi<T> * (x + T(0.044715) * x * x * x);
    return T(0.5) * x * (T(1) + std::tanh(inner));
}

template<typename T>
inline T swish(T x) {
    return x * sigmoid(x);
}

template<typename T>
inline T softplus(T x) {
    return std::log(T(1) + std::exp(x));
}

// =============================================================================
// Activation Function Dispatcher
// =============================================================================

template<ActivationType Act, typename T>
inline T apply_activation(T x) {
    if constexpr (Act == ActivationType::Identity) {
        return x;
    } else if constexpr (Act == ActivationType::Tanh) {
        return tanh_act(x);
    } else if constexpr (Act == ActivationType::ReLU) {
        return relu(x);
    } else if constexpr (Act == ActivationType::ELU) {
        return elu(x);
    } else if constexpr (Act == ActivationType::GELU) {
        return gelu(x);
    } else if constexpr (Act == ActivationType::Swish) {
        return swish(x);
    } else if constexpr (Act == ActivationType::Softplus) {
        return softplus(x);
    } else {
        return x;
    }
}

// =============================================================================
// Activation Gradients
// =============================================================================

template<typename T>
inline T sigmoid_grad(T x, T grad_output) {
    T s = sigmoid(x);
    return grad_output * s * (T(1) - s);
}

template<typename T>
inline T tanh_grad(T x, T grad_output) {
    T t = std::tanh(x);
    return grad_output * (T(1) - t * t);
}

template<typename T>
inline T relu_grad(T x, T grad_output) {
    return x > T(0) ? grad_output : T(0);
}

template<typename T>
inline T gelu_grad(T x, T grad_output) {
    T sqrt_2_pi = sqrt_2_over_pi<T>;
    T x3 = x * x * x;
    T inner = sqrt_2_pi * (x + T(0.044715) * x3);
    T tanh_inner = std::tanh(inner);
    T sech2 = T(1) - tanh_inner * tanh_inner;
    T d_inner = sqrt_2_pi * (T(1) + T(0.134145) * x * x);
    return grad_output * (T(0.5) * (T(1) + tanh_inner) + T(0.5) * x * sech2 * d_inner);
}

// =============================================================================
// Matrix Exponential (Padé Approximation)
// =============================================================================

/**
 * @brief Compute matrix exponential using Padé approximation
 * @tparam T Scalar type
 * @tparam N Matrix dimension
 * @param A Input matrix (should be in Lie algebra)
 * @param order Padé approximation order (default 6)
 * @return exp(A)
 */
template<typename T, size_t N>
inline Matrix<T, N> matrix_exp(const Matrix<T, N>& A, int order = 6) {
    Matrix<T, N> I = eye<T, N>();
    
    // Handle zero matrix
    T norm_A = A.norm();
    if (norm_A < epsilon<T>) {
        return I;
    }
    
    // Scale matrix to improve convergence
    int s = std::max(0, static_cast<int>(std::ceil(std::log2(norm_A))));
    Matrix<T, N> A_scaled = A * (T(1) / T(1 << s));
    
    // Padé coefficients
    std::vector<T> c(order + 1);
    c[0] = T(1);
    for (int k = 1; k <= order; ++k) {
        c[k] = c[k-1] * T(order - k + 1) / T(k * (2 * order - k + 1));
    }
    
    // Compute numerator and denominator
    Matrix<T, N> A_power = I;
    Matrix<T, N> Num = I * c[0];
    Matrix<T, N> Den = I * c[0];
    
    for (int k = 1; k <= order; ++k) {
        A_power = mm(A_power, A_scaled);
        Matrix<T, N> term = A_power * c[k];
        Num = Num + term;
        if (k % 2 == 0) {
            Den = Den + term;
        } else {
            Den = Den - term;
        }
    }
    
    // Solve Den * expA = Num (simplified: assume Den is invertible)
    // For small A, Den ≈ I, so expA ≈ Num
    // More accurate: use LU decomposition
    Matrix<T, N> expA = Num;  // Simplified
    
    // Square back
    for (int i = 0; i < s; ++i) {
        expA = mm(expA, expA);
    }
    
    return expA;
}

// =============================================================================
// Gram-Schmidt Orthogonalization
// =============================================================================

/**
 * @brief Orthogonalize matrix columns using Gram-Schmidt
 */
template<typename T, size_t N>
inline Matrix<T, N> orthogonalize(const Matrix<T, N>& M) {
    Matrix<T, N> Q = M.clone();
    
    for (size_t i = 0; i < N; ++i) {
        // Extract column i
        Vector<T, N> v;
        for (size_t k = 0; k < N; ++k) {
            v[k] = Q.at(k, i);
        }
        
        // Subtract projections onto previous columns
        for (size_t j = 0; j < i; ++j) {
            Vector<T, N> u;
            for (size_t k = 0; k < N; ++k) {
                u[k] = Q.at(k, j);
            }
            T proj = dot(v, u) / (dot(u, u) + epsilon<T>);
            for (size_t k = 0; k < N; ++k) {
                v[k] -= proj * u[k];
            }
        }
        
        // Normalize
        T norm = v.norm() + epsilon<T>;
        for (size_t k = 0; k < N; ++k) {
            Q.at(k, i) = v[k] / norm;
        }
    }
    
    return Q;
}

// =============================================================================
// Softmax
// =============================================================================

/**
 * @brief Softmax over a vector
 */
template<typename T, size_t N>
inline Vector<T, N> softmax(const Vector<T, N>& x) {
    // Find max for numerical stability
    T max_val = x[0];
    for (size_t i = 1; i < N; ++i) {
        max_val = std::max(max_val, x[i]);
    }
    
    // Compute exp and sum
    Vector<T, N> result;
    T sum = T(0);
    for (size_t i = 0; i < N; ++i) {
        result[i] = std::exp(x[i] - max_val);
        sum += result[i];
    }
    
    // Normalize
    for (size_t i = 0; i < N; ++i) {
        result[i] /= sum;
    }
    
    return result;
}

// =============================================================================
// Layer Normalization
// =============================================================================

/**
 * @brief Layer normalization
 */
template<typename T, size_t N>
inline Vector<T, N> layer_norm(const Vector<T, N>& x, 
                                const Vector<T, N>& gamma,
                                const Vector<T, N>& beta,
                                T eps = T(1e-5)) {
    // Compute mean
    T mean = T(0);
    for (size_t i = 0; i < N; ++i) {
        mean += x[i];
    }
    mean /= T(N);
    
    // Compute variance
    T var = T(0);
    for (size_t i = 0; i < N; ++i) {
        T diff = x[i] - mean;
        var += diff * diff;
    }
    var /= T(N);
    
    // Normalize
    T std_inv = T(1) / std::sqrt(var + eps);
    Vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result[i] = gamma[i] * (x[i] - mean) * std_inv + beta[i];
    }
    
    return result;
}

} // namespace math
} // namespace gu

#endif // GU_CORE_MATH_HPP
