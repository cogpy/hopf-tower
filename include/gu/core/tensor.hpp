/**
 * @file tensor.hpp
 * @brief GU Tensor - Multi-dimensional Array Abstraction
 * 
 * Provides a lightweight tensor class that integrates with the vNPU system.
 * Supports both compile-time (static) and runtime (dynamic) shapes.
 */

#ifndef GU_CORE_TENSOR_HPP
#define GU_CORE_TENSOR_HPP

#include "config.hpp"
#include <memory>
#include <vector>
#include <cstring>
#include <cassert>
#include <cmath>
#include <initializer_list>
#include <functional>

namespace gu {

// =============================================================================
// Forward Declarations
// =============================================================================

template<typename T, typename ShapeT, Device D>
class Tensor;

// =============================================================================
// Tensor Storage
// =============================================================================

/**
 * @brief Manages tensor memory allocation
 */
template<typename T>
class TensorStorage {
public:
    TensorStorage() : data_(nullptr), size_(0), owned_(false) {}
    
    explicit TensorStorage(size_t size) 
        : data_(new T[size]), size_(size), owned_(true) {
        std::memset(data_, 0, size * sizeof(T));
    }
    
    TensorStorage(T* data, size_t size, bool owned = false)
        : data_(data), size_(size), owned_(owned) {}
    
    ~TensorStorage() {
        if (owned_ && data_) {
            delete[] data_;
        }
    }
    
    // Move semantics
    TensorStorage(TensorStorage&& other) noexcept
        : data_(other.data_), size_(other.size_), owned_(other.owned_) {
        other.data_ = nullptr;
        other.owned_ = false;
    }
    
    TensorStorage& operator=(TensorStorage&& other) noexcept {
        if (this != &other) {
            if (owned_ && data_) delete[] data_;
            data_ = other.data_;
            size_ = other.size_;
            owned_ = other.owned_;
            other.data_ = nullptr;
            other.owned_ = false;
        }
        return *this;
    }
    
    // No copy
    TensorStorage(const TensorStorage&) = delete;
    TensorStorage& operator=(const TensorStorage&) = delete;
    
    T* data() { return data_; }
    const T* data() const { return data_; }
    size_t size() const { return size_; }
    
private:
    T* data_;
    size_t size_;
    bool owned_;
};

// =============================================================================
// Static Tensor (Compile-Time Shape)
// =============================================================================

/**
 * @brief Tensor with compile-time known shape
 */
template<typename T, size_t... Dims>
class StaticTensor {
public:
    using Scalar = T;
    using ShapeType = Shape<Dims...>;
    static constexpr size_t Rank = sizeof...(Dims);
    static constexpr size_t NumElements = ShapeType::numel();
    static constexpr std::array<size_t, Rank> Dimensions = {Dims...};
    
    StaticTensor() : storage_(NumElements) {}
    
    explicit StaticTensor(T fill_value) : storage_(NumElements) {
        fill(fill_value);
    }
    
    StaticTensor(std::initializer_list<T> init) : storage_(NumElements) {
        assert(init.size() <= NumElements);
        std::copy(init.begin(), init.end(), data());
    }
    
    // Element access
    T& operator[](size_t i) { return storage_.data()[i]; }
    const T& operator[](size_t i) const { return storage_.data()[i]; }
    
    template<typename... Indices>
    T& at(Indices... indices) {
        static_assert(sizeof...(indices) == Rank, "Wrong number of indices");
        return storage_.data()[compute_index(indices...)];
    }
    
    template<typename... Indices>
    const T& at(Indices... indices) const {
        static_assert(sizeof...(indices) == Rank, "Wrong number of indices");
        return storage_.data()[compute_index(indices...)];
    }
    
    // Data access
    T* data() { return storage_.data(); }
    const T* data() const { return storage_.data(); }
    size_t size() const { return NumElements; }
    
    // Operations
    void fill(T value) {
        for (size_t i = 0; i < NumElements; ++i) {
            storage_.data()[i] = value;
        }
    }
    
    void zero() { fill(T(0)); }
    
    T norm() const {
        T sum = T(0);
        for (size_t i = 0; i < NumElements; ++i) {
            sum += storage_.data()[i] * storage_.data()[i];
        }
        return std::sqrt(sum);
    }
    
    // Clone
    StaticTensor clone() const {
        StaticTensor result;
        std::memcpy(result.data(), data(), NumElements * sizeof(T));
        return result;
    }
    
    // Apply function element-wise
    template<typename Func>
    StaticTensor apply(Func&& func) const {
        StaticTensor result;
        for (size_t i = 0; i < NumElements; ++i) {
            result[i] = func(storage_.data()[i]);
        }
        return result;
    }
    
    // Element-wise operations
    StaticTensor operator+(const StaticTensor& other) const {
        StaticTensor result;
        for (size_t i = 0; i < NumElements; ++i) {
            result[i] = storage_.data()[i] + other[i];
        }
        return result;
    }
    
    StaticTensor operator-(const StaticTensor& other) const {
        StaticTensor result;
        for (size_t i = 0; i < NumElements; ++i) {
            result[i] = storage_.data()[i] - other[i];
        }
        return result;
    }
    
    StaticTensor operator*(T scalar) const {
        StaticTensor result;
        for (size_t i = 0; i < NumElements; ++i) {
            result[i] = storage_.data()[i] * scalar;
        }
        return result;
    }
    
    StaticTensor& operator+=(const StaticTensor& other) {
        for (size_t i = 0; i < NumElements; ++i) {
            storage_.data()[i] += other[i];
        }
        return *this;
    }
    
    StaticTensor& operator*=(T scalar) {
        for (size_t i = 0; i < NumElements; ++i) {
            storage_.data()[i] *= scalar;
        }
        return *this;
    }
    
private:
    TensorStorage<T> storage_;
    
    template<typename... Indices>
    size_t compute_index(Indices... indices) const {
        std::array<size_t, Rank> idx = {static_cast<size_t>(indices)...};
        size_t result = 0;
        size_t stride = 1;
        for (int i = Rank - 1; i >= 0; --i) {
            result += idx[i] * stride;
            stride *= Dimensions[i];
        }
        return result;
    }
};

// =============================================================================
// Dynamic Tensor (Runtime Shape)
// =============================================================================

/**
 * @brief Tensor with runtime-determined shape
 */
template<typename T>
class DynamicTensor {
public:
    using Scalar = T;
    
    DynamicTensor() : shape_({}) {}
    
    explicit DynamicTensor(const std::vector<size_t>& shape)
        : shape_(shape), storage_(compute_numel(shape)) {}
    
    DynamicTensor(const std::vector<size_t>& shape, T fill_value)
        : shape_(shape), storage_(compute_numel(shape)) {
        fill(fill_value);
    }
    
    // Shape access
    const std::vector<size_t>& shape() const { return shape_; }
    size_t rank() const { return shape_.size(); }
    size_t dim(size_t i) const { return shape_[i]; }
    size_t numel() const { return storage_.size(); }
    
    // Element access
    T& operator[](size_t i) { return storage_.data()[i]; }
    const T& operator[](size_t i) const { return storage_.data()[i]; }
    
    T& at(const std::vector<size_t>& indices) {
        return storage_.data()[compute_index(indices)];
    }
    
    const T& at(const std::vector<size_t>& indices) const {
        return storage_.data()[compute_index(indices)];
    }
    
    // Data access
    T* data() { return storage_.data(); }
    const T* data() const { return storage_.data(); }
    
    // Operations
    void fill(T value) {
        for (size_t i = 0; i < numel(); ++i) {
            storage_.data()[i] = value;
        }
    }
    
    void zero() { fill(T(0)); }
    
    T norm() const {
        T sum = T(0);
        for (size_t i = 0; i < numel(); ++i) {
            sum += storage_.data()[i] * storage_.data()[i];
        }
        return std::sqrt(sum);
    }
    
    // Clone
    DynamicTensor clone() const {
        DynamicTensor result(shape_);
        std::memcpy(result.data(), data(), numel() * sizeof(T));
        return result;
    }
    
    // Reshape
    DynamicTensor reshape(const std::vector<size_t>& new_shape) const {
        assert(compute_numel(new_shape) == numel());
        DynamicTensor result(new_shape);
        std::memcpy(result.data(), data(), numel() * sizeof(T));
        return result;
    }
    
    // Slice (1D view)
    DynamicTensor slice(size_t dim, size_t start, size_t end) const {
        // Simplified 1D slice
        assert(rank() == 1);
        std::vector<size_t> new_shape = {end - start};
        DynamicTensor result(new_shape);
        std::memcpy(result.data(), data() + start, (end - start) * sizeof(T));
        return result;
    }
    
private:
    std::vector<size_t> shape_;
    TensorStorage<T> storage_;
    
    static size_t compute_numel(const std::vector<size_t>& shape) {
        size_t result = 1;
        for (size_t d : shape) result *= d;
        return result;
    }
    
    size_t compute_index(const std::vector<size_t>& indices) const {
        size_t result = 0;
        size_t stride = 1;
        for (int i = shape_.size() - 1; i >= 0; --i) {
            result += indices[i] * stride;
            stride *= shape_[i];
        }
        return result;
    }
};

// =============================================================================
// Matrix Operations (for square matrices)
// =============================================================================

/**
 * @brief Square matrix type alias
 */
template<typename T, size_t N>
using Matrix = StaticTensor<T, N, N>;

/**
 * @brief Vector type alias
 */
template<typename T, size_t N>
using Vector = StaticTensor<T, N>;

/**
 * @brief Identity matrix
 */
template<typename T, size_t N>
inline Matrix<T, N> eye() {
    Matrix<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        result.at(i, i) = T(1);
    }
    return result;
}

/**
 * @brief Matrix-vector multiplication
 */
template<typename T, size_t N>
inline Vector<T, N> mv(const Matrix<T, N>& A, const Vector<T, N>& x) {
    Vector<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        T sum = T(0);
        for (size_t j = 0; j < N; ++j) {
            sum += A.at(i, j) * x[j];
        }
        result[i] = sum;
    }
    return result;
}

/**
 * @brief Matrix-matrix multiplication
 */
template<typename T, size_t N>
inline Matrix<T, N> mm(const Matrix<T, N>& A, const Matrix<T, N>& B) {
    Matrix<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            T sum = T(0);
            for (size_t k = 0; k < N; ++k) {
                sum += A.at(i, k) * B.at(k, j);
            }
            result.at(i, j) = sum;
        }
    }
    return result;
}

/**
 * @brief Matrix transpose
 */
template<typename T, size_t N>
inline Matrix<T, N> transpose(const Matrix<T, N>& A) {
    Matrix<T, N> result;
    for (size_t i = 0; i < N; ++i) {
        for (size_t j = 0; j < N; ++j) {
            result.at(i, j) = A.at(j, i);
        }
    }
    return result;
}

/**
 * @brief Dot product
 */
template<typename T, size_t N>
inline T dot(const Vector<T, N>& a, const Vector<T, N>& b) {
    T result = T(0);
    for (size_t i = 0; i < N; ++i) {
        result += a[i] * b[i];
    }
    return result;
}

} // namespace gu

#endif // GU_CORE_TENSOR_HPP
