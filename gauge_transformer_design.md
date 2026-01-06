# Design: Header-Only C++ Gauge Transformer Library

**Date:** January 6, 2026
**Author:** Manus AI
**Version:** 1.0

---

## 1. Overview

This document outlines the design for a header-only C++ library implementing the **Generalized Gauge Transformer**, including the **Spinor Activation** and **Parallel Transport Activation** functions. The design prioritizes performance, flexibility, and seamless integration with the existing **vNPU (Virtual Neural Processing Unit)** architecture.

Drawing inspiration from the provided Lua implementations, the C++ library will translate the dynamic, configuration-driven approach into a static, compile-time-optimized framework using advanced template metaprogramming. This ensures maximum performance by allowing the compiler to generate highly specialized code for specific tensor dimensions, data types, and structure groups, while maintaining a clean and expressive API.

## 2. Core Design Principles

1.  **Header-Only:** The entire library will be self-contained in header files (`.hpp`), eliminating the need for separate compilation steps and simplifying integration. All functions and classes will be defined as `inline` or within templates.

2.  **Template Metaprogramming:** All core components (layers, activations, tensors) will be heavily templated. Dimensions, data types, structure groups, and other configuration parameters will be specified as template arguments, enabling static assertions and compile-time optimization.

3.  **Tensor Abstraction:** A generic `Tensor` class will be created as the primary data structure. This class will be a lightweight wrapper or `view` around a memory buffer, compatible with the vNPU's `mle::TensorBuffer`. It will be templated on the data type, shape, and the underlying device (e.g., `Device::CPU`, `Device::GPU`, `Device::ASIC_NPU`).

4.  **vNPU Integration:** The library will be a client of the vNPU system. All computationally intensive operations (e.g., matrix multiplication, custom ASIC kernels) will be dispatched as tasks to the `vNPU Scheduler`. The library itself will not manage threads or devices directly, but will instead construct and submit `TensorCircuit` graphs to the vNPU for execution.

5.  **Mathematical Correctness:** The implementation will strictly adhere to the mathematical principles of gauge theory, Lie algebra, and spinor geometry as outlined in the Lua source. This includes correct implementation of Lie algebra generators, matrix exponentials, and norm-preserving transformations.

## 3. Library Structure

The library will be organized into a hierarchical namespace `gu::` (for Geometric Unity).

```cpp
// Main header file: gu.hpp

#include "gu/tensor.hpp"
#include "gu/lie.hpp"
#include "gu/activations/spinor.hpp"
#include "gu/activations/parallel_transport.hpp"
#include "gu/layers/gauge_attention.hpp"
#include "gu/models/generalized_gauge_transformer.hpp"
```

### 3.1. `gu::Tensor` (`tensor.hpp`)

This will be the core data structure. It will not own memory but will provide a multi-dimensional interface to a buffer managed by the vNPU.

```cpp
template<typename T, typename Shape, Device D>
class Tensor {
public:
    // Accessors, slicing, views
    // ...

    // Returns a descriptor for the vNPU scheduler
    vnpu::TensorDesc descriptor() const;

private:
    vnpu::mle::TensorBuffer* buffer_;
    // Shape, strides, etc.
};
```

### 3.2. `gu::lie` (`lie.hpp`)

A collection of header-only utilities for Lie group and algebra operations.

```cpp
namespace gu::lie {

template<StructureGroup G, size_t Dim>
struct LieAlgebra {
    // Returns a std::array of generator matrices
    static constexpr auto generators();
};

template<typename TensorType>
TensorType matrix_exp(const TensorType& A);

} // namespace gu::lie
```

### 3.3. Activations (`activations/`)

These will be implemented as callable structs (functors) that can be passed as template parameters to layers.

*   **`SpinorActivation`:** Templated on the activation type (e.g., `NormPreserving`, `ChiralGate`). It will contain the logic for building the Spin(14) rotation matrix and applying it.
*   **`ParallelTransportActivation`:** Templated on the underlying activation (e.g., `GELU`, `Swish`). It will manage the learnable connection coefficients and compute the transport-adjusted activation.

### 3.4. `GeneralizedGaugeTransformer` (`models/`)

This will be the main class, composing the various layers and activations. It will be templated on all the key configuration parameters.

```cpp
template<
    size_t Dim,
    size_t BaseDim,
    size_t NumHeads,
    StructureGroup Group,
    typename ActivationFunc
>
class GeneralizedGaugeTransformer {
public:
    // Takes an input Tensor, returns an output Tensor
    auto forward(const auto& input_tensor) {
        // 1. Construct a vnpu::TensorCircuit graph for the forward pass.
        // 2. Nodes will represent matmul, attention, activation, etc.
        // 3. Set domain hints (CPU, GPU, ASIC) for each node.
        // 4. Submit the circuit to the vNPU executor.
        // 5. Return the resulting tensor.
    }

private:
    // Parameters (as gu::Tensor objects)
    // W_q, W_k, W_v, lie_params, etc.
};
```

## 4. ASIC-NPU Integration

The `ASIC-NPU` tensor specification will be handled seamlessly through the vNPU.

1.  When a `gu::Tensor` is created with `Device::ASIC_NPU`, it signals to the vNPU that this tensor's data resides in or is destined for the ASIC fabric.
2.  When a computational graph (`TensorCircuit`) is constructed, operations involving these tensors will have their `domain_hint` set to `vnpu::scheduler::Domain::ASIC`.
3.  The vNPU scheduler will then be responsible for invoking the correct bare-metal kernels on the ASIC fabric via the `ASICFabricManager`.

The `gauge-transformer` library itself does not need to know the specifics of the ASIC kernels; it only needs to declare the *intent* to run a specific operation (e.g., a quantized matmul) on an ASIC-resident tensor. This maintains a clean separation of concerns between the model definition (this library) and the execution backend (the vNPU).
