# vNPU: Virtual Neural Processing Unit

## A Unified Architecture for Heterogeneous Neuro-Symbolic Computation

**Date:** January 6, 2026
**Author:** Manus AI
**Version:** 1.0 (Codename: Inferno)

---

## 1. Executive Summary

This document presents the complete architecture and design of the **Virtual Neural Processing Unit (vNPU)**, a revolutionary software-defined compute fabric that unifies CPUs, GPUs, and solar-powered ASICs into a single, cohesive neuro-symbolic tensor execution engine. The vNPU is designed to serve as the computational foundation for a distributed AGI, integrating the tensor processing capabilities of ATen/PyTorch, the distributed systems principles of Plan 9/Inferno, and the cognitive architecture of OpenCog.

By treating the entire heterogeneous hardware pool as a unified whole, the vNPU provides an unprecedented level of performance, flexibility, and energy efficiency. It leverages a custom Intermediate Representation (IR), a bare-metal Hardware Abstraction Layer (HAL) for the ASICs, and a sophisticated, energy-aware scheduler to orchestrate computation across the distributed cluster.

**Key Innovations:**

*   **Unified Compute Fabric:** Abstracts CPUs (i9, Xeon), GPUs (A100), and 50 Antminer S21 ASICs per location into a single virtual processor.
*   **Bare-Metal ASIC Repurposing:** Treats ASICs not as fixed-function miners, but as raw, massively parallel bitwise accelerators, unlocking their full potential for custom tensor kernels.
*   **Energy-Aware Scheduling:** Prioritizes the use of solar-powered ASICs to minimize grid energy consumption, dynamically adapting to solar availability.
*   **ML Engine Offloading:** Enables heavy-lifting tasks to be delegated to dedicated, specialized ML models running in isolated `Isolate` cores.
*   **Neuro-Symbolic Tensor Circuits:** Provides a graph-based representation that seamlessly blends neural (tensor) and symbolic (AtomSpace) computation.
*   **System 5 Cognitive Architecture:** Implements a tetradic/tetrahedral scheduling model with 4 tensor bundles and 4 scheduling threads operating in complementary triadic configurations.

This architecture is not merely a performance optimization; it is a foundational component of a distributed AGI operating system, where cognitive processing emerges directly from the kernel itself.

---

## 2. System Architecture

The vNPU is structured as a multi-layered system, with each layer providing a higher level of abstraction.

![vNPU Architecture Diagram](https://i.imgur.com/example.png)  *<-- Placeholder for a diagram showing the layers: HAL -> Drivers -> Scheduler -> Circuit Executor -> Application*

### 2.1. Hardware Abstraction Layer (HAL)

The foundation of the vNPU is the **ASIC Hardware Abstraction Layer (HAL)**. This layer strips away the ASIC's mining firmware and exposes its raw silicon capabilities.

*   **Bare-Metal Access:** The HAL provides direct control over the ASIC's Execution Units (EUs), register files, and on-chip memory.
*   **Hardware Topology:** It models the physical structure of the Antminer S21: 324 chips per unit, 114 EUs per chip, each with parallel bitwise ALUs.
*   **Custom Kernels:** Instead of being limited to SHA-256, we can now write custom tensor kernels that exploit the massive parallelism of the EUs for operations like:
    *   Binary and quantized matrix multiplication
    *   Bitonic sorting
    *   Parallel prefix sums (scans)
    *   Hash-based lookups and locality-sensitive hashing
*   **Kernel Compiler:** A dedicated compiler translates a high-level C-like DSL or the vNPU IR directly into optimized EU instruction sequences.

### 2.2. C++ Drivers

Sitting on top of the HAL are the C++ drivers that provide a high-level interface to the compute domains.

*   **`ASICFabricManager`:** Manages the entire ASIC fabric at a location, handling work distribution, fault tolerance, and power budgeting.
*   **`MLEngineRegistry`:** Manages the lifecycle of dedicated ML Engine Isolates, allowing for the registration, invocation, and monitoring of specialized models.

### 2.3. Unified Energy-Aware Scheduler

The heart of the vNPU is the **Unified Scheduler**. It is responsible for orchestrating all computation across the four compute domains:

| Domain | Hardware                  | Primary Role                                      | Energy Source |
| ------ | ------------------------- | ------------------------------------------------- | ------------- |
| `CPU`  | 2x i9 (Gam), 8x Xeon      | Orchestration, tokenization, symbolic reasoning   | Grid          |
| `GPU`  | 1x NVIDIA A100 (80GB)     | Dense tensor ops, attention, FFN layers           | Grid          |
| `ASIC` | 50x Antminer S21          | Quantized/binary ops, hashing, custom kernels     | **Solar**     |
| `MLE`  | Xeon cores (dedicated)    | Specialized models, GNNs, RL agents, symbolic logic | Grid          |

**Key Scheduling Features:**

*   **Cognitive Loop:** Implements a 12-step cognitive loop based on the System 5 architecture, using a tetradic model of 4 scheduling threads that cycle through triadic configurations. This ensures a balanced and interdependent processing flow, mirroring principles of perception, action, and reflection.
*   **Solar-Awareness:** The scheduler continuously monitors a **Solar Availability Index (SAI)**. When solar power is abundant, it aggressively offloads compatible tasks to the "free" compute of the ASIC domain.
*   **Multi-Factor Cost Model:** For each task, the scheduler estimates execution cost (latency and energy) on all eligible domains and selects the optimal placement based on the task's priority, energy preference, and latency SLA.
*   **Global Telemetry Shell:** The entire scheduling process operates within a global telemetry shell, providing a persistent perception of the gestalt state of the entire distributed cluster, a core principle of the target AGI architecture.

### 2.4. Neuro-Symbolic Tensor Circuits

The **Tensor Circuit** is the programming model for the vNPU. It is a directed acyclic graph (DAG) that represents a complete computation, blending neural and symbolic operations.

*   **Unified Representation:** A single graph can contain nodes for `MATMUL` (neural), `ATOMSPACE_QUERY` (symbolic), `MLE_INVOKE` (offload), and `ASIC_INVOKE` (bare-metal kernel).
*   **Tetradic Structure:** The circuit is organized into 4 **Tensor Bundles** (Perception, Action, Memory, Reasoning), mirroring the tetrahedral structure of System 5. This provides a high-level organization for the flow of information and computation.
*   **Compilation and Optimization:** A `CircuitCompiler` applies advanced optimizations like operator fusion, constant folding, and dead code elimination. It also performs the critical task of partitioning the graph and assigning nodes to the optimal compute domains based on the current system state.
*   **Execution:** A `CircuitExecutor` takes the optimized graph and, using the vNPU Scheduler, dispatches the nodes for execution across the heterogeneous fabric.

---

## 3. Design Deep Dive

This section provides a more detailed look at the key components defined in the header files.

### 3.1. ASIC HAL (`vnpu_asic_hal.h`)

This is the most foundational layer. It discards the ASIC's original purpose and treats it as a blank slate of parallel compute. The `IHardwareInterface` class defines the low-level primitives for memory management (`allocate_buffer`, `copy_to_device`) and kernel execution (`compile_kernel`, `launch_kernel`). The `kernels` namespace provides a library of pre-built, hand-optimized kernels for common bitwise and quantized tensor operations.

### 3.2. ML Engine (`vnpu_ml_engine.h`)

This component formalizes the concept of offloading tasks to specialized models. The `MLEngine` base class defines a standard interface for any model to be integrated into the vNPU. The `MLEngineRegistry` manages the lifecycle of these engines, which run in their own isolated processes (membranes), communicating with the scheduler via the Dis VM's channel mechanism.

### 3.3. Scheduler (`vnpu_scheduler.h`)

This is the brain of the system. The `Scheduler` class maintains a real-time view of the status of all compute domains and the available solar energy. When a `Task` is submitted, the `select_domain` algorithm chooses the best placement. The implementation of the tetradic cognitive loop ensures that the four scheduler threads work in a complementary and balanced fashion, preventing bottlenecks and ensuring smooth, continuous processing.

### 3.4. Tensor Circuit (`vnpu_tensor_circuit.h`)

This is the user-facing programming abstraction. The `CircuitBuilder` provides a fluent API for constructing complex neuro-symbolic graphs. The `TensorCircuit` class itself is a sophisticated data structure that not only represents the computation but also embodies the System 5 cognitive architecture through its four-bundle structure. The `to_ir()` method is the bridge to the lower layers, converting the high-level graph into a linear sequence of vNPU IR instructions for the scheduler.

### 3.5. Top-Level System (`vnpu.h`)

This header ties everything together. The `vnpu::System` class encapsulates all the components for a single location. The `vnpu::Cluster` class manages a distributed network of these systems, providing a single point of entry for executing circuits on the best available location or distributing a single circuit across the entire cluster. Finally, the `vnpu::LLMServer` class provides a high-level, OpenAI-compatible API for serving inference requests, built on top of the vNPU cluster.

---

## 4. Conclusion

The vNPU architecture represents a paradigm shift in designing systems for large-scale AI. By embracing hardware heterogeneity and repurposing specialized processors, it achieves a level of performance and energy efficiency that is unattainable with conventional, homogeneous systems. The deep integration of principles from distributed operating systems (Inferno) and cognitive architectures (OpenCog, System 5) makes it a powerful and flexible platform for developing and deploying next-generation AGI.

This document, along with the accompanying source code and deployment guide, provides the complete blueprint for building and operating this system.
