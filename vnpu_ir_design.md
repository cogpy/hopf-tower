# vNPU Intermediate Representation (IR) Design

**Date:** January 6, 2026
**Author:** Manus AI

## 1. Introduction

This document specifies the **vNPU Intermediate Representation (IR)**, a custom instruction set designed to abstract the heterogeneous compute fabric of the distributed inference cluster. The vNPU IR serves as the common language between high-level tensor operations (from frameworks like ATen/PyTorch) and the low-level hardware drivers for CPUs, GPUs, ASICs, and dedicated ML Engines. The IR is executed by the **Dis VM**, which acts as the central orchestrator, translating IR instructions into hardware-specific work units and scheduling them across the unified virtual NPU.

The design is guided by three core principles:
1.  **Unified Abstraction**: Present a single, coherent programming model regardless of the underlying hardware.
2.  **Energy-Aware Scheduling**: Prioritize the use of solar-powered ASICs when available to minimize grid energy consumption.
3.  **Modular Offloading**: Enable specific, heavy-lifting tasks to be delegated to dedicated ML Engines running in specialized `Isolate` cores.

## 2. Hardware Abstraction Model

The vNPU abstracts the physical hardware into a hierarchy of **Compute Domains**, each with distinct characteristics and capabilities.

### 2.1. Compute Domain Taxonomy

| Domain ID | Name          | Hardware                  | Primary Role                                      | Energy Source |
| --------- | ------------- | ------------------------- | ------------------------------------------------- | ------------- |
| `DOM_CPU` | CPU Domain    | 2x i9 (Gam), 8x Xeon      | Orchestration, tokenization, symbolic reasoning   | Grid          |
| `DOM_GPU` | GPU Domain    | 1x NVIDIA A100 (80GB)     | Dense tensor ops, attention, FFN layers           | Grid          |
| `DOM_ASIC`| ASIC Domain   | 50x Antminer S21          | Hash-based ops, LSH attention, binary networks    | **Solar**     |
| `DOM_MLE` | ML Engine Domain | Xeon cores (dedicated) | Specialized ML models, graph NNs, RL agents       | Grid          |

### 2.2. The ASIC Domain: Solar-Powered Compute

The 50 Antminer S21 ASICs represent a unique resource: a massive pool of parallel compute (162,000 SHA-256 cores per location) that consumes no net grid energy. The vNPU scheduler is designed to maximize the utilization of this "free" compute.

The scheduler maintains a **Solar Availability Index (SAI)**, a real-time metric (0.0 to 1.0) representing the current solar power generation relative to the ASIC domain's maximum consumption. When SAI is high, the scheduler aggressively offloads compatible operations to the ASIC domain.

### 2.3. The ML Engine Domain: Specialized Isolates

The ML Engine Domain is not a fixed piece of hardware but a logical pool of **Isolate** cores running on the Xeon CPUs. Each ML Engine is a dedicated process, isolated within its own vNPU membrane, running a specialized, pre-loaded model or algorithm. This allows heavy-lifting tasks to be offloaded from the main LLM inference pipeline.

**Example ML Engines:**

| Engine ID       | Function                                  | Isolate Type |
| --------------- | ----------------------------------------- | ------------ |
| `MLE_EMBED`     | Token embedding lookup and projection     | `inner`      |
| `MLE_SYMBOLIC`  | Symbolic reasoning (OpenCog AtomSpace)    | `trans`      |
| `MLE_GNN`       | Graph Neural Network for knowledge graphs | `inner`      |
| `MLE_RL`        | Reinforcement Learning for RLHF           | `trans`      |
| `MLE_DRAFT`     | Draft model for speculative decoding      | `inner`      |

## 3. vNPU IR Specification

The vNPU IR is a typed, register-based instruction set. Instructions operate on **Tensors**, which are the fundamental data type. Each instruction specifies an operation, its operands, and optional **scheduling hints** that guide the Dis VM's placement decisions.

### 3.1. Instruction Format

```
<opcode> <result_reg>, <operand_regs...> [; <hint_key>=<hint_value>, ...]
```

### 3.2. Core Opcodes

The IR includes opcodes for standard tensor operations, as well as specialized opcodes for ASIC and ML Engine offloading.

#### 3.2.1. Standard Tensor Operations

| Opcode        | Description                               | Default Domain |
| ------------- | ----------------------------------------- | -------------- |
| `MATMUL`      | Matrix multiplication                     | `DOM_GPU`      |
| `ADD`         | Element-wise addition                     | `DOM_GPU`      |
| `MUL`         | Element-wise multiplication               | `DOM_GPU`      |
| `SOFTMAX`     | Softmax activation                        | `DOM_GPU`      |
| `LAYERNORM`   | Layer normalization                       | `DOM_GPU`      |
| `GELU`        | GELU activation                           | `DOM_GPU`      |
| `ATTENTION`   | Scaled dot-product attention              | `DOM_GPU`      |
| `LOAD`        | Load tensor from memory                   | `DOM_CPU`      |
| `STORE`       | Store tensor to memory                    | `DOM_CPU`      |

#### 3.2.2. ASIC-Targeted Operations

These operations are designed to leverage the SHA-256 hashing cores of the Antminer ASICs.

| Opcode        | Description                                       | Default Domain |
| ------------- | ------------------------------------------------- | -------------- |
| `LSH_HASH`    | Locality-Sensitive Hashing for ANN search         | `DOM_ASIC`     |
| `BLOOM_CHECK` | Bloom filter membership test                      | `DOM_ASIC`     |
| `BNN_XNOR`    | Binary Neural Network XNOR-popcount               | `DOM_ASIC`     |
| `CONS_HASH`   | Consistent hashing for load balancing             | `DOM_ASIC`     |
| `VERIFY_SPEC` | Verify speculative decoding tokens                | `DOM_ASIC`     |

#### 3.2.3. ML Engine Offload Operations

These operations delegate work to a dedicated ML Engine Isolate.

| Opcode        | Description                                       | Target Engine  |
| ------------- | ------------------------------------------------- | -------------- |
| `MLE_INVOKE`  | Invoke a registered ML Engine with input tensor   | (specified)    |
| `MLE_EMBED`   | Shorthand for embedding lookup via `MLE_EMBED`    | `MLE_EMBED`    |
| `MLE_REASON`  | Shorthand for symbolic reasoning via `MLE_SYMBOLIC`| `MLE_SYMBOLIC` |
| `MLE_GNN_FWD` | Shorthand for GNN forward pass via `MLE_GNN`      | `MLE_GNN`      |

### 3.3. Scheduling Hints

Scheduling hints are optional annotations that influence the Dis VM's scheduling decisions.

| Hint Key      | Type    | Description                                               |
| ------------- | ------- | --------------------------------------------------------- |
| `domain`      | enum    | Force execution on a specific domain (e.g., `DOM_ASIC`).  |
| `priority`    | int     | Scheduling priority (higher = more urgent).               |
| `energy_pref` | enum    | `SOLAR_ONLY`, `SOLAR_PREFERRED`, `GRID_OK`.               |
| `latency_sla` | float   | Maximum acceptable latency in milliseconds.               |
| `mle_target`  | string  | Target ML Engine ID for `MLE_INVOKE`.                     |

### 3.4. Example IR Program

This example shows a simplified forward pass through a single transformer block, demonstrating the use of standard, ASIC, and ML Engine operations.

```ir
; --- Input Embedding (offloaded to ML Engine) ---
%tokens = LOAD %input_ids
%embed = MLE_EMBED %tokens ; energy_pref=GRID_OK

; --- Attention Block ---
%q = MATMUL %embed, %W_q
%k = MATMUL %embed, %W_k
%v = MATMUL %embed, %W_v

; Use LSH for approximate attention if solar power is available
%attn_scores = LSH_HASH %q, %k ; energy_pref=SOLAR_PREFERRED, domain=DOM_ASIC

%attn_out = ATTENTION %attn_scores, %v ; domain=DOM_GPU
%attn_proj = MATMUL %attn_out, %W_o
%attn_norm = LAYERNORM %attn_proj

; --- FFN Block ---
%ffn_up = MATMUL %attn_norm, %W_up
%ffn_act = GELU %ffn_up
%ffn_down = MATMUL %ffn_act, %W_down
%ffn_norm = LAYERNORM %ffn_down

; --- Symbolic Reasoning (offloaded to ML Engine) ---
%reasoning_input = STORE %ffn_norm
%symbolic_out = MLE_REASON %reasoning_input ; mle_target=MLE_SYMBOLIC

STORE %symbolic_out, %output_buffer
```

## 4. Energy-Aware Scheduling Algorithm

The Dis VM's scheduler uses a multi-factor algorithm to place IR instructions onto compute domains. The algorithm balances performance, latency SLAs, and energy consumption.

### 4.1. Scheduling Flow

1.  **Instruction Fetch**: The scheduler fetches the next IR instruction from the program queue.
2.  **Hint Parsing**: Scheduling hints are extracted and parsed.
3.  **Domain Eligibility**: The scheduler determines which domains are capable of executing the instruction based on the opcode.
4.  **Energy Check**: If `energy_pref` is `SOLAR_ONLY` or `SOLAR_PREFERRED`, the scheduler checks the current SAI.
5.  **Cost Estimation**: For each eligible domain, the scheduler estimates the execution cost (latency, energy).
6.  **Placement Decision**: The instruction is placed on the domain that best satisfies the hints and minimizes cost.
7.  **Dispatch**: The instruction is dispatched to the appropriate hardware driver.

### 4.2. Solar Availability Index (SAI) Integration

The SAI is a floating-point value between 0.0 and 1.0, updated in real-time by a telemetry service that monitors the solar panel output.

| SAI Range     | Scheduler Behavior                                                              |
| ------------- | ------------------------------------------------------------------------------- |
| 0.0 - 0.2     | ASIC domain is **offline**. All work routed to GPU/CPU.                         |
| 0.2 - 0.5     | ASIC domain is **degraded**. Only `SOLAR_ONLY` hints are honored.               |
| 0.5 - 0.8     | ASIC domain is **available**. `SOLAR_PREFERRED` hints are honored.              |
| 0.8 - 1.0     | ASIC domain is **abundant**. Scheduler proactively offloads compatible work.    |

### 4.3. ML Engine Offloading Logic

When an `MLE_INVOKE` or shorthand opcode is encountered, the scheduler:
1.  Looks up the target ML Engine by its ID.
2.  Checks if the engine's Isolate is healthy and has capacity.
3.  Serializes the input tensor and sends it to the engine's input port.
4.  Awaits the result on the engine's output port.
5.  Deserializes the result tensor and places it in the result register.

This communication happens via the Styx/9P protocol, ensuring that the ML Engine Isolates are fully decoupled from the main inference pipeline.

## 5. Integration with Dis VM

The vNPU IR is designed to be executed by the **Dis VM**, the virtual machine at the heart of the Inferno operating system. The Dis VM provides:

-   **Thread Management**: Lightweight threads (goroutines) for concurrent execution of IR programs.
-   **Channel-Based Communication**: Type-safe channels for inter-Isolate communication (e.g., between the main scheduler and ML Engines).
-   **Namespace Virtualization**: The ability to mount remote resources (including hardware drivers) as local files, enabling transparent distributed execution.

The C++ drivers (detailed in the next document) expose hardware capabilities as Dis VM modules, allowing the IR scheduler to interact with CPUs, GPUs, and ASICs through a unified interface.

## 6. Mapping to b9, p9, j9 Architecture

The vNPU IR and its execution model map directly to the user's b9/p9/j9 architectural framework:

| Component       | b9/p9/j9 Role                                     | vNPU IR Mapping                                   |
| --------------- | ------------------------------------------------- | ------------------------------------------------- |
| **b9 (b-files)**| Connection edge patterns to localhost terminal    | Hardware driver binaries, compiled IR programs    |
| **p9 (m-files)**| Execution context membranes for globalhost pools  | Isolate definitions, membrane policies            |
| **j9 (dis-files)**| Distribution compute gradients for orgalhost net | Dis VM bytecode, inter-cell scheduling metadata   |

This alignment ensures that the vNPU is not just a performance optimization but a fundamental component of the broader AGI-OS architecture.
