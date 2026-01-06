# Research Notes: High-Throughput LLM Inference Configuration

## Hardware Configuration (Per Location - 10 Locations Total)
- 2x Intel i9 CPUs (Gam)
- 8x Intel Xeon CPUs
- 1x NVIDIA A100 GPU (80GB HBM2e)
- 50x Antminer S21 XP ASICs

## Total Cluster Resources
- 20x i9 CPUs
- 80x Xeon CPUs
- 10x A100 GPUs
- 500x Antminer S21 ASICs

## Key Findings from Research

### 1. Inferno/Dis VM Architecture (from debu.gs)
- Networking and distributed computing built into OS at fundamental level
- 9P protocol for transparent remote resource access
- Dis VM provides lightweight, speedy execution
- No special networking code needed - OS handles auth and encryption
- Resources decoupled from clients - network transparent to applications
- Traditional architecture: CPU servers (compute), file servers (storage), terminals (I/O)

### 2. vLLM Distributed Inference Patterns
- **Single GPU**: Model fits in one GPU, no distribution needed
- **Single-Node Multi-GPU (Tensor Parallelism)**: Split model across GPUs in one node
- **Multi-Node Multi-GPU (Tensor + Pipeline Parallelism)**: 
  - Tensor parallel size = GPUs per node
  - Pipeline parallel size = number of nodes
- For 10 nodes with 1 A100 each: tensor_parallel_size=1, pipeline_parallel_size=10
- High-speed networking (Infiniband) critical for cross-node tensor parallelism
- NCCL with GPU-Direct RDMA for efficient communication

### 3. Thread Scheduling Patterns (from uploaded codebase)

#### HyperMind Actor System (hypermind.h)
- Actor types: REACTOR, MANAGER, DIRECTOR, GPU_WORKER, DB_WORKER, NET_WORKER
- Message types: FORWARD, BACKWARD, UPDATE, SYNC, CHECKPOINT, SHUTDOWN
- Reactive streams: CPU, GPU, DB, NET, FILE
- Network topology options: "ring", "mesh", "star", "tree"

#### Beast Mode Reactor (beast_mode.h)
- Fusion strategies: PARALLEL, SEQUENTIAL, COMPETITIVE, COLLABORATIVE, ENSEMBLE
- Intensity levels: NORMAL, ELEVATED, HIGH, MAXIMUM, OVERDRIVE
- Parallel inference chains across multiple reasoning contexts
- Meta-cognitive monitoring and adaptation

#### Dis VM Threading (dis.h)
- Thread states: READY, RUNNING, BLOCKED, TERMINATED
- Channel-based communication (send/recv/alt)
- Spawn instruction for new threads
- Module loading and cross-module calls

### 4. vNPU Architecture (vnpu_concepts.md)
- Three membrane types: inner, trans, outer (security/isolation boundaries)
- Isolates: Actor/process with private heap/state, bound to membrane type
- Ports: Typed channels (in/out/ctl/stat) for communication
- Packets: IntentPacket, EvidencePacket flow through ports
- Nested membrane structure for hierarchical isolation

### 5. Performance Optimization (EchosurfML evaluation)
- C++ implementation provides 5-15x speedup over Python
- ONNX Runtime or TensorRT for optimized inference
- Model quantization (FP32 → INT8) reduces memory bandwidth
- SIMD vectorization critical for matrix operations

## Design Considerations for 1000 Concurrent Users

### Load Distribution
- 1000 users / 10 locations = 100 users per location baseline
- Geographic load balancing based on latency
- Failover capacity: each location handles 150+ users

### GPU Utilization Strategy
- A100 80GB can handle ~64 concurrent inference requests with batching
- Continuous batching for dynamic request handling
- KV cache management with PagedAttention

### CPU Role
- i9 CPUs: Request routing, preprocessing, tokenization
- Xeon CPUs: Load balancing, queue management, post-processing
- Thread pool per CPU for parallel request handling

### ASIC Consideration (Antminer S21)
- SHA-256 ASICs not directly usable for LLM inference
- Potential use: Hash-based request routing/load balancing
- Power consideration: 3500W per unit = 175kW per location

## Next Steps
1. Design cluster topology with Inferno-style 9P communication
2. Implement custom C++ thread scheduler with Dis VM patterns
3. Configure tensor/pipeline parallelism across 10 nodes
4. Create deployment specifications
