# ASIC Architecture Analysis for vNPU Integration

## Antminer S21 Key Specifications

Based on the Braiins technical analysis, the Antminer S21 has the following relevant characteristics:

| Specification | Value |
|---------------|-------|
| Total ASIC Chips | 324 per unit |
| Hashrate | ~200 TH/s (terahashes per second) |
| Power Consumption | ~3500W |
| Efficiency | 17.5-18 J/TH |
| Temperature Sensors | 1 per chip (324 total) |
| Hashboards | 3 per unit |

## SHA-256 Pipeline Architecture

Each ASIC chip contains multiple SHA-256 hashing cores that work in parallel. The SHA-256 algorithm performs:

1. **Message Scheduling**: 64 rounds of word expansion from 16 input words
2. **Compression Function**: 64 rounds of bitwise operations (AND, OR, XOR, NOT, ROTR, SHR)
3. **State Update**: 8 x 32-bit working variables updated each round

### Key Operations in SHA-256 (per round):
- Ch(x,y,z) = (x AND y) XOR (NOT x AND z)
- Maj(x,y,z) = (x AND y) XOR (x AND z) XOR (y AND z)
- Σ0(x) = ROTR²(x) XOR ROTR¹³(x) XOR ROTR²²(x)
- Σ1(x) = ROTR⁶(x) XOR ROTR¹¹(x) XOR ROTR²⁵(x)
- σ0(x) = ROTR⁷(x) XOR ROTR¹⁸(x) XOR SHR³(x)
- σ1(x) = ROTR¹⁷(x) XOR ROTR¹⁹(x) XOR SHR¹⁰(x)

## Mapping SHA-256 to Tensor Operations

The ASIC's parallel hashing cores can be repurposed for specific tensor operations:

### 1. Binary Neural Networks (BNN)
- XNOR operations for binary weights/activations
- Popcount for accumulation
- Maps directly to bitwise operations in SHA-256

### 2. Locality-Sensitive Hashing (LSH)
- Hash-based approximate nearest neighbor search
- Attention mechanism approximation
- KV-cache lookup acceleration

### 3. Bloom Filter Operations
- Membership testing for sparse attention
- Token deduplication
- Cache hit prediction

### 4. Consistent Hashing for Load Balancing
- Request routing across GPU/CPU workers
- Distributed KV-cache sharding
- Pipeline stage assignment

## Total Compute Resources (50 ASICs per location)

| Resource | Per ASIC | Per Location (50 ASICs) | Total (10 locations) |
|----------|----------|-------------------------|----------------------|
| ASIC Chips | 324 | 16,200 | 162,000 |
| Hashrate | 200 TH/s | 10 PH/s | 100 PH/s |
| Power | 3.5 kW | 175 kW | 1.75 MW |

## vNPU Integration Strategy

The virtual NPU will treat the ASICs as a specialized accelerator tier:

1. **CPU Tier**: General orchestration, tokenization, symbolic reasoning
2. **GPU Tier**: Dense tensor operations, attention, FFN layers
3. **ASIC Tier**: Hash-based operations, binary networks, LSH attention

The Dis VM will provide the unified scheduling interface, with C++ drivers translating tensor IR operations to ASIC-compatible work units.
