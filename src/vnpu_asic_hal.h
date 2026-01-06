/**
 * @file vnpu_asic_hal.h
 * @brief vNPU ASIC Hardware Abstraction Layer (HAL)
 * 
 * This header defines the bare-metal hardware abstraction for the ASIC
 * compute fabric. It treats the ASICs as raw parallel compute units,
 * stripping away any application-specific firmware (e.g., SHA-256 mining)
 * and exposing the underlying silicon capabilities for custom tensor kernels.
 * 
 * The ASIC is modeled as a collection of:
 * - Execution Units (EUs): Parallel bitwise ALUs
 * - Register Files: On-chip storage for operands and results
 * - Memory Controllers: Interfaces to on-chip and off-chip memory
 * - Interconnect Fabric: Data paths between EUs and memory
 * 
 * @author Manus AI
 * @date January 6, 2026
 */

#ifndef VNPU_ASIC_HAL_H
#define VNPU_ASIC_HAL_H

#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>
#include <string>
#include <functional>
#include <array>

namespace vnpu {
namespace asic {
namespace hal {

// =============================================================================
// Hardware Topology Constants
// =============================================================================

/**
 * @brief Hardware topology for Antminer S21 ASIC
 * 
 * These constants describe the physical structure of the silicon,
 * independent of any firmware or application.
 */
namespace topology {

/** Number of ASIC chips per unit */
constexpr size_t CHIPS_PER_UNIT = 324;

/** Number of hashboards per unit */
constexpr size_t BOARDS_PER_UNIT = 3;

/** Chips per hashboard */
constexpr size_t CHIPS_PER_BOARD = CHIPS_PER_UNIT / BOARDS_PER_UNIT;

/** 
 * Execution Units per chip
 * Each chip contains multiple parallel execution engines.
 * The BM1370 chip has ~114 "nonce" engines, each capable of
 * parallel bitwise operations.
 */
constexpr size_t EUS_PER_CHIP = 114;

/** Total EUs per ASIC unit */
constexpr size_t EUS_PER_UNIT = CHIPS_PER_UNIT * EUS_PER_CHIP;

/** Total EUs per location (50 units) */
constexpr size_t EUS_PER_LOCATION = 50 * EUS_PER_UNIT;

/**
 * Register width in bits
 * Each EU operates on 32-bit words natively.
 */
constexpr size_t REGISTER_WIDTH_BITS = 32;

/**
 * Registers per EU
 * Each EU has a small register file for operands.
 */
constexpr size_t REGISTERS_PER_EU = 16;

/**
 * On-chip SRAM per chip (bytes)
 * Used for intermediate results and small lookup tables.
 */
constexpr size_t SRAM_PER_CHIP_BYTES = 4096;

/**
 * Clock frequency (MHz)
 * Nominal operating frequency of the ASIC.
 */
constexpr double CLOCK_FREQ_MHZ = 500.0;

/**
 * Operations per cycle per EU
 * Each EU can perform multiple bitwise ops per cycle.
 */
constexpr size_t OPS_PER_CYCLE_PER_EU = 64;

/**
 * Theoretical peak throughput per unit (GOP/s)
 * = EUs * ops/cycle * clock_freq
 */
constexpr double PEAK_GOPS_PER_UNIT = 
    (EUS_PER_UNIT * OPS_PER_CYCLE_PER_EU * CLOCK_FREQ_MHZ) / 1000.0;

} // namespace topology

// =============================================================================
// Hardware Capability Flags
// =============================================================================

/**
 * @brief Capabilities of the ASIC execution units
 */
enum class EUCapability : uint32_t {
    /** Bitwise AND operation */
    BITWISE_AND     = 1 << 0,
    
    /** Bitwise OR operation */
    BITWISE_OR      = 1 << 1,
    
    /** Bitwise XOR operation */
    BITWISE_XOR     = 1 << 2,
    
    /** Bitwise NOT operation */
    BITWISE_NOT     = 1 << 3,
    
    /** Right rotate */
    ROTATE_RIGHT    = 1 << 4,
    
    /** Left rotate */
    ROTATE_LEFT     = 1 << 5,
    
    /** Right shift */
    SHIFT_RIGHT     = 1 << 6,
    
    /** Left shift */
    SHIFT_LEFT      = 1 << 7,
    
    /** 32-bit addition */
    ADD_32          = 1 << 8,
    
    /** 32-bit subtraction */
    SUB_32          = 1 << 9,
    
    /** Population count (number of 1 bits) */
    POPCOUNT        = 1 << 10,
    
    /** Leading zero count */
    CLZ             = 1 << 11,
    
    /** Trailing zero count */
    CTZ             = 1 << 12,
    
    /** Byte swap */
    BSWAP           = 1 << 13,
    
    /** Bit reversal */
    BITREV          = 1 << 14,
    
    /** Fused multiply-add (if available) */
    FMA             = 1 << 15,
    
    /** All standard capabilities */
    STANDARD = BITWISE_AND | BITWISE_OR | BITWISE_XOR | BITWISE_NOT |
               ROTATE_RIGHT | ROTATE_LEFT | SHIFT_RIGHT | SHIFT_LEFT |
               ADD_32 | POPCOUNT
};

inline EUCapability operator|(EUCapability a, EUCapability b) {
    return static_cast<EUCapability>(
        static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

inline bool has_capability(EUCapability caps, EUCapability cap) {
    return (static_cast<uint32_t>(caps) & static_cast<uint32_t>(cap)) != 0;
}

// =============================================================================
// Hardware Primitives
// =============================================================================

/**
 * @brief Opcode for EU instructions
 */
enum class EUOpcode : uint8_t {
    NOP     = 0x00,
    AND     = 0x01,
    OR      = 0x02,
    XOR     = 0x03,
    NOT     = 0x04,
    ROTR    = 0x05,
    ROTL    = 0x06,
    SHR     = 0x07,
    SHL     = 0x08,
    ADD     = 0x09,
    SUB     = 0x0A,
    POPCNT  = 0x0B,
    CLZ     = 0x0C,
    CTZ     = 0x0D,
    BSWAP   = 0x0E,
    BITREV  = 0x0F,
    LOAD    = 0x10,
    STORE   = 0x11,
    MOVE    = 0x12,
    LOADI   = 0x13,  // Load immediate
    FENCE   = 0x14,  // Memory fence
    SYNC    = 0x15,  // Synchronization barrier
};

/**
 * @brief Single EU instruction
 */
struct EUInstruction {
    EUOpcode opcode;
    uint8_t dst_reg;      // Destination register (0-15)
    uint8_t src1_reg;     // Source register 1
    uint8_t src2_reg;     // Source register 2 (or immediate index)
    uint32_t immediate;   // Immediate value (for LOADI, shift amounts, etc.)
};

/**
 * @brief Kernel program for execution on EUs
 */
struct EUKernel {
    std::string name;
    std::vector<EUInstruction> instructions;
    size_t input_regs;    // Number of input registers used
    size_t output_regs;   // Number of output registers used
    size_t temp_regs;     // Number of temporary registers used
    size_t sram_bytes;    // SRAM required per EU
};

// =============================================================================
// Memory Model
// =============================================================================

/**
 * @brief Memory region types
 */
enum class MemoryRegion : uint8_t {
    /** EU register file */
    REGISTERS = 0,
    
    /** On-chip SRAM (per chip) */
    CHIP_SRAM = 1,
    
    /** Board-level shared memory */
    BOARD_SRAM = 2,
    
    /** Unit-level DDR (if available) */
    UNIT_DDR = 3,
    
    /** Host memory (via DMA) */
    HOST_MEMORY = 4
};

/**
 * @brief Memory access pattern hints
 */
enum class AccessPattern : uint8_t {
    /** Sequential access */
    SEQUENTIAL = 0,
    
    /** Strided access */
    STRIDED = 1,
    
    /** Random access */
    RANDOM = 2,
    
    /** Broadcast (same data to all EUs) */
    BROADCAST = 3,
    
    /** Gather (different data to each EU) */
    GATHER = 4,
    
    /** Scatter (each EU writes to different location) */
    SCATTER = 5
};

/**
 * @brief Memory buffer descriptor
 */
struct MemoryBuffer {
    uint64_t handle;
    MemoryRegion region;
    size_t size_bytes;
    size_t alignment;
    bool is_mapped;
    void* host_ptr;       // Host-accessible pointer (if mapped)
    uint64_t device_addr; // Device address
};

// =============================================================================
// Execution Model
// =============================================================================

/**
 * @brief Work group configuration
 * 
 * Defines how work is distributed across the EU fabric.
 */
struct WorkGroupConfig {
    /** Number of EUs to use per chip */
    size_t eus_per_chip;
    
    /** Number of chips to use per board */
    size_t chips_per_board;
    
    /** Number of boards to use per unit */
    size_t boards_per_unit;
    
    /** Number of units to use */
    size_t num_units;
    
    /** Total work items */
    size_t total_work_items;
    
    /** Work items per EU */
    size_t items_per_eu;
    
    /** Enable inter-EU synchronization */
    bool enable_sync;
    
    /** Enable inter-chip communication */
    bool enable_chip_comm;
};

/**
 * @brief Kernel launch parameters
 */
struct LaunchParams {
    /** Kernel to execute */
    const EUKernel* kernel;
    
    /** Work group configuration */
    WorkGroupConfig work_group;
    
    /** Input buffers */
    std::vector<MemoryBuffer*> inputs;
    
    /** Output buffers */
    std::vector<MemoryBuffer*> outputs;
    
    /** Shared memory buffers */
    std::vector<MemoryBuffer*> shared;
    
    /** Callback on completion */
    std::function<void(bool success, uint64_t cycles)> on_complete;
};

/**
 * @brief Execution statistics
 */
struct ExecutionStats {
    uint64_t total_cycles;
    uint64_t active_cycles;
    uint64_t stall_cycles;
    uint64_t memory_cycles;
    size_t instructions_executed;
    size_t memory_bytes_read;
    size_t memory_bytes_written;
    double eu_utilization;
    double memory_bandwidth_gbps;
};

// =============================================================================
// Hardware Abstraction Layer Interface
// =============================================================================

/**
 * @brief Abstract interface for ASIC hardware access
 * 
 * This interface provides low-level access to the ASIC hardware,
 * independent of any application-specific firmware.
 */
class IHardwareInterface {
public:
    virtual ~IHardwareInterface() = default;
    
    // -------------------------------------------------------------------------
    // Initialization
    // -------------------------------------------------------------------------
    
    /**
     * @brief Initialize hardware interface
     * @param unit_id ASIC unit ID
     * @return true if successful
     */
    virtual bool initialize(uint32_t unit_id) = 0;
    
    /**
     * @brief Shutdown hardware interface
     */
    virtual void shutdown() = 0;
    
    /**
     * @brief Reset hardware to known state
     */
    virtual bool reset() = 0;
    
    // -------------------------------------------------------------------------
    // Capability Query
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get hardware capabilities
     */
    virtual EUCapability get_capabilities() const = 0;
    
    /**
     * @brief Get number of available EUs
     */
    virtual size_t get_num_eus() const = 0;
    
    /**
     * @brief Get available SRAM per chip
     */
    virtual size_t get_sram_per_chip() const = 0;
    
    /**
     * @brief Get clock frequency in MHz
     */
    virtual double get_clock_freq_mhz() const = 0;
    
    // -------------------------------------------------------------------------
    // Memory Management
    // -------------------------------------------------------------------------
    
    /**
     * @brief Allocate memory buffer
     */
    virtual MemoryBuffer* allocate_buffer(
        MemoryRegion region,
        size_t size_bytes,
        size_t alignment = 64) = 0;
    
    /**
     * @brief Free memory buffer
     */
    virtual void free_buffer(MemoryBuffer* buffer) = 0;
    
    /**
     * @brief Map buffer to host memory
     */
    virtual void* map_buffer(MemoryBuffer* buffer) = 0;
    
    /**
     * @brief Unmap buffer from host memory
     */
    virtual void unmap_buffer(MemoryBuffer* buffer) = 0;
    
    /**
     * @brief Copy data to device buffer
     */
    virtual bool copy_to_device(
        MemoryBuffer* dst,
        const void* src,
        size_t size_bytes,
        size_t dst_offset = 0) = 0;
    
    /**
     * @brief Copy data from device buffer
     */
    virtual bool copy_from_device(
        void* dst,
        const MemoryBuffer* src,
        size_t size_bytes,
        size_t src_offset = 0) = 0;
    
    // -------------------------------------------------------------------------
    // Kernel Execution
    // -------------------------------------------------------------------------
    
    /**
     * @brief Compile kernel for execution
     * @param kernel Kernel definition
     * @return Compiled kernel handle, or 0 on failure
     */
    virtual uint64_t compile_kernel(const EUKernel& kernel) = 0;
    
    /**
     * @brief Release compiled kernel
     */
    virtual void release_kernel(uint64_t kernel_handle) = 0;
    
    /**
     * @brief Launch kernel execution
     * @param params Launch parameters
     * @return Execution handle, or 0 on failure
     */
    virtual uint64_t launch_kernel(const LaunchParams& params) = 0;
    
    /**
     * @brief Wait for kernel execution to complete
     * @param exec_handle Execution handle
     * @param timeout_ms Timeout in milliseconds
     * @return true if completed, false if timeout
     */
    virtual bool wait_for_completion(
        uint64_t exec_handle,
        uint32_t timeout_ms) = 0;
    
    /**
     * @brief Get execution statistics
     */
    virtual ExecutionStats get_execution_stats(uint64_t exec_handle) = 0;
    
    // -------------------------------------------------------------------------
    // Synchronization
    // -------------------------------------------------------------------------
    
    /**
     * @brief Insert memory fence
     */
    virtual void memory_fence() = 0;
    
    /**
     * @brief Synchronize all EUs
     */
    virtual void synchronize() = 0;
};

// =============================================================================
// Tensor Kernel Library
// =============================================================================

/**
 * @brief Pre-built tensor kernels for common operations
 * 
 * These kernels are hand-optimized for the ASIC hardware topology
 * and can be used directly or as building blocks for custom kernels.
 */
namespace kernels {

/**
 * @brief Create element-wise binary operation kernel
 * @param op Operation (AND, OR, XOR, ADD, etc.)
 */
EUKernel create_elementwise_binary(EUOpcode op);

/**
 * @brief Create element-wise unary operation kernel
 * @param op Operation (NOT, POPCNT, etc.)
 */
EUKernel create_elementwise_unary(EUOpcode op);

/**
 * @brief Create reduction kernel (sum, max, etc.)
 * @param op Reduction operation
 * @param input_size Number of elements to reduce
 */
EUKernel create_reduction(EUOpcode op, size_t input_size);

/**
 * @brief Create matrix-vector multiplication kernel (binary)
 * @param m Matrix rows
 * @param n Matrix columns
 */
EUKernel create_binary_matvec(size_t m, size_t n);

/**
 * @brief Create binary convolution kernel
 * @param kernel_size Convolution kernel size
 * @param channels Number of channels
 */
EUKernel create_binary_conv(size_t kernel_size, size_t channels);

/**
 * @brief Create hash-based lookup kernel
 * @param table_size Hash table size
 * @param key_bits Key size in bits
 */
EUKernel create_hash_lookup(size_t table_size, size_t key_bits);

/**
 * @brief Create parallel prefix sum (scan) kernel
 * @param input_size Number of elements
 */
EUKernel create_prefix_sum(size_t input_size);

/**
 * @brief Create bitonic sort kernel
 * @param input_size Number of elements (must be power of 2)
 */
EUKernel create_bitonic_sort(size_t input_size);

/**
 * @brief Create quantized matrix multiplication kernel
 * @param m Matrix A rows
 * @param n Matrix B columns
 * @param k Shared dimension
 * @param bits Quantization bits (1, 2, 4, 8)
 */
EUKernel create_quantized_matmul(size_t m, size_t n, size_t k, size_t bits);

} // namespace kernels

// =============================================================================
// Kernel Compiler
// =============================================================================

/**
 * @brief Compiler for translating high-level operations to EU instructions
 */
class KernelCompiler {
public:
    KernelCompiler();
    ~KernelCompiler();
    
    /**
     * @brief Compile from vNPU IR to EU kernel
     * @param ir_program IR program string
     * @return Compiled kernel
     */
    EUKernel compile_from_ir(const std::string& ir_program);
    
    /**
     * @brief Compile from C-like DSL to EU kernel
     * @param source DSL source code
     * @return Compiled kernel
     */
    EUKernel compile_from_dsl(const std::string& source);
    
    /**
     * @brief Optimize kernel for target hardware
     * @param kernel Input kernel
     * @param hw Hardware interface for capability query
     * @return Optimized kernel
     */
    EUKernel optimize(const EUKernel& kernel, const IHardwareInterface* hw);
    
    /**
     * @brief Set optimization level (0-3)
     */
    void set_optimization_level(int level);
    
    /**
     * @brief Enable/disable specific optimizations
     */
    void set_optimization_flag(const std::string& flag, bool enabled);
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// ASIC Fabric Manager
// =============================================================================

/**
 * @brief Manages the entire ASIC compute fabric at a location
 * 
 * This class provides a high-level interface for managing all 50 ASIC
 * units as a unified compute resource, handling work distribution,
 * load balancing, and fault tolerance.
 */
class ASICFabricManager {
public:
    ASICFabricManager(uint32_t location_id);
    ~ASICFabricManager();
    
    /**
     * @brief Initialize the fabric
     * @param num_units Number of ASIC units to manage
     * @return true if successful
     */
    bool initialize(size_t num_units);
    
    /**
     * @brief Shutdown the fabric
     */
    void shutdown();
    
    /**
     * @brief Get hardware interface for a specific unit
     */
    IHardwareInterface* get_unit(size_t unit_index);
    
    /**
     * @brief Get total number of available EUs across all units
     */
    size_t get_total_eus() const;
    
    /**
     * @brief Launch kernel across the fabric
     * 
     * Automatically distributes work across available units.
     */
    uint64_t launch_distributed(
        const EUKernel& kernel,
        size_t total_work_items,
        const std::vector<MemoryBuffer*>& inputs,
        const std::vector<MemoryBuffer*>& outputs);
    
    /**
     * @brief Wait for distributed execution to complete
     */
    bool wait_distributed(uint64_t exec_handle, uint32_t timeout_ms);
    
    /**
     * @brief Get aggregate statistics for distributed execution
     */
    ExecutionStats get_distributed_stats(uint64_t exec_handle);
    
    /**
     * @brief Set power budget for the fabric
     * @param max_power_kw Maximum power in kilowatts
     */
    void set_power_budget(double max_power_kw);
    
    /**
     * @brief Get current power consumption
     */
    double get_current_power_kw() const;
    
    /**
     * @brief Set solar availability callback
     */
    void set_solar_callback(std::function<double()> get_solar_availability);
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace hal
} // namespace asic
} // namespace vnpu

#endif // VNPU_ASIC_HAL_H
