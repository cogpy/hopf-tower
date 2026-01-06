/**
 * @file vnpu.h
 * @brief vNPU - Virtual Neural Processing Unit
 * 
 * Main header for the vNPU system, which provides a unified abstraction
 * for heterogeneous compute resources (CPUs, GPUs, ASICs, ML Engines)
 * as a cohesive neuro-symbolic tensor execution engine.
 * 
 * Architecture Overview:
 * 
 *   ┌─────────────────────────────────────────────────────────────────┐
 *   │                    Global Telemetry Shell                       │
 *   │  ┌───────────────────────────────────────────────────────────┐  │
 *   │  │                    Dis VM Runtime                         │  │
 *   │  │  ┌─────────────────────────────────────────────────────┐  │  │
 *   │  │  │              vNPU IR Scheduler                      │  │  │
 *   │  │  │  ┌─────────┐ ┌─────────┐ ┌─────────┐ ┌─────────┐   │  │  │
 *   │  │  │  │   CPU   │ │   GPU   │ │  ASIC   │ │   MLE   │   │  │  │
 *   │  │  │  │ Domain  │ │ Domain  │ │ Domain  │ │ Domain  │   │  │  │
 *   │  │  │  │         │ │         │ │ (Solar) │ │         │   │  │  │
 *   │  │  │  └────┬────┘ └────┬────┘ └────┬────┘ └────┬────┘   │  │  │
 *   │  │  │       │           │           │           │        │  │  │
 *   │  │  │  ┌────┴───────────┴───────────┴───────────┴────┐   │  │  │
 *   │  │  │  │         Tensor Circuit Executor             │   │  │  │
 *   │  │  │  │  ┌─────────────────────────────────────┐    │   │  │  │
 *   │  │  │  │  │     Tetradic Tensor Bundles         │    │   │  │  │
 *   │  │  │  │  │  ┌────────┐  ┌────────┐             │    │   │  │  │
 *   │  │  │  │  │  │Percept │──│ Action │             │    │   │  │  │
 *   │  │  │  │  │  └───┬────┘  └────┬───┘             │    │   │  │  │
 *   │  │  │  │  │      │    ╲  ╱    │                 │    │   │  │  │
 *   │  │  │  │  │      │     ╲╱     │                 │    │   │  │  │
 *   │  │  │  │  │      │     ╱╲     │                 │    │   │  │  │
 *   │  │  │  │  │      │    ╱  ╲    │                 │    │   │  │  │
 *   │  │  │  │  │  ┌───┴────┐  ┌────┴───┐             │    │   │  │  │
 *   │  │  │  │  │  │ Memory │──│Reason  │             │    │   │  │  │
 *   │  │  │  │  │  └────────┘  └────────┘             │    │   │  │  │
 *   │  │  │  │  └─────────────────────────────────────┘    │   │  │  │
 *   │  │  │  └─────────────────────────────────────────────┘   │  │  │
 *   │  │  └─────────────────────────────────────────────────────┘  │  │
 *   │  └───────────────────────────────────────────────────────────┘  │
 *   └─────────────────────────────────────────────────────────────────┘
 * 
 * The vNPU integrates:
 * - ATen/PyTorch tensor semantics for neural computation
 * - OpenCog AtomSpace concepts for symbolic reasoning
 * - Plan 9/Inferno distributed execution model (Dis VM, Styx/9P)
 * - System 5 tetradic cognitive architecture
 * 
 * @author Manus AI
 * @date January 6, 2026
 */

#ifndef VNPU_H
#define VNPU_H

#include "vnpu_asic_hal.h"
#include "vnpu_asic_driver.h"
#include "vnpu_ml_engine.h"
#include "vnpu_scheduler.h"
#include "vnpu_tensor_circuit.h"

#include <memory>
#include <string>
#include <vector>
#include <functional>

namespace vnpu {

// =============================================================================
// Version Information
// =============================================================================

constexpr int VERSION_MAJOR = 1;
constexpr int VERSION_MINOR = 0;
constexpr int VERSION_PATCH = 0;
constexpr const char* VERSION_STRING = "1.0.0";
constexpr const char* VERSION_CODENAME = "Inferno";

// =============================================================================
// System Configuration
// =============================================================================

/**
 * @brief vNPU system configuration
 */
struct SystemConfig {
    /** Location identifier */
    uint32_t location_id;
    
    /** Location name */
    std::string location_name;
    
    // --- CPU Configuration ---
    struct CPUConfig {
        size_t num_i9_cpus;
        size_t num_xeon_cpus;
        size_t threads_per_i9;
        size_t threads_per_xeon;
    } cpu;
    
    // --- GPU Configuration ---
    struct GPUConfig {
        size_t num_gpus;
        std::string gpu_type;  // e.g., "A100"
        size_t memory_gb;
    } gpu;
    
    // --- ASIC Configuration ---
    struct ASICConfig {
        size_t num_units;
        std::string unit_type;  // e.g., "Antminer S21"
        bool solar_powered;
        double solar_capacity_kw;
    } asic;
    
    // --- ML Engine Configuration ---
    struct MLEConfig {
        size_t max_engines;
        std::vector<std::string> preload_engines;
    } mle;
    
    // --- Scheduler Configuration ---
    scheduler::SchedulerConfig scheduler;
    
    // --- Network Configuration ---
    struct NetworkConfig {
        std::string styx_address;
        uint16_t styx_port;
        std::vector<std::string> peer_locations;
    } network;
};

/**
 * @brief Default configuration for a single location
 */
SystemConfig default_config();

// =============================================================================
// vNPU System
// =============================================================================

/**
 * @brief The main vNPU system class
 * 
 * This class manages the entire vNPU system at a single location,
 * including all compute domains, the scheduler, and the circuit executor.
 */
class System {
public:
    /**
     * @brief Constructor
     * @param config System configuration
     */
    explicit System(const SystemConfig& config);
    
    ~System();
    
    // -------------------------------------------------------------------------
    // Lifecycle
    // -------------------------------------------------------------------------
    
    /**
     * @brief Initialize the system
     * @return true if successful
     */
    bool initialize();
    
    /**
     * @brief Start the system
     */
    void start();
    
    /**
     * @brief Stop the system
     * @param wait_for_pending Wait for pending tasks
     */
    void stop(bool wait_for_pending = true);
    
    /**
     * @brief Check if system is running
     */
    bool is_running() const;
    
    // -------------------------------------------------------------------------
    // Component Access
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get the scheduler
     */
    scheduler::Scheduler* scheduler();
    
    /**
     * @brief Get the ASIC fabric manager
     */
    asic::hal::ASICFabricManager* asic_fabric();
    
    /**
     * @brief Get the ML Engine registry
     */
    mle::MLEngineRegistry* mle_registry();
    
    /**
     * @brief Get the circuit executor
     */
    circuit::CircuitExecutor* executor();
    
    /**
     * @brief Get the circuit compiler
     */
    circuit::CircuitCompiler* compiler();
    
    // -------------------------------------------------------------------------
    // Circuit Execution
    // -------------------------------------------------------------------------
    
    /**
     * @brief Execute a circuit
     */
    circuit::ExecutionResult execute(
        const circuit::TensorCircuit& circuit,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes);
    
    /**
     * @brief Execute a circuit asynchronously
     */
    std::future<circuit::ExecutionResult> execute_async(
        const circuit::TensorCircuit& circuit,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes);
    
    /**
     * @brief Compile and cache a circuit
     */
    uint64_t compile_circuit(const circuit::TensorCircuit& circuit);
    
    /**
     * @brief Execute a compiled circuit
     */
    circuit::ExecutionResult execute_compiled(
        uint64_t circuit_id,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes);
    
    // -------------------------------------------------------------------------
    // Solar Integration
    // -------------------------------------------------------------------------
    
    /**
     * @brief Set solar telemetry callback
     */
    void set_solar_callback(std::function<scheduler::SolarStatus()> callback);
    
    /**
     * @brief Get current solar status
     */
    scheduler::SolarStatus get_solar_status() const;
    
    // -------------------------------------------------------------------------
    // Status and Monitoring
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get system status
     */
    struct SystemStatus {
        bool is_running;
        scheduler::SchedulerStats scheduler_stats;
        std::array<scheduler::DomainStatus, scheduler::NUM_DOMAINS> domain_status;
        scheduler::SolarStatus solar_status;
        double total_power_kw;
        uint64_t uptime_ms;
    };
    SystemStatus get_status() const;
    
    /**
     * @brief Register status callback
     */
    void on_status_update(std::function<void(const SystemStatus&)> callback);
    
    // -------------------------------------------------------------------------
    // Distributed Execution
    // -------------------------------------------------------------------------
    
    /**
     * @brief Connect to peer location
     */
    bool connect_peer(const std::string& address, uint16_t port);
    
    /**
     * @brief Disconnect from peer location
     */
    void disconnect_peer(const std::string& address);
    
    /**
     * @brief Get connected peers
     */
    std::vector<std::string> get_peers() const;
    
    /**
     * @brief Execute circuit on remote peer
     */
    std::future<circuit::ExecutionResult> execute_remote(
        const std::string& peer,
        const circuit::TensorCircuit& circuit,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes);
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Multi-Location Cluster
// =============================================================================

/**
 * @brief Manages a cluster of vNPU systems across multiple locations
 */
class Cluster {
public:
    Cluster();
    ~Cluster();
    
    /**
     * @brief Add a location to the cluster
     */
    bool add_location(const SystemConfig& config);
    
    /**
     * @brief Remove a location from the cluster
     */
    void remove_location(uint32_t location_id);
    
    /**
     * @brief Get system at location
     */
    System* get_location(uint32_t location_id);
    
    /**
     * @brief Get all locations
     */
    std::vector<System*> get_all_locations();
    
    /**
     * @brief Initialize all locations
     */
    bool initialize_all();
    
    /**
     * @brief Start all locations
     */
    void start_all();
    
    /**
     * @brief Stop all locations
     */
    void stop_all(bool wait_for_pending = true);
    
    /**
     * @brief Execute circuit on best available location
     * 
     * Selects the location with the best solar availability and
     * lowest current load.
     */
    circuit::ExecutionResult execute_best(
        const circuit::TensorCircuit& circuit,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes);
    
    /**
     * @brief Execute circuit across multiple locations (distributed)
     */
    circuit::ExecutionResult execute_distributed(
        const circuit::TensorCircuit& circuit,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes);
    
    /**
     * @brief Get cluster-wide status
     */
    struct ClusterStatus {
        size_t num_locations;
        size_t active_locations;
        double total_solar_capacity_kw;
        double current_solar_power_kw;
        double total_power_kw;
        uint64_t total_pending_tasks;
        double cluster_utilization;
    };
    ClusterStatus get_status() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// LLM Inference Server
// =============================================================================

/**
 * @brief High-level LLM inference server built on vNPU
 */
class LLMServer {
public:
    /**
     * @brief Server configuration
     */
    struct Config {
        /** Model name/path */
        std::string model_name;
        
        /** Maximum batch size */
        size_t max_batch_size;
        
        /** Maximum sequence length */
        size_t max_seq_length;
        
        /** Maximum concurrent requests */
        size_t max_concurrent_requests;
        
        /** Enable speculative decoding */
        bool enable_speculative;
        
        /** Draft model for speculative decoding */
        std::string draft_model;
        
        /** Speculation depth */
        size_t speculation_depth;
        
        /** Enable continuous batching */
        bool enable_continuous_batching;
        
        /** Enable KV cache */
        bool enable_kv_cache;
        
        /** KV cache size (tokens) */
        size_t kv_cache_size;
        
        /** HTTP server port */
        uint16_t http_port;
        
        /** Enable OpenAI-compatible API */
        bool enable_openai_api;
    };
    
    /**
     * @brief Constructor
     * @param cluster vNPU cluster
     * @param config Server configuration
     */
    LLMServer(Cluster* cluster, const Config& config);
    ~LLMServer();
    
    /**
     * @brief Start the server
     */
    bool start();
    
    /**
     * @brief Stop the server
     */
    void stop();
    
    /**
     * @brief Generate completion
     */
    struct CompletionRequest {
        std::string prompt;
        size_t max_tokens;
        double temperature;
        double top_p;
        std::vector<std::string> stop_sequences;
    };
    
    struct CompletionResponse {
        std::string text;
        size_t tokens_generated;
        double latency_ms;
        double tokens_per_second;
        bool success;
        std::string error_message;
    };
    
    CompletionResponse generate(const CompletionRequest& request);
    
    /**
     * @brief Generate completion asynchronously
     */
    std::future<CompletionResponse> generate_async(const CompletionRequest& request);
    
    /**
     * @brief Stream completion
     */
    void generate_stream(
        const CompletionRequest& request,
        std::function<void(const std::string& token)> on_token,
        std::function<void(const CompletionResponse&)> on_complete);
    
    /**
     * @brief Get server statistics
     */
    struct ServerStats {
        uint64_t total_requests;
        uint64_t successful_requests;
        uint64_t failed_requests;
        uint64_t total_tokens_generated;
        double avg_latency_ms;
        double avg_tokens_per_second;
        double current_qps;
        size_t active_requests;
        size_t queued_requests;
    };
    ServerStats get_stats() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Initialization Functions
// =============================================================================

/**
 * @brief Initialize the vNPU library
 * @return true if successful
 */
bool init();

/**
 * @brief Shutdown the vNPU library
 */
void shutdown();

/**
 * @brief Register vNPU with Dis VM
 */
bool register_dis_modules();

/**
 * @brief Unregister vNPU from Dis VM
 */
void unregister_dis_modules();

/**
 * @brief Get library version string
 */
const char* version();

} // namespace vnpu

#endif // VNPU_H
