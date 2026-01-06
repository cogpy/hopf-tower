/**
 * @file vnpu_ml_engine.h
 * @brief vNPU ML Engine Interface for Specialized Isolate Cores
 * 
 * This header defines the interface for dedicated ML Engines that run
 * in specialized Isolate cores within the vNPU membrane architecture.
 * Each ML Engine is a self-contained process running a specific model
 * or algorithm, isolated from the main inference pipeline.
 * 
 * @author Manus AI
 * @date January 6, 2026
 */

#ifndef VNPU_ML_ENGINE_H
#define VNPU_ML_ENGINE_H

#include <cstdint>
#include <cstddef>
#include <memory>
#include <string>
#include <vector>
#include <functional>
#include <variant>
#include <optional>

namespace vnpu {
namespace mle {

// =============================================================================
// Forward Declarations
// =============================================================================

class MLEngine;
class MLEngineRegistry;
class TensorBuffer;

// =============================================================================
// Constants
// =============================================================================

/** Maximum number of ML Engines per location */
constexpr size_t MAX_ML_ENGINES = 32;

/** Maximum tensor dimensions */
constexpr size_t MAX_TENSOR_DIMS = 8;

/** Default timeout for engine invocations (ms) */
constexpr uint32_t DEFAULT_TIMEOUT_MS = 5000;

// =============================================================================
// Enumerations
// =============================================================================

/**
 * @brief ML Engine types
 */
enum class EngineType : uint8_t {
    /** Token embedding lookup and projection */
    EMBEDDING = 0x01,
    
    /** Symbolic reasoning (OpenCog AtomSpace integration) */
    SYMBOLIC_REASONING = 0x02,
    
    /** Graph Neural Network */
    GRAPH_NEURAL_NET = 0x03,
    
    /** Reinforcement Learning agent */
    RL_AGENT = 0x04,
    
    /** Draft model for speculative decoding */
    DRAFT_MODEL = 0x05,
    
    /** Knowledge graph query engine */
    KNOWLEDGE_GRAPH = 0x06,
    
    /** Retrieval-Augmented Generation */
    RAG_RETRIEVER = 0x07,
    
    /** Custom user-defined engine */
    CUSTOM = 0xFF
};

/**
 * @brief Isolate membrane type for the engine
 */
enum class MembraneType : uint8_t {
    /** Inner membrane - most restricted, highest security */
    INNER = 0,
    
    /** Trans membrane - intermediate access */
    TRANS = 1,
    
    /** Outer membrane - least restricted */
    OUTER = 2
};

/**
 * @brief Engine health status
 */
enum class EngineHealth : uint8_t {
    HEALTHY = 0,
    WARMING_UP = 1,
    DEGRADED = 2,
    OVERLOADED = 3,
    ERROR = 4,
    OFFLINE = 5
};

/**
 * @brief Tensor data type
 */
enum class TensorDType : uint8_t {
    FLOAT32 = 0,
    FLOAT16 = 1,
    BFLOAT16 = 2,
    INT32 = 3,
    INT64 = 4,
    INT8 = 5,
    UINT8 = 6,
    BOOL = 7
};

// =============================================================================
// Data Structures
// =============================================================================

/**
 * @brief Tensor shape descriptor
 */
struct TensorShape {
    size_t dims[MAX_TENSOR_DIMS];
    size_t ndims;
    
    TensorShape() : ndims(0) {
        for (size_t i = 0; i < MAX_TENSOR_DIMS; ++i) dims[i] = 0;
    }
    
    TensorShape(std::initializer_list<size_t> shape) : ndims(shape.size()) {
        size_t i = 0;
        for (auto d : shape) {
            if (i < MAX_TENSOR_DIMS) dims[i++] = d;
        }
        for (; i < MAX_TENSOR_DIMS; ++i) dims[i] = 0;
    }
    
    size_t numel() const {
        size_t n = 1;
        for (size_t i = 0; i < ndims; ++i) n *= dims[i];
        return n;
    }
};

/**
 * @brief Tensor metadata
 */
struct TensorMeta {
    TensorShape shape;
    TensorDType dtype;
    std::string name;
    bool is_contiguous;
    size_t byte_size;
};

/**
 * @brief ML Engine configuration
 */
struct EngineConfig {
    /** Unique engine identifier */
    std::string engine_id;
    
    /** Human-readable name */
    std::string name;
    
    /** Engine type */
    EngineType type;
    
    /** Membrane type for isolation */
    MembraneType membrane;
    
    /** Path to model weights or configuration */
    std::string model_path;
    
    /** Maximum batch size */
    size_t max_batch_size;
    
    /** Maximum sequence length (if applicable) */
    size_t max_seq_length;
    
    /** Number of CPU threads to allocate */
    size_t num_threads;
    
    /** Memory limit in bytes */
    size_t memory_limit_bytes;
    
    /** Enable GPU acceleration (if available) */
    bool use_gpu;
    
    /** GPU device ID (if use_gpu is true) */
    int gpu_device_id;
    
    /** Custom parameters (JSON string) */
    std::string custom_params;
};

/**
 * @brief Engine runtime status
 */
struct EngineStatus {
    std::string engine_id;
    EngineHealth health;
    size_t pending_requests;
    size_t completed_requests;
    size_t failed_requests;
    double avg_latency_ms;
    double p99_latency_ms;
    size_t memory_used_bytes;
    double cpu_utilization;
    double gpu_utilization;
    uint64_t uptime_ms;
};

/**
 * @brief Input specification for engine invocation
 */
struct EngineInput {
    /** Input tensors */
    std::vector<TensorMeta> tensor_metas;
    std::vector<const void*> tensor_data;
    
    /** Optional string inputs (e.g., for RAG queries) */
    std::vector<std::string> string_inputs;
    
    /** Optional key-value parameters */
    std::vector<std::pair<std::string, std::string>> params;
};

/**
 * @brief Output from engine invocation
 */
struct EngineOutput {
    /** Output tensors */
    std::vector<TensorMeta> tensor_metas;
    std::vector<std::shared_ptr<TensorBuffer>> tensor_buffers;
    
    /** Optional string outputs */
    std::vector<std::string> string_outputs;
    
    /** Execution metadata */
    double execution_time_ms;
    bool success;
    std::string error_message;
};

// =============================================================================
// Tensor Buffer
// =============================================================================

/**
 * @brief Reference-counted tensor buffer for zero-copy data transfer
 */
class TensorBuffer {
public:
    TensorBuffer(size_t size, TensorDType dtype);
    ~TensorBuffer();
    
    /** Get raw data pointer */
    void* data();
    const void* data() const;
    
    /** Get buffer size in bytes */
    size_t size() const;
    
    /** Get data type */
    TensorDType dtype() const;
    
    /** Copy data into buffer */
    void copy_from(const void* src, size_t bytes);
    
    /** Copy data from buffer */
    void copy_to(void* dst, size_t bytes) const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// ML Engine Base Class
// =============================================================================

/**
 * @brief Abstract base class for ML Engines
 * 
 * Implement this class to create custom ML Engines that can be
 * registered with the vNPU and invoked from the IR scheduler.
 */
class MLEngine {
public:
    MLEngine(const EngineConfig& config);
    virtual ~MLEngine();
    
    // -------------------------------------------------------------------------
    // Lifecycle
    // -------------------------------------------------------------------------
    
    /**
     * @brief Initialize the engine
     * 
     * Called once when the engine is first loaded. Use this to
     * load model weights, allocate memory, etc.
     * 
     * @return true if initialization successful
     */
    virtual bool initialize() = 0;
    
    /**
     * @brief Warm up the engine
     * 
     * Called after initialization to perform any warm-up operations
     * (e.g., running a dummy inference to populate caches).
     */
    virtual void warmup() {}
    
    /**
     * @brief Shutdown the engine
     * 
     * Called when the engine is being unloaded. Clean up resources.
     */
    virtual void shutdown() = 0;
    
    // -------------------------------------------------------------------------
    // Inference
    // -------------------------------------------------------------------------
    
    /**
     * @brief Invoke the engine with input data
     * 
     * This is the main entry point for engine execution. The input
     * contains tensors and optional parameters, and the output
     * contains the result tensors.
     * 
     * @param input Input specification
     * @return Output from the engine
     */
    virtual EngineOutput invoke(const EngineInput& input) = 0;
    
    /**
     * @brief Check if the engine supports batched invocation
     */
    virtual bool supports_batching() const { return false; }
    
    /**
     * @brief Invoke the engine with a batch of inputs
     * 
     * Default implementation calls invoke() for each input.
     */
    virtual std::vector<EngineOutput> invoke_batch(
        const std::vector<EngineInput>& inputs);
    
    // -------------------------------------------------------------------------
    // Status
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get current engine status
     */
    EngineStatus get_status() const;
    
    /**
     * @brief Get engine configuration
     */
    const EngineConfig& get_config() const;
    
    /**
     * @brief Get engine ID
     */
    const std::string& get_id() const;
    
    /**
     * @brief Check if engine is healthy
     */
    bool is_healthy() const;
    
protected:
    /**
     * @brief Update engine health status
     */
    void set_health(EngineHealth health);
    
    /**
     * @brief Log a message from the engine
     */
    void log(const std::string& message);
    
    /**
     * @brief Report an error
     */
    void report_error(const std::string& error);
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Built-in Engine Implementations
// =============================================================================

/**
 * @brief Embedding lookup engine
 * 
 * Provides fast token embedding lookup and projection, offloading
 * this common operation from the main GPU.
 */
class EmbeddingEngine : public MLEngine {
public:
    EmbeddingEngine(const EngineConfig& config);
    ~EmbeddingEngine() override;
    
    bool initialize() override;
    void shutdown() override;
    EngineOutput invoke(const EngineInput& input) override;
    bool supports_batching() const override { return true; }
    
    /**
     * @brief Load embedding weights from file
     */
    bool load_embeddings(const std::string& path);
    
    /**
     * @brief Get embedding dimension
     */
    size_t get_embedding_dim() const;
    
    /**
     * @brief Get vocabulary size
     */
    size_t get_vocab_size() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Symbolic reasoning engine (OpenCog integration)
 * 
 * Provides symbolic reasoning capabilities through integration
 * with the OpenCog AtomSpace and PLN (Probabilistic Logic Networks).
 */
class SymbolicReasoningEngine : public MLEngine {
public:
    SymbolicReasoningEngine(const EngineConfig& config);
    ~SymbolicReasoningEngine() override;
    
    bool initialize() override;
    void shutdown() override;
    EngineOutput invoke(const EngineInput& input) override;
    
    /**
     * @brief Query the AtomSpace
     * @param query Query in Atomese format
     * @return Query results
     */
    std::vector<std::string> query_atomspace(const std::string& query);
    
    /**
     * @brief Add atoms to the AtomSpace
     */
    bool add_atoms(const std::string& atoms);
    
    /**
     * @brief Run PLN inference
     */
    std::string run_pln_inference(const std::string& target);
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Graph Neural Network engine
 */
class GNNEngine : public MLEngine {
public:
    GNNEngine(const EngineConfig& config);
    ~GNNEngine() override;
    
    bool initialize() override;
    void shutdown() override;
    EngineOutput invoke(const EngineInput& input) override;
    bool supports_batching() const override { return true; }
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

/**
 * @brief Draft model engine for speculative decoding
 */
class DraftModelEngine : public MLEngine {
public:
    DraftModelEngine(const EngineConfig& config);
    ~DraftModelEngine() override;
    
    bool initialize() override;
    void shutdown() override;
    EngineOutput invoke(const EngineInput& input) override;
    bool supports_batching() const override { return true; }
    
    /**
     * @brief Generate draft tokens
     * @param input_ids Input token IDs
     * @param num_tokens Number of tokens to generate
     * @return Generated token IDs and logits
     */
    std::pair<std::vector<uint32_t>, std::vector<float>> generate_draft(
        const std::vector<uint32_t>& input_ids,
        size_t num_tokens
    );
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// ML Engine Registry
// =============================================================================

/**
 * @brief Registry for managing ML Engines
 * 
 * The registry maintains a collection of ML Engines and provides
 * lookup and lifecycle management services.
 */
class MLEngineRegistry {
public:
    /**
     * @brief Get the singleton instance
     */
    static MLEngineRegistry& instance();
    
    /**
     * @brief Register an engine
     * @param engine Engine to register
     * @return true if registration successful
     */
    bool register_engine(std::shared_ptr<MLEngine> engine);
    
    /**
     * @brief Unregister an engine
     * @param engine_id Engine ID to unregister
     */
    void unregister_engine(const std::string& engine_id);
    
    /**
     * @brief Get an engine by ID
     * @param engine_id Engine ID
     * @return Engine pointer, or nullptr if not found
     */
    std::shared_ptr<MLEngine> get_engine(const std::string& engine_id);
    
    /**
     * @brief Get all registered engines
     */
    std::vector<std::shared_ptr<MLEngine>> get_all_engines();
    
    /**
     * @brief Get engines by type
     */
    std::vector<std::shared_ptr<MLEngine>> get_engines_by_type(EngineType type);
    
    /**
     * @brief Check if an engine is registered
     */
    bool has_engine(const std::string& engine_id) const;
    
    /**
     * @brief Initialize all registered engines
     */
    bool initialize_all();
    
    /**
     * @brief Shutdown all registered engines
     */
    void shutdown_all();
    
    /**
     * @brief Get status of all engines
     */
    std::vector<EngineStatus> get_all_status();
    
private:
    MLEngineRegistry();
    ~MLEngineRegistry();
    
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Dis VM Integration
// =============================================================================

/**
 * @brief Register ML Engine module with Dis VM
 * 
 * Exposes ML Engine functionality through the Limbo/Dis interface,
 * allowing engines to be invoked from IR programs.
 */
bool register_mle_dis_module();

/**
 * @brief Unregister ML Engine module from Dis VM
 */
void unregister_mle_dis_module();

/**
 * @brief Create an Isolate for an ML Engine
 * 
 * Creates a new Isolate with the specified membrane type and
 * binds the engine to it.
 * 
 * @param engine Engine to bind
 * @param membrane Membrane type for isolation
 * @return Isolate ID, or 0 if creation failed
 */
uint64_t create_engine_isolate(
    std::shared_ptr<MLEngine> engine,
    MembraneType membrane
);

/**
 * @brief Destroy an engine Isolate
 */
void destroy_engine_isolate(uint64_t isolate_id);

// =============================================================================
// Port Communication
// =============================================================================

/**
 * @brief Port types for engine communication
 */
enum class PortType : uint8_t {
    INPUT = 0,
    OUTPUT = 1,
    CONTROL = 2,
    STATUS = 3
};

/**
 * @brief Create a port for engine communication
 * 
 * @param engine_id Engine ID
 * @param port_type Type of port
 * @param port_name Port name
 * @return Port ID, or 0 if creation failed
 */
uint64_t create_engine_port(
    const std::string& engine_id,
    PortType port_type,
    const std::string& port_name
);

/**
 * @brief Send data to an engine port
 */
bool send_to_port(uint64_t port_id, const void* data, size_t size);

/**
 * @brief Receive data from an engine port
 */
bool receive_from_port(uint64_t port_id, void* buffer, size_t* size);

} // namespace mle
} // namespace vnpu

#endif // VNPU_ML_ENGINE_H
