/**
 * @file vnpu_tensor_circuit.h
 * @brief vNPU Neuro-Symbolic Tensor Circuit Abstraction
 * 
 * This header defines the tensor circuit abstraction that unifies neural
 * and symbolic computation within the vNPU framework. The circuit model
 * provides a graph-based representation of computation that can be
 * compiled, optimized, and executed across the heterogeneous compute fabric.
 * 
 * The design integrates:
 * - ATen/PyTorch tensor semantics for neural computation
 * - OpenCog AtomSpace concepts for symbolic reasoning
 * - Plan 9/Inferno distributed execution model
 * 
 * The circuit follows the tetradic/tetrahedral structure of System 5,
 * with 4 tensor bundles containing triadic systems of dyadic edges.
 * 
 * @author Manus AI
 * @date January 6, 2026
 */

#ifndef VNPU_TENSOR_CIRCUIT_H
#define VNPU_TENSOR_CIRCUIT_H

#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>
#include <string>
#include <functional>
#include <variant>
#include <optional>
#include <unordered_map>

#include "vnpu_scheduler.h"
#include "vnpu_ml_engine.h"

namespace vnpu {
namespace circuit {

// =============================================================================
// Forward Declarations
// =============================================================================

class TensorCircuit;
class CircuitNode;
class CircuitEdge;
class CircuitCompiler;
class CircuitExecutor;

// =============================================================================
// Constants
// =============================================================================

/** Maximum nodes per circuit */
constexpr size_t MAX_CIRCUIT_NODES = 65536;

/** Maximum edges per circuit */
constexpr size_t MAX_CIRCUIT_EDGES = 262144;

/** Number of tensor bundles (tetradic) */
constexpr size_t NUM_TENSOR_BUNDLES = 4;

/** Dyadic edges per bundle (triadic) */
constexpr size_t DYADIC_EDGES_PER_BUNDLE = 3;

/** Total dyadic edges (shared across bundles) */
constexpr size_t TOTAL_DYADIC_EDGES = 6;

// =============================================================================
// Enumerations
// =============================================================================

/**
 * @brief Node types in the tensor circuit
 */
enum class NodeType : uint8_t {
    // --- Neural Operations ---
    /** Input tensor placeholder */
    INPUT = 0x00,
    
    /** Output tensor */
    OUTPUT = 0x01,
    
    /** Constant tensor */
    CONSTANT = 0x02,
    
    /** Matrix multiplication */
    MATMUL = 0x10,
    
    /** Element-wise addition */
    ADD = 0x11,
    
    /** Element-wise multiplication */
    MUL = 0x12,
    
    /** Softmax activation */
    SOFTMAX = 0x13,
    
    /** Layer normalization */
    LAYERNORM = 0x14,
    
    /** GELU activation */
    GELU = 0x15,
    
    /** Attention mechanism */
    ATTENTION = 0x16,
    
    /** Convolution */
    CONV = 0x17,
    
    /** Pooling */
    POOL = 0x18,
    
    /** Reshape/view */
    RESHAPE = 0x19,
    
    /** Transpose */
    TRANSPOSE = 0x1A,
    
    /** Concatenation */
    CONCAT = 0x1B,
    
    /** Split */
    SPLIT = 0x1C,
    
    /** Embedding lookup */
    EMBEDDING = 0x1D,
    
    // --- Symbolic Operations ---
    /** AtomSpace query */
    ATOMSPACE_QUERY = 0x40,
    
    /** AtomSpace insert */
    ATOMSPACE_INSERT = 0x41,
    
    /** Pattern matching */
    PATTERN_MATCH = 0x42,
    
    /** Unification */
    UNIFY = 0x43,
    
    /** PLN inference step */
    PLN_INFER = 0x44,
    
    /** MOSES learning step */
    MOSES_LEARN = 0x45,
    
    /** Attention value update */
    ATTENTION_VALUE = 0x46,
    
    /** Truth value computation */
    TRUTH_VALUE = 0x47,
    
    // --- Hybrid Operations ---
    /** Neural-to-symbolic conversion */
    NEURAL_TO_SYMBOLIC = 0x60,
    
    /** Symbolic-to-neural conversion */
    SYMBOLIC_TO_NEURAL = 0x61,
    
    /** Differentiable reasoning */
    DIFF_REASONING = 0x62,
    
    /** Knowledge graph embedding */
    KG_EMBED = 0x63,
    
    /** Graph neural network */
    GNN = 0x64,
    
    // --- Control Flow ---
    /** Conditional branch */
    COND = 0x80,
    
    /** Loop */
    LOOP = 0x81,
    
    /** Parallel fork */
    FORK = 0x82,
    
    /** Parallel join */
    JOIN = 0x83,
    
    /** ML Engine invocation */
    MLE_INVOKE = 0x84,
    
    /** ASIC kernel invocation */
    ASIC_INVOKE = 0x85,
    
    // --- Memory Operations ---
    /** KV cache read */
    KV_CACHE_READ = 0xA0,
    
    /** KV cache write */
    KV_CACHE_WRITE = 0xA1,
    
    /** Checkpoint save */
    CHECKPOINT_SAVE = 0xA2,
    
    /** Checkpoint restore */
    CHECKPOINT_RESTORE = 0xA3,
    
    /** Custom operation */
    CUSTOM = 0xFF
};

/**
 * @brief Edge types (dyadic relationships)
 */
enum class EdgeType : uint8_t {
    /** Data dependency (tensor flows from source to target) */
    DATA = 0,
    
    /** Control dependency (execution order) */
    CONTROL = 1,
    
    /** Gradient flow (for backpropagation) */
    GRADIENT = 2,
    
    /** Symbolic link (AtomSpace relationship) */
    SYMBOLIC = 3,
    
    /** Memory alias (shared buffer) */
    ALIAS = 4,
    
    /** Attention link (attention weight) */
    ATTENTION = 5
};

/**
 * @brief Tensor bundle types (tetradic vertices)
 */
enum class BundleType : uint8_t {
    /** Perception bundle (input processing) */
    PERCEPTION = 0,
    
    /** Action bundle (output generation) */
    ACTION = 1,
    
    /** Memory bundle (state maintenance) */
    MEMORY = 2,
    
    /** Reasoning bundle (inference) */
    REASONING = 3
};

/**
 * @brief Circuit execution mode
 */
enum class ExecutionMode : uint8_t {
    /** Eager execution (immediate) */
    EAGER = 0,
    
    /** Lazy execution (deferred) */
    LAZY = 1,
    
    /** Compiled execution (optimized) */
    COMPILED = 2,
    
    /** Distributed execution (across cells) */
    DISTRIBUTED = 3
};

// =============================================================================
// Data Structures
// =============================================================================

/**
 * @brief Tensor descriptor
 */
struct TensorDesc {
    std::string name;
    mle::TensorShape shape;
    mle::TensorDType dtype;
    bool requires_grad;
    std::optional<scheduler::Domain> preferred_domain;
};

/**
 * @brief Node attributes
 */
struct NodeAttrs {
    /** Node name */
    std::string name;
    
    /** Node type */
    NodeType type;
    
    /** Output tensor descriptors */
    std::vector<TensorDesc> outputs;
    
    /** Operation-specific parameters */
    std::unordered_map<std::string, std::variant<
        int64_t, double, bool, std::string, std::vector<int64_t>>> params;
    
    /** Target domain hint */
    std::optional<scheduler::Domain> domain_hint;
    
    /** Energy preference */
    scheduler::EnergyPreference energy_pref;
    
    /** Latency SLA (ms) */
    double latency_sla_ms;
    
    /** For MLE_INVOKE: engine ID */
    std::string mle_engine_id;
    
    /** For ASIC_INVOKE: kernel handle */
    uint64_t asic_kernel_handle;
    
    /** Tensor bundle assignment */
    BundleType bundle;
};

/**
 * @brief Edge attributes
 */
struct EdgeAttrs {
    EdgeType type;
    size_t output_index;  // Which output of source node
    size_t input_index;   // Which input of target node
    std::string name;
};

/**
 * @brief Tetradic tensor bundle
 * 
 * Represents one of the 4 vertices of the tetrahedral structure.
 * Each bundle contains a triadic system of 3 dyadic edges.
 */
struct TensorBundle {
    BundleType type;
    std::string name;
    
    /** Nodes assigned to this bundle */
    std::vector<uint64_t> node_ids;
    
    /** Dyadic edges connecting to other bundles */
    struct DyadicEdge {
        BundleType other_bundle;
        std::vector<uint64_t> edge_ids;
    };
    DyadicEdge edges[DYADIC_EDGES_PER_BUNDLE];
    
    /** Bundle-level tensor state */
    std::vector<TensorDesc> state_tensors;
};

/**
 * @brief Circuit statistics
 */
struct CircuitStats {
    size_t num_nodes;
    size_t num_edges;
    size_t num_inputs;
    size_t num_outputs;
    size_t num_neural_ops;
    size_t num_symbolic_ops;
    size_t num_hybrid_ops;
    size_t estimated_flops;
    size_t estimated_memory_bytes;
    double estimated_latency_ms;
};

/**
 * @brief Execution result
 */
struct ExecutionResult {
    bool success;
    double latency_ms;
    double energy_wh;
    std::vector<std::shared_ptr<mle::TensorBuffer>> outputs;
    std::string error_message;
    
    /** Per-node execution times */
    std::unordered_map<uint64_t, double> node_latencies;
    
    /** Domain usage */
    std::unordered_map<scheduler::Domain, size_t> domain_usage;
};

// =============================================================================
// Circuit Node
// =============================================================================

/**
 * @brief A node in the tensor circuit graph
 */
class CircuitNode {
public:
    CircuitNode(uint64_t id, const NodeAttrs& attrs);
    ~CircuitNode();
    
    uint64_t id() const;
    const NodeAttrs& attrs() const;
    NodeAttrs& attrs();
    
    /** Get input edges */
    const std::vector<CircuitEdge*>& inputs() const;
    
    /** Get output edges */
    const std::vector<CircuitEdge*>& outputs() const;
    
    /** Add input edge */
    void add_input(CircuitEdge* edge);
    
    /** Add output edge */
    void add_output(CircuitEdge* edge);
    
    /** Check if node is ready to execute (all inputs available) */
    bool is_ready() const;
    
    /** Get tensor bundle */
    BundleType bundle() const;
    
    /** Set tensor bundle */
    void set_bundle(BundleType bundle);
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Circuit Edge
// =============================================================================

/**
 * @brief An edge in the tensor circuit graph
 */
class CircuitEdge {
public:
    CircuitEdge(uint64_t id, CircuitNode* source, CircuitNode* target,
                const EdgeAttrs& attrs);
    ~CircuitEdge();
    
    uint64_t id() const;
    const EdgeAttrs& attrs() const;
    
    CircuitNode* source() const;
    CircuitNode* target() const;
    
    /** Get the tensor flowing through this edge */
    const TensorDesc& tensor() const;
    
    /** Check if this is a dyadic edge (connects different bundles) */
    bool is_dyadic() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Tensor Circuit
// =============================================================================

/**
 * @brief A neuro-symbolic tensor circuit
 * 
 * The circuit is a directed acyclic graph (DAG) of nodes connected by edges.
 * It supports both neural operations (tensor computations) and symbolic
 * operations (AtomSpace queries, PLN inference, etc.).
 */
class TensorCircuit {
public:
    TensorCircuit(const std::string& name);
    ~TensorCircuit();
    
    // -------------------------------------------------------------------------
    // Graph Construction
    // -------------------------------------------------------------------------
    
    /**
     * @brief Add an input node
     * @param name Input name
     * @param desc Tensor descriptor
     * @return Node ID
     */
    uint64_t add_input(const std::string& name, const TensorDesc& desc);
    
    /**
     * @brief Add an output node
     * @param name Output name
     * @param source_id Source node ID
     * @param output_index Output index of source node
     * @return Node ID
     */
    uint64_t add_output(const std::string& name, uint64_t source_id,
                        size_t output_index = 0);
    
    /**
     * @brief Add an operation node
     * @param attrs Node attributes
     * @param inputs Input node IDs and output indices
     * @return Node ID
     */
    uint64_t add_node(const NodeAttrs& attrs,
                      const std::vector<std::pair<uint64_t, size_t>>& inputs);
    
    /**
     * @brief Add an edge between nodes
     * @param source_id Source node ID
     * @param target_id Target node ID
     * @param attrs Edge attributes
     * @return Edge ID
     */
    uint64_t add_edge(uint64_t source_id, uint64_t target_id,
                      const EdgeAttrs& attrs);
    
    /**
     * @brief Remove a node
     */
    void remove_node(uint64_t node_id);
    
    /**
     * @brief Remove an edge
     */
    void remove_edge(uint64_t edge_id);
    
    // -------------------------------------------------------------------------
    // Graph Access
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get node by ID
     */
    CircuitNode* get_node(uint64_t node_id);
    const CircuitNode* get_node(uint64_t node_id) const;
    
    /**
     * @brief Get edge by ID
     */
    CircuitEdge* get_edge(uint64_t edge_id);
    const CircuitEdge* get_edge(uint64_t edge_id) const;
    
    /**
     * @brief Get all nodes
     */
    std::vector<CircuitNode*> nodes();
    std::vector<const CircuitNode*> nodes() const;
    
    /**
     * @brief Get all edges
     */
    std::vector<CircuitEdge*> edges();
    std::vector<const CircuitEdge*> edges() const;
    
    /**
     * @brief Get input nodes
     */
    std::vector<CircuitNode*> inputs();
    
    /**
     * @brief Get output nodes
     */
    std::vector<CircuitNode*> outputs();
    
    /**
     * @brief Get circuit statistics
     */
    CircuitStats stats() const;
    
    // -------------------------------------------------------------------------
    // Tetradic Structure
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get tensor bundle
     */
    TensorBundle& bundle(BundleType type);
    const TensorBundle& bundle(BundleType type) const;
    
    /**
     * @brief Assign node to bundle
     */
    void assign_to_bundle(uint64_t node_id, BundleType bundle);
    
    /**
     * @brief Auto-assign nodes to bundles based on operation type
     */
    void auto_assign_bundles();
    
    /**
     * @brief Get dyadic edges between two bundles
     */
    std::vector<CircuitEdge*> get_dyadic_edges(BundleType a, BundleType b);
    
    // -------------------------------------------------------------------------
    // Subgraph Operations
    // -------------------------------------------------------------------------
    
    /**
     * @brief Extract subgraph containing specified nodes
     */
    std::unique_ptr<TensorCircuit> subgraph(
        const std::vector<uint64_t>& node_ids) const;
    
    /**
     * @brief Merge another circuit into this one
     */
    void merge(const TensorCircuit& other,
               const std::unordered_map<uint64_t, uint64_t>& node_mapping);
    
    /**
     * @brief Clone the circuit
     */
    std::unique_ptr<TensorCircuit> clone() const;
    
    // -------------------------------------------------------------------------
    // Serialization
    // -------------------------------------------------------------------------
    
    /**
     * @brief Serialize to binary format
     */
    std::vector<uint8_t> serialize() const;
    
    /**
     * @brief Deserialize from binary format
     */
    static std::unique_ptr<TensorCircuit> deserialize(
        const std::vector<uint8_t>& data);
    
    /**
     * @brief Export to DOT format for visualization
     */
    std::string to_dot() const;
    
    /**
     * @brief Export to vNPU IR
     */
    std::string to_ir() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Circuit Builder (Fluent API)
// =============================================================================

/**
 * @brief Fluent API for building tensor circuits
 */
class CircuitBuilder {
public:
    CircuitBuilder(const std::string& name);
    ~CircuitBuilder();
    
    /** Add input */
    CircuitBuilder& input(const std::string& name, const TensorDesc& desc);
    
    /** Add matmul */
    CircuitBuilder& matmul(const std::string& name,
                           const std::string& a, const std::string& b);
    
    /** Add attention */
    CircuitBuilder& attention(const std::string& name,
                              const std::string& q,
                              const std::string& k,
                              const std::string& v);
    
    /** Add layer norm */
    CircuitBuilder& layernorm(const std::string& name, const std::string& input);
    
    /** Add GELU */
    CircuitBuilder& gelu(const std::string& name, const std::string& input);
    
    /** Add softmax */
    CircuitBuilder& softmax(const std::string& name, const std::string& input);
    
    /** Add add */
    CircuitBuilder& add(const std::string& name,
                        const std::string& a, const std::string& b);
    
    /** Add embedding lookup */
    CircuitBuilder& embedding(const std::string& name,
                              const std::string& indices,
                              const std::string& table);
    
    /** Add ML Engine invocation */
    CircuitBuilder& mle_invoke(const std::string& name,
                               const std::string& engine_id,
                               const std::vector<std::string>& inputs);
    
    /** Add AtomSpace query */
    CircuitBuilder& atomspace_query(const std::string& name,
                                    const std::string& query);
    
    /** Add PLN inference */
    CircuitBuilder& pln_infer(const std::string& name,
                              const std::string& target);
    
    /** Add neural-to-symbolic conversion */
    CircuitBuilder& neural_to_symbolic(const std::string& name,
                                       const std::string& input);
    
    /** Add symbolic-to-neural conversion */
    CircuitBuilder& symbolic_to_neural(const std::string& name,
                                       const std::string& input);
    
    /** Add output */
    CircuitBuilder& output(const std::string& name, const std::string& source);
    
    /** Set domain hint for last added node */
    CircuitBuilder& domain(scheduler::Domain d);
    
    /** Set energy preference for last added node */
    CircuitBuilder& energy(scheduler::EnergyPreference pref);
    
    /** Set bundle for last added node */
    CircuitBuilder& bundle(BundleType b);
    
    /** Build the circuit */
    std::unique_ptr<TensorCircuit> build();
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Circuit Compiler
// =============================================================================

/**
 * @brief Compiler for tensor circuits
 * 
 * Transforms a circuit into an optimized execution plan.
 */
class CircuitCompiler {
public:
    CircuitCompiler();
    ~CircuitCompiler();
    
    /**
     * @brief Compilation options
     */
    struct Options {
        /** Enable operator fusion */
        bool enable_fusion;
        
        /** Enable constant folding */
        bool enable_constant_folding;
        
        /** Enable dead code elimination */
        bool enable_dce;
        
        /** Enable memory optimization */
        bool enable_memory_opt;
        
        /** Enable ASIC offloading */
        bool enable_asic_offload;
        
        /** Enable ML Engine offloading */
        bool enable_mle_offload;
        
        /** Minimum SAI for ASIC offloading */
        double min_asic_sai;
        
        /** Target latency (ms) */
        double target_latency_ms;
        
        /** Optimization level (0-3) */
        int opt_level;
    };
    
    /**
     * @brief Set compilation options
     */
    void set_options(const Options& opts);
    
    /**
     * @brief Compile a circuit
     * @param circuit Input circuit
     * @return Compiled circuit (optimized)
     */
    std::unique_ptr<TensorCircuit> compile(const TensorCircuit& circuit);
    
    /**
     * @brief Get compilation statistics
     */
    struct CompileStats {
        size_t nodes_before;
        size_t nodes_after;
        size_t edges_before;
        size_t edges_after;
        size_t fusions_applied;
        size_t constants_folded;
        size_t dead_nodes_removed;
        double estimated_speedup;
        double compile_time_ms;
    };
    CompileStats get_stats() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Circuit Executor
// =============================================================================

/**
 * @brief Executor for tensor circuits
 */
class CircuitExecutor {
public:
    /**
     * @brief Constructor
     * @param scheduler The vNPU scheduler
     */
    explicit CircuitExecutor(scheduler::Scheduler* scheduler);
    ~CircuitExecutor();
    
    /**
     * @brief Execute a circuit
     * @param circuit Circuit to execute
     * @param inputs Input tensors (name -> buffer)
     * @param mode Execution mode
     * @return Execution result
     */
    ExecutionResult execute(
        const TensorCircuit& circuit,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes,
        ExecutionMode mode = ExecutionMode::COMPILED);
    
    /**
     * @brief Execute asynchronously
     * @return Future for the result
     */
    std::future<ExecutionResult> execute_async(
        const TensorCircuit& circuit,
        const std::unordered_map<std::string, const void*>& inputs,
        const std::unordered_map<std::string, size_t>& input_sizes,
        ExecutionMode mode = ExecutionMode::COMPILED);
    
    /**
     * @brief Set solar status callback
     */
    void set_solar_callback(std::function<scheduler::SolarStatus()> callback);
    
    /**
     * @brief Get execution statistics
     */
    struct ExecutorStats {
        uint64_t total_executions;
        double total_latency_ms;
        double total_energy_wh;
        double avg_latency_ms;
        double solar_utilization;
    };
    ExecutorStats get_stats() const;
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// LLM Circuit Templates
// =============================================================================

namespace templates {

/**
 * @brief Create a transformer block circuit
 */
std::unique_ptr<TensorCircuit> transformer_block(
    const std::string& name,
    size_t hidden_size,
    size_t num_heads,
    size_t ffn_hidden_size);

/**
 * @brief Create a full transformer circuit
 */
std::unique_ptr<TensorCircuit> transformer(
    const std::string& name,
    size_t num_layers,
    size_t hidden_size,
    size_t num_heads,
    size_t ffn_hidden_size,
    size_t vocab_size);

/**
 * @brief Create a neuro-symbolic reasoning circuit
 */
std::unique_ptr<TensorCircuit> neuro_symbolic_reasoner(
    const std::string& name,
    const std::string& transformer_name,
    const std::string& atomspace_name);

/**
 * @brief Create an LLM inference circuit with ML Engine offloading
 */
std::unique_ptr<TensorCircuit> llm_inference_with_mle(
    const std::string& name,
    size_t num_layers,
    size_t hidden_size,
    size_t num_heads,
    size_t ffn_hidden_size,
    size_t vocab_size,
    const std::string& embedding_engine_id,
    const std::string& draft_engine_id);

} // namespace templates

// =============================================================================
// Dis VM Integration
// =============================================================================

/**
 * @brief Register circuit module with Dis VM
 */
bool register_circuit_dis_module();

/**
 * @brief Unregister circuit module from Dis VM
 */
void unregister_circuit_dis_module();

} // namespace circuit
} // namespace vnpu

#endif // VNPU_TENSOR_CIRCUIT_H
