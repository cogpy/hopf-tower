/**
 * @file vnpu_scheduler.h
 * @brief vNPU Unified Energy-Aware Scheduler
 * 
 * This header defines the central scheduler for the virtual NPU, which
 * orchestrates work across all compute domains (CPU, GPU, ASIC, ML Engines)
 * while optimizing for energy efficiency, latency, and throughput.
 * 
 * The scheduler implements a tetradic thread-multiplexing model based on
 * the System 5 cognitive architecture, with 4 primary scheduling threads
 * operating in complementary triadic configurations.
 * 
 * @author Manus AI
 * @date January 6, 2026
 */

#ifndef VNPU_SCHEDULER_H
#define VNPU_SCHEDULER_H

#include <cstdint>
#include <cstddef>
#include <memory>
#include <vector>
#include <string>
#include <functional>
#include <atomic>
#include <chrono>
#include <optional>

#include "vnpu_asic_hal.h"
#include "vnpu_ml_engine.h"

namespace vnpu {
namespace scheduler {

// =============================================================================
// Constants
// =============================================================================

/** Number of compute domains */
constexpr size_t NUM_DOMAINS = 4;

/** Number of scheduling threads (tetradic model) */
constexpr size_t NUM_SCHEDULER_THREADS = 4;

/** Number of triadic configurations */
constexpr size_t NUM_TRIADS = 4;

/** Steps in the cognitive scheduling loop */
constexpr size_t COGNITIVE_LOOP_STEPS = 12;

/** Maximum pending tasks per domain */
constexpr size_t MAX_PENDING_PER_DOMAIN = 4096;

// =============================================================================
// Enumerations
// =============================================================================

/**
 * @brief Compute domain identifiers
 */
enum class Domain : uint8_t {
    CPU = 0,
    GPU = 1,
    ASIC = 2,
    MLE = 3  // ML Engine
};

/**
 * @brief Task priority levels
 */
enum class Priority : uint8_t {
    CRITICAL = 0,   // System-critical, must execute immediately
    HIGH = 1,       // User-facing latency-sensitive
    NORMAL = 2,     // Standard inference tasks
    LOW = 3,        // Background/batch processing
    IDLE = 4        // Only when resources are free
};

/**
 * @brief Energy preference for task scheduling
 */
enum class EnergyPreference : uint8_t {
    /** Only execute on solar-powered resources */
    SOLAR_ONLY = 0,
    
    /** Prefer solar, but allow grid if necessary */
    SOLAR_PREFERRED = 1,
    
    /** No energy preference */
    GRID_OK = 2,
    
    /** Minimize total energy regardless of source */
    MINIMIZE_ENERGY = 3,
    
    /** Maximize performance regardless of energy */
    MAXIMIZE_PERFORMANCE = 4
};

/**
 * @brief Task state
 */
enum class TaskState : uint8_t {
    PENDING = 0,
    QUEUED = 1,
    RUNNING = 2,
    COMPLETED = 3,
    FAILED = 4,
    CANCELLED = 5
};

/**
 * @brief Scheduling policy
 */
enum class SchedulingPolicy : uint8_t {
    /** First-come, first-served */
    FCFS = 0,
    
    /** Shortest job first */
    SJF = 1,
    
    /** Priority-based */
    PRIORITY = 2,
    
    /** Round-robin across domains */
    ROUND_ROBIN = 3,
    
    /** Energy-aware (maximize solar utilization) */
    ENERGY_AWARE = 4,
    
    /** Latency-optimized */
    LATENCY_OPTIMIZED = 5,
    
    /** Throughput-optimized */
    THROUGHPUT_OPTIMIZED = 6,
    
    /** Cognitive loop (tetradic multiplexing) */
    COGNITIVE = 7
};

// =============================================================================
// Data Structures
// =============================================================================

/**
 * @brief Solar power telemetry
 */
struct SolarStatus {
    double current_power_kw;
    double max_capacity_kw;
    double availability_index;  // 0.0 to 1.0
    bool is_daylight;
    std::chrono::system_clock::time_point sunrise;
    std::chrono::system_clock::time_point sunset;
    std::chrono::system_clock::time_point timestamp;
};

/**
 * @brief Domain status
 */
struct DomainStatus {
    Domain domain;
    bool is_available;
    size_t pending_tasks;
    size_t running_tasks;
    double utilization;        // 0.0 to 1.0
    double power_watts;
    double temperature_celsius;
    uint64_t total_completed;
    uint64_t total_failed;
    double avg_latency_ms;
};

/**
 * @brief Task descriptor
 */
struct Task {
    uint64_t task_id;
    std::string name;
    
    /** Target domain (optional, scheduler may override) */
    std::optional<Domain> target_domain;
    
    /** Priority */
    Priority priority;
    
    /** Energy preference */
    EnergyPreference energy_pref;
    
    /** Latency SLA in milliseconds (0 = no SLA) */
    double latency_sla_ms;
    
    /** Estimated compute cost (in abstract units) */
    double estimated_cost;
    
    /** Estimated energy cost (in watt-hours) */
    double estimated_energy_wh;
    
    /** Dependencies (task IDs that must complete first) */
    std::vector<uint64_t> dependencies;
    
    /** Input data */
    std::vector<void*> inputs;
    std::vector<size_t> input_sizes;
    
    /** Output buffers (pre-allocated) */
    std::vector<void*> outputs;
    std::vector<size_t> output_sizes;
    
    /** For ASIC domain: compiled kernel handle */
    uint64_t asic_kernel_handle;
    
    /** For MLE domain: engine ID */
    std::string mle_engine_id;
    
    /** For GPU domain: CUDA stream (optional) */
    void* cuda_stream;
    
    /** Callback on completion */
    std::function<void(uint64_t task_id, TaskState state, double latency_ms)> on_complete;
    
    /** Creation timestamp */
    std::chrono::steady_clock::time_point created_at;
    
    /** Current state */
    TaskState state;
};

/**
 * @brief Task result
 */
struct TaskResult {
    uint64_t task_id;
    TaskState state;
    Domain executed_on;
    double latency_ms;
    double energy_wh;
    std::string error_message;
};

/**
 * @brief Scheduler configuration
 */
struct SchedulerConfig {
    /** Scheduling policy */
    SchedulingPolicy policy;
    
    /** Enable energy-aware scheduling */
    bool enable_energy_aware;
    
    /** Minimum SAI to use ASIC domain */
    double min_asic_sai;
    
    /** Enable task preemption */
    bool enable_preemption;
    
    /** Scheduler tick interval in microseconds */
    uint32_t tick_interval_us;
    
    /** Enable cognitive loop scheduling */
    bool enable_cognitive_loop;
    
    /** Number of worker threads per domain */
    size_t workers_per_domain;
    
    /** Maximum queue depth per domain */
    size_t max_queue_depth;
    
    /** Enable load balancing across domains */
    bool enable_load_balancing;
    
    /** Load balancing interval in milliseconds */
    uint32_t load_balance_interval_ms;
    
    /** Enable telemetry collection */
    bool enable_telemetry;
    
    /** Telemetry reporting interval in milliseconds */
    uint32_t telemetry_interval_ms;
};

/**
 * @brief Scheduler statistics
 */
struct SchedulerStats {
    uint64_t total_tasks_submitted;
    uint64_t total_tasks_completed;
    uint64_t total_tasks_failed;
    
    /** Per-domain statistics */
    struct DomainStats {
        uint64_t tasks_executed;
        double total_latency_ms;
        double total_energy_wh;
        double avg_latency_ms;
        double p50_latency_ms;
        double p95_latency_ms;
        double p99_latency_ms;
        double utilization;
    };
    DomainStats domain_stats[NUM_DOMAINS];
    
    /** Energy statistics */
    double total_energy_wh;
    double solar_energy_wh;
    double grid_energy_wh;
    double solar_utilization;  // solar_energy / total_energy
    
    /** Scheduling statistics */
    double avg_queue_depth;
    double avg_scheduling_latency_us;
    uint64_t preemptions;
    uint64_t load_balance_events;
    
    /** Cognitive loop statistics */
    uint64_t cognitive_loop_iterations;
    double avg_loop_latency_us;
};

// =============================================================================
// Tetradic Scheduling Model
// =============================================================================

/**
 * @brief Triadic thread configuration
 * 
 * Represents one of the 4 triadic faces of the tetradic scheduling model.
 * Each triad contains 3 of the 4 scheduling threads.
 */
struct TriadConfig {
    uint8_t triad_id;           // 0-3
    uint8_t threads[3];         // Which 3 threads are in this triad
    uint8_t excluded_thread;    // The thread NOT in this triad
    Domain primary_domain;      // Primary domain for this triad
    Domain secondary_domains[2]; // Secondary domains
};

/**
 * @brief Thread permutation for cognitive loop
 * 
 * Defines the cycling pattern through thread permutations.
 */
struct ThreadPermutation {
    uint8_t step;               // Step in the 12-step loop (0-11)
    uint8_t active_threads[2];  // Which 2 threads are active
    uint8_t phase;              // Phase (0-2, each 4 steps)
    bool is_expressive;         // Expressive (7 steps) or reflective (5 steps)
};

/**
 * @brief Cognitive loop state
 */
struct CognitiveLoopState {
    uint8_t current_step;       // 0-11
    uint8_t current_phase;      // 0-2
    TriadConfig active_triad;
    ThreadPermutation current_permutation;
    std::chrono::steady_clock::time_point last_step_time;
    uint64_t iteration_count;
};

// =============================================================================
// Scheduler Interface
// =============================================================================

/**
 * @brief vNPU Unified Scheduler
 * 
 * The central scheduler that orchestrates work across all compute domains.
 */
class Scheduler {
public:
    /**
     * @brief Constructor
     * @param config Scheduler configuration
     */
    explicit Scheduler(const SchedulerConfig& config);
    
    ~Scheduler();
    
    // -------------------------------------------------------------------------
    // Lifecycle
    // -------------------------------------------------------------------------
    
    /**
     * @brief Initialize the scheduler
     * @return true if successful
     */
    bool initialize();
    
    /**
     * @brief Start the scheduler
     */
    void start();
    
    /**
     * @brief Stop the scheduler
     * @param wait_for_pending Wait for pending tasks to complete
     */
    void stop(bool wait_for_pending = true);
    
    /**
     * @brief Check if scheduler is running
     */
    bool is_running() const;
    
    // -------------------------------------------------------------------------
    // Domain Registration
    // -------------------------------------------------------------------------
    
    /**
     * @brief Register CPU domain
     * @param num_threads Number of CPU threads available
     */
    void register_cpu_domain(size_t num_threads);
    
    /**
     * @brief Register GPU domain
     * @param device_id CUDA device ID
     * @param memory_bytes Available GPU memory
     */
    void register_gpu_domain(int device_id, size_t memory_bytes);
    
    /**
     * @brief Register ASIC domain
     * @param fabric ASIC fabric manager
     */
    void register_asic_domain(asic::hal::ASICFabricManager* fabric);
    
    /**
     * @brief Register ML Engine domain
     * @param registry ML Engine registry
     */
    void register_mle_domain(mle::MLEngineRegistry* registry);
    
    // -------------------------------------------------------------------------
    // Solar Integration
    // -------------------------------------------------------------------------
    
    /**
     * @brief Set solar status callback
     * @param callback Function that returns current solar status
     */
    void set_solar_callback(std::function<SolarStatus()> callback);
    
    /**
     * @brief Get current solar status
     */
    SolarStatus get_solar_status() const;
    
    /**
     * @brief Set minimum SAI for ASIC domain
     */
    void set_min_asic_sai(double sai);
    
    // -------------------------------------------------------------------------
    // Task Submission
    // -------------------------------------------------------------------------
    
    /**
     * @brief Submit a task for scheduling
     * @param task Task descriptor
     * @return Task ID, or 0 if submission failed
     */
    uint64_t submit(Task& task);
    
    /**
     * @brief Submit a batch of tasks
     * @param tasks Vector of task descriptors
     * @return Vector of task IDs
     */
    std::vector<uint64_t> submit_batch(std::vector<Task>& tasks);
    
    /**
     * @brief Cancel a task
     * @param task_id Task ID to cancel
     * @return true if task was cancelled
     */
    bool cancel(uint64_t task_id);
    
    /**
     * @brief Wait for a task to complete
     * @param task_id Task ID
     * @param timeout_ms Timeout in milliseconds
     * @return Task result
     */
    TaskResult wait(uint64_t task_id, uint32_t timeout_ms);
    
    /**
     * @brief Wait for multiple tasks to complete
     */
    std::vector<TaskResult> wait_all(
        const std::vector<uint64_t>& task_ids,
        uint32_t timeout_ms);
    
    // -------------------------------------------------------------------------
    // Status and Monitoring
    // -------------------------------------------------------------------------
    
    /**
     * @brief Get domain status
     */
    DomainStatus get_domain_status(Domain domain) const;
    
    /**
     * @brief Get all domain statuses
     */
    std::array<DomainStatus, NUM_DOMAINS> get_all_domain_status() const;
    
    /**
     * @brief Get scheduler statistics
     */
    SchedulerStats get_stats() const;
    
    /**
     * @brief Reset statistics
     */
    void reset_stats();
    
    /**
     * @brief Get cognitive loop state
     */
    CognitiveLoopState get_cognitive_loop_state() const;
    
    // -------------------------------------------------------------------------
    // Configuration
    // -------------------------------------------------------------------------
    
    /**
     * @brief Update scheduler configuration
     */
    void update_config(const SchedulerConfig& config);
    
    /**
     * @brief Get current configuration
     */
    SchedulerConfig get_config() const;
    
    /**
     * @brief Set scheduling policy
     */
    void set_policy(SchedulingPolicy policy);
    
    // -------------------------------------------------------------------------
    // Telemetry
    // -------------------------------------------------------------------------
    
    /**
     * @brief Register telemetry callback
     * @param callback Function called with stats at regular intervals
     */
    void register_telemetry_callback(
        std::function<void(const SchedulerStats&)> callback);
    
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// =============================================================================
// Scheduling Algorithms
// =============================================================================

namespace algorithms {

/**
 * @brief Select best domain for a task
 * 
 * @param task Task to schedule
 * @param domain_status Current status of all domains
 * @param solar_status Current solar status
 * @param policy Scheduling policy
 * @return Selected domain
 */
Domain select_domain(
    const Task& task,
    const std::array<DomainStatus, NUM_DOMAINS>& domain_status,
    const SolarStatus& solar_status,
    SchedulingPolicy policy);

/**
 * @brief Estimate task cost on a domain
 * 
 * @param task Task to estimate
 * @param domain Target domain
 * @return Estimated cost (latency in ms, energy in Wh)
 */
std::pair<double, double> estimate_cost(const Task& task, Domain domain);

/**
 * @brief Calculate task priority score
 * 
 * @param task Task to score
 * @param current_time Current timestamp
 * @return Priority score (higher = more urgent)
 */
double calculate_priority_score(
    const Task& task,
    std::chrono::steady_clock::time_point current_time);

/**
 * @brief Check if task can be preempted
 */
bool can_preempt(const Task& running, const Task& pending);

/**
 * @brief Get next cognitive loop step
 */
ThreadPermutation get_next_cognitive_step(const CognitiveLoopState& state);

/**
 * @brief Initialize tetradic triads
 * 
 * Creates the 4 triadic configurations for the tetradic scheduling model.
 */
std::array<TriadConfig, NUM_TRIADS> initialize_triads();

} // namespace algorithms

// =============================================================================
// Dis VM Integration
// =============================================================================

/**
 * @brief Register scheduler with Dis VM
 */
bool register_scheduler_dis_module(Scheduler& scheduler);

/**
 * @brief Unregister scheduler from Dis VM
 */
void unregister_scheduler_dis_module();

// =============================================================================
// Global Telemetry Shell
// =============================================================================

/**
 * @brief Global telemetry shell for scheduler
 * 
 * Implements the AGI architectural principle that all local computations
 * must take place within a global telemetry shell with persistent
 * perception of the gestalt.
 */
class TelemetryShell {
public:
    static TelemetryShell& instance();
    
    /**
     * @brief Register a scheduler with the telemetry shell
     */
    void register_scheduler(Scheduler* scheduler);
    
    /**
     * @brief Get global view of all schedulers
     */
    struct GlobalView {
        std::vector<SchedulerStats> scheduler_stats;
        SolarStatus aggregate_solar;
        double total_power_kw;
        double total_throughput_tasks_per_sec;
        uint64_t total_pending_tasks;
    };
    GlobalView get_global_view() const;
    
    /**
     * @brief Broadcast event to all schedulers
     */
    void broadcast_event(const std::string& event_type, const std::string& data);
    
    /**
     * @brief Register global event handler
     */
    void on_event(
        const std::string& event_type,
        std::function<void(const std::string&)> handler);
    
private:
    TelemetryShell();
    ~TelemetryShell();
    
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace scheduler
} // namespace vnpu

#endif // VNPU_SCHEDULER_H
