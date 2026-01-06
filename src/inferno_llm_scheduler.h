/**
 * @file inferno_llm_scheduler.h
 * @brief Inferno-based Distributed LLM Inference Scheduler
 *
 * High-throughput inference serving for 1000 concurrent users across
 * 10 distributed locations using custom thread-routing and scheduling.
 *
 * Architecture:
 * - Integrates Dis VM threading model with HyperMind actor system
 * - vNPU membrane-based isolation (outer/trans/inner)
 * - Pipeline parallelism across 10 nodes
 * - Continuous batching with PagedAttention
 * - ASIC-accelerated speculative decoding verification
 *
 * @copyright CoGWXP-OS9 Project
 */

#ifndef INFERNO_LLM_SCHEDULER_H
#define INFERNO_LLM_SCHEDULER_H

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*===========================================================================
 * Configuration Constants
 *===========================================================================*/

#define INFERNO_MAX_LOCATIONS           10
#define INFERNO_MAX_CONCURRENT_USERS    1000
#define INFERNO_USERS_PER_LOCATION      100
#define INFERNO_MAX_BATCH_SIZE          64
#define INFERNO_MAX_SEQUENCE_LENGTH     8192
#define INFERNO_KV_CACHE_BLOCK_SIZE     16
#define INFERNO_MAX_THREADS_PER_CELL    256
#define INFERNO_MAX_ASIC_WORKERS        50

/* Hardware configuration per location */
#define INFERNO_I9_CPUS_PER_LOCATION    2
#define INFERNO_XEON_CPUS_PER_LOCATION  8
#define INFERNO_A100_GPUS_PER_LOCATION  1
#define INFERNO_S21_ASICS_PER_LOCATION  50

/*===========================================================================
 * Thread and Actor Types
 *===========================================================================*/

/**
 * Thread states following Dis VM model
 */
typedef enum {
    INFERNO_THREAD_READY = 0,
    INFERNO_THREAD_RUNNING,
    INFERNO_THREAD_BLOCKED_CHANNEL,
    INFERNO_THREAD_BLOCKED_IO,
    INFERNO_THREAD_BLOCKED_GPU,
    INFERNO_THREAD_TERMINATED
} inferno_thread_state_t;

/**
 * Actor types following HyperMind model
 */
typedef enum {
    INFERNO_ACTOR_INGRESS = 0,      /* Request ingress (i9 CPUs) */
    INFERNO_ACTOR_TOKENIZER,        /* Tokenization worker */
    INFERNO_ACTOR_ORCHESTRATOR,     /* Main scheduler (Xeon) */
    INFERNO_ACTOR_SYMBOLIC,         /* Symbolic reasoning (Dis VM) */
    INFERNO_ACTOR_GPU_WORKER,       /* GPU inference worker */
    INFERNO_ACTOR_ASIC_WORKER,      /* ASIC verification worker */
    INFERNO_ACTOR_EGRESS,           /* Response egress */
    INFERNO_ACTOR_MONITOR           /* Telemetry and monitoring */
} inferno_actor_type_t;

/**
 * Membrane types following vNPU architecture
 */
typedef enum {
    INFERNO_MEMBRANE_OUTER = 0,     /* Gateway: i9 CPUs */
    INFERNO_MEMBRANE_TRANS,         /* Orchestrator: Xeon CPUs */
    INFERNO_MEMBRANE_INNER          /* Neural Core: A100 GPU */
} inferno_membrane_t;

/**
 * Message types for inter-actor communication
 */
typedef enum {
    INFERNO_MSG_INFERENCE_REQUEST = 0,
    INFERNO_MSG_INFERENCE_RESPONSE,
    INFERNO_MSG_BATCH_READY,
    INFERNO_MSG_GPU_COMPLETE,
    INFERNO_MSG_ASIC_VERIFY,
    INFERNO_MSG_ASIC_RESULT,
    INFERNO_MSG_PIPELINE_FORWARD,
    INFERNO_MSG_PIPELINE_BACKWARD,
    INFERNO_MSG_SYNC,
    INFERNO_MSG_CHECKPOINT,
    INFERNO_MSG_SHUTDOWN
} inferno_msg_type_t;

/*===========================================================================
 * Data Structures
 *===========================================================================*/

/**
 * Unique identifiers
 */
typedef uint64_t inferno_request_id_t;
typedef uint64_t inferno_actor_id_t;
typedef uint64_t inferno_thread_id_t;
typedef uint32_t inferno_location_id_t;

/**
 * Token representation
 */
typedef struct {
    uint32_t* token_ids;
    size_t length;
    size_t capacity;
} inferno_token_sequence_t;

/**
 * Inference request
 */
typedef struct {
    inferno_request_id_t id;
    inferno_location_id_t origin_location;
    
    /* Input data */
    inferno_token_sequence_t input_tokens;
    
    /* Generation parameters */
    uint32_t max_new_tokens;
    float temperature;
    float top_p;
    uint32_t top_k;
    bool do_sample;
    
    /* Timing */
    int64_t arrival_time_ns;
    int64_t deadline_ns;
    
    /* Priority (0 = highest) */
    uint8_t priority;
    
    /* Pipeline state */
    uint8_t current_stage;
    void* kv_cache_handle;
    
    /* Speculative decoding state */
    inferno_token_sequence_t speculative_tokens;
    uint32_t speculation_depth;
} inferno_request_t;

/**
 * Inference response
 */
typedef struct {
    inferno_request_id_t request_id;
    inferno_token_sequence_t output_tokens;
    
    /* Metrics */
    int64_t total_latency_ns;
    int64_t time_to_first_token_ns;
    uint32_t tokens_generated;
    float tokens_per_second;
    
    /* Status */
    bool success;
    const char* error_message;
} inferno_response_t;

/**
 * Batch of requests for GPU processing
 */
typedef struct {
    inferno_request_t** requests;
    size_t count;
    size_t capacity;
    
    /* Batching metadata */
    size_t total_input_tokens;
    size_t total_output_tokens;
    int64_t batch_created_time_ns;
} inferno_batch_t;

/**
 * Thread context (Dis VM style)
 */
typedef struct {
    inferno_thread_id_t id;
    inferno_thread_state_t state;
    inferno_actor_type_t actor_type;
    inferno_membrane_t membrane;
    
    /* Execution state */
    void* stack;
    size_t stack_size;
    size_t stack_pointer;
    
    /* Blocking info */
    void* blocked_channel;
    bool blocked_send;
    
    /* CPU affinity */
    int cpu_core;
    
    /* Statistics */
    uint64_t instructions_executed;
    uint64_t messages_processed;
} inferno_thread_t;

/**
 * Actor context (HyperMind style)
 */
typedef struct {
    inferno_actor_id_t id;
    inferno_actor_type_t type;
    const char* name;
    inferno_membrane_t membrane;
    
    /* Message queues */
    void* high_priority_queue;
    void* normal_priority_queue;
    size_t queue_size;
    
    /* Thread pool */
    inferno_thread_t** threads;
    size_t thread_count;
    
    /* State */
    bool running;
    void* user_data;
} inferno_actor_t;

/**
 * Cell (single location) configuration
 */
typedef struct {
    inferno_location_id_t id;
    const char* name;
    const char* region;
    
    /* Network */
    const char* ip_address;
    uint16_t styx_port;
    uint16_t inference_port;
    
    /* Hardware */
    uint8_t i9_cpu_count;
    uint8_t xeon_cpu_count;
    uint8_t gpu_count;
    uint8_t asic_count;
    
    /* GPU configuration */
    int gpu_device_id;
    size_t gpu_memory_mb;
    
    /* Pipeline stage */
    uint8_t pipeline_stage;
    
    /* Peer connections */
    inferno_location_id_t upstream_cell;
    inferno_location_id_t downstream_cell;
} inferno_cell_config_t;

/**
 * Global cluster configuration
 */
typedef struct {
    /* Cells */
    inferno_cell_config_t cells[INFERNO_MAX_LOCATIONS];
    size_t cell_count;
    
    /* Model configuration */
    const char* model_path;
    size_t model_layers;
    size_t hidden_size;
    size_t num_attention_heads;
    size_t vocab_size;
    
    /* Parallelism */
    uint8_t pipeline_parallel_size;
    uint8_t tensor_parallel_size;
    
    /* Batching */
    size_t max_batch_size;
    size_t max_sequence_length;
    uint32_t batch_timeout_ms;
    
    /* Speculative decoding */
    bool enable_speculative_decoding;
    size_t speculation_depth;
    const char* draft_model_path;
    
    /* Memory */
    size_t kv_cache_blocks;
    size_t block_size;
    
    /* Scheduling */
    uint32_t scheduler_tick_us;
    bool enable_preemption;
    
    /* Monitoring */
    bool enable_telemetry;
    uint32_t telemetry_interval_ms;
    const char* telemetry_endpoint;
} inferno_cluster_config_t;

/**
 * Scheduler statistics
 */
typedef struct {
    /* Request metrics */
    uint64_t total_requests;
    uint64_t completed_requests;
    uint64_t failed_requests;
    uint64_t active_requests;
    
    /* Latency (nanoseconds) */
    int64_t avg_latency_ns;
    int64_t p50_latency_ns;
    int64_t p95_latency_ns;
    int64_t p99_latency_ns;
    
    /* Throughput */
    float requests_per_second;
    float tokens_per_second;
    
    /* GPU utilization */
    float gpu_utilization_percent;
    size_t gpu_memory_used_mb;
    
    /* Batch statistics */
    float avg_batch_size;
    uint64_t batches_processed;
    
    /* Speculative decoding */
    float speculation_acceptance_rate;
    uint64_t asic_verifications;
    
    /* Thread statistics */
    uint32_t active_threads;
    uint32_t blocked_threads;
} inferno_scheduler_stats_t;

/*===========================================================================
 * Scheduler Context
 *===========================================================================*/

typedef struct inferno_scheduler* inferno_scheduler_t;

/*===========================================================================
 * Lifecycle Functions
 *===========================================================================*/

/**
 * Create default cluster configuration
 */
inferno_cluster_config_t inferno_config_default(void);

/**
 * Initialize the scheduler
 */
int inferno_scheduler_init(
    const inferno_cluster_config_t* config,
    inferno_scheduler_t* scheduler
);

/**
 * Start the scheduler (begins accepting requests)
 */
int inferno_scheduler_start(inferno_scheduler_t scheduler);

/**
 * Stop the scheduler gracefully
 */
int inferno_scheduler_stop(inferno_scheduler_t scheduler);

/**
 * Shutdown and cleanup
 */
void inferno_scheduler_shutdown(inferno_scheduler_t scheduler);

/*===========================================================================
 * Request Handling
 *===========================================================================*/

/**
 * Submit an inference request
 */
int inferno_submit_request(
    inferno_scheduler_t scheduler,
    inferno_request_t* request,
    inferno_request_id_t* request_id
);

/**
 * Wait for a request to complete
 */
int inferno_wait_request(
    inferno_scheduler_t scheduler,
    inferno_request_id_t request_id,
    uint32_t timeout_ms,
    inferno_response_t** response
);

/**
 * Cancel a pending request
 */
int inferno_cancel_request(
    inferno_scheduler_t scheduler,
    inferno_request_id_t request_id
);

/**
 * Submit request with callback (async)
 */
typedef void (*inferno_completion_callback_t)(
    inferno_request_id_t request_id,
    inferno_response_t* response,
    void* user_data
);

int inferno_submit_request_async(
    inferno_scheduler_t scheduler,
    inferno_request_t* request,
    inferno_completion_callback_t callback,
    void* user_data,
    inferno_request_id_t* request_id
);

/*===========================================================================
 * Batch Management
 *===========================================================================*/

/**
 * Create a new batch
 */
inferno_batch_t* inferno_batch_create(size_t capacity);

/**
 * Add request to batch
 */
int inferno_batch_add(inferno_batch_t* batch, inferno_request_t* request);

/**
 * Submit batch for processing
 */
int inferno_batch_submit(
    inferno_scheduler_t scheduler,
    inferno_batch_t* batch
);

/**
 * Free batch resources
 */
void inferno_batch_free(inferno_batch_t* batch);

/*===========================================================================
 * Thread and Actor Management
 *===========================================================================*/

/**
 * Create a new actor
 */
int inferno_actor_create(
    inferno_scheduler_t scheduler,
    inferno_actor_type_t type,
    const char* name,
    inferno_membrane_t membrane,
    inferno_actor_id_t* actor_id
);

/**
 * Destroy an actor
 */
int inferno_actor_destroy(
    inferno_scheduler_t scheduler,
    inferno_actor_id_t actor_id
);

/**
 * Send message to actor
 */
int inferno_actor_send(
    inferno_scheduler_t scheduler,
    inferno_actor_id_t target,
    inferno_msg_type_t type,
    void* payload,
    size_t payload_size
);

/**
 * Spawn a new thread for an actor
 */
int inferno_thread_spawn(
    inferno_scheduler_t scheduler,
    inferno_actor_id_t actor_id,
    void (*entry_point)(void*),
    void* arg,
    inferno_thread_id_t* thread_id
);

/*===========================================================================
 * Pipeline Parallelism
 *===========================================================================*/

/**
 * Forward activations to next pipeline stage
 */
int inferno_pipeline_forward(
    inferno_scheduler_t scheduler,
    inferno_request_id_t request_id,
    void* activations,
    size_t size
);

/**
 * Receive activations from previous pipeline stage
 */
int inferno_pipeline_receive(
    inferno_scheduler_t scheduler,
    inferno_request_id_t* request_id,
    void** activations,
    size_t* size,
    uint32_t timeout_ms
);

/*===========================================================================
 * Speculative Decoding (ASIC Integration)
 *===========================================================================*/

/**
 * Submit speculative tokens for ASIC verification
 */
int inferno_speculative_verify(
    inferno_scheduler_t scheduler,
    inferno_request_id_t request_id,
    inferno_token_sequence_t* draft_tokens,
    inferno_token_sequence_t* target_tokens,
    uint32_t* accepted_count
);

/**
 * Configure ASIC workers
 */
int inferno_asic_configure(
    inferno_scheduler_t scheduler,
    size_t worker_count,
    size_t batch_size
);

/*===========================================================================
 * Monitoring and Statistics
 *===========================================================================*/

/**
 * Get current scheduler statistics
 */
int inferno_get_stats(
    inferno_scheduler_t scheduler,
    inferno_scheduler_stats_t* stats
);

/**
 * Reset statistics counters
 */
void inferno_reset_stats(inferno_scheduler_t scheduler);

/**
 * Export statistics as JSON
 */
int inferno_export_stats_json(
    inferno_scheduler_t scheduler,
    char** json_output,
    size_t* json_size
);

/*===========================================================================
 * Styx/9P Integration
 *===========================================================================*/

/**
 * Mount remote cell's namespace
 */
int inferno_mount_cell(
    inferno_scheduler_t scheduler,
    inferno_location_id_t cell_id,
    const char* mount_point
);

/**
 * Export local namespace to network
 */
int inferno_export_namespace(
    inferno_scheduler_t scheduler,
    const char* path,
    uint16_t port
);

/*===========================================================================
 * Memory Management
 *===========================================================================*/

/**
 * Allocate request structure
 */
inferno_request_t* inferno_request_alloc(void);

/**
 * Free request structure
 */
void inferno_request_free(inferno_request_t* request);

/**
 * Free response structure
 */
void inferno_response_free(inferno_response_t* response);

/**
 * Allocate token sequence
 */
int inferno_token_sequence_alloc(
    inferno_token_sequence_t* seq,
    size_t capacity
);

/**
 * Free token sequence
 */
void inferno_token_sequence_free(inferno_token_sequence_t* seq);

#ifdef __cplusplus
}
#endif

#endif /* INFERNO_LLM_SCHEDULER_H */
