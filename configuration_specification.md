# Configuration Specification: Inferno-based Distributed LLM Inference Server

**Date:** January 6, 2026
**Author:** Manus AI

## 1. Introduction

This document provides a detailed specification for all configuration parameters of the Inferno-based Distributed LLM Inference Server. The configuration is managed through the `inferno_cluster_config_t` struct, defined in `inferno_llm_scheduler.h`. This structure allows for fine-grained control over the cluster's behavior, from hardware allocation and network topology to batching strategy and memory management.

Understanding and correctly tuning these parameters is crucial for achieving optimal performance and stability for the target workload of 1,000 concurrent users.

## 2. Main Configuration Struct

The primary configuration is encapsulated in the `inferno_cluster_config_t` struct. An instance of this struct is initialized with sensible defaults by the `inferno_config_default()` function.

```c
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
```

### 2.1. General Cluster Parameters

| Parameter                | Type          | Default Value                               |
| ------------------------ | ------------- | ------------------------------------------- |
| `cell_count`             | `size_t`      | `INFERNO_MAX_LOCATIONS` (10)                |
| `model_path`             | `const char*` | `NULL` (Must be set)                        |
| `model_layers`           | `size_t`      | 0 (Inferred from model)                     |
| `hidden_size`            | `size_t`      | 0 (Inferred from model)                     |
| `num_attention_heads`    | `size_t`      | 0 (Inferred from model)                     |
| `vocab_size`             | `size_t`      | 0 (Inferred from model)                     |

**Description:**
-   `cell_count`: The total number of distributed locations (Cells) in the cluster.
-   `model_path`: The filesystem path to the directory containing the LLM model weights and configuration. This path must be accessible from all Cells.
-   `model_layers`, `hidden_size`, etc.: These parameters describe the model's architecture. While they can be set manually, the system is designed to infer them from the model's configuration files (e.g., `config.json`).

### 2.2. Parallelism Configuration

| Parameter                  | Type      | Default Value                 |
| -------------------------- | --------- | ----------------------------- |
| `pipeline_parallel_size`   | `uint8_t` | `INFERNO_MAX_LOCATIONS` (10)  |
| `tensor_parallel_size`     | `uint8_t` | 1                             |

**Description:**
-   `pipeline_parallel_size`: The number of stages the model is split into for pipeline parallelism. For this architecture, it is set to the number of locations (10), with each location handling one stage.
-   `tensor_parallel_size`: The number of GPUs to use for tensor parallelism within a single pipeline stage. Since each location has only one GPU, this is set to 1.

### 2.3. Batching Configuration

| Parameter               | Type       | Default Value                  |
| ----------------------- | ---------- | ------------------------------ |
| `max_batch_size`        | `size_t`   | `INFERNO_MAX_BATCH_SIZE` (64)  |
| `max_sequence_length`   | `size_t`   | `INFERNO_MAX_SEQUENCE_LENGTH` (8192) |
| `batch_timeout_ms`      | `uint32_t` | 50                             |

**Description:**
-   `max_batch_size`: The maximum number of user requests to group into a single batch for GPU processing. A larger batch size generally improves throughput but can increase latency.
-   `max_sequence_length`: The maximum total number of tokens (input + output) a request can handle.
-   `batch_timeout_ms`: The maximum time in milliseconds the scheduler will wait to fill a batch before sending it to the GPU. This is a critical tuning parameter to balance throughput and latency.

### 2.4. Speculative Decoding (ASIC Integration)

| Parameter                       | Type          | Default Value |
| ------------------------------- | ------------- | ------------- |
| `enable_speculative_decoding`   | `bool`        | `true`        |
| `speculation_depth`             | `size_t`      | 5             |
| `draft_model_path`              | `const char*` | `NULL`        |

**Description:**
-   `enable_speculative_decoding`: Enables or disables the use of a smaller draft model and the ASIC workers for verification. Set to `true` to leverage the Antminer S21s.
-   `speculation_depth`: The number of future tokens the draft model will generate for verification.
-   `draft_model_path`: The filesystem path to the smaller, faster draft model used for speculation.

### 2.5. Memory Configuration

| Parameter           | Type     | Default Value                     |
| ------------------- | -------- | --------------------------------- |
| `kv_cache_blocks`   | `size_t` | 2048                              |
| `block_size`        | `size_t` | `INFERNO_KV_CACHE_BLOCK_SIZE` (16) |

**Description:**
-   `kv_cache_blocks`: The total number of memory blocks to allocate for the PagedAttention KV cache. This directly impacts the number of concurrent requests the system can handle. The total KV cache size is `kv_cache_blocks * block_size`.
-   `block_size`: The size of a single block in the KV cache, in number of tokens.

### 2.6. Scheduler Configuration

| Parameter             | Type       | Default Value |
| --------------------- | ---------- | ------------- |
| `scheduler_tick_us`   | `uint32_t` | 100           |
| `enable_preemption`   | `bool`     | `true`        |

**Description:**
-   `scheduler_tick_us`: The interval in microseconds at which the main scheduling loop runs. A smaller value provides more responsive scheduling but increases CPU overhead.
-   `enable_preemption`: If `true`, the scheduler can interrupt lower-priority tasks to run higher-priority ones (e.g., a new inference request preempting a background task).

### 2.7. Monitoring Configuration

| Parameter                 | Type          | Default Value |
| ------------------------- | ------------- | ------------- |
| `enable_telemetry`        | `bool`        | `true`        |
| `telemetry_interval_ms`   | `uint32_t`    | 1000          |
| `telemetry_endpoint`      | `const char*` | `NULL`        |

**Description:**
-   `enable_telemetry`: Enables or disables the collection and reporting of metrics.
-   `telemetry_interval_ms`: The interval in milliseconds at which metrics are reported.
-   `telemetry_endpoint`: The URL of the monitoring server (e.g., a Prometheus or InfluxDB endpoint) to which metrics will be pushed.

## 3. Cell Configuration Struct

Each of the 10 locations is described by an `inferno_cell_config_t` struct, which is part of the main `inferno_cluster_config_t`.

```c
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
```

| Parameter         | Type                    | Default Value (Example for Cell 0) |
| ----------------- | ----------------------- | ---------------------------------- |
| `id`              | `inferno_location_id_t` | 0                                  |
| `name`            | `const char*`           | `NULL`                             |
| `region`          | `const char*`           | `NULL`                             |
| `ip_address`      | `const char*`           | `NULL` (Must be set)               |
| `styx_port`       | `uint16_t`              | 564                                |
| `inference_port`  | `uint16_t`              | 8080                               |
| `pipeline_stage`  | `uint8_t`               | 0                                  |
| `upstream_cell`   | `inferno_location_id_t` | `UINT32_MAX` (None)                |
| `downstream_cell` | `inferno_location_id_t` | 1                                  |

**Description:**
-   `id`: A unique identifier for the Cell (0-9).
-   `name`, `region`: Human-readable identifiers for the location.
-   `ip_address`: The network IP address of this Cell.
-   `styx_port`: The port for the Styx/9P protocol, used for inter-cell communication and management.
-   `inference_port`: The public-facing port that accepts user inference requests.
-   `pipeline_stage`: The stage of the LLM pipeline that this Cell is responsible for.
-   `upstream_cell`, `downstream_cell`: The IDs of the previous and next Cells in the pipeline, defining the data flow.

## 4. Tuning for Performance

-   **Throughput vs. Latency**: The primary trade-off is controlled by `max_batch_size` and `batch_timeout_ms`. To increase throughput, increase `max_batch_size` and `batch_timeout_ms`. To decrease latency, decrease these values.
-   **Memory Management**: The number of concurrent sequences is limited by the `kv_cache_blocks`. If you encounter out-of-memory errors, you may need to decrease this value or reduce `max_sequence_length`.
-   **Speculative Decoding**: The `speculation_depth` offers another trade-off. A higher depth can improve performance if the draft model is accurate, but can waste computation if the verification fails frequently. A depth of 3-5 is a reasonable starting point.
