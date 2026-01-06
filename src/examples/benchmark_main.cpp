/**
 * @file benchmark_main.cpp
 * @brief Benchmark Tool for Inferno LLM Inference Scheduler
 *
 * Tests throughput and latency under various load conditions,
 * simulating 1000 concurrent users across the distributed cluster.
 */

#include "../inferno_llm_scheduler.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <atomic>
#include <algorithm>

struct BenchmarkConfig {
    size_t num_requests = 1000;
    size_t concurrent_users = 100;
    size_t input_length = 128;
    size_t output_length = 256;
    bool warmup = true;
    size_t warmup_requests = 50;
};

struct BenchmarkResults {
    size_t total_requests;
    size_t successful_requests;
    size_t failed_requests;
    
    double total_time_sec;
    double requests_per_second;
    double tokens_per_second;
    
    double avg_latency_ms;
    double p50_latency_ms;
    double p95_latency_ms;
    double p99_latency_ms;
    double min_latency_ms;
    double max_latency_ms;
    
    double avg_time_to_first_token_ms;
};

class Benchmark {
public:
    Benchmark(inferno_scheduler_t scheduler, const BenchmarkConfig& config)
        : scheduler_(scheduler)
        , config_(config)
        , completed_(0)
        , failed_(0) {}

    BenchmarkResults run() {
        printf("Running benchmark...\n");
        printf("  Requests: %zu\n", config_.num_requests);
        printf("  Concurrent Users: %zu\n", config_.concurrent_users);
        printf("  Input Length: %zu tokens\n", config_.input_length);
        printf("  Output Length: %zu tokens\n", config_.output_length);
        printf("\n");
        
        /* Warmup */
        if (config_.warmup) {
            printf("Warming up with %zu requests...\n", config_.warmup_requests);
            run_requests(config_.warmup_requests, false);
            completed_ = 0;
            failed_ = 0;
            latencies_.clear();
            printf("Warmup complete.\n\n");
        }
        
        /* Main benchmark */
        printf("Starting benchmark...\n");
        auto start = std::chrono::high_resolution_clock::now();
        
        run_requests(config_.num_requests, true);
        
        auto end = std::chrono::high_resolution_clock::now();
        double elapsed_sec = std::chrono::duration<double>(end - start).count();
        
        /* Calculate results */
        BenchmarkResults results;
        results.total_requests = config_.num_requests;
        results.successful_requests = completed_;
        results.failed_requests = failed_;
        results.total_time_sec = elapsed_sec;
        results.requests_per_second = completed_ / elapsed_sec;
        results.tokens_per_second = (completed_ * config_.output_length) / elapsed_sec;
        
        /* Latency statistics */
        if (!latencies_.empty()) {
            std::sort(latencies_.begin(), latencies_.end());
            
            double sum = 0;
            for (double lat : latencies_) {
                sum += lat;
            }
            results.avg_latency_ms = sum / latencies_.size();
            
            results.min_latency_ms = latencies_.front();
            results.max_latency_ms = latencies_.back();
            results.p50_latency_ms = percentile(50);
            results.p95_latency_ms = percentile(95);
            results.p99_latency_ms = percentile(99);
        }
        
        return results;
    }

private:
    void run_requests(size_t num_requests, bool record_latency) {
        std::vector<std::thread> workers;
        std::atomic<size_t> request_counter{0};
        
        for (size_t i = 0; i < config_.concurrent_users; i++) {
            workers.emplace_back([this, num_requests, &request_counter, record_latency] {
                std::random_device rd;
                std::mt19937 gen(rd());
                std::uniform_int_distribution<uint32_t> token_dist(1, 32000);
                
                while (true) {
                    size_t req_num = request_counter++;
                    if (req_num >= num_requests) break;
                    
                    /* Create request */
                    inferno_request_t* request = inferno_request_alloc();
                    inferno_token_sequence_alloc(&request->input_tokens, config_.input_length);
                    
                    /* Fill with random tokens */
                    for (size_t j = 0; j < config_.input_length; j++) {
                        request->input_tokens.token_ids[j] = token_dist(gen);
                    }
                    request->input_tokens.length = config_.input_length;
                    
                    request->max_new_tokens = config_.output_length;
                    request->temperature = 0.7f;
                    request->top_p = 0.9f;
                    request->do_sample = true;
                    request->priority = 0;
                    
                    /* Submit and wait */
                    auto start = std::chrono::high_resolution_clock::now();
                    
                    inferno_request_id_t request_id;
                    int result = inferno_submit_request(scheduler_, request, &request_id);
                    
                    if (result == 0) {
                        inferno_response_t* response = nullptr;
                        result = inferno_wait_request(scheduler_, request_id, 30000, &response);
                        
                        auto end = std::chrono::high_resolution_clock::now();
                        double latency_ms = std::chrono::duration<double, std::milli>(end - start).count();
                        
                        if (result == 0 && response && response->success) {
                            completed_++;
                            if (record_latency) {
                                std::lock_guard<std::mutex> lock(latency_mutex_);
                                latencies_.push_back(latency_ms);
                            }
                            inferno_response_free(response);
                        } else {
                            failed_++;
                        }
                    } else {
                        failed_++;
                    }
                    
                    inferno_request_free(request);
                }
            });
        }
        
        for (auto& worker : workers) {
            worker.join();
        }
    }

    double percentile(int p) {
        if (latencies_.empty()) return 0;
        size_t idx = (latencies_.size() * p) / 100;
        if (idx >= latencies_.size()) idx = latencies_.size() - 1;
        return latencies_[idx];
    }

    inferno_scheduler_t scheduler_;
    BenchmarkConfig config_;
    std::atomic<size_t> completed_;
    std::atomic<size_t> failed_;
    std::vector<double> latencies_;
    std::mutex latency_mutex_;
};

void print_results(const BenchmarkResults& results) {
    printf("\n");
    printf("=== Benchmark Results ===\n");
    printf("\n");
    printf("Throughput:\n");
    printf("  Total Requests:     %zu\n", results.total_requests);
    printf("  Successful:         %zu\n", results.successful_requests);
    printf("  Failed:             %zu\n", results.failed_requests);
    printf("  Total Time:         %.2f sec\n", results.total_time_sec);
    printf("  Requests/sec:       %.2f\n", results.requests_per_second);
    printf("  Tokens/sec:         %.2f\n", results.tokens_per_second);
    printf("\n");
    printf("Latency:\n");
    printf("  Average:            %.2f ms\n", results.avg_latency_ms);
    printf("  P50:                %.2f ms\n", results.p50_latency_ms);
    printf("  P95:                %.2f ms\n", results.p95_latency_ms);
    printf("  P99:                %.2f ms\n", results.p99_latency_ms);
    printf("  Min:                %.2f ms\n", results.min_latency_ms);
    printf("  Max:                %.2f ms\n", results.max_latency_ms);
    printf("\n");
    printf("=========================\n");
}

int main(int argc, char* argv[]) {
    printf("Inferno LLM Benchmark Tool v1.0.0\n");
    printf("=================================\n\n");
    
    BenchmarkConfig bench_config;
    
    /* Parse arguments */
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--requests") == 0 && i + 1 < argc) {
            bench_config.num_requests = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--users") == 0 && i + 1 < argc) {
            bench_config.concurrent_users = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--input-len") == 0 && i + 1 < argc) {
            bench_config.input_length = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--output-len") == 0 && i + 1 < argc) {
            bench_config.output_length = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--no-warmup") == 0) {
            bench_config.warmup = false;
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [options]\n", argv[0]);
            printf("Options:\n");
            printf("  --requests <n>     Number of requests (default: 1000)\n");
            printf("  --users <n>        Concurrent users (default: 100)\n");
            printf("  --input-len <n>    Input sequence length (default: 128)\n");
            printf("  --output-len <n>   Output sequence length (default: 256)\n");
            printf("  --no-warmup        Skip warmup phase\n");
            printf("  --help             Show this help\n");
            return 0;
        }
    }
    
    /* Initialize scheduler */
    inferno_cluster_config_t config = inferno_config_default();
    inferno_scheduler_t scheduler = nullptr;
    
    int result = inferno_scheduler_init(&config, &scheduler);
    if (result != 0) {
        fprintf(stderr, "Failed to initialize scheduler: %d\n", result);
        return 1;
    }
    
    result = inferno_scheduler_start(scheduler);
    if (result != 0) {
        fprintf(stderr, "Failed to start scheduler: %d\n", result);
        inferno_scheduler_shutdown(scheduler);
        return 1;
    }
    
    /* Run benchmark */
    Benchmark benchmark(scheduler, bench_config);
    BenchmarkResults results = benchmark.run();
    
    /* Print results */
    print_results(results);
    
    /* Cleanup */
    inferno_scheduler_shutdown(scheduler);
    
    return 0;
}
