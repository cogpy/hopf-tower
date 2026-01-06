/**
 * @file server_main.cpp
 * @brief Example Inferno LLM Inference Server
 *
 * Demonstrates how to set up and run the distributed inference scheduler
 * for serving 1000 concurrent users across 10 locations.
 */

#include "../inferno_llm_scheduler.h"

#include <csignal>
#include <cstdio>
#include <cstring>
#include <atomic>

static std::atomic<bool> g_running{true};

void signal_handler(int signum) {
    (void)signum;
    g_running = false;
}

void print_stats(inferno_scheduler_t scheduler) {
    inferno_scheduler_stats_t stats;
    if (inferno_get_stats(scheduler, &stats) == 0) {
        printf("\n=== Scheduler Statistics ===\n");
        printf("Total Requests:      %lu\n", stats.total_requests);
        printf("Completed Requests:  %lu\n", stats.completed_requests);
        printf("Failed Requests:     %lu\n", stats.failed_requests);
        printf("Active Requests:     %lu\n", stats.active_requests);
        printf("Avg Latency:         %.2f ms\n", stats.avg_latency_ns / 1e6);
        printf("Avg Batch Size:      %.2f\n", stats.avg_batch_size);
        
        if (stats.asic_verifications > 0) {
            printf("ASIC Verifications:  %lu\n", stats.asic_verifications);
            printf("Speculation Accept:  %.2f%%\n", stats.speculation_acceptance_rate * 100);
        }
        printf("============================\n\n");
    }
}

int main(int argc, char* argv[]) {
    printf("Inferno LLM Inference Server v1.0.0\n");
    printf("===================================\n\n");
    
    /* Parse command line arguments */
    const char* model_path = "models/llama-70b";
    int location_id = 0;
    
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--location") == 0 && i + 1 < argc) {
            location_id = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [options]\n", argv[0]);
            printf("Options:\n");
            printf("  --model <path>     Path to model weights\n");
            printf("  --location <id>    Location ID (0-9)\n");
            printf("  --help             Show this help\n");
            return 0;
        }
    }
    
    /* Setup signal handlers */
    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    
    /* Create configuration */
    printf("Configuring scheduler...\n");
    inferno_cluster_config_t config = inferno_config_default();
    config.model_path = model_path;
    
    /* Customize for this location */
    printf("Location ID: %d\n", location_id);
    printf("Pipeline Stage: %d of %d\n", 
           config.cells[location_id].pipeline_stage + 1,
           config.pipeline_parallel_size);
    
    /* Initialize scheduler */
    printf("Initializing scheduler...\n");
    inferno_scheduler_t scheduler = nullptr;
    int result = inferno_scheduler_init(&config, &scheduler);
    if (result != 0) {
        fprintf(stderr, "Failed to initialize scheduler: %d\n", result);
        return 1;
    }
    
    /* Start scheduler */
    printf("Starting scheduler...\n");
    result = inferno_scheduler_start(scheduler);
    if (result != 0) {
        fprintf(stderr, "Failed to start scheduler: %d\n", result);
        inferno_scheduler_shutdown(scheduler);
        return 1;
    }
    
    printf("\nServer running. Press Ctrl+C to stop.\n");
    printf("Listening on port %d\n\n", config.cells[location_id].inference_port);
    
    /* Main loop - print stats periodically */
    int stats_counter = 0;
    while (g_running) {
        /* Sleep for 1 second */
        for (int i = 0; i < 10 && g_running; i++) {
            usleep(100000);
        }
        
        stats_counter++;
        if (stats_counter >= 10) {  /* Every 10 seconds */
            print_stats(scheduler);
            stats_counter = 0;
        }
    }
    
    printf("\nShutting down...\n");
    
    /* Final stats */
    print_stats(scheduler);
    
    /* Cleanup */
    inferno_scheduler_shutdown(scheduler);
    
    printf("Server stopped.\n");
    return 0;
}
