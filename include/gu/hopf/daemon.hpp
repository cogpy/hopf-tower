/**
 * @file daemon.hpp
 * @brief Base classes for the Hopf Fibration Daemon Hierarchy
 */

#ifndef GU_HOPF_DAEMON_HPP
#define GU_HOPF_DAEMON_HPP

#include "../core/config.hpp"
#include "../core/tensor.hpp"
#include "execution_context.hpp"
#include <memory>
#include <string>

namespace gu {
namespace hopf {

// =============================================================================
// Daemon Hierarchy Levels
// =============================================================================

enum class DaemonLevel : uint8_t {
    SPINOR = 0,    // Spin(n) Directors
    UNITARY = 1,   // U(n) Administrators
    ORTHOGONAL = 2,// SO(n) Supervisors
    LINEAR = 3,    // GL(n) Workers
    ROOT = 255     // Root of the hierarchy
};

// =============================================================================
// Daemon Base Class
// =============================================================================

class HopfDaemon {
public:
    HopfDaemon(DaemonLevel level, const std::string& id, ExecutionContext* context)
        : level_(level), id_(id), context_(context) {}
    
    virtual ~HopfDaemon() = default;
    
    // Get daemon information
    DaemonLevel level() const { return level_; }
    const std::string& id() const { return id_; }
    ExecutionContext* context() const { return context_; }
    
    // Pure virtual methods for daemon lifecycle
    virtual void start() = 0;
    virtual void stop() = 0;
    virtual void process() = 0;
    
protected:
    DaemonLevel level_;
    std::string id_;
    ExecutionContext* context_;
};

// =============================================================================
// Templated Daemon Base for Type Safety
// =============================================================================

template<DaemonLevel L, typename State, typename Task, typename Result>
class TypedHopfDaemon : public HopfDaemon {
public:
    using StateType = State;
    using TaskType = Task;
    using ResultType = Result;
    
    TypedHopfDaemon(const std::string& id, ExecutionContext* context)
        : HopfDaemon(L, id, context) {}
    
    void start() override {
        // Default start logic
        is_running_ = true;
    }
    
    void stop() override {
        // Default stop logic
        is_running_ = false;
    }
    
    void process() override {
        // Main processing loop (would be driven by scheduler)
        if (is_running_ && has_task()) {
            auto task = get_next_task();
            auto result = handle_task(task);
            submit_result(result);
        }
    }
    
    // Type-safe task handling
    virtual ResultType handle_task(const TaskType& task) = 0;
    
protected:
    bool is_running_ = false;
    StateType current_state_;
    
    // Placeholder task queue methods
    bool has_task() { return false; }
    TaskType get_next_task() { return TaskType{}; }
    void submit_result(const ResultType& result) {}
};

} // namespace hopf
} // namespace gu

#endif // GU_HOPF_DAEMON_HPP
