/**
 * @file fibration.hpp
 * @brief Hopf Fibration Container for Daemon Isolate Generation
 */

#ifndef GU_HOPF_FIBRATION_HPP
#define GU_HOPF_FIBRATION_HPP

#include "daemon.hpp"
#include "../core/tensor.hpp"
#include <memory>
#include <vector>
#include <cmath>

namespace gu {
namespace hopf {

// =============================================================================
// Quaternion (for S³ representation)
// =============================================================================

template<typename T>
struct Quaternion {
    T w, x, y, z;
    
    Quaternion(T w=1, T x=0, T y=0, T z=0) : w(w), x(x), y(y), z(z) {}
    
    // Normalize to unit quaternion (element of S³)
    void normalize() {
        T mag = std::sqrt(w*w + x*x + y*y + z*z);
        if (mag > 1e-8) {
            w /= mag; x /= mag; y /= mag; z /= mag;
        }
    }
    
    // Project to S² (stereographic projection)
    Vector<T, 2> project_to_s2() const {
        T denom = T(1) - z;
        return Vector<T, 2>{x / denom, y / denom};
    }
    
    // Get S¹ fiber phase
    T fiber_phase() const {
        return std::atan2(y, x);
    }
};

// =============================================================================
// Hopf Fibration Container
// =============================================================================

/**
 * @brief Container class that uses Hopf fibration to manage daemon states
 *        and generate service worker isolates.
 * 
 * @tparam DaemonType The type of daemon this fibration manages
 */
template<typename DaemonType>
class HopfFibration {
public:
    using StateType = typename DaemonType::StateType;
    using TaskType = typename DaemonType::TaskType;
    using ResultType = typename DaemonType::ResultType;
    
    HopfFibration(ExecutionContext* parent_context)
        : parent_context_(parent_context) {}
    
    /**
     * @brief Create a new daemon isolate
     * @param id Unique ID for the new daemon
     * @return A shared pointer to the new daemon
     */
    std::shared_ptr<DaemonType> create_isolate(const std::string& id) {
        // Create a new execution context for the isolate
        auto isolate_context = std::make_unique<ExecutionContext>(parent_context_, id);
        
        // Create the daemon instance
        auto daemon = std::make_shared<DaemonType>(id, isolate_context.get());
        
        // Store the daemon and its context
        isolates_.push_back(daemon);
        contexts_.push_back(std::move(isolate_context));
        
        // Initialize its state on the fibration
        fibration_states_[daemon.get()] = Quaternion<float>();
        
        return daemon;
    }
    
    /**
     * @brief Update the state of a daemon on the fibration
     * @param daemon The daemon to update
     * @param new_state The new state representation (e.g., a quaternion)
     */
    void update_state(DaemonType* daemon, const Quaternion<float>& new_state) {
        if (fibration_states_.count(daemon)) {
            fibration_states_[daemon] = new_state;
            fibration_states_[daemon].normalize();
        }
    }
    
    /**
     * @brief Get the projected base state (S²) for a daemon
     */
    Vector<float, 2> get_base_projection(DaemonType* daemon) const {
        if (fibration_states_.count(daemon)) {
            return fibration_states_.at(daemon).project_to_s2();
        }
        return Vector<float, 2>();
    }
    
    /**
     * @brief Get the fiber phase (S¹) for a daemon
     */
    float get_fiber_phase(DaemonType* daemon) const {
        if (fibration_states_.count(daemon)) {
            return fibration_states_.at(daemon).fiber_phase();
        }
        return 0.0f;
    }
    
    /**
     * @brief Get all managed isolates
     */
    const std::vector<std::shared_ptr<DaemonType>>& get_isolates() const {
        return isolates_;
    }
    
private:
    ExecutionContext* parent_context_;
    std::vector<std::shared_ptr<DaemonType>> isolates_;
    std::vector<std::unique_ptr<ExecutionContext>> contexts_;
    std::unordered_map<DaemonType*, Quaternion<float>> fibration_states_;
};

} // namespace hopf
} // namespace gu

#endif // GU_HOPF_FIBRATION_HPP
