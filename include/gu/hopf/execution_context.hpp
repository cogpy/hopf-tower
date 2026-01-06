/**
 * @file execution_context.hpp
 * @brief Nested Shell Execution Contexts for Daemon Hierarchy
 */

#ifndef GU_HOPF_EXECUTION_CONTEXT_HPP
#define GU_HOPF_EXECUTION_CONTEXT_HPP

#include <string>
#include <vector>
#include <memory>
#include <unordered_map>

namespace gu {
namespace hopf {

// =============================================================================
// Execution Context Shell
// =============================================================================

/**
 * @brief Defines a nested shell for execution context, following the
 *        `(((glo)) (org) pro loc)` pattern.
 */
class ExecutionContext {
public:
    /**
     * @brief Construct a root context
     * @param name Name of the context (e.g., "global")
     */
    ExecutionContext(const std::string& name)
        : name_(name), parent_(nullptr) {}
    
    /**
     * @brief Construct a nested context
     * @param parent Pointer to the parent context
     * @param name Name of this context (e.g., "project_alpha")
     */
    ExecutionContext(ExecutionContext* parent, const std::string& name)
        : name_(name), parent_(parent) {}
    
    /**
     * @brief Get the full path of the context (e.g., "/global/org/pro/local")
     */
    std::string get_full_path() const {
        if (parent_) {
            return parent_->get_full_path() + "/" + name_;
        } else {
            return "/" + name_;
        }
    }
    
    /**
     * @brief Get the nesting level (root is 0)
     */
    int get_level() const {
        if (parent_) {
            return parent_->get_level() + 1;
        }
        return 0;
    }
    
    /**
     * @brief Get a value from this context or its parents
     */
    template<typename T>
    T get(const std::string& key) const {
        if (properties_.count(key)) {
            try {
                return std::any_cast<T>(properties_.at(key));
            } catch (const std::bad_any_cast& e) {
                // Handle type mismatch
                return T{};
            }
        } else if (parent_) {
            return parent_->get<T>(key);
        } else {
            return T{};
        }
    }
    
    /**
     * @brief Set a value in this context
     */
    template<typename T>
    void set(const std::string& key, const T& value) {
        properties_[key] = value;
    }
    
    /**
     * @brief Get the parent context
     */
    ExecutionContext* get_parent() const { return parent_; }
    
private:
    std::string name_;
    ExecutionContext* parent_;
    std::unordered_map<std::string, std::any> properties_;
};

// =============================================================================
// Context Factory for Daemon Hierarchy
// =============================================================================

/**
 * @brief Creates the 4-level nested shell structure
 */
class ContextFactory {
public:
    ContextFactory() {
        // Create the root "global" context
        global_context_ = std::make_unique<ExecutionContext>("glo");
    }
    
    /**
     * @brief Create a full `loc -> pro -> org -> glo` context stack
     */
    std::unique_ptr<ExecutionContext> create_local_context(
        const std::string& org_name,
        const std::string& pro_name,
        const std::string& loc_name) {
        
        // Find or create org context
        ExecutionContext* org_ctx = find_or_create_child(global_context_.get(), org_name);
        
        // Find or create project context
        ExecutionContext* pro_ctx = find_or_create_child(org_ctx, pro_name);
        
        // Create local context
        return std::make_unique<ExecutionContext>(pro_ctx, loc_name);
    }
    
    ExecutionContext* get_global_context() { return global_context_.get(); }
    
private:
    std::unique_ptr<ExecutionContext> global_context_;
    std::vector<std::unique_ptr<ExecutionContext>> managed_contexts_;
    
    ExecutionContext* find_or_create_child(ExecutionContext* parent, const std::string& name) {
        // In a real system, this would search existing children
        // For this example, we just create a new one
        auto child = std::make_unique<ExecutionContext>(parent, name);
        auto* ptr = child.get();
        managed_contexts_.push_back(std::move(child));
        return ptr;
    }
};

} // namespace hopf
} // namespace gu

#endif // GU_HOPF_EXECUTION_CONTEXT_HPP
