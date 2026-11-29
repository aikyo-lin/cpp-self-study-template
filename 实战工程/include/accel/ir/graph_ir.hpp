#pragma once

#include "accel/tensor/tensor.hpp"

#include <cstddef>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace accel {

using NodeId = std::size_t;

enum class UnaryElemOp { Relu, Silu, Scale, Bias };

struct ElemStep {
    UnaryElemOp op;
    float param = 0.0f;
};

struct OpInput {
    std::string name;
};
struct OpAddNode {
    NodeId lhs;
    NodeId rhs;
};
struct OpMulNode {
    NodeId lhs;
    NodeId rhs;
};
struct OpUnaryNode {
    NodeId src;
    UnaryElemOp op;
    float param = 0.0f;
};
struct OpMatMulNode {
    NodeId lhs;
    NodeId rhs;
};
struct OpSumNode {
    NodeId src;
};
struct OpFusedChain {
    NodeId src;
    std::vector<ElemStep> steps;
};

using OpPayload = std::variant<OpInput, OpAddNode, OpMulNode, OpUnaryNode, OpMatMulNode,
                               OpSumNode, OpFusedChain>;

struct IRNode {
    NodeId id = 0;
    std::vector<std::size_t> shape;
    OpPayload payload;
    bool dead = false;
};

struct FusionStats {
    std::size_t nodes_before = 0;
    std::size_t nodes_after = 0;
    std::size_t fused_chains = 0;
    std::size_t dram_bytes_before = 0;
    std::size_t dram_bytes_after = 0;
};

struct MemoryPlan {
    std::vector<std::size_t> node_offsets; // byte offset in shared arena per NodeId
    std::size_t naive_total_bytes = 0;
    std::size_t planned_peak_bytes = 0;
};

// Index-based Arena DAG (zero shared_ptr reference cycles, cache-friendly contiguous storage).
class Graph {
  public:
    NodeId add_input(std::string name, std::vector<std::size_t> shape);
    NodeId add_add(NodeId lhs, NodeId rhs);
    NodeId add_mul(NodeId lhs, NodeId rhs);
    NodeId add_unary(NodeId src, UnaryElemOp op, float param = 0.0f);
    NodeId add_matmul(NodeId lhs, NodeId rhs);
    NodeId add_sum(NodeId src);

    const std::vector<IRNode> &nodes() const noexcept { return nodes_; }
    std::vector<IRNode> &mutable_nodes() noexcept { return nodes_; }
    std::size_t num_nodes() const noexcept { return nodes_.size(); }
    std::vector<NodeId> input_ids() const;
    std::vector<NodeId> node_inputs(NodeId id) const;

    // Evaluates graph forward values (returns tensor per NodeId)
    std::vector<Tensor> forward(std::span<const Tensor> inputs, NodeId output_id) const;

    // Reverse-mode autograd from scalar Sum output (returns gradient per NodeId)
    std::vector<Tensor> backward(std::span<const Tensor> inputs, NodeId scalar_output_id) const;

  private:
    std::vector<IRNode> nodes_;
};

// Fuses consecutive single-consumer UnaryElemOp chains into OpFusedChain nodes.
FusionStats run_elementwise_fusion(Graph &graph, NodeId output_id);

// Liveness analysis + greedy offset packing to reuse arena buffers for non-overlapping tensors.
MemoryPlan plan_static_memory(const Graph &graph, NodeId output_id,
                              std::size_t alignment = 64);

} // namespace accel
