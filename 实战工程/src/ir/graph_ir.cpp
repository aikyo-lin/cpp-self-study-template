#include "accel/ir/graph_ir.hpp"

namespace accel {

NodeId Graph::add_input(std::string /*name*/, std::vector<std::size_t> /*shape*/) {
    throw NotImplementedError("M05", "Graph::add_input");
}
NodeId Graph::add_add(NodeId /*lhs*/, NodeId /*rhs*/) {
    throw NotImplementedError("M05", "Graph::add_add");
}
NodeId Graph::add_mul(NodeId /*lhs*/, NodeId /*rhs*/) {
    throw NotImplementedError("M05", "Graph::add_mul");
}
NodeId Graph::add_unary(NodeId /*src*/, UnaryElemOp /*op*/, float /*param*/) {
    throw NotImplementedError("M05", "Graph::add_unary");
}
NodeId Graph::add_matmul(NodeId /*lhs*/, NodeId /*rhs*/) {
    throw NotImplementedError("M05", "Graph::add_matmul");
}
NodeId Graph::add_sum(NodeId /*src*/) {
    throw NotImplementedError("M05", "Graph::add_sum");
}

std::vector<NodeId> Graph::input_ids() const { return {}; }
std::vector<NodeId> Graph::node_inputs(NodeId /*id*/) const { return {}; }

std::vector<Tensor> Graph::forward(std::span<const Tensor> /*inputs*/,
                                   NodeId /*output_id*/) const {
    throw NotImplementedError("M05", "Graph::forward");
}

std::vector<Tensor> Graph::backward(std::span<const Tensor> /*inputs*/,
                                    NodeId /*scalar_output_id*/) const {
    throw NotImplementedError("M05", "Graph::backward");
}

FusionStats run_elementwise_fusion(Graph & /*graph*/, NodeId /*output_id*/) {
    throw NotImplementedError("M05", "run_elementwise_fusion");
}

MemoryPlan plan_static_memory(const Graph & /*graph*/, NodeId /*output_id*/,
                              std::size_t /*alignment*/) {
    throw NotImplementedError("M05", "plan_static_memory");
}

} // namespace accel
