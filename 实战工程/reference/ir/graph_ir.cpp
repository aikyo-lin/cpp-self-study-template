#include "accel/ir/graph_ir.hpp"
#include "accel/core/cpu_gemm.hpp"
#include "accel/core/types.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace accel {

namespace {

inline float apply_elem_step(ElemStep step, float x) {
    switch (step.op) {
    case UnaryElemOp::Relu:
        return std::max(0.0f, x);
    case UnaryElemOp::Silu:
        return x / (1.0f + std::exp(-x));
    case UnaryElemOp::Scale:
        return x * step.param;
    case UnaryElemOp::Bias:
        return x + step.param;
    }
    throw std::invalid_argument("unknown UnaryElemOp");
}

inline float elem_step_deriv(ElemStep step, float x) {
    switch (step.op) {
    case UnaryElemOp::Relu:
        return x > 0.0f ? 1.0f : 0.0f;
    case UnaryElemOp::Silu: {
        const float sig = 1.0f / (1.0f + std::exp(-x));
        return sig * (1.0f + x * (1.0f - sig));
    }
    case UnaryElemOp::Scale:
        return step.param;
    case UnaryElemOp::Bias:
        return 1.0f;
    }
    throw std::invalid_argument("unknown UnaryElemOp");
}

template <class... Ts> struct overloaded : Ts... {
    using Ts::operator()...;
};
template <class... Ts> overloaded(Ts...) -> overloaded<Ts...>;

void check_node_id(const Graph &g, NodeId id) {
    if (id >= g.num_nodes() || g.nodes()[id].dead) {
        throw std::out_of_range("invalid or dead NodeId");
    }
}

void collect_reachable(const Graph &g, NodeId id, std::vector<bool> &visited,
                       std::vector<NodeId> &topo) {
    if (id >= g.num_nodes()) {
        throw std::out_of_range("NodeId out of range");
    }
    if (visited[id]) {
        return;
    }
    visited[id] = true;
    for (NodeId in_id : g.node_inputs(id)) {
        collect_reachable(g, in_id, visited, topo);
    }
    topo.push_back(id);
}

} // namespace

NodeId Graph::add_input(std::string name, std::vector<std::size_t> shape) {
    const NodeId id = nodes_.size();
    nodes_.push_back(IRNode{id, std::move(shape), OpInput{std::move(name)}, false});
    return id;
}

NodeId Graph::add_add(NodeId lhs, NodeId rhs) {
    check_node_id(*this, lhs);
    check_node_id(*this, rhs);
    if (nodes_[lhs].shape != nodes_[rhs].shape) {
        throw std::invalid_argument("IR add requires identical shapes");
    }
    const NodeId id = nodes_.size();
    auto shape = nodes_[lhs].shape;
    nodes_.push_back(IRNode{id, std::move(shape), OpAddNode{lhs, rhs}, false});
    return id;
}

NodeId Graph::add_mul(NodeId lhs, NodeId rhs) {
    check_node_id(*this, lhs);
    check_node_id(*this, rhs);
    if (nodes_[lhs].shape != nodes_[rhs].shape) {
        throw std::invalid_argument("IR mul requires identical shapes");
    }
    const NodeId id = nodes_.size();
    auto shape = nodes_[lhs].shape;
    nodes_.push_back(IRNode{id, std::move(shape), OpMulNode{lhs, rhs}, false});
    return id;
}

NodeId Graph::add_unary(NodeId src, UnaryElemOp op, float param) {
    check_node_id(*this, src);
    const NodeId id = nodes_.size();
    auto shape = nodes_[src].shape;
    nodes_.push_back(IRNode{id, std::move(shape), OpUnaryNode{src, op, param}, false});
    return id;
}

NodeId Graph::add_matmul(NodeId lhs, NodeId rhs) {
    check_node_id(*this, lhs);
    check_node_id(*this, rhs);
    const auto &ls = nodes_[lhs].shape;
    const auto &rs = nodes_[rhs].shape;
    if (ls.size() != 2 || rs.size() != 2 || ls[1] != rs[0]) {
        throw std::invalid_argument("IR matmul requires compatible 2D shapes");
    }
    const NodeId id = nodes_.size();
    nodes_.push_back(
        IRNode{id, {ls[0], rs[1]}, OpMatMulNode{lhs, rhs}, false});
    return id;
}

NodeId Graph::add_sum(NodeId src) {
    check_node_id(*this, src);
    const NodeId id = nodes_.size();
    nodes_.push_back(IRNode{id, {}, OpSumNode{src}, false});
    return id;
}

std::vector<NodeId> Graph::input_ids() const {
    std::vector<NodeId> ids;
    for (const auto &n : nodes_) {
        if (!n.dead && std::holds_alternative<OpInput>(n.payload)) {
            ids.push_back(n.id);
        }
    }
    return ids;
}

std::vector<NodeId> Graph::node_inputs(NodeId id) const {
    if (id >= nodes_.size()) {
        throw std::out_of_range("NodeId out of range");
    }
    return std::visit(
        overloaded{
            [](const OpInput &) -> std::vector<NodeId> { return {}; },
            [](const OpAddNode &op) -> std::vector<NodeId> { return {op.lhs, op.rhs}; },
            [](const OpMulNode &op) -> std::vector<NodeId> { return {op.lhs, op.rhs}; },
            [](const OpUnaryNode &op) -> std::vector<NodeId> { return {op.src}; },
            [](const OpMatMulNode &op) -> std::vector<NodeId> { return {op.lhs, op.rhs}; },
            [](const OpSumNode &op) -> std::vector<NodeId> { return {op.src}; },
            [](const OpFusedChain &op) -> std::vector<NodeId> { return {op.src}; },
        },
        nodes_[id].payload);
}

std::vector<Tensor> Graph::forward(std::span<const Tensor> inputs,
                                   NodeId output_id) const {
    check_node_id(*this, output_id);
    const auto in_ids = input_ids();
    if (inputs.size() != in_ids.size()) {
        throw std::invalid_argument("Graph::forward input count mismatch");
    }

    std::vector<Tensor> values(nodes_.size());
    for (std::size_t i = 0; i < in_ids.size(); ++i) {
        const NodeId nid = in_ids[i];
        const auto &expected_shape = nodes_[nid].shape;
        if (inputs[i].shape().size() != expected_shape.size() ||
            !std::equal(expected_shape.begin(), expected_shape.end(),
                        inputs[i].shape().begin())) {
            throw std::invalid_argument("Graph::forward input shape mismatch");
        }
        values[nid] = inputs[i].contiguous();
    }

    std::vector<bool> visited(nodes_.size(), false);
    std::vector<NodeId> topo;
    collect_reachable(*this, output_id, visited, topo);

    for (NodeId id : topo) {
        const auto &node = nodes_[id];
        std::visit(
            overloaded{
                [](const OpInput &) {},
                [&](const OpAddNode &op) {
                    const auto a = values[op.lhs].f32_span();
                    const auto b = values[op.rhs].f32_span();
                    std::vector<float> out(a.size());
                    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] + b[i];
                    values[id] = Tensor::from_f32(node.shape, std::move(out));
                },
                [&](const OpMulNode &op) {
                    const auto a = values[op.lhs].f32_span();
                    const auto b = values[op.rhs].f32_span();
                    std::vector<float> out(a.size());
                    for (std::size_t i = 0; i < a.size(); ++i) out[i] = a[i] * b[i];
                    values[id] = Tensor::from_f32(node.shape, std::move(out));
                },
                [&](const OpUnaryNode &op) {
                    const auto x = values[op.src].f32_span();
                    std::vector<float> out(x.size());
                    const ElemStep step{op.op, op.param};
                    for (std::size_t i = 0; i < x.size(); ++i) {
                        out[i] = apply_elem_step(step, x[i]);
                    }
                    values[id] = Tensor::from_f32(node.shape, std::move(out));
                },
                [&](const OpMatMulNode &op) {
                    const auto &a = values[op.lhs];
                    const auto &b = values[op.rhs];
                    const std::size_t m = a.dim(0);
                    const std::size_t k = a.dim(1);
                    const std::size_t n = b.dim(1);
                    std::vector<float> out(checked_mul(m, n), 0.0f);
                    gemm_packed_4x4(a.f32_span(), b.f32_span(), out, m, k, n);
                    values[id] = Tensor::from_f32(node.shape, std::move(out));
                },
                [&](const OpSumNode &op) {
                    const auto x = values[op.src].f32_span();
                    double s = 0.0;
                    for (float v : x) s += static_cast<double>(v);
                    values[id] = Tensor::from_f32({}, {static_cast<float>(s)});
                },
                [&](const OpFusedChain &op) {
                    const auto x = values[op.src].f32_span();
                    std::vector<float> out(x.size());
                    // L1-cache tiled fusion: process 1024-float (4KB) chunks so all steps
                    // stay in L1/registers while keeping the step switch outside the inner vector loop!
                    constexpr std::size_t kChunk = 1024;
                    for (std::size_t base = 0; base < x.size(); base += kChunk) {
                        const std::size_t len = std::min(kChunk, x.size() - base);
                        float *__restrict dst = out.data() + base;
                        const float *__restrict src = x.data() + base;
                        for (std::size_t i = 0; i < len; ++i) {
                            dst[i] = src[i];
                        }
                        for (const auto &step : op.steps) {
                            switch (step.op) {
                            case UnaryElemOp::Relu:
                                for (std::size_t i = 0; i < len; ++i)
                                    dst[i] = std::max(0.0f, dst[i]);
                                break;
                            case UnaryElemOp::Silu:
                                for (std::size_t i = 0; i < len; ++i)
                                    dst[i] = dst[i] / (1.0f + std::exp(-dst[i]));
                                break;
                            case UnaryElemOp::Scale: {
                                const float p = step.param;
                                for (std::size_t i = 0; i < len; ++i) dst[i] *= p;
                                break;
                            }
                            case UnaryElemOp::Bias: {
                                const float p = step.param;
                                for (std::size_t i = 0; i < len; ++i) dst[i] += p;
                                break;
                            }
                            }
                        }
                    }
                    values[id] = Tensor::from_f32(node.shape, std::move(out));
                },
            },
            node.payload);
    }
    return values;
}

std::vector<Tensor> Graph::backward(std::span<const Tensor> inputs,
                                    NodeId scalar_output_id) const {
    check_node_id(*this, scalar_output_id);
    if (!nodes_[scalar_output_id].shape.empty()) {
        throw std::invalid_argument("Graph::backward requires a scalar output node");
    }
    const auto values = forward(inputs, scalar_output_id);

    std::vector<bool> visited(nodes_.size(), false);
    std::vector<NodeId> topo;
    collect_reachable(*this, scalar_output_id, visited, topo);

    std::vector<std::vector<float>> grads(nodes_.size());
    for (NodeId id : topo) {
        grads[id].assign(compute_numel(nodes_[id].shape), 0.0f);
    }
    grads[scalar_output_id][0] = 1.0f;

    for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
        const NodeId id = *it;
        const auto &g_out = grads[id];
        std::visit(
            overloaded{
                [](const OpInput &) {},
                [&](const OpAddNode &op) {
                    auto &gl = grads[op.lhs];
                    auto &gr = grads[op.rhs];
                    for (std::size_t i = 0; i < g_out.size(); ++i) {
                        gl[i] += g_out[i];
                        gr[i] += g_out[i];
                    }
                },
                [&](const OpMulNode &op) {
                    const auto a = values[op.lhs].f32_span();
                    const auto b = values[op.rhs].f32_span();
                    auto &gl = grads[op.lhs];
                    auto &gr = grads[op.rhs];
                    for (std::size_t i = 0; i < g_out.size(); ++i) {
                        gl[i] += g_out[i] * b[i];
                        gr[i] += g_out[i] * a[i];
                    }
                },
                [&](const OpUnaryNode &op) {
                    const auto x = values[op.src].f32_span();
                    auto &gx = grads[op.src];
                    const ElemStep step{op.op, op.param};
                    for (std::size_t i = 0; i < g_out.size(); ++i) {
                        gx[i] += g_out[i] * elem_step_deriv(step, x[i]);
                    }
                },
                [&](const OpMatMulNode &op) {
                    const auto &a_t = values[op.lhs];
                    const auto &b_t = values[op.rhs];
                    const auto a = a_t.f32_span();
                    const auto b = b_t.f32_span();
                    const std::size_t m = a_t.dim(0);
                    const std::size_t k = a_t.dim(1);
                    const std::size_t n = b_t.dim(1);
                    auto &da = grads[op.lhs];
                    auto &db = grads[op.rhs];
                    for (std::size_t i = 0; i < m; ++i) {
                        for (std::size_t p = 0; p < k; ++p) {
                            const float a_ip = a[i * k + p];
                            float da_acc = 0.0f;
                            for (std::size_t j = 0; j < n; ++j) {
                                const float g = g_out[i * n + j];
                                da_acc += g * b[p * n + j];
                                db[p * n + j] += a_ip * g;
                            }
                            da[i * k + p] += da_acc;
                        }
                    }
                },
                [&](const OpSumNode &op) {
                    auto &gx = grads[op.src];
                    const float g = g_out[0];
                    for (float &v : gx) {
                        v += g;
                    }
                },
                [&](const OpFusedChain &op) {
                    const auto x = values[op.src].f32_span();
                    auto &gx = grads[op.src];
                    for (std::size_t i = 0; i < g_out.size(); ++i) {
                        float cur = x[i];
                        float local_deriv = 1.0f;
                        for (const auto &step : op.steps) {
                            local_deriv *= elem_step_deriv(step, cur);
                            cur = apply_elem_step(step, cur);
                        }
                        gx[i] += g_out[i] * local_deriv;
                    }
                },
            },
            nodes_[id].payload);
    }

    std::vector<Tensor> grad_tensors(nodes_.size());
    for (NodeId id : topo) {
        grad_tensors[id] = Tensor::from_f32(nodes_[id].shape, std::move(grads[id]));
    }
    return grad_tensors;
}

static std::size_t estimate_dram_bytes(const Graph &g, NodeId output_id) {
    std::vector<bool> visited(g.num_nodes(), false);
    std::vector<NodeId> topo;
    collect_reachable(g, output_id, visited, topo);
    std::size_t total = 0;
    for (NodeId id : topo) {
        const auto &n = g.nodes()[id];
        if (std::holds_alternative<OpInput>(n.payload)) {
            continue;
        }
        const std::size_t out_bytes = compute_numel(n.shape) * sizeof(float);
        std::size_t in_bytes = 0;
        for (NodeId in_id : g.node_inputs(id)) {
            in_bytes += compute_numel(g.nodes()[in_id].shape) * sizeof(float);
        }
        total += in_bytes + out_bytes;
    }
    return total;
}

FusionStats run_elementwise_fusion(Graph &graph, NodeId output_id) {
    check_node_id(graph, output_id);
    std::vector<bool> visited(graph.num_nodes(), false);
    std::vector<NodeId> topo;
    collect_reachable(graph, output_id, visited, topo);

    FusionStats stats;
    for (NodeId id : topo) {
        if (!std::holds_alternative<OpInput>(graph.nodes()[id].payload)) {
            ++stats.nodes_before;
        }
    }
    stats.dram_bytes_before = estimate_dram_bytes(graph, output_id);

    std::vector<std::size_t> use_count(graph.num_nodes(), 0);
    for (NodeId id : topo) {
        for (NodeId in_id : graph.node_inputs(id)) {
            ++use_count[in_id];
        }
    }

    auto &nodes = graph.mutable_nodes();
    for (NodeId id : topo) {
        if (!std::holds_alternative<OpUnaryNode>(nodes[id].payload)) {
            continue;
        }
        // Collapse consecutive single-consumer unary nodes backwards until a multi-use or non-unary source
        std::vector<ElemStep> chain_rev;
        NodeId cur = id;
        while (true) {
            const auto *u = std::get_if<OpUnaryNode>(&nodes[cur].payload);
            if (!u) {
                break;
            }
            chain_rev.push_back(ElemStep{u->op, u->param});
            const NodeId prev = u->src;
            if (prev != id && cur != id) {
                nodes[cur].dead = true;
            }
            if (use_count[prev] == 1 &&
                (std::holds_alternative<OpUnaryNode>(nodes[prev].payload) ||
                 std::holds_alternative<OpFusedChain>(nodes[prev].payload))) {
                if (const auto *fc = std::get_if<OpFusedChain>(&nodes[prev].payload)) {
                    for (auto rit = fc->steps.rbegin(); rit != fc->steps.rend(); ++rit) {
                        chain_rev.push_back(*rit);
                    }
                    nodes[prev].dead = true;
                    cur = fc->src;
                    break;
                }
                cur = prev;
                nodes[cur].dead = true;
            } else {
                cur = prev;
                break;
            }
        }
        if (chain_rev.size() >= 2) {
            std::reverse(chain_rev.begin(), chain_rev.end());
            nodes[id].payload = OpFusedChain{cur, std::move(chain_rev)};
        } else {
            // Undo single-node marking if nothing fused
            nodes[id].dead = false;
        }
    }

    std::vector<bool> visited_after(graph.num_nodes(), false);
    std::vector<NodeId> topo_after;
    collect_reachable(graph, output_id, visited_after, topo_after);
    for (NodeId id : topo_after) {
        if (!std::holds_alternative<OpInput>(graph.nodes()[id].payload)) {
            ++stats.nodes_after;
        }
        if (std::holds_alternative<OpFusedChain>(graph.nodes()[id].payload)) {
            ++stats.fused_chains;
        }
    }
    stats.dram_bytes_after = estimate_dram_bytes(graph, output_id);
    return stats;
}

MemoryPlan plan_static_memory(const Graph &graph, NodeId output_id,
                              std::size_t alignment) {
    check_node_id(graph, output_id);
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        throw std::invalid_argument("alignment must be power of two");
    }

    std::vector<bool> visited(graph.num_nodes(), false);
    std::vector<NodeId> topo;
    collect_reachable(graph, output_id, visited, topo);

    std::vector<std::size_t> pos_in_topo(graph.num_nodes(), 0);
    for (std::size_t step = 0; step < topo.size(); ++step) {
        pos_in_topo[topo[step]] = step;
    }

    struct LiveTensor {
        NodeId id;
        std::size_t def_step;
        std::size_t last_use_step;
        std::size_t bytes;
        std::size_t offset = 0;
    };

    std::vector<LiveTensor> tensors;
    std::size_t naive_total = 0;
    for (std::size_t step = 0; step < topo.size(); ++step) {
        const NodeId id = topo[step];
        const auto &n = graph.nodes()[id];
        if (std::holds_alternative<OpInput>(n.payload)) {
            continue;
        }
        const std::size_t raw_bytes = compute_numel(n.shape) * sizeof(float);
        const std::size_t aligned_bytes = align_up(raw_bytes, alignment);
        naive_total += aligned_bytes;

        std::size_t last_use = step;
        for (std::size_t future = step + 1; future < topo.size(); ++future) {
            for (NodeId in_id : graph.node_inputs(topo[future])) {
                if (in_id == id) {
                    last_use = std::max(last_use, future);
                }
            }
        }
        if (id == output_id) {
            last_use = topo.size(); // output stays live after graph finishes
        }
        tensors.push_back(LiveTensor{id, step, last_use, aligned_bytes, 0});
    }

    // Greedy interval first-fit placement
    struct Placed {
        std::size_t start;
        std::size_t end;
        std::size_t def_step;
        std::size_t last_use_step;
    };
    std::vector<Placed> placed;
    std::size_t peak = 0;

    for (auto &lt : tensors) {
        if (lt.bytes == 0) {
            continue;
        }
        std::vector<std::pair<std::size_t, std::size_t>> conflicts;
        for (const auto &p : placed) {
            const bool overlap =
                !(p.last_use_step < lt.def_step || lt.last_use_step < p.def_step);
            if (overlap) {
                conflicts.emplace_back(p.start, p.end);
            }
        }
        std::sort(conflicts.begin(), conflicts.end());

        std::size_t candidate = 0;
        for (const auto &[c_start, c_end] : conflicts) {
            if (candidate + lt.bytes <= c_start) {
                break;
            }
            candidate = std::max(candidate, align_up(c_end, alignment));
        }
        lt.offset = candidate;
        placed.push_back(
            Placed{candidate, candidate + lt.bytes, lt.def_step, lt.last_use_step});
        peak = std::max(peak, candidate + lt.bytes);
    }

    MemoryPlan plan;
    plan.node_offsets.assign(graph.num_nodes(), 0);
    for (const auto &lt : tensors) {
        plan.node_offsets[lt.id] = lt.offset;
    }
    plan.naive_total_bytes = naive_total;
    plan.planned_peak_bytes = peak;
    return plan;
}

} // namespace accel
