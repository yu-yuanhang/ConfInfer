#include <iostream>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

#include <bridges/ExecBridge_TEE.h>
#include <core/Network.h>
#include <Kernel/generic/perf.h>
#include <image/ModelImage.h>
#include <ops.h>
#include <trustinfer.h>

#include "test_support.h"

using namespace Kernel;
using namespace Kernel::core;

namespace confinfer_demo {

const char *exec_domain_name(ExecutionDomain domain) {
    switch (domain) {
    case ExecutionDomain::ED_CPU_REE:
        return "cpu_ree";
    case ExecutionDomain::ED_CPU_TEE:
        return "cpu_tee";
    case ExecutionDomain::ED_DEFAULT:
    default:
        return "default";
    }
}

bool is_boundary_layer(const Layer *layer) {
    if (nullptr == layer) {
        return false;
    }
    return layer->type() == LayerType::GRAPH_INPUT ||
           layer->type() == LayerType::GRAPH_OUTPUT;
}

bool has_compute_layer(const ExecPartition& part) {
    for (Layer *layer : part.layers()) {
        if (!is_boundary_layer(layer)) {
            return true;
        }
    }
    return false;
}

void print_partition_summary(const Network& network) {
    const PartitionGraph& part_graph = network.partGraph();
    const std::vector<ExecPartition>& parts = part_graph.parts();

    std::cout << "[partition] count: " << parts.size() << std::endl;
    for (const ExecPartition& part : parts) {
        std::cout << "  part[" << part.id() << "]"
                  << " domain=" << exec_domain_name(part.domain())
                  << " layers=" << part.layers().size()
                  << " inputs=" << part.inputs().size()
                  << " outputs=" << part.outputs().size()
                  << " internals=" << part.internals().size()
                  << std::endl;
    }
}

void validate_plan(const Network& network, UINT expected_compute_parts) {
    const std::vector<ExecPartition>& parts = network.partGraph().parts();

    EXIT_ERROR_CHECK_EQ(true, parts.empty(), "ExecPartition list is empty");
    EXIT_ERROR_CHECK_EQ(false,
                        EXECUTOR->supports(ExecutionDomain::ED_CPU_TEE),
                        "TEE execution backend is not installed");

    UINT tee_parts = 0;
    UINT compute_parts = 0;
    for (const ExecPartition& part : parts) {
        if (has_compute_layer(part)) {
            ++compute_parts;
        }
        if (part.domain() == ExecutionDomain::ED_CPU_TEE) {
            ++tee_parts;
        }
    }

    EXIT_ERROR_CHECK_NE(expected_compute_parts, compute_parts,
                        "Unexpected number of compute partitions");
    EXIT_ERROR_CHECK_NE(1u, tee_parts, "Expected exactly 1 TEE partition");
}

void validate_all_tee_plan(const Network& network) {
    const std::vector<ExecPartition>& parts = network.partGraph().parts();
    UINT compute_parts = 0;
    UINT tee_compute_parts = 0;

    EXIT_ERROR_CHECK_EQ(true, parts.empty(), "ExecPartition list is empty");
    EXIT_ERROR_CHECK_EQ(false,
                        EXECUTOR->supports(ExecutionDomain::ED_CPU_TEE),
                        "TEE execution backend is not installed");
    for (const ExecPartition& part : parts) {
        if (!has_compute_layer(part)) {
            continue;
        }
        ++compute_parts;
        if (part.domain() == ExecutionDomain::ED_CPU_TEE) {
            ++tee_compute_parts;
        }
    }

    EXIT_ERROR_CHECK_EQ(0u, compute_parts, "No compute partition was built");
    EXIT_ERROR_CHECK_NE(compute_parts, tee_compute_parts,
                        "Not every compute partition is assigned to TEE");
}


} // namespace confinfer_demo
