#include <iostream>

#include "test_support.h"

namespace confinfer_demo {

void run_parallel_numeric_regression()
{
    std::cout << "[parallel-numeric] begin 5.5.3 regression" << std::endl;
    run_parallel_linear_numeric_oracles();
    run_parallel_conv_numeric_oracles();
    run_parallel_nhwc_chain_numeric_oracle();
    std::cout << "[parallel-numeric] 5.5.3 regression passed" << std::endl;
}

} // namespace confinfer_demo
