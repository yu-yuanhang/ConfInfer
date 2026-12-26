#pragma once

#include <Kernel/generic/perf.h>

namespace confinfer_demo {
// Models 001–007 reuse the prepared network and the same inputs per profile.
inline Kernel::perf::PerfConfig model_timing()
{
#ifdef CONFINFER_HIKEY960
    return Kernel::perf::PerfConfig(1, 1, true);
#else
    return Kernel::perf::PerfConfig(0, 1, true);
#endif
}
} // namespace confinfer_demo
