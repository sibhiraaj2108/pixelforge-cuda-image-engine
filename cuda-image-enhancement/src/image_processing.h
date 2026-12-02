#pragma once

#include <cstdint>
#include <string>
#include <vector>

using Bytes = std::vector<std::uint8_t>;

struct Outputs {
    Bytes gray, blur, edge, threshold, median;
};

struct Timing {
    double kernel_ms = 0.0;
    double total_ms = 0.0;
};

std::string GpuName();

Outputs ProcessGpu(
    const Bytes& rgb,
    int n, int w, int h,
    int threads, int threshold,
    Timing& timing
);
