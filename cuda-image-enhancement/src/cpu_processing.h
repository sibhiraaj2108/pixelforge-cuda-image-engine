#pragma once

#include "image_processing.h"

Outputs ProcessCpu(
    const Bytes& rgb,
    int n, int w, int h,
    int threshold
);
