#pragma once
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <math_constants.h>
#pragma push_macro("CAKE_INF")
#undef CAKE_INF
#pragma push_macro("THREADS")
#undef THREADS
namespace cake_sdsa_convert { namespace device {
#include "sdsa_convert.cuh"
} }
#pragma pop_macro("THREADS")
#pragma pop_macro("CAKE_INF")
