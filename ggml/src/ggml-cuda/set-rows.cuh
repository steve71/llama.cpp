#pragma once

#include "common-context.cuh"

#define CUDA_SET_ROWS_BLOCK_SIZE 256

void ggml_cuda_op_set_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// two SET_ROWS with F32 sources into the same quantized type in one launch (the K and V cache writes of a layer);
// returns false if it does not handle them
bool ggml_cuda_op_set_rows_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b);
