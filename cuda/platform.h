#pragma once
#ifdef __HIP__
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <rocblas/rocblas.h>
using B = hip_bfloat16;
using Blas = rocblas_handle;
#define cudaSetDevice hipSetDevice
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaMemcpy hipMemcpy
#define cudaMemcpyAsync hipMemcpyAsync
#define cudaMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cublasCreate rocblas_create_handle
#define cublasDestroy rocblas_destroy_handle
#define SHUFFLE(x,d) __shfl_down(x,d,32)
#else
#include <cuda_bf16.h>
#include <cublas_v2.h>
using B = __nv_bfloat16;
using Blas = cublasHandle_t;
#define SHUFFLE(x,d) __shfl_down_sync(0xffffffff,x,d)
#endif
