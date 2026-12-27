// PIMeval Simulator - Application Utilities for Machine Learning Code.
// The utilies for Conv, MaxPooling, RELU, GEMV are got from their respective cpp files. So, any change in the individual cpp file should also be updated here manually.
// Copyright (c) 2024 University of Virginia
// This file is licensed under the MIT License.
// See the LICENSE file in the root of this repository for more details.

#ifndef PIM_FUNC_SIM_APPS_UTIL_ML_H
#define PIM_FUNC_SIM_APPS_UTIL_ML_H

#include <iostream>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include <vector>
#include <cstdlib>
#include <iomanip>
#include <chrono>
#include <random>
#include <algorithm>
#include <cmath>
#include "libpimeval.h"
#include <map>
#include <fstream>
#include <sstream>
#if defined(COMPILE_WITH_JPEG)
#include <jpeglib.h>
#include <functional>
#endif
using namespace std;

std::chrono::duration<double, std::milli> hostElapsedTime = std::chrono::duration<double, std::milli>::zero();

// Decompose the input matrix by sliding the kernel dimensions (kernelHeight * kernelWidth) along the input matrix with a stride.
// Assume the input matrix is padded.
void decomposeMatrix(int matrixRow, int matrixColumn, int kernelHeight, int kernelWidth, int stride, int padding, const std::vector<std::vector<int>> &inputMatrix, std::vector<std::vector<int>> &decompMatrix)
{
  // Calculate the number of rows and columns for the decomposed matrix
  int numRows = kernelHeight * kernelWidth;
  int numCols = ((matrixRow - kernelHeight + 2 * padding) / stride + 1) * ((matrixColumn - kernelWidth + 2 * padding) / stride + 1);
  // Initialize the decomposed matrix with the correct size
  decompMatrix.resize(numRows, std::vector<int>(numCols, 0));

  int colIdx = 0;
  for (int i = 0; i < (matrixRow + 2 * padding - kernelHeight + 1); i += stride)
  {
    for (int j = 0; j < (matrixColumn + 2 * padding - kernelWidth + 1); j += stride)
    {
      int rowIDX = 0;
      for (int k = i; k < i + kernelHeight; k++)
      {
        for (int l = j; l < j + kernelWidth; l++)
        {
          decompMatrix[rowIDX++][colIdx] = inputMatrix[k][l];
        }
      }
      ++colIdx;
    }
  }
}

void softMaxPIM(const std::vector<int> src, std::vector<int> &dst)
{
  uint64_t vectorLength = src.size();
  PimObjId srcObj = pimAlloc(PIM_ALLOC_AUTO, vectorLength, PIM_INT32);
  if (srcObj == -1)
  {
    std::cout << "Function: " << __func__ << "Abort: pimAlloc failed for obj" << std::endl;
    return;
  }

  PimStatus status = pimCopyHostToDevice((void *)src.data(), srcObj);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimCopyHostToDevice failed for src vector" << std::endl;
    return;
  }

  int32_t max = std::numeric_limits<int32_t>::lowest();
  status = pimRedMax(srcObj, &max);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimRedMax failed" << std::endl;
    return;
  }

  status = pimSubScalar(srcObj, srcObj, max);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimSubScalar failed" << std::endl;
    return;
  }

  dst.resize(vectorLength);
  status = pimCopyDeviceToHost(srcObj, (void *)dst.data());
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimCopyHostToDevice failed for dst vector" << std::endl;
    return;
  }

  auto start = std::chrono::high_resolution_clock::now();
#pragma omp parallel for
  for (size_t i = 0; i < vectorLength; ++i)
  {
    dst[i] = std::exp(static_cast<double>(dst[i]));
  }
  auto end = std::chrono::high_resolution_clock::now();
  hostElapsedTime += (end - start);

  status = pimCopyHostToDevice((void *)dst.data(), srcObj);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimCopyHostToDevice failed for dst vector" << std::endl;
    return;
  }

  int64_t redsum = 0;
  status = pimRedSum(srcObj, &redsum);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimRedSum failed" << std::endl;
    return;
  }

  status = pimDivScalar(srcObj, srcObj, redsum);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimDicScalar failed" << std::endl;
    return;
  }

  status = pimCopyDeviceToHost(srcObj, (void *)dst.data());
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimCopyHostToDevice failed for dst vector" << std::endl;
    return;
  }

  pimFree(srcObj);
}

// Function to perform softmax operation on Host.
//  -> Find the max value in the input vector
//  -> Compute the exponentials of each (element - max_value) in the vector
//  -> Sum these exponentials
//  -> Normalize each exponential by dividing it by the sum of all exponentials
// To handle the case where the input can be either int or float in the softmaxOnHost function, C++ templates are used.
// Templates allow the function to accept a vector of any numeric type.
template <typename T>
void softmaxOnHost(const std::vector<T> &input, std::vector<double> &output)
{
  // Find the maximum value in the input vector for numerical stability
  T max_input = *std::max_element(input.begin(), input.end());

  // Compute the exponentials of each element (subtracting the max value for stability)
  std::vector<double> exponentials(input.size());

#pragma omp parallel for
  for (size_t i = 0; i < input.size(); ++i)
  {
    exponentials[i] = std::exp(static_cast<double>(input[i] - max_input));
  }

  // Compute the sum of exponentials
  double sum_exponentials = 0.0;

#pragma omp parallel for reduction(+ : sum_exponentials)
  for (size_t i = 0; i < exponentials.size(); ++i)
  {
    sum_exponentials += exponentials[i];
  }

  // Compute the softmax values
  output.resize(input.size());

#pragma omp parallel for
  for (size_t i = 0; i < input.size(); ++i)
  {
    output[i] = exponentials[i] / sum_exponentials;
  }
}

// Perform the convolution operation in PIM between the filter matrix and the input matrix.
// The function allocates the necessary PIM objects, broadcasts filter values to PIM objects, and performs
// element-wise multiplication followed by summation to produce the output.
// The summed results are then copied from the PIM (device) to Host.
void performConv(std::vector<std::vector<int>> &filterMatrix, std::vector<std::vector<int>> &inputMatrix, std::vector<int> &outputMatrix, int numRequiredPIMRows, int numRequiredPIMCol)
{
  std::vector<int> temp;
  PimObjId filterObject = pimAlloc(PIM_ALLOC_AUTO, numRequiredPIMCol, PIM_INT32);
  if (filterObject == -1)
  {
    std::cout << "Function: " << __func__ << "Abort: pimAlloc failed for obj1" << std::endl;
    return;
  }

  PimStatus status = pimCopyHostToDevice((void *)outputMatrix.data(), filterObject);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimCopyHostToDevice failed between filterObjects and outputMatrix at i=" << std::endl;
    return;
  }

  PimObjId matrixObject = pimAllocAssociated(filterObject, PIM_INT32);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimAllocAssociated failed for matrix obj = " << matrixObject << std::endl;
    return;
  }

  int col = filterMatrix[0].size();
  for (uint64_t j = 0; j < inputMatrix.size(); j += numRequiredPIMRows)
  {
    for (int i = 0; i < numRequiredPIMRows; i++)
    {
      status = pimCopyHostToDevice((void *)inputMatrix[i + j].data(), matrixObject);
      if (status != PIM_OK)
      {
        std::cout << "Function: " << __func__ << "Abort: pimCopyHostToDevice from inputMatrix to matrixObjects at iteration: " << i << std::endl;
        return;
      }

      status = pimScaledAdd(matrixObject, filterObject, filterObject, filterMatrix[i / col][i % col]);
      if (status != PIM_OK)
      {
        std::cout << "Function: " << __func__ << "Abort: pimScaledAdd Failed." << std::endl;
        return;
      }
    }
  }

  outputMatrix.resize(numRequiredPIMCol);

  status = pimCopyDeviceToHost(filterObject, outputMatrix.data());
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimCopyDeviceToHost failed between filterObjects[0] and outputMatrix" << std::endl;
    return;
  }

  pimFree(filterObject);
  pimFree(matrixObject);
}

// ON-CNN Data Path Implementation
// Simulates the specific data path (walkers as PISO): OSSM -> OA Tree -> OFC -> Accumulator
void performConvONCNN(std::vector<std::vector<int>> &filterMatrix, std::vector<std::vector<int>> &inputMatrix, std::vector<int> &outputMatrix, int numRequiredPIMRows, int numRequiredPIMCol)
{
  // safe initialization of outputMatrix to avoid undefined behavior in case of early return
  outputMatrix.assign(numRequiredPIMCol, 0);

  PimObjId accObject = pimAlloc(PIM_ALLOC_AUTO, numRequiredPIMCol, PIM_INT32);
  PimObjId ifmObject = pimAllocAssociated(accObject, PIM_INT32);
  PimObjId filterObject = pimAllocAssociated(accObject, PIM_INT32);
  PimObjId ossmOutputObj = pimAllocAssociated(accObject, PIM_INT32);
  PimObjId ofcOutputObj = pimAllocAssociated(accObject, PIM_INT32);

  if (accObject == -1 || ifmObject == -1 || filterObject == -1)
  {
    std::cout << "Function: " << __func__ << " Abort: pimAlloc failed" << std::endl;
    return;
  }

  pimCopyHostToDevice((void *)outputMatrix.data(), accObject);

  int row = filterMatrix.size();
  int col = filterMatrix[0].size();
  int filterSize = row * col; // number of elements in the filter matrix

  for (uint64_t j = 0; j < inputMatrix.size(); j += numRequiredPIMRows)
  {
    for (int i = 0; i < numRequiredPIMRows; i++)
    {
      pimCopyHostToDevice((void *)inputMatrix[i + j].data(), ifmObject);

      int f_idx = i % filterSize;
      std::vector<int> currentFilter(numRequiredPIMCol, filterMatrix[f_idx / col][f_idx % col]);
      pimCopyHostToDevice((void *)currentFilter.data(), filterObject);

      pimOSSM(ifmObject, filterObject, ossmOutputObj);
      pimOFC(ossmOutputObj, ofcOutputObj);
      pimAdd(accObject, ofcOutputObj, accObject);
    }
  }

  pimCopyDeviceToHost(accObject, outputMatrix.data());

  pimFree(accObject);
  pimFree(ifmObject);
  pimFree(filterObject);
  pimFree(ossmOutputObj);
  pimFree(ofcOutputObj);
}

// ===================== ON-CNN dataflow (Shafique & Lee, IEEE Access 2024) =====================
//
// HOW THIS CODE MAPS ON-CNN ONTO FULCRUM
//
//   The 4096 PEs of ON-CNN (16 tiles x 16 rows x 16 columns) are laid out as ONE flat row of PEs:
//
//       gridRows = 256 groups ("PE rows"), each group has gridCols = 16 PEs ("PE columns")
//
//       //       PE number = filterRow * activeCols + windowColumn   (activeCols = windows really present in the pass, <= 16)
//   * Only the ACTIVE PEs of a pass get PIM objects and data; idle PEs are simply not allocated.
//     (Power gating is approximated per PE: the perf model charges only the cores that hold an object.)
//
//       PEs   0..15   -> filter 0 of the block, IFM windows 0..15 of the block
//       PEs  16..31   -> filter 1 of the block, IFM windows 0..15 of the block
//       ...
//       PEs 4080..4095-> filter 255 of the block, IFM windows 0..15 of the block
//
//   * All 16 PEs of one group get the SAME filter  (like one row of ON-CNN, Fig. 5 of the paper).
//   * PE number c of every group gets the SAME IFM window (like one column of ON-CNN).
//   * The grid is always completely full. PEs that have no real work are IDLE:
//       - IFM window number >= totalWindows  -> its IFM values are all 0
//       - filter number >= Cout              -> its filter values are all 0
//     Idle PEs still run (they multiply by zero), like the paper's PEs that have nothing to do.
//
// HOW DATA IS BROUGHT INTO THE SUBARRAYS
//
//   Every PE consumes the flattened window (Cin * Hf * Wf values) 16 values at a time.
//   One piece of 16 values is called a CHUNK; a window needs numChunks = ceil(Cin*Hf*Wf / 16) chunks.
//
//   Three PIM objects cover the whole PE grid (allocated once per layer):
//       ifmVector    : 4096 PEs x 16 int16 values   [PE0's 16 values | PE1's 16 values | ... | PE4095's 16 values]
//       filterVector : 4096 PEs x 16 int16 values   same PE order, allocated ASSOCIATED with ifmVector
//       accVector    : 4096 int64 values            one accumulator per PE
//   The host fills ifmVector and filterVector for EVERY iteration of Algorithm 3 and copies them in with
//   pimCopyHostToDevice, so every PE holds its own copy of its IFM window and of its filter in its own
//   subarray row (Fulcrum has no broadcast). Then pimONCNNMac multiplies and accumulates.
//   Choose num_col_per_subarray = 256 * (PEs per core) so that each core row holds exactly its PEs' data.
//
//   Loop structure (exactly Algorithm 3):
//       for each WINDOW BLOCK (16 windows):
//         for each FILTER BLOCK (256 filters):
//           zero the accumulators
//           for each CHUNK (16 values): fill ifmVector + filterVector, copy to PIM, one MAC run
//           read the accumulators back
//
// OTHER MODELING NOTES
//   1. Flat packing (Algorithm 3, Eq. 6, 9, 10, Table 4): the window is flattened as
//      position = (kernelRow * Wf + kernelCol) * Cin + channel, so one chunk may cross a kernel pixel.
//   2. Architecture variant (ONCNN_VARIANT=SS|SP, default SS), C_SOP from Eq. 7:
//        SS: dM = 3, clock 1.2 ns -> C_SOP = 47 (48 cycles per MAC run)
//        SP: dM = 2, clock 1.1 ns -> C_SOP = 46 (47 cycles per MAC run)
//   3. Not modeled / done on the host: requantization to int16 (oncnnRequantize), ReLU and pooling
//      (the paper's PPU), tile/column power gating (idle PEs still consume simulated energy),
//      and the on-chip broadcast network itself .

constexpr int kOnCnnLanes = 16; // M: number of multipliers per PE
constexpr int kOnCnnCols = 16;  // C: number of IFM windows processed in parallel

// Read an integer environment variable, or return defaultValue if not set
inline long oncnnEnvLong(const char *name, long defaultValue)
{
  const char *s = std::getenv(name);
  if (s != nullptr && s[0] != '\0')
  {
    return std::atol(s);
  }
  return defaultValue;
}

// Check if ONCNN_VARIANT is set to "SP" (Serial-Parallel). Default is "SS" (Serial-Serial).
inline bool oncnnIsVariantSP()
{
  const char *s = std::getenv("ONCNN_VARIANT");
  if (s == nullptr)
  {
    return false;
  }
  std::string val(s);
  return (val == "SP" || val == "sp");
}

// Number of ON-CNN PEs per PIM core (must match ONCNN_PES_PER_CORE in the perf model, default 4)
inline int oncnnPEsPerCore()
{
  long val = oncnnEnvLong("ONCNN_PES_PER_CORE", 1);
  if (val < 1)
  {
    val = 1;
  }
  return static_cast<int>(val);
}

// Ceiling division: ceil(a / b) for positive integers
inline uint64_t oncnnCeilDiv(uint64_t a, uint64_t b)
{
  return (a + b - 1) / b;
}

// Compute ceil(log2(lanes)) for the adder tree depth (for M = 16 lanes, this returns 4)
inline uint64_t oncnnTreeLevels(uint64_t lanes = kOnCnnLanes)
{
  uint64_t lvl = 0;
  for (uint64_t v = 1; v < lanes; v <<= 1)
  {
    ++lvl;
  }
  return lvl;
}

// Paper Eq. 7: C_SOP = dM + dA*ceil(log2 M) + 2*Pa + ceil(log2 M)
inline uint64_t oncnnCsop()
{
  long defaultDm = 3; // SS default
  if (oncnnIsVariantSP())
  {
    defaultDm = 2; // SP default
  }

  long dM = oncnnEnvLong("ONCNN_DELTA_M", defaultDm);
  if (dM < 0)
    dM = 0;

  long dA = oncnnEnvLong("ONCNN_DELTA_A", 2);
  if (dA < 0)
    dA = 0;

  long Pa = oncnnEnvLong("ONCNN_PA", 16);
  if (Pa < 1)
    Pa = 1;

  uint64_t treeLvl = oncnnTreeLevels(kOnCnnLanes);
  return static_cast<uint64_t>(dM) + static_cast<uint64_t>(dA) * treeLvl + 2ULL * static_cast<uint64_t>(Pa) + treeLvl;
}

// Return clock period in nanoseconds (1.1 ns for SP, 1.2 ns for SS, or overridden by ONCNN_CLK_NS)
inline double oncnnClkNs()
{
  const char *s = std::getenv("ONCNN_CLK_NS");
  if (s != nullptr)
  {
    double customClk = std::atof(s);
    if (customClk > 0.0)
    {
      return customClk;
    }
  }
  if (oncnnIsVariantSP())
  {
    return 1.1;
  }
  return 1.2;
}

// Number of 16-lane chunks (pimONCNNMac calls) per (filter block, window block) pass (Eq. 6)
inline uint64_t oncnnChunksPerPE(uint64_t Cin, uint64_t Hf, uint64_t Wf)
{
  return oncnnCeilDiv(Cin * Hf * Wf, kOnCnnLanes);
}

// Expected pimONCNNMac call count for a layer (Eq. 6)
inline uint64_t oncnnEq10Calls(uint64_t Cout, uint64_t Hout, uint64_t Wout, uint64_t Cin,
                               uint64_t Hf, uint64_t Wf, uint64_t numPEs)
{
  uint64_t cols = std::min<uint64_t>(kOnCnnCols, numPEs);
  uint64_t rowsF = std::max<uint64_t>(1, numPEs / cols); // T x R
  uint64_t filterBlocks = oncnnCeilDiv(Cout, rowsF);
  uint64_t windowBlocks = oncnnCeilDiv(Hout * Wout, cols);
  return filterBlocks * windowBlocks * oncnnChunksPerPE(Cin, Hf, Wf);
}

// Paper Eq. 10 cycles: Comp = ceil(Cout/(T*R)) * ceil(Hout*Wout/C) * ceil((C_SOP+1) * Cin*Hf*Wf / M)
inline uint64_t oncnnEq10Cycles(uint64_t Cout, uint64_t Hout, uint64_t Wout, uint64_t Cin,
                                uint64_t Hf, uint64_t Wf, uint64_t numPEs)
{
  uint64_t cols = std::min<uint64_t>(kOnCnnCols, numPEs);
  uint64_t rowsF = std::max<uint64_t>(1, numPEs / cols); // T x R
  uint64_t outerPasses = oncnnCeilDiv(Cout, rowsF) * oncnnCeilDiv(Hout * Wout, cols);
  return outerPasses * oncnnCeilDiv((oncnnCsop() + 1) * Cin * Hf * Wf, kOnCnnLanes);
}

// Helper struct so we can read either a 3D kernel [Cout][Hf][Wf] (shared across channels)
// or a 4D kernel [Cout][Cin][Hf][Wf] without using C++ lambdas.
struct OncnnKernelAccessor
{
  const std::vector<std::vector<std::vector<int>>> *kernel3D = nullptr;
  const std::vector<std::vector<std::vector<std::vector<int>>>> *kernel4D = nullptr;
  std::vector<std::vector<int>> *dense2D = nullptr;
  bool is4D = false;
  bool isFC = false;
};

// Simple function to fetch a weight value from either the 4D or 3D kernel matrix
inline int oncnnGetWeight(const OncnnKernelAccessor &kernel, int filt, int ch, int kr, int kc)
{
  if (kernel.isFC && kernel.dense2D != nullptr)
  {
    const auto &mat = *kernel.dense2D;
    // Handle both [col][row] (gemv layout) and [row][col] (CSV layout) safely
    if ((size_t)ch < mat.size() && (size_t)filt < mat[ch].size())
    {
      return mat[ch][filt];
    }
    else if ((size_t)filt < mat.size() && (size_t)ch < mat[filt].size())
    {
      return mat[filt][ch];
    }
    return 0;
  }
  if (kernel.is4D)
  {
    return (*kernel.kernel4D)[filt][ch][kr][kc];
  }
  else
  {
    // In 3D kernel mode, the same 2D filter is shared across all input channels
    return (*kernel.kernel3D)[filt][kr][kc];
  }
}

// Check if an int fits in 16 bits (-32768..32767) and cast to int16_t
inline int16_t oncnnCheckAndCastToInt16(int v, const char *what)
{
  if (v < INT16_MIN || v > INT16_MAX)
  {
    std::cout << "ON-CNN: " << what << " value " << v << " does not fit in 16 bits" << std::endl;
    std::exit(1);
  }
  return static_cast<int16_t>(v);
}

// Print "[DATA_COPY]" lines when ONCNN_LOG_DETAILS=1
inline bool oncnnLogDetailsEnabled()
{
  return oncnnEnvLong("ONCNN_LOG_DETAILS", 0) > 0;
}

// Everything we need to know about one convolution layer and the PE grid, computed once per layer
struct OncnnLayerPlan
{
  // Input feature map: inputDepth x inputHeight x inputWidth
  int inputDepth = 0; // Cin
  int inputHeight = 0;
  int inputWidth = 0;

  // Filters: kernelDepth x Cin x kernelHeight x kernelWidth
  int kernelDepth = 0; // Cout = number of filters
  int kernelHeight = 0;
  int kernelWidth = 0;

  int stride = 1;
  int padding = 0;

  // Output feature map: one output pixel per (filter, window)
  int outputHeight = 0;
  int outputWidth = 0;
  int totalWindows = 0; // outputHeight * outputWidth

  // The flattened window has windowLength = Cin * Hf * Wf values, consumed 16 per chunk
  int windowLength = 0;
  int numChunks = 0; // ceil(windowLength / 16)

  // The PE grid: gridRows filters in parallel, gridCols windows in parallel
  int gridRows = 0; // 256 for 4096 PEs
  int gridCols = 0; // 16
  int gridPEs = 0;  // gridRows * gridCols

  int numFilterBlocks = 0; // ceil(Cout / gridRows)
  int numWindowBlocks = 0; // ceil(totalWindows / gridCols)
};

// Fill in an OncnnLayerPlan. totalPEs is the number of PEs we are allowed to use (e.g. 4096).
inline OncnnLayerPlan oncnnMakeLayerPlan(const std::vector<std::vector<std::vector<int>>> &inputMatrix,
                                         int kernelDepth, int kernelHeight, int kernelWidth,
                                         int stride, int padding, uint64_t totalPEs)
{
  OncnnLayerPlan plan;
  plan.inputDepth = (int)inputMatrix.size();
  plan.inputHeight = (int)inputMatrix[0].size();
  plan.inputWidth = (int)inputMatrix[0][0].size();
  plan.kernelDepth = kernelDepth;
  plan.kernelHeight = kernelHeight;
  plan.kernelWidth = kernelWidth;
  plan.stride = stride;
  plan.padding = padding;

  plan.outputHeight = (plan.inputHeight + 2 * padding - kernelHeight) / stride + 1;
  plan.outputWidth = (plan.inputWidth + 2 * padding - kernelWidth) / stride + 1;
  plan.totalWindows = plan.outputHeight * plan.outputWidth;

  plan.windowLength = plan.inputDepth * kernelHeight * kernelWidth;
  plan.numChunks = (int)oncnnChunksPerPE(plan.inputDepth, kernelHeight, kernelWidth);

  plan.gridCols = (int)std::min<uint64_t>(kOnCnnCols, totalPEs);
  plan.gridRows = (int)std::max<uint64_t>(1, totalPEs / plan.gridCols);
  plan.gridPEs = plan.gridRows * plan.gridCols;

  plan.numFilterBlocks = (int)oncnnCeilDiv(kernelDepth, plan.gridRows);
  plan.numWindowBlocks = (int)oncnnCeilDiv(plan.totalWindows, plan.gridCols);
  return plan;
}

// Percentile-calibrated, round-to-nearest, saturating requantization to int16 (host-side).
inline int oncnnRequantize(std::vector<std::vector<std::vector<int>>> &x)
{
  std::vector<int> mags; // |v| of non-zero activations
  for (const auto &ch : x)
    for (const auto &row : ch)
      for (int v : row)
        if (v != 0)
          mags.push_back(v < 0 ? -v : v);
  if (mags.empty())
    return 0;

  const char *pe = std::getenv("ONCNN_CALIB_PCT");
  const double pct = (pe && *pe) ? std::atof(pe) : 0.9999;
  const size_t k = std::min(mags.size() - 1, (size_t)(pct * mags.size()));
  std::nth_element(mags.begin(), mags.begin() + k, mags.end());
  const int ref = mags[k];
  int shift = 0;
  while ((ref >> shift) > INT16_MAX)
    ++shift;

  if (shift > 0)
  {
    const int64_t half = int64_t(1) << (shift - 1);
    size_t clipped = 0, zeroed = 0;
    for (auto &ch : x)
      for (auto &row : ch)
        for (int &v : row)
        {
          const int64_t a = v < 0 ? -(int64_t)v : v;
          int64_t q = (a + half) >> shift; // round to nearest
          if (q > INT16_MAX)
          {
            q = INT16_MAX;
            ++clipped;
          } // saturate
          if (a != 0 && q == 0)
            ++zeroed;
          v = (int)(v < 0 ? -q : q);
        }
    if (std::getenv("ONCNN_VERBOSE"))
      std::cout << "ON-CNN requant: shift=" << shift << " clipped=" << clipped
                << " nonzero->0=" << zeroed << std::endl;
  }
  return shift;
}

// 2D overload of oncnnRequantize for FC / Dense weight matrices
inline int oncnnRequantize2D(std::vector<std::vector<int>> &x)
{
  std::vector<int> mags;
  for (const auto &row : x)
    for (int v : row)
      if (v != 0)
        mags.push_back(v < 0 ? -v : v);
  if (mags.empty())
    return 0;

  const char *pe = std::getenv("ONCNN_CALIB_PCT");
  const double pct = (pe && *pe) ? std::atof(pe) : 0.9999;
  const size_t k = std::min(mags.size() - 1, (size_t)(pct * mags.size()));
  std::nth_element(mags.begin(), mags.begin() + k, mags.end());
  const int ref = mags[k];
  int shift = 0;
  while ((ref >> shift) > INT16_MAX)
    ++shift;

  if (shift > 0)
  {
    const int64_t half = int64_t(1) << (shift - 1);
    for (auto &row : x)
      for (int &v : row)
      {
        const int64_t a = v < 0 ? -(int64_t)v : v;
        int64_t q = (a + half) >> shift;
        if (q > INT16_MAX)
          q = INT16_MAX;
        v = (int)(v < 0 ? -q : q);
      }
  }
  return shift;
}

// Percentile-calibrated, round-to-nearest, saturating requantization from int64 accumulator to int32 output
inline int oncnnRequantize64To32(std::vector<std::vector<std::vector<int64_t>>> &x)
{
  std::vector<int64_t> mags; // |v| of non-zero 64-bit accumulated outputs
  for (const auto &ch : x)
    for (const auto &row : ch)
      for (int64_t v : row)
        if (v != 0)
          mags.push_back(v < 0 ? -v : v);
  if (mags.empty())
    return 0;

  const char *pe = std::getenv("ONCNN_CALIB_PCT");
  const double pct = (pe && *pe) ? std::atof(pe) : 0.9999;
  const size_t k = std::min(mags.size() - 1, (size_t)(pct * mags.size()));
  std::nth_element(mags.begin(), mags.begin() + k, mags.end());
  const int64_t ref = mags[k];
  int shift = 0;
  while ((ref >> shift) > INT32_MAX)
    ++shift;

  if (shift > 0)
  {
    const int64_t half = int64_t(1) << (shift - 1);
    for (auto &ch : x)
      for (auto &row : ch)
        for (int64_t &v : row)
        {
          const int64_t a = v < 0 ? -v : v;
          int64_t q = (a + half) >> shift; // round to nearest
          if (q > INT32_MAX)
            q = INT32_MAX; // saturate to int32
          v = (v < 0 ? -q : q);
        }
  }
  else
  {
    // Even if the 99.99th percentile fits in int32, saturate any extreme outlier above the percentile
    for (auto &ch : x)
      for (auto &row : ch)
        for (int64_t &v : row)
        {
          if (v > INT32_MAX)
            v = INT32_MAX;
          else if (v < INT32_MIN)
            v = INT32_MIN;
        }
  }
  return shift;
}

// Tracks exact useful vs. idle-PE zero bytes transferred in H2D and D2H across all ON-CNN layers.
// Automatically prints a full verification summary at program exit.
struct OncnnIdleTrafficLogger
{
  int layerCallCount = 0;

  // Cumulative grand totals across all ON-CNN layers (Conv + FC)
  uint64_t totalUsefulH2D = 0;
  uint64_t totalIdlePeH2D = 0;   // From idle PEs (ifm + filter + accZeros reset)
  uint64_t totalTailLaneH2D = 0; // From active PEs when position >= windowLength
  uint64_t totalUsefulD2H = 0;
  uint64_t totalIdlePeD2H = 0; // From idle PEs during accVector readback

  void recordLayer(bool isFC, int Cin, int Cout, int Hout, int Wout,
                   uint64_t layerUsefulIfmFiltH2D,
                   uint64_t layerIdlePeIfmFiltH2D,
                   uint64_t layerTailLaneIfmFiltH2D,
                   uint64_t layerUsefulAccResetH2D,
                   uint64_t layerIdlePeAccResetH2D,
                   uint64_t layerUsefulAccReadD2H,
                   uint64_t layerIdlePeAccReadD2H)
  {
    ++layerCallCount;
    const uint64_t layerUsefulH2D = layerUsefulIfmFiltH2D + layerUsefulAccResetH2D;
    const uint64_t layerIdleAllH2D = layerIdlePeIfmFiltH2D + layerTailLaneIfmFiltH2D + layerIdlePeAccResetH2D;
    const uint64_t layerTotalH2D = layerUsefulH2D + layerIdleAllH2D;
    const uint64_t layerTotalD2H = layerUsefulAccReadD2H + layerIdlePeAccReadD2H;

    totalUsefulH2D += layerUsefulH2D;
    totalIdlePeH2D += (layerIdlePeIfmFiltH2D + layerIdlePeAccResetH2D);
    totalTailLaneH2D += layerTailLaneIfmFiltH2D;
    totalUsefulD2H += layerUsefulAccReadD2H;
    totalIdlePeD2H += layerIdlePeAccReadD2H;

    const double h2dIdlePct = layerTotalH2D ? (100.0 * layerIdleAllH2D / layerTotalH2D) : 0.0;
    const double d2hIdlePct = layerTotalD2H ? (100.0 * layerIdlePeAccReadD2H / layerTotalD2H) : 0.0;

    std::cout << "[IDLE_TRAFFIC_LOG] Layer #" << std::setw(2) << layerCallCount
              << (isFC ? " (FC  )" : " (CONV)")
              << " [Cin=" << std::setw(5) << Cin << ", Cout=" << std::setw(4) << Cout
              << ", Out=" << Hout << "x" << Wout << "]"
              << " | H2D Useful=" << std::setw(12) << layerUsefulH2D << " B"
              << ", H2D IdleZero=" << std::setw(12) << layerIdleAllH2D << " B"
              << " (IdlePE=" << layerIdlePeIfmFiltH2D + layerIdlePeAccResetH2D
              << " B, TailLane=" << layerTailLaneIfmFiltH2D << " B | "
              << std::fixed << std::setprecision(2) << h2dIdlePct << "%)"
              << " | D2H Useful=" << std::setw(9) << layerUsefulAccReadD2H << " B"
              << ", D2H IdleZero=" << std::setw(9) << layerIdlePeAccReadD2H << " B ("
              << d2hIdlePct << "%)" << std::endl;
  }

  ~OncnnIdleTrafficLogger()
  {
    if (layerCallCount == 0)
      return;
    const uint64_t grandIdleAllH2D = totalIdlePeH2D + totalTailLaneH2D;
    const uint64_t grandTotalH2D = totalUsefulH2D + grandIdleAllH2D;
    const uint64_t grandTotalD2H = totalUsefulD2H + totalIdlePeD2H;

    std::cout << "\n==================== ON-CNN IDLE PE ZERO TRAFFIC SUMMARY ====================\n"
              << "Total ON-CNN Layers Executed        : " << layerCallCount << "\n"
              << "ON-CNN Total H2D Bytes              : " << grandTotalH2D << " B\n"
              << "  -> Useful H2D Bytes               : " << totalUsefulH2D << " B ("
              << std::fixed << std::setprecision(2) << (100.0 * totalUsefulH2D / grandTotalH2D) << "%)\n"
              << "  -> Total Zero-Padding H2D Bytes   : " << grandIdleAllH2D << " B ("
              << (100.0 * grandIdleAllH2D / grandTotalH2D) << "%)\n"
              << "       * Pure Idle-PE H2D Zeros     : " << totalIdlePeH2D << " B\n"
              << "       * Tail-Lane Chunk H2D Zeros  : " << totalTailLaneH2D << " B\n"
              << "ON-CNN Total D2H Bytes (accVector)  : " << grandTotalD2H << " B\n"
              << "  -> Useful D2H Bytes               : " << totalUsefulD2H << " B ("
              << (100.0 * totalUsefulD2H / grandTotalD2H) << "%)\n"
              << "  -> Idle-PE Zero D2H Bytes         : " << totalIdlePeD2H << " B ("
              << (100.0 * totalIdlePeD2H / grandTotalD2H) << "%)\n"
              << "=============================================================================\n"
              << std::endl;
  }
};

inline OncnnIdleTrafficLogger &oncnnGetTrafficLogger()
{
  static OncnnIdleTrafficLogger logger;
  return logger;
}

// The three PIM objects of ONE (window block, filter block) pair.
// They are sized for the ACTIVE PEs of that pair only, so idle PEs get no data and no core.
struct OncnnPairObjects
{
  PimObjId ifm = -1;
  PimObjId flt = -1;
  PimObjId acc = -1;
};

inline void oncnnFreePairObjects(OncnnPairObjects &objs)
{
  if (objs.acc != -1)
    pimFree(objs.acc);
  if (objs.flt != -1)
    pimFree(objs.flt);
  if (objs.ifm != -1)
    pimFree(objs.ifm);
  objs.ifm = -1;
  objs.flt = -1;
  objs.acc = -1;
}

// ifm / filter: activePEs x 16 int16 values. acc: one int64 per PE (a group of 16 lanes).
// flt and acc are allocated ASSOCIATED with ifm, so they sit on the same cores.
inline bool oncnnAllocPairObjects(uint64_t activePEs, OncnnPairObjects &objs)
{
  const uint64_t elements = activePEs * kOnCnnLanes;
  objs.ifm = pimAlloc(PIM_ALLOC_AUTO, elements, PIM_INT16);
  if (objs.ifm == -1)
  {
    return false;
  }
  objs.flt = pimAllocAssociated(objs.ifm, PIM_INT16);
  objs.acc = pimAllocAssociatedGrouped(objs.ifm, PIM_INT64, kOnCnnLanes);
  if (objs.flt == -1 || objs.acc == -1)
  {
    oncnnFreePairObjects(objs);
    return false;
  }
  return true;
}

// Core ON-CNN convolution (Algorithm 3 / Eq. 6 / Eq. 10).
// Steps: requantize -> make the layer plan -> allocate PIM objects -> filter blocks -> window blocks -> tiles.
void conv2ONCNN(const std::vector<std::vector<std::vector<int>>> &inputMatrixIn,
                int kernelDepth, int kernelHeight, int kernelWidth,
                const OncnnKernelAccessor &kernelAccessor,
                std::vector<std::vector<std::vector<int>>> &resultMatrix, int stride, int padding)
{
  std::vector<std::vector<std::vector<int>>> inputMatrix = inputMatrixIn; // local copy
  const int shift = oncnnRequantize(inputMatrix);
  if (shift > 0 && std::getenv("ONCNN_VERBOSE"))
    std::cout << "ON-CNN: activations right-shifted by " << shift << " to fit 16 bits" << std::endl;

  // If this is an FC layer, requantize the 2D weight matrix directly in-place
  if (kernelAccessor.isFC && kernelAccessor.dense2D != nullptr)
  {
    const int wShift = oncnnRequantize2D(*kernelAccessor.dense2D);
    if (wShift > 0 && std::getenv("ONCNN_VERBOSE"))
      std::cout << "ON-CNN: FC weights right-shifted by " << wShift << " to fit 16 bits" << std::endl;
  }

  PimDeviceProperties deviceProp;
  if (pimGetDeviceProperties(&deviceProp) != PIM_OK)
  {
    std::cout << "Abort: pimGetDeviceProperties failed" << std::endl;
    exit(1);
  }
  // 16-lane groups must not straddle a row region (16-bit elements)
  if (deviceProp.numColPerSubarray % (kOnCnnLanes * 16) != 0)
  {
    std::cout << "Abort: numColPerSubarray must be a multiple of 256 for ON-CNN 16-lane groups" << std::endl;
    exit(1);
  }

  // How many PEs do we use? Allow fixing the total (e.g. ONCNN_TOTAL_PES=4096) on a fixed memory config.
  const uint64_t maxHardwarePEs = (uint64_t)deviceProp.numPIMCores * oncnnPEsPerCore();
  const uint64_t targetPEs = (uint64_t)oncnnEnvLong("ONCNN_TOTAL_PES", maxHardwarePEs);
  const uint64_t numPEs = std::min(maxHardwarePEs, targetPEs);

  // PLACEMENT CHECK: the timing model assumes every core holds exactly oncnnPEsPerCore() PEs (one core row = k PEs).
  // PIMeval fills each region with one FULL row, so the data placement only agrees with that assumption when one
  // row holds exactly k PEs: num_col_per_subarray = 256 * k  (256 bits = 16 lanes x 16 bits per PE).
  // Example: k = 4  ->  num_col_per_subarray = 1024  ->  4096 PEs on 1024 cores, 4 PEs per core.
  const uint64_t pesPerRow = deviceProp.numColPerSubarray / (kOnCnnLanes * 16);
  if (pesPerRow != (uint64_t)oncnnPEsPerCore())
  {
    std::cout << "ON-CNN WARNING: one core row holds " << pesPerRow << " PEs (num_col_per_subarray="
              << deviceProp.numColPerSubarray << ") but the timing model assumes ONCNN_PES_PER_CORE="
              << oncnnPEsPerCore() << ". Results stay correct, but data placement and the timing/energy model disagree."
              << " Set num_col_per_subarray = " << (uint64_t)(kOnCnnLanes * 16) * oncnnPEsPerCore() << " to make them match." << std::endl;
  }

  const OncnnLayerPlan plan = oncnnMakeLayerPlan(inputMatrix, kernelDepth, kernelHeight, kernelWidth,
                                                 stride, padding, numPEs);

  resultMatrix.assign(plan.kernelDepth,
                      std::vector<std::vector<int>>(plan.outputHeight, std::vector<int>(plan.outputWidth, 0)));
  std::vector<std::vector<std::vector<int64_t>>> resultMatrix64(
      plan.kernelDepth, std::vector<std::vector<int64_t>>(plan.outputHeight, std::vector<int64_t>(plan.outputWidth, 0)));

  // ---------------------------------------------------------------------------------------------
  // Three PIM objects for the whole layer. Each one has one slot of 16 values for EVERY PE:
  //   ifmVector    : 4096 PEs x 16 int16 values  (the 16 IFM values each PE multiplies in this iteration)
  //   filterVector : 4096 PEs x 16 int16 values  (the 16 filter values each PE multiplies in this iteration)
  //   accVector    : 4096 int64 values           (one accumulator per PE, i.e. one per group of 16 lanes)
  // filterVector and accVector are allocated ASSOCIATED with ifmVector, so element i of all three objects
  // sits in the same core, which is what makes the MAC valid.
  // ---------------------------------------------------------------------------------------------
  const uint64_t vectorElements = (uint64_t)plan.gridPEs * kOnCnnLanes;

  // Host-side copies of the three objects. We fill them and then copy them to the PIM objects.
  std::vector<int16_t> ifmHost(vectorElements, 0);
  std::vector<int16_t> filterHost(vectorElements, 0);
  std::vector<int64_t> accHost(plan.gridPEs, 0);
  const std::vector<int64_t> accZeros(plan.gridPEs, 0);

  size_t overflowCount = 0;
  int64_t worstOverflowValue = 0;

  // ---------------------------------------------------------------------------------------------
  // PREPARATION: flatten every IFM window and every filter into a plain list of windowLength values.
  // Flatten order (the same for windows and filters):  position = pixel * Cin + channel,
  //                                                     pixel    = kernelRow * Wf + kernelCol
  // so the list reads: [pixel0 ch0, pixel0 ch1, ..., pixel1 ch0, pixel1 ch1, ...].
  // Because windows and filters use the same order, value k of a window always meets value k of a filter.
  // ---------------------------------------------------------------------------------------------
  const int C = plan.gridCols;                // number of IFM windows processed in parallel (PE columns) = 16
  const int R = plan.gridRows;                // number of filters processed in parallel     (PE rows)    = 256
  const int M = kOnCnnLanes;                  // number of multipliers per PE                              = 16
  const int totalWindows = plan.totalWindows; // Hout * Wout
  const int Cout = plan.kernelDepth;
  const int Cin = plan.inputDepth;
  const int windowLength = plan.windowLength; // Cin * Hf * Wf

  // flatWindows[windowIndex][position]: all values the kernel sees for that output window (0 where it sees padding)
  std::vector<std::vector<int16_t>> flatWindows(totalWindows, std::vector<int16_t>(windowLength, 0));
  for (int windowIndex = 0; windowIndex < totalWindows; ++windowIndex)
  {
    const int outputRow = windowIndex / plan.outputWidth;
    const int outputCol = windowIndex % plan.outputWidth;
    int position = 0;
    for (int kernelRow = 0; kernelRow < plan.kernelHeight; ++kernelRow)
    {
      for (int kernelCol = 0; kernelCol < plan.kernelWidth; ++kernelCol)
      {
        const int inputRow = outputRow * plan.stride + kernelRow - plan.padding;
        const int inputCol = outputCol * plan.stride + kernelCol - plan.padding;
        const bool insideImage = (inputRow >= 0 && inputRow < plan.inputHeight && inputCol >= 0 && inputCol < plan.inputWidth);
        for (int channel = 0; channel < Cin; ++channel)
        {
          if (insideImage)
          {
            flatWindows[windowIndex][position] = oncnnCheckAndCastToInt16(inputMatrix[channel][inputRow][inputCol], "activation");
          }
          position++; // padding stays 0
        }
      }
    }
  }

  // flatFilters[filterIndex][position]: all weights of that filter, in the same order
  std::vector<std::vector<int16_t>> flatFilters(Cout, std::vector<int16_t>(windowLength, 0));
  for (int filterIndex = 0; filterIndex < Cout; ++filterIndex)
  {
    int position = 0;
    for (int kernelRow = 0; kernelRow < plan.kernelHeight; ++kernelRow)
    {
      for (int kernelCol = 0; kernelCol < plan.kernelWidth; ++kernelCol)
      {
        for (int channel = 0; channel < Cin; ++channel)
        {
          flatFilters[filterIndex][position] =
              oncnnCheckAndCastToInt16(oncnnGetWeight(kernelAccessor, filterIndex, channel, kernelRow, kernelCol), "weight");
          position++;
        }
      }
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Algorithm 3 of the paper, with the paper's names:
  //   for (w = 0; w < Hout*Wout; w += C)
  //     for (f = 0; f < Cout; f += R)
  //       for (c = 0; c < Cin*Hf*Wf; c += M)
  //         OUT[f][w] += IN[c] * W[f][c]
  // ---------------------------------------------------------------------------------------------

  // Per-layer byte counters for useful vs. idle-PE zero transfers
  uint64_t layerUsefulIfmFiltH2D = 0;
  uint64_t layerIdlePeIfmFiltH2D = 0;
  uint64_t layerTailLaneIfmFiltH2D = 0;
  uint64_t layerUsefulAccResetH2D = 0;
  uint64_t layerIdlePeAccResetH2D = 0;
  uint64_t layerUsefulAccReadD2H = 0;
  uint64_t layerIdlePeAccReadD2H = 0;

  // w = number of the FIRST IFM window of the current window block (the block holds windows w .. w+C-1)
  for (int w = 0; w < totalWindows; w += C)
  {
    // f = number of the FIRST filter of the current filter block (the block holds filters f .. f+R-1)
    for (int f = 0; f < Cout; f += R)
    {
      // Only the ACTIVE PEs of this pass get data and cores: activeRowsInPass filters x activeColsInPass windows.
      // They are numbered pe = filterRow * activeColsInPass + windowColumn, so they are always PE 0 .. activePEs-1.
      // PEs never talk to each other, so this compact numbering gives the same results as the full 256 x 16 grid.
      const int activeRowsInPass = std::min(R, Cout - f);
      const int activeColsInPass = std::min(C, totalWindows - w);
      const uint64_t activePEsInPass = (uint64_t)activeRowsInPass * (uint64_t)activeColsInPass;
      const uint64_t activeElements = activePEsInPass * M;

      OncnnPairObjects pairObjects;
      if (!oncnnAllocPairObjects(activePEsInPass, pairObjects))
      {
        std::cout << "ON-CNN Abort: could not allocate the PIM objects of this pass (w=" << w << ", f=" << f << ")" << std::endl;
        return;
      }

      // Start of one (window block, filter block) pair: every ACTIVE PE begins with an accumulator of 0.
      if (pimCopyHostToDevice((void *)accZeros.data(), pairObjects.acc, 0, activePEsInPass) != PIM_OK)
      {
        std::cout << "ON-CNN Abort: resetting the accumulators failed" << std::endl;
        oncnnFreePairObjects(pairObjects);
        return;
      }
      layerUsefulAccResetH2D += activePEsInPass * sizeof(int64_t);

      for (int c = 0; c < windowLength; c += M)
      {
        // STEP 1: fill ifmHost and filterHost for the active PEs only, 16 values per PE.
        //   PE (filterRow, windowColumn) gets values c .. c+15 of flattened window (w + windowColumn)
        //   and values c .. c+15 of flattened filter (f + filterRow).
        //   Only values behind the end of the window (last chunk) are zero-filled.
        for (int filterRow = 0; filterRow < activeRowsInPass; ++filterRow)
        {
          const int filterIndex = f + filterRow;
          for (int windowColumn = 0; windowColumn < activeColsInPass; ++windowColumn)
          {
            const int windowIndex = w + windowColumn;
            const int pe = filterRow * activeColsInPass + windowColumn;

            for (int lane = 0; lane < M; ++lane)
            {
              const int position = c + lane; // position inside the flattened window / filter
              int16_t ifmValue = 0;
              int16_t filterValue = 0;
              if (position < windowLength)
              {
                ifmValue = flatWindows[windowIndex][position];
                filterValue = flatFilters[filterIndex][position];
              }
              ifmHost[(size_t)pe * M + lane] = ifmValue;
              filterHost[(size_t)pe * M + lane] = filterValue;

              // Each lane transfers 2 bytes for the ifm + 2 bytes for the filter = 4 bytes H2D
              constexpr uint64_t kBytesPerLanePair = 2 * sizeof(int16_t);
              if (position >= windowLength)
              {
                layerTailLaneIfmFiltH2D += kBytesPerLanePair;
              }
              else
              {
                layerUsefulIfmFiltH2D += kBytesPerLanePair;
              }
            }
          }
        }

        // STEP 2: copy only the active part, then ONE MAC run on the active PEs.
        if (pimCopyHostToDevice((void *)ifmHost.data(), pairObjects.ifm, 0, activeElements) != PIM_OK ||
            pimCopyHostToDevice((void *)filterHost.data(), pairObjects.flt, 0, activeElements) != PIM_OK ||
            pimONCNNMac(pairObjects.ifm, pairObjects.flt, pairObjects.acc) != PIM_OK)
        {
          std::cout << "ON-CNN Abort: copy or MAC failed (w=" << w << ", f=" << f << ", c=" << c << ")" << std::endl;
          oncnnFreePairObjects(pairObjects);
          return;
        }
      } // end of the c loop: every accumulator now holds the complete dot product of its filter and window

      // Write the finished accumulators from the PEs into the acc object rows (once per block)
      // This api is responsible for counting acc read energy and delay
      // it is separated from pimONCNNMac because acc read DOES NOT always happen in every chunk. A PE may have multiple chunks
      if (pimONCNNAccWriteback(pairObjects.acc) != PIM_OK)
      {
        std::cout << "ON-CNN Abort: accumulator write-back failed" << std::endl;
        oncnnFreePairObjects(pairObjects);
        return;
      }

      // STEP 3: read back only the accumulators of the active PEs.
      if (pimCopyDeviceToHost(pairObjects.acc, (void *)accHost.data(), 0, activePEsInPass) != PIM_OK)
      {
        std::cout << "ON-CNN Abort: reading the accumulators failed" << std::endl;
        oncnnFreePairObjects(pairObjects);
        return;
      }
      layerUsefulAccReadD2H += activePEsInPass * sizeof(int64_t);

      for (int filterRow = 0; filterRow < activeRowsInPass; ++filterRow)
      {
        const int filterIndex = f + filterRow;
        for (int windowColumn = 0; windowColumn < activeColsInPass; ++windowColumn)
        {
          const int windowIndex = w + windowColumn;
          const int64_t value = accHost[filterRow * activeColsInPass + windowColumn];
          resultMatrix64[filterIndex][windowIndex / plan.outputWidth][windowIndex % plan.outputWidth] = value;
        }
      }

      oncnnFreePairObjects(pairObjects);
    } // end of the f loop
  } // end of the w loop

  // Record this layer's useful vs. idle-PE zero traffic in the logger
  oncnnGetTrafficLogger().recordLayer(
      kernelAccessor.isFC, Cin, Cout, plan.outputHeight, plan.outputWidth,
      layerUsefulIfmFiltH2D, layerIdlePeIfmFiltH2D, layerTailLaneIfmFiltH2D,
      layerUsefulAccResetH2D, layerIdlePeAccResetH2D,
      layerUsefulAccReadD2H, layerIdlePeAccReadD2H);

  // If this is an FC layer, requantize the 64-bit accumulated outputs to 32-bit int
  if (kernelAccessor.isFC)
  {
    oncnnRequantize64To32(resultMatrix64);
  }

  for (int filt = 0; filt < plan.kernelDepth; ++filt)
  {
    for (int r = 0; r < plan.outputHeight; ++r)
    {
      for (int c = 0; c < plan.outputWidth; ++c)
      {
        const int64_t value = resultMatrix64[filt][r][c];
        if (value < INT32_MIN || value > INT32_MAX)
        {
          ++overflowCount;
          worstOverflowValue = value;
        }
        resultMatrix[filt][r][c] = static_cast<int>(value);
      }
    }
  }

  // The accumulators are 64 bit, the result matrix holds int. Report values that do not fit.
  if (overflowCount > 0)
  {
    std::cout << "ON-CNN: int32 accumulator overflow count=" << overflowCount
              << " / " << (size_t)plan.kernelDepth * plan.totalWindows << " outputs (sample=" << worstOverflowValue << ")" << std::endl;
    if (oncnnEnvLong("ONCNN_STRICT", 0) != 0)
    {
      std::cout << "ON-CNN Abort: accumulator overflowed int32 with ONCNN_STRICT=1" << std::endl;
      std::exit(1);
    }
  }

  if (std::getenv("ONCNN_PRINT_EQ10"))
  {
    const uint64_t calls = oncnnEq10Calls(plan.kernelDepth, plan.outputHeight, plan.outputWidth, plan.inputDepth,
                                          plan.kernelHeight, plan.kernelWidth, plan.gridPEs);
    const uint64_t cyc = oncnnEq10Cycles(plan.kernelDepth, plan.outputHeight, plan.outputWidth, plan.inputDepth,
                                         plan.kernelHeight, plan.kernelWidth, plan.gridPEs);
    const double clkNs = oncnnClkNs();
    const char *variant = oncnnIsVariantSP() ? "SP" : "SS";
    std::cout << "ON-CNN Eq.10 expected: " << cyc << " cycles = " << cyc * clkNs * 1e-6
              << " ms | calls=" << calls << " (variant=" << variant
              << ", C_SOP=" << oncnnCsop() << ", PEs=" << plan.gridPEs << ", grid " << plan.gridRows << "x" << plan.gridCols << ")"
              << std::endl;
  }
}

// Overload 1: 3D kernelMatrix [Cout][Hf][Wf] (2D kernel per filter shared across channels, used by CSV loaders)
void conv2(std::vector<std::vector<std::vector<int>>> &inputMatrix,
           std::vector<std::vector<std::vector<int>>> &kernelMatrix,
           std::vector<std::vector<std::vector<int>>> &resultMatrix,
           int stride, int padding)
{
  OncnnKernelAccessor accessor;
  accessor.kernel3D = &kernelMatrix;
  accessor.kernel4D = nullptr;
  accessor.is4D = false;

  int kernelDepth = kernelMatrix.size();
  int kernelHeight = kernelMatrix[0].size();
  int kernelWidth = kernelMatrix[0][0].size();

  conv2ONCNN(inputMatrix, kernelDepth, kernelHeight, kernelWidth, accessor, resultMatrix, stride, padding);
}

// Overload 2: True 4D filters [Cout][Cin][Hf][Wf], as in the paper and test suite
void conv2(std::vector<std::vector<std::vector<int>>> &inputMatrix,
           std::vector<std::vector<std::vector<std::vector<int>>>> &kernel4D,
           std::vector<std::vector<std::vector<int>>> &resultMatrix,
           int stride, int padding)
{
  OncnnKernelAccessor accessor;
  accessor.kernel3D = nullptr;
  accessor.kernel4D = &kernel4D;
  accessor.is4D = true;

  int kernelDepth = kernel4D.size();
  int kernelHeight = kernel4D[0][0].size();
  int kernelWidth = kernel4D[0][0][0].size();

  conv2ONCNN(inputMatrix, kernelDepth, kernelHeight, kernelWidth, accessor, resultMatrix, stride, padding);
}

// =================================================================================================
// ON-CNN convolution, im2col + broadcast-filter mapping (alternative to conv2ONCNN above).
//  - ONE filter at a time; its 16 weights per run are a command constant (pimONCNNMacBcast): no filter PIM object,
//    no host->device copy of the filter.
//  - Each PE owns ONE IFM window (one column of the stacked im2col matrix). If there are more windows than PEs,
//    windows are processed in blocks of gridPEs.
//  - Matrix rows are stacked per channel: k = channel*Hf*Wf + kernelRow*Wf + kernelCol. A run = rows c..c+15 of
//    every window and of the filter, so all 16 products of a PE come from one window and one filter.
//  - FC layers keep the paper mapping (they have 1 window, this mapping would use 1 PE).
// =================================================================================================

// ifm: activePEs x 16 int16 values. acc: one int64 per PE (a group of 16 lanes), associated with ifm.
// There is no filter object: objs.flt stays -1 (oncnnFreePairObjects skips it).
inline bool oncnnAllocIfmAccObjects(uint64_t activePEs, OncnnPairObjects &objs)
{
  const uint64_t elements = activePEs * kOnCnnLanes;
  objs.ifm = pimAlloc(PIM_ALLOC_AUTO, elements, PIM_INT16);
  if (objs.ifm == -1)
  {
    return false;
  }
  objs.acc = pimAllocAssociatedGrouped(objs.ifm, PIM_INT64, kOnCnnLanes);
  if (objs.acc == -1)
  {
    oncnnFreePairObjects(objs);
    return false;
  }
  return true;
}

// ON-CNN fully-connected layer, broadcast-INPUT mapping (FC counterpart of conv2ONCNNIm2col).
//  - Each PE owns ONE OUTPUT NEURON (one weight row); the 16 input values of the run are a command constant.
//  - Neurons are processed in blocks of numPEs. Calls = ceil(neurons / PEs) * ceil(inputs / 16).
//  - Same conventions as the FC path of conv2ONCNN: input is [Cin = inputs][1][1], weights in kernelAccessor.dense2D.
void conv2ONCNNFcBcast(const std::vector<std::vector<std::vector<int>>> &inputMatrixIn,
                       int numNeurons, const OncnnKernelAccessor &kernelAccessor,
                       std::vector<std::vector<std::vector<int>>> &resultMatrix)
{
  std::vector<std::vector<std::vector<int>>> inputMatrix = inputMatrixIn; // local copy
  const int shift = oncnnRequantize(inputMatrix);
  if (shift > 0 && std::getenv("ONCNN_VERBOSE"))
    std::cout << "ON-CNN: activations right-shifted by " << shift << " to fit 16 bits" << std::endl;

  if (kernelAccessor.dense2D != nullptr)
  {
    const int wShift = oncnnRequantize2D(*kernelAccessor.dense2D);
    if (wShift > 0 && std::getenv("ONCNN_VERBOSE"))
      std::cout << "ON-CNN: FC weights right-shifted by " << wShift << " to fit 16 bits" << std::endl;
  }

  PimDeviceProperties deviceProp;
  if (pimGetDeviceProperties(&deviceProp) != PIM_OK)
  {
    std::cout << "Abort: pimGetDeviceProperties failed" << std::endl;
    exit(1);
  }
  if (deviceProp.numColPerSubarray % (kOnCnnLanes * 16) != 0)
  {
    std::cout << "Abort: numColPerSubarray must be a multiple of 256 for ON-CNN 16-lane groups" << std::endl;
    exit(1);
  }

  const uint64_t maxHardwarePEs = (uint64_t)deviceProp.numPIMCores * oncnnPEsPerCore();
  const uint64_t targetPEs = (uint64_t)oncnnEnvLong("ONCNN_TOTAL_PES", maxHardwarePEs);
  const uint64_t numPEs = std::min(maxHardwarePEs, targetPEs);

  const uint64_t pesPerRow = deviceProp.numColPerSubarray / (kOnCnnLanes * 16);
  if (pesPerRow != (uint64_t)oncnnPEsPerCore())
  {
    std::cout << "ON-CNN WARNING: one core row holds " << pesPerRow << " PEs (num_col_per_subarray="
              << deviceProp.numColPerSubarray << ") but the timing model assumes ONCNN_PES_PER_CORE="
              << oncnnPEsPerCore() << ". Results stay correct, but data placement and the timing/energy model disagree."
              << " Set num_col_per_subarray = " << (uint64_t)(kOnCnnLanes * 16) * oncnnPEsPerCore() << " to make them match." << std::endl;
  }

  const int M = kOnCnnLanes;
  const int numInputs = (int)inputMatrix.size(); // K
  const int N = numNeurons;                      // number of output neurons
  const int pesInGrid = (int)numPEs;

  resultMatrix.assign(N, std::vector<std::vector<int>>(1, std::vector<int>(1, 0)));
  std::vector<int64_t> result64(N, 0);

  std::vector<int16_t> inputFlat(numInputs, 0);
  for (int k = 0; k < numInputs; ++k)
    inputFlat[k] = oncnnCheckAndCastToInt16(inputMatrix[k][0][0], "activation");

  // Per-PE operand = WEIGHT row chunk. The input chunk is the broadcast.
  std::vector<int16_t> weightHost((size_t)pesInGrid * M, 0);
  std::vector<int64_t> accHost(pesInGrid, 0);
  const std::vector<int64_t> accZeros(pesInGrid, 0);
  std::vector<int16_t> inputChunk(M, 0);

  uint64_t layerUsefulIfmFiltH2D = 0;
  uint64_t layerIdlePeIfmFiltH2D = 0;
  uint64_t layerTailLaneIfmFiltH2D = 0;
  uint64_t layerUsefulAccResetH2D = 0;
  uint64_t layerIdlePeAccResetH2D = 0;
  uint64_t layerUsefulAccReadD2H = 0;
  uint64_t layerIdlePeAccReadD2H = 0;

  for (int n = 0; n < N; n += pesInGrid)
  {
    const int activePEsInPass = std::min(pesInGrid, N - n);
    const uint64_t activeElements = (uint64_t)activePEsInPass * M;

    OncnnPairObjects pairObjects; // objs.ifm holds the weights here; flt stays -1
    if (!oncnnAllocIfmAccObjects((uint64_t)activePEsInPass, pairObjects))
    {
      std::cout << "ON-CNN Abort: could not allocate the PIM objects of this pass (n=" << n << ")" << std::endl;
      return;
    }

    if (pimCopyHostToDevice((void *)accZeros.data(), pairObjects.acc, 0, activePEsInPass) != PIM_OK)
    {
      std::cout << "ON-CNN Abort: resetting the accumulators failed" << std::endl;
      oncnnFreePairObjects(pairObjects);
      return;
    }
    layerUsefulAccResetH2D += (uint64_t)activePEsInPass * sizeof(int64_t);

    for (int c = 0; c < numInputs; c += M)
    {
      const int validLanes = std::min(M, numInputs - c); // tail lanes are zero in BOTH operands

      for (int lane = 0; lane < M; ++lane)
        inputChunk[lane] = (lane < validLanes) ? inputFlat[c + lane] : 0;

      for (int pe = 0; pe < activePEsInPass; ++pe)
      {
        int16_t *dst = &weightHost[(size_t)pe * M];
        for (int lane = 0; lane < M; ++lane)
          dst[lane] = (lane < validLanes)
                          ? oncnnCheckAndCastToInt16(oncnnGetWeight(kernelAccessor, n + pe, c + lane, 0, 0), "weight")
                          : 0;
      }

      constexpr uint64_t kBytesPerLane = sizeof(int16_t);
      layerUsefulIfmFiltH2D += (uint64_t)activePEsInPass * validLanes * kBytesPerLane;
      layerTailLaneIfmFiltH2D += (uint64_t)activePEsInPass * (M - validLanes) * kBytesPerLane;

      if (pimCopyHostToDevice((void *)weightHost.data(), pairObjects.ifm, 0, activeElements) != PIM_OK ||
          pimONCNNMacBcast(pairObjects.ifm, inputChunk.data(), M, pairObjects.acc) != PIM_OK)
      {
        std::cout << "ON-CNN Abort: copy or MAC failed (n=" << n << ", c=" << c << ")" << std::endl;
        oncnnFreePairObjects(pairObjects);
        return;
      }

      // broadcast payload (16 x int16 = 32 B), charged by the simulator as H2D
      layerUsefulIfmFiltH2D += M * sizeof(int16_t);
    }

    if (pimONCNNAccWriteback(pairObjects.acc) != PIM_OK ||
        pimCopyDeviceToHost(pairObjects.acc, (void *)accHost.data(), 0, activePEsInPass) != PIM_OK)
    {
      std::cout << "ON-CNN Abort: accumulator write-back / read failed" << std::endl;
      oncnnFreePairObjects(pairObjects);
      return;
    }
    layerUsefulAccReadD2H += (uint64_t)activePEsInPass * sizeof(int64_t);

    for (int pe = 0; pe < activePEsInPass; ++pe)
      result64[n + pe] = accHost[pe];

    oncnnFreePairObjects(pairObjects);
  }

  oncnnGetTrafficLogger().recordLayer(
      /*isFC=*/true, numInputs, N, 1, 1,
      layerUsefulIfmFiltH2D, layerIdlePeIfmFiltH2D, layerTailLaneIfmFiltH2D,
      layerUsefulAccResetH2D, layerIdlePeAccResetH2D,
      layerUsefulAccReadD2H, layerIdlePeAccReadD2H);

  std::vector<std::vector<std::vector<int64_t>>> result64_3D(
      N, std::vector<std::vector<int64_t>>(1, std::vector<int64_t>(1, 0)));
  for (int i = 0; i < N; ++i)
    result64_3D[i][0][0] = result64[i];
  oncnnRequantize64To32(result64_3D);

  size_t overflowCount = 0;
  int64_t worstOverflowValue = 0;
  for (int i = 0; i < N; ++i)
  {
    const int64_t value = result64_3D[i][0][0];
    if (value < INT32_MIN || value > INT32_MAX)
    {
      ++overflowCount;
      worstOverflowValue = value;
    }
    resultMatrix[i][0][0] = static_cast<int>(value);
  }
  if (overflowCount > 0)
  {
    std::cout << "ON-CNN: int32 accumulator overflow count=" << overflowCount
              << " / " << N << " outputs (sample=" << worstOverflowValue << ")" << std::endl;
    if (oncnnEnvLong("ONCNN_STRICT", 0) != 0)
    {
      std::cout << "ON-CNN Abort: accumulator overflowed int32 with ONCNN_STRICT=1" << std::endl;
      std::exit(1);
    }
  }

  if (std::getenv("ONCNN_PRINT_EQ10"))
  {
    const uint64_t calls = oncnnCeilDiv((uint64_t)N, (uint64_t)pesInGrid) * oncnnCeilDiv((uint64_t)numInputs, (uint64_t)M);
    const uint64_t cyc = calls * (oncnnCsop() + 1);
    std::cout << "ON-CNN (FC, bcast input) expected: " << cyc << " cycles = " << cyc * oncnnClkNs() * 1e-6
              << " ms | calls=" << calls << " (C_SOP=" << oncnnCsop() << ", PEs=" << pesInGrid << ")" << std::endl;
  }
}

void conv2ONCNNIm2col(const std::vector<std::vector<std::vector<int>>> &inputMatrixIn,
                      int kernelDepth, int kernelHeight, int kernelWidth,
                      const OncnnKernelAccessor &kernelAccessor,
                      std::vector<std::vector<std::vector<int>>> &resultMatrix, int stride, int padding)
{
  // FC layers: 1 window. Parallelize over output neurons (one neuron per PE) and broadcast the input chunk.
  if (kernelAccessor.isFC)
  {
    conv2ONCNNFcBcast(inputMatrixIn, kernelDepth, kernelAccessor, resultMatrix);
    return;
  }

  std::vector<std::vector<std::vector<int>>> inputMatrix = inputMatrixIn; // local copy
  const int shift = oncnnRequantize(inputMatrix);
  if (shift > 0 && std::getenv("ONCNN_VERBOSE"))
    std::cout << "ON-CNN: activations right-shifted by " << shift << " to fit 16 bits" << std::endl;

  PimDeviceProperties deviceProp;
  if (pimGetDeviceProperties(&deviceProp) != PIM_OK)
  {
    std::cout << "Abort: pimGetDeviceProperties failed" << std::endl;
    exit(1);
  }
  // 16-lane groups must not straddle a row region (16-bit elements)
  if (deviceProp.numColPerSubarray % (kOnCnnLanes * 16) != 0)
  {
    std::cout << "Abort: numColPerSubarray must be a multiple of 256 for ON-CNN 16-lane groups" << std::endl;
    exit(1);
  }

  const uint64_t maxHardwarePEs = (uint64_t)deviceProp.numPIMCores * oncnnPEsPerCore();
  const uint64_t targetPEs = (uint64_t)oncnnEnvLong("ONCNN_TOTAL_PES", maxHardwarePEs);
  const uint64_t numPEs = std::min(maxHardwarePEs, targetPEs);

  const uint64_t pesPerRow = deviceProp.numColPerSubarray / (kOnCnnLanes * 16);
  if (pesPerRow != (uint64_t)oncnnPEsPerCore())
  {
    std::cout << "ON-CNN WARNING: one core row holds " << pesPerRow << " PEs (num_col_per_subarray="
              << deviceProp.numColPerSubarray << ") but the timing model assumes ONCNN_PES_PER_CORE="
              << oncnnPEsPerCore() << ". Results stay correct, but data placement and the timing/energy model disagree."
              << " Set num_col_per_subarray = " << (uint64_t)(kOnCnnLanes * 16) * oncnnPEsPerCore() << " to make them match." << std::endl;
  }

  const OncnnLayerPlan plan = oncnnMakeLayerPlan(inputMatrix, kernelDepth, kernelHeight, kernelWidth,
                                                 stride, padding, numPEs);

  resultMatrix.assign(plan.kernelDepth,
                      std::vector<std::vector<int>>(plan.outputHeight, std::vector<int>(plan.outputWidth, 0)));
  std::vector<std::vector<std::vector<int64_t>>> resultMatrix64(
      plan.kernelDepth, std::vector<std::vector<int64_t>>(plan.outputHeight, std::vector<int64_t>(plan.outputWidth, 0)));

  const int M = kOnCnnLanes;                  // multipliers per PE = 16
  const int totalWindows = plan.totalWindows; // Hout * Wout = number of im2col columns
  const int Cout = plan.kernelDepth;
  const int Cin = plan.inputDepth;
  const int windowLength = plan.windowLength; // Cin * Hf * Wf = number of im2col rows
  const int pesInGrid = plan.gridPEs;         // PEs available: each one owns one window of a block
  const int tapsPerChannel = plan.kernelHeight * plan.kernelWidth;

  // Host-side copies of the PIM objects. The filter has NO host copy: only the 16-weight payload of a command.
  const uint64_t vectorElements = (uint64_t)pesInGrid * kOnCnnLanes;
  std::vector<int16_t> ifmHost(vectorElements, 0); // 16 int16 per PE = rows c..c+15 of this PE's window
  std::vector<int64_t> accHost(pesInGrid, 0);
  const std::vector<int64_t> accZeros(pesInGrid, 0);
  std::vector<int16_t> filterChunk(M, 0); // the 16 broadcast weights of the current run

  size_t overflowCount = 0;
  int64_t worstOverflowValue = 0;

  // ---------------------------------------------------------------------------------------------
  // PREPARATION (im2col), with the existing decomposeMatrix, one channel at a time.
  //   decomp[kernelRow * Wf + kernelCol][window]  (window = outputRow * outputWidth + outputCol)
  // Channel c goes to k = c * tapsPerChannel + (kernelRow * Wf + kernelCol): channels stacked on top of each other.
  // flatWindows is window-major (one contiguous row per PE) and int16. flatFilters uses the SAME k order.
  // ---------------------------------------------------------------------------------------------
  std::vector<std::vector<int16_t>> flatWindows(totalWindows, std::vector<int16_t>(windowLength, 0));
  {
    // decomposeMatrix needs a PRE-PADDED channel and the UNPADDED size as matrixRow/matrixColumn.
    // The border stays 0 for all channels: only the interior is overwritten.
    const int paddedHeight = plan.inputHeight + 2 * plan.padding;
    const int paddedWidth = plan.inputWidth + 2 * plan.padding;
    std::vector<std::vector<int>> paddedChannel(paddedHeight, std::vector<int>(paddedWidth, 0));
    std::vector<std::vector<int>> decomp;

    for (int channel = 0; channel < Cin; ++channel)
    {
      for (int r = 0; r < plan.inputHeight; ++r)
        for (int col = 0; col < plan.inputWidth; ++col)
          paddedChannel[r + plan.padding][col + plan.padding] = inputMatrix[channel][r][col];

      decomp.clear(); // decomposeMatrix only resizes, so start from an empty matrix
      decomposeMatrix(plan.inputHeight, plan.inputWidth, plan.kernelHeight, plan.kernelWidth,
                      plan.stride, plan.padding, paddedChannel, decomp);

      if ((int)decomp.size() != tapsPerChannel || (int)decomp[0].size() != totalWindows)
      {
        std::cout << "ON-CNN Abort: decomposeMatrix returned " << decomp.size() << " x "
                  << (decomp.empty() ? 0 : decomp[0].size()) << " but expected "
                  << tapsPerChannel << " x " << totalWindows << std::endl;
        return;
      }

      for (int windowIndex = 0; windowIndex < totalWindows; ++windowIndex)
        for (int tap = 0; tap < tapsPerChannel; ++tap)
          flatWindows[windowIndex][channel * tapsPerChannel + tap] =
              oncnnCheckAndCastToInt16(decomp[tap][windowIndex], "activation");
    }
  }

  std::vector<std::vector<int16_t>> flatFilters(Cout, std::vector<int16_t>(windowLength, 0));
  for (int filterIndex = 0; filterIndex < Cout; ++filterIndex)
  {
    for (int channel = 0; channel < Cin; ++channel)
    {
      for (int kernelRow = 0; kernelRow < plan.kernelHeight; ++kernelRow)
      {
        for (int kernelCol = 0; kernelCol < plan.kernelWidth; ++kernelCol)
        {
          const int position = channel * tapsPerChannel + kernelRow * plan.kernelWidth + kernelCol;
          flatFilters[filterIndex][position] =
              oncnnCheckAndCastToInt16(oncnnGetWeight(kernelAccessor, filterIndex, channel, kernelRow, kernelCol), "weight");
        }
      }
    }
  }

  // ---------------------------------------------------------------------------------------------
  // Loop nest:
  //   for window block (gridPEs windows, window w+pe on PE pe)
  //     for filter f                       <- ONE filter for all PEs
  //       for c in 0..windowLength step 16 <- rows c..c+15 of every window and of the filter
  //         acc[pe] += SOP16(window[pe][c..c+15], filter[f][c..c+15])
  // ---------------------------------------------------------------------------------------------
  uint64_t layerUsefulIfmFiltH2D = 0;
  uint64_t layerIdlePeIfmFiltH2D = 0;
  uint64_t layerTailLaneIfmFiltH2D = 0;
  uint64_t layerUsefulAccResetH2D = 0;
  uint64_t layerIdlePeAccResetH2D = 0;
  uint64_t layerUsefulAccReadD2H = 0;
  uint64_t layerIdlePeAccReadD2H = 0;

  for (int w = 0; w < totalWindows; w += pesInGrid)
  {
    const int activePEsInPass = std::min(pesInGrid, totalWindows - w);
    const uint64_t activeElements = (uint64_t)activePEsInPass * M;

    for (int f = 0; f < Cout; ++f)
    {
      OncnnPairObjects pairObjects; // only ifm and acc are allocated (flt stays -1)
      if (!oncnnAllocIfmAccObjects((uint64_t)activePEsInPass, pairObjects))
      {
        std::cout << "ON-CNN Abort: could not allocate the PIM objects of this pass (w=" << w << ", f=" << f << ")" << std::endl;
        return;
      }

      // Start of a (window block, filter) pair: every active PE begins with accumulator 0.
      if (pimCopyHostToDevice((void *)accZeros.data(), pairObjects.acc, 0, activePEsInPass) != PIM_OK)
      {
        std::cout << "ON-CNN Abort: resetting the accumulators failed" << std::endl;
        oncnnFreePairObjects(pairObjects);
        return;
      }
      layerUsefulAccResetH2D += (uint64_t)activePEsInPass * sizeof(int64_t);

      for (int c = 0; c < windowLength; c += M)
      {
        // Real rows in this chunk (the last chunk may have fewer than 16, the rest is zero in BOTH operands)
        const int validLanes = std::min(M, windowLength - c);

        // The 16 weights of this run: identical for every PE, sent once with the command (the "broadcast")
        for (int lane = 0; lane < M; ++lane)
          filterChunk[lane] = (lane < validLanes) ? flatFilters[f][c + lane] : 0;

        // Rows c..c+15 of the window owned by each PE
        for (int pe = 0; pe < activePEsInPass; ++pe)
        {
          const int16_t *windowRows = flatWindows[w + pe].data() + c;
          int16_t *ifmDst = &ifmHost[(size_t)pe * M];
          for (int lane = 0; lane < M; ++lane)
            ifmDst[lane] = (lane < validLanes) ? windowRows[lane] : 0;
        }

        // Only the ifm is copied host->device (2 bytes per lane). The filter chunk costs no per-PE copy.
        constexpr uint64_t kBytesPerLane = sizeof(int16_t);
        layerUsefulIfmFiltH2D += (uint64_t)activePEsInPass * validLanes * kBytesPerLane;
        layerTailLaneIfmFiltH2D += (uint64_t)activePEsInPass * (M - validLanes) * kBytesPerLane;

        if (pimCopyHostToDevice((void *)ifmHost.data(), pairObjects.ifm, 0, activeElements) != PIM_OK ||
            pimONCNNMacBcast(pairObjects.ifm, filterChunk.data(), M, pairObjects.acc) != PIM_OK)
        {
          std::cout << "ON-CNN Abort: copy or MAC failed (w=" << w << ", f=" << f << ", c=" << c << ")" << std::endl;
          oncnnFreePairObjects(pairObjects);
          return;
        }

        uint64_t bytesForFilterVectorBroadcast = 32;
        layerUsefulIfmFiltH2D += bytesForFilterVectorBroadcast;
      } // end of c loop: acc[pe] = full dot product of filter f and window w+pe

      if (pimONCNNAccWriteback(pairObjects.acc) != PIM_OK)
      {
        std::cout << "ON-CNN Abort: accumulator write-back failed" << std::endl;
        oncnnFreePairObjects(pairObjects);
        return;
      }

      if (pimCopyDeviceToHost(pairObjects.acc, (void *)accHost.data(), 0, activePEsInPass) != PIM_OK)
      {
        std::cout << "ON-CNN Abort: reading the accumulators failed" << std::endl;
        oncnnFreePairObjects(pairObjects);
        return;
      }
      layerUsefulAccReadD2H += (uint64_t)activePEsInPass * sizeof(int64_t);

      // PE pe finished window w+pe of filter f
      for (int pe = 0; pe < activePEsInPass; ++pe)
      {
        const int windowIndex = w + pe;
        resultMatrix64[f][windowIndex / plan.outputWidth][windowIndex % plan.outputWidth] = accHost[pe];
      }

      oncnnFreePairObjects(pairObjects);
    } // end of f loop
  } // end of window-block loop

  oncnnGetTrafficLogger().recordLayer(
      kernelAccessor.isFC, Cin, Cout, plan.outputHeight, plan.outputWidth,
      layerUsefulIfmFiltH2D, layerIdlePeIfmFiltH2D, layerTailLaneIfmFiltH2D,
      layerUsefulAccResetH2D, layerIdlePeAccResetH2D,
      layerUsefulAccReadD2H, layerIdlePeAccReadD2H);

  for (int filt = 0; filt < plan.kernelDepth; ++filt)
  {
    for (int r = 0; r < plan.outputHeight; ++r)
    {
      for (int c = 0; c < plan.outputWidth; ++c)
      {
        const int64_t value = resultMatrix64[filt][r][c];
        if (value < INT32_MIN || value > INT32_MAX)
        {
          ++overflowCount;
          worstOverflowValue = value;
        }
        resultMatrix[filt][r][c] = static_cast<int>(value);
      }
    }
  }

  if (overflowCount > 0)
  {
    std::cout << "ON-CNN: int32 accumulator overflow count=" << overflowCount
              << " / " << (size_t)plan.kernelDepth * plan.totalWindows << " outputs (sample=" << worstOverflowValue << ")" << std::endl;
    if (oncnnEnvLong("ONCNN_STRICT", 0) != 0)
    {
      std::cout << "ON-CNN Abort: accumulator overflowed int32 with ONCNN_STRICT=1" << std::endl;
      std::exit(1);
    }
  }

  if (std::getenv("ONCNN_PRINT_EQ10"))
  {
    // Expected MAC calls of THIS mapping (not Eq. 10 of the paper, the grid quantization differs):
    //   calls = Cout * ceil(windows / PEs) * ceil(K / 16)
    const uint64_t calls = (uint64_t)Cout * oncnnCeilDiv((uint64_t)totalWindows, (uint64_t)pesInGrid) *
                           oncnnCeilDiv((uint64_t)windowLength, (uint64_t)M);
    const uint64_t cyc = calls * (oncnnCsop() + 1); // oncnnCsop() excludes the reset cycle
    const double clkNs = oncnnClkNs();
    const char *variant = oncnnIsVariantSP() ? "SP" : "SS";
    std::cout << "ON-CNN (im2col+bcast) expected: " << cyc << " cycles = " << cyc * clkNs * 1e-6
              << " ms | calls=" << calls << " (variant=" << variant
              << ", C_SOP=" << oncnnCsop() << ", PEs=" << pesInGrid << ")" << std::endl;
  }
}

// Overload 1: 3D kernelMatrix [Cout][Hf][Wf] (same call shape as conv2, im2col + broadcast mapping)
void conv2Im2col(std::vector<std::vector<std::vector<int>>> &inputMatrix,
                 std::vector<std::vector<std::vector<int>>> &kernelMatrix,
                 std::vector<std::vector<std::vector<int>>> &resultMatrix,
                 int stride, int padding)
{
  OncnnKernelAccessor accessor;
  accessor.kernel3D = &kernelMatrix;
  accessor.kernel4D = nullptr;
  accessor.is4D = false;

  int kernelDepth = kernelMatrix.size();
  int kernelHeight = kernelMatrix[0].size();
  int kernelWidth = kernelMatrix[0][0].size();

  conv2ONCNNIm2col(inputMatrix, kernelDepth, kernelHeight, kernelWidth, accessor, resultMatrix, stride, padding);
}

// Overload 2: True 4D filters [Cout][Cin][Hf][Wf] (same call shape as conv2, im2col + broadcast mapping)
void conv2Im2col(std::vector<std::vector<std::vector<int>>> &inputMatrix,
                 std::vector<std::vector<std::vector<std::vector<int>>>> &kernel4D,
                 std::vector<std::vector<std::vector<int>>> &resultMatrix,
                 int stride, int padding)
{
  OncnnKernelAccessor accessor;
  accessor.kernel3D = nullptr;
  accessor.kernel4D = &kernel4D;
  accessor.is4D = true;

  int kernelDepth = kernel4D.size();
  int kernelHeight = kernel4D[0][0].size();
  int kernelWidth = kernel4D[0][0][0].size();

  conv2ONCNNIm2col(inputMatrix, kernelDepth, kernelHeight, kernelWidth, accessor, resultMatrix, stride, padding);
}

// ---- aggregateConv, from the baseline utilML.h (BASELINE_CONV_INT32 setting) ----
#define CONV_PIM_TYPE PIM_INT32
typedef int32_t ConvHostType;

// Sum the per-channel partial results with a pairwise reduction tree on PIM.
// The PIM objects are CONV_PIM_TYPE, so the data is held in a working copy (data16) of the conv element type on the host.
void aggregateConv(std::vector<int> &inputVector, std::vector<int> &outputVector, unsigned hopSize)
{
  // 16-bit working copy of the partial sums
  std::vector<ConvHostType> data16(inputVector.size());
  for (size_t k = 0; k < inputVector.size(); ++k)
  {
    data16[k] = static_cast<ConvHostType>(inputVector[k]);
  }

  uint64_t numChunks = data16.size() / hopSize;
  uint64_t remChunk = numChunks;
  while (remChunk > 1)
  {
    uint64_t reduceChunks = remChunk;
    std::vector<ConvHostType> tempVector16(hopSize, 0);

    // If remChunk is odd, save the last chunk and exclude from current level reduction
    if (remChunk % 2)
    {
      std::copy(data16.end() - hopSize, data16.end(), tempVector16.begin());
      reduceChunks = remChunk - 1;
    }

    uint64_t length = (reduceChunks / 2) * hopSize;

    PimObjId srcObj = pimAlloc(PIM_ALLOC_AUTO, length, CONV_PIM_TYPE);
    PimObjId dstObj = pimAllocAssociated(srcObj, CONV_PIM_TYPE);

    if (srcObj == -1 || dstObj == -1)
    {
      std::cerr << "Function: " << __func__ << "Abort: pimAlloc failed\n";
      return;
    }

    pimCopyHostToDevice((void *)data16.data(), srcObj);            // left halves
    pimCopyHostToDevice((void *)(data16.data() + length), dstObj); // right halves

    pimAdd(srcObj, dstObj, dstObj);
    data16.resize(length);
    pimCopyDeviceToHost(dstObj, data16.data());

    pimFree(srcObj);
    pimFree(dstObj);

    // If we saved a leftover chunk, add it to the result
    if (reduceChunks != remChunk)
    {
      PimObjId finalSrc = pimAlloc(PIM_ALLOC_AUTO, hopSize, CONV_PIM_TYPE);
      PimObjId finalDst = pimAllocAssociated(finalSrc, CONV_PIM_TYPE);

      if (finalSrc == -1 || finalDst == -1)
      {
        std::cerr << "Function: " << __func__ << "Abort: final PIM alloc failed\n";
        return;
      }

      pimCopyHostToDevice(data16.data(), finalSrc);
      pimCopyHostToDevice(tempVector16.data(), finalDst);
      pimAdd(finalSrc, finalDst, finalDst);
      pimCopyDeviceToHost(finalDst, data16.data());

      pimFree(finalSrc);
      pimFree(finalDst);
    }
    remChunk = reduceChunks / 2;
  }

  // widen back to int for the rest of the program
  outputVector.assign(data16.begin(), data16.end());
}

// =================================================================================================
// ON-CNN im2col, "baseline style" (partial results + aggregateConv).
//  - im2col is done per input channel (separate matrices, one row per kernel position).
//  - One MAC run = ONE kernel position x up to 16 channels, over ALL windows at once.
//    Element w of the vector belongs to window w; the runtime spreads the windows over the PEs.
//  - The 16 weights (same filter, same position, same 16 channels) are broadcast with the command.
//  - No sum is kept in a PE between runs: every run produces its own partial vector (one value per window).
//  - aggregateConv adds the partial vectors: Hf*Wf*ceil(Cin/16) of them per filter.
// =================================================================================================

// Bytes moved by aggregateConv (same tree walk, int32 elements), only for the traffic logger
inline void oncnnCountAggregateBytes(uint64_t numChunks, uint64_t hopSize, uint64_t &h2d, uint64_t &d2h)
{
  const uint64_t chunkBytes = hopSize * sizeof(ConvHostType);
  uint64_t rem = numChunks;
  while (rem > 1)
  {
    const uint64_t reduce = rem - (rem % 2);
    h2d += reduce * chunkBytes;
    d2h += (reduce / 2) * chunkBytes;
    if (rem % 2)
    {
      h2d += 2 * chunkBytes;
      d2h += chunkBytes;
    }
    rem = reduce / 2;
  }
}

void conv2ONCNNIm2colBaseline(const std::vector<std::vector<std::vector<int>>> &inputMatrixIn,
                              int kernelDepth, int kernelHeight, int kernelWidth,
                              const OncnnKernelAccessor &kernelAccessor,
                              std::vector<std::vector<std::vector<int>>> &resultMatrix, int stride, int padding)
{
  // FC layers have one window: keep the broadcast-input FC version
  if (kernelAccessor.isFC)
  {
    conv2ONCNNFcBcast(inputMatrixIn, kernelDepth, kernelAccessor, resultMatrix);
    return;
  }

  std::vector<std::vector<std::vector<int>>> inputMatrix = inputMatrixIn; // local copy
  oncnnRequantize(inputMatrix);

  PimDeviceProperties deviceProp;
  if (pimGetDeviceProperties(&deviceProp) != PIM_OK)
  {
    std::cout << "Abort: pimGetDeviceProperties failed" << std::endl;
    exit(1);
  }
  if (deviceProp.numColPerSubarray % (kOnCnnLanes * 16) != 0)
  {
    std::cout << "Abort: numColPerSubarray must be a multiple of 256 for ON-CNN 16-lane groups" << std::endl;
    exit(1);
  }

  const int M = kOnCnnLanes;
  const int Cin = (int)inputMatrix.size();
  const int inputHeight = (int)inputMatrix[0].size();
  const int inputWidth = (int)inputMatrix[0][0].size();
  const int outputHeight = (inputHeight + 2 * padding - kernelHeight) / stride + 1;
  const int outputWidth = (inputWidth + 2 * padding - kernelWidth) / stride + 1;
  const int windows = outputHeight * outputWidth;      // = hopSize of aggregateConv
  const int positions = kernelHeight * kernelWidth;    // rows of one channel's im2col matrix
  const int channelGroups = (int)oncnnCeilDiv(Cin, M); // groups of up to 16 channels
  const int numPartials = positions * channelGroups;   // partial vectors per filter

  // ---- im2col: one matrix per channel, decomp[channel][position][window] (same calls as the baseline) ----
  std::vector<std::vector<std::vector<int>>> decomp(Cin);
  for (int ch = 0; ch < Cin; ++ch)
  {
    std::vector<std::vector<int>> paddedChannel(inputHeight + 2 * padding, std::vector<int>(inputWidth + 2 * padding, 0));
    for (int r = 0; r < inputHeight; ++r)
      for (int c = 0; c < inputWidth; ++c)
        paddedChannel[r + padding][c + padding] = inputMatrix[ch][r][c];
    decomposeMatrix(inputHeight + 2 * padding, inputWidth + 2 * padding, kernelHeight, kernelWidth, stride, 0, paddedChannel, decomp[ch]);
  }

  resultMatrix.assign(kernelDepth, std::vector<std::vector<int>>(outputHeight, std::vector<int>(outputWidth, 0)));

  // ---- PIM objects: one block = at most one window per PE, so every MAC call is a single wave ----
  const uint64_t elements = (uint64_t)windows * M; // size of the host buffer (all windows)
  const int blockSize = (int)std::min<uint64_t>(windows, (uint64_t)deviceProp.numPIMCores * oncnnPEsPerCore());
  const int tailSize = windows % blockSize; // windows left for the last block
  OncnnPairObjects fullObjs, tailObjs;      // ifm + acc only, flt stays -1
  if (!oncnnAllocIfmAccObjects((uint64_t)blockSize, fullObjs) ||
      (tailSize > 0 && !oncnnAllocIfmAccObjects((uint64_t)tailSize, tailObjs)))
  {
    std::cout << "ON-CNN Abort: could not allocate PIM objects" << std::endl;
    oncnnFreePairObjects(fullObjs);
    return;
  }

  std::vector<int16_t> ifmHost(elements, 0);

  std::vector<int64_t> accZero(windows, 0); // used to clear acc before every run
  std::vector<int64_t> accHost(windows, 0);
  std::vector<int16_t> filterChunk(M, 0);
  std::vector<int> partials((size_t)numPartials * windows, 0);

  uint64_t usefulH2D = 0, tailH2D = 0, aggH2D = 0, readD2H = 0, aggD2H = 0;

  for (int f = 0; f < kernelDepth; ++f)
  {
    for (int pos = 0; pos < positions; ++pos)
    {
      for (int g = 0; g < channelGroups; ++g)
      {
        const int firstChannel = g * M;
        const int validLanes = std::min(M, Cin - firstChannel);

        // broadcast operand: weights of this filter at this position for these channels
        for (int lane = 0; lane < M; ++lane)
          filterChunk[lane] = (lane < validLanes)
                                  ? oncnnCheckAndCastToInt16(oncnnGetWeight(kernelAccessor, f, firstChannel + lane,
                                                                            pos / kernelWidth, pos % kernelWidth),
                                                             "weight")
                                  : 0;

        // distributed operand: row `pos` of the channel matrices, element w goes to slot w
        for (int w = 0; w < windows; ++w)
          for (int lane = 0; lane < M; ++lane)
            ifmHost[(size_t)w * M + lane] =
                (lane < validLanes) ? oncnnCheckAndCastToInt16(decomp[firstChannel + lane][pos][w], "activation") : 0;

        for (int w0 = 0; w0 < windows; w0 += blockSize)
        {
          const int blockW = std::min(blockSize, windows - w0);
          OncnnPairObjects &objs = (blockW == blockSize) ? fullObjs : tailObjs;

          // pimONCNNMacBcast does acc += ..., so clear acc first to get a pure partial result
          if (pimCopyHostToDevice((void *)(ifmHost.data() + (size_t)w0 * M), objs.ifm) != PIM_OK ||
              pimCopyHostToDevice((void *)accZero.data(), objs.acc) != PIM_OK ||
              pimONCNNMacBcast(objs.ifm, filterChunk.data(), M, objs.acc) != PIM_OK ||
              pimONCNNAccWriteback(objs.acc) != PIM_OK ||
              pimCopyDeviceToHost(objs.acc, (void *)(accHost.data() + w0)) != PIM_OK)
          {
            std::cout << "ON-CNN Abort: run failed (f=" << f << ", pos=" << pos << ", group=" << g << ")" << std::endl;
            oncnnFreePairObjects(fullObjs);
            oncnnFreePairObjects(tailObjs);
            return;
          }

          usefulH2D += (uint64_t)blockW * validLanes * sizeof(int16_t) + M * sizeof(int16_t); // ifm + broadcast payload
          tailH2D += (uint64_t)blockW * (M - validLanes) * sizeof(int16_t);
          readD2H += (uint64_t)blockW * sizeof(int64_t);
          aggH2D += (uint64_t)blockW * sizeof(int64_t); // acc reset from host
        }

        // Narrowing to int32 wraps modulo 2^32; the final sum is still exact if it fits in int32
        int *partial = &partials[(size_t)(pos * channelGroups + g) * windows];
        for (int w = 0; w < windows; ++w)
          partial[w] = static_cast<int>(accHost[w]);
      }
    }

    std::vector<int> summed;
    aggregateConv(partials, summed, windows);
    oncnnCountAggregateBytes(numPartials, windows, aggH2D, aggD2H);

    for (int w = 0; w < windows; ++w)
      resultMatrix[f][w / outputWidth][w % outputWidth] = summed[w];
  }

  oncnnFreePairObjects(fullObjs);
  oncnnFreePairObjects(tailObjs);

  // In the log line, "acc reset" H2D = aggregateConv H2D, and acc read D2H = partials + aggregateConv D2H
  oncnnGetTrafficLogger().recordLayer(false, Cin, kernelDepth, outputHeight, outputWidth,
                                      usefulH2D, 0, tailH2D, aggH2D, 0, readD2H + aggD2H, 0);
}

// Overload 1: 3D kernel [Cout][Hf][Wf]
void conv2Im2colBaseline(std::vector<std::vector<std::vector<int>>> &inputMatrix,
                         std::vector<std::vector<std::vector<int>>> &kernelMatrix,
                         std::vector<std::vector<std::vector<int>>> &resultMatrix,
                         int stride, int padding)
{
  OncnnKernelAccessor accessor;
  accessor.kernel3D = &kernelMatrix;
  conv2ONCNNIm2colBaseline(inputMatrix, (int)kernelMatrix.size(), (int)kernelMatrix[0].size(),
                           (int)kernelMatrix[0][0].size(), accessor, resultMatrix, stride, padding);
}

// Overload 2: 4D kernel [Cout][Cin][Hf][Wf]
void conv2Im2colBaseline(std::vector<std::vector<std::vector<int>>> &inputMatrix,
                         std::vector<std::vector<std::vector<std::vector<int>>>> &kernel4D,
                         std::vector<std::vector<std::vector<int>>> &resultMatrix,
                         int stride, int padding)
{
  OncnnKernelAccessor accessor;
  accessor.kernel4D = &kernel4D;
  accessor.is4D = true;
  conv2ONCNNIm2colBaseline(inputMatrix, (int)kernel4D.size(), (int)kernel4D[0][0].size(),
                           (int)kernel4D[0][0][0].size(), accessor, resultMatrix, stride, padding);
}

// Execute an FC (Dense) layer on the ON-CNN PE grid by treating GEMV(row, col)
// as a 1x1 convolution with Cin = col, Cout = row, H = W = 1, and 1 active PE column.
// Note: in PIMeval's gemv(row, col, srcVector, srcMatrix, dst),
//       srcVector has length `col` (inputs) and srcMatrix has shape [col][row].
void gemvONCNN(uint64_t row, uint64_t col,
               const std::vector<int> &srcVector,
               std::vector<std::vector<int>> &srcMatrix,
               std::vector<int> &dst)
{
  // Reshape 1D input [col] -> 3D IFM [Cin = col][H = 1][W = 1]
  std::vector<std::vector<std::vector<int>>> ifm3D(
      col, std::vector<std::vector<int>>(1, std::vector<int>(1, 0)));
  for (uint64_t c = 0; c < col && c < srcVector.size(); ++c)
  {
    ifm3D[c][0][0] = srcVector[c];
  }

  // Pass the 2D matrix directly via the accessor and flip the isFC switch
  OncnnKernelAccessor accessor;
  accessor.dense2D = &srcMatrix;
  accessor.isFC = true;

  // Run on ON-CNN PEs (uses windowColumn = 0 across 256 filterRows per pass)
  std::vector<std::vector<std::vector<int>>> result3D;
  conv2ONCNN(ifm3D, (int)row, 1, 1, accessor, result3D, /*stride=*/1, /*padding=*/0);

  // Unpack 3D output [row][1][1] -> 1D dst [row]
  dst.resize(row);
  for (uint64_t r = 0; r < row; ++r)
  {
    dst[r] = result3D[r][0][0];
  }
}

void gemvONCNNBcast(uint64_t row, uint64_t col,
                    const std::vector<int> &srcVector,
                    std::vector<std::vector<int>> &srcMatrix,
                    std::vector<int> &dst)
{
  std::vector<std::vector<std::vector<int>>> ifm3D(
      col, std::vector<std::vector<int>>(1, std::vector<int>(1, 0)));
  for (uint64_t c = 0; c < col && c < srcVector.size(); ++c)
    ifm3D[c][0][0] = srcVector[c];

  OncnnKernelAccessor accessor;
  accessor.dense2D = &srcMatrix;
  accessor.isFC = true;

  std::vector<std::vector<std::vector<int>>> result3D;
  conv2ONCNNFcBcast(ifm3D, (int)row, accessor, result3D);

  dst.resize(row);
  for (uint64_t r = 0; r < row; ++r)
    dst[r] = result3D[r][0][0];
}

// This should work for bitSIMD or any PIM that requires vertical data layout.
// Perform the Max Pool operation in PIM for the given input matrix.
// The function allocates the necessary PIM objects, copies the data from host to PIM, and performs Max operation.
// The max results from pimObjectList[0] are then copied from the PIM (device) to Host.
void maxPool(const std::vector<std::vector<int>> &inputMatrix, std::vector<int> &outputMatrix)
{
  if (inputMatrix.empty())
  {
    return;
  }
  int numRows = inputMatrix.size();
  int numCols = inputMatrix[0].size();

  std::vector<PimObjId> pimObjectList(numRows);
  PimObjId obj1 = pimAlloc(PIM_ALLOC_AUTO, numCols, PIM_INT32);
  if (obj1 == -1)
  {
    std::cout << "Function: " << __func__ << "Abort: pimAlloc failed for obj1" << std::endl;
    return;
  }
  pimObjectList[0] = obj1;
  for (int i = 1; i < numRows; i++)
  {
    PimObjId obj = pimAllocAssociated(pimObjectList[0], PIM_INT32);
    if (obj == -1)
    {
      std::cout << "Function: " << __func__ << "Abort: pimAllocAssociated failed for obj at i=" << i << std::endl;
      return;
    }
    pimObjectList[i] = obj;
  }

  for (uint64_t i = 0; i < pimObjectList.size(); i++)
  {
    PimStatus status = pimCopyHostToDevice((void *)inputMatrix[i].data(), pimObjectList[i]);
    if (status != PIM_OK)
    {
      std::cout << "Function: " << __func__ << "Abort: pimCopyHostToDevice failed between inputMatrix and pimObjectList at i=" << i << std::endl;
      return;
    }
  }

  for (uint64_t i = 1; i < pimObjectList.size(); i++)
  {
    PimStatus status = pimMax(pimObjectList[0], pimObjectList[i], pimObjectList[0]);
    if (status != PIM_OK)
    {
      std::cout << "Function: " << __func__ << "Abort: pimMax failed between pimObjectList[0] and pimObjectList[i] at i=" << i << std::endl;
      return;
    }
  }
  outputMatrix.resize(numCols);
  PimStatus status = pimCopyDeviceToHost(pimObjectList[0], outputMatrix.data());
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << "Abort: pimCopyDeviceYoHost failed between pimObjectList[0] and outputMatrix" << std::endl;
    return;
  }
  for (auto elem : pimObjectList)
  {
    pimFree(elem);
  }
}

// Function executing the Max Pool between a 3D input matrix based on a kernel dimensions and a given stride.
// For each input depth, the input matrix is decomposed based on the kernel dimensions and stride, merged together.
// The merged matrix is then passed to maxPool() function to peform max pooling on PIM.
// The result (1D vector) from the PIM is then reconstructed back to a 2D final result matrix for each input depth.
void pool(std::vector<std::vector<std::vector<int>>> &inputMatrix, int kernelHeight, int kernelWidth, int stride, std::vector<std::vector<std::vector<int>>> &resultMatrix)
{
  PimDeviceProperties deviceProp;
  PimStatus status = pimGetDeviceProperties(&deviceProp);
  if (status != PIM_OK)
  {
    std::cerr << "Abort: pimGetDeviceProperties failed" << std::endl;
    exit(1);
  }
  // Get the device parameters
  uint64_t numCols = deviceProp.numColPerSubarray;
  uint64_t numRows = deviceProp.numRowPerSubarray;
  uint64_t numOfBits = uint64_t(deviceProp.numRanks) * uint64_t(deviceProp.numBankPerRank) * uint64_t(deviceProp.numSubarrayPerBank) * numCols * numRows;

  uint64_t inputDepth = inputMatrix.size();
  uint64_t inputHeight = inputMatrix[0].size();
  uint64_t inputWidth = inputMatrix[0][0].size();
  uint64_t outputHeight = (inputHeight - kernelHeight) / stride + 1;
  uint64_t outputWidth = (inputWidth - kernelWidth) / stride + 1;

  uint64_t numOfPIMRow = kernelHeight * kernelWidth;
  uint64_t numOfPIMColumn = outputHeight * outputWidth;
  uint64_t numOfMatPerRow = floor((1.0 * numOfBits) / numOfPIMColumn) < inputDepth ? floor((1.0 * numOfBits) / (numOfPIMColumn)) : inputDepth;

  resultMatrix.resize(inputDepth, std::vector<std::vector<int>>(outputHeight, std::vector<int>(outputWidth)));

  for (uint64_t i = 0; i < inputDepth; i += 1)
  {
    // This vector packs all the matrices that can be fit into one PIM iteration
    std::vector<std::vector<int>> mergedMat(numOfPIMRow);
    uint64_t matChunk = (numOfMatPerRow + i) <= inputDepth ? (numOfMatPerRow + i) : inputDepth;
    for (uint64_t j = i; j < matChunk; j++)
    {
      std::vector<std::vector<int>> decompMat;
      decomposeMatrix(inputHeight, inputWidth, kernelHeight, kernelWidth, stride, 0, inputMatrix[j], decompMat);
      // Merge the matrices
      for (uint64_t idx = 0; idx < mergedMat.size(); idx++)
      {
        mergedMat[idx].insert(mergedMat[idx].end(),
                              std::make_move_iterator(decompMat[idx].begin()),
                              std::make_move_iterator(decompMat[idx].end()));
      }
    }

    std::vector<int> outVector;
    maxPool(mergedMat, outVector);

    uint64_t idx = 0;
    for (uint64_t j = i; j < matChunk; ++j)
    {
      for (uint64_t r = 0; r < outputHeight; ++r)
      {
        for (uint64_t c = 0; c < outputWidth; ++c)
        {
          resultMatrix[j][r][c] = outVector[idx++];
        }
      }
    }
  }
}

// Performs General Matrix-Vector Multiplication (GEMV) in PIM
// The function computes the matrix-vector product of the source matrix and the source vector, and stores the result in the destination vector.
// The function allocates PIM objects, performs element-wise multiplication, and accumulates the results.
// The accumulated results are then copied from the PIM (device) to the host.
void gemv(uint64_t row, uint64_t col, std::vector<int> &srcVector, std::vector<std::vector<int>> &srcMatrix, std::vector<int> &dst)
{
  PimObjId srcObj = pimAlloc(PIM_ALLOC_AUTO, row, PIM_INT32);
  if (srcObj == -1)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimAlloc failed for srcObj" << std::endl;
    return;
  }

  PimObjId dstObj = pimAllocAssociated(srcObj, PIM_INT32);
  if (dstObj == -1)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimAllocAssociated failed for dstObj" << std::endl;
    return;
  }

  PimStatus status = pimBroadcastInt(dstObj, 0);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimBroadcastInt failed for dstObj" << std::endl;
    return;
  }

  for (uint64_t i = 0; i < col; ++i)
  {
    status = pimCopyHostToDevice((void *)srcMatrix[i].data(), srcObj);
    if (status != PIM_OK)
    {
      std::cout << "Function: " << __func__ << ", Abort: pimCopyHostToDevice failed between srcMatrix and srcObj at i=" << i << std::endl;
      return;
    }

    status = pimScaledAdd(srcObj, dstObj, dstObj, srcVector[i]);
    if (status != PIM_OK)
    {
      std::cout << "Function: " << __func__ << ", Abort: pimScaledAdd failed between srcObj1 and srcObj2 at i=" << i << std::endl;
      return;
    }
  }

  dst.resize(row);
  status = pimCopyDeviceToHost(dstObj, (void *)dst.data());
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimCopyDeviceToHost failed between dstObj and dst" << std::endl;
  }
  pimFree(srcObj);
  pimFree(dstObj);
}

// Perform the RELU (REctified Linear Unit) operation, max(0, x), a non-linear activation function in PIM for the given 1D input vector; called after GEMV operation.
// The function allocates the necessary PIM objects, copies the data from host to PIM, and performs Max operation.
// The max results from pimObject are then copied from the PIM (device) to Host.
void performRelu(std::vector<int> &inputVector)
{
  if (inputVector.empty())
  {
    std::cout << "Function: " << __func__ << ", Abort: Input matrix is empty" << std::endl;
    return;
  }
  int numCols = inputVector.size();

  // Initialize reluConst vector with zero for max(0, x) operation.
  std::vector<int> reluConst(numCols, 0);

  PimObjId pimObject = pimAlloc(PIM_ALLOC_AUTO, numCols, PIM_INT32);
  if (pimObject == -1)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimAlloc for PimObj pimObject failed" << std::endl;
    return;
  }

  PimObjId RELUConstObj = pimAllocAssociated(pimObject, PIM_INT32);
  if (RELUConstObj == -1)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimAllocAssociated for PimObj RELUConstObj failed" << std::endl;
    return;
  }

  PimStatus status = pimCopyHostToDevice((void *)inputVector.data(), pimObject);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimCopyHostToDevice from inputMatrix to pimObject failed" << std::endl;
    return;
  }

  status = pimCopyHostToDevice((void *)reluConst.data(), RELUConstObj);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimCopyHostToDevice from reluConst to RELUConstObj failed" << std::endl;
    return;
  }

  status = pimMax(RELUConstObj, pimObject, pimObject);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimMax failed between RELUConstObj and pimObject" << std::endl;
    return;
  }

  inputVector.resize(numCols);
  status = pimCopyDeviceToHost(pimObject, inputVector.data());
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimCopyDeviceToHost from pimObject to outputMatrix" << std::endl;
    return;
  }

  pimFree(pimObject);
  pimFree(RELUConstObj);
}

// Perform the RELU (REctified Linear Unit) operation, max(0, x), a non-linear activation function in PIM for the given 2D input matrix.
// The function allocates the necessary PIM objects, copies the data from host to PIM, and performs Max operation.
// The max results from pimObjectList[0] are then copied from the PIM (device) to Host.
void performRelu(const std::vector<std::vector<int>> &inputMatrix, std::vector<int> &outputMatrix)
{
  if (inputMatrix.empty())
  {
    std::cout << "Function: " << __func__ << ", Abort: Input matrix is empty" << std::endl;
    return;
  }
  int numRows = inputMatrix.size();
  int numCols = inputMatrix[0].size();
  // Initialize reluConst vector with zero for max(0, x) operation. Initialize with a different value 'y' for max(y, x) operation.
  std::vector<int> reluConst(numCols, 0);

  std::vector<PimObjId> pimObjectList(numRows);
  PimObjId obj1 = pimAlloc(PIM_ALLOC_AUTO, numCols, PIM_INT32);
  if (obj1 == -1)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimAlloc for PimObj obj1 failed" << std::endl;
    return;
  }
  pimObjectList[0] = obj1;
  for (int i = 1; i < numRows; i++)
  {
    PimObjId obj = pimAllocAssociated(pimObjectList[0], PIM_INT32);
    if (obj == -1)
    {
      std::cout << "Function: " << __func__ << ", Abort: pimAllocAssociated for PimObj obj failed" << std::endl;
      return;
    }
    pimObjectList[i] = obj;
  }
  PimObjId RELUConstObj = pimAllocAssociated(pimObjectList[0], PIM_INT32);
  if (RELUConstObj == -1)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimAllocAssociated for PimObj RELUConstObj failed" << std::endl;
    return;
  }

  for (uint64_t i = 0; i < pimObjectList.size(); i++)
  {
    PimStatus status = pimCopyHostToDevice((void *)inputMatrix[i].data(), pimObjectList[i]);
    if (status != PIM_OK)
    {
      std::cout << "Function: " << __func__ << ", Abort: pimCopyHostToDevice from inputMatrix[" << i << "] to pimObjectList[" << i << "] failed" << std::endl;
      return;
    }
  }
  PimStatus status = pimCopyHostToDevice((void *)reluConst.data(), RELUConstObj);
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimCopyHostToDevice from reluConst to RELUConstObj failed" << std::endl;
    return;
  }

  for (uint64_t i = 0; i < pimObjectList.size(); i++)
  {
    PimStatus status = pimMax(RELUConstObj, pimObjectList[i], pimObjectList[0]);
    if (status != PIM_OK)
    {
      std::cout << "Function: " << __func__ << ", Abort: pimMax failed between RELUConstObj and pimObjectList[" << i << "]" << std::endl;
      return;
    }
  }
  outputMatrix.resize(numCols);
  status = pimCopyDeviceToHost(pimObjectList[0], outputMatrix.data());
  if (status != PIM_OK)
  {
    std::cout << "Function: " << __func__ << ", Abort: pimCopyDeviceToHost from pimObjectList[0] to outputMatrix" << std::endl;
    return;
  }
  for (auto elem : pimObjectList)
  {
    pimFree(elem);
  }
  pimFree(RELUConstObj);
}

// Function executing RELU for a given 3D input matrix.
// For each input depth, the input matrix is decomposed based on the kernel dimensions (1x1) and stride (1), merged together.
// The merged matrix is then passed to performRelu() function to peform RELU on PIM.
// The result (1D vector) from the PIM is then reconstructed back to a 2D final result matrix for each input depth.
void relu(std::vector<std::vector<std::vector<int>>> &inputMatrix)
{

  // Define parameters for processing
  PimDeviceProperties deviceProp;
  PimStatus status = pimGetDeviceProperties(&deviceProp);
  if (status != PIM_OK)
  {
    std::cout << "Abort: pimGetDeviceProperties failed" << std::endl;
    exit(1);
  }
  // Get the device parameters
  uint64_t numCols = deviceProp.numColPerSubarray;
  uint64_t numRows = deviceProp.numRowPerSubarray;
  uint64_t numOfBits = uint64_t(deviceProp.numRanks) * uint64_t(deviceProp.numBankPerRank) * uint64_t(deviceProp.numSubarrayPerBank) * numCols * numRows;

  // Calculate matrix dimensions
  uint64_t inputDepth = inputMatrix.size();
  uint64_t inputHeight = inputMatrix[0].size();
  uint64_t inputWidth = inputMatrix[0][0].size();

  uint64_t numOfPIMRow = 1;
  unsigned bitsPerElement = 32;
  uint64_t numOfMatPerRow = std::min(static_cast<uint64_t>(std::floor((1.0 * numOfBits) / (inputHeight * inputWidth * bitsPerElement))), static_cast<uint64_t>(inputWidth));

  std::vector<std::vector<int>> decompMat;
  std::vector<std::vector<int>> mergedMat(numOfPIMRow);
  std::vector<int> outVector;
  outVector.resize(inputDepth * inputHeight * inputWidth);

  // Loop through input depth in chunks
  for (uint64_t j = 0; j < inputDepth; j += numOfMatPerRow)
  {
    uint64_t matChunk = (numOfMatPerRow + j) <= inputDepth ? (numOfMatPerRow + j) : inputDepth;
    // Decompose and merge matrices
    for (uint64_t k = j; k < matChunk; k++)
    {
      // 1, 1, 1, 0 in the function call below indicates that the kernel dimensions are 1x1, stride is 1 and padding is 0 while decomposing the matrix for ReLU operation.
      // The kernel dimensions, stride and padding are specified in the functional call to make the function reusable for other operations like max pooling.
      decomposeMatrix(inputHeight, inputWidth, 1, 1, 1, 0, inputMatrix[k], decompMat);
      for (uint64_t idx = 0; idx < mergedMat.size(); idx++)
      {
        mergedMat[idx].reserve(mergedMat[idx].size() + decompMat[idx].size());
        mergedMat[idx].insert(mergedMat[idx].end(), make_move_iterator(decompMat[idx].begin()), make_move_iterator(decompMat[idx].end()));
      }
    }
  }

  performRelu(mergedMat, outVector);

  uint64_t idx = 0;
  for (uint64_t i = 0; i < inputDepth; i += 1)
  {
    for (uint64_t r = 0; r < inputHeight; ++r)
    {
      for (uint64_t c = 0; c < inputWidth; ++c)
      {
        inputMatrix[i][r][c] = outVector[idx++];
      }
    }
  }
}

// Function to read weights of a specific layer from CSV (for convolutional layers).
vector<vector<vector<float>>> read_conv_layer_weights_from_csv(const string &filename, const string &layer_name)
{
  ifstream file(filename); // Open the CSV file
  string line;
  vector<vector<vector<float>>> kernelMatrix; // Initialize a 3D vector to hold the kernel matrix

  while (getline(file, line))
  { // Read the file line by line
    stringstream ss(line);
    string item;
    vector<string> items;

    // Split the line by commas
    while (getline(ss, item, ','))
    {
      items.push_back(item);
    }

    // Check if the layer name matches the current line
    if (items[0] == layer_name)
    {
      int num_kernels = stoi(items[1]); // Depth of the kernel matrix (number of kernels)
      int rows = stoi(items[3]);        // Number of rows in each kernel
      int cols = stoi(items[4]);        // Number of columns in each kernel
      kernelMatrix.resize(num_kernels); // Resize the 3D vector to accommodate the kernels

      int idx = 5; // Start index of the actual weights in the CSV line
      for (int d = 0; d < num_kernels; ++d)
      {                                                       // Loop through each kernel
        kernelMatrix[d].resize(rows, vector<float>(cols, 0)); // Resize each kernel matrix
        for (int r = 0; r < rows; ++r)
        { // Loop through each row
          for (int c = 0; c < cols; ++c)
          {                                                  // Loop through each column
            kernelMatrix[d][r][c] = std::stof(items[idx++]); // Assign the weight value
          }
        }
      }

      return kernelMatrix; // Return the kernel matrix for the specified layer
    }
  }

  throw runtime_error("Layer not found in the CSV file"); // Throw an error if the layer is not found
}

// Function to read weights of a specific layer from CSV (for dense layers).
std::vector<std::vector<float>> read_dense_layer_weights_from_csv(const std::string &filename, const std::string &layer_name)
{
  std::ifstream file(filename);                // Open the CSV file
  std::string line;                            // Variable to hold each line of the CSV
  std::vector<std::vector<float>> denseMatrix; // Matrix to store the weights of the dense layer

  while (std::getline(file, line))
  {
    std::stringstream ss(line);     // Create a string stream from the line
    std::string item;               // Variable to hold each item in the line
    std::vector<std::string> items; // Vector to store all items in the line

    // Split the line by commas
    while (std::getline(ss, item, ','))
    {
      items.push_back(item);
    }

    // Check if the layer name matches the current line
    if (items[0] == layer_name)
    {
      int rows = std::stoi(items[2]);                        // Number of rows in the dense matrix
      int cols = std::stoi(items[1]);                        // Number of columns in the dense matrix
      denseMatrix.resize(rows, std::vector<float>(cols, 0)); // Resize the matrix to the appropriate dimensions

      int idx = 3; // Start index of the actual weights in the CSV line
      // Populate the dense matrix with weights
      for (int r = 0; r < rows; ++r)
      {
        for (int c = 0; c < cols; ++c)
        {
          denseMatrix[r][c] = std::stof(items[idx++]); // Convert the string weight to float and store it in the matrix
        }
      }

      return denseMatrix;
    }
  }

  throw std::runtime_error("Layer not found in the CSV file"); // Throw an error if the layer name is not found
}

// Function to binarize a 3D matrix of floats.
// Added to binarize the values of kernel matrices of the convolutional layers. May not be needed after adding float support.
std::vector<std::vector<std::vector<int>>> binarizeMatrix(const std::vector<std::vector<std::vector<float>>> &weights)
{
  std::vector<std::vector<std::vector<int>>> binarizedMatrix(weights.size());
  for (size_t d = 0; d < weights.size(); ++d)
  {
    binarizedMatrix[d].resize(weights[d].size());
    for (size_t r = 0; r < weights[d].size(); ++r)
    {
      binarizedMatrix[d][r].resize(weights[d][r].size());
      for (size_t c = 0; c < weights[d][r].size(); ++c)
      {
        binarizedMatrix[d][r][c] = (weights[d][r][c] > 0) ? 1 : 0;
      }
    }
  }
  return binarizedMatrix;
}

// Function to binarize a 2D matrix of floats.
// Added to binarize the values of kernel matrices of the dense layers. May not be needed after adding float support.
std::vector<std::vector<int>> binarizeMatrix(const std::vector<std::vector<float>> &weights)
{
  std::vector<std::vector<int>> binarizedMatrix(weights.size());
  for (size_t r = 0; r < weights.size(); ++r)
  {
    binarizedMatrix[r].resize(weights[r].size());
    for (size_t c = 0; c < weights[r].size(); ++c)
    {
      binarizedMatrix[r][c] = (weights[r][c] > 0) ? 1 : 0;
    }
  }
  return binarizedMatrix;
}

#ifdef COMPILE_WITH_JPEG
// Function to read a JPEG image and store its pixel data into inputMatrix.
void readJPEG(const std::string &filename, std::vector<std::vector<std::vector<int>>> &inputMatrix, int &targetHeight, int &targetWidth)
{
  // Open the JPEG file
  FILE *file = fopen(filename.c_str(), "rb");
  if (!file)
  {
    std::cerr << "Error opening file: " << filename << std::endl;
    return;
  }

  // Initialize the JPEG decompression object
  struct jpeg_decompress_struct cinfo;
  struct jpeg_error_mgr jerr;

  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_decompress(&cinfo);

  // Specify the input file
  jpeg_stdio_src(&cinfo, file);

  // Read JPEG header
  jpeg_read_header(&cinfo, TRUE);

  // Set parameters for decompression
  cinfo.out_color_space = JCS_RGB; // RGB color space

  // Start decompression
  jpeg_start_decompress(&cinfo);

  // Allocate memory for storing scanline of decompressed image
  int row_stride = cinfo.output_width * cinfo.output_components;
  JSAMPARRAY buffer = (*cinfo.mem->alloc_sarray)((j_common_ptr)&cinfo, JPOOL_IMAGE, row_stride, 1);

  // Calculate scaling factors
  double scaleX = (double)cinfo.output_width / targetWidth;
  double scaleY = (double)cinfo.output_height / targetHeight;

  // Resize the image
  inputMatrix.resize(3, std::vector<std::vector<int>>(targetHeight, std::vector<int>(targetWidth)));

  int row = 0;
  while (cinfo.output_scanline < cinfo.output_height)
  {
    // Read scanline
    jpeg_read_scanlines(&cinfo, buffer, 1);
    if (row < targetHeight)
    {
      // Process each pixel in the scanline
      for (int col = 0; col < targetWidth; ++col)
      {
        int origX = (int)(col * scaleX);
        if (origX >= cinfo.output_width)
          origX = cinfo.output_width - 1;
        for (int color = 0; color < 3; ++color)
        {
          inputMatrix[color][row][col] = buffer[0][origX * cinfo.output_components + color];
        }
      }
    }
    ++row;
  }

  // Finish decompression
  jpeg_finish_decompress(&cinfo);
  jpeg_destroy_decompress(&cinfo);

  // Close the file
  fclose(file);
}

// Function to write the resized image data to a JPEG file.
// Added to verify the correctness of the resized image.
void writeResizedImage(const std::string &outputFilename, const std::vector<std::vector<std::vector<int>>> &inputMatrix)
{
  // Get dimensions of the resized image
  int depth = inputMatrix.size();       // Should be 3 (R, G, B)
  int height = inputMatrix[0].size();   // Should be 224
  int width = inputMatrix[0][0].size(); // Should be 224

  // Create a JPEG file pointer
  FILE *outfile = fopen(outputFilename.c_str(), "wb");
  if (!outfile)
  {
    std::cerr << "Error opening output JPEG file: " << outputFilename << std::endl;
    return;
  }

  // Initialize the JPEG compression object
  struct jpeg_compress_struct cinfo;
  struct jpeg_error_mgr jerr;

  cinfo.err = jpeg_std_error(&jerr);
  jpeg_create_compress(&cinfo);

  // Specify the output file
  jpeg_stdio_dest(&cinfo, outfile);

  // Set image parameters
  cinfo.image_width = width;
  cinfo.image_height = height;
  cinfo.input_components = depth; // Number of color components (RGB)
  cinfo.in_color_space = JCS_RGB; // Colorspace of input image

  // Set default compression parameters
  jpeg_set_defaults(&cinfo);
  jpeg_set_quality(&cinfo, 90, TRUE); // Adjust quality settings here (optional)

  // Start compression
  jpeg_start_compress(&cinfo, TRUE);

  // Write scanlines of image data
  JSAMPROW row_pointer = new JSAMPLE[width * depth]; // Allocate memory for one row

  while (cinfo.next_scanline < cinfo.image_height)
  {
    // Fill row_pointer with RGB pixel values from inputMatrix
    for (int w = 0; w < width; ++w)
    {
      for (int d = 0; d < depth; ++d)
      {
        row_pointer[w * depth + d] = (JSAMPLE)inputMatrix[d][cinfo.next_scanline][w];
      }
    }
    // Write scanline to the JPEG file
    jpeg_write_scanlines(&cinfo, &row_pointer, 1);
  }

  // Finish compression
  jpeg_finish_compress(&cinfo);

  // Clean up
  jpeg_destroy_compress(&cinfo);
  fclose(outfile);

  // Deallocate the row pointer
  delete[] row_pointer;

  std::cout << "Resized image saved as JPEG: " << outputFilename << std::endl;
}
#endif // ifdef COMPILE_WITH_JPEG

#endif