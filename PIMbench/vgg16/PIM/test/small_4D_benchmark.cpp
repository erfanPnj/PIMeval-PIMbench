// Test: Single 4D Convolution Benchmark (3x4x4 input, 4x3x2x2 kernel)
// Copyright (c) 2024 University of Virginia
// This file is licensed under the MIT License.
// See the LICENSE file in the root of this repository for more details.

#include "libpimeval.h"
#include <iostream>
#include <vector>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <getopt.h>
#if defined(_OPENMP)
#include <omp.h>
#endif
#include "util.h"
#include "utilML.h"
#include "utilFixedPoint.h"
#include <iomanip>
#include <chrono>
#include <cassert>

using namespace std;

// Params ---------------------------------------------------------------------
typedef struct Params
{
    char *dramConfigFile;
    char *imageInputFile;
    char *kernelMatrixFile;
    bool shouldVerify;
    bool moreDebugPrints;
} Params;

void usage()
{
    fprintf(stderr,
            "\nUsage:  ./conv_test.out [options]"
            "\n"
            "\n    -v    should verify result with CPU"
            "\n    -i    input image file (default=generates matrix with random numbers)"
            "\n    -k    input csv file containing the kernel matrices (default=generates matrices with random numbers)"
            "\n    -c    input file containing dramsim config"
            "\n    -m    enable more debug prints (default = false)"
            "\n");
}

struct Params getInputParams(int argc, char **argv)
{
    struct Params p;
    p.dramConfigFile = nullptr;
    p.imageInputFile = nullptr;
    p.kernelMatrixFile = nullptr;
    p.shouldVerify = false;
    p.moreDebugPrints = false;

    int opt;
    while ((opt = getopt(argc, argv, "c:v:i:k:m:")) >= 0)
    {
        switch (opt)
        {
        case 'h':
            usage();
            exit(0);
            break;
        case 'c':
            p.dramConfigFile = optarg;
            break;
        case 'i':
            p.imageInputFile = optarg;
            break;
        case 'k':
            p.kernelMatrixFile = optarg;
            break;
        case 'v':
            p.shouldVerify = (*optarg == 't') ? true : false;
            break;
        case 'm':
            p.moreDebugPrints = (*optarg == 't') ? true : false;
            break;
        default:
            fprintf(stderr, "\nUnrecognized option!\n");
            usage();
            exit(0);
        }
    }
    return p;
}

int main(int argc, char *argv[])
{
    struct Params params = getInputParams(argc, argv);
    std::vector<std::vector<std::vector<int>>> inputMatrix;
    std::vector<std::vector<std::vector<std::vector<int>>>> kernelMatrix;

    // // Dimensions of the input matrix: 3 x 4 x 4
    // int imageDepth = 3;
    // int imageHeight = 224;
    // int imageWidth = 224;

    // // Dimensions of the 4D kernel matrix: 4 x 3 x 2 x 2
    // int kernelDepth = 64;
    // int kernelChannels = imageDepth;
    // int kernelHeight = 3;
    // int kernelWidth = 3;

    // VGG-16 conv5-1 input dimensions: 512 x 14 x 14
    int imageDepth = 512;
    int imageHeight = 14;
    int imageWidth = 14;

    // VGG-16 conv5-1 4D kernel dimensions: 512 x 512 x 3 x 3
    int kernelDepth = 512;
    int kernelChannels = imageDepth;
    int kernelHeight = 3;
    int kernelWidth = 3;

    // Convolution parameters
    int stride = 1;
    int padding = 0;

    // Initialize 3 x 4 x 4 inputMatrix
    inputMatrix.resize(imageDepth);
    for (int i = 0; i < imageDepth; i++)
    {
        getMatrix(imageHeight, imageWidth, padding, inputMatrix[i]);
    }

    // Initialize 4 x 3 x 2 x 2 kernelMatrix
    kernelMatrix.resize(kernelDepth);
    for (int i = 0; i < kernelDepth; i++)
    {
        kernelMatrix[i].resize(kernelChannels);
        for (int c = 0; c < kernelChannels; c++)
        {
            getMatrix(kernelHeight, kernelWidth, 0, kernelMatrix[i][c]);
        }
    }

    if (!createDevice(params.dramConfigFile))
        return 1;

    // Single 4D conv2 layer
    std::cout << "........starting conv2 (3x4x4 input, 4x3x2x2 kernel)........\n";
    std::vector<std::vector<std::vector<int>>> resultMatrix;
    if (params.moreDebugPrints == true)
    {
        std::cout << "Input matrix dimensions: ";
        printMatrixDimensions(inputMatrix);
        std::cout << "Kernel matrix dimensions: "
                  << kernelMatrix.size() << " x "
                  << kernelMatrix[0].size() << " x "
                  << kernelMatrix[0][0].size() << " x "
                  << kernelMatrix[0][0][0].size() << std::endl;
    }

    conv2Im2col(inputMatrix, kernelMatrix, resultMatrix, stride, 1);

    if (params.moreDebugPrints == true)
    {
        std::cout << "Result matrix dimensions: ";
        printMatrixDimensions(resultMatrix);
    }
    std::cout << "........ending conv2........\n";

    pimShowStats();
    cout << "Host elapsed time: " << std::fixed << std::setprecision(3) << hostElapsedTime.count() << " ms." << endl;

    return 0;
}