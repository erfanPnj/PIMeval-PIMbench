# Makefile: tests and small benchmarks of the VGG16 / ON-CNN implementation
# Copyright (c) 2024 University of Virginia
# This file is licensed under the MIT License.
# See the LICENSE file in the root of this repository for more details.

# this folder is PIMbench/vgg16/PIM/test, so the repository root is four levels up
PROJ_ROOT = ../../../..
include ${PROJ_ROOT}/Makefile.common

CXXFLAGS += -O3 -march=native

# make USE_OPENMP=1
USE_OPENMP ?= 0
ifeq ($(USE_OPENMP),1)
    CXXFLAGS += -fopenmp
endif

COMPILE_WITH_JPEG ?= 0
ifeq ($(COMPILE_WITH_JPEG), 1)
    CXXFLAGS += -DCOMPILE_WITH_JPEG
    LDFLAGS += -ljpeg
endif

EXECS := test_net.out test_conv.out small_3D_benchmark.out small_4D_benchmark.out

# Build everything (called by ../Makefile, or directly: make -C test)
debug perf dramsim3_integ: $(EXECS)

# Rule for the full-network test (conv/relu/pool stages vs a Python reference)
test_net.out: test_net.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

# Rule for the single conv layer test
test_conv.out: test_conv.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

# Rule for the small 3D baseline benchmark
small_3D_benchmark.out: small_3D_benchmark.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

# Rule for the small 4D baseline benchmark
small_4D_benchmark.out: small_4D_benchmark.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

# ---- run the test suites ----
# usage:  make run_conv_tests CFG=/path/to/config.cfg
#         make run_net_tests  CFG=/path/to/PIMeval_Fulcrum_1PE_4096.cfg
# The scripts run inside this folder, so gen.py / gen_net.py and the *.txt data files are found.
# If CFG is not given, the default written inside the script is used.
.PHONY: run_conv_tests run_net_tests run_tests

run_conv_tests: test_conv.out
	CFG=$(CFG) BIN=./test_conv.out bash run_tests.sh

run_net_tests: test_net.out
	CFG=$(CFG) BIN=./test_net.out QUANT=$(or $(QUANT),new) bash run_net_tests.sh

run_tests: run_conv_tests run_net_tests

clean:
	rm -rf $(EXECS) *.dSYM