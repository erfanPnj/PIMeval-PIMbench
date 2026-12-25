# Makefile: C++ version of vgg16 (tests live in the test/ folder)
# Copyright (c) 2024 University of Virginia
# This file is licensed under the MIT License.
# See the LICENSE file in the root of this repository for more details.

PROJ_ROOT = ../../..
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
    # Add linker flags for libjpeg
    LDFLAGS += -ljpeg
endif

# Executables built in this folder (the test executables are built in test/)
EXECS := vgg16.out baseline_vgg16.out vgg16_im2col_baseline.out vgg16_im2col_stacked.out

# Options that must be forwarded to the Makefile inside test/
TEST_MAKE_ARGS = USE_OPENMP=$(USE_OPENMP) COMPILE_WITH_JPEG=$(COMPILE_WITH_JPEG)

.PHONY: tests run_tests

# Same behaviour as before: building also builds the test executables, now inside test/
debug perf dramsim3_integ: $(EXECS)
	$(MAKE) -C test $@ $(TEST_MAKE_ARGS)

# Build only the test executables
tests:
	$(MAKE) -C test perf $(TEST_MAKE_ARGS)

# Build and run the test suites (pass CFG=/path/to/config.cfg)
run_tests:
	$(MAKE) -C test run_tests $(TEST_MAKE_ARGS) CFG=$(CFG)

# Rule for vgg16
vgg16.out: vgg16.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

# Rule for baseline vgg16
baseline_vgg16.out: baseline_vgg16.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

# Rule for vgg16_im2col_baseline
vgg16_im2col_baseline.out: vgg16_im2col_baseline.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

# Rule for vgg16_im2col_stacked
vgg16_im2col_stacked.out: vgg16_im2col_stacked.cpp $(DEPS)
	$(CXX) $< $(CXXFLAGS) $(LDFLAGS) -o $@

clean:
	rm -rf $(EXECS) *.dSYM
	$(MAKE) -C test clean