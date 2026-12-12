make in vgg16/ or vgg16/PIM/ builds everything as before, but the test executables now land in PIM/test/. debug, perf and dramsim3_integ are forwarded to test/, and so are USE_OPENMP and COMPILE_WITH_JPEG.

make tests builds only the test executables.

make run_tests CFG=/path/x.cfg builds and runs both suites. You can also run make -C test run_net_tests CFG=... or make -C test run_conv_tests CFG=....

make clean cleans both folders.