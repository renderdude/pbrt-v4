# Run pbrt --kokkos on a tiny scene and fail unless it exits 0, initializes Kokkos
# and writes a non-empty IMAGE. Inputs: PBRT (executable), SCENE (.pbrt file),
# IMAGE (expected output file).
#
# KOKKOS_PRINT_CONFIGURATION makes Kokkos print "Kokkos Version" when it is
# initialized, so a --kokkos that is parsed but ignored fails this test. The verbose
# log names every kernel launch: wavefront kernels must go through Kokkos, not the
# CPU thread pool.
file (REMOVE ${IMAGE})
set (ENV{KOKKOS_PRINT_CONFIGURATION} 1)
# Thread count: 4 rather than all cores, so that the tests exercise concurrency
# without taking over the machine.
set (NTHREADS 4)
execute_process (COMMAND ${PBRT} --kokkos --nthreads ${NTHREADS} --log-level verbose --outfile ${IMAGE} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --kokkos exited with ${result}\n${out}\n${err}")
endif ()
if (NOT "${out}${err}" MATCHES "Kokkos Version")
  message (FATAL_ERROR "pbrt --kokkos did not initialize Kokkos\n${out}\n${err}")
endif ()
if (NOT "${out}${err}" MATCHES "Kokkos launch: ")
  message (FATAL_ERROR "pbrt --kokkos launched no kernel through Kokkos\n${out}\n${err}")
endif ()
if ("${out}${err}" MATCHES "CPU launch: ")
  message (FATAL_ERROR "pbrt --kokkos launched a kernel on the CPU thread pool\n${out}\n${err}")
endif ()
if (NOT EXISTS ${IMAGE})
  message (FATAL_ERROR "pbrt --kokkos did not write ${IMAGE}")
endif ()
file (SIZE ${IMAGE} imageSize)
if (imageSize EQUAL 0)
  message (FATAL_ERROR "pbrt --kokkos wrote an empty ${IMAGE}")
endif ()
