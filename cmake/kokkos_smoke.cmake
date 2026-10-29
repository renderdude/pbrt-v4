# Run pbrt --kokkos on a tiny scene and fail unless it exits 0, initializes Kokkos
# and writes a non-empty IMAGE. Inputs: PBRT (executable), SCENE (.pbrt file),
# IMAGE (expected output file).
#
# KOKKOS_PRINT_CONFIGURATION makes Kokkos print "Kokkos Version" when it is
# initialized, so a --kokkos that is parsed but ignored fails this test.
file (REMOVE ${IMAGE})
set (ENV{KOKKOS_PRINT_CONFIGURATION} 1)
execute_process (COMMAND ${PBRT} --kokkos --nthreads 2 --outfile ${IMAGE} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --kokkos exited with ${result}\n${out}\n${err}")
endif ()
if (NOT "${out}${err}" MATCHES "Kokkos Version")
  message (FATAL_ERROR "pbrt --kokkos did not initialize Kokkos\n${out}\n${err}")
endif ()
if (NOT EXISTS ${IMAGE})
  message (FATAL_ERROR "pbrt --kokkos did not write ${IMAGE}")
endif ()
file (SIZE ${IMAGE} imageSize)
if (imageSize EQUAL 0)
  message (FATAL_ERROR "pbrt --kokkos wrote an empty ${IMAGE}")
endif ()
