# Render SCENE with --wavefront and with --kokkos and fail unless the images are
# identical. Inputs: PBRT, IMGTOOL (executables), SCENE (.pbrt file), DIR (scratch
# directory). Optional: MSE_TOLERANCE, the largest mean squared error accepted
# instead of identical images (a device backend rounds floating-point operations
# differently from the host).
file (MAKE_DIRECTORY ${DIR})
set (reference ${DIR}/compare_reference.exr)
set (kokkos ${DIR}/compare_kokkos.exr)
file (REMOVE ${reference} ${kokkos})

# Thread count: 4 rather than all cores, so that the tests exercise concurrency
# without taking over the machine.
set (NTHREADS 4)
execute_process (COMMAND ${PBRT} --wavefront --nthreads ${NTHREADS} --outfile ${reference} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --wavefront exited with ${result}\n${out}\n${err}")
endif ()

execute_process (COMMAND ${PBRT} --kokkos --nthreads ${NTHREADS} --log-level verbose
                         --outfile ${kokkos} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --kokkos exited with ${result}\n${out}\n${err}")
endif ()
if (NOT "${out}${err}" MATCHES "Kokkos launch: ")
  message (FATAL_ERROR "pbrt --kokkos launched no kernel through Kokkos\n${out}\n${err}")
endif ()

execute_process (COMMAND ${IMGTOOL} diff --reference ${reference} ${kokkos}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  # imgtool exits non-zero for any difference at all; with a tolerance, judge the MSE.
  if (DEFINED MSE_TOLERANCE AND "${out}" MATCHES "MSE = ([-+0-9.eE]+)" AND
      CMAKE_MATCH_1 LESS_EQUAL MSE_TOLERANCE)
    message (STATUS "Kokkos image within tolerance: MSE ${CMAKE_MATCH_1} <= ${MSE_TOLERANCE}")
  else ()
    message (FATAL_ERROR "Kokkos image differs from --wavefront\n${out}\n${err}")
  endif ()
endif ()
