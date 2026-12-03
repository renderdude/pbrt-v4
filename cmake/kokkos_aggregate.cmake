# Render SCENE with --wavefront and with --kokkos using the Kokkos aggregate
# (PBRT_KOKKOS_AGGREGATE), and fail unless the Kokkos aggregate really traced the
# rays and the two images are identical. Inputs: PBRT, IMGTOOL (executables),
# SCENE (.pbrt file), DIR (scratch directory). Optional: NEEDLES, a ;-list of Kokkos
# launch names that must appear in the log (default: closest hit and shadow rays);
# NTHREADS (default 4), 1 for a scene whose --wavefront render is not reproducible
# across runs with several threads; MSE_TOLERANCE, the largest
# mean squared error accepted instead of identical images (a device backend rounds
# floating-point operations differently from the host).
# Thread count: 4 rather than all cores, so that the tests exercise concurrency
# without taking over the machine.
if (NOT DEFINED NTHREADS)
  set (NTHREADS 4)
endif ()
if (NOT DEFINED NEEDLES)
  set (NEEDLES "Kokkos trace closest hit rays;Kokkos trace shadow rays")
endif ()
file (MAKE_DIRECTORY ${DIR})
set (reference ${DIR}/aggregate_reference.exr)
set (kokkos ${DIR}/aggregate_kokkos.exr)
file (REMOVE ${reference} ${kokkos})

execute_process (COMMAND ${PBRT} --wavefront --nthreads ${NTHREADS} --outfile ${reference} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --wavefront exited with ${result}\n${out}\n${err}")
endif ()

set (ENV{PBRT_KOKKOS_AGGREGATE} 1)
execute_process (COMMAND ${PBRT} --kokkos --nthreads ${NTHREADS} --log-level verbose
                         --outfile ${kokkos} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --kokkos exited with ${result}\n${out}\n${err}")
endif ()
foreach (needle "Kokkos BVH: " ${NEEDLES})
  if (NOT "${out}${err}" MATCHES "${needle}")
    message (FATAL_ERROR "pbrt --kokkos did not use the Kokkos aggregate (no \"${needle}\")\n${out}\n${err}")
  endif ()
endforeach ()

execute_process (COMMAND ${IMGTOOL} diff --reference ${reference} ${kokkos}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  # imgtool exits non-zero for any difference at all; with a tolerance, judge the MSE.
  if (DEFINED MSE_TOLERANCE AND "${out}" MATCHES "MSE = ([-+0-9.eE]+)" AND
      CMAKE_MATCH_1 LESS_EQUAL MSE_TOLERANCE)
    message (STATUS "Kokkos aggregate image within tolerance: MSE ${CMAKE_MATCH_1} <= ${MSE_TOLERANCE}")
  else ()
    message (FATAL_ERROR "Kokkos aggregate image differs from --wavefront\n${out}\n${err}")
  endif ()
endif ()
