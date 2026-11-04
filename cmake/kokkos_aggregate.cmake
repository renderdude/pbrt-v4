# Render SCENE with --wavefront and with --kokkos using the Kokkos aggregate
# (PBRT_KOKKOS_AGGREGATE), and fail unless the Kokkos aggregate really traced the
# rays and the two images are identical. Inputs: PBRT, IMGTOOL (executables),
# SCENE (.pbrt file), DIR (scratch directory).
file (MAKE_DIRECTORY ${DIR})
set (reference ${DIR}/aggregate_reference.exr)
set (kokkos ${DIR}/aggregate_kokkos.exr)
file (REMOVE ${reference} ${kokkos})

execute_process (COMMAND ${PBRT} --wavefront --nthreads 2 --outfile ${reference} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --wavefront exited with ${result}\n${out}\n${err}")
endif ()

set (ENV{PBRT_KOKKOS_AGGREGATE} 1)
execute_process (COMMAND ${PBRT} --kokkos --nthreads 2 --log-level verbose
                         --outfile ${kokkos} ${SCENE}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "pbrt --kokkos exited with ${result}\n${out}\n${err}")
endif ()
foreach (needle "Kokkos BVH: " "Kokkos trace closest hit rays" "Kokkos trace shadow rays")
  if (NOT "${out}${err}" MATCHES "${needle}")
    message (FATAL_ERROR "pbrt --kokkos did not use the Kokkos aggregate (no \"${needle}\")\n${out}\n${err}")
  endif ()
endforeach ()

execute_process (COMMAND ${IMGTOOL} diff --reference ${reference} ${kokkos}
                 RESULT_VARIABLE result OUTPUT_VARIABLE out ERROR_VARIABLE err)
if (NOT result EQUAL 0)
  message (FATAL_ERROR "Kokkos aggregate image differs from --wavefront\n${out}\n${err}")
endif ()
