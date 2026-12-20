cmake_minimum_required(VERSION 3.26)
project(Mirage LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(OPTIX_ROOT "${CMAKE_SOURCE_DIR}/external/optix-dev" CACHE PATH "OptiX SDK root or optix-dev headers checkout")
find_path(OPTIX_INCLUDE_DIR optix.h PATHS "${OPTIX_ROOT}/include" NO_DEFAULT_PATH REQUIRED)

set(TLX_ADDON_LIB "${CMAKE_SOURCE_DIR}/addon/mirage/lib")

# OptiX programs: compiled to PTX, loaded by the core at runtime.
add_library(tlx_kernels OBJECT core/kernels/device.cu)
set_target_properties(tlx_kernels PROPERTIES
    CUDA_PTX_COMPILATION ON
    CUDA_ARCHITECTURES 75)
target_include_directories(tlx_kernels PRIVATE "${OPTIX_INCLUDE_DIR}" core/src)
target_compile_options(tlx_kernels PRIVATE --use_fast_math -lineinfo)

# Renderer services for OSL camera shaders: functions the OSL-generated PTX calls.
add_library(tlx_osl_services OBJECT core/kernels/osl_services.cu)
set_target_properties(tlx_osl_services PROPERTIES
    CUDA_PTX_COMPILATION ON
    CUDA_ARCHITECTURES 75)
target_include_directories(tlx_osl_services PRIVATE "${OPTIX_INCLUDE_DIR}" core/src)
target_compile_options(tlx_osl_services PRIVATE --use_fast_math -rdc=true)

# OSL camera compiler, a separate process (see core/tools/osl_camera.cpp). Needs OSL
# built with OptiX in external/osl and its dependencies in external/deps.
set(TLX_OSL_ROOT "${CMAKE_SOURCE_DIR}/external/osl" CACHE PATH "OSL install with OptiX support")
set(TLX_OSL_DEPS "${CMAKE_SOURCE_DIR}/external/deps/Library" CACHE PATH "OSL's dependencies")
if(EXISTS "${TLX_OSL_ROOT}/lib/cmake/OSL")
    list(APPEND CMAKE_PREFIX_PATH "${TLX_OSL_ROOT}" "${TLX_OSL_DEPS}")
    find_package(OSL CONFIG REQUIRED)
    add_executable(tlx_osl_camera core/tools/osl_camera.cpp)
    target_link_libraries(tlx_osl_camera PRIVATE OSL::oslexec)
    target_compile_definitions(tlx_osl_camera PRIVATE NOMINMAX)
    set(TLX_OSL_OUT "${TLX_ADDON_LIB}/osl")
    # T-30: OpenImageIO links video and raw readers the compiler never calls; stand-ins
    # replace them, and what only they needed stays out (scripts/make_osl_stubs.py).
    set(TLX_OSL_STUBS avcodec-61 avformat-61 avutil-59 swscale-8 heif raw)
    set(TLX_OSL_STUB_COPIES "")
    foreach(stub IN LISTS TLX_OSL_STUBS)
        add_library(tlx_stub_${stub} SHARED core/tools/osl_stubs/stub.cpp core/tools/osl_stubs/${stub}.def)
        set_target_properties(tlx_stub_${stub} PROPERTIES OUTPUT_NAME ${stub})
        add_dependencies(tlx_osl_camera tlx_stub_${stub})
        list(APPEND TLX_OSL_STUB_COPIES COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:tlx_stub_${stub}>" "${TLX_OSL_OUT}")
    endforeach()
    add_custom_command(TARGET tlx_osl_camera POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E make_directory "${TLX_OSL_OUT}"
        COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:tlx_osl_camera>" "${TLX_OSL_OUT}"
        COMMAND ${CMAKE_COMMAND} "-DEXE=$<TARGET_FILE:tlx_osl_camera>" "-DOUT=${TLX_OSL_OUT}"
                "-DSEARCH=${TLX_OSL_ROOT}/bin;${TLX_OSL_DEPS}/bin"
                -P "${CMAKE_SOURCE_DIR}/scripts/copy_runtime_dlls.cmake"
        ${TLX_OSL_STUB_COPIES}
        COMMAND ${CMAKE_COMMAND} "-DOUT=${TLX_OSL_OUT}" "-DLIST=${CMAKE_SOURCE_DIR}/core/tools/osl_stubs/removed.txt"
                -P "${CMAKE_SOURCE_DIR}/scripts/remove_listed.cmake"
        COMMENT "Copying the OSL camera compiler and its DLLs into the add-on")
else()
    message(STATUS "OSL not found in ${TLX_OSL_ROOT}: OSL camera shaders disabled")
endif()

# Host core: a plain C ABI DLL the Blender add-on loads with ctypes.
add_library(mirage_core SHARED
    core/src/api.cpp
    core/src/glare.cu
    core/src/points.cu
    core/src/renderer.cpp
    core/src/strokes.cpp)
# The stroke table must be the same bytes on every compiler: no contraction, no fast-math, no /arch.
if(MSVC)
    set_source_files_properties(core/src/strokes.cpp PROPERTIES COMPILE_OPTIONS "/fp:precise")
else()
    set_source_files_properties(core/src/strokes.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
endif()
set_target_properties(mirage_core PROPERTIES CUDA_ARCHITECTURES "75;86")
target_include_directories(mirage_core
    PUBLIC core/include
    PRIVATE "${OPTIX_INCLUDE_DIR}" core/src)
target_compile_definitions(mirage_core PRIVATE TLX_BUILDING NOMINMAX WIN32_LEAN_AND_MEAN)
target_link_libraries(mirage_core PRIVATE CUDA::cudart_static)
if(MSVC)
    # cudart_static asks for the static CRT; keep the DLL on the one /MD runtime.
    target_link_options(mirage_core PRIVATE /NODEFAULTLIB:LIBCMT)
endif()
add_dependencies(mirage_core tlx_kernels tlx_osl_services)

add_custom_command(TARGET mirage_core POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory "${TLX_ADDON_LIB}"
    COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_FILE:mirage_core>" "${TLX_ADDON_LIB}"
    COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_OBJECTS:tlx_kernels>" "${TLX_ADDON_LIB}"
    COMMAND ${CMAKE_COMMAND} -E copy "$<TARGET_OBJECTS:tlx_osl_services>" "${TLX_ADDON_LIB}"
    COMMAND_EXPAND_LISTS
    COMMENT "Copying core and kernels into the add-on")
