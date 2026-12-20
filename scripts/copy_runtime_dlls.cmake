# Copies the DLLs an executable needs, found in SEARCH, next to it in OUT.
#     cmake -DEXE=<exe> -DOUT=<dir> "-DSEARCH=<dir;dir>" -P copy_runtime_dlls.cmake
file(GET_RUNTIME_DEPENDENCIES
    EXECUTABLES "${EXE}"
    DIRECTORIES ${SEARCH}
    RESOLVED_DEPENDENCIES_VAR found
    UNRESOLVED_DEPENDENCIES_VAR missing
    PRE_EXCLUDE_REGEXES "api-ms-.*" "ext-ms-.*"
    POST_EXCLUDE_REGEXES ".*[Ww][Ii][Nn][Dd][Oo][Ww][Ss][/\\\\][Ss]ystem32.*")
foreach(dll IN LISTS found)
    file(COPY "${dll}" DESTINATION "${OUT}")
endforeach()
list(LENGTH found n)
message(STATUS "Copied ${n} DLLs to ${OUT}")
if(missing)
    message(STATUS "Not found (expected to come from the system): ${missing}")
endif()
