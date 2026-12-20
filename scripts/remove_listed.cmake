# Deletes the files named in LIST (one per line) from OUT.
#     cmake -DOUT=<dir> -DLIST=<file> -P remove_listed.cmake
file(STRINGS "${LIST}" names)
foreach(name IN LISTS names)
    file(REMOVE "${OUT}/${name}")
endforeach()
