# Build step of the kernel cache (KernelCache.cmake): copies a library's freshly compiled objects into the cache entry
# ENTRY, with the key text KEY_FILE beside them. OBJECTS lists the object files, separated by "|". The entry is filled
# under a temporary name and then renamed, so that a build stopped half way, or two builds storing the same entry at
# once, never leave an entry that looks complete and is not. An entry that exists already is left alone.

# a script run with cmake -P sets no policies of its own: IN_LIST (CMP0057) is an error under CMake 3.x without this
cmake_policy(VERSION 3.26)

if(EXISTS "${ENTRY}/objects.txt")
    return()
endif()
# an entry folder without its list is not one this script wrote (it renames complete folders only): replace it
file(REMOVE_RECURSE "${ENTRY}")
string(REPLACE "|" ";" _objects "${OBJECTS}")
string(RANDOM LENGTH 8 _tag)
set(_tmp "${ENTRY}.tmp-${_tag}")
file(REMOVE_RECURSE "${_tmp}")
file(MAKE_DIRECTORY "${_tmp}")
set(_names "")
foreach(_o IN LISTS _objects)
    get_filename_component(_n "${_o}" NAME)
    if("${_n}" IN_LIST _names)
        file(REMOVE_RECURSE "${_tmp}")
        message(WARNING "Kernel cache: two objects named ${_n}; ${ENTRY} not stored")
        return()
    endif()
    list(APPEND _names "${_n}")
    file(COPY "${_o}" DESTINATION "${_tmp}")
endforeach()
file(COPY "${KEY_FILE}" DESTINATION "${_tmp}")
get_filename_component(_keyname "${KEY_FILE}" NAME)
file(RENAME "${_tmp}/${_keyname}" "${_tmp}/key.txt")
list(JOIN _names "\n" _list)
file(WRITE "${_tmp}/objects.txt" "${_list}\n")
file(RENAME "${_tmp}" "${ENTRY}" RESULT _rc)
if(NOT _rc EQUAL 0)
    # another build stored the same entry first
    file(REMOVE_RECURSE "${_tmp}")
endif()
