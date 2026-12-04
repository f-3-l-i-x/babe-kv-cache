# PL-14: a plugin exports exactly one dynamic symbol, babe_kv_plugin_entry_v1.
#   cmake -DNM=<nm> -DLIB=<plugin.so> -P check_exports.cmake
# With -DPREFIX=<prefix>: every exported symbol starts with <prefix> (and at
# least one exists); used for libbabe_kv_host.so (prefix babe_kv_).
if(NOT NM OR NOT LIB)
  message(FATAL_ERROR "check_exports.cmake: NM and LIB are required")
endif()
execute_process(
  COMMAND "${NM}" -D --defined-only "${LIB}"
  OUTPUT_VARIABLE out
  ERROR_VARIABLE err
  RESULT_VARIABLE rc)
if(NOT rc EQUAL 0)
  message(FATAL_ERROR "nm failed (${rc}): ${err}")
endif()
string(REGEX MATCHALL "[^\n]+" lines "${out}")
set(symbols "")
foreach(line IN LISTS lines)
  string(REGEX REPLACE "^[0-9a-fA-F]* *[A-Za-z] +" "" sym "${line}")
  list(APPEND symbols "${sym}")
endforeach()
if(PREFIX)
  list(LENGTH symbols n)
  if(n EQUAL 0)
    message(FATAL_ERROR "${LIB} exports nothing")
  endif()
  foreach(sym IN LISTS symbols)
    if(NOT sym MATCHES "^${PREFIX}")
      message(FATAL_ERROR "${LIB} exports '${sym}', expected only ${PREFIX}* symbols")
    endif()
  endforeach()
  message(STATUS "${LIB}: exports ${n} symbols, all ${PREFIX}*")
  return()
endif()
if(NOT symbols STREQUAL "babe_kv_plugin_entry_v1")
  message(FATAL_ERROR "${LIB} exports [${symbols}], expected only babe_kv_plugin_entry_v1")
endif()
message(STATUS "${LIB}: exports only babe_kv_plugin_entry_v1")
