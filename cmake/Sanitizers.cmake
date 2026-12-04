# Sanitizers.cmake: global sanitizer instrumentation (docs/plan.md 13.7, 14).
#
# BABE_KV_SANITIZE accepts:
#   ""                    no instrumentation
#   "address;undefined"   ASan + UBSan (also "address" or "undefined" alone)
#   "thread"              TSan
# UBSan is built with -fno-sanitize-recover so that any finding fails the test.

include_guard(GLOBAL)

function(babe_kv_enable_sanitizers)
  if(NOT BABE_KV_SANITIZE)
    return()
  endif()
  if(NOT (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    message(FATAL_ERROR "BABE_KV_SANITIZE requires GCC or Clang")
  endif()

  set(allowed address undefined thread)
  foreach(s IN LISTS BABE_KV_SANITIZE)
    if(NOT s IN_LIST allowed)
      message(FATAL_ERROR "BABE_KV_SANITIZE: unknown sanitizer '${s}' (allowed: ${allowed})")
    endif()
  endforeach()
  if("thread" IN_LIST BABE_KV_SANITIZE AND "address" IN_LIST BABE_KV_SANITIZE)
    message(FATAL_ERROR "BABE_KV_SANITIZE: 'thread' cannot be combined with 'address'")
  endif()

  list(JOIN BABE_KV_SANITIZE "," san_list)
  set(flags "-fsanitize=${san_list}" -fno-omit-frame-pointer -g)
  if("undefined" IN_LIST BABE_KV_SANITIZE)
    list(APPEND flags -fno-sanitize-recover=all)
  endif()

  add_compile_options(${flags})
  add_link_options("-fsanitize=${san_list}")
  message(STATUS "babe_kv: sanitizers enabled: ${san_list}")
endfunction()
