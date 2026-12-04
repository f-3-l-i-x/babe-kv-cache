# Warnings.cmake: project warning set (docs/plan.md section 14).
#
# babe_kv_set_warnings(<target>) applies the warning flags to a target we own.
# Third-party code (GoogleTest) is never given these flags.
# BABE_KV_WERROR turns warnings into errors (enabled by the dev-* presets).

include_guard(GLOBAL)

set(BABE_KV_WARNINGS_COMMON
  -Wall
  -Wextra
  -Wpedantic
  -Wconversion
  -Wsign-conversion
  -Wshadow)

set(BABE_KV_WARNINGS_CXX
  -Wnon-virtual-dtor
  -Wold-style-cast)

function(babe_kv_set_warnings target)
  if(NOT (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"))
    message(WARNING "babe_kv_set_warnings: unsupported compiler ${CMAKE_CXX_COMPILER_ID}")
    return()
  endif()

  target_compile_options(${target} PRIVATE
    ${BABE_KV_WARNINGS_COMMON}
    $<$<COMPILE_LANGUAGE:CXX>:${BABE_KV_WARNINGS_CXX}>)

  if(BABE_KV_WERROR)
    target_compile_options(${target} PRIVATE -Werror)
    # GCC 12 and 14 report false -Warray-bounds / -Wstringop-overflow
    # positives inside libstdc++'s memcpy for small std::vector copies and
    # initializer-list assignments at -O3 (e.g. GCC bugs 105651, 107138).
    # Keep them visible, but not fatal.
    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
       AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12)
      target_compile_options(${target} PRIVATE
        -Wno-error=array-bounds -Wno-error=stringop-overflow)
    endif()
  endif()

  # Debug builds: libstdc++ assertions and frame pointers for useful stacks.
  target_compile_definitions(${target} PRIVATE
    $<$<AND:$<CONFIG:Debug>,$<COMPILE_LANGUAGE:CXX>>:_GLIBCXX_ASSERTIONS>)
  target_compile_options(${target} PRIVATE
    $<$<CONFIG:Debug>:-fno-omit-frame-pointer>)
endfunction()
