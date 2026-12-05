# AbiFreeze.FrozenFilesAreUnchanged: the frozen ABI 1.0 headers and the freeze
# tables are byte-identical to the state of the freeze (M11). Editing them
# would silently loosen the static_asserts of tests/abi; a new minor version
# adds a new frozen copy and a new table instead (docs/abi.md "ABI 1.0 freeze
# and evolution").
#
# cmake -DDIR=<tests/abi> -P check_frozen.cmake
set(frozen_files
  "frozen_v1_0/include/babe_kv/c/babe_kv_types.h=52d4059c6c299e7de28c6979db65839a6c4930dbe35597abc7b35a6219c50343"
  "frozen_v1_0/include/babe_kv/c/babe_kv_plugin.h=fc37ccab160c1720552d0727d24799172e1325cb1a60223cb526bacaecc24b1b"
  "frozen_v1_0/include/babe_kv/c/babe_kv_host.h=224faad28c173ea575169358231228d34a4dcfbd13a5277b6ebc28eb09af56fb"
  "abi_v1_0.def=a2731ecbefc7b3244466e6ecacb40f74b513192492158b7cb24553eef1914bba"
  "host_v1_0.def=acc0266f68552e9e74ab54f37a6fb7dc9b2b34bffe3724d3f9f898dbf6c76134")

set(failed FALSE)
foreach(entry IN LISTS frozen_files)
  string(REPLACE "=" ";" parts "${entry}")
  list(GET parts 0 file)
  list(GET parts 1 expected)
  if(NOT EXISTS "${DIR}/${file}")
    message(SEND_ERROR "${file}: missing")
    set(failed TRUE)
    continue()
  endif()
  file(SHA256 "${DIR}/${file}" actual)
  if(NOT actual STREQUAL expected)
    message(SEND_ERROR "${file}: SHA-256 ${actual}, frozen ${expected}: the file of the ABI 1.0 freeze was edited")
    set(failed TRUE)
  endif()
endforeach()
if(failed)
  message(FATAL_ERROR "the ABI 1.0 freeze was modified")
endif()
message(STATUS "ABI 1.0 freeze: ${DIR} unchanged")
