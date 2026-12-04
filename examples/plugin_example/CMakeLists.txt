# Example of an external project using an installed babe_kv (PL-13,
# docs/plan.md 13.6 and 14 "install-test"):
#
#   cmake -S examples/plugin_example -B build/example -DCMAKE_PREFIX_PATH=<prefix>
#   cmake --build build/example
#   build/example/example_host build/example/acme_ring_kv.so
#
# acme_ring_kv.so  a plugin built with babe_kv_add_plugin() and the SDK
#                  (the built-in kv_cache under the name acme.ring_kv)
# example_host     a host that loads the plugin from the explicit path and
#                  runs a decode through it, once with the C++ registry and
#                  once with the C facade (babe_kv_host.h)
cmake_minimum_required(VERSION 3.25)
project(babe_kv_plugin_example LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(babe_kv 0.1 REQUIRED)

babe_kv_add_plugin(acme_ring_kv SOURCES acme_ring_kv.cpp)

add_executable(example_host example_host.cpp)
target_link_libraries(example_host PRIVATE babe_kv::babe_kv)
