# Plugin C ABI v1

This document describes the stable C interface for memory plugins
(`include/babe_kv/c/babe_kv_types.h`, `babe_kv_plugin.h`) and the
host C facade (`babe_kv_host.h`). It is based on `plan.md`, section 11. Until
the tag v0.1.0 the ABI is considered a draft.

## Versioning

`BABE_KV_ABI_MAJOR` / `BABE_KV_ABI_MINOR`, rules for compatible extensions.

## Entry point and export

The only exported symbol: `babe_kv_plugin_entry_v1`. Enforced via
`cmake/plugin.version.map`, hidden visibility and
`-Wl,--exclude-libs,ALL` (CMake function `babe_kv_add_plugin`).

## Structures and `struct_size`

## Pointer arrays

## Strides

## Out parameters

## Errors and status codes

## Lifetime and threads

## Host C facade (`babe_kv_host.h`)
