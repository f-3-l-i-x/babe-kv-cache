# Plugin-C-ABI v1

Dieses Dokument beschreibt die stabile C-Schnittstelle für Speicher-Plugins
(`include/babe_kv/c/babe_kv_types.h`, `babe_kv_plugin.h`) und die
Host-C-Fassade (`babe_kv_host.h`). Grundlage ist `plan.md`, Abschnitt 11. Bis
zum Tag v0.1.0 gilt die ABI als Entwurf.

## Versionierung

`BABE_KV_ABI_MAJOR` / `BABE_KV_ABI_MINOR`, Regeln für kompatible Erweiterungen.

## Einstiegspunkt und Export

Einziges exportiertes Symbol: `babe_kv_plugin_entry_v1`. Durchgesetzt über
`cmake/plugin.version.map`, versteckte Sichtbarkeit und
`-Wl,--exclude-libs,ALL` (CMake-Funktion `babe_kv_add_plugin`).

## Strukturen und `struct_size`

## Zeiger-Arrays

## Strides

## Out-Parameter

## Fehler und Statuscodes

## Lebensdauer und Threads

## Host-C-Fassade (`babe_kv_host.h`)
