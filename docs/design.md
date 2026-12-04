# Design

Dieses Dokument fasst das Design von `babe_kv` zusammen. Verbindlich ist der
Plan in [`plan.md`](plan.md); hier stehen Entscheidungen, die sich während der
Umsetzung ergeben, mit Verweis auf den jeweiligen Planabschnitt.

## Überblick

Siehe `plan.md`, Abschnitt 2 (Architektur-Überblick).

## Kerntypen

Siehe `plan.md`, Abschnitt 4. Ergänzungen aus der Umsetzung folgen ab M1.

## Schnittstelle `memory_i`

Siehe `plan.md`, Abschnitt 5 (inklusive der Verträge V1–V5, L1, L2).

## Implementierungen

- `kv` (Abschnitt 6)
- `kv_iswa` (Abschnitt 7)
- `recurrent` (Abschnitt 8)
- `hybrid` (Abschnitt 9)

## Registry und Plugins

Siehe `plan.md`, Abschnitt 11, sowie [`abi.md`](abi.md).

## Build und Tooling

Siehe `plan.md`, Abschnitt 14.

### Umsetzungsnotizen M0

- CMake-Minimum ist 3.25 statt 3.24, weil `FetchContent_Declare(... SYSTEM)`
  die GoogleTest-Header aus dem strengen Warnungsset heraushält.
- Die Presets heißen `dev-debug`/`dev-release` (mit `-Werror`); `debug` und
  `release` aus dem Plan existieren zusätzlich ohne `-Werror`.
- Sanitizer- und Coverage-Flags werden global gesetzt, damit auch GoogleTest
  instrumentiert ist (für TSan nötig).
- Installation und `babe_kvTargets.cmake` kommen mit dem ersten installierbaren
  Target (ab M1); das Config-Template wird schon jetzt im Build-Baum erzeugt.
