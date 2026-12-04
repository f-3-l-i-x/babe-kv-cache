# Design

Dieses Dokument fasst das Design von `babe_kv` zusammen. Verbindlich ist der
Plan in [`plan.md`](plan.md); hier stehen Entscheidungen, die sich während der
Umsetzung ergeben, mit Verweis auf den jeweiligen Planabschnitt.

## Überblick

Siehe `plan.md`, Abschnitt 2 (Architektur-Überblick).

## Kerntypen

Siehe `plan.md`, Abschnitt 4, und die Umsetzungsnotizen M1 unten.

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

### Umsetzungsnotizen M1

Kerntypen in `include/babe_kv/` und `src/core/`, Referenzmathematik in
`ref/` (`babe_kv_ref`). Verifizierte Fakten zu den (zv)-Punkten stehen in
`llama-verification.md`; Abweichungen in `semantics.md` (S-01 bis S-06).

- **Export:** `GenerateExportHeader` erzeugt `babe_kv/export.h` im Build-Baum
  (`BABE_KV_EXPORT`, leer mit `BABE_KV_STATIC_DEFINE`). `babe_kv_static_pic`
  wird aus denselben Quellen gebaut. Installation und `babe_kvTargets.cmake`
  sind jetzt aktiv; `babe_kv_ref` wird nur mit `BABE_KV_INSTALL_REF` installiert.
- **Numerik ohne FMA-Kontraktion:** `babe_kv` und `babe_kv_ref` werden mit
  `-ffp-contract=off` gebaut, damit gcc und clang dieselben Bits liefern.
- **`fp16.hpp`** ist header-only und `constexpr` (Ganzzahlarithmetik, siehe
  S-03); die Hot-Path-Ops inlinen die Konvertierung.
- **`dtype.hpp`:** zusätzlich `find_traits` (Zeiger oder `nullptr`),
  `is_valid` und `try_row_bytes` (`std::optional`) als `noexcept`-Varianten
  für den Hot Path; `traits` und `row_bytes` werfen wie im Plan.
- **`error`:** Der Konstruktor nimmt `const std::string&`, weil
  `std::runtime_error` die Nachricht ohnehin kopiert. Dazu `to_string(errc)`.
- **`allocator_i::release`** ist `noexcept`. Der Heap-Allokator legt die
  Ausrichtung in einem Präfix ab, weil `release` sie nicht übergeben bekommt
  und das ausgerichtete `operator delete` (von ASan geprüft) sie braucht.
  Null-Byte-Anforderungen liefern eindeutige Zeiger. Anforderungen über
  `PTRDIFF_MAX` sind `error(oom)`.
- **`buffer`** hat einen dritten Parameter `buffer_init` (Standard `zero`).
  `buffer_init::as_allocated` lässt den Inhalt des Allokators stehen; das
  braucht der `poison_allocator` (M4, Plan 13.7), dessen NaN-Muster sonst vom
  `memset` überschrieben würde.
- **`tensor_view`** hat Standardwerte und Helfer (`contiguous`,
  `has_dense_rows`, `nelements`, `nrows`, `row`, `flat_row`).
  `tensor::stream(s)` schneidet `ne[2]` und liefert bei ungültigem `s` eine
  Sicht mit `data == nullptr` (der Hot Path wirft nicht). Alle Größen werden
  geprüft multipliziert (`detail::checked_mul`, Grenze `PTRDIFF_MAX`), Element-
  und Zeilenzahl müssen in `int64_t` passen (`detail::element_counts_fit`);
  siehe S-06. `is_contiguous` entspricht `ggml_is_contiguous` genau (auch
  `nb[0]` ist egal, wenn `ne[0]` genau ein Block ist).
- **`ops`** liefern `[[nodiscard]] bool` statt `void`: Alle Formen und Indizes
  werden zuerst geprüft; bei `false` ist `dst` unverändert. Zeilen werden über
  `ne[1..3]` flach adressiert (Zeile `r = i1 + ne1·(i2 + ne2·i3)`), sodass
  sowohl Sichten eines Streams als auch Indizes über alle Streams funktionieren.
  Element-Zugriffe laufen über `memcpy`, Sichten müssen also nicht natürlich
  ausgerichtet sein. q8_0-Ziele werden blockweise über einen lokalen Block
  quantisiert. `set_cols` (transponiertes V) unterstützt nur f32/f16 als Ziel.
- **`ref::attention`** nimmt K/V als `tensor_view` in der `get_k`-Form
  `{head_dim, n_head_kv, n_kv}`. V darf über Strides transponiert sein
  (f32/f16). `dense` liest alle Einträge (0·NaN = NaN als Nachweis für das
  Nullen), `skipping` fasst maskierte Einträge nie an. Eine voll maskierte Zeile
  ergibt in `dense` NaN und in `skipping` 0.
- **Config-Paket:** `babe_kvTargets.cmake` wird ohne `OPTIONAL` eingebunden
  (fehlt die Datei, scheitert `find_package`), `find_dependency(Threads)`
  kommt erst mit dem ersten Target, das Threads linkt (M6).
- **Plugin-Linkflags:** `babe_kv_add_plugin` lässt `--no-undefined` bei Clang
  mit Sanitizern weg (S-05). `tests/plugin` baut schon jetzt ein Smoke-Modul
  über `babe_kv_add_plugin` und lädt es per `dlopen`, damit Linkprobleme der
  Plugin-Flags vor M6 auffallen.
- **`ref::rope`** ist schon in M1 enthalten (Parameter als eigene Struktur
  `ref::rope_params`); die Überladung mit `rope_spec` als `shift_fn` folgt in M7.
- **G-12** vergleicht gegen `tests/data/g12_attention.bin`, das
  `tests/data/gen_g12_attention.py` mit numpy (float64) erzeugt. Die Eingaben
  sind in f32 exakt, daher reproduzierbar.
- **Sanitizer lokal:** clang-ASan braucht `libclang-rt-18-dev`, das lokal fehlt;
  lokal laufen gcc-ASan/UBSan und clang ohne Sanitizer, die CI deckt clang-ASan ab.
