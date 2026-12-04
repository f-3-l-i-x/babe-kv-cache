# Semantik und Abweichungen von llama.cpp

Dieses Dokument hält fest, wie sich `babe_kv` verhält, wo das von llama.cpp
(Commit `32da68d`) abweicht und mit welchem Test die Abweichung abgesichert
ist. Jede bewusste Abweichung („bewusste Abweichung“ im Plan) bekommt hier
einen Eintrag. Ebenso jede Planerwartung, die sich bei der Umsetzung als
falsch herausstellt, mit Begründung.

## Format eines Eintrags

| Feld | Inhalt |
|---|---|
| Thema | betroffene Operation oder Eigenschaft |
| llama.cpp | Verhalten in `32da68d` mit Quellverweis |
| babe_kv | Verhalten in dieser Bibliothek |
| Begründung | warum abgewichen wird |
| Test | Name des absichernden Tests |

## Bewusste Abweichungen

### S-01 q8_0: nicht endliche oder zu große Quants (M1)

| Feld | Inhalt |
|---|---|
| Thema | `quantize_row_q8_0` bei NaN/Inf im Block, bei winzigem subnormalem `amax` (`1/d == inf`) und bei Elementen vor einem NaN, die ggmls `MAX` „vergisst“ |
| llama.cpp | `quantize_row_q8_0_ref` (`ggml/src/ggml-quants.c:273-296`) speichert `roundf(x*id)` per impliziter Konvertierung `float → int8_t`. Für NaN, ±Inf und Werte außerhalb von `int8_t` ist das in C undefiniert; das Ergebnis hängt vom Compiler und der Codegenerierung ab. Skalarer x86-64-Code von gcc (`-O0` bis `-O3 -march=native`) und clang `-O0` nutzt `cvttss2si`: `INT32_MIN` bzw. der gekürzte int32-Wert, gespeichert wird das niedrigste Byte. clang `-O3` (ohne `-march`) vektorisiert die Schleife dagegen mit sättigenden Packs und speichert `-128`/`127`. |
| babe_kv | babe_kv **definiert** dieses Verhalten selbst, nach dem Vorbild von gccs skalarem `cvttss2si`-Code: auf `int32` kürzen (NaN, Inf und außerhalb des Bereichs → `INT32_MIN`), dann das niedrigste Byte. Das ist keine Eigenschaft der Referenz: mit anderen Compilern oder vektorisiertem Code kann llama.cpp für diese Eingaben gesättigte Werte schreiben. Für jeden endlichen Block ohne NaN (`\|x·id\| ≤ 127.5`, also jede definierte Eingabe) ist das Ergebnis bitgleich mit der Referenz, ohne jeden Sonderfall und unabhängig vom Compiler. `amax` folgt ggmls `MAX`-Makro einschließlich der Reihenfolgeabhängigkeit bei NaN (llama-verification.md Teil 3, Punkt 3). |
| Begründung | Kein undefiniertes Verhalten im Kern (UBSan läuft mit `-fno-sanitize-recover`) und ein plattformunabhängiges, festgelegtes Ergebnis. Gewählt ist das, was ein gcc-Build von llama.cpp auf x86-64 schreibt. Ein Crosscheck mit nicht endlichen Blöcken ist nur gegen einen solchen Build bitgleich; sonst werden diese Blöcke ausgenommen. |
| Test | `Q8_0.NaNFollowsGgmlMaxSemantics`, `Q8_0.InfinityGivesInfScaleAndZeroQuants`, `Q8_0.TinySubnormalAmaxIsDefined`, `Q8_0Ref.RandomBitPatterns`, `Q8_0Ref.DegenerateBlocks` |

### S-02 q8_0 bitgleich mit `_ref`, nicht mit dem SIMD-Pfad (M1)

| Feld | Inhalt |
|---|---|
| Thema | Quantisierung von K/V-Zeilen nach q8_0 |
| llama.cpp | Cache-Schreibzugriffe (`set_rows`, `cpy`) nutzen auf der CPU den SIMD-Quantisierer `quantize_row_q8_0` (x86 AVX2: `id = 127/amax`, Rundung half-to-even), nicht `quantize_row_q8_0_ref` (llama-verification.md Teil 3, Punkt 3b). |
| babe_kv | Immer die Referenzformel: `id = d ? 1/d : 0` aus dem ungerundeten f32-`d`, `roundf` (Hälften weg von 0). `d` ist in beiden Pfaden identisch; `qs` kann gegenüber dem SIMD-Pfad um ±1 abweichen. |
| Begründung | Plan 4.1: deterministisch und plattformunabhängig. Der Crosscheck (13.8) weist die Abweichung zum SIMD-Pfad getrennt aus. |
| Test | `Q8_0.HalfwayValuesRoundAwayFromZero`, `Q8_0.ExactFormulaIdFromUnroundedScale`, `Q8_0Ref.*` |

### S-03 fp16: NaN-Kodierung wie ggmls Software-Konverter (M1)

| Feld | Inhalt |
|---|---|
| Thema | `fp32_to_fp16` und `fp16_to_fp32` für NaN |
| llama.cpp | `GGML_FP32_TO_FP16` (`ggml/src/ggml-impl.h:462-486`) liefert für jedes NaN `sign \| 0x7E00`. Das CPU-Backend nutzt dagegen F16C (`_cvtss_sh`), das die oberen 10 Payload-Bits behält. `GGML_FP16_TO_FP32` ist exakt und macht ein signalisierendes NaN durch die Float-Multiplikation still. |
| babe_kv | `fp32_to_fp16(NaN) = sign \| 0x7E00` (bitgleich mit der Software-Referenz und damit mit `quantize_row_q8_0_ref`); `fp16_to_fp32` behält Vorzeichen und Payload und setzt das Quiet-Bit. Alle anderen Werte: IEEE binary16, RNE, Überlauf (`\|x\| ≥ 65520`) → ±Inf. Die Umsetzung ist reine Ganzzahlarithmetik und hängt nicht vom Rundungsmodus oder FTZ/DAZ ab. |
| Begründung | Plan 4.1 verlangt bitgleiche Formate; maßgeblich ist die Referenz. NaN-Bitmuster werden im Crosscheck nicht gegen das F16C-Backend verglichen. |
| Test | `Fp16.ExhaustiveHalfToFloat`, `Fp16.ExhaustiveRoundTripHalfFloatHalf`, `Fp16.StridedSweepOverAllFloatBitPatterns`, `Fp16.SelectedEdgeCases` |

### S-04 Referenz-RoPE nur ohne YaRN (M1, Vorgriff auf M7)

| Feld | Inhalt |
|---|---|
| Thema | `ref::rope_f32`, `ref::rope_shift_rows` |
| llama.cpp | `ggml_rope_ext` mit `ext_factor`, `attn_factor`, `beta_fast/slow`, `n_ctx_orig` und optionalen `freq_factors`; SWA-Layer können eine eigene `freq_base` haben (llama-verification.md Teil 3, Punkt 6). |
| babe_kv | Die Referenz rechnet wie ggmls CPU-Pfad für `ext_factor = 0`, `attn_factor = 1`, ohne `freq_factors` (iterierte Multiplikation `theta *= theta_scale`, `cosf`/`sinf`, NORM-Paare `(2k, 2k+1)`, NEOX-Paare `(k, k + n_rot/2)`). Der K-Shift rotiert f32 in place, f16 elementweise f16 → f32 → f16 nur auf den `n_rot` Dimensionen und q8_0 als ganze Zeile (dequantisieren → rotieren → neu quantisieren). |
| Begründung | `rope_spec` (Plan 4.3) kennt die YaRN-Parameter nicht. Ob sie ergänzt oder in `validate` abgelehnt werden, wird in M7 entschieden; bis dahin ist der Umfang hier festgehalten. |

**Zeilen mit `delta == 0` (bewusste Abweichung).** llama.cpp rotiert beim
K-Shift *jede* Zelle jedes Streams (`get_size()·n_stream` Zeilen,
`src/llama-kv-cache.cpp:2345`), leere und nicht verschobene Zellen mit
Shift 0 (`set_input_k_shift`, `:1681-1693`). Eine Rotation um 0 ist in ggmls
`rotate_pairs` keine bitweise Identität: `x0·1 − x1·0` macht aus `x0 = −0`
ein `+0`, wenn der Partner `x1` negativ ist, und ein Inf/NaN-Partner macht
`x0` zu NaN (f32 und f16). `ref::rope_shift_rows` lässt Zeilen mit
`delta == 0` dagegen unverändert, wie es der Vertrag von `shift_fn` im Plan
festlegt (Plan Abschnitt 5, `shift_fn`: „0 = unchanged“). Für endliche Werte ohne `−0` ist das
Ergebnis identisch; bei q8_0 ist Dequantisieren → Rotation um 0 →
Requantisieren einer referenzquantisierten Zeile ohnehin idempotent. Folge
für den Byte-Crosscheck (P-SHIFT, M7/M11): Zellen mit Shift 0 werden vom
bitweisen Vergleich der K-Daten ausgenommen (bzw. nur numerisch verglichen).
Test: `AllTypes/ShiftRowsTest.ShiftsOnlyRowsWithDelta`.
| Test | `RefRope.*`, `AllTypes/ShiftRowsTest.*` |

### S-05 Plugins: `--no-undefined` entfällt bei Clang mit Sanitizern (M1)

| Feld | Inhalt |
|---|---|
| Thema | Linkflags von `babe_kv_add_plugin` (`cmake/BabeKvPlugin.cmake`) |
| llama.cpp | nicht betroffen (Planvorgabe 11.4: Plugins mit `-Wl,--no-undefined`) |
| babe_kv | `-Wl,--no-undefined` wird gesetzt, außer wenn Clang (C oder C++) mit Sanitizern baut (`BABE_KV_SANITIZE` oder `-fsanitize=` in den Flags bzw. Verzeichnisoptionen). Mit gcc bleibt die Prüfung auch unter Sanitizern aktiv. Die Cache-Option `BABE_KV_PLUGIN_NO_UNDEFINED` (Standard `ON`) schaltet sie für andere Toolchains ganz ab. |
| Begründung | Clang linkt die Sanitizer-Laufzeiten bewusst nicht in Shared Objects; `__asan_*`, `__tsan_*` und `__ubsan_*` kommen aus dem Executable. Mit `--no-undefined` scheitert deshalb jedes Plugin am Linken, und die TSan-Pflicht für Registry/Loader (Plan 13.7) wäre mit clang nicht erfüllbar. gcc linkt `libasan.so`/`libtsan.so`/`libubsan.so` in Shared Objects, dort bleibt die Prüfung sinnvoll. |
| Test | `PluginLinkSmoke.ModuleLinksLoadsAndRuns` (baut ein Modul über `babe_kv_add_plugin` mit den aktiven Compiler- und Sanitizerflags und lädt es per `dlopen`) |

### S-06 Größenberechnung von Tensoren und Zeilen (M1)

| Feld | Inhalt |
|---|---|
| Thema | `row_bytes`, `try_row_bytes`, `tensor_view::contiguous`, `tensor`-Konstruktor |
| llama.cpp | `ggml_row_size` und `ggml_new_tensor` rechnen ohne Überlaufprüfung in `size_t` (`ggml/src/ggml.c`). |
| babe_kv | Alle Strides und Größen werden geprüft multipliziert und auf `PTRDIFF_MAX` begrenzt (größer kann kein Objekt sein); zusätzlich müssen Element- und Zeilenzahl in `int64_t` passen. Bei Überlauf: `try_row_bytes` → `nullopt`, `row_bytes` und `tensor` → `error(invalid_arg)`, `contiguous` → `data == nullptr`; die Ops lehnen Views mit überlaufender Zeilenzahl ab. Für jede darstellbare Größe identisch mit ggml. |
| Begründung | Ein umgebrochenes `bytes` (z. B. 0 für `{2^31, 2^31, 4, 1}` f32) ließ die Pufferprüfung passieren; anschließende Ops lasen und schrieben weit außerhalb des Puffers. Cache-Tensoren entstehen ab M2/M5 aus nutzerseitigen `n_embd`/`kv_size`/`n_stream`. |
| Test | `Dtype.RowBytesRejectsSizesAbovePtrdiffMax`, `Dtype.CheckedMul`, `TensorView.OverflowingShapesGiveNullData`, `Tensor.RejectsShapesWhoseSizeOverflows`, `Ops.ViewsWithOverflowingCountsAreRejected` |

## Korrigierte Planerwartungen

Noch keine Einträge (M1).
