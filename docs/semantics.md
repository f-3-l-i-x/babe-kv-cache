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
| llama.cpp | `quantize_row_q8_0_ref` (`ggml/src/ggml-quants.c:273-296`) speichert `roundf(x*id)` per impliziter Konvertierung `float → int8_t`. Für NaN, ±Inf und Werte außerhalb von `int8_t` ist das in C undefiniert. Auf x86-64 ergibt `cvttss2si` dann `INT32_MIN` bzw. den gekürzten int32-Wert, gespeichert wird das niedrigste Byte. |
| babe_kv | Exakt dieses x86-64-Verhalten ist definiert: auf `int32` kürzen (NaN, Inf und außerhalb des Bereichs → `INT32_MIN`), dann das niedrigste Byte. Für jeden endlichen Block ohne NaN (`\|x·id\| ≤ 127.5`) ist das Ergebnis bitgleich mit der Referenz, ohne jeden Sonderfall. `amax` folgt ggmls `MAX`-Makro einschließlich der Reihenfolgeabhängigkeit bei NaN (llama-verification.md Teil 3, Punkt 3). |
| Begründung | Kein undefiniertes Verhalten im Kern (UBSan läuft mit `-fno-sanitize-recover`), und das Ergebnis entspricht dem, was llama.cpp auf der Zielplattform tatsächlich schreibt. |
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
| Test | `RefRope.*`, `AllTypes/ShiftRowsTest.*` |

## Korrigierte Planerwartungen

Noch keine Einträge (M1).
