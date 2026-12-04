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

Noch keine Einträge (M0).

## Korrigierte Planerwartungen

Noch keine Einträge (M0).
