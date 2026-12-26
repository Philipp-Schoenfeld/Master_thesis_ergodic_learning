# Nichtautorprüfung #123 / #136 · RQ3-Archivnachtrag

Codex, 26.12.2026 · 811839383. **Für die korrigierten historischen und explorativen Aussagen freigegeben.** Die Archivdaten erlauben keine kontrollierte Aussage über zusätzliche Formfamilien oder kausale Effekte einzelner Modellkomponenten.

## Kontrolle

- Die [Reproduktion](repro_136.py) unter `runs/review136_claude/open_claims` lief in 157 s mit Exit 0. Alle sieben CSVs und `diagnostics.json` sind bytegleich. Die sechs Tests in `test_rq3_open_claims.py` bestanden im [Gesamtlauf](extension_implementation_136_r1.md). Die beiden SQLite-Quellen laufen über `ro_connect`. Git zeigt keine Änderung unter `transfer/`.
- C2 verknüpft nach Form, Variante und Seed, prüft die Vollbahn mit `ExploreExploitErgodic` und kürzt jedes der 1.260 Paare auf das gemeinsame Minimum (Toleranz 0,001). Größter Absolutfehler des Vollbahnscores 0,00012559. Die Punktgewichtung im Archiv bleibt erhalten. Der Präfixvergleich enthält keine neue Planung.
- C29 prüft die gespeicherten float16-Mittelwerte gegen die auf das 64er-Raster übertragene Wahrheit. Der maximale RMSE-Unterschied bei 7.560 Endrunden beträgt 0,0000144293. Hellinger verwendet normalisierte und beschnittene Mittelwerte. Ein kleiner RMSE-Reproduktionsfehler bestätigt die Dekodierung, liefert aber keine posterioren Kovarianzen.
- Alle 84 Phase-2-Mediane wurden separat aus den 650 Pilotzeilen nachgerechnet, mit Paarung je Form und anschließender Zusammenlegung der Differenzen von A und greek_upper_0. Alle stimmen auf 10⁻¹². Beide Holm-Spalten wurden unabhängig aus den unbereinigten p-Werten rekonstruiert. Die 20 Korrekturfamilien umfassen 3 Gruppen für C2 und C25, 6 für C29 und 11 für den Piloten. Für die Stressarchive arbeitet der Vorzeichenwechseltest auf den sieben Familienmitteln mit allen 128 Vorzeichenmustern. Die Konfidenzintervalle beziehen sich dagegen auf den Median der Formdifferenzen mit Wiederziehung ganzer Familien.

## Konsequenzen für Bericht 05 und Synthese

C2 ist abgeschwächt. Beim finalen Vergleich gegen lintsvec_full gewinnen sechs Familienmittel, beim Präfix sieben. Nur gegen dit630 zeigen beide Auswertungen sieben Siege unter diesen beiden Gegnern. Die stärkere Aussage zum Endwert widersprach der eigenen Tabelle. C25 liefert keinen Nachweis eines Vorteils, auch keinen Gleichwertigkeitsnachweis. C29 gilt in der präzisierten Fassung. Der Hellinger-Median ergibt Rang 13 auf beiden Kerneln, das Mittel Rang 12 auf AK und 13 auf RBF. Kein familienbasierter Stressvergleich erreicht nach Holm 5 %. Die ungleichen Pfadlängen und historischen Start- und Rauschregeln bleiben Einschränkungen.

C11 gilt innerhalb des Piloten für swept06 in 6/6 Zellen mit dit630 gegenüber linear. Bei C12 liegt old500 in drei Zellen signifikant zurück, bei AK mit Sun signifikant vorn. Bei C13 hat selfsup in 4/6 Zellen das kleinste E_truth-Mittel, bei Sun in beiden Fällen dit630. Der RMSE von selfsup liegt in allen sechs Zellen nach Holm über dem von dit630. Die Endpunkte von E1.4 ersetzen diese Tests nicht.
