# Aşama 11 değişiklikleri

| Dosya | Değişiklik ve gerekçe |
| --- | --- |
| `rapid_adapter.py`, `ocr.py` | RapidOCR v3.10.0 için yerel PP-OCRv5 ONNX tespit ve Latin tanıma oturumları eklendi. Çıktı mevcut metin, güven ve poligon sözleşmesine dönüşüyor. `OcrEngine` tam ve bölgesel koordinatları aynı yöntemle işliyor. RapidOCR’un `API_KEY` etiketinde ürettiği `I` ve `l` karışması etiketle sınırlı biçimde düzeltildi. |
| `config.py`, `ocr_worker.py` | RapidOCR seçiminde `.venv-rapid` işçisi kullanılıyor. Sentetik ısınma CUDA oturumlarını doğruluyor. Başlatma veya çıkarım hatası mevcut PaddleOCR CPU geri dönüşünü tetikliyor. |
| `capture_session.py`, `gui.py` | Kullanıcı alternatif motoru kontrol penceresinden seçebiliyor. Aktif motor ve geri dönüş gösteriliyor. Aynı kaynağın son onaylı karesi, motor değişiminde yeni tam tarama onayına kadar tutuluyor. |
| `stage10b_live.py`, `stage10b_ocr_compare.py` | Mevcut sentetik Chrome düzeneği RapidOCR, kısa akış ve ayrı ilk onaylı IBAN tekrarı için kullanılabiliyor. Ölçüm yardımcıları ayrı CUDA hazırlık süresini bekleyebiliyor. |
| `stage11_dataset.py`, `stage11_benchmark.py` | Sabit sürümlü küçük dış havuz ve mevcut maskeleme ölçerini kullanan aynı piksel karşılaştırması eklendi. Sonuçlar örnek kimliği, ölçüm ve sayım içeriyor. |
| `tests/test_rapid_ocr.py`, `tests/test_capture_session.py`, `tests/test_gui.py` | Tam ve bölgesel koordinatlar, CUDA sağlayıcısının doğrulanması, GPU hatası, motor değişiminde eski iş ve önbellek iptali ve arayüz etiketleri sınandı. |
| `requirements-rapid.txt`, `.gitignore`, `README.md` | Ayrı ortam kurulumu, yerel veri konumu ve kullanıcı seçimi belgelendi. |

Test ve ölçüm sonuçları [Aşama 11 raporunda](stage11_report.md). Ham sayımlar ve tekrar komutları [sonuç klasöründe](stage11_results/).
