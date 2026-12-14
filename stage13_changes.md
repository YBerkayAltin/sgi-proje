# Aşama 13 değişiklikleri

| Dosya | Değişiklik |
| --- | --- |
| `visual_pii.py`, `rapid_adapter.py` | Screenpipe RF-DETR v11 için yerel ONNX CUDA oturumu, doğrulanmış çıktı sözleşmesi ve ekran koordinatına dönüşüm eklendi. Mevcut CUDA DLL yükleme yolu paylaşılıyor. |
| `config.py`, `ocr_worker.py`, `capture_session.py`, `gui.py` | Aynı işçi aynı ham karede OCR ve görsel model sonucunu üretiyor. Kontrol penceresinde iki bağımsız deneysel seçenek var. Seçim eski nesli ve önbelleği iptal ediyor. |
| `safe_frame.py`, `sensitive.py`, `masking.py` | Kutu sonuçları onay öncesinde doğrulanıp OCR maskeleriyle birleştiriliyor. Önceden onaylı görsel ve giriş kutuları yalnızca doğrulanmış BGR ötelemesiyle yeniden kullanılabiliyor. |
| `smart_fields.py` | OCR etiketi yanında veya altında bir çerçeve ve doluluk kanıtı aranıyor. Alan kutusu maskeleniyor. |
| `sensitive_rules.py` | Açık sağlayıcı önekleri, JWT başlığı, erişim belirteci bağlamı ve sınırlı OCR etiket varyantları eklendi. |
| `tests/test_hybrid.py`, `tests/test_regional.py`, `tests/test_gui.py` | Hibrit onay, eski ve eksik sonuçların reddi, kaydırma, giriş alanları, koordinat ve sentetik token regresyonları sınandı. |
| `stage13_replay.py`, `stage10b_live.py`, `README.md` | Küçük karşılaştırma, yerel Chrome ve kurulum komutları eklendi. |

[Aşama 13 raporu](stage13_report.md)
