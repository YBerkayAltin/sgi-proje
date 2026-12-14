# Aşama 15 değişiklikleri

| Dosya | Değişiklik |
| --- | --- |
| `capture.py`, `capture_session.py` | DXcam kaynak sorgusunu fiziksel kimlik ve geometri denetimli yeniden kullanma, bölgesel ret sonrası beklemeden tam tarama, yeni işten önce nesil doğrulaması, boşta yakalamasız GPU hazırlığı. |
| `regional.py`, `safe_frame.py` | Kesin BGR fark maskesi, doğrulanmış öteleme ipucu, daha küçük tarama planını seçme, hibrit tam tarama sonrası eski maske kapsamının kesin doğrulanması. |
| `masking.py` | Örtüşen otomatik maskelerde dikdörtgenlerin kesin birleşim alanını boyama. |
| `ocr_worker.py` | Görsel modeli iş bazında seçme, görsel seçenek değişiminde hazır OCR sürecini koruma ve hazır iş için sınırlı zaman aşımı. |
| `gui.py` | GPU ortamında ilk açılış profili, uzun onay bekleme uyarısı ve paylaşım penceresinin bağımsız güncelleme takvimi. |
| `stage10b_live.py`, `stage11_benchmark.py` | 30 FPS sentetik girdi, 1080p oturum, ayrı zamanlama, kararlılık ve maskeleme kontrolleri. Tarayıcı işaretçisi için tam çözünürlüklü doğrulama. |
| `stage15_summary.py`, `stage15_evaluation.py`, `stage15_window_probe.py` | Canlı metrikleri, yöntem karşılaştırmasını ve Windows pencere dışlamasını tekrar üretme. |
| `tests/test_motion.py`, `tests/test_masking.py` | Piksel eşleşmesi bozulduğunda eski onayı koruma ve ilgisiz köşeleri açık bırakma regresyonları. |
| `README.md`, `docs/architecture.md`, `final_project_summary.md` | Kullanım, profil kararı, bilinen sınırlamalar, lisanslar, güncel mimari ve akademik özet. |
| `stage15_report.md`, `stage15_results/` | Geçerli ve başarısız koşular, sayısal sonuçlar, ölçüm açıklamaları ve yeniden üretim adımları. |
