# Aşama 12 değişiklikleri

| Dosya | Değişiklik |
| --- | --- |
| `regional.py` | OpenCV şablon eşleştirmesi tek eksenli aday buluyor. Tam çözünürlükte BGR farkı yeni kenarları, değişiklikleri ve kesilen OCR kutularını bölgesel plana taşıyor. |
| `safe_frame.py` | Plan ile OCR cevabı aynı onaylı kaynak üzerinden yeniden doğrulanıyor. Taşınan OCR kutuları güncel analizde kullanılıyor ve önceki hassas değerlerin yeni maske kapsamı denetleniyor. |
| `capture_session.py`, `gui.py` | Kaydırma takibi bölgesel OCR’da açılıp kapatılabiliyor. Seçim eski işi ve önbelleği iptal ederken aynı kaynağın son onaylı görüntüsünü tutuyor. Son karede tekrar kullanılan ve OCR’a gönderilen piksel sayıları gösteriliyor. |
| `tests/test_motion.py`, `tests/test_capture_session.py`, `tests/test_gui.py` | İki eksen, yeni içerik, değişmiş piksel, kısmi görünürlük, tekrar eden metin, önbellek ve arayüz davranışı sınanıyor. |
| `stage10b_live.py`, `stage12_replay.py` | Sentetik 720p Chrome karşılaştırması ve 1080p çevrimdışı GPU karşılaştırması ekleniyor. |
| `stage12_results/`, `README.md` | Ham ölçümler, test çıktıları, tekrar üretim komutları ve isteğe bağlı arayüz seçimi belgeleniyor. |
