# Aşama 14 değişiklik listesi

| Dosya | Değişiklik |
| --- | --- |
| `gui.py` | Dört sekmeli PySide6 paneli, hazır profiller, kategori kontrolleri, ayar saklama, kaynak ve manuel maske işlemleri, önizleme ve performans alanları. |
| `gui_style.py` | Açık ve koyu Qt paletleri, kategori adları ve hazır profil tanımları. |
| `gui_tools.py` | Fiziksel piksel eşleme, fareyle bölge ve maske seçimi, Windows kısayol kaydı ve pencere içi geri dönüş. |
| `capture_session.py` | Duraklatma ve acil karartma, manuel kutuların kaynak bağı, ayar değişikliğinde onay geçersizleştirme ve farklı onaylı paylaşım FPS. |
| `safe_frame.py`, `masking.py` | Kategori filtresi ve manuel dikdörtgenlerin salt okunur onaydan önce otomatik maskelerin üzerine uygulanması. |
| `share_window.py` | Paylaşım ve önizleme için ortak güvenli çizim. |
| `metrics.py` | Mevcut FPS ölçerinde onay hızı için ayrı zaman aralığı. |
| `Start-SensitiveScreenGuard.bat`, `launcher.py`, `ocr.py` | Çift tıklamayla başlangıç, yerel model ve ortam kontrolü, kullanıcıya anlaşılır açılış hatası. |
| `tests/test_capture_session.py`, `tests/test_gui.py` | Geç OCR, yeni kaynak, manuel kutular, önizleme, profil, ayar ve tema regresyonları. |
| `README.md`, `docs/architecture.md` | Başlatıcıya yönlendirme ve modül/işleme haritası. |
| `stage14_report.md`, `stage14_results/` | Teknik rapor, Windows ve hedefli test kayıtları, sentetik ekran görüntüleri ve kullanım adımları. |
