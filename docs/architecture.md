# SensitiveScreenGuard mimarisi

`main.py --gui` ve Windows başlatıcısı PySide6 kontrol panelini açar. Panel kaynak ve ayarları `CaptureSession` üzerinden değiştirir. Yakalama iş parçacığı ham kareleri bellek içinde tutar, OCR işini ayrı süreçte çalıştırır ve arayüze yalnızca onaylı çıktı verir.

```mermaid
flowchart TD
    CLI["main.py · launcher.py"] --> UI["gui.ControlWindow"]
    Prefs["QSettings · kullanıcı tercihleri"] <--> UI
    Tools["gui_tools · bölge seçici ve acil kısayol"] --> UI
    UI --> Session["capture_session.CaptureSession"]
    Session --> Capture["capture.py · DXcam veya MSS"]
    Capture --> Plan["SafeFrameManager.plan"]
    Plan <--> Regional["regional.py · bölgesel planlama, kaydırma ve piksel doğrulaması"]
    Plan --> OCR["ocr_worker.OcrWorker"]
    Session -->|"İsteğe bağlı GPU hazırlığı · sentetik girdi"| OCR
    OCR --> Engines["ocr.py · PaddleOCR CPU veya GPU · RapidOCR GPU"]
    OCR --> Visual["visual_pii.py · isteğe bağlı görsel PII"]
    Engines --> Approve["SafeFrameManager.complete"]
    Visual --> Approve
    Approve <--> Detect["sensitive.py · sensitive_rules.py"]
    Approve <--> Fields["smart_fields.py · isteğe bağlı"]
    Session --> Manual["Kaynağa bağlı manuel kutular"]
    Manual --> Mask["Otomatik ve manuel maske uygulaması"]
    Approve -->|"Doğrulanmış OCR işi ve hassas kapsam"| Mask
    Mask --- Rules["masking.py · kategori ve maske politikası"]
    Mask --> Seal["Salt okunur SafeOutput"]
    Seal --> Gate["CaptureSession._publish · geçerli nesil"]
    Gate --> Window["share_window.ShareWindow"]
    Gate --> Preview["gui_tools.MaskPreview"]
```

- Tam veya bölgesel OCR planı değişim ve kaydırma kontrolünden geçer. Kaydırmada kullanılan önceki kutular yeni konumda piksel ve kapsam kontrollerinden geçer. Güvenli kapsam kurulamadığında son geçerli onay tutulur veya siyah gösterilir.
- Onay eşleşmesi kare kimliğini, kaynak geometrisini ve geçerli yakalama neslini kullanır. OCR, kurallar ve isteğe bağlı görsel veya alan tespiti otomatik kutuları üretir. Manuel dikdörtgenler otomatik maskelemenin üzerine aynı karede uygulanır. Çıktı yayımlanmadan önce salt okunur yapılır.
- Kaynak değişikliği önceki çıktı, önbellek ve manuel kutuları geçersiz kılar. Manuel maske değişikliği veya daha kapsamlı maske ayarı yeni onay gerektirir. Duraklatma son onaylı kareyi tutar. Acil karartma eski işi ve onayı geçersiz kılar, uygulamanın görüntülerini siyaha alır ve açık devam komutunu bekler.
- İki görüntü yüzeyi de en boy oranını koruyarak yalnızca `SafeOutput` çizer. Fiziksel pencere çakışması yakalama döngüsünü önler. Tam ekran yakalamada kontrol paneli kaynak ekranın üzerindeyse canlı önizleme kapanır. Duraklatılmış kare, manuel düzenleyicide kullanılabilir.
- DXcam, açılan çıkışın fiziksel kimliği ve sınırları doğrulandığı sürece kaynak bilgisini yeniden kullanır. Kimlik eşleşmezse monitör listesi yeniden alınır. OCR işçisi tek bekleyen işi işler. Takip eden yakalamalarda son gelen kare eskisinin yerini alır.
- Önceki onaylı kaydırma, iki ayrı BGR metin parçasıyla doğrulanır. Kaydırma kararı hâlâ ilgili tüm hassas kutuların ve taranmayan piksellerin eşleşmesini gerektirir. Bölgesel iş reddedildiğinde ilk tam tarama beklemeden başlatılabilir. Tam tarama sonrası eski alan belirsizse, birebir hizalama ve güncel maske kapsamı birlikte aranır.
- Model arka planda hazırlanırken yakalama kapalıdır. Görsel model seçeneği iş bazında aktarılır. Etkin OCR motoru değişmedikçe süreç ve hazır oturum yeniden kullanılır. Paylaşım penceresi son onayı hafif bir Qt zamanlayıcısından alır, performans paneli daha seyrek güncellenir.
