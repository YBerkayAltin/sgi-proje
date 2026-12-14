# SensitiveScreenGuard Aşama 14

## Kontrol paneli

Türkçe PySide6 paneli **Genel bakış**, **Koruma**, **Gelişmiş ayarlar** ve **Performans** sekmelerine ayrıldı. Genel bakış kaynak seçimini, onay durumunu, açma ve durdurma işlemlerini ve onaylı önizlemeyi gösterir. Koruma sekmesinde T.C. kimlik numarası, kart, IBAN, e-posta, telefon, parola ve API anahtarı ayrı ayrı yönetilir. Gelişmiş ayarlarda motorlar, bölgesel OCR, kaydırma ve hibrit tespit, maske güvenlik payı, MSS hedef FPS, tema ve kısayol bulunur.

Performans sekmesi farklı yakalanan kareyi ve farklı onaylı paylaşım karesini ayrı ölçer. Onaylı FPS, görüntü pikselleri son onaydan farklı olan onayları sayar. Son onay aralığı, OCR ve görsel işlem süresi, etkin motorlar, maske sayısı, kare yaşı ve hata durumu ayrı alanlarda gösterilir.

Qt QSettings tema ve pencere boyutuyla birlikte kullanıcı tercihlerini saklar. Manuel koordinatlar oturumla sınırlıdır. Uygulama Hazır durumunda açılır. Varsayılanlara dön düğmesi ilk açılış tercihlerini geri yükler.

## Koruma profilleri

| Profil | Yakalama | OCR | Kaydırma | Görsel PII | Akıllı alan |
| --- | --- | --- | --- | --- | --- |
| Performans | DXcam | PaddleOCR GPU | Açık | Kapalı | Kapalı |
| Dengeli | DXcam | PaddleOCR GPU | Açık | Kapalı | Açık, deneysel |
| Yüksek koruma | DXcam | PaddleOCR GPU | Kapalı | Açık, deneysel | Açık, deneysel |
| Özel | Kullanıcı seçimi | Kullanıcı seçimi | Kullanıcı seçimi | Kullanıcı seçimi | Kullanıcı seçimi |

Yeni kurulum Özel profili, MSS, PaddleOCR CPU, bölgesel OCR ve yedi etkin kategoriyle açılır. RapidOCR GPU, PaddleOCR otomatik ve yakalamada MSS yedek yolu kullanılabilir. Hazır profiller yedi kategoriyi yeniden etkinleştirir. Kategori ve motor tercihlerini ayrı ayrı değiştirince panel Özel profili gösterir.

## Manuel maske ve kaynak seçimi

Tam ekran, sol yarı ve fareyle çizilen bölge aynı fiziksel monitör kaynağını kullanır. Dikdörtgen seçici Qt mantıksal pikselini monitörün fiziksel çözünürlüğüne eşler. Manuel düzenleyici en boy oranına göre oluşan boş kenarları seçimden çıkarır. Birden fazla kutu eklenebilir, yeniden çizilebilir, kaldırılabilir veya birlikte temizlenebilir.

Düzenleme duraklatılmış onaylı kare üzerinde yapılır. Kutu değişikliğinde paylaşım siyaha alınır ve yeni onay istenir. Önceki otomatik tespitler, aynı kaynakta kapsamı denetlemek için bellekte tutulur. Manuel kutular otomatik kutular uygulanmış kareye eklenir. Bir manuel kutunun kaldırılması sonraki onayda yalnızca o manuel dikdörtgeni kaldırır. Kaynak, fiziksel sınırlar veya DPI değişince önceki kare ve manuel kutular temizlenir. Akıllı alan tespitleri ilgili yedi kategoriye bağlanır. Bağımsız görsel PII sınıfları görsel tespit ayarı üzerinden yönetilir.

Canlı önizleme açıksa panel yalnızca onaylı kareleri çizer. Yakalama alanıyla çakışırsa önizleme kapanır. Paylaşım penceresi çakışırsa yakalama bekler. Tek monitörde canlı önizleme veya açık paylaşım penceresiyle eşzamanlı kullanım için seçilen bölge dışında yeterli alan gerekir. Tam ekran kaynağında düzenleyici duraklatılmış onaylı kare üzerinde de kullanılabilir.

## Acil karartma ve açılış

Duraklatma yakalamayı askıya alır ve son onaylı kareyi tutar. Acil karartma hem onayı hem bekleyen OCR neslini geçersiz kılar. **Devam et** yeniden analiz başlatana kadar paylaşım siyah kalır. Uygulama kendi paylaşılabilir penceresini kontrol eder.

`Start-SensitiveScreenGuard.bat` hazır Windows ortamını ve Python pencere modunu kullanır. Başlatıcı yerel PaddleOCR dosyalarını kontrol eder. GPU modeli seçildiğinde CUDA başlatması ve CPU geri dönüşü mevcut OCR işçisine bırakılır. Kısayol kayıt kapsamı arayüzde görünür. F12 kaydı kullanılamadığında F11 seçilebilir veya tuşlar uygulama odaktayken kullanılabilir.

## Kısa doğrulama

| Senaryo | Sonuç |
| --- | --- |
| Hedefli pytest | 179 geçti. Önceden koşula bağlanan 6 fiziksel Windows ve OCR korpus testi atlandı. Tam paket finale bırakıldı. |
| Windows başlatıcı ve kısayol | BAT dosyası gerçek kontrol penceresini açtı. Fareyle bölge seçimi yaklaşık %120 ölçekli ekranda fiziksel piksele eşlendi. Ctrl+Shift+F12 Windows'a kaydedildi. WM_HOTKEY işlendi ve karartma etkinleşti. Kontrollü kapanış tamamlandı. |
| Manuel ve otomatik maskeleme | Sentetik fare sürükleme, birden fazla kutu, düzenleme, kaldırma, temizleme ve yeniden onay testleri geçti. |
| Kaynak ve acil karartma | Kaynak değişiminde önceki onay elendi. Geç OCR sonucu karartmayı kaldıramadı. Açık devam komutundan sonra yeni kaynak onaylandı. |
| Ayarlar ve görünüm | Tema, profil, kategori, kısayol ve analiz tercihleri geçici bir INI dosyası üzerinden yeniden açılışta doğrulandı. Açık ve koyu ekran görüntüleri yalnızca sentetik Qt sahnesiyle alındı. |
| DXcam, PaddleOCR GPU ve Chrome | Tek Windows monitöründe 1.280 × 720 sentetik kaynak ve tarayıcıda pencere yakalama. 10 örneğin tamamı ve 45 beklenen maske alanı doğrulandı. Geri dönüş olmadı. Son çalıştırmada ilk onay 13,80 saniye sürdü. İşçi kontrollü kapandı. |

Fiziksel çoklu monitör doğrulanamadı. Negatif başlangıç ve farklı ölçek eşlemesi sentetik koordinat testinde doğrulandı. Chrome denemesi mevcut otomatik maskeleme yolunu ve gerçek pencere yakalamayı kapsar. Manuel kutular, duraklatma ve karartma hedefli testler kapsamında sınandı.

- [Hedefli test çıktısı](stage14_results/pytest.txt)
- [Windows açılış ve kısayol çıktısı](stage14_results/windows_smoke.txt)
- [Chrome ham kaydı](stage14_results/chrome.jsonl)
- [Açık tema](stage14_results/arayuz_acik.png) · [Koyu tema](stage14_results/arayuz_koyu.png) · [Manuel ve otomatik maskeler](stage14_results/manuel_ve_otomatik_maske.png)
- [Başlatma adımları](stage14_results/baslatma.md)
- [Teknik mimari](docs/architecture.md)
