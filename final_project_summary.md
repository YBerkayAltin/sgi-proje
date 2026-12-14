# SensitiveScreenGuard akademik proje özeti

## Problem ve yöntem

Ekran paylaşımı sırasında bir bildirim veya yeni açılan pencere, ekranı sunan kullanıcının fark etmediği kişisel ve erişim bilgilerini açığa çıkarabilir. SensitiveScreenGuard Windows masaüstünü yerelde analiz eder ve dış paylaşım uygulamasının seçebileceği ayrı bir maskeli pencere üretir. OCR yerleşim kutularını ve metni çıkarır. Kurallar T.C. kimlik numarası, kart, Türkiye IBAN'ı, e-posta, telefon, parola ve API anahtarı kategorilerini değerlendirir. Türkiye IBAN biçimi ve MOD-97 sağlama doğrulaması korunur.

Sistem DXcam veya MSS ile ekranı alır. Piksel farkları ve bölgesel planlama analiz alanını sınırlar. OpenCV kaydırma adayı üretir. Önbellekten yararlanmak için renk kanallarında birebir piksel eşleşmesi aranır. PaddleOCR CPU/GPU ile çalışabilir. İsteğe bağlı bileşenler Screenpipe görsel tespiti, akıllı giriş alanı eşleştirmesi ve RapidOCR GPU'dur.

## Mimari ve katkı

Yakalama oturumu kaynak neslini, kare kimliğini ve işçi sonucunu birlikte denetler. SafeFrameManager, doğrulanmış geometrilerden otomatik ve manuel maskeleri üretir. Paylaşım penceresi salt okunur onaylı çıktıyı çizer. Belirsiz durumda son güvenli görüntü tutulur. Kaynak değişimi veya manuel maske eklendiğinde güncel onay gerekir. Acil karartma eski işin sonradan görüntü açmasını engeller.

Projenin uygulama katkısı, Türkiye'ye özgü doğrulama kurallarını piksel eşlemesine dayalı bölgesel OCR ve kaynak nesli denetimli görüntü onayıyla birleştirmesidir. Hareket tahmini aday sağlar. Bağımsız piksel, kimlik ve maske kapsamı kontrolleri görüntünün paylaşılmasını belirler. [Mimari](docs/architecture.md)

## Performans, sınırlamalar ve gelecek çalışma

Aynı 720p sentetik kaydırmada maskeli Chrome çıkışı 7,87'den 10,50 farklı kare/sn'ye yükseldi. Tarayıcı gecikme medyanı yaklaşık 228'den 221 ms'ye indi. Final Performans akışında onaylanan karelerdeki 255 beklenen kutu tam kapandı. Kaynağın ürettiği yaklaşık 30 farklı kare/sn hızı, onay ve tarayıcı hızından ayrı ölçüldü. [Teknik rapor](stage15_report.md)

Deneyler tek fiziksel monitör ve sınırlı sentetik/dış örneklem kullandı. OCR biçim ve görünürlük koşullarına bağlıdır. Tek monitörde tam masaüstü ile görünür paylaşım penceresi çakışırsa geri besleme koruması devrededir. Gelecek çalışmalar daha çeşitli veriler, daha çok fiziksel ekran topolojisi ve pencereyi kaynağa geri sokmayan çıktı yöntemlerini değerlendirebilir.

## Doğruluk özeti

14 sentetik girişten her yapılandırmada 10'u yayımlandı. Dört geçişte eski koruma alanı doğrulanamadığı için sistem son onaylı kareyi tuttu. Yayımlanan karelerde OCR ile 47 ve tam hibrit yöntemle 48 işaretli alanın tamamı kapandı. Tam hibritin kategori eşleştirmesinde kesinlik %85,71, duyarlılık %100 ve F1 %92,31 oldu. Tam hibrit yapılandırmada etiketli normal metin piksellerinin %50,63'ü koruma kutuları altında kaldı. Beş dış ekran görüntüsündeki sekiz işaretli alanın beşi OCR ile, sekizi hibrit yöntemle örtüldü. Dış örneklemde negatif alanlar tam etiketli olmadığı için yanlış pozitif oranı hesaplanmadı. [Değerlendirme verileri](stage15_results/academic_verified.json)

720p Chrome kararlılık deneyinde beş dakika boyunca 56 farklı sentetik sahne tarayıcıda maskeli olarak doğrulandı. Yeni kaynak, manuel maske ve acil karartmanın ardından yeni onaylar gözlendi. [Uzun oturum kaydı](stage15_results/stability_verified.jsonl)
