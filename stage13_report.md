# SensitiveScreenGuard Aşama 13 raporu

## Yerel görsel tespit ve onay

Screenpipe RF-DETR v11, ONNX Runtime CUDA ile mevcut PaddleOCR işçisine eklendi. Sürüm ve SHA-256 sabitlendi. Model 512 × 512 RGB girdi ve 300 kutu sorgusu üretiyor. `dets` normalleştirilmiş kutu koordinatlarını, `labels` 12 model sınıfı ve nesnesiz sınıf için skorları taşıyor. Geçerli kutular özgün ekran çözünürlüğüne geri çevriliyor. Görsel sınıflar mevcut yedi OCR kategorisinden ayrı tutuluyor. `private_id` bir TCKN doğrulaması, `secret` bir parola veya API anahtarı tanısı olarak yorumlanmıyor. V11 ağırlığı ders projesinde CC BY-NC 4.0 ve Screenpipe atfıyla kullanıldı. [Model kartı](https://huggingface.co/screenpipe/pii-image-redactor) · [Lisans](https://huggingface.co/screenpipe/pii-image-redactor/blob/main/LICENSE) · [Model manifesti](stage13_results/model_manifest.json)

Hibrit işçi aynı kaynağa ait ham BGR karede OCR ve görsel sonucu üretir. Bölgesel OCR ile birlikte görsel model tam kareyi analiz eder. `SafeFrameManager` ortak kare kimliğini, kaynak neslini ve model kutu geometrisini doğrular. Geçerli kutular OCR maskelerine eklenir. Eksik, geçersiz veya eski sonuçta son onaylı kare tutulur. Kaydırmada önceki görsel kutu, ham kaynak piksellerinin tam eşleşmesi ve güncel maske kapsamı koşullarıyla taşınabilir.

CUDA ilk yerel çıkarım denemesinde iki çıkış tensorünü gerçek bir çağrıyla döndürdü. Boş CUDA önbelleğindeki bu ilk çıkarım yaklaşık 100 saniye sürdü. Model işçi başına yüklenir. [CUDA çalıştırma kaydı](stage13_results/cuda_smoke.txt)

## Giriş alanı ve metin kuralları

Akıllı giriş alanı tespiti OpenCV kenarları ve kapalı konturlarla etiketin yanında veya altında tek bir uygun dolu kutu arar. Doluluk için kutu içindeki görüntü bileşenleri kullanılır. Birbirine yakın birden fazla aday, boş veya çerçevesiz kutular mevcut tespit yoluna bırakılır. Eşleşen giriş kutusu etiket alanından ayrı maskelenir. [OpenCV konturları](https://docs.opencv.org/4.x/d3/d05/tutorial_py_table_of_contents_contours.html)

`API ANAHTARI` kategorisinde GitHub, AWS ve OpenAI önekleri, imzalı JWT yapısı ve erişim belirteci bağlamı genişletildi. Gitleaks ve detect-secrets yerel kural biçimlerine referans oldu. JWT için Base64URL başlığında geçerli JSON ve imza algoritması aranır. TCKN, kart ve Türkiye IBAN’ının mevcut doğrulama kuralları çalışmaya devam eder. [Gitleaks kuralları](https://github.com/gitleaks/gitleaks/blob/master/config/gitleaks.toml) · [detect-secrets](https://github.com/Yelp/detect-secrets)

## Varsayılanlar

**Görsel hassas veri tespiti** ve **Akıllı giriş alanı tespiti** kontrol penceresinde deneysel ve varsayılan olarak kapalıdır. Modelin tamamlanması etkin hibrit modda kare onayının parçasıdır. OpenCV çözümü yeterli olduğu için UIED ve OmniParser bu aşamada kullanılmadı. Presidio, aynı görev için ek çalışma zamanı bağımlılığı getirdiğinden eklenmedi. [Değişiklik listesi](stage13_changes.md) · [Yeniden üretim](stage13_results/reproduce.md)

## İlk ölçüm ve canlı paylaşım

İlk çevrimdışı ölçüm dört sentetik sahne ve Aşama 11 havuzundan altı ScreenLeak örneğini içerdi. Aşağıdaki süreler ısınma sonrası ekran yakalama dışındaki analiz ve onay süresidir. Kutu dışı siyah piksel sayısı güvenlik payı ve birleştirilmiş dikdörtgenleri de içerir. Dış görüntülerin etiket kapsamı sınırlı olduğu için orada kesin gereksiz maske sayısı verilmedi. [İlk ham ölçüm](stage13_results/replay.json) · [Metrik özeti](stage13_results/summary.json)

| Ölçüm | OCR | OCR + görsel | OCR + görsel + giriş alanı |
| --- | ---: | ---: | ---: |
| Tam / kısmi / açık hassas kutu | 20 / 0 / 3 | 20 / 0 / 3 | 20 / 0 / 3 |
| Sentetik referans dışı maskelenen piksel | 142.211 | 146.794 | 146.794 |
| Görsel çıkarım, medyan | — | 22,0 ms | 19,0 ms |
| Toplam işleme, medyan | 225,4 ms | 242,6 ms | 235,6 ms |

Bu örneklemde Screenpipe, OCR’ın zaten kapattığı bazı e-posta ve gizli alanlara ek kutular üretti. Ölçülen TCKN ve iki IBAN’da görsel model kutusu örtüşmedi. Bu alanları OCR doğrulaması kapattı. [Kategoriye göre ham ölçüm](stage13_results/replay.json)

Windows masaüstünde DXcam, PaddleOCR GPU, görsel model, akıllı giriş alanı ve kaydırma birlikte etkinleştirildi. 720p Chrome koşusunda 30 hareketli onay ve **5,39 farklı maskeli kare/sn** ölçüldü. Görsel çıkarım medyanı 23,4 ms, p95 28,1 ms idi. Gözlenen sentetik alanlarda açıklık kaydedilmedi ve işçi kontrollü kapandı. Bu canlı koşu, aşağıdaki form geometrisi düzeltmesinden önceki aynı hibrit onay yolunu ölçtü. [Chrome ham kaydı](stage13_results/chrome_hybrid_motion.jsonl) · [Kapanış ve çıkış kodları](stage13_results/exit_codes.txt)

## Hedefli düzeltmeler ve tekrar

İlk form koşusunda PaddleOCR etiket kutusu giriş çerçevesine birkaç piksel taşıyordu. Ayrıca Canny çerçeve köşelerinde açıklık bıraktı. Sınırlı OCR kutu payı ve 3 × 3 morfolojik kapama eklendi. Açık ve koyu temadaki iki sentetik dolu parola alanı son tekrarda tamamen kapandı. Bunların alan tespiti yaklaşık 4,8–4,9 ms sürdü. Maskeleme dolu kutu sınırına kadar uzandığı için yalnızca parola noktalarının piksel alanından daha geniştir. [İlk form tanısı](stage13_results/form_diagnosis.json) · [Son hedefli tekrar](stage13_results/focused_final.json)

Aşama 11’de eksik veya kısmi maskesi olan beş ScreenLeak sahnesi yeniden seçildi. İki form da eklenince 10 referans alanı oluştu. Aynı işçi yanıtlarıyla OCR 5, hibrit 8 ve hibrit ile giriş alanı 10 kutuyu tamamen kapattı. Görsel modelin eklediği üç tam maske iki sentetik API anahtarı ve bir sentetik e-posta alanındaydı. Bu seçilmiş tekrar doğruluk içindir. Gecikme ölçümleri ilk bağımsız koşulara aittir. [Hedefli ham kayıt](stage13_results/focused_final.json) · [Metrik özeti](stage13_results/summary.json)

Aşama 11’de sorunlu iki RapidOCR sahnesi yeniden çalıştırıldı. Birinde değerle birlikte `APl token:` okundu ve güncellenen kuralla maske oluştu. Diğerinde değer doğru okunmuştu ve tek başına duran `API KEY:` etiketi `APL KEY:` olarak gelmişti. Bu açık, sağlayıcı anahtarı biçiminden kaynaklanmıyordu. Açık atama işaretine bağlı etiket varyantı eklendi. Kayıtlı OCR blokları kendi kaynak koordinatlarında tekrar kural ve maske denetiminden geçirildi. İkinci sahnedeki değer de kapandı. [Sentetik OCR tanısı](stage13_results/rapid_api_diagnosis.json) · [Kayıtlı blok tekrarı](stage13_results/summary.json)

## Testler

Tam pytest paketi bir kez çalıştırıldı. 320 test geçti, 6 atlandı ve bir zamanlama testi başarısız oldu. Nedeni, akıllı giriş tespiti kapalıyken de sayaç başlangıcının okunmasıydı. Sayaç yalnızca özellik etkin olduğunda çalışacak şekilde düzeltildi. Bu regresyonu da içeren son hedefli koşuda 225 test geçti ve 2 test atlandı. [Tam paket](stage13_results/pytest.txt) · [Son hedefli test](stage13_results/targeted_verified.txt)
