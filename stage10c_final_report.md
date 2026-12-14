# SensitiveScreenGuard Aşama 10C Final raporu

## Güncel mimari

DXcam ana geliştirme hedefidir. MSS yedek ve varsayılan yakalama motorudur. PaddleOCR CPU ile başlayabilir. GPU seçiminde mevcut batch 6 yapılandırması kullanılır, hata durumunda CPU’ya dönülür. Kullanıcı iki motoru ayrı ayrı seçebilir. Değişiklikler yerel yakalama, OCR, tespit ve PySide6 paylaşım hattı içinde yapıldı. [Aşama 10B raporu](stage10b_report.md) · [Önceki Aşama 10C raporu](stage10c_report.md) · [Dosya bazında değişiklikler](stage10c_final_changes.md)

Yakalama iş parçacığı tek aktif OCR isteği ve en güncel bekleyen kareyi tutar. OCR, yakalanan BGR’nin sahipli bir kopyasıyla ve kare kimliğiyle çalışır. `SafeFrameManager` kaynağı, kareyi, tarama kapsamını ve maske geometrisini denetler. Arayüze salt okunur onaylı çıktı verilir. Onay gelmezse aynı kaynağın son yayını gösterilir. Yeni kaynak ilk onaya kadar siyah başlar.

## IBAN açıklıklarının yeniden üretimi ve düzeltmesi

### DXcam ve GPU ile tam tarama

Chrome temel koşusunda 11 ve 23 numaralı hızlı kaydırma sahnelerindeki açıklık tekrarlandı. 15 ve 27 bu koşuda maskelendi. Açıklık görülen karelerde iş kimliği ve kaynak nesli tutarlıydı. Yakalama, OCR’a gönderme ve OCR dönüşündeki BGR HMAC değerleri her ilgili işte aynıydı. 11 numaralı kare, tarayıcıda da eksik maskeyle görüldü. 23 numaralı kare için temel koşuda yerel açıklık kaydedildi ve aynı tarayıcı örneği alınamadı. [Temel koşu ham kaydı](stage10c_final_results/baseline_dxcam_gpu_chrome.jsonl) · [Kare eşleştirmesi](stage10c_final_results/live_target_analysis.json)

İki IBAN satırı dört sahnede de OCR tarafından okundu. Her satırın metin HMAC’i başarılı ve başarısız sahnelerde eşitti. Başarısız sahnelerde `49, 286, 265, 26` kutusunun sağına, 211 px uzağa `525, 181, 238, 245` boyutlarında ilgisiz bir OCR kutusu girdi. Satır birleştirme sınırı daha yüksek kutuya göre 490 px olduğundan ilgisiz metin iki IBAN satırı arasına girebiliyordu. Tespit yalnızca ilk satırı `invalid` olarak döndürüyordu, dolayısıyla maskeleme adımının kullanacağı doğrulanmış IBAN yoktu. Aynı kutu geometrisi ve nötr sentetik metinle sorun çevrimdışı yeniden üretildi. [OCR birleştirme yeniden oynatması](stage10c_final_results/ocr_grouping_replay.json)

Yatay satır birleştirme sınırı kısa kutuya göre hesaplanıyor. Bu vakada sınır 52 px oldu ve iki IBAN satırı doğrulanmış bir bulguya dönüştü. Chrome ve Edge’in son koşularında özgün 125 ms kaydırma düzeni korundu. İki tarayıcıda da **11, 15, 23 ve 27** yerel tam taramada onaylandı ve tarayıcıdaki eşzamanlı IBAN örneğiyle doğrulandı. Son koşularda altın veri alanı açıklığı kaydedilmedi. [Chrome](stage10c_final_results/dxcam_gpu_chrome_final.jsonl) · [Edge](stage10c_final_results/dxcam_gpu_edge_final.jsonl)

### MSS ve CPU ile bölgesel tarama

Eski arşivde 4 numaralı kaydırma sahnesi bölgesel onayla IBAN’ı açık bırakmıştı. Aşama 10C’nin mevcut koruması, temel çevrimdışı tekrarda bölgesel sonucu reddetti ve önceki kareyi tuttu. Aynı girdi tam taramada maskelendi. İlk bölgesel CPU ve GPU sonuçlarında yedi OCR bloğunun metin ve koordinatları eşleşti. Bu davranış, yedi kategorilik zamansal denetimle birlikte korundu. [Temel karşılaştırma](stage10c_final_results/baseline_ocr_compare.json) · [Son karşılaştırma](stage10c_final_results/ocr_compare.json)

İlk canlı tekrarlar Chrome ve Edge’de 4 numaralı sahnenin tam taramaya dönüp örtüldüğünü gösterdi. Daha sonraki çok alanlı sahnelerde ayrı OCR kutusunda kalan `API_KEY` etiketi eski bir hassas alanın üzerine gelince gereksiz duraklama oluştu. Güncel tespit bu kutuyu bağımsız bir etiket olarak tanır ve etiketin bağlı olduğu değeri maskelerse, yalnızca etiket kutusu eski alanın açık kalan bölümünden çıkarılıyor. Önceki değerin pikselleri aynıysa önceki maske korunuyor. Son regresyon, e-posta taşındığında eski konumuna gelen `API_KEY` etiketini de kapsıyor. [İlk Chrome koşusu](stage10c_final_results/mss_cpu_chrome.jsonl) · [İlk Edge koşusu](stage10c_final_results/mss_cpu_edge.jsonl) · [OCR etiket tanısı](stage10c_final_results/temporal_false_holds.txt)

Hızlı seride 10’dan 33’e geçişin CPU ile çevrimdışı tekrarı, son karede IBAN’ı yeni konumunda buldu. Eski IBAN kutusundaki pikseller zamansal denetimin güvenli kaldırma koşullarını sağlamadı. Bu nedenle 33 onaylanmadı. Aynı tekrarda daha önce duraklamaya yol açan e-posta ve API anahtarı geçişleri ayrı ayrı denetimden geçti. [Son kaydırmanın çevrimdışı tekrarı](stage10c_final_results/mss_burst_final_replay.txt)

## Yedi kategoride zamansal tutarlılık

- **Aynı konumda kalan değer.** Önceki maskenin kaynak kutuları ile yeni karenin aynı kutularındaki BGR pikselleri tamamen eşleşirse maske aynı konumda korunuyor. Bu işlem geçici OCR kaçırmasında hem tam hem bölgesel yolu kapsıyor.
- **Silinme veya alanın yer değiştirmesi.** Güncel tespitler ve güncel maskeler esas alınıyor. Eski konumda görünür kalan kısım tek renkli bir yüzey veya doğrulanabilir düz panel sınırı ise serbest bırakılabiliyor. Alanın tamamı değiştiğinde yeni tam OCR ve eski/yeni yazı izinin ayrılabilmesi birlikte değerlendiriliyor. Hareket için eski maske yeni koordinata kopyalanmıyor.
- **Kısmi görünürlük.** Eski yazının görünür kalan izi, çözülemeyen renk değişimi veya başka bir belirsizlik yeni onayı durduruyor. Son onay tutuluyor ve sonraki iş tam taramaya yönlendiriliyor.
- **Kaynak değişimi.** Monitör, bölge veya geometri değiştiğinde önceki onay, bekleyen iş ve önbellek iptal ediliyor. Manuel motor değişimi aynı kaynağın gerçekten yayımlanmış son onayını tutuyor ve yeni OCR önbelleğinin tam taramayla oluşmasını gerektiriyor.

Ara uygulamada yeniden çizilen panel kenarları ve güncel maskeyle kısmen örtülen ekran kenarı yanlışlıkla eski değer gibi yorumlanabiliyordu. Canlı koşuda temiz sahne bekledi ve kayıtlı korpus iki ek geçişi açığa çıkardı. Düz paneli ve maskeden arta kalan görünür kısmı ayrı sınayan koşullar eklendi. OCR’ın `Ürün kodu` etiketini `Ürūn kodu` olarak okuması da önceki karede gereksiz telefon maskesine neden oluyordu. Ölçülen yazım var olan ürün kodu istisnasına alındı. [Korpus kenar tanısı](stage10c_final_results/temporal_tab_diagnosis.txt) · [Kenar doğrulaması](stage10c_final_results/temporal_tab_verify.txt)

## Yaşam döngüsü ve kaynak riskleri

| Alan | İnceleme sonucu |
| --- | --- |
| Eski OCR yanıtı ve motor değişimi | Nesil denetimi OCR sonrası ve yayım anında çalışır. Aradaki yarışta eski işin ürettiği ama yayımlanmayan onay, yeni motora taşınmaz. Bu aralık ayrı regresyonda sınandı. |
| GPU hazırlığı, çökmesi ve zaman aşımı | Mevcut tek işçi ve zaman aşımı yolu kullanıldı. Hata sonrası CPU geçişinde OCR önbelleği iptal edilir. Kaynak GPU hazırlığından önce çözülür. Hazırlık sırasında yeni kaynak ilk onayı bekler. |
| DXcam erişim kaybı ve tampon | DXGI erişim kaybında eski çekim kapatılır, MSS ile sonraki uygun kare tam taranır. Tek çekim `copy=True` kullanır. OCR işine ve önceki onayın BGR kaydına ayrı kopyalar alınır. |
| Çoklu monitör ve DPI | Fiziksel çıkış kimliği, monitör sınırı ve yakalama bölgesinin doğrulanması korunuyor. Negatif koordinat ve eşleşen DXGI çıkışı birim testte kapsandı. Canlı test tek monitör ile sınırlıydı. |
| Bölgesel kapsam | Değişen piksel tüm alanı kapsamalı. Kutular ROI sınırında kesilirse sonuç reddedilir. Önceden tanınmış IBAN bölgesel taramada yeniden doğrulanmazsa tam tarama gerekir. |

## Test sonuçları

| Kontrol | Sonuç |
| --- | --- |
| Güncel tam pytest paketi | 279 başarılı, 6 atlandı, 2 uyarı. İsteğe bağlı kayıtlı korpus ve yerel GPU pencere testleri ayrı seçiliyor. [Pytest çıktısı](stage10c_final_results/pytest_final.txt) |
| Güncel CPU ve GPU OCR korpusu | Üretim OCR işçisiyle iki seçim de geçti. 7 test bu seçimde kapsam dışıydı. [Korpus çıktısı](stage10c_final_results/ocr_corpus_final.txt) |
| Önceki doğrulama paketi ve OCR karşılaştırması | Son etiket düzeltmesinden önce kayıtlı korpus açıkken 280 başarılı, 4 atlandı, 2 uyarı. CPU/GPU çevrimdışı IBAN karşılaştırması iki motorda da bölgesel onayın reddini ve sonraki tam tarama onayını gösterdi. [Korpuslu tam paket](stage10c_final_results/pytest_full_with_corpus.txt) · [OCR karşılaştırması](stage10c_final_results/ocr_compare.json) |
| DXcam + GPU ile Chrome ve Edge paylaşımı | İki koşu da 0 koduyla tamamlandı. Dört hedef sahne her iki tarayıcıda doğrulandı. Bu koşular sonraki bağımsız etiket düzeltmesinden önce alındı. [Hedef sahne verileri](stage10c_final_results/live_target_analysis.json) |
| MSS + CPU ile Chrome ve Edge paylaşımı | Son kaynak sürümünde iki tarayıcı da hedef 4’te bölgesel onayı reddetti, önceki kareyi tuttu ve tam taramadan sonra iki IBAN satırını tamamen kapalı gösterdi. Sonraki hızlı kaydırmada iki koşu da 33 için onay beklerken zaman aşımına uğradı ve 1 koduyla kapandı. [Chrome](stage10c_final_results/mss_cpu_chrome_verified.jsonl) · [Edge](stage10c_final_results/mss_cpu_edge_verified.jsonl) · [Çıkış kodları](stage10c_final_results/live_exit_codes.txt) |
| Yaşam döngüsü | Edge pilot koşusu yaklaşık 120 saniyelik sabit görüntü bölümünü tamamladı. Ardından GPU işçisi hata enjeksiyonuyla kapatıldı, CPU’da yayın devam etti ve oturum kontrollü kapandı. Ayrı pencere testi 1 başarılı, 3 seçim dışı sonuç verdi. [Edge pilotu](stage10c_final_results/dxcam_gpu_edge.jsonl) · [GPU kapanış testi](stage10c_final_results/live_gpu_close_final.txt) |

İlk canlı komutun izin denetiminden sonra Windows giriş masaüstü `Default` olarak doğrulandı ve yetkilendirilmiş canlı koşular tamamlandı. Testler sentetik içerik kullandı. Atlanan fiziksel senaryolar ve ara koşuların kapsamı ayrıca kayıtlıdır. [Masaüstü doğrulaması](stage10c_final_results/desktop.json) · [Doğrulama kapsamı](stage10c_final_results/verification_scope.md)

## Performans ve kalan kapsam

Aşağıdaki değerler, tanılama açıkken çalıştırılan **1280 × 720** hızlı kaydırma koşularından alınmıştır. Yakalama FPS, farklı ham kare FPS, yerel farklı maskeli onay ve tarayıcıdaki farklı maskeli işaretçi ayrı sayılmıştır. Aynı görüntünün tekrar sunulması yeni kare sayılmadı.

| DXcam + GPU | Yakalama FPS | Farklı ham FPS | Farklı yerel maskeli FPS | Farklı tarayıcı maskeli FPS | Tam OCR medyanı | Tarayıcı gecikmesi medyan / p95 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome final | 16,53 | 5,84 | 5,60 | 4,90 | 78 ms | 447 / 1011 ms |
| Edge final | 17,49 | 6,00 | 5,51 | 5,27 | 86 ms | 435 / 1075 ms |

Hızlı kaydırma bölümünde farklı tarayıcı örnekleri arasındaki en uzun ölçülen aralık Chrome’da 392 ms ve Edge’de 275 ms oldu. Gecikme sütunu kaydırma dahil on sabit senaryo olayından tarayıcı örneğine kadar geçen süreyi, OCR sütunu ise ısınma sonrasındaki tam taramaları kapsıyor. Aşama 10B ile aynı 720p senaryosunda Chrome temel koşusunda iki hassas değer yerel onaydan açık geçti. Son DXcam koşularında bu sayı her iki tarayıcı için sıfırdı. Test düzeneği bilinen hassas kutuları sorguladığı için canlı gereksiz maske sayısı ölçülmedi. 1080p canlı ölçüm ve ayrı bir performans optimizasyon koşusu alınmadı. [Ham metrik özeti](stage10c_final_results/live_summary.json)

Yeni veya taşınmış bir değeri OCR ilk konumunda hiç tanıyamazsa, önceki kutu belleği yeni konumun güvenli olduğunu kanıtlayamaz. Belirsiz ve karmaşık arka planlar son güvenli karenin daha uzun tutulmasına yol açabilir. Ara sentetik seri bu davranışın örneklerini içeriyor. Hareket ve giriş alanı tespiti sonraki değerlendirme kapsamındadır. MSS + CPU varsayılanı korunmuştur. [Ara çevrimdışı seri](stage10c_final_results/offline_scene_sequence.jsonl) · [Sonraki aşama entegrasyon planı](next_stage_integration_plan.md)
