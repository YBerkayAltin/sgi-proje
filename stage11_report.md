# SensitiveScreenGuard Aşama 11 raporu

## Entegrasyon

RapidOCR 3.10.0, ONNX Runtime GPU 1.26.0 ve yerel PP-OCRv5 Mobile tespit ile Latin tanıma modelleri kullanıldı. RapidOCR kontrol penceresinden deneysel seçenek olarak seçilebiliyor. Sonucu mevcut `OcrEngine` ve OCR işçisi işliyor. Model hatasında aynı kaynak için son onaylı kare tutuluyor, önbellek iptal ediliyor ve PaddleOCR CPU tam taraması gerekiyor. [Değişiklikler](stage11_changes.md) · [Model kaynakları ve SHA-256 değerleri](stage11_results/model_manifest.json)

CUDA 12 ve cuDNN 9 DLL’leri mevcut PaddleOCR GPU ortamından yalnızca okunuyor. CUDA profilinde tespit modelinin 768, tanıma modelinin 792 CUDA düğüm çalıştırması görüldü. Tanıma grafiğinde CPU’ya atanmış 6 düğüm çalıştırması da kaydedildi. İlk çıkarımın uzun kısmı CUDA düğümlerinin ilk çalışmasında görüldü. TensorRT sağlayıcı adı ONNX Runtime’da kayıtlıydı. TensorRT’nin gerekli yerel DLL’leri bu ortamda yüklenemediğinden TensorRT veya FP16 ölçümü alınmadı. [CUDA profili](stage11_results/rapid_cuda_profile.json) · [TensorRT kontrolü](stage11_results/tensorrt_probe.json)

## Dış örneklem

| Veri kümesi | Kullanılan örnekler | Değerlendirme |
| --- | ---: | --- |
| ScreenLeak | 30 sentetik ekran, CC BY 4.0 | Orijinal piksel kutuları. 22 e-posta ve desteklenen biçimde 6 sentetik erişim belirteci. Diğer etiketler kapsam dışında. |
| Turkish PII Corpus | 155 sentetik metin, Apache-2.0 | Üretim kuralları karakter aralığıyla karşılaştırıldı. 15 satırda PII etiketi yoktu. |
| TurkishOCR-Bench | 10 farklı belgenin birer sayfası, sayfa bazında CC BY | 5 akademik sayfa ve 5 tablo. Sayfa metin benzerliği ölçüldü. Kutu veya PII etiketi kullanılmadı. |

Sabit seed `1101` ile belge seçimi yapıldı. Veri dosyalarının toplamı yaklaşık 10,6 MB. WebPII ve PIIMask sonraki örnek genişletmesine bırakıldı. Rapor ve ZIP, örnek kimliklerini ve ölçümleri içeriyor. [Veri manifesti](stage11_results/dataset_manifest.json) · [ScreenLeak veri lisansı](https://github.com/screenpipe/screenleak/blob/3670788846e99a64ae93128c0fa97f180f5825f6/LICENSE-DATA) · [Turkish PII Corpus](https://huggingface.co/datasets/fevziegeyurtsevenler/turkish-pii-corpus) · [TurkishOCR-Bench](https://huggingface.co/datasets/moganai/TurkishOCR-Bench)

Türkçe PII metinlerinde TCKN, kart ve e-posta için ayrı ayrı 20/20 doğru aralık bulundu. Telefon 20/20 tespit ve 2 yanlış pozitif verdi. Yayımlanan 20 IBAN’ın tamamı MOD-97 kontrolünü geçti. Üretimdeki TR yerleşim kuralına bunlardan yalnızca biri uydu ve tam aralığıyla yakalandı. Görüntüdeki dört çok satırlı IBAN vakası ayrı ölçüldü. [IBAN biçim karşılaştırması](stage11_results/text_iban_analysis.json) · [Ham kurallar ve karşılaştırma](stage11_results/rapid_benchmark.json)

## Kısa karşılaştırma

Aynı tam kareler ve aynı maskeleme politikası kullanıldı. 720p ve 1080p’de motor başına sırasıyla sekiz ve dört tam kare tarandı. Bölgesel sürenin her çözünürlükte bir ölçümü var. Maske kapsamı, üretim politikasının oluşturduğu opak alan ile referans kutularının örtülmesinden hesaplandı. ScreenLeak’te kapsam dışı etiketler bulunduğundan gereksiz maske sayısı yalnızca sentetik proje sahnelerinde raporlandı.

| Ölçüm | PaddleOCR GPU batch 6 | RapidOCR GPU |
| --- | ---: | ---: |
| İşçi hazırlığı | 34,67 sn | 3,25 sn, CUDA önbelleği doluyken |
| Model yükleme / ilk çıkarım | 23,84 / 1,06 sn | 1,35 / 1,31 sn |
| 720p tam OCR, medyan / p95 | 134 / 210 ms | 140 / 265 ms |
| 1080p tam OCR, medyan / p95 | 177 / 229 ms | 214 / 236 ms |
| 720p / 1080p bölgesel OCR | 75 / 84 ms | 90 / 85 ms |
| Sentetik hassas alanlar, tam / kısmi / açık | 53 / 0 / 3 | 54 / 0 / 2 |
| ScreenLeak kutuları, tam / kısmi / açık | 23 / 1 / 4 | 21 / 1 / 6 |
| Sentetik yanlış pozitif tespit | 0 | 0 |
| Maskelenen bilinen normal metin pikselleri | 10.257 / 23.704 | 9.951 / 23.704 |
| 10 belgede medyan metin benzerliği | %90,4 | %87,8 |

Belge ölçümünde metin NFC’ye dönüştürüldü, HTML etiketleri ve Markdown başlık işareti kaldırıldı, boşluklar birleştirildi. OCR blokları yukarıdan aşağı ve soldan sağa sıralandı. Ölçüm `SequenceMatcher` karakter benzerliğidir. Tablo okuma sırası farkları da skoru etkiler.

CUDA önbelleği boşken ilk RapidOCR işçi hazırlığı 169,87 saniye sürdü. Bunun 166,35 saniyesi ilk çıkarımdı. Tablodaki son koşuda çekirdekler disk önbelleğinden yeniden kullanıldı. [İlk RapidOCR koşusu](stage11_results/rapid_benchmark.json)

İki motor dört hedef IBAN kutu grubunu tamamen kapattı. İlk RapidOCR koşusunda dört API anahtarı açıktı. 11 ve 23 numaralı sahnelerde Latin tanıma modeli `API_KEY` etiketindeki büyük `I` harfini küçük `l` olarak okudu. RapidOCR adaptöründe etiket düzeltildikten sonra dört hedef sahnedeki 12 hassas alanın tamamı kapandı. Son koşuda iki farklı sentetik API anahtarı açık kaldı. PaddleOCR iki küçük parola alanını ve bir API anahtarını kaçırdı. [Sentetik etiket tanısı](stage11_results/synthetic_api_diagnosis.json)

RapidOCR’un tam OCR medyanı iki çözünürlükte de daha yüksekti ve ScreenLeak’te daha az alan kapattı. DXcam + PaddleOCR GPU batch 6 geliştirme referansı olarak kaldı. Uygulamanın PaddleOCR CPU varsayılanı korundu. [Karşılaştırma özeti](stage11_results/benchmark_summary.json) · [PaddleOCR ham sonuçları](stage11_results/paddle_benchmark.json) · [Güncel RapidOCR ham sonuçları](stage11_results/rapid_final_benchmark.json)

## Test ve canlı paylaşım

Tam pytest paketi bir kez çalıştırıldı. 287 test geçti, 6 atlandı, 2 uyarı vardı. Son API etiketi düzeltmesiyle yapılan odaklı koşuda 37 test geçti. Atlanan testler ayrıca seçilen kayıtlı OCR ve yerel pencere koşularını içeriyor. [Pytest çıktısı](stage11_results/pytest.txt) · [Odaklı test](stage11_results/targeted_after_label_fix.txt)

Son DXcam + RapidOCR + Chrome koşusunda ilk onay, yazma, silme, kaydırma, pencere içeriği taşıma, yeni parola ve üç satırlı IBAN sahneleri tarayıcıda doğrulandı. İşçi kontrollü kapandı. 4,15 saniyelik hızlı kaydırma bölümünde yakalama hızı 14,59 FPS, farklı ham kare hızı 5,94 FPS, yerel onay hızı 5,54 FPS, farklı maskeli tarayıcı karesi hızı 4,82 FPS idi. İlk onay 4,20 saniyede geldi. Isınma sonrası dokuz olayın tarayıcıya ulaşma gecikmesi medyan 418 ms, p95 1060 ms idi. [Akış kaydı](stage11_results/dxcam_rapid_chrome_flow_final.jsonl) · [Paylaşım metrikleri](stage11_results/live_summary.json)

Akışta dört hedef de yerelde tam maskeli onay aldı. Tarayıcı 27 numaralı sahne için ölçülebilir IBAN örneği vermediği için sıkı akış sonucu `incomplete` kaldı. Ayrı ilk onay koşusunda 11, 15, 23 ve 27 numaralı sahnelerin tamamı Chrome’da aynı karede doğrulandı. Bu koşu 0 koduyla tamamlandı ve kontrollü kapanış kaydedildi. [Ayrı IBAN koşusu](stage11_results/dxcam_rapid_chrome_iban_final.jsonl) · [Çıkış kodları](stage11_results/exit_codes.txt)

İlk canlı denemede DXcam yerine MSS çalıştı. İkinci denemede DXcam çalıştı ancak kaydırmada son onaylı kare tutuldu ve onay zaman aşımına uğradı. Son koşu bu noktayı geçti. Süreklilik açısından bu aşamadaki kanıt kısa sentetik koşularla sınırlı. MSS + CPU’nun önceki hızlı kaydırma donması açık iş olarak duruyor. [İlk koşu](stage11_results/dxcam_rapid_chrome.jsonl) · [Zaman aşımı kaydı](stage11_results/dxcam_rapid_chrome_retry.jsonl) · [Yeniden üretim](stage11_results/reproduce.md)
