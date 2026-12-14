# SensitiveScreenGuard Aşama 10A performans raporu

## Donanım ve deney sınırı

Windows 11 26H2, AMD Ryzen 7 260, Radeon 780M ve NVIDIA RTX 5060 Laptop GPU ile ölçüm yapıldı. Birincil ekran Radeon üzerinden 2112×1320 ve 165 Hz çalıştı. Ekranın WMI kaynak modu listesinde 1920×1200 vardı. 1440p ve 4K için mevcut ekranda yeterli fiziksel yakalama alanı bulunmadı. 720p ve 1080p deneyleri aynı ekranın sol üstünden eş boyda piksel bölgelerini kullandı. Ekran ayarları değiştirilmedi.

NVIDIA 621.24 sürücüsü WDDM altında CUDA 13.5 desteği bildirdi. RTX 5060, 8151 MiB VRAM ve compute capability 12.0 bildirdi. Resmi Windows PaddlePaddle 3.3.1 paketi, CUDA 12.9 ve cuDNN 9.9 ile sürücüye bağlandı. PaddlePaddle doğrulama programı bir GPU üzerinde başarıyla yürüdü. Yalnızca ilk kurulumda çalışma zamanı DLL'leri eksikken `cublas64_12.dll` / Windows 126 hatası görüldü. Wheel metadata'sındaki NVIDIA bağımlılıkları deney ortamına kurulunca test geçti. [Ortam ve kurulum](performance_environment.md) · [Donanım dökümü](performance_results/environment.json) · [GPU doğrulama kaydı](performance_results/gpu_validation.json)

## MSS ve DXcam

MSS 10.2.0 ve DXcam 0.3.0 için her koşulda 4 saniyelik iki tekrar alındı. Yöntem sırası ikinci tekrarda ters çevrildi. Sabit sahnede tek görüntü sabitlendi. Hareketli sahnede Qt yaklaşık 5 ms aralıkla çizim istedi ve her boyama benzersiz sentetik bir kare kimliği üretti. Pencerenin yakalama alanını örttüğü Win32 ile kontrol edildi. Her kabul edilen karede sentetik renk imzası ve çizim kimliği doğrulandı. DXGI ile MSS arasındaki renk farkı nedeniyle işaretçi aynı karedeki siyah ve beyaz kalibrasyon hücrelerinden okundu. Hiçbir ekran görüntüsü kaydedilmedi.

**Alınan FPS** tüketiciye ulaşan BGR tamponlarını, **farklı FPS** ilk tampon sonrasındaki birebir piksel değişikliklerini sayar. DXcam video modu tekrarları da verir. DXGI `LastPresentTime` ve tüm piksel tamponunun eşitliği ayrı ayrı ölçüldü. **Teslim açığı** iki tekrarda toplam hedef tampon sayısıyla teslim edilen tampon sayısının farkıdır. JSON'daki görülmeyen boyama kimlikleri, örnekleme hızı ve DWM birleştirmesi nedeniyle yakalanmamış Qt çizimlerini de içerir. Fiziksel ekranda sunulmuş kare kaybını tek başına göstermez. [DXcam zaman damgası ve video modu](https://pypi.org/project/dxcam/0.3.0/) · [Kare bazında sonuç](performance_results/capture.jsonl)

| Bölge | Hedef | Sahne | MSS alınan / farklı FPS | DXcam alınan / farklı FPS | Piksel tekrarı MSS / DXcam | DXGI zaman tekrarı | Teslim açığı MSS / DXcam |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 720p | 30 | Sabit | 29,0 / 0 | 29,8 / 0 | 230 / 236 | 236 | 8 / 2 |
| 720p | 30 | Hareketli | 21,9 / 21,6 | 29,8 / 29,0 | 0 / 4 | 4 | 65 / 2 |
| 720p | 60 | Sabit | 56,6 / 0 | 59,8 / 0 | 451 / 476 | 476 | 27 / 2 |
| 720p | 60 | Hareketli | 25,1 / 24,9 | 59,8 / 54,5 | 0 / 40 | 15 | 279 / 2 |
| 720p | 120 | Sabit | 71,9 / 0 | 119,8 / 0 | 573 / 956 | 956 | 385 / 2 |
| 720p | 120 | Hareketli | 24,4 / 24,1 | 89,4 / 63,1 | 0 / 208 | 163 | 765 / 245 |
| 1080p | 30 | Sabit | 30,0 / 0 | 29,8 / 0 | 238 / 236 | 236 | 0 / 2 |
| 1080p | 30 | Hareketli | 16,8 / 16,5 | 29,8 / 29,0 | 0 / 4 | 4 | 106 / 2 |
| 1080p | 60 | Sabit | 40,8 / 0 | 59,8 / 0 | 324 / 476 | 476 | 154 / 2 |
| 1080p | 60 | Hareketli | 16,4 / 16,1 | 56,6 / 48,4 | 0 / 64 | 41 | 349 / 27 |
| 1080p | 120 | Sabit | 40,9 / 0 | 119,8 / 0 | 325 / 956 | 956 | 633 / 2 |
| 1080p | 120 | Hareketli | 16,5 / 16,3 | 59,8 / 51,8 | 0 / 62 | 39 | 828 / 482 |

MSS süreleri GDI yakalama ve BGR dönüşümünü kapsar. DXcam tüketici süresi `get_latest_frame` bekleyişini ve tamponun tüketiciye ait kopyasının alınmasını kapsar. DXGI yakalama süresi başarılı üretici `_grab_into` çağrısını ölçer. Bu ölçüm sınırları örtüşebilir. Ortanca ve p95 değerleri iki tekrarın kare örneklerinden hesaplandı. Tüm süreler ms.

| Bölge / hedef | Sahne | MSS ort. / med. / p95 | DXcam tüketici ort. / med. / p95 | DXGI yakalama med. / p95 |
| --- | --- | ---: | ---: | ---: |
| 720p / 30 | Sabit | 14,1 / 14,0 / 17,5 | 31,4 / 31,4 / 32,3 | 7,4 / 11,3 |
| 720p / 30 | Hareketli | 37,9 / 38,2 / 45,6 | 25,0 / 24,9 / 34,5 | 6,4 / 13,1 |
| 720p / 60 | Sabit | 14,8 / 15,1 / 18,4 | 14,6 / 14,7 / 15,5 | 3,2 / 3,2 |
| 720p / 60 | Hareketli | 32,6 / 32,3 / 41,2 | 9,1 / 8,8 / 17,1 | 6,5 / 12,2 |
| 720p / 120 | Sabit | 11,8 / 10,7 / 16,1 | 6,6 / 6,6 / 7,3 | 2,9 / 2,9 |
| 720p / 120 | Hareketli | 33,6 / 33,5 / 41,1 | 2,9 / 2,3 / 6,7 | 8,8 / 14,3 |
| 1080p / 30 | Sabit | 20,4 / 20,1 / 24,8 | 29,7 / 29,7 / 30,8 | 4,4 / 4,9 |
| 1080p / 30 | Hareketli | 48,4 / 48,6 / 55,8 | 23,1 / 23,3 / 31,7 | 7,6 / 12,9 |
| 1080p / 60 | Sabit | 20,1 / 20,1 / 22,7 | 13,0 / 13,1 / 14,2 | 3,5 / 3,8 |
| 1080p / 60 | Hareketli | 49,1 / 49,3 / 57,2 | 6,7 / 5,3 / 14,9 | 11,2 / 20,1 |
| 1080p / 120 | Sabit | 20,1 / 19,9 / 22,6 | 4,7 / 4,7 / 5,6 | 3,2 / 3,4 |
| 1080p / 120 | Hareketli | 48,5 / 48,5 / 55,9 | 5,4 / 4,8 / 10,2 | 12,6 / 21,3 |

1080p hareketli sahnede 60 hedefine ayarlanan DXcam, MSS'ye göre yaklaşık **3,0 kat** farklı kare sağladı. 120 hedefi 51,8 farklı FPS'ye çıktı. Qt boyamasından farklı karenin okunmasına kadar p95, 1080p/60 için MSS'de 48,5 ms ve DXcam'de 57,2 ms idi. DXcam bu yükte daha fazla farklı kareyi taşırken kuyruk gecikmesinin üst ucunu da artırdı. 1080p/60 hareketli koşulda DXcam süreç CPU ortalaması %228,4 ve RSS zirvesi 382 MiB idi. MSS için %158,3 ve 336 MiB ölçüldü. CPU ölçeğinde bir tam çekirdek %100. Aynı süreç sentetik Qt çizimini ve ölçümü de içerir.

Windows PDH ile Radeon adaptörünün en yoğun motorunun ortalaması, 1080p/60 hareketli koşulda MSS için %67,6 ve DXcam için %72,5 oldu. Deney sürecinin kendi en yoğun motorunun karşılığı %2,2 ve %10,5 idi. Adaptörün paylaşımlı bellek zirvesi 1850 ve 1832 MiB olarak ölçüldü. Bu sayaçlar sistemdeki diğer GPU süreçlerinin belleğini de içerir. Ayrılmış GPU belleği ve NVIDIA NVML örnekleri her koşul için sonuçlarda bulunur. [Yakalama özet verileri](performance_results/summary.json)

## CPU ve GPU OCR

CPU referansı PaddlePaddle 3.3.1 CPU, 2 iş parçacığı ve MKL-DNN kapalı olarak çalıştı. GPU referansı PaddlePaddle 3.3.1 GPU, `gpu:0` ve `paddle_static` ile aynı `PP-OCRv5_mobile_det` ve `latin_PP-OCRv5_mobile_rec` ağırlıklarını kullandı. İki yöntemde tanıma batch'i 6, OpenCV ön işleme özgün BGR ve OCR ölçeği 1. Çeviri, farklı model ağırlığı, TensorRT veya düşük hassasiyetli sayısal biçim kullanılmadı.

Tam ekran girdisi 1080p bir kanvasa yerleştirilmiş mevcut Aşama 8 sahnesiydi. Küçük bölge 480×48 piksel, çoklu bölge üç kesitti. Uzun metin, küçük yazı, düşük kontrast, çok satırlı IBAN ve etiketli anahtar girdileri mevcut Aşama 7 veya 8 değerlendirme sahneleriydi. Her girdi bir ısınma ve ardından beş ölçümden geçti. Tespit ve tanıma süreleri ilgili PaddleX adımının önişleme, çıkarım ve adım içi son işlemini kapsar. GPU'da adımlar ve tahmin `synchronize()` ile çevrelendi. Toplam OCR proje `OcrEngine.scan` süresidir ve koordinat eşleme ile noktalı parola kontrolünü kapsar. Model kurma, canlı ekran IPC'si ve paylaşım penceresi çizimi bu toplamın dışındadır.

| Girdi | CPU 2 toplam med. / p95 ms | GPU toplam med. / p95 ms | Hızlanma med. / p95 |
| --- | ---: | ---: | ---: |
| 1080p tam ekran | 7728,9 / 10245,2 | 181,4 / 218,5 | 42,6× / 46,9× |
| Tek küçük bölge | 208,5 / 225,7 | 49,9 / 51,0 | 4,2× / 4,4× |
| Üç bölge | 654,3 / 659,9 | 131,0 / 153,3 | 5,0× / 4,3× |
| Uzun metin | 2193,2 / 2233,3 | 61,4 / 65,9 | 35,7× / 33,9× |
| Küçük yazı | 2193,6 / 2222,1 | 87,4 / 94,7 | 25,1× / 23,5× |
| Düşük kontrast | 2457,0 / 2559,0 | 97,1 / 103,1 | 25,3× / 24,8× |
| Çok satırlı IBAN | 2254,7 / 2297,4 | 87,2 / 100,3 | 25,9× / 22,9× |
| Etiketli API anahtarı | 6719,0 / 6801,2 | 130,3 / 144,2 | 51,6× / 47,2× |

| Girdi | CPU tespit med. / p95 | CPU tanıma med. / p95 | GPU tespit med. / p95 | GPU tanıma med. / p95 |
| --- | ---: | ---: | ---: | ---: |
| 1080p tam ekran | 3193,6 / 3674,9 | 4530,9 / 6565,4 | 125,4 / 161,1 | 50,1 / 54,2 |
| Tek küçük bölge | 37,9 / 40,5 | 170,0 / 187,0 | 27,1 / 34,7 | 18,4 / 21,6 |
| Üç bölge | 117,0 / 121,7 | 530,5 / 541,0 | 72,0 / 79,6 | 55,9 / 76,9 |
| Uzun metin | 299,4 / 301,7 | 1890,0 / 1932,5 | 34,6 / 39,0 | 24,5 / 25,8 |
| Küçük yazı | 292,6 / 319,1 | 1900,1 / 1911,5 | 40,0 / 52,6 | 40,0 / 53,2 |
| Düşük kontrast | 323,1 / 328,2 | 2145,8 / 2235,0 | 39,7 / 46,9 | 48,1 / 58,1 |
| Çok satırlı IBAN | 318,7 / 325,0 | 1933,8 / 1971,3 | 39,0 / 49,2 | 44,8 / 49,9 |
| Etiketli API anahtarı | 938,2 / 979,5 | 5782,4 / 5832,7 | 53,7 / 66,6 | 71,3 / 75,1 |

### Soğuk başlangıç ve OCR kaynakları

Her motor 1080p girdiyle üç ayrı Python sürecinde soğuk denendi. Model yükleme ilk Paddle/PaddleOCR içe aktarımını, GPU çalışma zamanı yüklemesini ve yerel ağırlıkların açılmasını içerir. Süreler saniye. İşletim sistemi ve sürücü önbellekleri temizlenmedi. Model açılışı ve ilk tahmin GPU'da süreçler arasında değişti.

| Motor / tekrar | Model yükleme | İlk tahmin | İlk OCR toplam duvar süresi |
| --- | ---: | ---: | ---: |
| CPU 2 / 1 | 2,16 | 9,60 | 11,77 |
| CPU 2 / 2 | 2,46 | 9,08 | 11,54 |
| CPU 2 / 3 | 2,15 | 8,79 | 10,93 |
| GPU batch 6 / 1 | 21,34 | 7,51 | 28,86 |
| GPU batch 6 / 2 | 19,97 | 1,07 | 21,04 |
| GPU batch 6 / 3 | 6,99 | 15,10 | 22,08 |

İlk 1080p OCR'ın ortanca duvar süresi CPU'da **11,54 sn**, GPU'da **22,08 sn** idi. GPU'nun süre avantajı model bellekte kaldığında görülüyor. Soğuk GPU çalıştırmalarının RSS zirvesi 1631–1880 MiB, CPU'nun 524–525 MiB idi.

| Isınmış kapsam | CPU / GPU süreç CPU ort. | CPU / GPU RSS zirvesi MiB | CPU / GPU NVIDIA kullanım ort. | CPU / GPU NVIDIA toplam VRAM zirvesi MiB |
| --- | ---: | ---: | ---: | ---: |
| 1080p tam ekran | %194,9 / %196,9 | 538 / 1916 | %4,9 / %36,2 | 924 / 1147 |
| Tek küçük bölge | %212,9 / %178,0 | 482 / 1843 | %0,0 / %17,7 | 623 / 1149 |
| Üç bölge | %209,0 / %162,4 | 484 / 1843 | %0,0 / %21,0 | 623 / 1149 |
| Etiketli API anahtarı | %202,4 / %252,2 | 499 / 1939 | %10,8 / %30,0 | 880 / 1149 |

NVML kullanım ve VRAM, NVIDIA adaptörünün tamamına ait. CPU referansı sırasında görülen NVIDIA etkinliği de sistem arka planını içeriyor. Isınmış GPU koşulları kısa sürdüğü için koşula göre 3–6 örnek alındı. Bu aralıkta raporlanan GPU zirveleri telemetri örneklerinde görülen zirvelerdir. [Tüm OCR kaynak örnekleri](performance_results/summary.json)

## Doğruluk ve maskeleme

İki motorla da mevcut `SafeFrameManager` kuyruğu, bölgesel planlama, OCR koordinat eşleme, hassas tespit ve opak maskeleme çalıştı. Karşılaştırma depodaki sentetik PNG ve anotasyonları piksel düzeyinde doğruladı. Değerlendirmede aynı kategorideki tespitin anotasyon alanının en az %80'ini kapsaması TP sayıldı. Tam maske için beklenen bütün dikdörtgenlerin tüm pikselleri siyah olmalıydı. Normal yazı kaybı anotasyonun normal yazı mürekkep piksellerinin ne kadarının siyaha döndüğünü saydı ve güvenlik payı veya blok kapsamına giren etiketleri de içerdi.

| Değerlendirme | CPU / GPU tam maske | Her motorda TP / FP / FN | Precision / Recall / F1 | Kısmi / açık | Normal yazı kaybı CPU = GPU |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aşama 7 hareket, tam | 41/41 / 41/41 | 41 / 0 / 0 | 1 / 1 / 1 | 0 / 0 | 6082 / 23416 (%26,0) |
| Aşama 7 hareket, bölgesel | 41/41 / 41/41 | 41 / 0 / 0 | 1 / 1 / 1 | 0 / 0 | 6083 / 23416 (%26,0) |
| Aşama 8 yeni, tam | 71/71 / 71/71 | 71 / 0 / 0 | 1 / 1 / 1 | 0 / 0 | 21472 / 39722 (%54,1) |
| Aşama 8 yeni, bölgesel | 71/71 / 71/71 | 71 / 0 / 0 | 1 / 1 / 1 | 0 / 0 | 21472 / 39722 (%54,1) |
| Aşama 7 yazı tipi ve DPI, tam | 24/24 / 24/24 | 24 / 1 / 0 | 0,960 / 1 / 0,980 | 0 / 0 | 4245 / 21614 (%19,6) |

37 karşılaştırılabilir girdide her motor 313 OCR bloğu üretti. Normalize metne göre 304 blok eşlendi. Bunların 298'inin piksel sınırları eşitti. Eşleşen kutuların ortalama IoU değeri 0,9987 ve en büyük kenar kayması 3 piksel oldu. Mutlak güven skoru farkının ortancası 0,000042 ve en büyüğü 0,01819. Kalan dokuz blok için metin özeti eşleşmedi. Aşama 7 hareket dizisinde ham OCR her iki motorda 40/41 değeri tam okudu ve güvenli hat tüm 41 değeri maskeledi. Yazı tipi/DPI serisinde tam okuma 21/24 ve tam maske 24/24 oldu. Aşama 8'de 71/71 tam okuma kaydedildi. [CPU ham sonuçları](performance_results/ocr_cpu2.jsonl) · [GPU ham sonuçları](performance_results/ocr_gpu6.jsonl) · [Koordinat karşılaştırması](performance_results/summary.json)

GPU batch 6 ve CPU referansında Aşama 7 bölgesel serisinde dörder bölgesel giriş denendi. Her iki motor bir girişte güvenli bölge onayı alamadı ve tam taramayla toparlandı. Aşama 8 bölgesel serisinin beşer bölgesel denemesi onaylandı. Aşama 8 bölgesel seri için sentetik kareyi yöneticinin onaylaması CPU'da 1837,3 ms, GPU'da 117,9 ms ortanca verdi. Bu ölçüm OCR ve güvenli kare yöneticisini kapsar. Gerçek masaüstü yakalaması, işçi süreç kopyaları, tarayıcı ve paylaşım penceresi bu seri içinde ölçülmedi.

## İş parçacığı ve batch ayarları

CPU'da yalnızca iş parçacığı sayısı 2'den 4'e çıkarıldı. GPU'da yalnızca metin tanıma batch'i değiştirildi. Aynı sekiz girdi için beşer sıcak tekrar alındı. Batch, tespit modelini ve bir OCR isteğinde işlenen bölge sayısını değiştirmez. Aşağıdaki değerler ortanca / p95 ms.

| Girdi | CPU 4 iş parçacığı | GPU batch 1 | GPU batch 12 |
| --- | ---: | ---: | ---: |
| 1080p tam ekran | 8688,5 / 8944,4 | 223,2 / 229,4 | 136,0 / 138,3 |
| Tek küçük bölge | 374,9 / 384,5 | 26,3 / 28,2 | 27,9 / 33,0 |
| Üç bölge | 1113,5 / 1120,8 | 85,1 / 91,8 | 82,8 / 84,6 |
| Uzun metin | 3680,8 / 3761,9 | 95,8 / 100,6 | 44,0 / 49,2 |
| Küçük yazı | 3683,2 / 3703,2 | 102,5 / 110,2 | 49,5 / 56,9 |
| Düşük kontrast | 3966,7 / 4022,5 | 120,2 / 129,5 | 59,6 / 66,4 |
| Çok satırlı IBAN | 3707,4 / 3730,0 | 141,6 / 147,7 | 47,1 / 50,9 |
| Etiketli API anahtarı | 6487,8 / 6535,9 | 226,2 / 233,5 | 72,7 / 74,5 |

CPU 4, sekiz medyandan yedisinde CPU 2'den yavaştı. Küçük bölgede toplam süreç CPU ortalaması iki iş parçacığında %212,9, dört iş parçacığında %396,0 ölçüldü. Eldeki CPU profili için iki iş parçacığı daha uygun. [CPU 4 ham verileri](performance_results/ocr_cpu4.jsonl) · [GPU batch 1](performance_results/ocr_gpu1.jsonl) · [GPU batch 12](performance_results/ocr_gpu12.jsonl)

GPU batch 6 ikinci bağımsız ısınmış çalıştırmada 1080p için 122,6 / 131,6 ms, küçük bölge için 29,1 / 33,9 ms verdi. İlk GPU batch 6 çalıştırmasındaki 181,4 ve 49,9 ms ortancalardan daha hızlıydı. Ayrı süreçlerdeki bu değişkenlik nedeniyle batch ayarının hız katkısını tek bir çalıştırma sırasından çıkarmak güvenilir olmaz. [GPU batch 6 ikinci çalıştırma](performance_results/ocr_gpu6_recheck.jsonl)

**GPU batch 12, güvenlik değerlendirmesinde elendi.** Aşama 7 hareket ve Aşama 8 yeni setlerinde 41/41 ve 71/71 tam maske korundu. Yazı tipi/DPI setinde tam maske **23/24** kaldı. `eval-font-12` sahnesindeki parola OCR çıktısında okunabilir olduğu hâlde tespit ölçütünü karşılamadı ve açık kaldı. Yazı tipi/DPI setinde TP/FP/FN 23/2/1, precision 0,920, recall 0,958 ve F1 0,939 oldu. Kısmi maske 0, açık alan 1, normal yazı kaybı 4595/21614 (%21,3). GPU batch 6 aynı sette 24/24 tam maske ve 24/1/0 verdi. Batch 1 için sekiz performans girdisinde zaman ve OCR çıktısı karşılaştırıldı. Tam güvenli kare oynatımı batch 6 ve batch 12 ile yapıldı. [GPU batch 12 doğrulama kaydı](performance_results/ocr_gpu12_validation.jsonl)

## Sonuç ve tekrar

İlk yakalama pilotunda Qt penceresi Windows odak kontrolünü geçemedi. Win32 pencere örtüsü ve sentetik işaretçi kontrolü kullanılarak pilot tekrarlandı. DXGI ve MSS arasında sabit arka plan renkleri farklı olduğundan işaretçi kare içi siyah/beyaz hücrelerden kalibre edildi. Düzeltilmiş düzenek 48 yakalama denemesini tamamladı. 1080p/120 hareketli koşulu yaklaşık 52 farklı FPS ile sınırlı kaldı. Ekranın boyutu 1440p ve 4K kapsamını sınırladı.

İlk entegrasyon adayı, bu profilde doğruluk sonuçları korunan **Paddle GPU batch 6**. Yakalama için **DXcam DXGI 60 hedefi** ayrı bir seçenek olarak ölçülmeli. Gerçek paylaşım gecikmesi için iki bileşen ayrı ayrı ve birlikte canlı uygulama uçtan uca testine girmeli. Bu aşamanın sentetik verileri yavaşlığın kayda değer bölümünün sıcak OCR ile azaltılabildiğini gösteriyor. Canlı site ve paylaşım penceresi gecikmesi burada yeniden ölçülmedi.

Çalıştırılan Python/PowerShell komutları ortam dosyasında verildi. Üretim ortamının `python -m pytest -q -p no:cacheprovider` çalıştırmasında **245 test geçti**. [Kurulum ve deney komutları](performance_environment.md) · [Sonraki aşama önerisi](performance_recommendation.md) · [Üretim test kaydı](performance_results/production_tests.json) · [Sayısal sonuç özeti](performance_results/summary.json)
