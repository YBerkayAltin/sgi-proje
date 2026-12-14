# SensitiveScreenGuard Aşama 12 raporu

## Uygulama

Kaydırma takibi bölgesel OCR modunda **Kaydırma takibini etkinleştir** seçeneğiyle açılır. OpenCV şablon eşleştirmesi, iki veya daha fazla ayrı metin parçasının aynı dikey ya da yatay konum değişimini desteklediği durumda bir aday üretir. Tekrarlanan veya farklı yönlerde eşleşen parçalar yeterli sinyal vermez. Yöntem OpenScrub’un kaydırma ve yeni görünür alanları tarama yaklaşımını referans aldı. OpenScrub kodu projeye alınmadı. DXcam 0.3.0’ın genel yakalama arayüzü Dirty ve Move Rectangles verisini vermediği için hareket mevcut BGR karelerinden hesaplandı. [OpenScrub](https://github.com/austinmabry/OpenScrub#how-scrolling-is-handled) · [OpenCV şablon eşleştirmesi](https://docs.opencv.org/4.x/df/dfb/group__imgproc__object.html) · [DXcam 0.3.0](https://pypi.org/project/dxcam/0.3.0/)

Önceki onaylı ham BGR kare ile yeni kare, adayın önerdiği konumlarda bire bir karşılaştırılır. Yeni görünen şeritler, fark bulunan pikseller ve sınırda kesilen OCR kutuları mevcut bölgesel planlayıcıya gider. Plan daha küçük bir OCR alanı sağladığında, örtüşen alandaki doğrulanmış kutular taşınır. `SafeFrameManager` iş sonucunda kapsamı tekrar denetler, güncel metin ve bağlamdan hassas veri kurallarını çalıştırır ve her önceden maskelenen değerin taşınmış konumunda gerekli maskeyi doğrular. Eski koordinattaki piksel, doğrulanmış gelen bölgeye ait olduğunda veya mevcut zamansal kontroller kabul ettiğinde eski maskeden çıkar. Reddedilen karede son onay tutulur ve tam taramaya dönülür.

Kaynak veya çözünürlük değiştiğinde önbellek sıfırlanır. Takip ve OCR motoru seçimi değiştiğinde aynı kaynağın son onaylı karesi tutulur ve sonraki onay için tam tarama yapılır. Yeni seçenek varsayılan olarak **kapalı**. Kısa canlı deney tek sentetik içerikte yapıldı. [Dosya bazında değişiklikler](stage12_changes.md)

## 720p canlı Chrome karşılaştırması

İki koşu aynı 32 kaydırma adımını, DXcam’i, PaddleOCR GPU batch 6’yı ve 1280 × 720 kaynağı kullandı. Son onaylı görüntünün tekrarı yeni kare olarak sayılmadı. Tablo kaydırma başlangıcından son tarayıcı doğrulamasına kadar olan bölümü gösterir. [Canlı özet](stage12_results/live_summary.json) · [Takip kapalı ham kayıt](stage12_results/motion_off_retry.jsonl) · [Takip açık ham kayıt](stage12_results/motion_on_retry.jsonl)

| Ölçüm | Takip kapalı | Takip açık |
| --- | ---: | ---: |
| Ölçüm süresi | 5,64 sn | 5,21 sn |
| Yakalama FPS | 19,10 | 17,45 |
| Farklı yerel onay FPS | 5,49 | 6,14 |
| Farklı maskeli Chrome FPS | 4,96 | 6,14 |
| OCR çağrısı | 31 | 32 |
| Tam kare OCR | 31 | 0 |
| OCR’a gönderilen toplam piksel | 28.569.600 | 4.510.976 |
| OCR süresi, medyan / p95 | 46 / 72 ms | 20 / 29 ms |
| Hareket planlama süresi, medyan / p95 | — | 8,6 / 53,1 ms |
| Olaydan Chrome görüntüsüne gecikme, medyan / p95 | 268 / 400 ms | 249 / 323 ms |
| Doğrulanan farklı Chrome kareleri arasındaki en uzun aralık | 340 ms | 295 ms |
| Açık kalan gözlemlenmiş sentetik hassas alan | 0 | 0 |

Takip açıkken OCR pikseli %84,2 azaldı ve farklı maskeli Chrome kare hızı %23,8 arttı. Toplam OCR çağrısı 31’den 32’ye çıktı. Takip açık koşu 32 kaydırma adımının tamamını yerelde ve Chrome’da doğruladı. Her iki koşuda kontrollü kapanış kaydedildi.

İlk takip açık koşusunda düzeneğe ilk kareden sonra farklı bir kaynak karesi ulaşmadı. Bu nedenle hareket planı çalışmadı ve son sahne zaman aşımına uğradı. Kaynak duraklamasının nedeni o kayıttan belirlenemedi. Başarılı karşılaştırmada her iki mod yeniden çalıştırıldı. [İlk takip açık koşusu](stage12_results/motion_on.jsonl) · [Çıkış kodları](stage12_results/exit_codes.txt)

## 1080p ve kalan kapsam

1920 × 1080 çevrimdışı GPU tekrarında her iki mod da 7 kareyi onayladı ve 7 OCR çağrısı yaptı. Takip açıkken altı kaydırma karesinde OCR bilgisi taşındı. Toplam OCR pikseli 4.577.880’den 2.926.080’e düştü. İşaretli sentetik alanların tamamı kapandı. [1080p ham sonuç](stage12_results/replay1080.json)

Hedefli 64 test geçti. Tam paket bir kez çalıştırıldı ve 297 test geçti, 6 test atlandı. Hedefli testler yatay ve dikey hareketi, yeni parolayı, değişen BGR pikselini, kesilen IBAN’ı, tekrarlanan metin parçalarını ve kaynak değişimini kapsıyor. Farklı yönlerdeki bağımsız bölgeler ve kısmen kesilen bilinen hassas değerler normal OCR yoluna dönebilir. Aşama 11’deki API anahtarı kaçırmaları, dış korpustaki IBAN biçimi ve normal alanların fazla maskelenmesi açık konular. MSS + CPU donması için ayrı canlı matris çalıştırılmadı. [Hedefli test](stage12_results/targeted_final.txt) · [Pytest](stage12_results/pytest.txt) · [Yeniden üretim](stage12_results/reproduce.md)
