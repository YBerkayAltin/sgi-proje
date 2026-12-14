# SensitiveScreenGuard Aşama 9 teknik raporu

## Kök neden ve inceleme

Ön incelemede `stage7_report.md`, `stage8_report.md`, iki aşamanın tüm JSONL dosyaları, `benchmark.py`, `stage8_benchmark.py`, `stage8_desktop.py`, `gui.py`, `share_window.py`, `capture_session.py`, `safe_frame.py`, `regional.py`, `ocr.py`, `ocr_worker.py`, `main.py`, `config.py`, `requirements.txt` ve ilgili `tests/` dosyaları incelendi. Aşama 8'deki Chrome ve Edge ölçümleri yaklaşık 0,8–1,2 FPS gösteriyordu. Yakalama FPS'si her başarılı MSS okumasıyla değişir. Güvenli kare yenilenmesi ise yalnızca yeni onayda sayılır.

Eski bekleme koşulunda Chrome canlı profilinin kaynak keşfi medyanı 428,6 ms, MSS okuması 96,1 ms ve iki başarılı okuma arası 760,4 ms idi. GUI yenileme kodu 0,17 ms, paylaşım penceresinin çizimi yaklaşık 1,08 ms medyan verdi. Tarayıcı kapalı ayrı MSS örneklemesinde sekiz yeni nesne oluşturmanın medyanı 0,18 ms, yerel monitör sıralamasının medyanı 0,23 ms oldu. Bu fark, kaynak keşfi süresine iş parçacığının bekleme zamanının da girdiğini gösterdi.

Kontrollü 600 ms deneyinde arka plan Python iş parçacığı PySide6 `QTest.qWait` ile 1, `QEventLoop.exec` ve zamanlayıcı ile 38, Python `sleep` ile 37 kez çalışabildi. Düzeltilmiş canlı Edge temel koşusunda, üretim kodu aynıyken kaynak keşfi medyanı 1,52 ms ve MSS okuması 9,02 ms oldu. Yakalama yaklaşık 21 FPS düzeyine çıktı. Eski 1 FPS ölçümünün temel nedeni bu Windows/PySide6 kurulumundaki test beklemesiydi. `qWait` Qt olaylarını işlese de bu ölçümde Python yakalama iş parçacığı düzenli çalışamadı. Uygulamanın normal `app.exec()` akışı ve Aşama 9 ölçümünün yerel Qt olay döngüsü bu beklemeyi kullanmıyor. [Qt QTest](https://doc.qt.io/qtforpython-6/PySide6/QtTest/QTest.html) · [Qt QEventLoop](https://doc.qt.io/qtforpython-6/PySide6/QtCore/QEventLoop.html)

Düzeltilmiş Chrome temel koşusunda bazı sahne olayları 32–35 sn olarak raporlandı. İlk ilgili OCR ve Qt çizimi 1–3 sn içinde zaten yapılmıştı. Deney, döngü sahne değişikliğinden bir an önce başladığında işaretleme zamanını yeni pikselin gerçek yakalanma anıyla karıştırdı ve ilk onayı atladı. Sonraki periyodik OCR bekleme süresine eklendi. Aşama 9'da sahne eşleşmesi MSS okuma tamamlanma zamanını kullanıyor. İlk bekleme ve bu ikinci ölçüm hatası ayrı kaynaklardı.

## İlk açılışın ayrıştırılması

Süreler ms. Python başlangıç işareti modülün ilk `perf_counter()` çağrısıdır. Uygulama hazır satırı Qt pencerelerini açmayı ve düzeneğin 350 ms oturma beklemesini içerir. Başlat düğmesinden önce tarayıcı seçimi ve siyah ekran doğrulaması yapılır. İşçi gönderim çağrısı, işçinin ilk yürütmeye kadar olan süre içine dahildir. Model yükleme ile tahmin birbirinden ayrıdır. Ölçülen tarayıcı gecikmesi yerel doğrulama yoklamasıdır ve ilk siyah olmayan maskeli karenin burada gözlemlendiği anı bildirir.

| Zaman sınırı | Chrome eski bekleme | Edge düzeltilmiş temel | Edge Aşama 9 |
| --- | --- | --- | --- |
| İlk Python kodu → Qt penceresi hazır | — | 1295 | 1335 |
| İlk Python kodu → yakalama başlatma | 2922 | 2704 | 2885 |
| Başlatma → ilk başarılı yakalama | 931 | 19,7 | 25,4 |
| Yakalama tamamlandı → iş gönderimi başlıyor | 15,3 | 0,73 | 0,18 |
| İlk iş gönderim çağrısı | 4747 | 18,7 | 16,1 |
| İlk gönderim → işçide yürütme, başlangıç ve IPC dahil | 5043 | 674 | 745 |
| Model yükleme | 4725 | 4784 | 5074 |
| İlk OCR tahmini | 2428 | 1948 | 1907 |
| İşçi bitişi → sonucun alınması | 800 | 4,5 | 11,8 |
| Hassas tespit | 0,80 | 0,50 | 0,51 |
| Maskeleme | 141,17 | 0,08 | 0,08 |
| Sonuç sonrası toplam kare hazırlama | 158,36 | 0,78 | 0,82 |
| Başlatma → ilk güvenli onay | 14109 | 7442 | 7775 |
| İlk başarılı yakalama tamamlandı → onay | 13170 | 7412 | 7739 |
| Onay → Qt çizimi | 132 | 27 | 5 |
| Qt çizimi → yerel tarayıcı gözlemi | 132 | 126 | 174 |

Doğru bekleme ile ilk açılışın kalan büyük parçaları modelin yüklenmesi ve ilk tahmin. Son Edge koşusunda yaklaşık 5,07 sn model yükleme, 1,91 sn ilk tahmin ve 0,74 sn işçi başlangıcı/iletim kaydedildi. Kaynak ve OCR modu değişikliklerinde aynı tek işçi tekrar kullanıldı. İlk açılış için ölçülmemiş bir hızlanma atfedilmedi.

## Bölgesel kopyanın etkisi

Bölgesel birleştirme tamponu `previous.image.copy()` ile oluşturulmuştu. `mask_frame` aynı tamponu yeniden kopyalıyordu. Artık yalnızca bölgesel yolun sahip olduğu bu tampon yerinde maskeleniyor. Tam tarama ayrı kopyaya maskeliyor. Bildirilen OCR hatalarında eski güvenli kare tutuluyor. Kaynak ve iş kimliği, çözünürlük ve kırpma dışındaki pikseller onaydan önce denetleniyor. Bölgesel çıktının ham kaynakla veya eski onayla bellek paylaşmadığı otomatik testte doğrulandı.

`copy-interleaved.jsonl` aynı süreçte aynı sentetik kareleri dönüşümlü onayladı. Her hücre ortalama / medyan / p95 ms. Tam veri kopyası boyutu sıkıştırılmamış üç kanallı BGR içindir.

| Kare | İş başına kaldırılan kopya | Onay, eski kopya | Onay, yeni | Maske, eski kopya | Maske, yeni |
| --- | --- | --- | --- | --- | --- |
| 760×410 | 934.800 B | 1,27 / 1,18 / 1,98 | 1,06 / 0,97 / 1,61 | 0,131 / 0,137 / 0,225 | 0,014 / 0,013 / 0,018 |
| 1920×1080 | 6.220.800 B | 7,62 / 7,33 / 9,41 | 6,69 / 6,46 / 8,05 | 0,701 / 0,677 / 0,840 | 0,019 / 0,018 / 0,020 |
| 3840×2160 | 24.883.200 B | 38,04 / 35,93 / 49,16 | 32,81 / 30,14 / 45,82 | 4,010 / 3,241 / 6,041 | 0,027 / 0,023 / 0,039 |

Bağımsız önce ve sonra koşuları ile dönüşümlü veri ayrı tutuldu. Dönüşümsüz eşlemede 4K toplam onay sistem yüküne duyarlıydı. Her ölçümde kopyanın yapıldığı maskeleme bölümünün süresi düştü. Ortadaki yaygın çözünürlükte onay medyanı yaklaşık %12, 4K dönüşümlü deneyinde %16 kısaldı. Bu deney OCR çalıştırmadı ve canlı oyalanma süresindeki farkı açıklamak için kullanılmadı.

## Korpus doğruluğu ve tam/bölgesel karşılaştırma

Referans ayarları 48 px bağlam, 8 bölge, %40 alan, 30 sn tam tarama aralığı ve 12 px maske payı. Aşama 7'nin 42 kayıtlı PNG'si ve anotasyonları doğrulanarak, Aşama 8'in 16 karesi aynı üreteç ve etiketlerle tekrar oynatıldı. Aşama 8 yeniden üretilen görüntülerinin kayıtlı PNG'lerle piksel düzeyinde eşit olduğu kontrol edildi. Tespitte en az %80 kategori/kutu örtüşmesi, tam maskede tüm anotasyon kutu piksellerinin siyahlığı ölçüldü. Normal yazı kaybı çizilmiş normal glif piksellerinin kapatılan yüzdesi. Özdeş sentetik kareler yalnızca bölgesel dizide OCR'sız atlanabilir. Onay ortalaması onay üreten kareleri içerir.

| Seri | Tam maske | Kısmi / açık | FP / FN | Normal yazı kaybı % | OCR işi / çağrı | Ortalama onay ms |
| --- | --- | --- | --- | --- | --- | --- |
| Aşama 7 dev yazı ve DPI | 24/24 | 0 / 0 | 0 / 0 | 18,48 | 8 / 8 | 2496 |
| Aşama 7 dev hareket tam | 41/41 | 0 / 0 | 0 / 0 | 42,99 | 13 / 13 | 2259 |
| Aşama 7 dev hareket bölgesel | 41/41 | 0 / 0 | 0 / 0 | 39,25 | 12 / 12 | 2088 |
| Aşama 7 eval yazı ve DPI | 24/24 | 0 / 0 | 1 / 0 | 19,64 | 8 / 8 | 2855 |
| Aşama 7 eval hareket tam | 41/41 | 0 / 0 | 0 / 0 | 25,97 | 13 / 13 | 2404 |
| Aşama 7 eval hareket bölgesel | 41/41 | 0 / 0 | 0 / 0 | 25,98 | 13 / 13 | 2567 |
| Aşama 8 dev tam | 71/71 | 0 / 0 | 0 / 0 | 63,08 | 8 / 8 | 3763 |
| Aşama 8 dev bölgesel | 71/71 | 0 / 0 | 0 / 0 | 62,47 | 7 / 8 | 2386 |
| Aşama 8 eval tam | 71/71 | 0 / 0 | 0 / 0 | 54,06 | 8 / 8 | 4236 |
| Aşama 8 eval bölgesel | 71/71 | 0 / 0 | 0 / 0 | 54,06 | 6 / 9 | 1885 |

Aşama 7 yazı değerlendirmesindeki önceki telefon yanlış alarmı devam etti. Bu seride Precision %96, Recall %100 ve F1 %98,0. Diğer satırlarda bu üç ölçüt %100 oldu. Eski 68 ve yeni 32 test modu/kare eşleşmesinin tamamında kategori sayıları, tam/kısmi/açık sayıları ve normal glif piksel sayıları Aşama 8 ile aynıydı. Değerle aynı OCR bloğunda kalan metin ve 12 px pay, özellikle yoğun yeni dizide normal glif kaybını artırıyor. Tarayıcı dayanıklılığı sürerken çevrimdışı korpus çalıştırıldı. Süre farkları bu nedenle OCR ayarlarının nedensel hızlanması olarak yorumlanmadı.

Eski eval hareket dizisinde tam modda OCR ortalaması 2385 ms, bölgesel işlerde 2402 ms oldu. Bölgesel modun onayı yaklaşık %6,8 daha geç geldi. Bir OCR blok uyuşmazlığı nedeniyle bölgesel sonuç reddedilip güvenli tam tarama yapıldı. Yeni eval dizisinde tam OCR ortalaması 4211 ms, bölgesel iş ortalaması 1441 ms oldu. İki eşit kare atlandı ve daha küçük toplam model girdi alanıyla 9 çağrı 8 tam çağrıdan kısa sürdü. Bir bölgesel iş üç kırpmaya kadar çıktı. Bölge sayısı ve toplam kırpma alanı maliyete birlikte etki etti. Bölge seçimi ve geri dönüş eşikleri değiştirilmedi.

## Yakalama ve kaynak kullanımı matrisi

Tek Windows ekranında aynı 760×410 sentetik alan kullanıldı. Ham MSS deneyi sentetik pencereyi açık tutuyor. Kontrolsüz koşulda uygulamanın yakalama oturumu ve Qt zamanlayıcısı var, kontrol ve paylaşım pencereleri görünür değil. OCR boşta satırlarında ısınmış işçi var ve özdeş kare yüzünden yeni iş gönderilmedi. Etkin satırlarda tek bir yeni OCR işi tamamlandı. Üretilen saniye başı FPS, başarıyla yakalanan karelerin zaman aralıklarından hesaplandı. Ortalama / medyan / p95 sütunu ardışık aralıkların tersini kullanır. Bu nedenle hedef 30 FPS kısa aralıklardaki p95 için üst sınır değildir.

| Düzeltilmiş temel koşul | Aralık adedi | Toplam yakalama FPS | Anlık FPS ortalama / medyan / p95 | MSS ms ortalama / medyan / p95 |
| --- | --- | --- | --- | --- |
| Yalnız MSS ve sentetik pencere | 181 | 30,23 | 32,2 / 31,4 / 52,5 | 10,6 / 10,4 / 17,4 |
| OCR boşta, kontrol ve paylaşım kapalı | 110 | 21,68 | 23,6 / 20,8 / 30,3 | 11,2 / 11,0 / 17,0 |
| OCR boşta, Qt pencereleri açık | 111 | 21,94 | 24,0 / 20,9 / 33,6 | 10,9 / 10,3 / 15,7 |
| Chrome paylaşımı, OCR boşta | 107 | 21,09 | 21,6 / 20,6 / 23,9 | 8,9 / 8,8 / 11,6 |
| Chrome paylaşımı, OCR etkin | 32 | 20,56 | 20,8 / 20,7 / 24,1 | 8,5 / 8,1 / 12,7 |
| Edge paylaşımı, OCR boşta | 108 | 21,09 | 22,6 / 20,7 / 24,4 | 9,2 / 8,9 / 11,8 |
| Edge paylaşımı, OCR etkin | 34 | 21,29 | 23,2 / 20,9 / 24,6 | 8,5 / 7,9 / 12,1 |

Tablodaki CPU değerleri mantıksal tek çekirdeğe göre yüzde. RAM toplam RSS ve MiB. Yakalama ile GUI aynı süreç içinde çalıştığı için CPU iş parçacığı seviyesinde ayrı, RAM ise ortak uygulama RSS'si olarak ölçüldü. Tarayıcının alt süreçleri kendi grubunda toplandı. Araç işçisi ve tarayıcı sayısal örnekleri ilgili JSONL satırında da var. Kısa etkin fazdaki p95'ler az örnekli olduğu için tek bir sahnenin gözlemi olarak yorumlanmalı.

| Düzeltilmiş temel koşul | Yakalama CPU | GUI CPU | İşçi CPU | Tarayıcı CPU | Uygulama RAM | İşçi RAM | Tarayıcı RAM |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qt açık, OCR boşta | 9,9 / 12,8 / 15,5 | 17,7 / 4,6 / 65,1 | 0 / 0 / 0 | — | 133,9 / 134,9 / 135,6 | 438,1 / 438,1 / 438,1 | — |
| Chrome, OCR boşta | 10,6 / 10,6 / 14,9 | 6,4 / 6,1 / 9,4 | 0 / 0 / 0 | 79,9 / 15,2 / 225,8 | 135,2 / 135,2 / 135,4 | 438,1 / 438,1 / 438,1 | 774,1 / 786,4 / 786,5 |
| Chrome, OCR etkin | 16,6 / 11,8 / 36,0 | 36,6 / 9,8 / 104,3 | 130,2 / 161,6 / 196,3 | 2,2 / 1,5 / 5,4 | 136,5 / 136,6 / 137,7 | 450,3 / 452,6 / 458,0 | 777,5 / 777,7 / 786,3 |
| Edge, OCR boşta | 7,2 / 8,3 / 10,4 | 4,6 / 4,5 / 7,0 | 14,7 / 0 / 66,0 | 84,6 / 36,4 / 218,3 | 135,5 / 135,6 / 135,9 | 448,4 / 448,4 / 448,4 | 954,6 / 959,4 / 972,3 |
| Edge, OCR etkin | 4,2 / 4,0 / 8,6 | 23,9 / 7,0 / 68,1 | 110,7 / 121,5 / 199,9 | 7,6 / 5,8 / 17,1 | 137,3 / 137,3 / 138,9 | 449,3 / 450,3 / 457,6 | 950,4 / 950,4 / 959,5 |

| Koşul | Temel → son, toplam FPS | Son anlık FPS ortalama / medyan / p95 |
| --- | --- | --- |
| Yalnız MSS | 30,23 → 30,93 | 33,41 / 31,51 / 55,46 |
| OCR boşta, görünür kontrol yok | 21,68 → 22,52 | 24,41 / 21,29 / 29,06 |
| OCR boşta, Qt açık | 21,94 → 22,48 | 24,39 / 21,05 / 31,69 |
| Chrome, OCR boşta | 21,09 → 21,15 | 21,30 / 20,65 / 24,44 |
| Chrome, OCR etkin | 20,56 → 21,35 | 23,22 / 20,69 / 27,28 |
| Edge, OCR boşta | 21,09 → 21,18 | 21,40 / 20,72 / 24,68 |
| Edge, OCR etkin | 21,29 → 21,59 | 25,94 / 20,78 / 48,03 |

Son matrisin Chrome ve Edge etkin işçi CPU medyanları sırasıyla %172,2 ve %129,5, işçi RSS medyanları 453,0 ve 450,1 MiB oldu. Aynı koşullarda tarayıcı RSS medyanları 755,4 ve 942,1 MiB, ortak uygulama RSS medyanları 137,2 ve 139,1 MiB ölçüldü. Kalan rol ve istatistikler ham kayıtta. Birkaç saniyelik koşullar yüksek yüzdeliklerde oynak. 1 FPS ile 21 FPS arasındaki fark düzeneğin bekleme düzeltmesiyle tekrarlandı. Üretim tarafındaki kopya değişikliğinin belirgin canlı FPS artışı ölçülmedi. [Temel matris](stage9_results/matrix-corrected-before.jsonl) · [Son matris](stage9_results/matrix-after.jsonl)

## Gerçek Chrome ve Edge pencere doğrulaması

Windows 11'de ayrı sentetik kaynak ile gerçek PySide6 paylaşım penceresi kullanıldı. Chrome ve Edge kapatıldığında akış `ended` oldu. İlk açılışta siyah video, ilk onaydan sonra maskeler, bekleyen OCR sırasında önceki onayın korunması, sentetik değerin eklenmesi ve silinmesi, kontrollü OCR hatası, yeniden boyutlandırma, pencere çakışması, kapatıp açma ve kaynak boyutu değişiminde siyah geçiş doğrulandı. Her iki tarayıcıda mod değiştirme ekranı siyaha aldı ve yeni tam onay üretti. İlk yüklemeden sonra yeni model yükleme kaydı oluşmadı. Pencereyle çakışmada yerel UI 0 Hz gösterdi ve yeni OCR başlatılmadı. Fiziksel monitör takıp çıkarma, Windows ekran ayarını değiştirme ve uzaktaki toplantı alıcısını ölçme canlı koşuya dahil değildi.

F11'de eski boyutlu son video karesi ölçüt olarak kabul edilmedi. Son Chrome ve ayrı Edge imleç koşusunda gerçek 2112×1320 video boyutu, iki referans işareti ve tam hassas maske doğrulandı. Esc ve çakışma giderilince yakalama yeniden çalıştı. Test, tam ekran penceresini kendi önizleme tarayıcısının önüne alarak z sırasını denetledi. Bu konumlandırma test düzeneğine ait. Chrome etkin OCR sırasında kapatıldı ve yaklaşık 1849 ms sonra süreç durdu. Discord, Zoom ve Teams bu koşuda çalıştırılmadı.

| Isınmış canlı olaylar, altı sahne | Olay → onay ms ortalama / medyan / p95 | Onay → Qt ms | Qt → tarayıcı gözlemi ms |
| --- | --- | --- | --- |
| Chrome | 2168 / 2265 / 2645 | 27 / 21 / 61 | 123 / 123 / 167 |
| Edge | 1991 / 2090 / 2371 | 32 / 28 / 55 | 197 / 213 / 230 |

Chrome'un ilk güvenli onayı soğuk koşuda 10,10 sn sürdü. Bunun 6,80 sn'si model yükleme ve 2,35 sn'si tahmindi. Tarayıcı gözlemi örnekleme ve CDP komut gecikmesini içerir. Üretim ağ aktarımını ya da gerçek alıcının ilk video zamanını ölçmez. İlk maskeli görüntü ve ayrı konumdaki yeni alanlar için gözlem açıkça ayırt edilebilir. Aynı pikselleri üreten iki onayın video tarafındaki zaman ayrımı gözlemle belirlenemez. [Chrome kayıtları](stage9_results/chrome-after.jsonl) · [Edge kayıtları](stage9_results/edge-after.jsonl)

## Maske kenarı ve imleç deneyi

Sentetik metindeki yüksek kontrastlı glif konumları maskelenmeden önce hesaplandı. Aynı konumlar güvenli BGR tamponunda, gerçek Qt pencere çiziminde ve tarayıcı video örneğinde iki referans işaretiyle eşlendi. Bellekte işlenen görüntüler dosyaya yazılmadı. Chrome ve Edge'in normal kontrollerinde her birinde 21.710 glif konumu örneklendi. Yerel tamponda, Qt çiziminde ve video glif konumlarında siyah dışı sonuç yoktu.

Tarayıcı ve Qt farklı piksel ızgaralarına çizer. Chromium yakalamasında tüm dış maske kutusuna bakıldığında yaklaşık 0,980–0,984 oranları görüldü. Kutunun dışından üç kaynak pikseli içerideki bölgede oran aynı örneklerde 1,000 oldu. İstisna koordinatları projeksiyon kenarlarında kaldı. Bu ölçüm, yeniden örnekleme ve kutu sınırı hizalamasının kenar istatistiğini etkileyebildiğini gösteriyor. Glifler maskenin içinde kalır. Test, kodek ve ölçekleme davranışını kullanıcı güvenliği garantisi olarak değerlendirmiyor.

Edge'in ayrı deneyinde `cursor=always` raporlandı. İmleç e-posta maskesinin üzerine getirildiğinde 8937 video pikselinde 51 siyah dışı piksel oluştu ve oran **0,994293** oldu. Küçük bir yatay imleç hareketinde aynı boyutlu piksel kümesi imleçle birlikte yer değiştirdi. İmleç ayrılınca oran **1,000**'a döndü. Alttaki güvenli tampon ve Qt maske çizimi siyah kaldı. İmleç sırasında dört, hareketten sonra sekiz glif örnek koordinatı işaretlendi. Görünür pikseller hareket eden imleç ayak izine aitti, çizilmiş karakterlere ait bir desen ortaya çıkmadı. Aşama 8'deki 0,9917 kaydında konum ve renk dağılımı olmadığı için o tek örneğin kesin kaynağı geriye dönük belirlenemedi. Benzer oranın pencere akışı üst katmanından oluşabileceği aynı sentetik kutuda yeniden üretildi. [Edge imleç kaydı](stage9_results/edge-pointer.jsonl) · [W3C Screen Capture imleç seçenekleri](https://www.w3.org/TR/2026/WD-screen-capture-20260827/#dom-cursorcaptureconstraint)

## 30 dakikalık Edge kararlılık koşusu

Gerçek pencere akışı ve 740×390 sentetik kaynakla **1800,10 saniye** tamamlandı. Bu aralıkta **56 periyodik tam OCR, 56 yeni onay, 0 OCR hatası** kaydedildi. 177 aralık örneğinde yerel maskeler denetlendi. Eski karenin tekrar çizimi yeni onay sayılmadı. Son tarayıcı video örneğinde üç hassas kutunun siyahlık oranı 1,00 idi. İşlem etkin OCR sırasında kapatıldı. Güvenli pencere kapandı, tek işçi yaklaşık 1939 ms içinde temizlendi ve tarayıcı akışı `ended` durumuna geçti.

| Ölçüm | Ortalama | Medyan | p95 |
| --- | --- | --- | --- |
| Yakalama FPS, 177 örnek | 21,08 | 21,03 | 21,40 |
| Periyodik işte yakalama tamamlandı → onay, ms | 1929 | 1905 | 2075 |
| Onay aralığı, ms | 31956 | 31944 | 32111 |

| Süreç / iş parçacığı | CPU % ortalama / medyan / p95 | RAM MiB ortalama / medyan / p95 | İlk 5 dk RAM medyanı | Son 5 dk RAM medyanı |
| --- | --- | --- | --- | --- |
| Yakalama iş parçacığı | 9,28 / 9,25 / 11,26 | Ortak uygulama RSS | — | — |
| GUI iş parçacığı | 1,75 / 1,70 / 2,66 | Ortak uygulama RSS | — | — |
| Uygulama süreci | 12,85 / 12,62 / 16,56 | 144,26 / 144,55 / 148,97 | 139,63 | 148,61 |
| OCR işçisi | 12,89 / 0 / 41,77 | 441,39 / 438,46 / 449,74 | 438,58 | 438,45 |
| Edge süreçleri | 5,35 / 5,23 / 8,68 | 622,40 / 616,94 / 649,43 | 649,33 | 617,38 |
| Ölçüm köprüsü | 0 / 0 / 0 | 52,97 / 52,97 / 53,01 | 52,89 | 52,97 |

Uygulama RSS medyanı yaklaşık 9 MiB arttı. Ölçüm düzeneği zaman damgalarını ve aşama sürelerini oturum sonuna kadar aynı süreçte bellekte tutuyor. Bu test tek başına artışın kaynağını bir bellek sızıntısı olarak tanımlamaz. İlk birkaç dakikada otomatik test ve çevrimdışı OCR tekrarları da çalıştı. İşçinin ilk ve son beş dakika RSS medyanı yaklaşık 438 MiB idi. [Ham Edge ölçümü](stage9_results/edge-after.jsonl) · [Kararlılık özeti](stage9_results/endurance-summary.json)

## Otomatik testler ve kararlılık vakaları

Başlangıçta 237 test geçti. Son pytest koşusunda 243 geçti, 0 başarısız, 0 atlandı. İki bağımlılık uyarısı `pkg_resources` kullanımdan kaldırma uyarısı ve Paddle `ccache` bulunamadı uyarısıydı. Gerçek PaddleOCR maskesi, kayıtlı geniş API etiketi sahnesi ve kesilen OCR alt süreci gerçek süreçte test edildi.

| Vaka | Doğrulama yolu |
| --- | --- |
| OCR işçisi beklenmedik kapandı | Test kendi OCR sürecini sonlandırdı. Önceki onay tutuldu, sonraki gönderim yeni süreçle tamamlandı. |
| OCR uzun sürüyor | Bekleyen tek iş testleri ve canlı tarayıcı adımları. Aynı onay tutuldu. Eski iş kimliği yeni nesle kabul edilmedi. |
| MSS hatası ve geçersiz monitör | Kontrollü istisnalar. MSS hatasında önceki onay tutuldu, kaynak geçersizse onay ve önbellek silindi. |
| Boyut, kaynak ve OCR modu | Pytest ve gerçek Edge seçimi. Yeni nesilde önce siyah, ardından yeni tam onay göründü. |
| Pencereyi kapatma, çakışma, işlem sürerken kapanış | Qt testleri ve yerel tarayıcı akışında kapatma/yeniden açma, `0 Hz` ve son onay kontrolü. |
| Özdeş kareler | Kontrollü OCR'sız tekrarlar ile gerçek Edge periyodik tarama ölçümü. |

Uygulama etkin iş sırasında kapanırken işçinin bitmesini bekler. Süresiz kilitlenen bir yerel model için bu aşamada zorla sonlandırma kuralı eklenmedi. Güvenli karenin onaylanması, OCR'ın her hassas metni bulduğunu garanti etmiyor.
