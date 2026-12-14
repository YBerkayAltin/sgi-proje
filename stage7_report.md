# SensitiveScreenGuard Aşama 7 teknik raporu

## İnceleme ve değişiklikler

- `ocr.py` ve `ocr_worker.py` kırpılmış ve ölçeklenmiş OCR sonuçlarını kaynak kareye eşliyor. OCR motorunun boş, eksik veya yanlış bir sonuç döndürmesi ile çalıştırma hatası farklı durumlar. İlki, tespit hattına doğruymuş gibi ulaşabiliyor.
- `sensitive_rules.py` açık TCKN ve kart etiketlerinin ardından en fazla iki `O/I/l/S/B` karakterini karşılık gelen rakama dönüştürüyor. TCKN sağlaması veya Luhn geçerse bulgu şüpheli olarak maskeleniyor. OCR'ın kaynak metni ve koordinatları korunuyor. Seri numarası ve ürün kodu etiketlerinin Türkçe ve İngilizce biçimleri, o alandaki kart ve telefon yanlış alarmlarını azaltıyor.
- `sensitive.py` hizalı üç satırlık pencereleri yalnızca ilk satırında etiket ve değerin başlangıcı bulunan, MOD-97 sağlaması geçerli TR IBAN için kabul ediyor. Maskeye üç satırdaki değer blokları giriyor.
- `safe_frame.py` bölgesel kırpma içinde pikselleri değişmemiş bir eski maske kaynağının veya etiketinin metniyle yeni okuma uyuşmazsa kareyi reddediyor. Eski onaylı kare tutuluyor ve bir sonraki iş tam taramaya dönüyor. Önceki davranış örtüşen herhangi bir OCR kutusunu yeterli kabul edebiliyordu.
- `regional.py` içindeki 48 px başlangıç bağlamı, bilinen OCR bloklarının tamamını kapsamak için gerektiğinde genişliyor. `masking.py` içindeki 12 px kenar payı OCR bloğunun kaynak karedeki kutusuna uygulanıyor. Bu iki pay farklı aşamalarda ölçüldü.
- `robustness.py` sentetik kareleri üretiyor, yerel modelin çıktısını güvenli kare hattından geçiriyor ve ölçümleri JSONL olarak veriyor. `stage7_dataset/` PNG ve anotasyonları, `stage7_results/` ham sayısal sonuçları içeriyor. `README.md` deney komutlarını ve davranış değişikliklerini açıklıyor.

## Veri ve yöntem

Geliştirme ve değerlendirme kümelerinin her birinde 21 kare var. Her küme yedi yazı boyutu (8, 10, 12, 14, 16, 20, 24 px), bir sentetik %150 ölçek örneği ve 13 adımlı bir hareket dizisi içeriyor. Görüntüler 760×410, 900×500 ve 1140×615 boyutlarında. Segoe UI, Consolas, kalın Arial ve Calibri açık, koyu ve düşük kontrastlı yüzeylerde kullanıldı. Düzenler formu, banka ekranını, postayı, elektronik tabloyu, ayarları, kod editörünü ve çok pencereli masaüstünü temsil ediyor. Anotasyonlar her görünür hassas değerin kategorisini, beklenen metnini, durumunu ve satır başına kaynak kutusunu içeriyor. Değerlendirme kümesinde yazı tipi, tema, düzen ve bazı değerler farklı.

Hareket dizisinde sonda ve ortada değişen uzun anahtar, eşit piksel adımı, dikey ve yatay kaydırma, taşıma, yeniden boyutlandırma, sekme değiştirme, pencere açma ve kapatma, yazma ve silme var. IBAN bir, iki ve üç satırda üretiliyor. Bir API etiketi değerden uzak, bir parola kare kenarında kısmen görünür. Seri numarası ve ürün kodu örnekleri beklenen normal metin. Parolalar ve anahtarlar test dizileri, e-posta adreslerinde `.invalid` kullanıldı. Kart, kimlik ve IBAN değerleri yalnızca matematiksel doğrulama için kullanıldı.

OCR tanıma, değerin kutularıyla kesişen OCR metinlerinde boşluklar ve harf büyüklüğü göz ardı edilerek ölçüldü. Tespitte geçersiz durum dışındaki bulgular kategori ve beklenen kutu piksellerinin en az %80'iyle örtüşme üzerinden bire bir eşleştirildi. Eşleşmeyen bulgu FP, eşleşmeyen anotasyon FN sayıldı. Sınıflandırma durumu ayrıca karşılaştırıldı. Bir değer ancak beklenen bütün kutuların her pikseli saf siyahsa tamamen maskelenmiş sayıldı. Fazla maskelenen alan, hassas kutuların dışındaki siyah piksellerin kare alanına oranı. Normal yazı kaybı, çizilen normal glif piksellerinin maskelenmiş oranı.

PaddleOCR CPU modeli her deneyde ısıtıldı. Tam tarama ve bölgesel tarama aynı hareket piksellerini kullandı. Kareler sırayla, önceki iş bittikten sonra sunuldu. Uçtan uca süre sentetik karenin hazır olmasından güvenli kare onayına kadar, hazırlama süresi OCR işçisinin bitişinden onaya kadar ölçüldü. Yenilenme aralığı ardışık onayların farkı. CPU yüzdesi ana süreç ve işçinin bir çekirdeğe göre toplamı, RAM bu süreçlerin örneklenen toplam tepe RSS değeri. Zamanlar canlı MSS yakalama, Qt çizimi ve ağ aktarımını kapsamıyor. Hızlı kare akışı ve pencere çakışması davranışları kontrollü otomatik testlerle denetlendi.

## Güvenlik ve regresyon testleri

Değişiklik öncesi 201 test, son koşuda 226 test geçti. İki bağımlılık uyarısı kaydedildi. Yeni kontrollü testlerde dört karakter düzeltmesi, dört açık ürün veya seri etiketi, üç satırlık IBAN ve değişmeyen blokta çelişen OCR okuması düzeltme öncesinde başarısız oldu. `tests/test_robustness.py` ayrıca görünür kalabilen boş veya geçersiz OCR sonuçlarını, uzak etiketi, kırpma sınırını, beklerken gelen ikinci kareyi, üç ayrı değişim bölgesini, taşınan maskeyi, 32 eşzamanlı değeri ve taşan ya da dar OCR kutularını kapsıyor. `tests/test_ocr_integration.py` gerçek PaddleOCR ile başlangıçtaki tam taramayı, son ek değişiminde bölgesel taramayı ve çıkışın piksel düzeyinde maskelenmesini denetliyor. Aşama 3 regresyonundaki üç satırlık IBAN artık tespit edildiği için beklenen sayaç güncellendi.

Mevcut `test_regional.py`, `test_safe_frame.py`, `test_capture_session.py` ve `test_gui.py` ham kare geçişi, OCR hatası, eski iş kimliği, yanlış bölge ve bölge dışı değişim, monitör ve çözünürlük değişimi, eşit piksellerde OCR atlama, gri değeri aynı farklı BGR, periyodik tam tarama, maske birleştirme, hızlı sıra ve pencere çakışması kontrollerini çalıştırıyor. Yeni uyuşmazlık testi eski onaylı görüntünün aynı nesne olarak korunduğunu ve sonraki tam taramada maskenin bulunduğunu doğruluyor.

## Tespit ve maskeleme sonuçları

`dev` geliştirme, `eval` değerlendirme kümesi. OCR tanıma ve tam kapsama sütunları örnek sayısı, P/R/F1 sütunu yüzde. Önceki ve sonraki çalışmalarda aynı sentetik pikseller kullanıldı.

| Seri | FP önce → sonra | FN önce → sonra | Precision / Recall / F1 önce → sonra (%) | OCR tanıma önce → sonra | Tam maske önce → sonra |
| --- | --- | --- | --- | --- | --- |
| dev yazı boyutları ve DPI | 16 → 0 | 0 → 0 | 60,0 / 100 / 75,0 → 100 / 100 / 100 | 23 → 23 / 24 | 24 → 24 / 24 |
| dev hareket, tam | 0 → 0 | 3 → 1 | 100 / 92,7 / 96,2 → 100 / 97,6 / 98,8 | 40 → 40 / 41 | 38 → 40 / 41 |
| dev hareket, bölgesel | 0 → 0 | 3 → 1 | 100 / 92,7 / 96,2 → 100 / 97,6 / 98,8 | 40 → 40 / 41 | 38 → 40 / 41 |
| eval yazı boyutları ve DPI | 14 → 1 | 0 → 0 | 63,2 / 100 / 77,4 → 96,0 / 100 / 98,0 | 21 → 21 / 24 | 24 → 24 / 24 |
| eval hareket, tam | 0 → 0 | 3 → 1 | 100 / 92,7 / 96,2 → 100 / 97,6 / 98,8 | 40 → 40 / 41 | 38 → 40 / 41 |
| eval hareket, bölgesel | 0 → 0 | 4 → 1 | 100 / 90,2 / 94,9 → 100 / 97,6 / 98,8 | 39 → 40 / 41 | 37 → 40 / 41 |

Yazı boyutları ve hareket örnekleri birlikte her kümede 65 değer içeriyor. Son durumda her iki kümede de 64 değer tamamen kapandı. Eşleşen tespitlerin doğrulama durumları anotasyonla aynıydı. Karakter düzeltme vakaları kontrollü OCR girişlerinde düzeldi. Bunlar gerçek modelin yazı boyutu sonuçlarına ek pozitif örnek olarak sayılmadı.

### Kategori bazında sonuçlar

Tablo P/R/F1 yüzdelerini gösteriyor. Her sütunda sekiz yazı boyutu/DPI karesi ile 13 hareket karesi birer kez sayıldı. Bölgesel sütunların yazı boyutu/DPI kareleri de tam tarandı.

| Kategori | dev önce tam | dev sonra tam | dev sonra bölgesel | eval önce tam | eval sonra tam | eval sonra bölgesel |
| --- | --- | --- | --- | --- | --- | --- |
| TCKN | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Kart | 33,3 / 100 / 50,0 | 100 / 100 / 100 | 100 / 100 / 100 | 27,3 / 100 / 42,9 | 100 / 100 / 100 | 100 / 100 / 100 |
| IBAN | 100 / 88,2 / 93,8 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 87,5 / 93,3 | 100 / 100 / 100 | 100 / 100 / 100 |
| E-posta | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Telefon | 33,3 / 100 / 50,0 | 100 / 100 / 100 | 100 / 100 / 100 | 45,5 / 100 / 62,5 | 83,3 / 100 / 90,9 | 83,3 / 100 / 90,9 |
| Parola | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| API anahtarı | 100 / 93,3 / 96,6 | 100 / 93,3 / 96,6 | 100 / 93,3 / 96,6 | 100 / 93,3 / 96,6 | 100 / 93,3 / 96,6 | 100 / 93,3 / 96,6 |

Başlangıçta bölgesel tarama değerlendirme kümesindeki IBAN için 13/16 yakaladı. Tam tarama 14/16 yakaladı. İki yöntemde de hizalı üç satırdan gelen iki IBAN kaçtı. Bölgesel taramada API alanı silinirken değişmemiş bir IBAN daha hatalı okundu. Son çalışmada bu bölgesel sonuç reddedildi ve `eval-clear` aynı karedeki iki hassas alanı tam taramayla kapattı. Bu vaka ilk değerlendirme ölçümünde görüldü ve genel önbellek davranışı ayrıca kontrollü bir regresyonla yeniden üretildi.

Uzak API etiketi iki kümede de okunduğu halde değerle eşleştirilemedi. `eval-font-10` içinde ürün kodu bir telefon yanlış alarmı üretti. `dev-font-10` IBAN'ı ve değerlendirme yazı örneklerindeki iki e-posta ile bir telefon, tam metin tanıma ölçütünü karşılamadığı halde doğru kategori ve tam maske aldı. Yeniden boyutlandırma karesinde de kısmen görünür parolanın görünen kutusu tamamen kapandı.

### Normal yazı kaybı

| Seri | Hassas kutu dışındaki siyah alan (%) önce → sonra | Maskelenen normal glif pikselleri (%) önce → sonra |
| --- | --- | --- |
| dev yazı boyutları ve DPI | 13,6 → 7,4 | 72,1 → 18,5 |
| dev hareket, tam | 14,6 → 16,3 | 39,8 → 43,0 |
| dev hareket, bölgesel | 14,3 → 16,0 | 36,1 → 39,2 |
| eval yazı boyutları ve DPI | 12,9 → 7,6 | 67,2 → 19,6 |
| eval hareket, tam | 10,1 → 11,1 | 24,2 → 26,0 |
| eval hareket, bölgesel | 9,8 → 11,1 | 23,4 → 26,0 |

Seri ve ürün kodu yanlış alarmları azaldığında yazı boyutu sahnelerinde normal yazı kaybı düştü. Hareket sahnelerinde yeniden bulunan IBAN'ların çok satırlı ve daha geniş maskeleri normal piksellerin daha büyük bölümüne ulaştı.

## İşlem süresi ve kaynak kullanımı

Süreler aritmetik ortalama ve milisaniye, RAM MiB. İşler sütunu tam ve bölgesel OCR işlerini içeriyor. Bu dizilerde her iş tek model çağrısı yaptı. Son bölgesel değerlendirme dizisine bir tam kurtarma taraması eklendi. Eşit piksel adımı her iki bölgesel dizide bir OCR işini önledi.

| Sürüm | Seri | Tam + bölgesel iş | Tam OCR | Bölgesel OCR | Uçtan uca | Onay aralığı | Hazırlama | CPU % | Tepe RAM |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Önce | dev yazı boyutu | 8 + 0 | 3763 | — | 3789 | 4040 | 14,0 | 252,1 | 597,4 |
| Önce | dev hareket, tam | 13 + 0 | 2836 | — | 2855 | 2829 | 8,1 | 247,4 | 476,2 |
| Önce | dev hareket, bölgesel | 8 + 4 | 3573 | 2358 | 3194 | 3219 | 12,4 | 243,6 | 479,5 |
| Önce | eval yazı boyutu | 8 + 0 | 4191 | — | 4212 | 3925 | 9,7 | 244,4 | 600,0 |
| Önce | eval hareket, tam | 13 + 0 | 3657 | — | 3681 | 3677 | 11,7 | 241,0 | 482,2 |
| Önce | eval hareket, bölgesel | 8 + 4 | 3620 | 3722 | 3681 | 3689 | 13,7 | 241,0 | 482,9 |
| Sonra | dev yazı boyutu | 8 + 0 | 2323 | — | 2346 | 2395 | 12,1 | 250,5 | 596,8 |
| Sonra | dev hareket, tam | 13 + 0 | 2790 | — | 2815 | 2794 | 13,2 | 246,4 | 478,1 |
| Sonra | dev hareket, bölgesel | 8 + 4 | 2126 | 1405 | 1911 | 1916 | 13,6 | 253,4 | 481,2 |
| Sonra | eval yazı boyutu | 8 + 0 | 2567 | — | 2592 | 2410 | 15,1 | 251,2 | 603,3 |
| Sonra | eval hareket, tam | 13 + 0 | 2184 | — | 2206 | 2199 | 12,0 | 252,0 | 498,6 |
| Sonra | eval hareket, bölgesel | 9 + 4 | 2152 | 2192 | 2369 | 2370 | 9,9 | 254,0 | 484,3 |

Son geliştirme koşusunda bölgesel mod onaya kadar ortalama süreyi %32 düşürdü. Değerlendirme koşusunda süre %7,4 arttı. Dört kırpma denemesini yalnızca tam moddaki karşılıklarıyla karşılaştırınca OCR ortalaması geliştirmede 2579 → 1405 ms, değerlendirmede 2157 → 2192 ms oldu. `eval-clear` içindeki bölgesel deneme ve kurtarma birlikte 3681 ms sürdü. İki zaman ölçüm grubunda aynı tam tarama işlerinin süreleri değiştiği için önce-sonra süre farkları doğruluk düzeltmelerinin performans kazanımı olarak yorumlanmadı.

## Bağlam ve maske payı duyarlılığı

Geliştirme hareket dizisinin ilk yedi adımında 24, 48 ve 80 px başlangıç bağlamının tümü 21/21 değeri kapattı. Her ayarda dört tam, iki bölgesel iş ve bir eşit kare atlama oldu. Ortalama uçtan uca süreler sırasıyla 1854, 1895 ve 2173 ms. Bu alt kümede 80 px ek kapsama getirmedi. Bilinen bloklara göre genişleme ve belirsiz kapsamda tam tarama davranışı, 48 px varsayılanıyla kullanılıyor.

| Kenar payı | Tam kapatılan değer | Hassas kutu dışındaki siyah alan (%) | Maskelenen normal glif pikselleri (%) |
| --- | --- | --- | --- |
| 0 px | 23/24 | 2,2 | 17,1 |
| 12 px | 24/24 | 7,4 | 18,5 |
| 20 px | 24/24 | 13,1 | 24,4 |

12 px, 0 px'te kalan bir örneği kapattı. 20 px aynı kapsamda daha fazla normal metni örttüğü için 12 px varsayılanı kullanılıyor. Tablo tam taranan geliştirme yazı boyutu ve DPI karelerini içeriyor.

### Yazı boyutu ve OCR girdi ölçeği

Satırlarda üçer hassas değer var. Tanıma sütunları özgün kaynak ölçüsünde yapılan 1× OCR ile model girdisini 1,5× büyüten çalışmanın karşılaştırması. Kapsama sütununda iki koşul da 12 px maske payını kullanıyor.

| Kaynak yazı | dev tanıma 1× → 1,5× | eval tanıma 1× → 1,5× | dev tam maske 1× → 1,5× | eval tam maske 1× → 1,5× |
| --- | --- | --- | --- | --- |
| 8 px | 3 → 3 | 2 → 1 | 3 → 3 | 3 → 3 |
| 10 px | 2 → 3 | 3 → 3 | 3 → 3 | 3 → 3 |
| 12 px | 3 → 3 | 3 → 3 | 3 → 3 | 3 → 3 |
| 14 px | 3 → 3 | 3 → 3 | 3 → 3 | 3 → 3 |
| 16 px | 3 → 3 | 3 → 3 | 3 → 3 | 3 → 3 |
| 20 px | 3 → 3 | 3 → 3 | 3 → 2 | 3 → 3 |
| 24 px | 3 → 3 | 3 → 2 | 3 → 3 | 3 → 3 |
| Sentetik %150 DPI | 3 → 3 | 1 → 1 | 3 → 3 | 3 → 3 |
| Toplam | 23 → 24 | 21 → 19 | 24 → 23 | 24 → 24 |

1,5× çalışmasında düşük kontrastlı 20 px geliştirme karesinde bir parola değeri okunduğu halde algılanamadı. Değerlendirmede fazladan bir yanlış alarm oluştu. Ortalama OCR süresi geliştirmede 2323 → 4469 ms, değerlendirmede 2567 → 2820 ms ölçüldü. Bu koşullarda varsayılan OCR girdi ölçeği 1× olarak kaldı. Sentetik DPI satırı ekrana çizilmiş piksellerin ölçeklenmesini temsil ediyor. Windows görüntü ayarı ayrı bir ölçüm konusu.

## Sınırlar ve takip çalışması

Boş OCR sonucu veya sağlaması geçmeyen bir okuma, gerçek hassas içerik görünürken de başarılı iş olarak tamamlanabiliyor. Bölgesel kapsam ve kaynak kontrolleri, OCR modelinin bu tür sessiz hatalarını tek başına ayırt edemiyor. Yeni uyuşmazlık kontrolü daha önce maskelenmiş, pikselleri değişmeyen bloklarda devreye giriyor. Tam tarama da yanlış okuyabilir. `--mask-invalid` mevcut bir seçenek ve yalnızca motorun geçersiz aday olarak döndürdüğü içeriğe etki ediyor.

Kısmi ekran kenarı örneğinin maskelenmesi tüm kırpılmış değerlerin yakalanacağını göstermez. Etiketsiz veya uzak etiketli genel parola ve API değerleri, telefon ve IBAN'daki karakter karışıklıkları, dört ve daha fazla satır ve biçimce hassas sayıya benzeyen etiketsiz kodlar açık riskler. 12 px, her kutu sapmasını karşılamaz. Kontrollü %150 ve 1140×615 örneğinde 13 px yatay ve 14 px dikey eksik kutu 12 px ile tam kapanmadı. Birleşen maskeler yakındaki normal pikselleri de kapattı.

Bir sonraki aşamada düşük kontrast ve gerçek Windows DPI ayarlarıyla yeni bir değerlendirme kümesi yararlı olur. Canlı MSS ve Qt çizim zamanlamasıyla yerel sızıntı karesi sayısı, önceki görüntünün tutulma süresi ve daha büyük yakalama boyutları ölçülebilir. Uzak etiketler için sütun veya alan yapısı ve geometrik güveni düşük kutular için seçici yeniden OCR ayrı deneylerle değerlendirilebilir.
