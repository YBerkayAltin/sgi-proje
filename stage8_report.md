# SensitiveScreenGuard Aşama 8 teknik raporu

## API anahtarı kök nedeni ve düzeltme

Kayıtlı `eval-tab.png` karesinde yerel PaddleOCR etiketi `(21, 82, 83, 28)`, değeri `(214, 84, 238, 25)` kutusunda okudu. Güven skorları yaklaşık 0,997 ve 1,000. Yatay boşluk 110 px, genel satır birleştirme sınırı ise 56 px idi. Kutular ayrı yazı gruplarına ayrıldı. Sıralama soldan sağa doğruydu ve iki metin aynı satırdaydı. Metinler kontrollü olarak aynı aday penceresine verildiğinde eski değer kuralı şüpheli eşleşme üretti. Tam OCR ile de tekrarlanan hata aday penceresi oluşturulmadan önce gerçekleşti. Bu örnekte maskeleme aşamasına koordinat ulaşmadı.

Düzeltme yalnızca `API key` veya `API token` ifadesini `:` ya da `=` ile bitiren ayrı etiket bloğundan hemen sağındaki, dikey olarak hizalı komşu bloğa bakıyor. Boşluk en fazla 160 px ve küçük kutu yüksekliğinin altı katı. Değer tek parça olmalı, mevcut anahtar karakter kuralını sağlamalı, harf ve rakam içermeli. Değer bloğu maskeleniyor ve ayrı etiketin koordinatı kaynak ilişkisi için saklanıyor. Bulgu şüpheli sayılıyor. Bilinen GitHub/AWS önek ve biçimleri, mevcut biçimsel aday sınıfını kullanıyor. Yeni test eski OCR kutularını ters sırada veriyor ve yalnızca ilgili değer kutusunun siyahla kapandığını doğruluyor. Ara etiket, serbest metin, harfsiz değer ve genel yetkilendirme etiketi örnekleri kapsam genişletmesini tetiklemedi.

## Üç satırlı IBAN regresyonu

Aşama 3 sentetik sayacındaki `TP=3, FN=1` beklentisi, Aşama 7 üç satır desteğiyle `TP=4, FN=0` oldu. Önceki motor en fazla iki satır birleştirdiği için mevcut anotasyondaki IBAN'ın üçüncü parçası eşleşmeye girmiyordu. Aşama 8 canlı testinden bağımsız yeni pytest örneğinde farklı sağlayıcı ve hesap bileşenleriyle üretilmiş, harf içeren bir sentetik IBAN kullanıldı. Sağlaması geçerli örnek üç kaynağı da bağlayan tek doğrulanmış bulgu üretti ve maske tüm kutuları kapattı. Son karakteri değiştirilen örneğin sağlaması geçmedi ve varsayılan politikada maske oluşmadı. Eski testin beklentisi bu aşamada düzenlenmedi.

## Veri, ölçüm ve kod

- `sensitive.py` ve `sensitive_rules.py` dar bağlam kuralını uygular. `gui.py` sabit kare uyarısını ve OCR kapsam sınırını kontrol penceresinde gösterir.
- `tests/test_robustness.py` API regresyonu ve bağımsız IBAN vakalarını, `tests/test_gui.py` siyah başlangıç ve sabit kare bildirimini denetler.
- `robustness.py` tam, kısmi ve sıfır maske kapsamını ayrı sayar. `stage8_benchmark.py` eski PNG ve anotasyonları doğrulayarak yeniden çalıştırır ve yeni veri kümesini üretir. `stage8_dataset/` sekiz geliştirme ve sekiz değerlendirme karesinden oluşuyor. Her kümede 71 anotasyon var. Değerlendirme boyutları, yazı tipi, yerleşimi ve sentetik anahtar dizileri geliştirme kümesinden farklı.
- `stage8_desktop.py`, `stage8_browser.mjs` ve `stage8_window_probe.html` canlı MSS yakalamasını, PySide6 çizimini ve Chromium pencere akışını ölçer. `stage8_results/` yalnızca sayısal sonuçları içerir. `README.md` komutlar ve kapsam sınırlarıyla güncellendi.

Tespit ölçümü Aşama 7'deki kategori ve en az %80 kutu örtüşmesi eşlemesini kullanıyor. Tam maske için değerin her kaynak kutusundaki bütün piksellerin siyah olması gerekiyor. Kısmi maske yalnızca bazı piksellerin siyah olduğu durum. Maske kutusu dışındaki siyah alan kare alanına oranlandı. Bölgesel ölçümde kırpma kararı, değişen piksel sayısı, gerçek model girdi alanı, model çağrı sayısı, OCR ve onay süreleri kaydedildi. Dev ve ayrı eval dizileri aynı eşiklerle test edildi. Yeni eval dizisinde `large` adımında tema zaten koyu olduğu için ikinci bir eşit kare oluştu. Büyük değişimler Aşama 7 hareket dizilerinde ve yeni dev dizisinde de yer alıyor.

## Aşama 7 karelerinde tekrar

| Seri | Tam maske önce → sonra | Kısmi, sonra | Açık kalan, önce → sonra | FP önce → sonra | Precision / Recall / F1 sonra (%) | Gereksiz alan önce → sonra (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Dev yazı ve DPI | 24/24 → 24/24 | 0 | 0 → 0 | 0 → 0 | 100 / 100 / 100 | 7,4 → 7,4 |
| Dev hareket, tam | 40/41 → 41/41 | 0 | 1 → 0 | 0 → 0 | 100 / 100 / 100 | 16,3 → 16,6 |
| Dev hareket, bölgesel | 40/41 → 41/41 | 0 | 1 → 0 | 0 → 0 | 100 / 100 / 100 | 16,0 → 16,3 |
| Eval yazı ve DPI | 24/24 → 24/24 | 0 | 0 → 0 | 1 → 1 | 96,0 / 100 / 98,0 | 7,6 → 7,6 |
| Eval hareket, tam | 40/41 → 41/41 | 0 | 1 → 0 | 0 → 0 | 100 / 100 / 100 | 11,1 → 11,3 |
| Eval hareket, bölgesel | 40/41 → 41/41 | 0 | 1 → 0 | 0 → 0 | 100 / 100 / 100 | 11,1 → 11,4 |

Her hareket dizisindeki tek açık değer, aynı satırda ayrı blokta duran API anahtarıydı. Başlangıç tekrarı 40/41 sonucunu iki modda da verdi. Bölgesel değerlendirmedeki IBAN uyuşmazlığı önce ve sonra bir tam kurtarma taramasıyla tamamlandı. Değerlendirme yazı dizisindeki eski telefon yanlış alarmı devam etti.

## Yeni sentetik kareler

| Seri | Tam maske önce → sonra | Kısmi önce → sonra | Açık kalan önce → sonra | FP önce → sonra | Precision / Recall / F1 önce → sonra (%) | Gereksiz alan önce → sonra (%) |
| --- | --- | --- | --- | --- | --- | --- |
| Dev, tam | 70/71 → 71/71 | 0 → 0 | 1 → 0 | 0 → 0 | 100 / 98,6 / 99,3 → 100 / 100 / 100 | 27,3 → 28,1 |
| Dev, bölgesel | 70/71 → 71/71 | 0 → 0 | 1 → 0 | 0 → 0 | 100 / 98,6 / 99,3 → 100 / 100 / 100 | 27,1 → 27,8 |
| Eval, tam | 70/71 → 71/71 | 0 → 0 | 1 → 0 | 0 → 0 | 100 / 98,6 / 99,3 → 100 / 100 / 100 | 16,7 → 16,8 |
| Eval, bölgesel | 70/71 → 71/71 | 0 → 0 | 1 → 0 | 0 → 0 | 100 / 98,6 / 99,3 → 100 / 100 / 100 | 16,5 → 16,6 |

Yeni dev ve eval için kategori ölçümleri aşağıda. Tam ve bölgesel modda eşleşme sayıları aynı. Aşama 7 hareket ölçümünde API anahtarı satırı yine 14/15'ten 15/15'e çıktı. Aşama 7 değerlendirme yazı ve hareket kareleri bir arada sayıldığında telefon için 5 TP ve 1 FP vardı. Telefon P/R/F1 değerleri %83,3/%100/%90,9 oldu. Aşama 7'de diğer kategorilerde son ölçümde FP ya da FN oluşmadı.

| Kategori | Dev TP/FP/FN | Dev P/R/F1 (%) | Eval TP/FP/FN | Eval P/R/F1 (%) |
| --- | --- | --- | --- | --- |
| TCKN | 8/0/0 | 100 / 100 / 100 | 8/0/0 | 100 / 100 / 100 |
| Kart | 8/0/0 | 100 / 100 / 100 | 8/0/0 | 100 / 100 / 100 |
| IBAN | 8/0/0 | 100 / 100 / 100 | 8/0/0 | 100 / 100 / 100 |
| E-posta | 8/0/0 | 100 / 100 / 100 | 8/0/0 | 100 / 100 / 100 |
| Telefon | 8/0/0 | 100 / 100 / 100 | 8/0/0 | 100 / 100 / 100 |
| Parola | 16/0/0 | 100 / 100 / 100 | 16/0/0 | 100 / 100 / 100 |
| API anahtarı | 15/0/0 | 100 / 100 / 100 | 15/0/0 | 100 / 100 / 100 |

## Bölgesel ve tam OCR performansı

Süreler aritmetik ortalama ve milisaniye. Uçtan uca süre, sentetik görüntünün hazır olmasından onaya kadar. Eşit kareler yeni onay sayılmadı. İlk model yükleme süresi bu tabloya dahil değil. CPU yüzdesi ana süreç ve OCR işçisi için bir mantıksal çekirdek üzerinden, RAM örneklenen toplam tepe RSS üzerinden hesaplandı. Önce-sonra saat süreleri değişen sistem yükünden etkilenebilir.

| Seri | Tam + bölgesel iş | Model çağrısı | Tam OCR ms | Bölgesel OCR ms | Onay ms | Onay aralığı ms | CPU % | RAM MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Aşama 7 tekrar dev tam | 13 + 0 | 13 | 2360 | — | 2381 | 2402 | 247,3 | 476,7 |
| Aşama 7 tekrar dev bölgesel | 8 + 4 | 12 | 2558 | 1692 | 2289 | 2290 | 247,5 | 478,0 |
| Aşama 7 tekrar eval tam | 13 + 0 | 13 | 2522 | — | 2541 | 2539 | 245,2 | 480,3 |
| Aşama 7 tekrar eval bölgesel | 9 + 4 | 13 | 2485 | 2541 | 2732 | 2737 | 244,4 | 482,3 |
| Aşama 8 eski dev tam | 13 + 0 | 13 | 2075 | — | 2094 | 2121 | 249,3 | 477,8 |
| Aşama 8 eski dev bölgesel | 8 + 4 | 12 | 2463 | 1572 | 2191 | 2215 | 254,5 | 480,1 |
| Aşama 8 eski eval tam | 13 + 0 | 13 | 2171 | — | 2190 | 2196 | 249,8 | 492,2 |
| Aşama 8 eski eval bölgesel | 9 + 4 | 13 | 2142 | 2226 | 2373 | 2383 | 250,3 | 485,7 |
| Aşama 8 yeni dev tam | 8 + 0 | 8 | 4956 | — | 4984 | 5223 | 247,5 | 518,0 |
| Aşama 8 yeni dev bölgesel | 3 + 4 | 8 | 5934 | 1831 | 3619 | 3310 | 249,1 | 520,2 |
| Aşama 8 yeni eval tam | 8 + 0 | 8 | 6184 | — | 6209 | 6271 | 248,3 | 554,0 |
| Aşama 8 yeni eval bölgesel | 1 + 5 | 9 | 6068 | 2179 | 2859 | 2273 | 249,7 | 552,0 |

Eski eval dizisinde bölgesel çalışma, Aşama 8'de ortalama onayı %8,3 geciktirdi. Tek kırpmanın OCR süresi tam taramaya yakın kaldı ve bir önbellek uyuşmazlığı tam kurtarma taraması gerektirdi. Yeni eval alanı 592.800 px. 470 pikselin değiştiği bir adımda bağlam ve bilinen bloklar iki kırpmanın toplamını 91.745 px'e çıkardı. İki çağrı 1752 ms sürdü. Ayrı etiket adımında 5004 değişen piksel üç kırpmada 175.684 model girdi pikseline ve 4520 ms'ye ulaştı. Yeni dev dizisindeki 452.648 değişen piksel doğrudan tam taramaya döndü. Yeni eval bölgesel planlama, piksel karşılaştırması ve kutu birleştirmesi dahil bu örneklerde yaklaşık 2,8–5,4 ms sürdü. Tarama sonrası güvenli kare hazırlama ortalamaları dizilere göre 8,4–16,1 ms aralığındaydı.

Dev dizisinde bölge üst sınırını 1'e indirince model çağrısı 8'den 7'ye, eval dizisinde 9'dan 6'ya düştü. Onay süresi sırasıyla 3619 → 4165 ms ve 2859 → 3476 ms oldu. İki ayar da 71/71 değeri kapattı. Dev'de iki küçük kırpma için zorunlu tam tarama 1851 ms yerine 5669 ms sürdü. Yeni eval'de üç kırpma için tam tarama bir adımda daha kısa olsa da dizi ortalaması arttı. Bu ölçümlerle 48 px bağlam, %40 alan ve sekiz bölge varsayılanları kullanıldı.

## Windows pencere paylaşımı

Windows oturumunda 2112×1320 tek monitör, Qt'nin ölçtüğü 1,198 fiziksel piksel ölçeği ve 760×410 sentetik yakalama bölgesi kullanıldı. Chrome `158.0.8127.36`, uygulamanın gerçek `ShareWindow` penceresini `getDisplayMedia()` üzerinden yakaladı. Yerel test sayfası akışın yüzey türünü `window` olarak doğruladı. İki renkli referans işareti, yeniden boyutlandırma ve kenar boşluklarında görüntüdeki kaynak kutularını tarayıcı pikseline yeniden eşledi. Yerel Qt karesi saf siyah piksellerle değerlendirildi. Tarayıcıda renk kodlaması ve örnekleme için siyahlık eşiği kullanıldı. Test düzeneği, sahneyle piksel düzeyinde eşleşmeyen MSS okumalarını OCR'a vermedi. Chromium test bayrağı, yalnızca benzersiz isimli sentetik hedefi seçti. [Chromium pencere yakalama seçicisi](https://chromium.googlesource.com/chromium/src/+/24d1b3ee5c394d4f5d5adaaa4ce1c262fff90af5)

| Senaryo | Chrome'daki gözlem |
| --- | --- |
| İlk açılış ve ilk OCR | Video merkezinin tamamı siyahtı. İlk onayla 3/3 değer kapandı. |
| Yeni içerik ve bekleyen OCR | Bekleyen işte eski onay ve eski maske pikselleri korundu. Yeni değerin eklendiği sahnede 4/4 değer kapandı. |
| Yeniden boyutlandırma | Video 1002×600'den 852×600'e geçti. İki referans işareti ve maskeler yeniden konumlandı. |
| F11 ve Esc | 2112×1320 video karesi ve iki tam maske gözlendi. Tek monitörde F11, kaynakla kesişti ve yakalama durdu. Esc ile akış yeniden çalıştı. |
| Pencereyi yakalama alanına taşıma | En az 1,51 sn boyunca aynı onay tutuldu ve yeni OCR başlatılmadı. Kontrol penceresinde sabit kare bildirimi ve 0 Hz göründü. |
| Kapatıp yeniden açma | Eski video akışı `ended` oldu. Yeniden pencere seçildiğinde son onaylı maskeler görüldü. |
| OCR hata enjeksiyonu | Bir işçi yanıtına `prediction` hatası eklendi. Önceki onay ve video maskeleri korundu. |
| Kaynak ve yakalama çözünürlüğü | Sentetik kaynak 760×410'dan 740×390'a geçirildi. Chrome koşusunda durdurup yeniden başlatma sırasında siyah geçiş ve yeni 3/3 maske gözlendi. |
| Değişmeyen ekran | 36,21 sn içinde bir periyodik OCR ve bir yeni onay kaydedildi. Eski görüntünün tekrar çizimleri sayılmadı. |
| Uygulamayı kapatma | Paylaşım penceresi ve yakalama işçisi kapandı. Tarayıcı akışı `ended` oldu. |

Kaynak, yazma, kaydırma, sekme ve taşıma durumlarını çizerek değiştiren bir PySide6 penceresiydi. Uygulamanın MSS yakalaması, OCR işçisi, güvenli kare yöneticisi ve Qt paylaşım penceresi normal çalışma yolundan geçti. Aşağıdaki FPS değerleri uygulamanın ölçtüğü yakalama hızıdır. Chrome akışının değişmeyen görüntüyü tekrar okuması onay sayılmadı. Sağdaki CPU ve RAM, uygulama, OCR işçisi ve test tarayıcısı dahil ölçüldü.

| Chrome sahnesi | Yakalama FPS | OCR çağrısı | Olay → onay ms | Onay → Qt çizimi ms | Tam / kısmi / açık | CPU % | Tepe RAM MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| İlk açılış | 1,15 | 2 | 16482 | 80,4 | 3 / 0 / 0 | 117,3 | 1418,4 |
| Yazma | 1,19 | 1 | 4263 | 73,6 | 3 / 0 / 0 | 99,1 | 1340,4 |
| Dikey kaydırma | 1,17 | 1 | 4466 | 13,7 | 3 / 0 / 0 | 121,3 | 1360,2 |
| Sekme değiştirme | 1,21 | 1 | 5106 | 2,8 | 4 / 0 / 0 | 129,7 | 1421,3 |
| Taşıma | 1,21 | 1 | 5015 | 2,7 | 3 / 0 / 0 | 126,2 | 1308,5 |
| Yeni değer ekleme | 1,21 | 1 | 4962 | 2,5 | 4 / 0 / 0 | 126,7 | 1316,1 |
| Değer silme | 1,21 | 1 | 3951 | 15,0 | 2 / 0 / 0 | 116,1 | 1306,8 |
| Yeni kaynak boyutu | 1,17 | 1 | 4823 | 11,3 | 3 / 0 / 0 | 114,0 | 1470,7 |

Bu oturumda kararlı ekranın son örneklenen yakalama hızı 0,56 FPS idi. İlk onaya kadar geçen süre model yüklemeyi ve ilk başarılı kareye kadar olan beklemeyi içeriyor. Onay → Qt çizimi sütunu tarayıcıya veya ağ üzerinden alıcıya aktarım gecikmesini içermiyor. Video pikselleri aşama kontrol noktalarında incelendi. İki uyuşmayan MSS okuması, test kaynağıyla eşleşmediği için OCR'dan önce elendi.

Edge `157.0.4341.60` aynı yerel pencere akışını doğruladı. Uygulama çalışırken kaynak seçimi 760×410'dan 740×390'a değişti. Video siyaha geçti ve yeni onayda üç alan kapandı. Bu geçişte ilk yeni karenin yakalanmasından onaya 4351 ms ve onaydan Qt çizimine 34 ms ölçüldü. Değer silme adımında önceki anahtar kutusunun tarayıcıda siyah piksel oranı sıfıra indi. 852×600 yeniden boyutlandırma, F11, çakışma, önceki onayı koruyan OCR hatası ve pencereyi yeniden açma da akışta doğrulandı. Ayrı monitör takma ve Windows ekran ayarını değiştirme işlemleri canlı koşuya dahil edilmedi. İlk komut oturumunda tarayıcı GPU alt süreçleri çöktü. Başarılı pencere denemeleri normal Windows oturumunda geçici profillerle yürütüldü.

Edge'de 36,11 sn'lik sabit ekranda bir periyodik OCR işi ve bir onay kaydedildi. Onay aralığı 34,65 sn, yenilenen karenin yakalamadan onaya süresi 5033 ms, son yakalama hızı 0,64 FPS idi. Bu aralıkta CPU %26,3 ve tepe RSS 1343 MiB ölçüldü. Kapanışta Edge akışı `ended` oldu. [Chrome ölçümleri](stage8_results/chrome.jsonl) · [Edge ölçümleri](stage8_results/edge.jsonl)

## İstemciler için manuel kontrol listesi

Discord, Zoom ve Teams bu oturumda kullanılabilir istemci olarak bulunmadı. Aşağıdaki adımlar kurulu bir istemcide yalnızca sentetik bir kaynakla uygulanabilir.

1. SensitiveScreenGuard'ı `main.py --gui --region 0 0 760 410` ile açın. Bu koordinatlarda yalnızca sentetik bir pencere bulunsun. Paylaşılabilir görüntü penceresini yakalama alanının dışında tutun.
2. İstemcinin pencere seçicisinde **SensitiveScreenGuard - Paylaşılabilir Görüntü** başlığını seçin. Discord'da uygulama penceresini, Zoom'da paylaşılacak pencereyi, Teams'te **Pencere** seçeneğini kullanın. Alıcı önizlemesinde başlığı ve siyah başlangıcı kontrol edin.
3. Yakalamayı başlatın. İlk onaydan sonra sentetik bir etiketli değer ekleyin, değiştirin ve silin. OCR süresince önceki kareyi, sonraki onayda yeni maskeyi alıcı önizlemesinde kontrol edin.
4. Paylaşım penceresini yeniden boyutlandırın ve F11 kullanın. Pencereyi yakalama alanına sürükleyin. Kontrol ekranında duraklatma ve sabit kare bildirimi ile 0 Hz görünmeli. Pencereyi tekrar dışarı alın ve sonraki güvenli onayı kontrol edin.
5. Paylaşım penceresini kapatıp yeniden açın. İstemci akışı bitirdiyse yeni pencereyi yeniden seçin. Kaynak veya yakalama çözünürlüğünü değiştirip siyah geçişi gözlemleyin. Uygulamayı kapatıp alıcı akışının da sonlandığını doğrulayın.
6. Aynı sentetik ekranı en az 60 saniye bekletin. Periyodik tam tarama ve onay zamanlarını kaydedin. OCR hata vakası için yerel test düzeneğinde kullanılan tek seferlik hata enjeksiyonuyla önceki maskelerin korunmasını denetleyin.

## Güvenlik sınırları ve takip çalışması

Başarılı analiz OCR'ın bütün hassas metinleri gördüğü anlamına gelmez. Etiketsiz, farklı satırdaki ya da daha uzak genel anahtarlar kaçabilir. Çok sütunlu bir arayüzde kurala uyan ilgisiz bir kod yanlış maskelenebilir. Bilinen biçimler anahtarın etkinliğini doğrulamaz. Başarılı boş OCR sonucu ve yanlış okunan birden çok karakter önceki sınırlamalardır. Tam ekran ve pencere yakalama seçicileri farklı davranabilir. Pencere yakalamadan dışlama varsayılan olarak etkin değildir.

Sonraki doğrulamada ikinci bir Windows DPI düzeni, daha büyük yakalama alanları ve alıcı taraftaki gerçek Discord, Zoom veya Teams testleri ölçülebilir. Yeni bağımsız veri kümesinde daha yoğun çok sütunlu negatif örnekler ve farklı OCR kırpmalarında aynı hassas metnin onay gecikmesi karşılaştırılabilir.

## Otomatik testler

Başlangıçta 226 test geçti. Son koşuda **237 test geçti**, iki bağımlılık uyarısı kaydedildi. Önce başarısız olan geniş aralıklı API testi, gerçek PaddleOCR ile kayıtlı PNG entegrasyonu, IBAN sağlama testi ve çakışma bildirimi dahil edildi.
