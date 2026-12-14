# SensitiveScreenGuard Aşama 10B teknik raporu

## Başlangıç mimarisi ve plan

`main.py` GUI ve yerel komut satırı girişlerini açar. GUI oturumu fiziksel kaynaktan BGR kare alır, OCR ve onayı `CaptureSession` üzerinde sıraya koyar. OCR ayrı alt süreçte metin ve konum döndürür. `regional.py` taranacak alanı seçer. `SafeFrameManager` nesli, kareyi, boyutu ve bölgesel kapsamı denetler, `masking.py` maskeleri uygular. `ShareWindow` yalnızca bu yöneticinin salt okunur onaylı görüntüsünü çizer.

Önce MSS'yi sabitleyerek CPU ve GPU batch 6 yolları karşılaştırıldı. Ardından DXGI etkinleştirildi ve her tarayıcıda dört birleşim değerlendirildi. Bu istemden önce çalışma alanında iki motorun entegrasyon kodu vardı. Bu nedenle MSS koşuları sürüm geçmişindeki DXcam öncesi bir snapshot yerine, DXcam kapalı ve aynı çalışma ağacında üretilen A/B referanslarıdır. Aşama 9 tarayıcı ve Aşama 10A tek bileşen verileri arşiv referansıdır. [Aşama 9](stage9_report.md) · [Aşama 10A](experiments/performance/performance_report.md)

## Uygulama değişiklikleri

| Dosya | Amaç |
| --- | --- |
| `config.py`, `ocr.py` | CPU ve GPU seçimi. İki aygıtta aynı PP-OCRv5 tespit ve Latin tanıma modeli, aynı BGR ön işleme ve piksel koordinat dönüşümü. NVIDIA GPU için doğrulanan tanıma batch değeri 6. |
| `ocr_worker.py` | GPU sürümünü ayrı Windows Python ortamında çalıştırır. Sentetik metinle tespit ve tanımayı hazırlayarak aynı işçiyi kaynak ve bölge değişimlerinde yeniden kullanır. İşçi hatasını kare kimliğine bağlar ve gereken durumda CPU işçisiyle devam eder. |
| `capture.py` | Seçilen ekranı Win32 monitör tanıtıcısı ve fiziksel sınırlarıyla bağlı DXGI çıkışına eşler. Yerel kırpma koordinatları, BGR tamponu, boyut ve kaynak denetimi yapar. Aynı zaman damgalı veya aynı pikselli tamponları atlar. |
| `capture_session.py` | MSS veya DXcam yakalamayı, tek OCR kuyruğunu ve mevcut `SafeFrameManager` onayını aynı oturumda birleştirir. Kaynak nesillerini, bekleyen kare kimliğini ve geri dönüşü yönetir. |
| `gui.py`, `metrics.py` | Kontrol penceresine otomatik ve açık motor seçimlerini ekler. GPU hazırlığı, model yükleme, OCR hazır ve kullanılamaz durumları, GPU adı, yakalanan ve farklı kare hızlarını gösterir. |
| `requirements-gpu.txt`, `requirements-dxcam.txt`, `.gitignore`, `README.md` | GPU ve DXcam için isteğe bağlı kurulum yollarını yayımlar. GPU ortamı proje kaynaklarından ayrı tutulur. |
| `tests/test_capture_session.py`, `tests/test_gui.py`, `tests/test_stage10b_ocr.py`, `tests/test_stage10b_windows.py` | DXGI kaynak eşleme, tekrarlar, geri dönüş, geciken sonuç, model hazırlanırken kapanma ve kayıtlı sentetik maskeleme regresyonlarını doğrular. |
| `stage10b_live.py`, `stage10b_summary.py`, `stage8_window_probe.html` | Aşama 8/9 sentetik kaynak ve yerel tarayıcı düzeneğiyle canlı matrisi çalıştırır. DXGI renk aktarımına uygun işaretçi eşlemesiyle görüntü kaydetmeden sayısal JSONL, JSON ve test çıktıları üretir. |
| `stage10b_ocr_compare.py` | Kaydırma vakasına ve `eval-font-12` örneğine ait sentetik CPU/GPU metin ve kutularını ayrı doğrular. |

## Aygıt seçimi ve hata davranışı

- **Varsayılan seçim MSS ve CPU.** İsteğe bağlı DXcam 0.3.0 aynı uygulama ortamına kurulur. PaddlePaddle 3.3.1 GPU ve NVIDIA çalışma zamanı, uygulama için ayrı hazırlanan `.venv-gpu` ortamında bulunur. Üretim `.venv` ortamında CPU PaddlePaddle çalışır. Deney ortamından paket kopyalanmadı. [Kurulum](README.md)
- **GPU hazırlığı ve geri dönüş.** İlk GPU oturumunda işçi sentetik metni işler. Başarıdan önce paylaşım ilk onayı bekler. İşçi GPU seçimi etkin kaldığı sürece kaynak ve bölge değişimlerinde yeniden kullanılır. Kullanılamayan kurulum, başarısız hazırlık, çıkarım hatası, kapanan işçi veya GPU işi zaman aşımında mevcut iş reddedilir ve izleyen OCR işi aynı onay hattından geçen CPU işçisine gider. Otomatik GPU yeniden başlatma döngüsü yoktur. Kullanıcı GPU'yu tekrar seçebilir.
- **DXGI kaynağı ve geri dönüş.** Yakalama oturumu DXcam okumalarını 60 FPS hedefiyle zamanlar. Seçim ve konum bilgisi Windows'un fiziksel masaüstü koordinatlarıyla eşlenir. DXcam tek kare okuma yolunu ve sahipli BGR tamponu kullanır. DXcam 0.3.0'ın otomatik DXGI toparlanması farklı bir çıkışa bağlanabildiği için oturum, erişim kaybında DXcam kaynağını kapatır ve MSS üzerinden aynı seçili kaynağı yeniden çözümler. DXcam başlatma ve eşleme hataları da aynı geri dönüşü izler. [DXGI çıkış tanımı](https://learn.microsoft.com/en-us/windows/win32/api/dxgi/ns-dxgi-dxgi_output_desc) · [DXcam 0.3.0](https://pypi.org/project/dxcam/0.3.0/)
- Otomatik OCR önce GPU ortamını, otomatik yakalama önce DXGI çıkışını dener. Kullanılabilirlik çalışma anında doğrulanır. GPU hazırlığı kullanıcı yakalamayı başlattığında arka planda başlar. Uygulama açılışında otomatik ön yükleme değerlendirilmiş ve varsayılan CPU oturumunun gereksiz GPU süreci başlatmaması için hazırlık yakalama seçimine bağlı tutulmuştur.

## Güvenli yayın

- Kaynak, OCR aygıtı, OCR modu veya yakalama yöntemi seçimi değiştiğinde kontrol penceresi paylaşım görüntüsünü aynı anda temizler. Oturum nesli değişir, eski yakalama kapatılır ve yeni kaynak kendi onayını bekler. Fiziksel kaynak veya boyut değişirse yöneticinin eski onayı ve önbelleği bırakılır.
- Bir işçinin sonucu, gönderildiği kopya ve o anda beklenen kare kimliğiyle eşleştirilir. Bir kaynak neslinden sonra ulaşan sonuç yeni kaynağın karesi olarak onaylanamaz. Kuyruk tek iş tutar. Bekleme sırasında gelen uygun son kare yeni iş için aday olarak kalır.
- Hazırlık ve ilk OCR sırasında güvenli görüntü siyahtır. Aynı kaynağın hatasında varsa son onaylı kare tutulur. Maskeleme ve koordinat işlemleri mevcut yönetici üzerinden yürür. Bölgesel onay reddedildiğinde mevcut tam tarama kuralı uygulanır. Kayıtlı son yakalamanın yeniden analizi gerekiyorsa yakalama zamanı korunur.
- DXcam'de tekrar tamponlar yeni analiz isteği veya yeni bir onay oluşturmaz. Bekleyen geçerli OCR sonucu yeni tampon gelmesini beklemeden tamamlanabilir. Yakalama yöntemi veya kaynak değiştiğinde önceki yakalama kapatılır. Uygulama kapanırken yakalama kaynakları ve OCR işçisi serbest bırakılır.

## Canlı ölçüm yöntemi

- Windows 11 fiziksel masaüstünde tek 2112×1320 ekran, yaklaşık %120 Qt piksel ölçeği ve **1280×720** sentetik kaynak kullanıldı. Kaynak değişimi testinde genişlik 1248 piksele indi. Gerçek PySide6 paylaşım penceresi Chrome ve Edge'de `getDisplayMedia` ile pencere olarak seçildi. Her koşuda pencere, kaynak piksel alanından ayrı yerleştirildi. Tek fiziksel monitörde yan yana yerleşimli 1080p canlı test alınmadı. 1080p OCR ve yakalama referansları Aşama 10A'ya aittir.
- Aynı sentetik sahne sırası yazma, silme, kaydırma, panel taşıma, sekme, yoğun hassas içerik, yeni parola ve üç satırlı IBAN içerdi. Pencere yeniden boyutlandırma, kaynak kırpma değişimi ve işçi sonlandırma gerçek uygulama üzerinde yapıldı. Panelin taşınması sentetik kaynakta işlendi. Arka arkaya 24 kaydırma olayı ayrı kısa hareket aralığı oluşturdu.
- **Yakalanan FPS** başarılı BGR okuma sayısıdır. **Farklı FPS** pikseli değişen yakalama sayısıdır. OCR işi, onay ve tarayıcı gözlemi ayrı kaydedildi. Tarayıcı önce `requestVideoFrameCallback`, bunun kesildiği durumda video oynatma sayacı ve CDP üzerinden piksel gözlemi kullandı. Edge DXcam + GPU koşusunda üç yöntem de devreye girdi. Yoklamayla bulunan video hızları alt sınırdır. Aynı sentetik işaretçiyi tekrar sunan video yeni içerik sayılmadı. İlk görülen işaretçi onayla eşleştirildi. Maskeleme hatası bulunan işaretçiler doğrulanmış kare hesabından çıkarıldı.
- Olay saati sentetik pencerenin fiziksel olarak yeniden boyanmasından hemen önce alındı. Tarayıcının yerel saati en düşük tur süreli CDP sorgusunun orta noktasına göre eşlendi. Saat belirsizliği ham veride `minimum_rtt_ms` ile incelenebilir. Yerel Chrome/Edge pencere yakalaması ölçüldü. Uzak toplantı alıcısına ağ aktarımı kapsam dışıydı.
- CPU ve RSS, uygulama, tarayıcı süreç grubu ve OCR işçisi için `psutil` ile örneklendi. NVIDIA GPU ve VRAM `nvidia-smi` üzerinden aygıt düzeyinde alındı. VRAM sayısı diğer uygulamaların tahsislerini içerebilir. Radeon ekran motoru kullanımı bu matrisin GPU kullanım sütununda yer almaz.

## Canlı gecikme ve başlangıç

Sıcak olaylar başlatma, kaynak değişimi ve işçi çökmesini içermez. Her tam koşuda 10 olağan olay için tarayıcıya ulaşma süresi alınır. Son sütundaki medyan yalnızca maskesi doğrulanan olaylardan gelir. `İlk onay` kullanıcı yakalamayı başlattığından itibaren ölçülür. Her koşuda yeni OCR işçi süreci açıldı. Windows dosya ve CUDA önbellekleri temizlenmedi.

| Tarayıcı | Yakalama + OCR | İlk onay / GPU hazırlığı (sn) | OCR medyan / p95 (ms) | Olay → onay medyan / p95 (ms) | Olay → video medyan / p95 (ms) | Maskesi doğrulanan olay → video medyanı (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Chrome | MSS + CPU | 8,26 / — | 2391 / 3322 | 3343 / 4953 | 3482 / 5075 | 3741 |
| Edge | MSS + CPU | 7,57 / — | 2519 / 3284 | 3461 / 4975 | 3611 / 5090 | 4146 |
| Chrome | MSS + GPU | 25,74 / 25,24 | 69 / 144 | 267 / 946 | 381 / 1059 | 381 |
| Edge | MSS + GPU | 11,28 / 9,82 | 65 / 87 | 220 / 967 | 311 / 1050 | 311 |
| Chrome | DXcam + CPU | 9,96 / — | 2375 / 3385 | 2752 / 4528 | 2864 / 4639 | 2864 |
| Edge | DXcam + CPU | 8,22 / — | 2388 / 3366 | 2678 / 4470 | 2765 / 4538 | 2765 |
| Chrome | DXcam + GPU | 8,40 / 7,48 | 61 / 146 | 200 / 702 | 331 / 808 | 331 |
| Edge | DXcam + GPU | 8,97 / 7,78 | 69 / 100 | 231 / 656 | 381 / 812 | 381 |

MSS ile maskesi doğrulanan olayın video medyanı Chrome'da 3741 ms'den 381 ms'ye, Edge'de 4146 ms'den 311 ms'ye indi. Bunlar bağımsız çalıştırmalardaki yaklaşık 9,8 ve 13,3 kat sonuçtur. Her iki MSS + GPU koşusunda sıcak medyan 500 ms hedefinin altında ve p95 yaklaşık 1,05 sn idi. GPU hazırlık süresi ölçümlerde büyük değişkenlik gösterdi. Chrome'daki ilk MSS + GPU seçimi 25,74 sn sürdü. Aynı koşuda işçinin sentetik hazırlığı 25,24 sn ve bunun içindeki OCR modeli yükleme ölçümü 4,44 sn idi.

Tam 1280×720 GPU OCR medyanı Chrome ve Edge MSS koşularında 69 ve 65 ms, DXcam koşularında 58 ve 62 ms idi. Girdi alanı ekranın dörtte birinden küçük OCR işleri için medyan Chrome MSS'de 82 ms, Edge MSS'de 155 ms, Chrome DXcam'de 91 ms ve Edge DXcam'de 79 ms idi. Bu örneklerde küçük bölge 100 ms hedefi her koşuda karşılanmadı. Canlı 1080p sonucu mevcut değildir. Aşama 10A'nın 1080p tek bileşen GPU sonucu 123–181 ms idi.

## Yakalama, onay ve tarayıcı hızı

Olağan olay aralığında yakalama, onay, ham video gözlemi ve doğrulanmış video ayrı sayıldı. Kaydırma sütunu 24 hızlı kaydırma olayındaki yeni, maskesi doğrulanan ve video içinde gözlenen işaretçilerin saniyedeki sayısıdır. Sabit ve dayanıklılık aralıkları tam sayısal özette ayrı tutulur.

| Tarayıcı | Yakalama + OCR | Yakalanan FPS | Farklı FPS | Onay Hz | Ham video gözlem/sn | Doğrulanmış video FPS | Kaydırmada doğrulanmış video FPS | Toplam OCR işi |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chrome | MSS + CPU | 20,65 | 0,77 | 0,29 | 0,31 | 0,26 | 0,40 | 19 |
| Edge | MSS + CPU | 20,58 | 0,76 | 0,28 | 0,31 | 0,26 | 0,38 | 19 |
| Chrome | MSS + GPU | 15,81 | 2,94 | 2,98 | 3,07 | 2,98 | 5,16 | 40 |
| Edge | MSS + GPU | 16,51 | 3,15 | 3,01 | 3,19 | 3,01 | 5,27 | 39 |
| Chrome | DXcam + CPU | 26,20 | 0,92 | 0,33 | 0,39 | 0,33 | 0,39 | 17 |
| Edge | DXcam + CPU | 26,36 | 0,93 | 0,34 | 0,43 | 0,34 | 0,40 | 17 |
| Chrome | DXcam + GPU | 22,47 | 3,47 | 3,38 | 3,38 | 2,85 | 4,12 | 37 |
| Edge | DXcam + GPU | 26,53 | 3,45 | 3,36 | 3,68 | 2,84 | 4,32 | 37 |

MSS + GPU, MSS'nin örneklenen yakalama hızı düşse bile Chrome'da onay ve video yeniliğini artırdı. Chrome DXcam + GPU, kaydırmada 5,26 onay/sn verdi. Bazı onaylarda sentetik IBAN açık kaldığı için doğrulanmış video hızı 4,12 FPS oldu. Bu kaydırma düzeni yaklaşık 8 olay/sn üretecek şekilde tasarlandı. Buradaki FPS değerleri bu iş yükünün gözlemidir. 60 FPS güvenli video yayını doğrulanmadı.

## İşlemci, bellek ve GPU

CPU yüzdesi tek mantıksal çekirdeğe göredir. RSS sütunları tepedir ve MiB cinsindendir. Edge süreci bazı koşularda çalışma sürecinin görünür alt süreç ağacında yer almadı. Uygulama ve OCR işçi verisi bu koşularda alındı. Sütunlar kaydedilmiş örnekleri özetler.

| Tarayıcı | Yakalama + OCR | Uygulama / işçi / tarayıcı CPU medyan (%) | Uygulama / işçi / tarayıcı RSS tepe (MiB) | NVIDIA kullanım tepe (%) / VRAM tepe (MiB) |
| --- | --- | ---: | ---: | ---: |
| Chrome | MSS + CPU | 33 / 156 / 6 | 453 / 698 / 878 | 0 / 259 |
| Edge | MSS + CPU | 36 / 166 / — | 451 / 706 / — | 5 / 258 |
| Chrome | MSS + GPU | 20 / 57 / 12 | 451 / 2078 / 891 | 17 / 458 |
| Edge | MSS + GPU | 30 / 30 / — | 453 / 1676 / — | 20 / 458 |
| Chrome | DXcam + CPU | 37 / 156 / 11 | 540 / 705 / 809 | 12 / 376 |
| Edge | DXcam + CPU | 38 / 164 / — | 541 / 706 / — | 0 / 309 |
| Chrome | DXcam + GPU | 34 / 23 / 14 | 543 / 1865 / 859 | 35 / 600 |
| Edge | DXcam + GPU | 37 / 22 / — | 543 / 1725 / — | 21 / 592 |

## Doğruluk ve dayanıklılık

| Kayıtlı sentetik regresyon | CPU | GPU batch 6 |
| --- | ---: | ---: |
| Aşama 7 hareket, tam ve bölgesel ayrı | 41/41 + 41/41 | 41/41 + 41/41 |
| Aşama 8 değerlendirme, tam ve bölgesel ayrı | 71/71 + 71/71 | 71/71 + 71/71 |
| Aşama 7 yazı ve DPI, tam | 24/24 | 24/24 |
| `eval-font-12` içindeki parola | Maskelendi | Maskelendi |

Kayıtlı veri seti testlerinde ek açık değer görülmedi. Üretim koşusu 260 başarılı, 6 seçmeli atlama, 2 uyarı verdi. CPU/GPU korpus ve geri dönüş için seçili komutta 9 test geçti. GPU hazırlanırken pencere kapatılıp gerçekten başlatılmış alt süreç sonlandırıldı. Sessiz GPU geri dönüşü yerine etkin CPU durumu gösterildi. Başlangıçta siyah video, kaynak değişiminde onayın sıfırlanması, paylaşım penceresi boyut değişimi ve işçi çökmesinden sonra eski onayın tutulması canlı veya yerel Windows testlerinde denetlendi. [Tam test sonuçları](stage10b_results/tests.json) · [GPU hazırlığında kapanış](stage10b_results/windows_gpu_close.txt)

**Canlı testte IBAN açıklıkları kaydedildi.** MSS + CPU, tek kaydırma olayında hem Chrome'da hem Edge'de bir sentetik IBAN'ı açık bıraktı. DXcam + GPU her iki tarayıcıda hızlı kaydırma dizisinin aynı dört onayında IBAN'ı açık bıraktı. Bu olaylar ham kayıtlarda tutuldu ve doğrulanmış video hızına eklenmedi. MSS + GPU ve DXcam + CPU, iki tarayıcıdaki ölçümlerde test değerlerinin tamamını maskeledi.

IBAN tanısında 1280×720 sentetik geçiş CPU bölgesel yolunda aynı açıklığı üretti. Tam CPU taraması ve iki GPU yolu bu örneği maskeledi. Bölgesel taramada eşlenen 7/7 OCR metin bloğunun karakterleri ve dört kutu koordinatı aynıydı. Tam taramada 6/6, `eval-font-12` örneğinde 7/7 eşleşti. Bu karşılaştırma yalnızca üç tanı girdisini kapsar. Bölgesel birleştirme bağlamı ve tespit adımının ayrıntılı nedeni ayrı inceleme gerektirir. [Karakter ve kutu tanısı](stage10b_results/ocr_compare.json)

GPU OOM kontrollü tahmin hatası enjeksiyonuyla, GPU işçi kaybı çalıştırılan süreci sonlandırarak, bozuk DXGI çıkışı ise kaynak tanıtıcısı ve hata enjeksiyonuyla sınandı. Farklı fiziksel monitöre geçiş, aktif Windows ekran modunu değiştirme, gerçek fiziksel GPU kaybı, GPU belleğini gerçekten tüketme ve uzak video aktarımı çalıştırılmadı. Windows kaynak kırpmasının boyut değişimi, eski nesli reddetme ve ters koordinatlı DXGI çıkış eşleşmesi kapsamda doğrulandı.

Ek Chrome koşusunda DXcam + GPU, sabit 1248×720 kaynakta **120,04 sn** etkin tutuldu. 935 durum örneğinin tamamı DXcam ve GPU çalışıyor olarak kaydedildi. Başarılı yakalama 25,86 FPS, farklı kare, yeni OCR işi ve yeni video onayı sıfırdı. Ardından test GPU işçisini sonlandırdı. Uygulama önceki onayı tutup sonraki onayı CPU ile aldı. Hızlı kaydırma bölümündeki IBAN açıklıkları bu ek koşuda da kaydedildi. [Dayanıklılık ham verisi](stage10b_results/endurance_dxcam-gpu_chrome.jsonl)

## Teknik karar noktaları

- Bu iş yükünde **MSS + GPU batch 6** sıcak gecikme ve maskeleme açısından en dengeli adaydır. Soğuk başlangıçta hazırlık ekranı önemlidir.
- DXcam daha yüksek yakalama hızı sağladı. GPU ile hızlı kaydırmada görülen IBAN açıklıkları nedeniyle bu kombinasyona güvenli yayın onayı verilmemelidir. Bölgesel OCR ve tespit bağlamındaki farkın nedeni doğrulanmadan varsayılan motor değişikliği yapılmamalıdır.
- Canlı sağlık durumunu değerlendirirken farklı video kare hızını, maske kapsamını ve p95 gecikmeyi birlikte kullanmak gerekir. CPU'ya dönüşteki IBAN vakası, aynı sentetik girdide tam tarama ile bölgesel tespit farkının ayrıca çözülmesini gerektirir.

## Komutlar ve ham kayıtlar

```powershell
$py = '.\.venv\Scripts\python.exe'
$chrome = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
$edge = 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
rtk proxy $py -m pytest -q -p no:cacheprovider
$env:SSG_TEST_OCR_CORPUS = 'all'
rtk proxy $py -m pytest -q -p no:cacheprovider tests/test_stage10b_ocr.py
Remove-Item Env:SSG_TEST_OCR_CORPUS
foreach ($capture in 'mss','dxcam') {
  foreach ($browser in $chrome,$edge) {
    foreach ($ocr in 'cpu','gpu') {
      rtk proxy $py stage10b_live.py --capture $capture --ocr $ocr --browser $browser
    }
  }
}
rtk proxy $py stage10b_live.py --capture dxcam --ocr gpu --browser $chrome --endurance 120 --endurance-before-fault
$env:SSG_TEST_WINDOWS = 'gpu-close'
rtk proxy $py -m pytest -q -p no:cacheprovider tests/test_stage10b_windows.py
Remove-Item Env:SSG_TEST_WINDOWS
rtk proxy $py stage10b_ocr_compare.py
rtk proxy $py stage10b_summary.py
```

Tarayıcı kombinasyonları ayrı JSONL dosyalarına yazıldı. Ham veriler sahne saati, iş sayısı, maske sayıları ve kategorileri, onay ve tarayıcı zaman damgaları, örnek kaynak yükü ve hata durumlarını içerir. Deney ekran görüntüsü saklamaz. Başarısız ilk DXcam gözleminde tarayıcı, renk aktarımı nedeniyle yeşil işaretçiyi tanıyamadı. İlk kayıtlar `pilot_color_*` altında korundu. Düzeneğe renk aktarımı toleransı eklendi ve siyah maske ölçütü korundu. Başka bir pilotta işaretçi pencere kenarlarına göre yanlış hizalandı. Nihai düzende gerçek video içindeki iki işaretçiyle koordinat eşlendi. Geri çağrısı durup videosu görünmeye devam eden koşul, doğrudan video gözlemi ile yeniden çalıştırıldı. İlk kayıtlar `pilot_callback_*` dosyalarında durur. [Canlı özet ve kombinasyon dosyaları](stage10b_results/live_summary.json) · [Tam test çıktıları](stage10b_results/tests.json)
