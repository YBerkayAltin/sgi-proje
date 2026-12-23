# SensitiveScreenGuard

SensitiveScreenGuard, Windows masaüstü, seçili bölge veya pencere yakalamada hassas olabilecek yedi metin kategorisini yerel OCR ve doğrulama kurallarıyla, yüz/QR/kimlik/kart görsellerini ise YOLOE ile tek akışta maskeler. Qt kontrol paneli yalnızca onaylı kare çizen ayrı bir paylaşım penceresi açar. Bölgesel OCR, doğrulanmış kaydırma takibi, güvenli ara kare, odaktaki parola alanı ve Windows bildirimleri için anlık maske, manuel maske, duraklatma, acil karartma ve kamera gizliliği (seçili kişi takibi, yerel yüz tanıma, diğer kişileri görünmez yapma ve OBS sanal kamera) desteklenir. Kareler, OCR sonuçları ve yüz verileri yalnızca bellekte işlenir; diske yazılmaz. **`--ocr` ve `--sensitive` gibi geliştirme önizlemeleri ham ekran içeriğini gösterir. Toplantı uygulamasında `SensitiveScreenGuard - Paylaşılabilir Görüntü` penceresini seçin.**

Sürüm ortamı Windows 11, Python 3.11, hazır yerel PaddleOCR modelleri ve PySide6 gerektirir. MSS + PaddleOCR CPU yolunda NVIDIA GPU gerekmez. DXcam ve GPU seçenekleri ilgili yerel ortam ve sürücüyle çalışır. Normal açılış ve model hazırlığı yerel dosyaları kullanır. [Final raporu](stage15_report.md) · [Mimari](docs/architecture.md)

## Kurulum ve çalıştırma

Windows PowerShell'de proje klasörünü açın. Yeni kurulumda Python 3.11 ile sanal ortam oluşturun ve bağımlılıkları yükleyin.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Aşama 1 sanal ortamını güncelliyorsanız aşağıdaki komutları kullanın. PaddleOCR'ın kullandığı `opencv-contrib-python` aynı `cv2` modülünü sağlar. Python 3.11.18, PaddleOCR 3.7.0 ve PaddlePaddle 3.3.1 CPU ile test edildi.

```powershell
.\.venv\Scripts\python.exe -m pip uninstall -y opencv-python
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Bu çalışma klasöründeki `.venv` ve yerel OCR modelleri hazırsa [Start-SensitiveScreenGuard.bat](Start-SensitiveScreenGuard.bat) dosyasına çift tıklayın. Panel açıldığında ekran yakalama **Başlat** düğmesini bekler. [Windows başlatma ve paylaşım adımları](stage14_results/baslatma.md) · [Uygulama mimarisi](docs/architecture.md)

PowerShell'den açmak için:

```powershell
.\.venv\Scripts\python.exe main.py --gui
```

Qt arayüzü `PySide6-Essentials` 6.12.0 kullanır. OpenCV geliştirme önizlemesi odaktayken **Q** tuşuna basarak veya pencerenin **X** düğmesiyle çıkabilirsiniz. Ekran yakalamayı açık bir Windows masaüstü oturumunda çalıştırın.

### DXcam ve NVIDIA GPU seçenekleri

İlk açılışta DXcam ve GPU Python ortamı varsa **Performans** profili seçilir. Uygun ortam bulunmadığında başlangıç ayarı **Özel**, MSS ve PaddleOCR CPU olur. Önceden kaydedilmiş profil seçimi korunur. CUDA başlatma hatasında OCR CPU'ya, DXcam kullanılamadığında yakalama MSS'ye döner. Etkin motorları Performans sekmesinden kontrol edin. Windows'ta DXcam'i eklemek için aşağıdaki komutu kullanın. [DXcam 0.3.0](https://pypi.org/project/dxcam/0.3.0/)

DXcam'in ilk boş karesi yayımlanmaz. Bazı ekranlarda DXcam pikselleri MSS'ye göre doğrusal renk değerleriyle gelir ve görüntü koyu görünür. Aynı bölgeden alınan geçici MSS örneği bu dönüşümü açık biçimde doğrularsa DXcam kareleri sRGB'ye çevrilir. Örnek görüntü kaydedilmez; doğrulama belirsizse renkler değiştirilmez.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dxcam.txt
```

NVIDIA GPU OCR için uygulamayla aynı Windows x64 Python 3.11 kurulumundan ayrı bir ortam oluşturun. Bu ortam resmi PaddlePaddle 3.3.1 GPU wheel'ini ve istediği CUDA 12.9 çalışma zamanı paketlerini yükler.

```powershell
.\.venv\Scripts\python.exe -m venv .venv-gpu
.\.venv-gpu\Scripts\python.exe -m pip install -r requirements-gpu.txt
.\.venv\Scripts\python.exe main.py --gui
```

Kontrol penceresinde **OCR aygıtı** için **Otomatik**, **NVIDIA GPU** ve **CPU** seçenekleri var. **Yakalama yöntemi** için **Otomatik**, **DXcam (DXGI)** ve **MSS** seçilebilir. Otomatik OCR önce yapılandırılmış GPU ortamını, otomatik yakalama ise monitörle eşleşen DXGI çıkışını dener. GPU işçisi ilk yakalamada iki modeli sentetik bir görüntüyle hazırlar ve kaynak değişimlerinde modelleri bellekte tutar. Kontrol penceresi GPU hazırlığı, model yükleme, hazır durum ve kullanılan GPU adını gösterir. İlk güvenli onay gelene kadar paylaşım ekranı siyahtır.

Isınma, aygıt veya işçi hatasında OCR CPU üzerinden devam eder. GPU'yu tekrar denemek için seçimi CPU'ya, ardından NVIDIA GPU'ya alın. Eşleşen DXGI çıkışı bulunamazsa veya erişim kesilirse oturum MSS ile devam eder. Kontrol penceresi etkin motoru ve geri dönüşü gösterir. Ekran yakalama hızı, farklı kare hızı ve güvenli görüntü yenileme hızı ayrı değerlerdir. Tek monitörde tam ekran ile paylaşım penceresi kesişirse yakalama duraklar. OCR ayrıca doğru onay hattından geçen bir karede hassas metni atlayabilir. [Aşama 10B teknik raporu](stage10b_report.md)

Chrome ve Edge'deki Aşama 10B canlı testlerinde MSS + CPU ve DXcam + GPU, farklı kaydırma sahnelerinde sentetik IBAN'ları açık bıraktı. MSS + GPU bu sahneleri maskeledi. Sonuçlar test edilen sentetik içerikle sınırlı. Gerçek paylaşım öncesinde maske kapsamını kontrol edin.

### RapidOCR GPU

Kontrol penceresindeki **OCR aygıtı** menüsünden **RapidOCR GPU (CUDA, deneysel)** seçilebilir. Çalışan motor, **Aktif OCR** satırında gösterilir. Çalışan bir OCR motorundan RapidOCR'a geçerken eski motor, RapidOCR hazır olana kadar paylaşım görüntüsünü güncellemeyi sürdürür; ardından yeni motor tam tarama yapar. CUDA hazırlığı başarısız olursa uygulama mevcut PaddleOCR CPU geri dönüşünü uygular. İlk çıkarımda CUDA çekirdeklerinin hazırlanması uzun sürebilir; bu işlem toplamda kısalmaz, ancak geçiş sırasında eski motorun görüntüyü güncellemesi sürer.

RapidOCR kendi `.venv-rapid` ortamını ve `.ocr-models/rapid` altındaki iki yerel ONNX dosyasını kullanır. Kurulum ve kısa karşılaştırma komutları için [Aşama 11 yeniden üretim adımlarına](stage11_results/reproduce.md) bakın.

## Koruma profilleri ve paylaşım kontrolleri

| Profil | Özellikler |
| --- | --- |
| Performans | DXcam, PaddleOCR GPU ve bölgesel kaydırma takibi |
| Dengeli | Performans profili ve deneysel akıllı giriş alanı tespiti |
| Yüksek koruma | DXcam, PaddleOCR GPU, deneysel görsel PII ve akıllı alan tespiti |
| Özel | Motorlar, bölgeler ve kategoriler için kullanıcı ayarları |

**Koruma** sekmesinde etkin profili seçip kategorileri, ek tespitleri ve maske seçeneklerini düzenleyin. Her profil kendi ayarlarını hatırlar. **Profili sıfırla** etkin profili başlangıç ayarlarına döndürür.

GPU modeli arka planda sentetik girdilerle hazırlanabilir. Ekran yakalama **Başlat** düğmesini bekler. Tek monitörde **Bölge seç** ile kaynak alanı belirleyip paylaşım penceresini bu alanın dışında tutun. Kontrol panelinin önizlemesi de kaynakla çakıştığında devre dışı kalır.

**Maske ekle** ile onaylı önizlemeyi duraklatıp dikdörtgen çizin. **Devam et** yeni kareyi otomatik ve manuel maskelerle onaylar. **Ctrl+Shift+F12** veya **Acil karart** uygulamanın paylaşım penceresini karartır. Paylaşım uygulamasındaki oturum kendi kontrolleriyle sonlandırılır. [Adım adım kullanım](stage14_results/baslatma.md)

## Kamera gizliliği ve sanal kamera

1. **Kamera** sekmesinde kamera numarasını seçip **Başlat**’a basın. Kamera hattı için YOLOE modeli ve ONNX Runtime CUDA gerekir; isteğe bağlı SAM2 takibi ve yerel yüz tanıma (YuNet + SFace ONNX) desteklenir.
2. Önizlemeden veya kişi listesinden kendinizi seçin. Seçilen kişi YOLO kişi maskeleri ve SAM2 ile izlenir; yüzü yalnızca RAM’e kaydedilir (diske veya loglara yazılmaz). Kişi kadrajdan çıkıp döndüğünde yüzünden yeniden tanınır, yerine başka biri geçerse takip reddedilir. Hedef sıfırlanınca, kamera durunca veya acil karartmada yüz verisi bellekten silinir.
3. Gerçek arka plan modunda seçilen kişi görünür kalırken kadraja giren diğer kişiler bulanıklaştırılabilir veya temiz arka planla değiştirilerek görünmez hale getirilebilir.
4. **Sanal kamera → Kurulum** bölümünden gerekirse **OBS Studio’yu indir** ve **Paketi kur** adımlarını tamamlayın. Paket SGI’nin kullandığı Python ortamına kurulur.
5. **Sanal kamera** kutusunu açın ve görüşme uygulamasında **OBS Virtual Camera** kaynağını seçin. OBS Studio’nun kendi sanal kamera yayını kapalı olmalı.

Sanal kamera çıkışı varsayılan olarak kapalıdır. [pyvirtualcam Windows kurulumu](https://github.com/letmaik/pyvirtualcam#windows)

## Anlık koruma kalkanları ve 1080p tarayıcı ölçümü

- **Parola alanı kalkanı (`uia_fields.py`):** Windows UI Automation ile odaktaki parola/hassas giriş alanı OCR sonucu beklenmeden anında maskelenir.
- **Bildirim kalkanı (`notification_shield.py`):** Ekrana gelen Windows 11 anlık bildirim pencereleri (toast) algılanıp OCR beklenmeden kapatılır.
- **1080p tarayıcı ölçümü ([browser_bench_report.md](experiments/performance/browser_bench_report.md)):** Windows 11 ve RTX 5060 Laptop GPU üzerinde 1920×1080 sentetik kaydırma akışında PaddleOCR GPU + hareket takibi onaylı kare hızını **3,25’ten 8,91 kare/sn**’ye çıkardı (tarayıcı gecikmesi p95 **280 ms**, açık hassas veri **0 / 107**). Tam kare kopyasının azaltılmasıyla hız **9,50–10,10 kare/sn**’ye ulaştı (açık hassas veri **0 / 95** ve **0 / 102**).

## Pencere kaynağı ve paylaşım provası

Pencere yakalamayı Windows ortamına eklemek için aşağıdaki komutu çalıştırın. Kurulu OpenCV Contrib paketi gerekli \`cv2\` modülünü zaten sağladığından ikinci bir OpenCV paketi yüklenmez.

\`\`\`powershell
.\.venv\Scripts\python.exe -m pip install --no-deps windows-capture==2.0.1
\`\`\`

**Pencere seç** ile Brave, Terminal veya başka bir açık pencereyi seçin. **Başlat** ve **Pencereyi aç** düğmelerini kullanın. Windows Graphics Capture doğrudan seçili pencereyi hedefler. Seçili pencere gizlenir, küçültülür veya kapanırsa paylaşım kararır. Yeniden boyutlandırılan pencerenin yeni karesi tekrar onaylanır. [Windows pencere yakalama](https://learn.microsoft.com/windows/win32/api/windows.graphics.capture.interop/nf-windows-graphics-capture-interop-igraphicscaptureiteminterop-createforwindow)

**Performans → Paylaşım provası → Değişimi ölç** düğmesine basıp kaynakta sekme değiştirin veya kaydırın. İlk yakalanan piksel değişiminden OCR bitişine, ilk onaya ve son yayımlanan kareye kadar geçen süreleri görebilirsiniz. İlk ve son onayın maske sayıları ayrı gösterilir.

## Paylaşılabilir görüntü penceresi

1. Kontrol penceresinde yakalanacak ekranı seçin. Tek monitörde **Sol yarı** seçeneğini kullanırsanız görüntü penceresi sağda açılır. Birden fazla monitör varsa görüntü penceresini yakalanan ekranın dışında tutun.
2. **Yakalamayı başlat** ve **Görüntü penceresini aç** düğmelerini kullanın. İlk onaya kadar görüntü siyahtır. Yeni OCR sürerken ve aynı kaynağın OCR hatalarında son onaylı kare ekranda kalır. Kaynak değişikliği ve durdurma görüntüyü siyaha döndürür.
3. Paylaşım uygulamanızın pencere seçicisinde **SensitiveScreenGuard - Paylaşılabilir Görüntü** başlığını seçin. Kontrol penceresi ayrı bir işletim sistemi penceresidir. Ekran seçimi yerine pencere seçimi kullanın. [Discord pencere paylaşımı](https://support.discord.com/hc/en-us/articles/360040816151-Go-Live-and-Screen-Share), [Zoom ekran paylaşımı](https://support.zoom.com/hc/en/article?id=zm_kb&sysparm_article=KB0060596), [Teams pencere paylaşımı](https://support.microsoft.com/en-us/teams/chat/share-your-screen-in-a-chat-in-microsoft-teams)

Görüntü penceresi yeniden boyutlandırılabilir. **F11** tam ekranı açar veya kapatır, **Esc** normal boyuta döner. Görüntü en-boy oranıyla ve siyah kenar boşluklarıyla çizilir. En yakın piksel örneklemesi kullanılır. Paylaşım penceresinde durum metni veya ham kare kontrolü bulunmaz. Pencereyi kapatıp yeniden açmak mevcut OCR modelini yeniden yüklemez. Kontrol penceresi kapanırken paylaşılabilir görüntü kaldırılır ve etkin OCR arka planda tamamlanınca uygulama kapanır.

Kontrol penceresi yakalama FPS'ini, son OCR türü ve süresini, ardışık onaylar arasındaki yenilenme hızını, gösterilen karenin yakalanmasından ve son onaydan beri geçen süreyi ayrı gösterir. Yenileme hızı `Hz` cinsindendir. Son onaylı kareyi ekranda tutmak yeni bir yenileme sayılmaz. Uçtan uca gösterim süresi ve onaydan Qt çizimine kadar bekleme ayrı ölçülür. Bu gecikme sırasında arayüz kullanılabilir kalır.

Kontrol penceresi son onay saatini, maskelenebilir tespit sayısını, birleştirilen maske sayısını ve etkin oturumdaki son hatayı gösterir. OCR modu, OCR aygıtı ve yakalama yöntemi çalışırken değiştirilebilir. Bu seçimlerde ve kaynak değişikliğinde paylaşım penceresi siyaha döner ve yeni onayı bekler.

### Tek monitör ve geri besleme

Pencere yakalama alanıyla kesişirse uygulama yeni kare alımını duraklatır. Önceden onaylı görüntü varsa onu korur. Pencereyi alanın dışına taşıyınca yakalama devam eder. Tek ekranda tam ekran kaynağı ile görünür paylaşım penceresi aynı anda kullanıldığında kesişme kaçınılmazdır. Sol yarı seçeneği veya aşağıdaki gibi daha dar bir bölgeyle pencere alanını ayırın.

```powershell
.\.venv\Scripts\python.exe main.py --gui --region 0 0 800 600
```

Koordinatlar seçilen monitörün sol üstüne göredir. Windows'ta kesişme denetimi için DWM'nin fiziksel pencere sınırları kullanılır. Paylaşım penceresine `WDA_EXCLUDEFROMCAPTURE` uygulanmaz. Bu ayar desteklenen yakalama yollarında pencereyi hem kendi ekran yakalamamızdan hem de pencereyi paylaşmak isteyen uygulamadan gizleyebilir. MS Windows'un dışlama özelliği bir içerik güvenliği garantisi sunmaz. [DWM pencere sınırları](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-getwindowrect), [Pencere yakalama dışlaması](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity)

Windows 11 yerel testinde Edge ve Chrome, sentetik PySide6 penceresini siyah maske pikselleriyle birlikte ayrı bir pencere olarak yakaladı. Dışlama açıldığında Edge otomatik seçim testi pencereyi alamadı. Discord, Zoom ve Teams istemcileri bu test ortamında kullanılabilir değildi.

SafeFrameManager onayı, karenin OCR ve maskeleme hattından geçtiğini bildirir. OCR veya kurallar hassas içeriği kaçırabilir. Kontrol penceresi bu sınırlamayı her zaman gösterir. Pencereyi paylaşmadan önce maskelerin kapsamını kontrol edin. Çakışma durumunda kontrol penceresi siyah başlangıç ile son onaylı karenin sabit tutulmasını ayrı bildirir.

## Bölgesel OCR ve güvenli önbellek

Qt arayüzü varsayılan olarak ilk kareyi tam tarar. Sonraki kareyi son onaylı karenin ham BGR pikselleriyle karşılaştırır. Piksel düzeyinde eşit karelerde OCR çağrısı atlanır ve önceki görüntünün zaman damgası korunur. Eşitlik kararı tam çözünürlükte ve üç renk kanalında verilir. Gri tonlama, eşik ve küçültme küçük farkları kaybedebildiği için bu karara katılmaz. Değişim maskesinde morfolojik genleşme komşu farkları birleştirir. Kutu başına bağlam eklenir ve kesilen bilinen OCR blokları bütünüyle kapsanır.

Worker her seferinde bir kare işler. Bekleyen iş bitene kadar gelen kareler OCR kuyruğuna eklenmez. Onay öncesinde kare kimliği, kaynak, boyut, taranan kutuların konumları ve bu kutuların dışındaki piksel eşitliği yeniden kontrol edilir. Yeni pikseller yalnızca taranmış kutulardan gelir. Dış alanlarda son onaylı görüntü ve maskeler kullanılır. Güncel OCR kutuları, değişmediği doğrulanan metin bloklarıyla birlikte değerlendirilir. Böylece etiket ve değerin aynı OCR kutusunda bulunması gerekmez.

İlk kare, kaynak değişimi, büyük hareket, çok sayıda kutu, belirlenemeyen kapsam, önbellek tutarsızlığı ve periyodik kontrol tam tarama gerektirir. Bölgesel OCR hatası, beklenmedik kırpma, kırpma sınırına uzanan metin veya değişmemiş bir maske kaynağının yeniden farklı okunması durumunda yeni kare reddedilir. Önceki onaylı görüntü ekranda kalır ve sonraki iş tam taranır. Monitör veya çözünürlük değişirse önceki önbellek atılır. Önbellekte son onaylı karenin ham pikselleri ve OCR kutuları yalnızca bellekte tutulur.

| GUI ayarı | Varsayılan |
| --- | --- |
| `--ocr-padding` | 48 piksel OCR bağlamı |
| `--max-ocr-regions` | 8 bölge |
| `--max-ocr-area` | Yakalama alanının %40'ı |
| `--full-interval` | Son başarılı tam taramadan sonra 30 saniye |
| `--full-ocr` | Kapalı. Açılırsa kontrol penceresi tam tarama modunda başlar. |

Tam tarama karşılaştırmasını aynı ekran kaynağı ve ön işleme ile başlatın.

```powershell
.\.venv\Scripts\python.exe main.py --gui --full-ocr
```

**Kaydırma takibi** bölgesel OCR ile birlikte çalışır. Dikey ve yatay harekette önceki kaynakla bire bir eşleşen alanların OCR bilgisi kullanılabilir. Yeni görünen veya değişen alanlar taranır. Performans ve Dengeli profillerde kaydırma takibi açıktır. [Aşama 12 raporu](stage12_report.md)

RF-DETR arşivlendi ve çalıştırılamaz. QR kod, yüz ve kart maskelemesi için Koruma sekmesinden YOLOE açılabilir. Akıllı giriş alanı tespiti bağımsızdır.

### Performans deneyini yeniden çalıştırma

```powershell
.\.venv\Scripts\python.exe benchmark.py
```

Deney aynı 820×420 sentetik karelerle sabit sahne, küçük değişim ve büyük sahne değişimini karşılaştırır. Aynı yerel model kullanılır ve ölçümden önce ısıtılır. Çıktıda OCR işi, model çağrısı, onay ve atlanan kare sayısı, OCR ve onay süreleri, CPU süresi ve süreçlerin toplam tepe RSS değeri bulunur. CPU yüzdesi tek çekirdeğe göredir. Tespit metriğinde kategori ve etiket kutusunun en az %80'inin örtüşmesi gerekir. Ayrıca gerçek değer kutusunun tüm pikselleri maskeleme sonrası denetlenir. Orijinal, gri, 1,5× büyütme ve Otsu aynı yazı ve arka planlarla karşılaştırılır. Kaynak 820×420 kalır. Büyütme yalnızca modelin giriş boyutunu değiştirir.

Windows 11 ölçümünde küçük değişikliğin OCR süresi tam taramada 1.649 ms, bölgesel taramada 428 ms oldu. Sabit sahnede 4 çağrı 1'e düştü. Büyük sahne değişikliği tam taramaya döndü. Orijinal ön işlemede üç senaryonun her iki yöntemi de bütün etiketli örnekleri maskeledi. Ayrı ön işleme deneyinde Otsu koyu fondaki düşük kontrastlı bir e-postayı kaçırdı. Bölgesel kararın hassasiyeti nedeniyle Windows pencere köşelerindeki kompozit piksel değişimleri gibi görsel gürültüler ek OCR başlatabilir.

Kare yakalama, değişim kararı, OCR başlangıcı ve bitişi, tespit, maskeleme ve onay zamanları `SafeMetrics.times` altında, ilk Qt çizimi `ShareWindow.painted_at` altında izlenir. Çizim süresi yerel pencereye kadardır. Uzak paylaşım istemcisine aktarım süresi bu ölçüme dahil değildir. Başarılı OCR bile bazı metinleri kaçırabilir. Sonuçlar yalnızca deney sahnelerindeki sentetik değerler için geçerlidir.

## Monitör ve önizleme seçimi

Varsayılan yakalama kaynağı birincil monitördür. Birden fazla ekran varsa önizleme diğer monitörlerden birine yerleştirilir. Windows'ta uygulama, kendini tekrar yakalamayı engellemek için önizleme penceresini ekran yakalama API'lerinden hariç tutmayı dener. Döngü gözlenirse pencereyi yakalanan alanın dışına taşıyın veya `--no-preview` kullanın.

```powershell
# Monitör numaralarını, çözünürlüklerini ve masaüstü konumlarını göster
.\.venv\Scripts\python.exe main.py --list-monitors

# Birinci monitörü yakala, önizlemeyi ikinci monitöre yerleştir
.\.venv\Scripts\python.exe main.py --monitor 1 --preview-monitor 2

# Tek monitörde sol üstten 640x360 piksel yakala ve önizlemeyi sağa yerleştir
.\.venv\Scripts\python.exe main.py --region 0 0 640 360 --preview-position 670 40

# Pencere açmadan 60 kare yakala ve sayısal özeti yaz
.\.venv\Scripts\python.exe main.py --no-preview --frames 60
```

`--region X Y W H` seçilen monitörün sol üst köşesine göre piksel cinsinden çalışır. `--preview-position X Y` Windows masaüstü koordinatlarını kullanır. İkinci örneği iki fiziksel monitör varken, üçüncü örneği sağ tarafta pencereye yetecek alan varken kullanın.

## Ayarlar

Varsayılanlar `config.py` dosyasında bulunur. Komut satırı seçenekleri ilgili ayarı o çalıştırma için değiştirir.

| Ayar | Varsayılan | Açıklama |
| --- | --- | --- |
| `--fps` | `30` | Yakalama döngüsünün hedef hızı. İşlem uzadığında gerçek hız daha düşük olabilir. |
| `--threshold` | `20` | Mutlak gri seviye farkı bu değeri aşan analiz pikselleri değişmiş sayılır. |
| `--min-area` | `64` | Bölgenin kabulü için kutu içindeki değişen piksellerin orijinal çözünürlükte kapladığı tahmini minimum alan. |
| `--kernel-size` | `5` | Analiz çözünürlüğünde kare morfoloji çekirdeğinin pozitif, tek sayı kenar uzunluğu. `1` morfolojinin etkisini kaldırır. |
| `--scale` | `0.5` | Analiz çözünürlüğünün yakalanan görüntüye oranı. `1` tam çözünürlükte analiz yapar. |
| `--monitor` | Birincil monitör | `--list-monitors` çıktısındaki numara ile seçilir. |
| `close_gaps` | `True` | Genleşmeyi izleyen morfolojik kapamayı etkinleştirir. `config.py` üzerinden değiştirilir. |

## Değişim analizi ve ölçümler

MSS çıktısı BGR'ye dönüştürülür. Algılayıcı gri kareyi istenirse küçültür, önceki kareye göre mutlak fark alır ve eşikleme ile ikili maske oluşturur. Genleşme ve kapama yakın değişimleri bir araya getirir. Dış konturların dikdörtgenleri minimum alan filtresinden geçer ve orijinal kare boyutlarına dönüştürülür. Dikdörtgenler `(x, y, genişlik, yükseklik)` biçimindedir ve yakalanan görüntünün sol üstüne göredir. İlk kare ve boyutu değişen ilk kare tam bölge olarak döner. Aynı karelerde bölge listesi boştur. Gri seviyesi aynı kalan renk değişimleri ve küçültme sırasında kaybolan küçük detaylar algılanmayabilir.

Yakalama süresi MSS işlemini ve BGR dönüşümünü kapsar. Karşılaştırma süresi değişim analizini kapsar. Toplam süre bu iki ölçümün toplamıdır. Pencereye çizim ve FPS için bekleme toplam süreye dahil değildir. Gerçek FPS en son 30 kare aralığının zaman damgalarından hesaplanır. Değişim yüzdesi genleşmeden ve bölge filtresinden önce, eşik üstü analiz piksellerinin oranıdır. Bu yüzden bölge sayısı sıfırken küçük bir değişim yüzdesi görülebilir. İlk karenin tam ekran analizi ekranda `%100` olarak gösterilir.

## Yerel OCR modelleri

CPU üzerinde `PP-OCRv5_mobile_det` metin bölgelerini bulur. `latin_PP-OCRv5_mobile_rec` Türkçe ve İngilizce dahil Latin alfabeli metni tanır. Kurulu çalışma klasöründe modeller `.ocr-models` altında hazırdır. Yeni bir kopyada aşağıdaki tek seferlik indirmeyi çalıştırın. Çalışan uygulama yerel model dosyalarını kullanır ve eksik dosya varsa önizlemede hata gösterir.

```powershell
$ssgModels = '.ocr-models'
$ssgSource = 'https://paddle-model-ecology.bj.bcebos.com/paddlex/official_inference_model/paddle3.0.0'
New-Item -ItemType Directory -Force $ssgModels | Out-Null
foreach ($ssgName in 'PP-OCRv5_mobile_det', 'latin_PP-OCRv5_mobile_rec') {
    $ssgArchive = Join-Path $env:TEMP "${ssgName}_infer.tar"
    curl.exe -fL --retry 2 -o $ssgArchive "$ssgSource/${ssgName}_infer.tar"
    if ($LASTEXITCODE -ne 0) { throw "Model indirilemedi $ssgName" }
    tar.exe -xf $ssgArchive -C $ssgModels
    if ($LASTEXITCODE -ne 0) { throw "Model arşivi açılamadı $ssgName" }
}
```

## OCR önizlemesi

```powershell
.\.venv\Scripts\python.exe main.py --ocr
```

- **O** yakalanan karenin tamamını tarar. **R** son tespit edilen değişim bölgelerini mevcut kare üzerinde tarar. Bir fiziksel ekran bölgesi yakalanıyorsa **O** o bölgenin tamamını tarar.
- Turuncu dörtgenler OCR sonucunu gösterir. Kare numarası, bulunan metin sayısı ve tarama süresi üst satırda görünür. Kutular taranan kareye aittir. Arka planda yeni kareler yakalanmaya devam eder. **L** canlı görüntüye döner.
- Model ilk taramada bir kez yüklenir. Tek bir yerel OCR süreci, modelin Python ekran yakalama döngüsünü bekletmesini önler. Tarama sürerken yeni tuş istekleri kuyruğa eklenmez. Bu sırada **Q** pencereyi kapatır ve program etkin tarama bitince çıkar. Hata ve başarılı boş sonuç ayrı gösterilir. Terminalde yalnızca durum, ölçümler ve sayı bulunur.

| Ayar | Varsayılan | Açıklama |
| --- | --- | --- |
| `--ocr-preprocess` | `original` | Orijinal BGR görüntüyü kullanır. `gray` ve `otsu` deneme seçenekleridir. |
| `--ocr-scale` | `1.0` | OCR girdisini 1 ile 4 arasında büyütür. Dönen koordinatlar büyütme öncesi boyuta dönüştürülür. |
| `--ocr-padding` | `48` | Değişim kutusunun dört yanına, kaynak sınırları içinde eklenecek bağlam payı. |

`OcrEngine.scan` tam kare veya dikdörtgen listesi alır. Her sonuç metin, güven skoru, dört köşe ve bunları çevreleyen kutuyu içerir. Koordinatlar kırpma ve büyütme öncesindeki kaynak karenin sol üstüne göredir. `--region` ile ekranın bir bölgesi yakalanıyorsa masaüstü koordinatları için yakalama bölgesinin başlangıç konumunu ekleyin. Örtüşen kırpmalarda aynı konumu gösteren sonuçlar birleştirilir ve yüksek güvenli sonuç tutulur. Bağlam payı dar kaldığında uzun bir metin satırı parçalı okunabilir.

Terminalde `model` ilk yükleme süresini, `ilk tahmin` ilk model çağrısını ve `tahmin` o taramadaki model çağrılarının toplamını gösterir. Tarama süresi hazırlama ve koordinat dönüşümü de dahil olmak üzere ölçülür. `girdi` alanı modele verilen kare veya kırpmaların boyutlarını listeler. `yakalama ... FPS` tarama sırasında ölçülen kare hızıdır ve yeterli kare aralığı olduğunda gösterilir. Açık ve kapalı FPS karşılaştırması için aynı ekran ve önizleme ayarlarını kullanın.

## Hassas veri tespiti

```powershell
.\.venv\Scripts\python.exe main.py --sensitive
```

`--sensitive` OCR önizlemesini de açar. **O** ile tam kareyi, **R** ile son değişim bölgelerini tarayın. **L** canlı görüntüye döner. Hassas veri kutuları yalnızca taranan karede görünür. Önizleme doğrulanmış eşleşmeleri, biçimsel adayları ve bağlama dayalı şüpheleri farklı renk ve etiketlerle gösterir. Geçersiz eşleşmeler motor çıktısında tutulur. Önizlemedeki tespit sayısına dahil edilmez. Tanılama etiketleri kategori ve durum içerir. Üst satırda tespit sayısı ve OCR'dan ayrı tespit süresi bulunur.

| Kategori | Kural | Başarılı sonuç |
| --- | --- | --- |
| T.C. kimlik numarası | İlk basamak sıfır olamaz. 10. basamak `(7 × tek konumların toplamı − çift konumların toplamı) mod 10` ile bulunur. 11. basamak ilk on basamağın toplamının mod 10 değeridir. | Sağlama doğrulandı |
| Kart | 13–19 basamağı ve Luhn sağlamasını kontrol eder. Aynı rakamın tekrarından oluşan dizileri ve baştaki sıfırı eler. | Sağlama doğrulandı |
| IBAN | SWIFT kaydındaki 89 IBAN öneki için ülkeye özgü uzunluk, karakter yapısı ve MOD-97 sonucu kontrol edilir. TR için sıfır rezerv hanesi ve mevcut OCR düzeltme kuralları da uygulanır. | Sağlama doğrulandı |
| E-posta | Yaygın ASCII kullanıcı adı ve alan adı biçimlerini, nokta ve `@` çevresindeki OCR boşluklarını destekler. | Biçimsel aday |
| Telefon | `5XX`, `05XX` ve `+90` ile başlayan Türkiye mobil numarası biçimlerini denetler. | Biçimsel aday |
| Parola | `password`, `passwd`, `pwd`, `parola`, `şifre`, `sifre` ve `secret` gibi etiketlerin yanındaki açık değeri arar. Tanınan parola etiketinin yanındaki düzenli nokta veya yıldız dizisi, dolu bir parola alanı olarak etiketle birlikte kapatılır. Boş alanlar ve metin yer tutucular elenir. | Bağlama dayalı şüphe |
| API anahtarı | GitHub klasik token ve AWS erişim anahtarı kimliği biçimlerini arar. `api_key`, `access_token`, `authorization` ve benzeri etiketlerin yanındaki genel değerleri de değerlendirir. | Bilinen biçim için aday, genel değer için şüphe |

Sağlamalar dizinin matematiksel tutarlılığını gösterir. Adaylar ve şüpheler de sonraki aşamada uygulanacak maskeleme politikasına girdi olabilir. Bu aşama doğrulama için ağ isteği yapmaz. Numara ve önek kuralları için [TCMB IBAN Tebliği](https://www.tcmb.gov.tr/wps/wcm/connect/EN/TCMB%20EN/Bottom%20Menu/IBAN/Communique), [ITU Türkiye numara planı](https://www.itu.int/dms_pub/itu-t/opb/sp/T-SP-OB.1145-2018-OAS-PDF-E.pdf), [GitHub token biçimleri](https://github.blog/changelog/2021-03-04-authentication-token-format-updates/) ve [AWS anahtar önekleri](https://docs.aws.amazon.com/IAM/latest/UserGuide/reference_identifiers.html).

Motor (`sensitive.py`) `OcrResult` ile kare kimliği ve boyutunu alır. Yakın kutuları satır içinde soldan sağa sıralar ve iki satırda devam eden değerleri değerlendirir. Etiketli ve hizalı IBAN için üç satırı birleştirir ve MOD-97 doğrulaması ister. Etiket ve değer ayrı OCR kutularında olabilir. Eşleşmenin karakter aralığı kaynak OCR bloğuna bağlanır. Tespit kutusu değerin geçtiği tüm blokları kapsar. Aynı bloktaki komşu metin de maskelenebilir.

QR maskesi içeriği çözmeden uygulanır. Kare sınırında iki konum işareti ve aralarındaki zamanlama çizgisi görülebiliyorsa kısmi kod da maskelenebilir. Önceden tespit edilen bir QR kaydırılırsa birebir piksel eşleşmesi, görünen parçanın maskesini taşıyabilir. İlk karede çok küçük veya tek işaretli parçalar kaçabilir.

`--sensitive-padding` tespit kutusunun her kenarına eklenecek piksel payını ayarlar. Varsayılan `12` piksel, önceki tam ekran ve bölgesel OCR denemesinde gözlenen `9×8` piksel konum farkını dikkate alır. Kutu kaynak kare sınırlarında kırpılır. Aynı konumdaki mükerrer sonuçlar tekilleştirilir. Farklı ekran konumlarındaki tekrarlar ayrı bölgeler olarak tutulur.

TCKN ve kart etiketi varsa `O/0`, `I/l/1`, `S/5`, `B/8` karışıklıklarından en fazla iki karakter düzeltilir. Beklenen sağlama geçerse bulgu şüpheli sayılır ve varsayılan maskeleme uygulanır. Açık seri numarası ve ürün kodu etiketleri kart veya telefon yanlış alarmlarını azaltır. OCR'ın kaçırdığı veya yanlış okuduğu değerler, birbirinden uzak etiket ve değerler, hizasız satırlar ve etiketsiz sayısal referanslar hata kaynağı olmaya devam eder.

`API key` ve `API token` etiketleri `:` veya `=` ile biten ayrı bir OCR bloğundaysa aynı satırdaki komşu değer bloğuyla eşleştirilebilir. Kural dikey hizayı, en fazla 160 px ve küçük kutu yüksekliğinin altı katı yatay boşluğu, ayrıca tek parçalı harf ve rakam içeren değer biçimini denetler. Eşleşme şüpheli sayılır. Bilinen GitHub/AWS biçimleri biçimsel aday olarak değerlendirilir.

## Aşama 8 doğrulaması

16 yeni sentetik kare, Aşama 7'nin 42 kayıtlı karesiyle birlikte test edildi. Karşılaştırmalar, pencere paylaşımı sonuçları ve Discord, Zoom ve Teams için manuel test adımları Türkçe teknik raporda bulunuyor. [Teknik rapor](stage8_report.md) · [Yeni karelerin anotasyonları](stage8_dataset/annotations.json)

```powershell
.\.venv\Scripts\python.exe stage8_benchmark.py --suite existing
.\.venv\Scripts\python.exe stage8_benchmark.py
.\.venv\Scripts\python.exe stage8_benchmark.py --suite cost
.\.venv\Scripts\python.exe stage8_desktop.py 'C:\Program Files\Google\Chrome\Application\chrome.exe'
.\.venv\Scripts\python.exe stage8_desktop.py 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe'
```

Masaüstü deneyi etkileşimli Windows oturumunda Node.js'in yerleşik `WebSocket` desteğini kullanır. Geçici tarayıcı profili yalnızca sentetik test penceresini seçer ve video karesini tarayıcı belleğinde değerlendirir. Tam masaüstü paylaşımını seçmeyin.

## Aşama 9 performans ve kararlılık ölçümleri

Canlı profilleme, Qt olay döngüsünde kaynak keşfi, yakalama, OCR işçisi, model yükleme, onay, çizim ve tarayıcı gözlemini ayrı ölçer. [Teknik rapor](stage9_report.md)

```powershell
.\.venv\Scripts\python.exe stage9_profile.py 'C:\Program Files\Google\Chrome\Application\chrome.exe'
.\.venv\Scripts\python.exe stage9_profile.py 'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe' --hold 1800
.\.venv\Scripts\python.exe stage9_copy_probe.py
```

## Aşama 7 OCR ve maskeleme deneyi

Geliştirme ve değerlendirme kümeleri 42 üretilmiş ekran görüntüsü içerir. Anotasyonlarda sentetik değer, kategori, beklenen durum ve kaynak karedeki piksel kutuları bulunur. Hareket dizileri tam tarama ve bölgesel taramada aynı piksellerle çalışır. Deney OCR metin tanımasını, kategori tespitini, beklenen kutuların siyahla kaplanmasını ve normal metin kaybını ayrı ölçer. [Teknik rapor](stage7_report.md) · [Anotasyonlar](stage7_dataset/annotations.json)

```powershell
.\.venv\Scripts\python.exe robustness.py --export stage7_dataset
.\.venv\Scripts\python.exe robustness.py > stage7_results\run.jsonl
.\.venv\Scripts\python.exe robustness.py --summary stage7_results\run.jsonl
.\.venv\Scripts\python.exe robustness.py --variant geometry
.\.venv\Scripts\python.exe robustness.py --variant scale
```

## Sentetik değerlendirme

```powershell
.\.venv\Scripts\python.exe -m sensitive_eval
```

Değerlendirme, normalize edilmiş değeri ve kategorisi aynı olan tespitleri altın etiketlerle kare içinde bire bir eşler. Güvenlik payı eklenmeden önceki OCR kutuları için IoU en az `0.50` olmalıdır. Biçimsel adaylar, şüpheliler ve doğrulanmış sonuçlar pozitif sayılır. Geçersiz sonuçlar pozitif sayılmaz. Çıktı yedi kategori için TP, FP, FN, Precision, Recall, F1 ve yalnızca tespit süresini gösterir. Tespit süresi, 38 sentetik OCR karesinin 100 tekrarından ölçülür. Örnekler hatalı OCR karakterleri ve biçimce aynı görünebilen etiketsiz telefon, kart ve referans değerleri içerir. Sonuçlar bu sentetik veri kümesiyle sınırlıdır.

## Maskeli geliştirme önizlemesi

```powershell
.\.venv\Scripts\python.exe main.py --masked
```

OCR otomatik çalışır. İlk onaylı kareye kadar görüntü alanı siyahtır. Sonraki taramalarda ve analiz hatalarında son onaylı görüntü korunur. Kaynak veya çözünürlük değiştiğinde yönetici önceki görüntüyü ve bekleyen işi bırakır. Yeni kaynak ilk kez işlenene kadar görüntü alanı yeniden siyahtır. **Q** veya **X** ile çıkılır. Uygulama, pencere kapandıktan sonra devam eden OCR işini sonlandırmak için işçinin tamamlanmasını bekleyebilir.

Maskeleme, karenin kopyasını alır ve kapsama alanındaki BGR piksellerini tamamen siyaha çevirir. OCR'nin büyüttüğü görüntüden alınan koordinatlar, OCR motorunda kaynak çözünürlüğüne geri eşlenir. Maske, ilgili bütün kaynak blokların dikdörtgenlerini kapsar. Örtüşen kutular birleştirilir. Birleştirme ve tam blok kullanımı komşu metni de kapatabilir. Varsayılan `--sensitive-padding 12` her kenara bir kez uygulanır ve sonuç kare sınırlarına kırpılır. Kapsaması gereken bölgenin koordinatları geçersizse kare onaylanmaz.

| Tespit durumu | Varsayılan davranış |
| --- | --- |
| Sağlaması doğrulanmış | Siyah maske |
| Biçimsel aday | Siyah maske |
| Bağlama dayalı şüphe | Siyah maske |
| Geçersiz eşleşme | Görüntü olduğu gibi kalır |

Bir OCR karakter hatası gerçek bir hassas değerin geçersiz görünmesine neden olabilir. Geçersiz adayları da kapatmak için `--mask-invalid` seçeneğini ekleyin. Kod düzeyinde durumlar `MaskPolicy.statuses`, piksel payı `MaskPolicy.padding` üzerinden ayarlanır. 12 piksel, deneydeki 9 piksel yatay ve 8 piksel dikey sapmayı kapsadı. Daha büyük sapmalarda güvenlik payı ayrı değerlendirilmelidir.

Kare durumları `bekliyor`, `analiz ediliyor`, `işlendi`, `başarısız` ve `eski veya geçersiz` olarak izlenir. `SafeFrameManager` yalnızca tam yakalama alanı üzerinde OCR uygulanmış kareleri kabul eder. `--region` kullanıldığında bu alan seçili bölgenin tamamıdır. İşçinin döndürdüğü kare kimliği, kaynak ve boyut bekleyen kayıtla eşleşmelidir. Tespit sonucu aynı kimliği taşır. Tek OCR işi çalışırken gelen diğer kareler OCR için sıraya alınmaz. Maskeli pencere yalnızca yöneticinin onayladığı görüntüyü veya siyah bekleme görüntüsünü alır.

Terminalde `tespit`, `maskeleme` ve `üretim` süreleri ayrı ölçülür. `üretim`, OCR yanıtını aldıktan sonra kareyi doğrulama, tespit etme ve maskeleme süresidir. `OCR dahil` süre yakalama başlangıcından onaya kadar ölçülür ve ilk model yüklemesini kapsayabilir. `güncelleme`, ardışık iki onay arasında geçen süreyi ve karşılık gelen Hz değerini gösterir. Önceki görüntünün tekrar çizilmesi yeni güncelleme sayılmaz. Yakalama FPS'i ayrı ölçülür.

Bu geliştirme modu, incelenmemiş bir karenin onaylı çıkışa geçmesini engeller. OCR'ın hiç görmediği bir metin, eksik bir OCR kutusu veya tespit kurallarının kaçırdığı bir eşleşme maskesiz kalabilir. Başarılı ve boş OCR sonucu modelin o karede metin döndürmediğini bildirir. Farklı ekranlar, yazı boyutları ve OCR hatalarıyla kapsam ölçümü yapılmalıdır.

## Testler

Final Windows test komutları, veri kapsamı ve başarısız senaryolar [Aşama 15 yeniden üretim dosyasında](stage15_results/reproduce.md) yer alır.

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Testler sentetik karelerle değişim tespitini, OCR koordinatlarını, hassas veri kurallarını, maske piksellerini ve güvenli görüntüye geçişi denetler. Qt testleri siyah başlangıç, yeniden boyutlandırma, kaynak değişimi, eski kare reddi, pencereyi yeniden açma ve kapanışı kapsar. `tests/test_robustness.py` kontrollü OCR hatalarını ve piksel düzeyinde maske kapsamını denetler. `tests/test_ocr_integration.py` yerel CPU modeliyle tam ve bölgesel OCR'dan onaylı maske çıkışına kadar hattı çalıştırır. Model dosyaları hazır değilse gerçek OCR testleri atlanır.

## Final sınırlamalar ve lisanslar

Projenin kendi kaynak kodu [GNU Affero General Public License sürüm 3](LICENSE) kapsamında dağıtılır. Üçüncü taraf bileşenler ve model ağırlıkları sağlayıcılarının lisanslarına tabidir.

- Ultralytics YOLOE-26 ağırlıkları için [Ultralytics lisans koşulları](https://www.ultralytics.com/license) uygulanır. Meta SAM 2 ağırlıkları [Apache-2.0](https://github.com/facebookresearch/sam2#license) kapsamındadır. Model ağırlıkları bu depoda dağıtılmaz.

- Tek fiziksel monitörde paylaşım penceresi kaynakla çakışırsa geri besleme koruması son onaylı kareyi tutar. Tam monitörü aynı anda kullanmak için paylaşım penceresine ayrı ekran gerekir. Tek ekranla çalışırken ayrılmış bir kaynak bölgesi seçilebilir.
- OCR küçük veya düşük kontrastlı metni, eksik etiketleri ve yeni biçimleri kaçırabilir. Kategori ayarları ile deneysel görsel modelin kapsamı ayrıdır. Sentetik koşularda gözlenen maske kapsamı tüm ekranlar için güvenlik garantisi vermez.
- PySide6 Essentials yerel paketinde LGPL-3.0, GPL-2.0 veya GPL-3.0 seçenekleri belirtilir. Qt modüllerinin kendi lisans koşulları uygulanır. [Qt for Python lisansları](https://doc.qt.io/qtforpython-6/licenses.html)
- MSS ve DXcam MIT, OpenCV 4.10 ile PaddleOCR/PaddlePaddle Apache-2.0 lisanslıdır. NumPy BSD-3-Clause, RapidOCR Apache-2.0 ve ONNX Runtime MIT lisanslıdır. [MSS](https://github.com/BoboTiG/python-mss/blob/main/LICENSE) · [DXcam](https://github.com/ra1nty/DXcam/blob/main/LICENSE) · [OpenCV](https://github.com/opencv/opencv/blob/4.10.0/LICENSE) · [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR/blob/main/LICENSE) · [PaddlePaddle](https://github.com/PaddlePaddle/Paddle/blob/develop/LICENSE) · [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) · [RapidOCR](https://github.com/RapidAI/RapidOCR/blob/main/LICENSE) · [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE)
- Screenpipe RF-DETR v11 ağırlığı, Screenpipe atfıyla CC BY-NC 4.0 kapsamındadır. Ticari kullanım için model sağlayıcısının lisans koşulları geçerlidir. Sonuç arşivi model dosyalarını içermez. [Screenpipe model kartı](https://huggingface.co/screenpipe/pii-image-redactor) · [Ağırlık lisansı](https://huggingface.co/screenpipe/pii-image-redactor/blob/main/LICENSE) · [Sürüm manifesti](stage13_results/model_manifest.json)
