# SensitiveScreenGuard Aşama 15

## Sonuç

Windows 11 ve NVIDIA RTX 5060 Laptop GPU üzerinde aynı sentetik 720p sahnede tarayıcıda gözlenen farklı maskeli kare hızı **7,87 → 10,50 kare/sn** yükseldi. Yaklaşık %33 artış ölçüldü. Kaynak 30 farklı kare/sn civarında üretim yaptı. Onay ve tarayıcı sunumunda tekrar eden kareler ayrı sayılmadı. **15 ve 25–30 kare/sn hedeflerine ulaşılamadı.** [Ölçüm özeti](stage15_results/stream_summary.json)

| 720p Chrome, yaklaşık 8 saniyelik kaydırma | Kaynak FPS | Yakalama FPS | Farklı ham FPS | Farklı onay FPS | Tarayıcıda farklı maskeli FPS | Medyan/p95 gecikme | En uzun aralık | İlk onay |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Başlangıç, Performans | 29,72 | 29,70 | 22,40 | 9,24 | 7,87 | 228/314 ms | 0,355 sn | 6,57 sn |
| Final, Performans | 30,12 | 32,42 | 23,30 | 10,62 | 10,50 | 221/311 ms | 0,246 sn | 7,35 sn |
| Final, Performans ayrıntılı profil | 29,80 | 33,70 | 24,09 | 11,67 | 11,67 | 214/274 ms | 0,255 sn | 6,33 sn |
| Dengeli | 30,11 | 33,25 | 23,30 | 10,74 | 10,62 | 220/319 ms | 0,278 sn | 6,77 sn |
| Yüksek koruma, hizalama sonrası | 29,84 | 33,10 | 26,30 | 7,87 | 7,74 | 241/292 ms | 0,227 sn | 15,02 sn |

Gecikme, sentetik olaydan tarayıcıda aynı kare işaretçisi görülene kadar ölçüldü. En uzun aralık ölçüm başlangıcı ve sonunu da kapsıyor. İlk onay değerleri süreç başlatma ve yerel model hazırlığı içeriyor. Varyans nedeniyle ayrıntısız süreçlerin soğuk başlangıcında iyileşme gösterilemedi. [Başlangıç](stage15_results/baseline_reference.jsonl) · [Final Performans](stage15_results/final_performance.jsonl) · [Dengeli](stage15_results/balanced.jsonl) · [Final Yüksek koruma](stage15_results/high_safe_alignment.jsonl)

| Koşu | Ortalama OCR girdi pikseli | Tam/kısmi/açık kutu | GPU medyanı | VRAM tepe |
| --- | ---: | ---: | ---: | ---: |
| Başlangıç | 160.224 | 222/0/0 | %3 | 686 MiB |
| Final Performans | 151.688 | 255/0/0 | %3 | 639 MiB |
| Dengeli | 164.220 | 258/0/0 | %3 | 639 MiB |
| Final Yüksek koruma | 878.607 | 189/0/0 | %21 | 866 MiB |

Kutu sayıları yayımlanan karelerdeki toplamdır. GPU ve VRAM örnekleri aygıt genelindedir. Uygulama, işçi ve tarayıcı CPU/RSS örnekleri her ham kayıtta ve özette ayrıdır. CPU yüzdesi bir mantıksal çekirdeğe göre hesaplanır. [Sayısal kaynak örnekleri](stage15_results/stream_summary.json)

## Darboğazlar ve düzeltmeler

En büyük düzenli maliyet OCR'da kaldı. Final Performans'ta OCR medyanı 29,7 ms idi. Canlı plan medyanı 15,09’dan 11,34 ms’ye, piksel farkı 2,86’dan 1,49 ms’ye düştü. DXcam tam monitör keşfini fiziksel kimlik denetimiyle daha seyrek yapıyor. Qt paylaşım çizimi hafifti. Onayların ekranda kuyruklanmasını azaltmak için pencere sunumu panel takviminden ayrıldı. OpenCV iş parçacığı sayısını azaltmak bütün işlemlerde daha iyi sonuç vermedi. [Bileşen bazında ölçüm ve Graphify ilişkileri](stage15_results/timing_audit.md)

İlk `high_serial` ve `high_parallel` koşularında yaklaşık sekiz saniyelik akışta her biri 13 onay reddi ve sıfır yeni tarayıcı karesi üretti. Yakalama ve OCR sürüyordu. Aynı senaryonun neden alanı açık tekrarlarında ret “Hassas alan kapsamı” olarak kaydedildi. Tam tarama çıktısındaki yeni kutular önceki konumları güvenli bırakmak için yeterli kanıt üretmiyordu. Düzeltmede, tam OCR sonrasında önceki korumalar yalnızca birebir piksel hizalaması, taşınmış kutu kapsamı ve açık kalan piksellerin doğrulanmasıyla çözülüyor. Başarısız doğrulamada son onaylı kare tutuluyor. Düzeltmeden sonra 63 onay ve 62 farklı tarayıcı karesi kaydedildi. [Seri ilk koşu](stage15_results/high_serial.jsonl) · [Paralel ilk koşu](stage15_results/high_parallel.jsonl) · [Nedenli seri tekrar](stage15_results/high_serial_retry.jsonl) · [Düzeltme doğrulaması](stage15_results/high_safe_alignment.jsonl)

Paralel OCR ve görsel model deneyinde işçi medyanı ilk karşılaştırmada 77,4 → 78,2 ms ve p95 101,4 → 110,7 ms oldu. İkinci çiftte paralel süre daha kısaydı. İki çiftte de eski kapsam kontrolü yayın yapmadığından uçtan uca karşılaştırılamadı. Sonuçta tutarlı bir kazanç görülmedi ve sıralı yürütme korundu. Hazır GPU işinde zaman aşımı sınırlandı. Uygulamanın uzun süre aynı kareyi tuttuğu durum arayüzde gösteriliyor. [İkinci seri](stage15_results/high_serial_retry.jsonl) · [İkinci paralel](stage15_results/high_parallel_retry.jsonl)

## Varsayılan ve sınırlamalar

- DXcam ile yerel GPU ortamı bulunduğunda yeni kurulum **Performans** profiliyle açılır. Mevcut kullanıcı tercihleri korunur. Deneysel görsel ve akıllı alan özellikleri diğer profillerde seçilebilir. GPU kullanılamadığında PaddleOCR CPU, DXcam kullanılamadığında MSS yolu bulunur.
- Tek fiziksel monitörde `WDA_EXCLUDEFROMCAPTURE` DXcam ve MSS’nin alttaki sentetik kaynağı görmesini sağladı. Chrome ve Edge paylaşım akışı eski görüntüde kaldı. Üretim kodunda geri besleme koruması ve seçili bölgeyle kullanım korundu. Sanal kamera, kamera girişi kabul eden uygulamalara ayrı bir yol sunar ve bu sürüme entegre edilmedi. [Chrome](stage15_results/affinity_chrome.jsonl) · [Edge](stage15_results/affinity_edge.jsonl) · [Windows pencere dışlama](https://learn.microsoft.com/en-us/windows/win32/api/winuser/nf-winuser-setwindowdisplayaffinity) · [OBS sanal kamera](https://obsproject.com/kb/virtual-camera-guide)
- Optik tespit, etiket veya model kapsamı sınırlı olduğunda hassas alan kaçırabilir. Deneylerde görülen sıfır açık kutu yalnızca tabloda belirtilen sahneler içindir. Screenpipe ağırlığı ayrı CC BY-NC 4.0 koşullarına tabidir. [Lisans](https://huggingface.co/screenpipe/pii-image-redactor/blob/main/LICENSE)

## Otomatik doğrulama ve doğruluk

- Tam pakette CPU ve GPU OCR korpusları etkinleştirildi. 333 test geçti ve 4 yerel Windows seçimi atlandı. Bir Qt ayar testi Windows geçici dizinine erişim hatası aldı. Aynı test proje içindeki ayrılmış geçici dizinle tekrar çalıştırıldığında geçti. Toplam 334 farklı otomatik test doğrulandı. [Tam paket ve korpuslar](stage15_results/pytest_final_verified.txt) · [Tek test tekrarı](stage15_results/pytest_settings_retry.txt)
- MSS + PaddleOCR CPU Chrome akışı ile 11, 15, 23 ve 27 numaralı IBAN vakalarının canlı DXcam/GPU doğrulaması tamamlandı. Manuel maske, kaynak değişimi, acil karartma ve yeniden başlatma canlı 720p oturumunda görüldü. [MSS ve CPU](stage15_results/mss_cpu.jsonl) · [Dört IBAN](stage15_results/iban_regressions.jsonl) · [Manuel maske görüntüsü](stage15_results/chrome_manual.png)
- Çıkış kodu 1 olan ilk iki hız denemesinde sentetik kaynak işaretçilerinin DPI doğrulaması kareleri reddetti. Bu koşular hız karşılaştırmasına alınmadı. İlk 1080p yerleşiminde paylaşım penceresi kaynakla çakıştı. Sonraki yerleşimde sentetik giriş onaylanmadı. Yarıda kesilen önceki 1080p çıktı sayısal başarıya katılmadı. [Çıkış kayıtları](stage15_results/live_exit.txt)

### Akademik değerlendirme

| Yöntem | Sentetik yayımlanan kare | Yayımlanan kutularda kesinlik / duyarlılık / F1 | Sentetik tam/kısmi/açık kutu | Normal metin pikseli maskelenen | ScreenLeak tam/kısmi/açık |
| --- | ---: | ---: | ---: | ---: | ---: |
| OCR | 10/14 | %100 / %100 / %100 | 47/0/0 | %48,14 | 5/0/3 |
| Bölgesel OCR ve hareket | 10/14 | %100 / %100 / %100 | 47/0/0 | %46,88 | 5/0/3 |
| OCR ve görsel PII | 10/14 | %85,71 / %100 / %92,31 | 48/0/0 | %51,84 | 8/0/0 |
| Tam hibrit | 10/14 | %85,71 / %100 / %92,31 | 48/0/0 | %50,63 | 8/0/0 |

Her yöntemde dört sentetik geçiş eski alan kapsamını doğrulayamadığı için yayımlanmadı. Bu geçişlerdeki 8–9 beklenen değer, yayımlanan kare metriğinin dışında ve ayrı sayılmıştır. Yayımlanan kutularda semantik eşleştirme kategori ve en az %80 kutu kapsamı kıstası kullandı. Hibritte e-posta kesinliği %55,56, duyarlılığı %100 ve F1'i %71,43 oldu. Diğer altı kategoride yayımlanan bu küçük örneklemde doğru eşleştirme yapıldı. Bir e-posta alanına gelen birden çok tahmin birebir eşleştirmede ayrı tahmin sayılır.

Dış örnekler beş ScreenLeak görüntüsü ve sekiz etiketli alanla sınırlıdır. Etiketler her olası hassas ve negatif alanı kapsamadığından dış kesinlik, F1 ve gereksiz maske oranı hesaplanmadı. Hibritte sekiz alanın tamamı siyah geometriyle kapandı, bunların altısı kesin kategori eşleşmesi aldı. Genel görsel gizli alan kutusu, iki API anahtarını örttüğü hâlde API anahtarı sınıfı olarak sayılmadı. Sentetik normal metinle çakışma, OCR kutusundaki etiket kısımlarını ve güvenlik payını da içerir. Bu oran sürümün kalan sınırlamasıdır. [Akademik ham değerlendirme ve kategori tablosu](stage15_results/academic_verified.json)

### Kararlılık ve yerel Windows kontrolleri

- Chrome ve DXcam/GPU ile son 720p koşusunun kararlılık bölümü **300,002 saniye** sürdü. 56 sentetik içerik değişikliğinin tamamı aynı işaretçi ve maske doğrulamasıyla tarayıcıda gözlendi. Olay gecikmesi medyan/p95 246/307 ms idi. Bu senaryonun sabit sahneleri arasındaki beklemeler planlıdır. Manuel maske, acil karartma, devam ve kaynak değişimi doğrulandı. Oturum ve işçi kapandı. Önceki koşuda 43 numaralı kare yerelde onaylıyken tarayıcı işaretçisi beklemesi zaman aşımına uğramıştı. Bu ilk koşu başarıya katılmadı. [5 dakika ham kayıt](stage15_results/stability_verified.jsonl) · [İlk kesilen koşu](stage15_results/stability_chrome.jsonl) · [Sentetik manuel maske](stage15_results/chrome_verified_manual.png)
- Ayrı yerel Windows testleri, MSS üzerinden GPU işçisi kesilince PaddleOCR CPU'ya dönüşü ve GPU hazırlığı sırasında pencere kapanınca çalışan sürecin sonlanmasını doğruladı. BAT başlatıcısı, %120 ölçekli tek monitörde fareyle bölge seçimi ve Ctrl+Shift+F12 tekrar geçti. Fiziksel çoklu monitör testi yapılmadı. [GPU → CPU](stage15_results/native_mss-gpu.txt) · [Hazırlıkta kapanış](stage15_results/native_gpu-close.txt) · [Başlatıcı](stage15_results/launcher_smoke.txt)

| 720p kısa ölçüm | Uygulama CPU medyanı / RAM tepe | OCR işçisi CPU medyanı / RAM tepe | Tarayıcı CPU medyanı / RAM tepe |
| --- | ---: | ---: | ---: |
| Başlangıç | %66,9 / 595 MiB | %29,2 / 1.721 MiB | %40,7 / 884 MiB |
| Final Performans | %69,8 / 597 MiB | %36,3 / 1.708 MiB | %73,7 / 868 MiB |
| Dengeli | %96,5 / 599 MiB | %38,9 / 1.863 MiB | %51,1 / 873 MiB |
| Final Yüksek koruma | %75,0 / 597 MiB | %79,0 / 2.232 MiB | %10,8 / 855 MiB |

### Edge, 1080p ve hazır model açılışı

- Edge 720p canlı pencere paylaşımında iki farklı sentetik görüntünün altı beklenen alanı maskeli görüldü ve oturum kontrollü kapandı. Arka planda GPU hazırlığı 7,75 sn sürdü ve yakalanan kare sayısı sıfırdı. Başlat komutundan ilk yerel onaya 691 ms, tarayıcıya 776 ms geçti. Bu ölçüm hazır modelle düğme sonrası beklemeyi gösterir. Modelin soğuk yüklenme süresi ayrıdır. [Edge 720p](stage15_results/edge_720_verified.jsonl)
- 1920 × 1080 çevrimdışı tekrarında hareket kapalı ve açıkken yedişer kare onaylandı. İşaretlenen açık alan bulunmadı. İşlenen OCR pikseli 4.577.880'den 2.926.080'e indi. Canlı 1080p doğrulaması tek monitördeki pencere yerleşimi, sentetik giriş veya tarayıcı başlangıç görüntüsü kontrolünde kaldı. 1080p tarayıcı performansı bu nedenle açık bir doğrulama maddesidir. [1080p yerel tekrar](stage15_results/replay_1080_verified.json) · [1080p son pencere denemesi](stage15_results/edge_1080_fit.stderr.txt) · [1080p tarayıcı başlangıç denemesi](stage15_results/edge_1080_verified.stderr.txt)
