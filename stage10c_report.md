# SensitiveScreenGuard | Aşama 10C teknik raporu

**Durum** · Kod incelemesi, düzeltmeler ve regresyon hazırlığı tamamlandı. Windows oturumu kilitli olduğu için Aşama 10C testleri ve performans ölçümleri ertelendi.

## İncelenen malzeme

- Kaynak ve sunum zinciri · `capture.py`, `capture_session.py`, `gui.py`, `share_window.py`
- OCR, bölgesel kapsam ve onay · `ocr.py`, `ocr_worker.py`, `regional.py`, `sensitive.py`, `sensitive_rules.py`, `masking.py`, `safe_frame.py`
- Karşılaştırma ve kaynak kayıtları · [Aşama 10B raporu](stage10b_report.md), [10B değişiklikleri](stage10b_changes.md), [10B ham kayıtları](stage10b_results/), [10A performans raporu](experiments/performance/performance_report.md), [Aşama 9 raporu](stage9_report.md). Ayrıca sentetik düzenekler, ilgili `tests/` modülleri ve yerel DXcam 0.3.0 kaynak kodu incelendi.

## Hata A · DXcam + GPU hızlı kaydırma

**Doğrulananlar.** Chrome, Edge ve ek Chrome dayanıklılık kaydında `11`, `15`, `23`, `27` numaralı sentetik sahneler sırasıyla `12`, `16`, `24`, `28` numaralı OCR işi ve yerel onayla eşleşiyor. Bu onayların tamamında `mode=full`, OCR giriş boyutu 1280×720 ve `error=null`. Yerel altın kutu ölçümünde her sahnede iki alan kapalı, IBAN açık. Tarayıcı kayıtlarında aynı sahne işaretçileri var. Bu dört sahne için tarayıcı karesinden alınmış eşzamanlı maske oranı yok. Yerel açık IBAN bulgusu tarayıcıdan bağımsız. Sentetik kaydırma üreticisi 11 ve 23 için aynı Y ofsetini (112 px), 15 ve 27 için aynı Y ofsetini (160 px) kullanıyor. [Arşiv eşleştirmesi](stage10c_results/archive_analysis.json)

**Açık nedenler.** Arşivde bu karelerin OCR metin blokları, güven değerleri, poligonları, kural bulguları, kaynak nesli ve BGR parmak izi yok. IBAN satırının eksik okunması, etiket veya kutu bağlamının kaybı, DXGI renk aktarımının OCR girdisine etkisi, maske koordinatı ve kare eşleşmesi ihtimalleri bu kayıtlardan kesinleştirilemiyor. Tam tarama çalıştığı için bölgesel önbellek düzeltmesi bu dört vakayı kapsamaz. Aşama 10B kaynak kodundaki sahipli yakalama ve OCR kopyası, kayıtların geçmişte doğru eşleştiğini tek başına ispatlamaz.

## Hata B · MSS + CPU bölgesel kaydırma

**Doğrulananlar.** Chrome (`frame=459`) ve Edge (`frame=440`) kayıtlarında `4` numaralı kaydırma sahnesi bölgesel onay almış, IBAN açık kalmış. Sahne, bir satırlı bilinen IBAN’dan aşağı kaymış iki satırlı IBAN’a geçiyor. Aşama 10B’nin aynı sentetik girdiyi kullanan yeniden oynatmasında CPU bölgesel yolu IBAN’ı açık bırakmış, GPU bölgesel yolu kapatmış. Kaydedilen yedi OCR metni ve kutusu iki yolda da aynı. Bağımsız tam taramada CPU ve GPU’nun altı OCR bloğu kendi aralarında eşleşmiş ve ikisi de alanı kapatmış. Bölgesel IBAN satır kutuları `(50,270,265,24)` ve `(108,294,136,25)`. Tam taramada karşılıkları `(48,268,269,29)` ve `(107,291,138,29)`. Bu kutular, her iki satırın kaydedilen bölgesel OCR’da bulunduğunu gösteriyor. [Arşiv eşleştirmesi](stage10c_results/archive_analysis.json)

**Açık nedenler ve düzeltme.** Ham blokların eşitliği, birleştirilen önceki bağlamın veya son kural adaylarının eşitliğini ispatlamıyor. Bölgesel plan OCR sınırlarını ve eski kutuların kesilmesini kontrol ediyor. Önceki onayda doğrulanmış IBAN bloğunun pikselleri değiştiğinde eski kod, yeni tespit IBAN bağlamını kaybetse bile bölgesel onaya izin verebiliyordu. Yeni kural, ROI tarafından etkilenen önceki doğrulanmış IBAN için değer bloklarıyla kesişen güncel doğrulanmış IBAN bulunamazsa bölgesel sonucu reddediyor. Son onaylı kare korunuyor ve sonraki deneme tam tarama yapıyor. Bu kural kaydırma, gerçek silme ve belirsiz yer değiştirme durumlarında fazladan tam tarama isteyebilir. Bu davranışın arşivdeki vakayı giderdiği, kayıtlı yeniden oynatma ve canlı tekrar bekliyor.

## Kare kimliği, sahiplik ve paylaşım

- DXcam tek çekimde `copy=True` ve `new_frame_only=True` kullanıyor. Kaynak fiziksel monitör ve bölgeye göre doğrulanıyor. Aynı DXGI zaman damgası veya öncekiyle aynı BGR içeriği ayrı OCR işine dönüşmüyor. OCR işçisi, iş başladığında BGR kopyasını alıp dönen kare kimliğini aynı kopyayla bağlıyor.
- Onaydan önce işin kare kimliği, kaynak nesli, fiziksel kaynak ve etkin yakalama motoru denetleniyor. Yayın kararı nesli kilit altında yeniden denetliyor. Kaynak değişiminde önceki onay temizleniyor ve yeni kaynak ilk onayına kadar siyah başlıyor.
- DXcam erişim kaybı veya geri besleme nedeniyle DXcam’in kapanması bölgesel önbelleği iptal ediyor. Aynı kaynağın mevcut onayı tutuluyor. Yeniden açılan DXcam ya da yedek MSS ilk uygun kareyi tam tarıyor. Varsayılan seçim MSS + CPU. DXcam ve MSS manuel seçimleri ile `auto` kullanım kuralları korunuyor.
- Tek aktif OCR işi ve tek en güncel bekleyen kare kullanılıyor. Yeni onay çıkmadığında aynı onaylı karenin görüntülenmesi, yeni paylaşım karesi sayılmaz. Büyük bölgeyi geçici karartma, ham kare gösterimi ve canlı performans ölçümü bu değişikliğin dışında.

## Tanılama ve hareket takibi

`stage10b_live.py --trace-ocr`, yalnızca sentetik düzenekte çalışacak şekilde hazırlandı. İş, OCR yanıtı, tespit ve yayına aktarım kare kimliğiyle bağlanıyor. Kayıtlar kaynak neslini, koordinatlarını ve DXGI zaman damgasını, kopyaların koşuya özel HMAC parmak izini, OCR güvenini ve poligonlarını, birleştirilen blokları ve tespit kategorilerini içeriyor. Ham görüntü, OCR metni veya HMAC anahtarı yazılmıyor. Hedef tarayıcı karelerinin işaretçisi ve maskenin siyah piksel oranları aynı görüntü örneğinden ölçülüyor. Tanılama açıkken oluşan ek maliyet, performans koşularına dahil edilmemeli.

DXGI, değişen dikdörtgenler ile kaynak noktası ve hedef kutusu olan taşıma dikdörtgenleri sunuyor. Kareyi yeniden birleştirirken taşımalar önce uygulanıyor. Birleştirilmiş metadata daha geniş bölgeleri kapsayabiliyor. WebRTC her taşımanın başlangıç ve hedef alanını, ayrıca değişen alanları birlikte güncelliyor ve metadata alınamazsa tüm çıktıyı güncelliyor. Bu işlem görüntü değişimini bildiriyor. OCR alanının içeriğini veya güvenliğini doğrulamıyor. [Microsoft Desktop Duplication API](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/desktop-dup-api) · [WebRTC DXGI uygulaması](https://webrtc.googlesource.com/src/+/634fcb32e34413da621445722df1a21cb44a32c4/webrtc/modules/desktop_capture/win/dxgi_output_duplicator.cc)

Yerel DXcam 0.3.0 katmanı kare zaman damgası ve biriken kare sayısını tutuyor. Kullanımdaki `grab()` arayüzü hareket ve değişim dikdörtgenlerini döndürmüyor. Piksel tabanlı bir deney, son onaylı ham BGR ile aynı kaynaktan yeni sahipli BGR’yi karşılaştırabilir ve eşleşen kaydırma adaylarını OCR bölgelerine öncelik vermek için kullanabilir. Bir adayın kaynak ve hedefi birlikte kapsanmalı, yeni hedefte güncel OCR ve maske üretilmeli. Kaynak/nesil, motor, çözünürlük, ROI, DPI veya dönüşüm değiştiğinde ya da zaman damgasında boşluk, birikme veya örtüşen/çoklu aday görüldüğünde eşleşme iptal edilmeli. Belirsiz kapsam tam taramaya dönmeli. Aşama 10C’de yayın hattına hareket takibi eklenmedi. [DXcam 0.3.0](https://pypi.org/project/dxcam/0.3.0/)

## Kalan doğrulama

- İki hata grubu ayrı ayrı yeniden oynatılmalı. A vakasında aynı kare kimliği, aynı BGR parmak izi, OCR blokları, tespit ve tarayıcıdaki eşzamanlı maske kapsamı birlikte incelenmeli. B vakasında bölgesel deneme, varsa tam taramaya dönüş ve bağımsız tam tarama ayrı kaydedilmeli.
- Yeni statik kapsam ve 12 regresyonun karşılıkları [test planında](stage10c_test_plan.md). Değişiklikler [dosya bazında](stage10c_changes.md), mevcut kayıt özeti ve statik bulgular [sonuç dizininde](stage10c_results/).
- Bu aşamada test, model çıkarımı, yakalama, pencere açma, tarayıcı deneyi ve benchmark çalıştırılmadı. DXcam + GPU’da hızlı kaydırma açıklığının çözüldüğü ve performans hedeflerinin karşılandığı doğrulanmadı. Testler için Windows oturumunun açılması ve ayrıca çalışma onayı gerekiyor.
