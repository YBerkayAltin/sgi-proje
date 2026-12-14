# SensitiveScreenGuard Aşama 15 hotfix

## Yeniden üretim

Windows ayarlarında kullanıcının Özel profili MSS, RapidOCR, 60 hedef FPS, bölgesel OCR ve hareket takibi açık, 6 px maske payı ve tüm hassas veri kategorileri olarak kayıtlıydı. Akıllı giriş alanları ve görsel PII kapalıydı. Canlı deney bu ayarlarla, 900 × 480 sentetik pencere kaynağını yakalayıp gerçek Qt paylaşım penceresinde gösterdi. Kaynak içeriği sahteydi. Paylaşım penceresindeki ilk boya zamanı ölçüldü. Tarayıcı üzerinden aktarım ve kullanıcının asıl sayfası bu ölçüme dahil değildi.

Aşama 10C’de bölgesel IBAN reddi sonrası tam tarama bazı vakaları kurtarmış, etiket ve kısmi silme vakalarında eski kare korunmuştu. Aşama 15’in ilk yüksek koruma deneylerinde yakalama ve OCR sürerken “Hassas alan kapsamı” retleri yeni paylaşım karesini engellemişti. Hotfix öncesi Özel profil tekrarı aynı karar yolunu iki ayrı vakada doğruladı. Etiket veya sıradan metin ekranda iken son onaylı kare dört saniyelik gözlem boyunca değişmedi. [10C final raporu](stage10c_final_report.md) · [Aşama 15 raporu](stage15_report.md) · [Hotfix öncesi kayıt](stage15_hotfix_results/live_before.jsonl)

Etiket silinmemişken bölgesel RapidOCR etiketi 146 px genişliğinde yeni kutuda buldu. Eski kural yalnızca tam taramadaki aynı hizalı etiketi değerlendirdi. Ardından RapidOCR’ın tam taraması bu kısa etikete kutu döndürmedi. Sıradan metin doğru OCR kutusunda bulundu, fakat eski yazıyla ortak piksel konumları nedeniyle kapsam kontrolü bunu güvenli değişim olarak kabul etmedi. Her iki durumda da tam taramaya giden döngü eldeki yeni kanıtı kullanamadan son onaylı kareyi tuttu.

## Düzeltme

- Alana ilişkin taze bölgesel OCR, önceki kutunun tamamını kapsıyorsa ve hareket hizalaması kullanılmıyorsa doğrulanmış etiketi taşıyabiliyor. Etiketin pikselleri aynı kalmalı, değer tarafı boş zemin olmalı ve önceki değer bölgesinden farklı olmalı. OCR kutusundaki küçük konum farklarının sınırı satırın yüksekliğine bağlı.
- Tam taramada sıradan metinle değişim doğrulanırken güncel görünen yazının OCR kutularıyla kapsanması, eski değerden tanınabilir ortak parça bulunmaması ve yeni piksel bileşenlerinin eski yazıdan ayrılması birlikte aranıyor. OCR'ın boş dönmesi tek başına maskeyi kaldırmıyor.
- Akıllı alan daha önce dolu olarak tespit edilmişse kutu kenarı birebir aynı kaldığında ve içeride yalnızca boş zemin doğrulandığında eski maske kaldırılıyor. İçeride yazı kalırsa bu yol maskeyi kaldırmıyor.
- Kapsam nedeniyle reddedilmiş tam taramanın aynı kaynakta birebir aynı piksellerle tekrar kuyruğa alınması engellendi. Görüntü veya kaynak değiştiğinde yeniden değerlendirme yapılabiliyor. Süre geçmesi maske kaldırma koşulu değil.

Eski belirsiz kutuyu maskeleyip yeni karenin geri kalanını yayımlama seçeneği değerlendirildi. Mevcut tam OCR sonucu, eski hassas değerin maske dışında başka bir konuma taşınmadığını her belirsiz vakada doğrulamıyor. Bu nedenle yerel kurtarma devreye alınmadı. Belirsiz karede son onay korunuyor. Yeni OCR tespiti, görsel model tespiti ve manuel maske normal maskeleme hattından geçiyor. [Kare onayı](safe_frame.py) · [Akıllı giriş alanı](smart_fields.py)

## Doğrulama

| Durum | Sonuç |
| --- | --- |
| Tamamen silme | Canlı testte yeni kare onaylandı ve maske **45,61 ms** içinde paylaşım penceresinden kalktı. |
| Sıradan metinle değiştirme | Bir bölgesel ret sonrasında tek tam tarama ile onaylandı ve maske **192,41 ms** içinde kalktı. |
| Etiket kalırken değeri silme | Bölgesel tarama onaylandı. Etiket görünür kaldı ve maske **64,86 ms** içinde kalktı. |
| Kısmi silme | Yeni kare yayınlandı ve kalan değer maskeli kaldı. Etiketin silinip değerin kaldığı ayrı deneyde eski onay korundu. 1,8 sn gözlemde bir bölgesel ve bir tam tarama vardı. |
| Boşalan akıllı giriş kutusu | RapidOCR ile ayrı çevrimdışı form deneyinde dolu kutu için bir akıllı alan maskesi oluştu. Kutu boşaldığında maske sıfıra indi. Açık ve koyu kutu regresyonları geçti. |
| Güncel görsel PII tespiti | Screenpipe çalıştırıldı ve testteki eski form kutusunu yeniden algılamadı. Aynı alana yeni, geçerli model sonucu verildiğinde maskenin kaldığı otomatik regresyon geçti. Gerçek modelle bu yanlış pozitif yeniden üretilemedi. |

Kare onayı, hareket takibi, bölgesel tarama, hibrit tespit ve yakalama oturumu için **160 hedefli otomatik test geçti**. Süreler tek kısa çalışmanın sonuçlarıdır. Ham ekran görüntüsü ve OCR metni kaydedilmedi. [Son canlı kayıt](stage15_hotfix_results/live_final.jsonl) · [Bileşenler](stage15_hotfix_results/features.jsonl) · [Otomatik testler](stage15_hotfix_results/pytest.txt)

## Tekrar

Proje kökünden Windows PowerShell ile çalıştırın. Canlı koşuda Windows masaüstü ve önceden kurulmuş yerel RapidOCR ortamı gerekir. Çevrimdışı bileşen koşusu yerel Screenpipe modelini de kullanır.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
.\.venv\Scripts\python.exe stage15_hotfix_results/live_check.py
.\.venv\Scripts\python.exe stage15_hotfix_results/feature_check.py
.\.venv\Scripts\python.exe -m pytest -q tests/test_robustness.py tests/test_regional.py tests/test_motion.py tests/test_hybrid.py tests/test_safe_frame.py tests/test_capture_session.py
```
