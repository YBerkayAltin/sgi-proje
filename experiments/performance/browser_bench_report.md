# SGI 1080p tarayıcı deneyi

Windows 11 ve RTX 5060 Laptop üzerinde 1920×1080 sentetik kaydırma kareleri, üretimdeki `CaptureSession`, OCR ve kare onayı üzerinden görünmez Chromium tuvaline aktarıldı. Tarayıcı, kareyi çizdikten sonra alındı bildirimi gönderdi. Gecikme örnekleri onaylanan ve tarayıcıda çizilen karelerden, bekletme sayıları reddedilen OCR sonuçlarından alındı. Fiziksel Windows yakalaması ve tarayıcının ekran paylaşımı seçicisi bu deneyin dışında kalıyor.

## Motor ve hareket takibi

Her satırda 12 saniyelik aynı sentetik kaynak kullanıldı. Kare hızı Chromium'un çizdiği farklı, onaylı kareleri sayıyor. Açık alan kontrolü, onaylı SGI karesindeki sentetik hedef kutularına yapıldı.

| Koşul | Chromium kare/sn | Tarayıcı p95 (ms) | Bekletilen OCR sonucu | Açık hedef içeren onaylı kare |
| --- | ---: | ---: | ---: | ---: |
| PaddleOCR GPU, takip kapalı | 3,25 | 457,35 | 20 | 0 / 39 |
| PaddleOCR GPU, takip açık | 8,91 | 280,39 | 0 | 0 / 107 |
| RapidOCR GPU, takip açık | 5,16 | 407,31 | 0 | 0 / 63 |

PaddleOCR GPU ve hareket takibi bu akışın en hızlı seçeneğiydi. Görsel tespit ve akıllı alan etkin olan Yüksek Koruma koşulunda takip kapalı iki tekrar 1,25 ve 1,33 kare/sn, açık iki tekrar 1,58 ve 1,00 kare/sn verdi. Her tekrarda 35–36 OCR sonucu bekletildi. Bu sonuç yüksek koruma profilinin varsayılanını değiştirmek için yeterli değildi.

## Tam kare kopyasının azaltılması

OCR işçisinin kendi kopyasını salt okunur olarak devretmesi, kare onayında 1080p BGR kare başına **5,93 MiB** boyutundaki ikinci ham kare kopyasını ortadan kaldırır. Yayımlanan maskeli görüntü hâlâ kaynak bellekten ayrıdır. Test girdileri ve sahipliği belirtilmeyen kareler için doğrulama önbelleği kendi kopyasını alır.

PaddleOCR GPU ve hareket takibi ile sürüm başına iki 10 saniyelik tekrar yapıldı. Yürütme sırası önce temel, ardından iki aday ve son olarak temel sürümdü.

| Koşu | Chromium kare/sn | Kare onayı içi p95 (ms) | Tarayıcı p95 (ms) | Açık hedef içeren onaylı kare |
| --- | ---: | ---: | ---: | ---: |
| Temel 1 | 9,20 | 40,71 | 314,88 | 0 / 92 |
| Temel 2 | 9,30 | 39,89 | 277,04 | 0 / 93 |
| Kopya azaltılmış 1 | 9,50 | 37,92 | 309,44 | 0 / 95 |
| Kopya azaltılmış 2 | 10,10 | 36,53 | 288,93 | 0 / 102 |

Dört koşuda OCR bekletmesi görülmedi. Kare onayı p95'i bu iki tekrarda yaklaşık 2–4 ms düştü. Tarayıcı p95 aralıkları örtüştüğünden uçtan uca gecikme kazancı belirsiz.

## Yeniden çalıştırma

Proje kökünde yerel OCR modelleri ve GPU ortamı hazırken çalıştırın. Tarayıcı ayrı, geçici bir profil kullanır ve sunucu yalnızca yerel döngü arayüzünde dinler.

```powershell
$chrome = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
.\.venv\Scripts\python.exe experiments/performance/browser_bench.py --browser $chrome --seconds 12
.\.venv\Scripts\python.exe experiments/performance/browser_bench.py --browser $chrome --seconds 12 --motion
.\.venv\Scripts\python.exe experiments/performance/browser_bench.py --browser $chrome --seconds 12 --motion --device rapid
.\.venv\Scripts\python.exe experiments/performance/browser_bench.py --browser $chrome --seconds 12 --visual --smart-fields
```
