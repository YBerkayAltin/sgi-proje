# SensitiveScreenGuard Hotfix 2

## Durum ve neden

Hotfix 1 sonrasında kullanıcının gerçek oturumunda “Analiz başarısız (Hassas alan kapsamı)” ve 33 saniyelik son onay yaşı görüldü. O oturumun ayrıntılı kayıt dosyası henüz oluşmadı. Hotfix 1'in sentetik sonucu gerçek vaka için başarı sayılmadı. Windows'ta kayıtlı Özel profil MSS ve GPU OCR seçiyordu. İzole Chrome denemesinde MSS ve GPU OCR'ın çalıştığı, CPU'ya dönüş yaşanmadığı ölçüldü. Bölgesel OCR ve hareket takibi açıktı. Canlı doğrulamadaki hedef pencere gerçek Chrome'du ve içerik sentetikti. Çıktı gerçek yerel Qt paylaşım penceresinde gözlendi.

Chrome'da aynı kapsam reddi tekrarlandı. Eski OCR kutusu, silinen yazıyla birlikte değişmemiş form çerçevesini ve imlecin bulunduğu alanı kapsıyordu. Tam OCR bazı silme karelerinde hedef kutuda yazı döndürmedi. Piksel kontrolü kalan çizgilerin gövdesini güvenli zemin olarak doğrulayamadığı için son onaylı kareyi tuttu. Hotfix 1'in tek reddedilmiş kare kaydı, aynı görüntüyü süresiz olarak atlayabiliyordu. İki farklı imleç görünümü sırayla gelince tek kayıt her seferinde değişiyor ve tam OCR tekrar çalışabiliyordu. İlk Chrome parola girdisinde OCR ilk otomatik maskeyi oluşturamadığı için o çalışma silme deneyi olarak sayılmadı.

## Değişiklikler

- Aynı reddedilmiş piksel düzeni için genişletilmiş hedef OCR bağlamıyla bir ek deneme yapılabiliyor. Üç yakın düzenin durumu ayrı tutuluyor. Böylece imleç iki görünüm arasında değiştiğinde önceki deneme bilgisi kaybolmuyor. Bölgesel ret tam taramaya döner. Ek OCR sonucundan tespit edilen hassas alanlar da uygulanır.
- Değişmemiş eski hassas piksel alanı maskeli kalır. Bölgesel ve tam OCR kararlarında temiz arka plan, değişmeden kalan etiket, doğrulanmış geometrik form çizgisi ve tanınmış yeni içerik ayrı kontrol edilir. OCR'ın boş dönmesi ve zaman geçmesi kendi başlarına maskeyi kaldırmaz.
- Yerel kurtarma yalnızca tam OCR ve hedefli ek değerlendirmeden sonra kullanılabilir. Son onaydan bu yana değişen bütün pikseller, yeni veya taşınan maskeler dahil ekrana uygulanacak maskelerin içinde kalmalıdır. Maske dışına taşınmış olabilecek içerik varsa eski onay tutulur. Geçici maske özgün piksel referansıyla saklanır. Sonraki değişiklikte tam tarama, önizlemede siyah kenar kalmasını önler. Manuel maskelerin kaldırılma davranışı aynıdır.

## Gerçek oturum tanılaması

Uygulamayı tamamen kapatın. Proje klasöründe aşağıdaki komutla açın ve Başlat'a basın. Sorunu yeniden üretin. `stage15_hotfix2_live.jsonl` dosyasında başlatılan motor, kare kimlikleri, onay yaşı, maske ve OCR kutuları, ret koşulu, hareket kontrolü ve yeniden analiz kararı bulunur. Uygulama ham ekran görüntüsü, OCR metni ve hassas değer yazmaz. Dosya proje klasöründe yerel olarak tutulur ve yazma 4 MB'ta durur.

```powershell
.\Start-SensitiveScreenGuard.bat diagnose
```

## Hedefli doğrulama

Son Chrome koşusunda her senaryo için kaynak işaretçisi ve yeni onaylı kare kimliği kontrol edildi. Tablodaki süre düzenleme komutundan veya senaryo işaretçisinden yerel Qt penceresinin ilk boyasına kadardır. Bunlar tek bir kısa koşunun ölçümleridir.

| Senaryo | Maske | Yeni kare | Süre |
| --- | --- | ---: | ---: |
| Tarayıcıdaki giriş alanını boşaltma | Kalktı | 6 | 311,0 ms |
| Etiket kalırken değeri silme | Kalktı | 27 | 439,3 ms |
| Kısmi Backspace | Kaldı | 35 | 292,6 ms |
| Kademeli Backspace ile boşaltma | Kalktı | 51 | 509,0 ms |
| Ctrl+A ve Delete | Kalktı | 83 | 815,5 ms |
| Normal metinle değiştirme | Kalktı | 95 | 216,3 ms |
| İmleç yanıp sönerken değer değişmedi | Kaldı | 106 | 90,0 ms |
| Değer değişmeden OCR metni geçici olarak çıkarıldı | Kaldı | 144 | 127,0 ms |

Gerçek GPU OCR çalışırken ürettiği sonuç iki kez kontrollü olarak boşaltıldı. Bunun ardından yenilenen paylaşımda hassas alan açık kalmadı. Test kancası yalnızca izole doğrulama sürecinde çalıştı. Kısmi silme, belirsiz bölgede yerel kurtarma, maske dışında değişiklikte güvenli ret, özgün referansa göre maskeyi kaldırma, iki imleç görünümünü ayrı sınırlama ve manuel maske davranışı dahil **49 hedefli otomatik test geçti**. Çevrimler arasında kapsam reddi kısa süreli görülebildi. Tabloda kullanıcının kendi sayfası veya tarayıcı aracılığıyla karşı tarafa iletilen akış ölçülmedi.

Proje kökünden hedefli canlı koşuyu çalıştırmak için:

```powershell
$env:SSG_COVERAGE_DIAGNOSTICS = "$PWD\stage15_hotfix2_results\chrome_diagnostics_repro.jsonl"
.\.venv\Scripts\python.exe stage15_hotfix2_results/browser_check.py
```

Paketteki `browser_final.jsonl`, çerçeve doğrulamasından önce aynı kapsam hatasının görüldüğü Chrome denemesidir. `chrome_rectangle.jsonl` ve `chrome_rectangle_diagnostics.jsonl` son çalışmadan gelir. `browser_password_attempt.jsonl` ilk otomatik maskenin oluşmadığı ayrı denemeyi kaydeder. Gerçek kullanım vakası, kullanıcının kendi tanılama kaydı alınana kadar açıktır.
