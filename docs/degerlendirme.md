# Ölçümler ve açık sorunlar

## Kontrollü performans deneyi

Aşama 15'te aynı 1280 × 720 sentetik kaydırma sahnesi, Chrome pencere paylaşımı ve DXcam/GPU **Performans** profiliyle yaklaşık sekiz saniyelik koşularda karşılaştırıldı. Tarayıcıya ulaşan farklı maskeli kare hızı başlangıçta **7,87**, son koşulda **10,50 kare/sn** oldu. Bu ölçümde **15 kare/sn hedefine ulaşılamadı**. Tekrarlanan eski kareler yeni kare sayılmadı.

Bu sayılar kullanıcının kayıtlı **MSS/GPU Özel** profilinin veya kendi web sayfasındaki akışın ölçümü değildir. O koşulda farklı maskeli kare hızı için doğrulanmış bir FPS sayısı bulunmuyor.

## Maskeleme ve görüntü güncelleme

Kullanıcının gerçek kullanımında hassas veri silindikten sonra otomatik maske ve son onaylı görüntü takılı kaldı. Bir hata gözleminde son onaylı karenin yaşı **33 saniyeye** ulaştı ve panelde **Hassas alan kapsamı** uyarısı görüldü. Kontrollü kısa testlerde silme davranışının bazı biçimleri doğrulansa da bu sonuç gerçek kullanım vakasını kapatmaz.

Eski hassas alanın güvenli biçimde temizlendiği doğrulanmadığında kare onayı reddedilir. Sorunun giderildiğini söylemek için gerçek kullanıcı profiliyle yeni tanılama, farklı maskeli FPS ve maske kaldırma doğrulaması gereklidir.

## Yöntem ve sınır

Raporlanan FPS, yakalanan ham kare sayısı değil, Chrome'da gözlenen **farklı maskeli kare** sayısıdır. Sonuçlar belirli donanım, çözünürlük, profil ve sentetik sahneye bağlıdır. Çoklu fiziksel monitör ve çeşitli gerçek sayfalar için genelleme yapılmadı.
