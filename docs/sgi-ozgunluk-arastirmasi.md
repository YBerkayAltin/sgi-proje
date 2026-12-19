# SensitiveScreenGuard özgünlük araştırması

17 Aralık 2026 · İlişkili çalışmalar, mevcut katkılar ve deney kanıtı

## Sonuç

SGI’nin en savunulabilir katkısı, **OCR sonucu beklenirken önceki maskeli kareden, güncel görüntüyle piksel eşitliği doğrulanan bölgeleri kullanarak canlı ara kare üretmesi**. Bu yöntem, eski analiz sonuçlarını kaynak veya ayar değişikliğinden sonra reddeden yayın denetimiyle ve gerçekte yayımlanan görüntünün maske kapsamı ile akıcılığını birlikte ölçen deneylerle tamamlanıyor.

En yakın akademik örnek **ScreenConcealer**, özel içeriği otomatik bulup maskeliyor ve ayrı pencerede gösteriyor. **SnapGuard** cihaz üstünde OCR ve korumalı önizleme sunuyor. **PrivARcy** yerel kamera maskeleme ve kişi seçimi sunuyor. Ayrı paylaşım penceresi, yerel OCR, seçili kişiyi görünür bırakma ve sanal kamera özellikleri tek başına özgünlük dayanağı olarak kullanılmamalı.

## Kapsam ve yöntem

Tarama canlı ekran paylaşımı, OCR tabanlı ve görsel maskeleme, önceki kareyi kullanma, kamera çevresindeki kişilerin gizliliği ve PII değerlendirmesini kapsadı. Aşağıdaki tablolarda **30 yayın, uygulama, veri kümesi ve patent belgesi** var. Ayrı yayınlar aynı araştırma çizgisinde olabilir. ACM ve USENIX yayın sayfaları, yazar arşivleri, proje depoları, üretici belgeleri ve patent metinleri kullanıldı. Antigravity’nin bağımsız taramasındaki yeni bulgular, erişilebilir kaynaklardan çapraz kontrol edilerek eklendi. Karşılaştırma açık kaynaklarda belgelenen özelliklere dayanıyor. Belgede bir özelliğin görünmemesi, o özelliğin bulunmadığını kanıtlamaz. Ürünler aynı donanımda tekrar çalıştırılmadı. Patent metinleri teknik benzerlik için incelendi. Patentlenebilirlik ve faaliyet serbestisi değerlendirmesi bu taramanın kapsamı dışındadır.

## 1. Ekran paylaşımı ve yakın uygulamalar

| Kaynak | Belgelenen yaklaşım ve SGI ile ilişkisi |
|---|---|
| [Ishida, Ikematsu ve Igarashi, ScreenConcealer, UIST Adjunct 2024](https://doi.org/10.1145/3672539.3686750) | Tarayıcı penceresini yakalar, görselden özel alanları bulur, blok veya bulanıklık uygular ve kopya pencerede sunar. **En yakın akademik sistem.** Ayrı pencerede otomatik gizleme fikri ortak. [Yazarların kurum özeti](https://research.lycorp.co.jp/en/publications/2080) |
| [Designing Privacy-Protecting System with Visual Masking, ACM ISS 2024](https://doi.org/10.1145/3698133) | Paylaşım gizliliğini araştırır ve istenmeyen bölgelere otomatik örtme uygular. Tarama geçmişi ve kişiselleştirilmiş öneriler gibi SGI’nin IBAN veya e-posta kurallarından daha geniş bağlamsal bilgileri ele alır. |
| [Makita ve ark., Comparative Evaluation of Visual Obfuscation Methods, MobileHCI Adjunct 2025](https://doi.org/10.1145/3737821.3749557) | Ekran paylaşımındaki görsel gizleme yöntemlerini karşılaştırır. SGI için normal metnin ve görüntü bağlamının ne kadar korunduğunu ölçmeye dayanak verir. |
| [Context-Preserving Content Replacement, LY Corporation](https://research.lycorp.co.jp/en/publications/2396) | Özel öğeleri içerik türüne göre doğal görünümlü öğelerle değiştirir. SGI’nin opak maskelemesinden farklı bir görüntü deneyimi hedefliyor. |
| [Makita, Ikematsu ve Igarashi, ScreenRecompose, PACM HCI 2026](https://doi.org/10.1145/3859318) | Ekran paylaşımında özel içeriği semantik bağlamı koruyarak ikame ediyor. SGI ile ortak hedef, özel alanı gizlerken geri kalan görüntüyü kullanılabilir tutmak. SGI’nin katkı iddiası doğrulanmış piksellerden ara kare oluşturma kuralı üzerine kurulu. |
| [Negi ve Beshane, PerceptFence, arXiv 2026](https://arxiv.org/abs/2609.34027) | Ekran paylaşımı gören yapay zekâ asistanında yakalama ile model arasına içerik denetimi koyuyor. 480 sentetik geliştirici ekranında OCR’dan sağ çıkan 968 hassas değerin 889’unu etkisizleştirdiğini bildiriyor. Yayımlanan deney düzeneğinde canlı yakalama bulunmuyor. Sınırda içerik denetimi fikri ortak. SGI’nin sınadığı çıktı insan izleyiciye sunulan video karesi. |
| [SnapGuard](https://github.com/asreekar-06/SnapGuard) | Cihaz üstünde OCR, hassas metin algılama ve pikselleştirilmiş korumalı önizleme. **Yerel OCR ve korumalı önizleme için yakın örnek.** |
| [PrivyShield](https://github.com/aditrynacode/PrivyShield) | Cihazda OCR ve hassas bilgi algılama, canlı ekran üstü maske ve Aadhaar/PAN gibi yerel kategoriler. Yerel çalışma ve ülkeye özgü sınıflar bilinen yaklaşımlar. |
| [RevealLess](https://kionas.co.jp/en/revealless/) | E-posta ve parola algılama, özel anahtar sözcükler, manuel alan seçimi. Otomatik ve manuel korumanın birlikte sunulması ortak. |
| [Nixel](https://nixel.org/) | Chrome içeriğinde paylaşım, kayıt veya ekran görüntüsü öncesinde hassas metni örter. SGI işletim sistemi kaynağıyla çalışıyor. |
| [ScreenGuard-AI](https://github.com/Balavishvas/ScreenGuard-AI) | Ekran veya kamera için OCR, sır örüntüleri, uyarı ve olay geçmişi. İki kaynağı aynı üründe işlemek biliniyor. Uyarı ile doğrudan maskelenmiş yayın çıkışı ayrı karşılaştırılmalı. |
| [OpenScrub](https://github.com/austinmabry/OpenScrub) | Kayıtlarda yerel GPU, OCR/regex, yüz ve kişi maskesi ile yayın öncesi insan incelemesi. Bileşenler örtüşüyor. Çevrimdışı yayın öncesi inceleme ile canlı kare onayı farklı iş yükleri. |
| [ScreenSafe](https://github.com/xersbtt/ScreenSafe) | Ekran kayıtlarını paylaşmadan önce otomatik maskeleme ve önizleme. Canlı donma ve gecikme açısından aynı deney koşulu değil. |
| [Microsoft Teams, hassas toplantılarda sunum](https://learn.microsoft.com/en-us/microsoftteams/manage-meeting-presentation-experience) | Hangi uygulamaların sunulabileceğini toplantı ilkesiyle sınırlar. SGI seçilmiş kaynağın içindeki bölgeleri maskeleyerek farklı bir katmanda çalışıyor. |

## 2. Kamera ve değerlendirme kaynakları

| Kaynak | Belgelenen yaklaşım ve SGI ile ilişkisi |
|---|---|
| [PrivARcy](https://github.com/Nathan-ux-debug/PrivARcy) | Yerel canlı kamera, kayıt ve resimlerde yüz, kart, kimlik, ekran ve isteğe bağlı OCR. Kişi seçme ve takip de var. **Seçili kişiyi görünür bırakma fikrinin en yakın uygulama örneği.** |
| [Corbett ve ark., BystandAR](https://digitalcommons.montclair.edu/computing-facpubs/13/) | Artırılmış gerçeklikte bakış, ses ve uzamsal bilgilerle cihaz üzerinde çevredeki kişileri korur. SGI’nin RGB kamera girdisi ve kullanıcı seçimi farklı. |
| [Iravantchi ve ark., PrivacyLens](https://rtcl.eecs.umich.edu/rtclweb/assets/publications/2024/pets24-iravantchi.pdf) | RGB ve termal algıyı birleştirerek cihazda PII gizleme. Yalnızca RGB kullanarak kişi kaçırma riskini tartışmak için uygun karşı örnek. |
| [See Me If You Can, CHI 2026](https://doi.org/10.1145/3772318.3790394) | Akıllı gözlükte varsayılan yüz gizleme ve kişi rıza verdikten sonra geri açma. SGI operatör seçimi kullanıyor. Çevredeki kişinin rızasına dayanan bir protokol göstermiyor. |
| [Liao ve ark., SelfFlag, CHI 2025](https://doi.org/10.1145/3706598.3713391) | Kamusal videolarda çevredeki kişinin gizlilik tercihini platformun işleyebileceği bir işarete dönüştürür. Rıza ile canlı maskeleme farklı sorunları ele alır. |
| [Weissberg ve ark., Seeing Through, USENIX Security 2025](https://www.usenix.org/conference/usenixsecurity25/presentation/weissberg) | Sanal arka plandan kaçan pikselleri zaman içinde birleştirerek ortamın nasıl ortaya çıkarılabildiğini gösterir. SGI’de tek kare ve kenar sızıntıları zaman boyunca da ölçülmeli. |
| [ScreenLeak](https://screenpipe.github.io/screenleak/) | Ekran görüntüsü ve telemetride çok modlu PII maskeleme benchmark’ı. SGI’de kullanılan küçük alt küme, veri kümesinin tamamındaki performansı temsil etmez. |
| [Xie ve ark., BubbleCam, CHI 2024](https://pubmed.ncbi.nlm.nih.gov/39830729/) | Görme engelli kullanıcıların uzaktan görsel destek alırken canlı videoda çevreyi gizleyebilmesi için mesafeye dayalı bir yöntem sunuyor. Koruma ölçütü kişi kimliğine göre seçime dayanmadığından, SGI’nin kamera akışıyla ortak amaç farklı bir mekanizmayla ele alınıyor. |
| [Hu ve ark., VPD-100K, ICML 2026](https://proceedings.mlr.press/v306/hu26bk.html) | Ekrandaki kişisel veriyi, insan varlığını, fiziksel tanımlayıcıları ve konum ipuçlarını kapsayan ince sınıflı görsel veri kümesi. SGI’nin görsel tespitini daha geniş sahnelerde değerlendirmek için aday. Tek başına SGI’nin kare onayını veya yayın gecikmesini ölçmez. |
| [WebPII / WebRedact](https://webpii.github.io/) | Web ekran görüntülerinde görsel PII konumlandırma benchmark’ı. Tek model gecikmesi, SGI’nin yakalamadan ekrana uzanan süresiyle doğrudan kıyaslanamaz. Erişilen proje sayfası anonim yazar bilgisi içeriyor. |
| [LeakageBench, Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2350/) | Belge görüntülerinde tek bir kaçan öğenin tüm sayfanın gizliliğini etkilediğini ölçer. SGI’de piksel kapsamının yanında en az bir açık alan içeren kare oranını raporlamak için örnek. |

## 3. Yakın patent metinleri

| Belge | SGI’nin özgünlük iddiasını sınırlayan örtüşme |
|---|---|
| [US12481789B2](https://patents.google.com/patent/US12481789B2/en) | Görüşmede OCR ile hassas veriyi bulup iletim öncesinde maskeler. İşlem süresi kazanmak için kare hızını düşürmeyi de ele alır. |
| [US12423462B2](https://patents.google.com/patent/US12423462B2/en) | Ekran paylaşımı sırasında web sayfasındaki hassas bilgileri otomatik maskeleme. |
| [US20200342131A1](https://patents.google.com/patent/US20200342131A1/en) | Seçilen kareleri OCR ve veri kaybı politikasıyla denetler. Aralıklı analiz ve yayımlama kararı daha önce açıklanmıştır. |
| [WO2022041058A1](https://patents.google.com/patent/WO2022041058A1/en) | Paylaşım akışında politikaya göre gizleme ve işletim sistemi yardımcı bilgilerinin kullanılması. |
| [US20190373210A1](https://patents.google.com/patent/US20190373210A1/en) | Videodaki fiziksel ekranları önceki kare, piksel karşılaştırması ve optik akışla takip ederek maskeleme. Önceki kareyi kullanmak ve maske taşımak tek başına SGI’ye özgü değildir. |

Bu örnekler arasında **yeni ham kareyi yalnızca eşitlik denetiminde kullanıp canlı ara yayın piksellerini önceki maskeli kareden üretme** kuralının açıkça belgelenmiş bir eşdeğeri saptanmadı. Bu sonuç yalnızca incelenen kaynaklarla sınırlı. Ayrı ayrı piksel karşılaştırması, hareket takibi, karartma ve eski kare kullanımı bilinen teknikler.

## 4. SGI’nin somut katkıları

| Katkı | Kodda bulunan mekanizma | İddianın sınırı |
|---|---|---|
| **Doğrulanmış bölgelerden ara kare** | Durağan veya ötelenmiş bölgeler yeni ham kareyle piksel eşitliği üzerinden kontrol edilir. Görünür pikseller önceki maskeli kareden alınır. Yeterli eşleşme yoksa ara kare üretilmez. Sınır komşulukları da korunur. [regional.py](../regional.py) | İlk onayın kaçırdığı bir öğeyi yöntem kendiliğinden düzeltmez. Sıkıştırma veya yeniden ölçekleme eşitliği bozabilir ve akıcılık kazanımını sınırlayabilir. |
| **Oturuma bağlı güvenli yayın** | Ara kare işçisinin kuyruğu sınırlıdır. Çıkışın kaynak, geometri, ayar, temel onay ve zaman açısından geçerliliği kontrol edilir. Gecikmiş veya önceki oturuma ait sonuçlar reddedilir. [capture_session.py](../capture_session.py) · [safe_frame.py](../safe_frame.py) | İşçi kuyruğunun kendisi genel mühendislik tekniğidir. Proje katkısı, maskeli referansa dayanan çıkış kuralının bu denetimlerle uygulanmasıdır. |
| **Eski IBAN maskesini kaldırma doğrulaması** | Yeniden OCR kanıtı ve eski görüntüden optik eşleşme aranır. Güncel maske doğrulanan görünümü kapsamıyorsa eski koruma tutulabilir. [safe_frame.py](../safe_frame.py) | Önceki hassas alanın güvenli bırakılması için temkinli yöntem. Kesik, ölçeklenmiş veya farklı render edilmiş değerler için mutlak güvence sunmaz. |
| **Yayınlanan maskenin ve akıcılığın ortak değerlendirmesi** | İlgili karede uygulanmış dikdörtgenlerin iki boyutlu birleşimi üzerinden tam, kısmi ve kaçan maske ölçülür. Yayımlanmayan kareler ve etiket dışı alanlar ayrı tutulur. Akış provası farklı kaynak karelerini ve donmayı da ölçer. [mask_eval.py](../mask_eval.py) · [stream_benchmark.py](../stream_benchmark.py) | Eksik etiketli veride etiket dışındaki her maske yanlış pozitif sayılamaz. Farklı FPS’yi hesaplarken tekrar yayımlanan eski karelerin ayrı sayılması gerekir. |
| **Kamera sunum sınırı** | Hedef seçimi için sentetik silüet, ayrı maskeli sunum ve isteğe bağlı sanal kamera çıkışı var. Yaş sınırı ve panik kontrolü çıkışa uygulanıyor. [camera_session.py](../camera_session.py) · [camera_virtual_output.py](../camera_virtual_output.py) | Deneysel entegrasyon. Sanal kamera sürücüsü ve görüşme uygulamasıyla uyumluluk henüz doğrulanmadı. Oda görünür kalırken diğer kişileri maskeleme değişikliği bu rapor hazırlanırken geliştirme akışındaydı. |

TCKN, Türkiye IBAN biçimi ve kart doğrulaması proje için yararlı yerel uyarlamalardır. Bu kuralların algoritmaları ve üçüncü taraf modeller katkı iddiasına dahil edilmez. SAM 2 ve YOLOE’nin SGI’deki rolü, mevcut modellerin test edilmesi ve yayın hattına bağlanmasıdır. [SGI kuralları](../sensitive_rules.py) · [Ravi ve ark., SAM 2](https://arxiv.org/abs/2408.00714) · [Wang ve ark., YOLOE](https://arxiv.org/abs/2503.07465)

## 5. Deney kanıtı ve sınırları

| Proje kaydı | Raporlanabilir bulgu | Sınır |
|---|---|---|
| Aşama 15, sentetik 720p Chrome kaydırması | Tarayıcıda farklı maskeli kare hızı **7,87 → 10,50 FPS**. Son medyan/p95 gecikme **221/311 ms**. | Canlı 1080p’de 25–30 FPS veya 100 ms altı p95 doğrulaması yok. |
| Aşama 15, beş dakikalık kontrollü koşu | **56/56** sentetik değişiklik gözlendi. Olay gecikmesi medyan/p95 **246/307 ms**. | Tek fiziksel monitör. Önceki zaman aşımı bu başarıya dahil edilmedi. |
| Aşama 15, küçük dış örneklem ve sentetik geçişler | Dış örneklemde **5 görüntü ve 8 etiketli alan**. Sentetik sette her yöntem için **14 geçişin 4’ü** yayımlanmadı. | Eksiksiz dış kesinlik veya sızıntısız çalışma iddiası kurulamaz. |
| Kamera ve sanal kamera | YOLOE ve SAM 2 kayıtlı dizilerde çalıştırıldı. Son tam otomatik koşuda **610 test geçti, 8 atlandı**. Sanal çıkış sahte sürücüyle test edildi. | Kamerada kimlik garantisi, fiziksel kamera hızı veya gerçek görüşme uygulamasında sanal çıkış onayı verilmemeli. |

Ekran sayıları ve ham çıktı bağlantıları [Aşama 15 raporunda](../stage15_report.md). Daha sonraki sentetik 1080p koşuları ve kamera testleri farklı girdi, yük ve gözlem noktaları kullandı. Bu sayılardan tek bir performans artış serisi üretilemez.

## 6. Başvuru için özgün değer metni

> SensitiveScreenGuard, canlı Windows ekran paylaşımında maske kapsamını ve yayın sürekliliğini birlikte ele alan yerel bir prototiptir. OCR sonucu beklenirken sistem, yeni karede durağan veya taşınmış bölgeleri piksel düzeyinde doğrular ve ara yayın görüntüsünü önceki maskeli kareden üretir. Yeni veya doğrulanamayan bölgeler görünür çıkışa alınmaz. Kaynak veya ayar değişikliğinden sonra gelen eski sonuçlar yayın sınırında reddedilir. Tasarımın etkisi, gerçekten yayımlanan karelerde tam ve kısmi maske kapsamı, kaçırılan alan, yayımlanmayan kare, gecikme ve donma süresi üzerinden değerlendirilir.

Bu katkıyı diğer iyileştirmelerden ayırmak için aynı OCR ve aynı maskeleme politikasıyla üç koşul karşılaştırılabilir. İlk koşul son onaylı kareyi tutar. İkincisi yalnızca değişen bölgeyi tarar. Üçüncüsü doğrulanmış ara kareyi de yayımlar. Aynı etiketli dizide açık hassas alan, gereksiz kapanan normal alan, en uzun donma ve p95 gecikme birlikte ölçülür. Bu karşılaştırma tamamlanana kadar SGI’nin konumu, üstünlük iddiası yerine tanımlanmış ve kısmen ölçülmüş sistem katkısıdır.
