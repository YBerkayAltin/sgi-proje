# Sonraki aşama entegrasyon planı

İlk karşılaştırma aynı sentetik kareleri, mevcut PaddleOCR ayarlarını ve aynı maske politikasını kullanacak. Her deney tek bir bileşeni değiştirecek. Karar ölçütleri kaçırılan hassas alan, yanlış maske, farklı onaylı kare hızı, gecikme ve donma süresi olacak. GPU batch 6, DXcam ve MSS bu ölçümler için referans oluşturacak.

## Dış veri kümeleri

WebPII ve ScreenLeak, ekran görüntüsü veya gizlilik işaretleri için değerlendirilecek. Turkish PII Corpus, Türkçe kural ve bağlam testlerine adaydır. TurkishOCR-Bench ise OCR doğruluğu ve kutu koordinatı karşılaştırmasında değerlendirilecek. Bir örneğin uygunluğu şeması incelendikten sonra belirlenecek. [WebPII](https://huggingface.co/datasets/WebPII/webpii) · [ScreenLeak](https://github.com/screenpipe/screenleak) · [Turkish PII Corpus](https://huggingface.co/datasets/fevziegeyurtsevenler/turkish-pii-corpus) · [TurkishOCR-Bench](https://huggingface.co/datasets/moganai/TurkishOCR-Bench)

- Görüntü için giriş BGR kare ve orijinal piksel koordinatları olacak. `robustness.Scene` ve `Gold` ile aynı değerlendirme biçimi kullanılacak. Etiketler kategoriye ve referans kutularına eşlenecek.
- Metin için giriş `sensitive_rules.find_matches` ya da mevcut `sensitive_eval.Example` olacak. Çıktı `Expected` ile değer, kategori ve kutu düzeyinde karşılaştırılacak. Metin kümesinden üretilmiş görseller ayrı bir sentetik grup sayılacak.
- Değerlendirme raporunda bölümler, çözünürlük, kategori dağılımı ve beklenen etiketler kayda geçecek. Kullanım izni, lisans, erişilebilirlik ve veri mahremiyeti indirmeden önce doğrulanacak. Gerçek sırlar kaynak denetimine, deney çıktısına ve uygulama günlüklerine alınmayacak.

## RapidOCR ve GPU çalıştırma seçenekleri

`OcrEngine` kurucusu zaten `loader` kabul ediyor. Deneysel RapidOCR yükleyicisi, aynı BGR girdiden dönen metin, skor ve dört köşeyi mevcut `rec_texts`, `rec_scores` ve `rec_polys` sözleşmesine dönüştürecek. `parse_texts` bölge ve ölçek dönüşümlerini, `OcrResult` hata ve zaman bilgilerini taşıyacak. Ayrı süreçte sınama için mevcut `ocr_worker._init_process` giriş noktası kullanılabilecek. [RapidOCR projesi](https://github.com/RapidAI/RapidOCR)

İlk deney çevrimdışı aynı test görüntülerinde PaddleOCR ile yapılacak. ONNX Runtime ve TensorRT oturumları uygun ortamda ayrı ayrı incelenecek. Özellikle Türkçe harfler, çok satırlı IBAN, küçük yazı ve GPU kaybında CPU geri dönüşü karşılaştırılacak. Yeni yükleyici kare kimliğini, BGR sahipliğini ve `SafeFrameManager` onayını kullanacak.

## OpenCV ile hareket adayları

Giriş, son yayımlanan karenin kaynak tamponu, güncel BGR kare ve iki karenin kaynak geometrisi olacak. `regional.pixel_changes` değişim alanlarını verecek. Template Matching veya Optical Flow yalnızca ölçüm düzeneğinde olası kaynak-hedef bölge çiftleri üretecek. Çıktı, güncel `choose_regions` öncesinde aday ROI sıralaması olarak değerlendirilecek. `covered` eksiksiz piksel kapsamı denetimini, güncel OCR ve `SafeFrameManager.complete` da onayı sürdürecek.

Önce tek pencere kaydırması ve tekrarlanan desenleri içeren sentetik vakalar çalıştırılacak. Ölçek, monitör, kaynak nesli uyuşmazlığı ve birden fazla olası eşleşme ayrı olumsuz örnekler olacak. Önerilen konumun değeri veya eski maskesi kendiliğinden aktarılmayacak.

## UIED ve OmniParser ile giriş alanları

İlk deney, aynı ekran görüntüsünden kutu tespiti ve etiket-kutu ilişkilendirmesi yapacak. Giriş hem BGR kare hem `OcrResult.texts` olacak. Çıktı kaynak piksel koordinatlarında olası alan kutusu ve ilişkili OCR etiketi olacak. `ocr.password_dots`, yerel parola alanı tespitinin mevcut karşılaştırma noktasıdır. `sensitive.analyze_sensitive`, doğrulanan etiket-değer ilişkisinin `SensitiveFinding` biçimine çevrilmesi için giriş noktasıdır. [UIED](https://github.com/MulongXie/UIED) · [OmniParser](https://github.com/microsoft/OmniParser)

Önce çevrimdışı dolu, boş ve sıradan giriş kutuları değerlendirilecek. Parola etiketleri (`Şifre`, `Parola`, `Password`) ve IBAN alanları için yanlış eşleşmeler ayrıca sayılacak. Görsel tespit kutuları orijinal OCR koordinatları ve kare kimliğiyle sınanacak.

## Presidio ve Gitleaks ile tamamlayıcı kurallar

Deneyin giriş noktası `sensitive.text_windows` ile oluşan metin ve kaynak blok eşlemesidir. Presidio bulguları, kategori ve karakter aralığı üzerinden `Match` biçimine eşlenecek. Gitleaks kurallarının uygulanabilir olanları, sentetik sır örnekleriyle mevcut `sensitive_rules.find_matches` karşısında çevrimdışı sınanacak. Üretim hattında her kare için ayrı depo taraması başlatmak yerine, doğrulanacak örüntüler mevcut satır kurallarıyla değerlendirilecek. [Presidio](https://presidio.dataprivacystack.org/) · [Gitleaks](https://github.com/gitleaks/gitleaks)

Yerel TCKN, Türkiye IBAN’ı ve kart sağlamaları karşılaştırma boyunca aynı kalacak. Karakter aralığı yeniden kaynak piksellerine bağlandığında, seçilen ekran alanındaki gerçek maske kapsamı ayrıca ölçülecek.
