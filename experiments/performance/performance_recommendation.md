# SensitiveScreenGuard Aşama 10A entegrasyon önerisi

## Yakalama

DXcam DXGI, bu Windows makinesinde hareketli ekran için daha hızlı yakaladı. 1080p ve 60 FPS hedefinde DXcam saniyede **48,4 farklı kare**, MSS **16,1 farklı kare** sağladı. DXcam için 120 hedefi farklı kare hızını 51,8'e çıkardı ve 8 saniyede 482 hedef tamponu eksik kaldı. Sabit sahnede iki yöntemin de ilk kare sonrasında piksel yeniliği sıfırdı. Bir sonraki aşama için DXcam 60 FPS hedefli, kullanıcı tarafından seçilebilen bir yakalama seçeneği. MSS, DXGI bulunmadığında veya seçili kaynak için açılmadığında mevcut yakalama yolu olarak kullanılabilir.

Birincil monitör Radeon 780M üzerindeydi. DXGI aygıt ve çıkış seçimini o anki ekranla eşleştirin. İlk açılış, ekran değişimi, farklı DPI, kilit ekranı, RDP ve DXGI erişim kaybını canlı Windows regresyonuna dahil edin. 1080p/60 hareketli deneyinde DXcam daha çok CPU/RAM kullandı ve sentetik boyamadan okumaya p95 MSS'de 48,5 ms, DXcam'de 57,2 ms oldu. Geçici tamponlar ve bayat kareler için kaynak sahipliği ile zaman damgası kontrolü performans seçiminin parçası olmalı. [Yakalama sonuçları ve ölçüm sınırları](performance_report.md) · [DXcam proje deposu](https://github.com/ra1nty/DXcam)

## OCR

Windows üzerinde resmi PaddlePaddle 3.3.1 GPU, CUDA 12.9 ve cuDNN 9.9 ile RTX 5060 Laptop GPU'da çalıştı. Aynı model ve girdilerde GPU batch 6 ortanca OCR süresini 1080p tam ekranda **7729 ms'den 181 ms'ye**, tek küçük bölgede **209 ms'den 50 ms'ye** indirdi. 1080p soğuk ilk OCR ortancası ise CPU'da **11,54 sn**, GPU'da **22,08 sn**. GPU motoru ayrı ortamda, uzun ömürlü tek işçi olarak önden hazırlamak ve kullanıcıya hazırlanma durumu göstermek ilk kullanımdaki bekleme için uygun. CPU 2 iş parçacıklı profil, uyumlu NVIDIA cihazı veya çalışma zamanı hazır olmadığında kullanılabilir. [Kurulum ve sürümler](performance_environment.md)

## Güvenli yayın

GPU batch 6 ve CPU, mevcut güvenli yayın kurallarıyla Aşama 7 hareket dizisinde 41/41 ve Aşama 8 yeni setinde 71/71 tam maske sağladı. İki motorda da bu dizilerde yanlış pozitif, yanlış negatif ve kısmi maske yoktu. Yazı tipi/DPI serisindeki tek yanlış pozitif her iki motorda da görüldü. Üretim test takımı 245/245 geçti. Bölgesel onay ve tam taramaya dönüş aynı kurallarla sürmeli. GPU başlatma, zaman aşımı veya cihaz kaybında sıradaki ham kareyi mevcut güvenli onay hattına verin ve onay gelene kadar son onaylı görüntü ya da uygulamanın güvenli durumunu kullanın. Canlı tarayıcı paylaşımı ile birlikte test edilmeden güvenli yayın FPS'si için hedef ilan etmeyin. [Doğruluk ölçümü](performance_report.md)

GPU batch 6, ilk entegrasyon için doğrulanmış ayar. Batch 12, yazı tipi/DPI setinde bir parolayı açık bıraktı. Batch 1 yalnızca performans deneylerinden geçti. CPU'da dört iş parçacığı sekiz girdiden yedisinin medyanını artırdı. [GPU batch 12 doğrulaması](performance_results/ocr_gpu12_validation.jsonl)

## İlk entegrasyonun sırası ve maliyeti

1. Önce tek GPU OCR işçisini, batch 6 ile mevcut MSS yakalamayla ayrı bir geliştirme dalında karşılaştırın. Aşama 9'daki site değişimi → güvenli kare akışında p50 ve p95 gecikmesini ve onaylanmamış kare sayısını ölçün.
2. Ardından DXcam 60 hedefini ayrı bir seçenek olarak bağlayın. Tekrarlanan tamponların yalnızca son onaylı görüntüyü yeniden göstermesine izin verin. OCR kuyruğu işlenebilir en yeni kareyi seçsin ve mevcut kaynak eşleme ile onay kurallarını izlesin.
3. İki değişiklik birlikte etkin iken 1080p tarayıcı akışında, değişen DPI ve monitörlerde aynı güvenlik ve gecikme testlerini tekrarlayın. Bu aşamanın iki deneyi ayrı ölçüldü.

Deney GPU ortamı diskte **4595 MiB** tuttu. CUDA/Paddle wheel indirmeleri yaklaşık **3,12 GB**. 1080p ısınmış OCR'da süreç RSS zirvesi GPU batch 6 ile 1916 MiB, CPU ile 538 MiB idi. Ölçülen NVIDIA VRAM zirvesi tüm adaptörde 1147 MiB ve arka plan kullanımı da dahil. Dağıtımda Windows x64, sürücü, NVIDIA mimarisi, Python wheel etiketi ve CUDA/cuDNN sürümlerini birlikte doğrulamak gerekir. Radeon'un masaüstünü sürmesi NVIDIA OCR'a engel olmadı. [Donanım ve paket kaydı](performance_results/environment.json)

## Bu verilerle tercih edilmeyen seçenekler

1080p canlı profilde 120 FPS hedefini varsayılan seçmeyin. Video modu tekrarlarını farklı kare olarak saymayın. CPU ve GPU Paddle dağıtımlarını tek paket dizinine kurmayın. GPU modeli her karede veya kaynak değişiminde yeniden açmayın. Resmi Paddle GPU ile çalışan hat hazır olduğu için ONNX Runtime CUDA şu aşamada bir yedek araştırma seçeneği. Bu yol det/rec model dönüşümü, aynı CUDA/cuDNN ailesine uygun sağlayıcı ve koordinat/metin/güven skoru eşdeğerliği ölçümü gerektirir. Bu aşamada ONNX dönüşümü veya performans ölçümü yapılmadı. [ONNX Runtime CUDA belgeleri](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)
