# SensitiveScreenGuard | Aşama 10C test planı

**Durum** · Bu plandaki testlerin tamamı ertelendi. Windows oturumunun kilidi açıldıktan ve kullanıcı ayrıca çalışma talimatı verdikten sonra sırayla uygulanacak. Canlı koşularda yalnızca sentetik içerik, gerçek tarayıcıda pencere paylaşımı ve kaynakla yan yana yerleşim kullanılacak. Yeni çıktılar `stage10c_results/` altında, eski arşiv korunarak saklanacak.

## 1. Statik inceleme ve sözdizimi

Bu turda kaynak zinciri ve JSONL arşivi metin olarak incelendi. İlk yetkili oturumda değişen Python dosyalarını modülleri import etmeden `ast.parse` ile, `stage10b_live.py` içindeki `VIDEO` betiğini JavaScript sözdizimi için doğrula. Özellikle `CaptureRequest` içindeki kaynak nesli ve fiziksel bölge, iki onay kapısı, kaynak değişiminde siyah başlangıç, aynı kaynağın DXcam geri dönüşünde son onayın tutulması ve JSONL’deki koşuya özel HMAC alanlarını kontrol et. Ayrı bir arşiv analizi veya sözdizimi kontrolü canlı test başarısı sayılmaz.

## 2. Hedefli regresyonlar

İlk komut yerel `.venv` Python’u ile `rtk proxy $py -m pytest -q tests/test_capture_session.py tests/test_safe_frame.py tests/test_regional.py tests/test_robustness.py tests/test_sensitive.py tests/test_ocr.py` olacak. Kabukta `$py` değeri `'.\.venv\Scripts\python.exe'`. RTK kullanılamazsa aynı Python komutu doğrudan çalıştırılır. Model ve tarayıcı gerektiren vakalar aşağıdaki ilgili aşamalarda çalıştırılır.

| No | Vaka ve test | Beklenen davranış |
| --- | --- | --- |
| 1 | DXcam + GPU hızlı kaydırma. `stage10b_live.py --trace-ocr --require-masked`, Chrome ve Edge, özgün 125 ms sahne akışı. | `11`, `15`, `23`, `27` sahnelerinin tam tarama, yayın ve aynı tarayıcı örneği birlikte görülür. Görülen bütün onaylarda sentetik hassas kutular kapalı kalır. Görülmeyen hedefler sonuçta `unexercised` olur. |
| 2 | MSS + CPU `clear → scroll` ve `test_changed_iban_without_current_context_holds_approval_until_full_scan`. | `4` numaralı sahnede bölgesel onay ya IBAN’ı kapatır ya da tam yeniden taramaya kadar eski onayı tutar. Yeni karede her iki satır kapalıdır. |
| 3 | `stage10b_ocr_compare.py --stage10c`, `scroll_regional` ve `scroll_full`. | Aynı sentetik girdide iki yol ayrı kaydedilir. Bölgesel adım reddedilirse önceki kare kalır ve aynı girdi `recovery` tam taramasına gider. Son kabul edilen karede açık kutu kalmaz. |
| 4 | `test_wrong_and_old_response_ids_cannot_replace_previous_approval`, `test_worker_detects_different_id_returned_by_process_and_releases_snapshot`. | Eski sonuç güncel kareye uygulanmadan reddedilir. |
| 5 | `test_generation_switch_during_poll_never_completes_the_retired_job`, `test_thread_source_change_immediately_invalidates_pending_approval`. | OCR yanıtı alınırken kaynak değişse bile eski iş onaya girmez. |
| 6 | `test_dxcam_filters_both_reused_timestamps_and_equal_roi_pixels`, `test_worker_keeps_result_with_original_frame_and_drops_busy_request`. | Alt tampon yeniden yazılırken eski yakalama ve iş kopyası aynı kalır. Tekrarlanan zaman damgası veya eşit BGR yeni iş oluşturmaz. |
| 7 | `test_changed_iban_without_current_context_holds_approval_until_full_scan`, `test_disjoint_changed_crops_keep_iban_context_and_clear_old_mask_coordinates`. | Eski maskenin koordinatı taşınmış içeriği onaylatmaz. Güncel OCR’dan sonra maske yeni kutuyu örter, eski koordinat temizlenir. |
| 8 | `test_adjacent_line_iban_is_merged_with_label_and_whole_boxes`, `test_three_line_verified_iban_uses_a_separate_label_and_all_lines`. | İki ve üç satır, etiket ve geçerli sağlama toplamıyla birleştirilir. Tüm değer kutuları maskelenir. |
| 9 | `test_source_and_resolution_clear_cache`, `test_resolution_change_blanks_output_and_rejects_stale_results`. | Geometri değişiminde önbellek silinir. Eski boyutlu kare reddedilir ve yeni geometri tam taranır. |
| 10 | `test_session_schedules_one_active_regional_job_and_pauses_on_overlap`. | Tek etkin iş sürer. Yeni kareler geldikçe en güncel uygun kare tutulur. |
| 11 | `test_errors_keep_previous_approved_image_or_black`, `test_dxcam_access_loss_resets_regional_base_without_replacing_the_approval`. | İş veya yakalama hatasında aynı kaynağın son onayı tutulur. DXcam kaybında sonraki uygun kare tam taranır. |
| 12 | `test_source_change_clears_previous_image_and_rejects_in_flight_result`, `test_source_change_and_stop_blank_the_share_synchronously`. | Yeni kaynak ilk onaya kadar siyah başlar ve eski kaynaktan kare yayımlanmaz. |

## 3. Tam pytest paketi

`rtk proxy $py -m pytest -q -p no:cacheprovider` ile tam paketi çalıştır. Seçmeli platform ve model testlerini raporda atlama nedenleriyle göster. Yeni regresyonların önceki Aşama 10B durumuyla karıştırılmasını önlemek için bu koşunun çıktısını ayrı dosyaya yaz.

## 4. CPU ve GPU kayıtlı korpus

`SSG_TEST_OCR_CORPUS=all` ortam değişkeniyle `rtk proxy $py -m pytest -q tests/test_stage10b_ocr.py` çalıştır. Ardından değişkeni temizle ve `rtk proxy $py stage10b_ocr_compare.py --stage10c` çalıştır. Bölgesel ilk denemeyi, tam yeniden taramayı ve bağımsız tam taramayı ayrı satırlar olarak değerlendir. Sentetik `burst_*_full` sahneleri CPU ve GPU’ya aynı üretilmiş BGR’yi verir. Canlı DXcam renk aktarımını sınamak için takip eden yerel pencere koşuları ayrıca gerekir. OCR işçisi GPU için `.venv-gpu` çalıştırıcısını kullanır. Koşu başlamadan etkin cihazı doğrula ve istenmeyen geri dönüşü ayrı kaydet.

## 5. MSS + GPU canlı

Önce `SSG_TEST_WINDOWS=mss-gpu` ile `rtk proxy $py -m pytest -q tests/test_stage10b_windows.py` kullan. Sonra Chrome’da `rtk proxy $py stage10b_live.py --capture mss --ocr gpu --browser $chrome --trace-ocr --require-masked` çalıştır. İlk onayı, tıklama/yazma/kaydırma geçişlerini, katı maske kapsamını ve etkin motoru kaydet. Browser değişkenleri Aşama 10B raporundaki kurulum yollarından doğrulanır.

## 6. DXcam + GPU canlı

`SSG_TEST_WINDOWS=dxcam-gpu` ile yerel pencere testini çalıştır. Tarayıcı düzeneğinde `--capture dxcam --ocr gpu --trace-ocr --require-masked` seç. 1280×720 sahnede `11`, `15`, `23`, `27` için `job`, `request_trace`, `input_trace`, `ocr_trace`, `detection_trace`, `publication_trace` ve `video_frame` alanlarını bağla. Aynı işte yakalanan, gönderilen ve dönen BGR HMAC değerleri eşleşmeli. Tarayıcı örneğinde işaretçi ile IBAN maske oranı eşzamanlı olmalı. Tanılama açıksa gecikme ve FPS geçitleri o koşudan değerlendirilmez.

## 7. MSS + CPU ve DXcam + CPU canlı

`SSG_TEST_WINDOWS=mss-cpu` ve `SSG_TEST_WINDOWS=dxcam-cpu` ile iki yerel pencere koşusunu ayrı yap. Sonra her biri için `stage10b_live.py --capture <motor> --ocr cpu --browser $chrome --trace-ocr --require-masked` çalıştır. `4` numaralı MSS + CPU sahnesinde bölgesel çalışma ile varsa `IBAN kapsamı` ret ve tam onay sırasını kaydet. Sonra `SSG_TEST_WINDOWS` değişkenini temizle.

## 8. Chrome ve Edge hızlı kaydırma

Dört motor/aygıt eşleşmesini hem Chrome hem Edge’de aynı sahnelerle çalıştır. Hedef işaretçi atlandığında, onay yoksa veya A vakasında tam tarama oluşmadığında koşu eksik kapsama olarak kaydedilir. Aynı senaryo ve tempo korunarak tekrar alınır. Hassas kutu açıklığı, kısmi maske ya da onaysız işaretçi başarısızlıktır. Ara karelerin tarayıcı maskesini sahne sonundaki görüntüye bağlama. Tanılama eşleştirmesini kullan.

## 9. Gecikme, farklı güvenli kare FPS ve donma

Tanılama kapalıyken aynı sentetik tarayıcı sahnelerini çalıştır. Ekran yakalama FPS, farklı ham kare FPS, yerel farklı onay FPS ve tarayıcıdaki farklı onaylı işaretçi FPS ayrı yazılır. Olaydan yerel onaya ve tarayıcıya kadar gecikme, medyan ve p95 ile verilir. Son onay sabit tutulduğunda donma süresini ölç. Statik bölümde sıfır yeni onay beklenir. `1280×720` ve uygulanabilirse `1920×1080` ayrı kurulum ve ölçüm olarak kaydedilir. Tek monitörde kaynak ile paylaşım penceresi çakışırsa o geometri için sonuç çıkarılmaz.

## 10. Dayanıklılık ve geri dönüş

DXcam + GPU için Chrome’da 120 saniyelik sabit bekleme ve özgün hareket bölümlerini çalıştır. GPU işçi hatasında eskisini tutma ve CPU’ya geçişi, DXcam erişim kaybında aynı kaynakta MSS ilk tam onayını, paylaşım penceresiyle çakışmada duraklamayı, yeni kaynak ve çözünürlük değişiminde siyah başlangıcı, açık GPU hazırlığında kapanışı denetle. `SSG_TEST_WINDOWS=gpu-close` kapanış vakasını seçer. İş, onay ve tarayıcı olayları her geçişte eşlenir. Çalıştırılan, atlanan, eksik kapsamlı ve başarısız vakalar ayrı kaydedilir.
