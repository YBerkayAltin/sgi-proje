# SensitiveScreenGuard

SensitiveScreenGuard, Windows ekranında veya seçilen bölgede hassas metinleri yerel OCR ile tespit edip maskeli kareleri ayrı bir paylaşım penceresinde gösteren ders projesi prototipidir. T.C. kimlik numarası, kart numarası, Türkiye IBAN'ı, e-posta, telefon, parola ve API anahtarı için kurallar içerir.

## Bileşenler

- MSS veya DXcam ile ekran yakalama ve bölgesel değişim analizi
- PaddleOCR CPU/GPU; isteğe bağlı RapidOCR GPU
- Otomatik ve manuel maske, güvenli kare onayı ve acil karartma
- PySide6 kontrol paneli ve paylaşılabilir görüntü penceresi
- Deneysel kaydırma takibi, görsel PII ve akıllı giriş alanı tespiti

[Mimari](docs/architecture.md) · [Ölçümler ve açık sorunlar](docs/degerlendirme.md)

## Çalıştırma

Windows'ta Python 3.11 kullanın. CPU yolu için:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --gui
```

DXcam ve GPU yollarının bağımlılıkları `requirements-dxcam.txt`, `requirements-gpu.txt` ve `requirements-rapid.txt` dosyalarında yer alır. OCR model dosyaları ve GPU çalışma ortamı bu depoya dahil değildir. Başlatma ve model kurulumunun yerel ortamda ayrıca hazırlanması gerekir.

Toplantı uygulamasında yalnızca **SensitiveScreenGuard - Paylaşılabilir Görüntü** penceresini seçin. OCR algılaması tüm ekran içerikleri için eksiksiz koruma garantisi vermez. Güvenli kare onayı belirsiz olduğunda son onaylı görüntü tutulabilir.

## Kapsam

Bu depo kaynak kodu, test kodu ve sonuçların kişisel bilgi içermeyen özetini içerir. Yerel sanal ortamlar, OCR modelleri, ham ekran görüntüleri, tanılama günlükleri ve öğrenci bilgileri bulunan belgeler yayımlanmadı.
