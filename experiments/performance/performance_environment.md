# SensitiveScreenGuard Aşama 10A deney ortamı

Deney, Windows 11 26H2 ve Python 3.11.18 x64 üzerinde yapıldı. İşlemci AMD Ryzen 7 260 (8 çekirdek, 16 mantıksal işlemci). Radeon 780M, 2112×1320 çözünürlükteki 165 Hz birincil ekranı sürüyordu. Windows, NVIDIA adaptörü için etkin ekran modu bildirmedi. DXcam Radeon çıkışını `Device[0] Output[0]` olarak listeledi. Kullanılan DXGI adaptörünün LUID değeri `0x00000000_0x000124CE` idi.

NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB VRAM ve Blackwell compute capability 12.0 bildirdi. NVIDIA 621.24 sürücüsünde `nvidia-smi` CUDA 13.5 sürücü desteği gösterdi. Deney için seçilen resmi PaddlePaddle 3.3.1 `cp311-win_amd64` wheel'i CUDA 12.9 ve cuDNN 9.9 çalışma zamanını kullanır. Blackwell için yerel Toolkit desteği CUDA 12.8 ile başladı. [NVIDIA CUDA GPU tablosu](https://developer.nvidia.com/cuda/gpus) · [NVIDIA CUDA 12.8](https://developer.nvidia.com/blog/cuda-toolkit-12-8-delivers-nvidia-blackwell-support/) · [PaddlePaddle Windows kurulum kılavuzu](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/windows-pip.md) · [Resmi CUDA 12.9 wheel dizini](https://www.paddlepaddle.org.cn/packages/stable/cu129/paddlepaddle-gpu/)

Her OCR çalıştırması PaddleOCR 3.7.0, PaddleX 3.7.2, NumPy 2.3.5, OpenCV 4.10.0.84 ve mevcut PP-OCRv5 mobil ağırlıklarını kullandı. Yakalamada MSS 10.2.0, DXcam 0.3.0 ve PySide6 Essentials 6.12.0 kullanıldı. DXcam BGR çıkışıyla `dxgi` ve OpenCV işlemci seçeneğinde çalıştırıldı. Sürücü, ekran konfigürasyonu, model SHA-256 değerleri ve Python paketlerinin dökümü [environment.json](performance_results/environment.json) içinde yer alır. [DXcam 0.3.0 belgeleri](https://pypi.org/project/dxcam/0.3.0/) · [DXcam proje deposu](https://github.com/ra1nty/DXcam)

## Ayrı ortamı kurma

PowerShell komutlarını proje kökünde çalıştırın. Üretim `.venv` dizini yalnızca mevcut paketleri ve CPU referansını sağlayan okunabilir bir giriş. Deney Python'u önce kendi paket dizinini arar. GPU deneyi CUDA ile derlenen `paddle` içe aktarılmadığında hata verir. Model dosyaları mevcut `.ocr-models` dizininden okunur ve PaddleX deney önbelleğini deney dizinine yazar.

```powershell
$exp = 'experiments/performance'
.\.venv\Scripts\python.exe -m venv "$exp/.venv"
$py = "$exp/.venv/Scripts/python.exe"
$prodSite = (Resolve-Path '.venv/Lib/site-packages').Path
Set-Content -Encoding ascii "$exp/.venv/Lib/site-packages/production-readonly.pth" $prodSite
& $py -m pip install --no-cache-dir 'dxcam==0.3.0' 'comtypes==1.5.0' 'numpy==2.3.5' 'psutil==7.2.2' 'nvidia-ml-py==13.615.71'
$wheel = 'https://paddle-whl.cdn.bcebos.com/stable/cu129/paddlepaddle-gpu/paddlepaddle_gpu-3.3.1-cp311-cp311-win_amd64.whl'
& $py -m pip install --no-cache-dir --no-deps $wheel
$cuda = & $py -c "import importlib.metadata as m; print(*[r for r in m.requires('paddlepaddle-gpu') if r.startswith('nvidia-')], sep=chr(10))"
& $py -m pip install --no-cache-dir $cuda 'nvidia-nvjitlink-cu12==12.9.86'
& $py -c "import paddle; print(paddle.__file__, paddle.is_compiled_with_cuda(), paddle.version.cuda(), paddle.version.cudnn()); paddle.utils.run_check()"
```

Bu kurulum NVIDIA CUDA Runtime 12.9.37, cuDNN 9.9.0.52, cuBLAS 12.9.0.13, cuFFT 11.4.0.6, cuRAND 10.3.10.19, cuSOLVER 11.7.4.40, cuSPARSE 12.5.9.5 ve nvJitLink 12.9.86 paketlerini deney ortamına kurar. Bu makinede ilk DLL yoklaması yalnız başına Paddle wheel'iyle `cublas64_12.dll` / Windows 126 hatası verdi. Kurulum komutları wheel'in istediği çalışma zamanı paketlerini de içerir. [Resmi PaddlePaddle Windows kılavuzu](https://github.com/PaddlePaddle/docs/blob/develop/docs/install/pip/windows-pip.md)

## Ölçümü tekrarlama

Canlı yakalama, fiziksel Windows oturumunda masaüstünün üzerinde sentetik tam ekran pencere açar. Ölçümler seri çalıştırılır. Dosyalara yalnızca ölçümler, sentetik kare kimliği, OCR kutuları, güven skorları ve normalize sentetik OCR metninin SHA-256 özeti yazılır. Yakalama deneyinde Windows PDH sayaçları doğrudan DXGI adaptör LUID'si ile eşleştirilir. NVML ölçümleri NVIDIA adaptörünün toplam aktivitesini verir. [Microsoft PDH sayaç dizisi](https://learn.microsoft.com/en-us/windows/win32/api/pdh/nf-pdh-pdhgetformattedcounterarrayw) · [NVIDIA NVML](https://developer.nvidia.com/management-library-nvml)

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$prod = '.\.venv\Scripts\python.exe'
$exp = 'experiments/performance'
$py = "$exp/.venv/Scripts/python.exe"
& $prod "$exp/ocr_bench.py" --device cpu --name cpu2 --replay
& $py "$exp/capture_bench.py" --seconds 4 --repeat 2
& $py "$exp/ocr_bench.py" --device gpu:0 --name gpu6 --replay
& $py "$exp/ocr_bench.py" --device gpu:0 --batch 1 --name gpu1
& $py "$exp/ocr_bench.py" --device gpu:0 --batch 12 --name gpu12
foreach ($i in 2, 3) {
    & $prod "$exp/ocr_bench.py" --device cpu --name "cpu2_cold$i" --repeat 0
    & $py "$exp/ocr_bench.py" --device gpu:0 --name "gpu6_cold$i" --repeat 0
}
& $prod "$exp/ocr_bench.py" --device cpu --threads 4 --name cpu4
& $py "$exp/ocr_bench.py" --device gpu:0 --batch 12 --name gpu12_validation --repeat 0 --replay
& $py "$exp/ocr_bench.py" --device gpu:0 --name gpu6_recheck
& "$exp/environment_probe.ps1"
& $py "$exp/summarize.py"
& $prod -m pytest -q -p no:cacheprovider
```

CPU yönetimli OCR oynatımı aynı üretim güvenli kare yöneticisini kullanır. GPU ve CPU'nun aynı modeli ve aynı yerel doğruluk verisini kullandığını yeniden doğrulamak için `--replay` ile `stage7_dataset` ve `stage8_dataset` PNG pikselleri ile anotasyonları da karşılaştırılır. Yeni Python süreciyle yapılan soğuk başlangıç tekrarı model yükleme ve ilk tahmin içerir. İşletim sistemi dosya önbelleği sıfırlanmamıştır.
