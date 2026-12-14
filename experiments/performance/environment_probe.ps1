$ErrorActionPreference = 'Stop'
$root = Split-Path (Split-Path $PSScriptRoot)
$production = Join-Path $root '.venv/Scripts/python.exe'
$experimental = Join-Path $PSScriptRoot '.venv/Scripts/python.exe'
$result = Join-Path $PSScriptRoot 'performance_results/environment.json'
$windows = Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion'
$gpu = Get-CimInstance Win32_VideoController | Select-Object Name, DriverVersion,
    CurrentHorizontalResolution, CurrentVerticalResolution, CurrentRefreshRate
$sourceModes = Get-CimInstance -Namespace root/wmi -ClassName WmiMonitorListedSupportedSourceModes -ErrorAction SilentlyContinue |
    ForEach-Object { $_.MonitorSourceModes } | Select-Object HorizontalActivePixels, VerticalActivePixels -Unique
$cpu = Get-CimInstance Win32_Processor | Select-Object Name, NumberOfCores, NumberOfLogicalProcessors
$hashes = Get-ChildItem (Join-Path $root '.ocr-models/*_infer/inference.pdiparams') | ForEach-Object {
    [ordered]@{ model = $_.Directory.Name; sha256 = (Get-FileHash -LiteralPath $_.FullName).Hash }
}
$packages = "import importlib.metadata as m; import sys,json; print(json.dumps(dict(python=sys.version.split()[0], packages={d.metadata['Name']: d.version for d in m.distributions() if d.metadata['Name']})))"
$nvidia = nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total,display_active,driver_model.current --format=csv
$localBytes = (Get-ChildItem (Join-Path $PSScriptRoot '.venv') -Recurse -File | Measure-Object -Property Length -Sum).Sum
[ordered]@{
    captured_at = (Get-Date -Format o)
    windows = [ordered]@{ edition = $windows.EditionID; release = $windows.DisplayVersion; build = "$($windows.CurrentBuild).$($windows.UBR)" }
    cpu = $cpu
    system_ram_mib = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1MB)
    display_adapters = @($gpu)
    monitor_wmi_source_modes = @($sourceModes)
    nvidia_smi_header = (nvidia-smi | Select-Object -First 4)
    nvidia_smi_query = @($nvidia)
    production = (& $production -c $packages | ConvertFrom-Json)
    experiment = (& $experimental -c $packages | ConvertFrom-Json)
    experiment_venv_mib = [math]::Round($localBytes / 1MB, 1)
    requirements_sha256 = (Get-FileHash (Join-Path $root 'requirements.txt')).Hash
    model_weights = @($hashes)
} | ConvertTo-Json -Depth 6 | Set-Content -Encoding utf8 $result
