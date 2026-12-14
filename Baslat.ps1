$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$env:PYTHONUTF8 = "1"
$env:ANONYMIZED_TELEMETRY = "False"
$env:OLLAMA_HOST = "127.0.0.1:11434"
function CheckExit([string]$message) {
    if ($LASTEXITCODE -ne 0) { throw $message }
}
function ServerReady {
    try {
        $null = Invoke-RestMethod "http://127.0.0.1:11434/api/tags" -TimeoutSec 3
        return $true
    } catch { return $false }
}
try {
    $ollama = (Get-Command ollama.exe -ErrorAction SilentlyContinue).Source
    if (-not $ollama) { $ollama = Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe" }
    if (-not (Test-Path -LiteralPath $ollama)) {
        throw "Ollama bulunamadi. https://ollama.com/download/windows adresinden kurup Baslat.ps1 dosyasini yeniden ac."
    }
    if (-not (ServerReady)) {
        Start-Process -FilePath $ollama -ArgumentList "serve" -WindowStyle Minimized
        for ($i=0; $i -lt 30 -and -not (ServerReady); $i++) { Start-Sleep 1 }
        if (-not (ServerReady)) { throw "Ollama baslamadi. Ollama uygulamasini acip tekrar dene." }
    }
    $installed = (Invoke-RestMethod "http://127.0.0.1:11434/api/tags").models.name
    foreach ($model in @("llama3.2:3b","qwen3-embedding:0.6b")) {
        if ($installed -notcontains $model) {
            & $ollama pull $model
            CheckExit "Model indirilemedi: $model. Internet baglantisini kontrol edip yeniden baslat."
        }
    }
    $uv = Join-Path $PSScriptRoot ".araclar\uv.exe"
    $python = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $uv)) {
        Write-Host "Python kurulum araci indiriliyor..."
        $dir = New-Item -ItemType Directory -Force ".araclar"
        $zip = Join-Path $dir.FullName "uv.zip"
        Invoke-WebRequest -UseBasicParsing "https://github.com/astral-sh/uv/releases/latest/download/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip
        Expand-Archive -LiteralPath $zip -DestinationPath $dir.FullName -Force
        if (-not (Test-Path $uv)) { throw "uv.exe arsivden cikarilamadi." }
        Remove-Item -LiteralPath $zip
    }
    if (-not (Test-Path $python)) {
        & $uv venv --python 3.11 --python-preference managed .venv
        CheckExit "Python 3.11 ortami kurulamadi."
    }
    $deps = Join-Path $PSScriptRoot "requirements.txt"
    $stamp = ".venv\sau-deps.txt"
    $hash = (Get-FileHash -LiteralPath $deps).Hash
    if (-not (Test-Path $stamp) -or (Get-Content $stamp -Raw).Trim() -ne $hash) {
        Write-Host "Docling, LangChain, ChromaDB kuruluyor..."
        & $uv pip install --python $python -r $deps
        CheckExit "Paket kurulumu tamamlanamadi. Baslat.ps1 ile yeniden dene."
        Set-Content $stamp $hash
    }
    & $python -X utf8 rag.py
    CheckExit "Uygulama kapandi. Yukaridaki hata mesajini kontrol et."
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}
