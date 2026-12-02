$ErrorActionPreference='Stop'
$ProgressPreference='SilentlyContinue'
$base=(Resolve-Path '.').Path
$runtime=Join-Path $base 'python-local-31210'
$python=Join-Path $runtime 'python.exe'
New-Item $runtime -Force -ItemType Directory | Out-Null
if (!(Test-Path $python)) {
    $package=Join-Path $base 'python-3.12.10-embed-amd64.zip'
    Invoke-WebRequest -UseBasicParsing -Uri 'https://www.python.org/ftp/python/3.12.10/python-3.12.10-embed-amd64.zip' -OutFile $package
    if ((Get-FileHash $package -Algorithm MD5).Hash -ne 'FE8EF205F2E9C3BA44D0CF9954E1ABD3') {throw 'Python package checksum mismatch'}
    Expand-Archive -LiteralPath $package -DestinationPath $runtime -Force
}
$site=Join-Path $runtime 'Lib\site-packages'
New-Item $site -Force -ItemType Directory | Out-Null
Set-Content (Join-Path $runtime 'python312._pth') -Encoding Ascii -Value @('python312.zip','.','Lib\site-packages','..\gpu-render\native')
if (!(Test-Path (Join-Path $site 'numpy\__init__.py'))) {
    $metadata=Invoke-RestMethod -Uri 'https://pypi.org/pypi/numpy/2.2.6/json'
    $wheel=@($metadata.urls | Where-Object filename -eq 'numpy-2.2.6-cp312-cp312-win_amd64.whl')
    if ($wheel.Count -ne 1) {throw 'NumPy wheel unavailable'}
    $file=Join-Path $base 'numpy-2.2.6-cp312.zip'
    Invoke-WebRequest -UseBasicParsing -Uri $wheel[0].url -OutFile $file
    if ((Get-FileHash $file -Algorithm SHA256).Hash -ne $wheel[0].digests.sha256) {throw 'NumPy wheel checksum mismatch'}
    Expand-Archive -LiteralPath $file -DestinationPath $site -Force
}
& $python -c 'import numpy,sys; print(sys.version,numpy.__version__)'
if($LASTEXITCODE) {throw 'Local Python or NumPy failed to import'}
