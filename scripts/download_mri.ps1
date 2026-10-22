$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Destination = Join-Path $ProjectRoot "data\mri_archives"
$Reports = Join-Path $ProjectRoot "reports"
$LogFile = Join-Path $Reports "download_mri.log"
$BaseUrl = "https://zenodo.org/api/records/7866555/files"

New-Item -ItemType Directory -Force -Path $Destination | Out-Null
New-Item -ItemType Directory -Force -Path $Reports | Out-Null

$Files = @(
    @{ Name = "participants.csv"; Size = 78685;      Md5 = "950c72d2916decc201e1f2352adcbd33" },
    @{ Name = "ROIs.zip";        Size = 21840;      Md5 = "2e9b9122b2cc8a9b27039f20dd5e28ce" },
    @{ Name = "Set2.zip";        Size = 249076868;  Md5 = "2c73e7831995d6edfe4e53802b576aa9" },
    @{ Name = "Set1.zip";        Size = 314540249;  Md5 = "81f13c66d52fd290b85c03251dbbb36c" },
    @{ Name = "Set5.zip";        Size = 332455317;  Md5 = "c1260be41c4ae646901131529998d396" },
    @{ Name = "Set6.zip";        Size = 404087535;  Md5 = "4a38262b1cadeacabbbc4e96953ee5b8" },
    @{ Name = "Set3.zip";        Size = 783679620;  Md5 = "4e23056db99a10573fdf99f1aa72a997" },
    @{ Name = "Set4.zip";        Size = 1098884554; Md5 = "1c8779ad88443ce5b9835ac29f7c94a4" }
)

function Write-Log([string]$Message) {
    $Line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $Message
    $Line | Tee-Object -FilePath $LogFile -Append
}

Write-Log "MRI archive download started."

foreach ($File in $Files) {
    $Path = Join-Path $Destination $File.Name
    $Url = "$BaseUrl/$($File.Name)/content"
    $CurrentSize = if (Test-Path -LiteralPath $Path) { (Get-Item -LiteralPath $Path).Length } else { 0 }

    if ($CurrentSize -lt $File.Size) {
        Write-Log "Downloading $($File.Name): $CurrentSize / $($File.Size) bytes."
        & curl.exe -L --fail --retry 20 --retry-delay 5 -C - --output $Path $Url
        if ($LASTEXITCODE -ne 0) {
            throw "Download failed for $($File.Name) with curl exit code $LASTEXITCODE."
        }
    }

    $ActualSize = (Get-Item -LiteralPath $Path).Length
    if ($ActualSize -ne $File.Size) {
        throw "Size mismatch for $($File.Name): expected $($File.Size), got $ActualSize."
    }

    Write-Log "Checking MD5 for $($File.Name)."
    $ActualMd5 = (Get-FileHash -LiteralPath $Path -Algorithm MD5).Hash.ToLowerInvariant()
    if ($ActualMd5 -ne $File.Md5) {
        throw "MD5 mismatch for $($File.Name): expected $($File.Md5), got $ActualMd5."
    }

    Write-Log "VERIFIED $($File.Name) ($ActualSize bytes)."
}

Write-Log "ALL_DOWNLOADS_VERIFIED"
