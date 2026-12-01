param(
    [string]$RawRoot = 'D:\mira_data\raw',
    [ValidateSet('2026-08', '2026-09')]
    [string[]]$Months = @('2026-08', '2026-09')
)

$ErrorActionPreference = 'Stop'
$archiveInfo = @{
    '2026-08' = @{ Bytes = 30145862359; Sha256 = '6bf6fa8a5dee7bb81d1874ac312160060daf12f18a29dc2740a3bf6f5e5e6248' }
    '2026-09' = @{ Bytes = 29224520887; Sha256 = '1de8eb64fed443f4be310c779e8d60a13bcfc6e3b104bcb39a018eb056edec89' }
}

foreach ($month in $Months) {
    $expected = $archiveInfo[$month]
    $name = "lichess_db_standard_rated_$month.pgn.zst"
    $archive = Join-Path $RawRoot $name
    $partial = "$archive.part"
    $url = "https://database.lichess.org/standard/$name"
    $candidate = $archive
    if (-not (Test-Path -LiteralPath $archive -PathType Leaf)) {
        $candidate = $partial
        $partialSize = if (Test-Path -LiteralPath $partial -PathType Leaf) {
            (Get-Item -LiteralPath $partial).Length
        } else { 0 }
        if ($partialSize -lt $expected.Bytes) {
            Write-Output "Downloading $month from byte $partialSize to $partial"
            curl.exe --fail --silent --show-error --connect-timeout 30 --continue-at - --output $partial $url
            if ($LASTEXITCODE -ne 0) {
                throw "Download for $month stopped. Re-running the script resumes the partial file."
            }
        }
    }
    if ((Get-Item -LiteralPath $candidate).Length -ne $expected.Bytes) {
        throw "Unexpected byte count for $candidate"
    }
    Write-Output "Verifying SHA-256 for $month"
    if ((Get-FileHash -LiteralPath $candidate -Algorithm SHA256).Hash -ine $expected.Sha256) {
        throw "SHA-256 mismatch for $candidate"
    }
    if ($candidate -eq $partial) {
        Move-Item -LiteralPath $partial -Destination $archive
    }
    Write-Output "Verified $archive"
}
