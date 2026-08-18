[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$SourceRelease,

    [Parameter(Mandatory = $true)]
    [string]$WorkRoot,

    [string]$Python = "python",

    [int]$BatchSize = 4
)

$ErrorActionPreference = "Stop"

if ($BatchSize -le 0) {
    throw "BatchSize must be positive"
}
if (-not (Test-Path -LiteralPath $SourceRelease -PathType Container)) {
    throw "Source release does not exist: $SourceRelease"
}
if (Test-Path -LiteralPath $WorkRoot) {
    throw "WorkRoot already exists; refusing to overwrite: $WorkRoot"
}

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Intermediate = Join-Path $WorkRoot "01-intermediate"
$Final = Join-Path $WorkRoot "02-final"
$ReportDir = Join-Path $WorkRoot "reports"
New-Item -ItemType Directory -Path $WorkRoot, $ReportDir | Out-Null

function Invoke-Checked {
    param(
        [Parameter(Mandatory = $true)]
        [scriptblock]$Command,

        [Parameter(Mandatory = $true)]
        [string]$Name
    )

    & $Command
    if ($LASTEXITCODE -ne 0) {
        throw "$Name failed with exit code $LASTEXITCODE"
    }
}

Push-Location $ProjectRoot
try {
    Invoke-Checked -Name "Source snapshot manifest" -Command {
        & $Python -u ".\tools\build_safemt_source_snapshot.py" `
            --input-root $SourceRelease `
            --report (Join-Path $ReportDir "safemt-source-snapshot.json")
    }

    Invoke-Checked -Name "Stage 1 conversion" -Command {
        & $Python -u ".\convert_multitask_release.py" `
            --input-root $SourceRelease `
            --output-root $Intermediate `
            --batch-size $BatchSize `
            --datasets SafeMT
    }

    Invoke-Checked -Name "Stage 1 verification" -Command {
        & $Python -u ".\verify_multitask_release.py" `
            --input-root $SourceRelease `
            --output-root $Intermediate `
            --batch-size $BatchSize `
            --datasets SafeMT `
            --report (Join-Path $ReportDir "safemt-intermediate-validation.json")
    }

    $IntermediateParquet = Join-Path $Intermediate "parquet\safemt"
    Invoke-Checked -Name "Intermediate SafeMT audit" -Command {
        & $Python -u ".\tools\audit_safemt_intermediate.py" `
            --input-root $IntermediateParquet `
            --report (Join-Path $ReportDir "safemt-source-audit.json") `
            --batch-size 64 `
            --expected-rows 10000
    }

    Invoke-Checked -Name "Stage 2 dual-taxonomy conversion" -Command {
        & $Python -u ".\convert_safemt_dual_release.py" `
            --input-root $IntermediateParquet `
            --output-root $Final `
            --batch-size $BatchSize
    }

    Invoke-Checked -Name "Final four-file verification" -Command {
        & $Python -u ".\verify_safemt_dual_release.py" `
            --input-root $IntermediateParquet `
            --output-root $Final `
            --batch-size $BatchSize `
            --expected-rows 10000 `
            --report (Join-Path $ReportDir "safemt-final-validation.json")
    }

    Invoke-Checked -Name "Final file checksums" -Command {
        & $Python -u ".\tools\hash_safemt_release.py" `
            --release-root $Final `
            --report (Join-Path $ReportDir "safemt-release-checksums.json")
    }
}
finally {
    Pop-Location
}

Write-Host "SafeMT pipeline completed"
Write-Host "Final release: $Final"
Write-Host "Reports: $ReportDir"
