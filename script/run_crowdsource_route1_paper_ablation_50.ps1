param(
    [int]$Gpu = 0,
    [string[]]$Seeds = @("1234"),
    [int]$Epochs = 50,
    [int]$BatchSize = 128,
    [double]$Lr = 1e-4,
    [string]$DataDir = "Dataset/Crowdsource",
    [string]$Problem = "Crowdsource",
    [string]$Suite = "full",
    [string]$PythonExe = "E:\anaconda3\envs\eeg2rep\python.exe"
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

$timestamp = Get-Date -Format "yyyyMMdd_HHmmss"
$logRoot = Join-Path $root ("Results\ablation_logs\crowdsource_route1_paper_50ep_" + $timestamp)
New-Item -ItemType Directory -Path $logRoot -Force | Out-Null

if (-not [System.IO.Path]::IsPathRooted($PythonExe)) {
    $cmd = Get-Command $PythonExe -ErrorAction SilentlyContinue
    if ($null -ne $cmd) {
        $PythonExe = $cmd.Source
    }
}
if (-not (Test-Path $PythonExe)) {
    throw "Python executable not found: $PythonExe"
}
Write-Host "Using Python: $PythonExe"

# Accept both styles:
# -Seeds 1234 2024 3407
# -Seeds 1234,2024,3407
$normalizedSeeds = @()
foreach ($s in $Seeds) {
    if ($null -eq $s) { continue }
    $parts = $s.ToString().Split(",", [System.StringSplitOptions]::RemoveEmptyEntries)
    foreach ($p in $parts) {
        $seedText = $p.Trim()
        if ($seedText.Length -gt 0) {
            $normalizedSeeds += $seedText
        }
    }
}
if ($normalizedSeeds.Count -eq 0) {
    throw "No valid seeds provided."
}

$baseArgs = @(
    "--Training_mode", "Rep-Learning",
    "--problem", $Problem,
    "--data_dir", $DataDir,
    "--epochs", $Epochs,
    "--batch_size", $BatchSize,
    "--lr", $Lr,
    "--gpu", $Gpu,
    "--eeg2rep_method", "enhanced",
    "--use_temporal", "0",
    "--use_vicreg", "0",
    "--use_orthogonal", "0",
    "--use_content", "0",
    "--mask_strategy", "topk",
    "--mask_ratio", "0.4",
    "--samg_entropy_weight", "0.0",
    "--hard_negative_k", "0",
    "--samg_spectral_scale", "1.0",
    "--key_metric", "accuracy"
)

$configs = @(
    @{
        Name = "01_spectral_none_samg_on"
        Group = "spectral"
        Args = @{
            spectral_module = "none"
            use_samg = "1"
            samg_spectral_fusion = "none"
            samg_spectral_align_weight = "0.0"
            classifier_mode = "full"
        }
    },
    @{
        Name = "02_spectral_band_samg_on"
        Group = "spectral"
        Args = @{
            spectral_module = "band"
            use_samg = "1"
            samg_spectral_fusion = "gated"
            samg_spectral_align_weight = "0.05"
            classifier_mode = "full_spectral"
        }
    },
    @{
        Name = "03_spectral_afta_samg_on"
        Group = "spectral"
        Args = @{
            spectral_module = "afta"
            use_samg = "1"
            samg_spectral_fusion = "gated"
            samg_spectral_align_weight = "0.05"
            classifier_mode = "full_spectral"
        }
    },
    @{
        Name = "04_samg_off_afta"
        Group = "samg"
        Args = @{
            spectral_module = "afta"
            use_samg = "0"
            mask_strategy = "random"
            samg_spectral_fusion = "none"
            samg_spectral_align_weight = "0.0"
            classifier_mode = "full_spectral"
        }
    },
    @{
        Name = "05_samg_on_no_fusion_afta"
        Group = "samg"
        Args = @{
            spectral_module = "afta"
            use_samg = "1"
            samg_spectral_fusion = "none"
            samg_spectral_align_weight = "0.0"
            classifier_mode = "full_spectral"
        }
    },
    @{
        Name = "06_samg_on_add_fusion_afta"
        Group = "samg"
        Args = @{
            spectral_module = "afta"
            use_samg = "1"
            samg_spectral_fusion = "add"
            samg_spectral_align_weight = "0.05"
            classifier_mode = "full_spectral"
        }
    },
    @{
        Name = "07_samg_on_gated_fusion_afta"
        Group = "samg"
        Args = @{
            spectral_module = "afta"
            use_samg = "1"
            samg_spectral_fusion = "gated"
            samg_spectral_align_weight = "0.05"
            classifier_mode = "full_spectral"
        }
    },
    @{
        Name = "08_classifier_full_afta"
        Group = "classifier"
        Args = @{
            spectral_module = "afta"
            use_samg = "1"
            samg_spectral_fusion = "gated"
            samg_spectral_align_weight = "0.05"
            classifier_mode = "full"
        }
    },
    @{
        Name = "09_classifier_full_spectral_afta"
        Group = "classifier"
        Args = @{
            spectral_module = "afta"
            use_samg = "1"
            samg_spectral_fusion = "gated"
            samg_spectral_align_weight = "0.05"
            classifier_mode = "full_spectral"
        }
    }
)

if ($Suite -eq "core") {
    $configs = $configs | Where-Object {
        $_.Name -in @(
            "01_spectral_none_samg_on",
            "02_spectral_band_samg_on",
            "03_spectral_afta_samg_on",
            "04_samg_off_afta",
            "07_samg_on_gated_fusion_afta"
        )
    }
}
elseif ($Suite -ne "full") {
    throw "Suite must be 'core' or 'full'."
}

function Convert-ToArgList {
    param(
        [Parameter(Mandatory = $true)]
        [hashtable]$Map
    )

    $result = @()
    foreach ($key in $Map.Keys) {
        $result += @("--$key", [string]$Map[$key])
    }
    return $result
}

function Parse-MetricsFromLog {
    param(
        [Parameter(Mandatory = $true)]
        [string]$LogPath
    )

    $lpAcc = ""
    $testAcc = ""
    $testF1 = ""
    $testAuroc = ""
    $testAuprc = ""

    if (-not (Test-Path $LogPath)) {
        return @{
            linear_probe_best = $lpAcc
            test_accuracy = $testAcc
            test_f1 = $testF1
            test_auroc = $testAuroc
            test_auprc = $testAuprc
        }
    }

    $lpLine = Select-String -Path $LogPath -Pattern "线性探测最佳测试准确率:\s*([0-9.]+)" | Select-Object -Last 1
    if ($null -ne $lpLine -and $lpLine.Matches.Count -gt 0) {
        $lpAcc = $lpLine.Matches[0].Groups[1].Value
    }

    $summaryLine = Select-String -Path $LogPath -Pattern "Best Model Test Summary:.*" | Select-Object -Last 1
    if ($null -ne $summaryLine) {
        $line = $summaryLine.Line

        $accMatch = [regex]::Match($line, "accuracy:\s*([0-9.]+)")
        if ($accMatch.Success) { $testAcc = $accMatch.Groups[1].Value }

        $f1Match = [regex]::Match($line, "f1:\s*([0-9.]+)")
        if ($f1Match.Success) { $testF1 = $f1Match.Groups[1].Value }

        $aurocMatch = [regex]::Match($line, "AUROC:\s*([0-9.]+)")
        if ($aurocMatch.Success) { $testAuroc = $aurocMatch.Groups[1].Value }

        $auprcMatch = [regex]::Match($line, "AUPRC:\s*([0-9.]+)")
        if ($auprcMatch.Success) { $testAuprc = $auprcMatch.Groups[1].Value }
    }

    return @{
        linear_probe_best = $lpAcc
        test_accuracy = $testAcc
        test_f1 = $testF1
        test_auroc = $testAuroc
        test_auprc = $testAuprc
    }
}

$summary = @()

foreach ($seed in $normalizedSeeds) {
    foreach ($cfg in $configs) {
        $runName = ("seed_" + $seed + "__" + $cfg.Name)
        $logPath = Join-Path $logRoot ($runName + ".log")
        $errPath = Join-Path $logRoot ($runName + ".err.log")
        $cfgArgs = Convert-ToArgList -Map $cfg.Args
        $args = @("main.py") + $baseArgs + @("--seed", $seed) + $cfgArgs

        Write-Host "=================================================="
        Write-Host "Running: $runName"
        Write-Host "Group: $($cfg.Group)"
        Write-Host "Log: $logPath"
        Write-Host "=================================================="

        $proc = Start-Process -FilePath $PythonExe `
            -ArgumentList $args `
            -NoNewWindow `
            -Wait `
            -PassThru `
            -RedirectStandardOutput $logPath `
            -RedirectStandardError $errPath

        $metrics = Parse-MetricsFromLog -LogPath $logPath

        $summary += [PSCustomObject]@{
            run_name = $runName
            group = $cfg.Group
            seed = $seed
            spectral_module = $cfg.Args["spectral_module"]
            use_samg = $cfg.Args["use_samg"]
            samg_spectral_fusion = $cfg.Args["samg_spectral_fusion"]
            samg_spectral_align_weight = $cfg.Args["samg_spectral_align_weight"]
            classifier_mode = $cfg.Args["classifier_mode"]
            linear_probe_best = $metrics["linear_probe_best"]
            test_accuracy = $metrics["test_accuracy"]
            test_f1 = $metrics["test_f1"]
            test_auroc = $metrics["test_auroc"]
            test_auprc = $metrics["test_auprc"]
            exit_code = $proc.ExitCode
            stdout_log = $logPath
            stderr_log = $errPath
        }
    }
}

$summaryPath = Join-Path $logRoot "run_summary.csv"
$summary | Export-Csv -Path $summaryPath -NoTypeInformation -Encoding UTF8

Write-Host ""
Write-Host "All runs finished."
Write-Host "Suite: $Suite"
Write-Host "Summary: $summaryPath"
Write-Host "Log dir: $logRoot"
