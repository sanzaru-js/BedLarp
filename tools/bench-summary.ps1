# SPDX-License-Identifier: GPL-3.0-or-later
# The benchmark's lines (LARP_BENCH, crates/larp-hle/src/bench.rs) out of one or more logs, as a table;
# with two or more logs, each step of every log after the first against the same step of the first (A/B).
# After ReVIctory's scripts/bench.ps1 log parser (GPL-3.0-or-later).
#
#   powershell -NoProfile -File tools\bench-summary.ps1 logs\play-A.log logs\play-B.log
param([Parameter(Mandatory = $true, ValueFromRemainingArguments = $true)][string[]]$Log)
$ErrorActionPreference = 'Stop'
# The log's numbers have a decimal point whatever the PC's language.
$num = [Globalization.NumberStyles]::Float; $inv = [Globalization.CultureInfo]::InvariantCulture
$keys = 'seconds', 'frames', 'fps', 'ms_mean', 'ms_median', 'ms_p95', 'ms_p99', 'ms_max', 'gpu_ms', 'card_gfx_ms', 'card_compute_ms'

function Read-Bench([string]$path) {
    $rows = @()
    $done = $null
    foreach ($line in (Get-Content -LiteralPath $path) -replace '\x1b\[[0-9;]*m', '') {
        if ($line -match 'bench: BENCH_STEP (name=.*)$') {
            $row = [ordered]@{ log = Split-Path -Leaf $path }
            foreach ($m in [regex]::Matches($Matches[1], '(\w+)=(\S+)')) { $row[$m.Groups[1].Value] = $m.Groups[2].Value }
            $rows += [pscustomobject]$row
        } elseif ($line -match 'BENCH_DONE status=(\w+)') { $done = $Matches[1] }
    }
    if (-not $done) { Write-Host "$path : no BENCH_DONE (the run did not end by itself)" -ForegroundColor Yellow }
    elseif ($done -ne 'ok') { Write-Host "$path : BENCH_DONE status=$done" -ForegroundColor Red }
    , $rows
}

$all = @($Log | ForEach-Object { , (Read-Bench $_) })
$all | ForEach-Object { $_ } | Format-Table (@('log', 'name', 'kind') + $keys) -AutoSize | Out-String -Width 250 | Write-Host
if ($all.Count -ge 2) {
    $a = $all[0]
    for ($i = 1; $i -lt $all.Count; $i++) {
        $delta = foreach ($row in $all[$i]) {
            $base = $a | Where-Object { $_.name -eq $row.name } | Select-Object -First 1
            if (-not $base) { continue }
            $d = [ordered]@{ step = $row.name }
            foreach ($k in 'fps', 'ms_median', 'ms_p95', 'ms_p99', 'gpu_ms', 'card_gfx_ms') {
                $x = 0.0; $y = 0.0
                if ([double]::TryParse($base.$k, $num, $inv, [ref]$x) -and [double]::TryParse($row.$k, $num, $inv, [ref]$y) -and $x -ne 0) {
                    $d[$k] = '{0:N2} -> {1:N2} ({2:+0.0;-0.0}%)' -f $x, $y, (100 * ($y - $x) / $x)
                } else { $d[$k] = '-' }
            }
            [pscustomobject]$d
        }
        Write-Host "B = $($Log[$i]) against A = $($Log[0]) (fps: higher is better; ms: lower is better)" -ForegroundColor Cyan
        $delta | Format-Table -AutoSize | Out-String -Width 250 | Write-Host
    }
}
