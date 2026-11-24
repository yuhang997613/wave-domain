# nn_continuum 一键三语言验证
# 用法: powershell -File nn_continuum/run_verify.ps1  (或 cd nn_continuum; ./run_verify.ps1)
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
$fail = 0

Write-Host "== [1/3] Rust: build + test + run ==" -ForegroundColor Cyan
Push-Location "$root/rust"
cargo build --offline 2>&1 | Out-Null
cargo test --offline 2>&1 | Select-String -Pattern "test result" | ForEach-Object { Write-Host $_.Line }
cargo run --offline 2>&1 | Select-String -Pattern "^\[|总体|wrote" | ForEach-Object { Write-Host $_.Line }
if ($LASTEXITCODE -ne 0) { $fail = 1 }
Pop-Location

Write-Host "`n== [2/3] Python: V1..V13 (含虚拟多域PCU训练) ==" -ForegroundColor Cyan
Push-Location "$root/python"
$env:PYTHONIOENCODING = "utf-8"
python verify.py 2>&1
if ($LASTEXITCODE -ne 0) { $fail = 1 }
Pop-Location

Write-Host "`n== [3/3] RTL: iverilog T1..T4 (引用 ../qtm_gates.v) ==" -ForegroundColor Cyan
Push-Location "$root/rtl"
iverilog -g2012 -o ../sim/cn_tb.vvp tb_cn.v cn_qtm_sched.v cn_gate_lane.v cn_cont_lane.v ../../qtm_gates.v 2>&1
if ($LASTEXITCODE -eq 0) { vvp ../sim/cn_tb.vvp 2>&1 } else { Write-Host "iverilog compile FAILED" -ForegroundColor Red; $fail = 1 }
Pop-Location

Write-Host ""
if ($fail -eq 0) { Write-Host "==== nn_continuum: ALL VERIFICATIONS PASSED ====" -ForegroundColor Green }
else { Write-Host "==== nn_continuum: SOME CHECKS FAILED ====" -ForegroundColor Red }
exit $fail