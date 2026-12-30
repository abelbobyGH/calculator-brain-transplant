# 4-digit calculator: warm-start training (grown from the 3-digit signed model),
# then an exhaustive check of every 4-digit problem. Shows a live progress bar
# with time remaining. Logs: runs/d4_warm.log, results/d4_warm_summary.json
Set-Location -LiteralPath $PSScriptRoot
python -u train_big.py --digits 4 --init ../checkpoints/calculator_signed.pth --epochs 40 --lr 1e-3 --out runs/d4_warm.pth
if ($LASTEXITCODE -eq 0) {
    python -u eval_big.py --ckpt runs/d4_warm.pth
}
Write-Host "`nD4_RUN_FINISHED"
