@echo off
setlocal
set "QWEN75=5"
"%~dp0tools\sm75\llama-cli.exe" -m "%~dp0models\Qwen3.5-4B-balanced.gguf" -ngl 99 -fa on -ub 64 -c 4096 --reasoning off --temp 0 --seed 42 --spec-type draft-mtp --spec-draft-n-max 1
