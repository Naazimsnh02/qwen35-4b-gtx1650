@echo off
"%~dp0tools\llama-cli.exe" -m "%~dp0models\Qwen3.5-4B-Q4_K_M.gguf" -ngl 99 -fa on -ub 256 -c 4096 --reasoning off
