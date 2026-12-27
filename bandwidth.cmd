@echo off
setlocal
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
set "PATH=%CD%\tools\cuda\bin;%PATH%"
tools\cuda\bin\nvcc.exe -arch=sm_75 -std=c++17 bandwidth.cu -o tools/bandwidth.exe || exit /b 1
tools\bandwidth.exe
