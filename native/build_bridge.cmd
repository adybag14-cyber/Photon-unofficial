@echo off
setlocal
set PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

set INC1=C:\Users\adyba\inkling-kernel-agent\v2-campaign\llama-v2-source\include
set INC2=C:\Users\adyba\inkling-kernel-agent\v2-campaign\llama-v2-source\ggml\include
set LIB_LLAMA=C:\Users\adyba\inkling-kernel-agent\v2-campaign\build-v2\src\llama.lib
set LIB_GGML=C:\Users\adyba\inkling-kernel-agent\v2-campaign\build-v2\ggml\src\ggml.lib
set OUT_DIR=C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\native\bin

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

cl /nologo /O2 /EHsc /std:c++17 /LD /I"%INC1%" /I"%INC2%" ^
   "C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\native\photon_bridge.cpp" ^
   "%LIB_LLAMA%" "%LIB_GGML%" ^
   /Fe:"%OUT_DIR%\photon_bridge.dll" ^
   /Fo:"%OUT_DIR%\photon_bridge.obj"
if errorlevel 1 exit /b 1
echo BUILD_SUCCESS
