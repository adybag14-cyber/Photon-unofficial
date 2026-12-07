@echo off
setlocal
set PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1
set BDIR=C:\Users\adyba\llama-b13030
set OUT=C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\native\bin
if not exist "%OUT%" mkdir "%OUT%"
cl /nologo /O2 /EHsc /std:c++17 /LD /I"%BDIR%\include" ^
   "C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\native\photon_v5_bridge.cpp" ^
   "%BDIR%\import_libs\llama.lib" "%BDIR%\import_libs\ggml.lib" "%BDIR%\import_libs\ggml-base.lib" ^
   /Fe:"%OUT%\photon_v5_bridge.dll" /Fo:"%OUT%\photon_v5_bridge.obj"
if errorlevel 1 exit /b 1
echo BUILD_V5_BRIDGE_OK
