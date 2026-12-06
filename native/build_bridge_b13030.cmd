@echo off
setlocal
set PATH=C:\Windows\System32;C:\Windows;C:\Windows\System32\Wbem
call "C:\Program Files\Microsoft Visual Studio\18\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
if errorlevel 1 exit /b 1

set BDIR=C:\Users\adyba\llama-b13030
set INC=%BDIR%\include
set OUT_DIR=C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\native\bin
set GEN_DIR=%BDIR%\import_libs

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"
if not exist "%GEN_DIR%" mkdir "%GEN_DIR%"

REM Generate .def and .lib from llama.dll and ggml.dll using dumpbin + python + lib.exe
dumpbin /exports "%BDIR%\llama.dll" > "%GEN_DIR%\llama_exp.txt"
dumpbin /exports "%BDIR%\ggml.dll" > "%GEN_DIR%\ggml_exp.txt"

C:\Users\adyba\unsloth_studio\Scripts\python.exe -c "import re, pathlib; g=pathlib.Path(r'%GEN_DIR%'); [g.joinpath(f'{n}.def').write_text('LIBRARY ' + n + '.dll\nEXPORTS\n' + '\n'.join(re.findall(r'^\s+\d+\s+[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+([A-Za-z_][A-Za-z0-9_@?$]*)\s*$', g.joinpath(f'{n}_exp.txt').read_text(), re.M)) + '\n') for n in ('llama', 'ggml')]"
if errorlevel 1 exit /b 1

lib /nologo /def:"%GEN_DIR%\llama.def" /out:"%GEN_DIR%\llama.lib" /machine:x64
if errorlevel 1 exit /b 1
lib /nologo /def:"%GEN_DIR%\ggml.def" /out:"%GEN_DIR%\ggml.lib" /machine:x64
if errorlevel 1 exit /b 1

cl /nologo /O2 /EHsc /std:c++17 /LD /I"%INC%" ^
   "C:\Users\adyba\.gemini\antigravity\scratch\unofficial-photon\native\photon_bridge.cpp" ^
   "%GEN_DIR%\llama.lib" "%GEN_DIR%\ggml.lib" ^
   /Fe:"%OUT_DIR%\photon_bridge_b13030.dll" ^
   /Fo:"%OUT_DIR%\photon_bridge_b13030.obj"
if errorlevel 1 exit /b 1
echo BUILD_B13030_SUCCESS
