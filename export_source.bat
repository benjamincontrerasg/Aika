@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
pushd "%ROOT%" || exit /b 1

git rev-parse --is-inside-work-tree >nul 2>&1 || goto :git_error
set "UNSAFE="
for /f "delims=" %%F in ('git ls-files') do call :check_tracked "%%F"
if defined UNSAFE goto :unsafe

git archive --format=zip --output="%ROOT%Aika_source.zip" HEAD
if errorlevel 1 goto :archive_error

echo Listo. Aika_source.zip contiene solo archivos seguros rastreados en Git.
echo No incluye .env, bases de datos, logs, WAV temporales, builds ni dist.
popd
pause
exit /b 0

:check_tracked
set "TRACKED=%~1"
if /i "%TRACKED%"==".env" set "UNSAFE=1"
if /i "%TRACKED:~0,5%"==".env." if /i not "%TRACKED%"==".env.example" set "UNSAFE=1"
if /i "%TRACKED:~-3%"==".db" set "UNSAFE=1"
if /i "%TRACKED:~-5%"==".spec" set "UNSAFE=1"
if /i "%TRACKED:~-4%"==".log" set "UNSAFE=1"
if /i "%TRACKED:~-4%"==".wav" set "UNSAFE=1"
if /i "%TRACKED:~-4%"==".zip" set "UNSAFE=1"
if /i "%TRACKED:~0,6%"=="build/" set "UNSAFE=1"
if /i "%TRACKED:~0,5%"=="dist/" set "UNSAFE=1"
if /i "%TRACKED:~0,5%"=="venv/" set "UNSAFE=1"
exit /b 0

:unsafe
echo ERROR: Git rastrea archivos sensibles o artefactos. No se creo el ZIP.
popd
pause
exit /b 1

:git_error
echo ERROR: esta carpeta no contiene un repositorio Git valido.
popd
pause
exit /b 1

:archive_error
echo ERROR: Git no pudo crear Aika_source.zip.
popd
pause
exit /b 1
