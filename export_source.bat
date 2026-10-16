@echo off
echo Empaquetando codigo fuente...
git archive -o Aika_source.zip HEAD
echo.
echo Listo. Se ha creado Aika_source.zip con el codigo limpio (sin venv, build, dist, ni audios temporales).
pause
