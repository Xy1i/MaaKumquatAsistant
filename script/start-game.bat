@echo off
setlocal
pushd "%~dp0.." || exit /b 1

call npx.cmd --yes maactl@0.5.0 run node ClickStartGame ^
    --interface "assets/interface.json" ^
    --controller MuMu ^
    --adb-address 127.0.0.1:16384 ^
    --no-config ^
    --timeout 2m ^
    --log-dir "debug/start-game-manual" %*
set "result=%errorlevel%"

popd
pause
exit /b %result%
