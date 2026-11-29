@echo off
setlocal
pushd "%~dp0.." || exit /b 1

call npx.cmd --yes maactl@0.5.0 run node ScreenshotTest ^
    --interface "assets/interface.json" ^
    --controller MuMu ^
    --adb-address 127.0.0.1:16384 ^
    --no-config ^
    --timeout 20s ^
    --log-dir "debug/screenshot-test-manual" %*
set "result=%errorlevel%"

popd
pause
exit /b %result%
