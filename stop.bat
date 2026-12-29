@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion
set FOUND=0
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /r ":7733 .*LISTENING"') do (
  taskkill /PID %%a /F >nul 2>&1
  set FOUND=1
)
if !FOUND!==1 (echo 服务已停止。) else (echo 没有运行中的服务。)
pause
