@echo off
chcp 65001 >nul
setlocal
rem 以脚本所在目录作为项目根目录，避免硬编码绝对路径
set ROOT=%~dp0
set PY=%ROOT%.venv\Scripts\python.exe
set HF_HOME=%ROOT%models\hf
set HF_ENDPOINT=https://hf-mirror.com
set HF_HUB_DISABLE_SYMLINKS_WARNING=1

if not exist "%PY%" (
  echo [错误] 未找到虚拟环境 %PY%
  echo 请先按 README 的「安装」一节创建 .venv 并安装依赖。
  pause
  exit /b 1
)

netstat -ano | findstr /r ":7733 .*LISTENING" >nul 2>&1
if %errorlevel%==0 (
  echo 服务已在运行，直接打开界面。
  start "" http://127.0.0.1:7733
  exit /b 0
)

echo ============================================
echo   CharCompare 启动中，浏览器稍后自动打开
echo   地址: http://127.0.0.1:7733
echo   关闭本窗口即可停止服务
echo ============================================
start "" http://127.0.0.1:7733
"%PY%" -m uvicorn app:app --app-dir "%ROOT%backend" --host 127.0.0.1 --port 7733

echo.
echo 服务已停止。
pause
