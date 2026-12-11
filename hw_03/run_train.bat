@echo off
REM 启动训练: run_train.bat [可选参数透传给 main.py]
REM 示例: run_train.bat --data full --criterion gini
cd /d %~dp0
D:\anaconda3\python.exe main.py %*
pause
