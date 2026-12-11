@echo off
REM 启动正确性验证(复现PPT西瓜数据集手算例题)
cd /d %~dp0
D:\anaconda3\python.exe validate_watermelon.py
pause
