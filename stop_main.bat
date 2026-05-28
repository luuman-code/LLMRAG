@echo off
echo 正在关闭 LLMRAG 主程序 (main.py)...
wmic process where "name='python.exe' and commandline like '%%main.py%%'" call terminate
echo 关闭完成
pause
