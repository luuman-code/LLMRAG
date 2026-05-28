@echo off
set HTTP_PROXY=
set HTTPS_PROXY=
set http_proxy=
set https_proxy=
set NO_PROXY=localhost,127.0.0.1
cd /d C:\Users\LWB\Desktop\LLMRAG
python tests\test_hybrid_fine_ranker.py
pause
