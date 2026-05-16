@echo off
cd /d "D:\claude.ai\invest\etf_model"
set PYTHONIOENCODING=utf-8
venv\Scripts\python.exe recommender.py --mode pykrx --top 20 --notify email --email-cfg email_cfg.json
