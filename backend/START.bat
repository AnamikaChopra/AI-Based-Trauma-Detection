@echo off
echo ========================================
echo  TraumaSense AI - Starting Server
echo ========================================
echo.
pip install -r requirements.txt
echo.
echo Starting backend...
python app.py
pause
