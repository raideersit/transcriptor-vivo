@echo off
REM Genera dist\TranscriptorVivo\TranscriptorVivo.exe (icono de bandeja para activar/desactivar)
cd /d "%~dp0"
if not exist .venv ( python -m venv .venv )
.venv\Scripts\python -m pip install -q -r requirements.txt pyinstaller
.venv\Scripts\pyinstaller --noconfirm --clean --onedir --windowed --name TranscriptorVivo ^
  --collect-all faster_whisper --collect-all ctranslate2 --collect-all onnxruntime ^
  --collect-all av --collect-all tokenizers --collect-all pyaudiowpatch ^
  transcriptor_tray.py
echo.
echo Listo: dist\TranscriptorVivo\TranscriptorVivo.exe