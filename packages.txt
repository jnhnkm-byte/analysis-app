#!/bin/bash
# JH Business Analysis Tool - Mac/Linux Launcher

echo "=================================================="
echo "  📊 JH 경영분석 도구"
echo "  금오공과대학교 경영학과"
echo "=================================================="
echo ""

# Find Python
PYTHON_CMD=""
for cmd in python3.13 python3.12 python3.11 python3 python; do
    if command -v "$cmd" &>/dev/null; then
        PYTHON_CMD="$cmd"
        break
    fi
done

if [ -z "$PYTHON_CMD" ]; then
    echo "[ERROR] Python을 찾을 수 없습니다. Python 3.9 이상을 설치해 주세요."
    exit 1
fi

echo "[INFO] Python: $PYTHON_CMD ($($PYTHON_CMD --version 2>&1))"

# Install dependencies
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "[INFO] 패키지 설치 중..."
$PYTHON_CMD -m pip install --upgrade pip -q 2>/dev/null
$PYTHON_CMD -m pip install -r "$SCRIPT_DIR/requirements.txt" -q 2>/dev/null
echo "[OK] 설치 완료"
echo ""

# Launch
echo "[INFO] 앱을 시작합니다. 브라우저가 자동으로 열립니다."
echo "[INFO] 종료하려면 Ctrl+C를 누르세요."
echo ""
$PYTHON_CMD "$SCRIPT_DIR/launch_app.py"
