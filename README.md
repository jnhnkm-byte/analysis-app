#!/usr/bin/env python3
"""
JH 경영분석 도구 - Desktop Launcher
더블클릭으로 실행하면 자동으로 브라우저에서 앱이 열립니다.
"""

import subprocess
import sys
import os
import time
import webbrowser
import threading
import socket

def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]

def open_browser(port):
    time.sleep(3)
    webbrowser.open(f"http://localhost:{port}")

def main():
    app_dir = os.path.dirname(os.path.abspath(__file__))
    app_py = os.path.join(app_dir, "app.py")
    
    port = find_free_port()
    
    print("=" * 50)
    print("  📊 JH 경영분석 도구")
    print("  금오공과대학교 경영학과")
    print("=" * 50)
    print(f"\n  서버 시작 중... (포트: {port})")
    print(f"  브라우저에서 자동으로 열립니다.")
    print(f"  종료하려면 이 창을 닫거나 Ctrl+C를 누르세요.\n")
    
    # Open browser after delay
    t = threading.Thread(target=open_browser, args=(port,), daemon=True)
    t.start()
    
    # Run streamlit
    subprocess.run([
        sys.executable, "-m", "streamlit", "run", app_py,
        "--server.port", str(port),
        "--server.headless", "true",
        "--browser.gatherUsageStats", "false",
        "--theme.primaryColor", "#1E3A8A",
    ])

if __name__ == "__main__":
    main()
