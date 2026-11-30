import subprocess
import time
import os
import urllib.request
import json
from pathlib import Path

chrome_path = r"C:\Program Files\Google\Chrome\Application\chrome.exe"
debug_dir = Path(os.environ["TEMP"]) / "chrome_subproc"
debug_dir.mkdir(parents=True, exist_ok=True)

args = [
    chrome_path,
    "--headless=new",
    "--remote-debugging-port=9222",
    "--disable-gpu",
    "--no-first-run",
    "--no-default-browser-check",
    f"--user-data-dir={debug_dir}",
    "about:blank"
]

print("Launching Chrome headless CDP daemon on port 9222...")
proc = subprocess.Popen(args)

for i in range(15):
    time.sleep(1)
    try:
        with urllib.request.urlopen("http://127.0.0.1:9222/json/version", timeout=1) as resp:
            data = json.loads(resp.read().decode())
            ws_url = data['webSocketDebuggerUrl']
            ws_path = ws_url.split('127.0.0.1:9222')[-1]
            content = f"9222\n{ws_path}\n"
            target = Path(os.environ['LOCALAPPDATA']) / 'Google' / 'Chrome' / 'User Data' / 'DevToolsActivePort'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            print("DevToolsActivePort ready and validated!")
            break
    except Exception as e:
        pass

# Keep running until killed
try:
    while proc.poll() is None:
        time.sleep(2)
except KeyboardInterrupt:
    proc.terminate()
