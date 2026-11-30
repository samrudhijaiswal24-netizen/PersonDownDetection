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
    f"--user-data-dir={debug_dir}",
    "about:blank"
]

print("Launching:", args)
proc = subprocess.Popen(args)

connected = False
for i in range(10):
    time.sleep(1)
    try:
        with urllib.request.urlopen("http://127.0.0.1:9222/json/version", timeout=1) as resp:
            data = json.loads(resp.read().decode())
            print("CDP CONNECTED!")
            print(json.dumps(data, indent=2))
            
            # Setup DevToolsActivePort for subagent
            ws_url = data['webSocketDebuggerUrl']
            ws_path = ws_url.split('127.0.0.1:9222')[-1]
            content = f"9222\n{ws_path}\n"
            target = Path(os.environ['LOCALAPPDATA']) / 'Google' / 'Chrome' / 'User Data' / 'DevToolsActivePort'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content)
            print("Wrote DevToolsActivePort to:", target)
            connected = True
            break
    except Exception as e:
        print(f"Waiting ({i+1}/10)... {e}")

if not connected:
    print("Failed to connect to CDP")
    proc.terminate()
else:
    print("Holding process open for 15 seconds...")
    time.sleep(15)
    proc.terminate()
