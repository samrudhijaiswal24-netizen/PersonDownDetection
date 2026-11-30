import asyncio
import json
import base64
import os
import urllib.request
from pathlib import Path
import websockets

SCREENSHOT_DIR = Path("docs/final_submission")
SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = Path("data/processed/phase7/phase7_ui_verification.json")
REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

class CDPClient:
    def __init__(self, ws_url):
        self.ws_url = ws_url
        self.ws = None
        self.msg_id = 0

    async def connect(self):
        self.ws = await websockets.connect(self.ws_url, max_size=50_000_000)

    async def send(self, method, params=None):
        self.msg_id += 1
        msg = {"id": self.msg_id, "method": method, "params": params or {}}
        await self.ws.send(json.dumps(msg))
        while True:
            resp_raw = await self.ws.recv()
            resp = json.loads(resp_raw)
            if resp.get("id") == self.msg_id:
                if "error" in resp:
                    raise RuntimeError(f"CDP Error in {method}: {resp['error']}")
                return resp.get("result", {})

    async def evaluate(self, expr):
        res = await self.send("Runtime.evaluate", {
            "expression": expr,
            "returnByValue": True,
            "awaitPromise": True
        })
        val = res.get("result", {}).get("value")
        return val

    async def capture_screenshot(self, filepath):
        res = await self.send("Page.captureScreenshot", {"format": "png"})
        data = base64.b64decode(res["data"])
        with open(filepath, "wb") as f:
            f.write(data)
        print(f"Captured screenshot: {filepath} ({len(data)} bytes)")

    async def close(self):
        if self.ws:
            await self.ws.close()

async def run_ui_verification():
    # 1. Connect to Chrome CDP
    with urllib.request.urlopen("http://127.0.0.1:9222/json/list") as r:
        targets = json.loads(r.read().decode())
    
    ws_url = None
    for t in targets:
        if t.get("type") == "page":
            ws_url = t.get("webSocketDebuggerUrl")
            break
            
    if not ws_url:
        with urllib.request.urlopen("http://127.0.0.1:9222/json/new?http://127.0.0.1:8000") as r:
            t = json.loads(r.read().decode())
            ws_url = t.get("webSocketDebuggerUrl")

    print(f"Connecting to CDP target: {ws_url}")
    cdp = CDPClient(ws_url)
    await cdp.connect()

    # Enable domains and set viewport
    await cdp.send("Page.enable")
    await cdp.send("Runtime.enable")
    await cdp.send("Emulation.setDeviceMetricsOverride", {
        "width": 1600,
        "height": 1050,
        "deviceScaleFactor": 1,
        "mobile": False
    })

    results = {
        "dashboard_url": "http://127.0.0.1:8000/#monitoring",
        "tests": []
    }

    # Navigate to app and hard reload
    print("Navigating to http://127.0.0.1:8000/#monitoring and reloading without cache...")
    await cdp.send("Page.navigate", {"url": "http://127.0.0.1:8000/#monitoring"})
    await asyncio.sleep(1.0)
    await cdp.send("Page.reload", {"ignoreCache": True})
    await asyncio.sleep(2.5)

    # Test Audio Toggle Controls
    print("\n--- Testing Audio Alarm Toggle ---")
    sound_initial = await cdp.evaluate("""(() => {
        const btn = document.getElementById('btnToggleSound');
        return { text: btn ? btn.innerText.trim() : null, className: btn ? btn.className : null };
    })()""")
    print("Initial sound button state:", sound_initial)

    # Click to toggle sound (Unmute)
    await cdp.evaluate("""document.getElementById('btnToggleSound').click()""")
    await asyncio.sleep(0.5)
    sound_toggled1 = await cdp.evaluate("""(() => {
        const btn = document.getElementById('btnToggleSound');
        return { 
            text: btn ? btn.innerText.trim() : null, 
            className: btn ? btn.className : null, 
            isMuted: window.alarmCtrl ? window.alarmCtrl.isMuted : null 
        };
    })()""")
    print("After unmuting:", sound_toggled1)

    # Click again to toggle sound (Mute)
    await cdp.evaluate("""document.getElementById('btnToggleSound').click()""")
    await asyncio.sleep(0.5)
    sound_toggled2 = await cdp.evaluate("""(() => {
        const btn = document.getElementById('btnToggleSound');
        return { 
            text: btn ? btn.innerText.trim() : null, 
            className: btn ? btn.className : null, 
            isMuted: window.alarmCtrl ? window.alarmCtrl.isMuted : null 
        };
    })()""")
    print("After re-muting:", sound_toggled2)

    # Unmute again so sound is enabled during alarm tests
    await cdp.evaluate("""document.getElementById('btnToggleSound').click()""")
    await asyncio.sleep(0.3)

    await cdp.capture_screenshot(SCREENSHOT_DIR / "phase7_sound_toggle_verification.png")
    results["audio_toggle_test"] = {
        "initial": sound_initial,
        "after_unmute": sound_toggled1,
        "after_remute": sound_toggled2
    }

    # Test Videos:
    test_cases = [
        {
            "id": "chute09",
            "name": "mcfd_chute09_cam1.avi",
            "val": "data/samples/mcfd/mcfd_chute09_cam1.avi",
            "expected_camera": "cam1_chute09",
            "seek_time": 24.0,
            "expected_alert": True,
            "screenshot": "phase7_chute09_cam1_alert.png"
        },
        {
            "id": "chute14",
            "name": "mcfd_chute14_cam1.avi",
            "val": "data/samples/mcfd/mcfd_chute14_cam1.avi",
            "expected_camera": "cam1",
            "seek_time": 38.0,
            "expected_alert": True,
            "screenshot": "phase7_chute14_cam1_alert.png"
        },
        {
            "id": "floor_fall",
            "name": "floor_fall.mp4",
            "val": "data/samples/floor_fall.mp4",
            "expected_camera": "cam1",
            "seek_time": 4.0,
            "expected_alert": True,
            "screenshot": "phase7_floor_fall_alert.png"
        },
        {
            "id": "normal_ward",
            "name": "normal_ward.mp4",
            "val": "data/samples/normal_ward.mp4",
            "expected_camera": "cam1",
            "seek_time": 5.0,
            "expected_alert": False,
            "screenshot": "phase7_normal_ward_safe.png"
        }
    ]

    for tc in test_cases:
        print(f"\n==========================================")
        print(f"Testing Video: {tc['name']}")
        print(f"==========================================")
        
        # Select video in dropdown
        setup_script = f"""(() => {{
            const sel = document.getElementById('sampleSelect');
            if (!sel) return {{ error: 'sampleSelect not found' }};
            sel.value = '{tc['val']}';
            sel.dispatchEvent(new Event('change'));
            return {{ value: sel.value, optionsCount: sel.options.length }};
        }})()"""
        sel_res = await cdp.evaluate(setup_script)
        print("Selection result:", sel_res)
        await asyncio.sleep(2.0) # Wait for onVideoSelected async fetch & DOM update

        # Verify camera profile auto-selection and loaded events
        meta = await cdp.evaluate("""(() => {
            const camSel = document.getElementById('cameraSelect');
            const eventsBody = document.getElementById('eventsTableBody');
            const rows = eventsBody ? eventsBody.querySelectorAll('tr').length : 0;
            return {
                selected_camera: camSel ? camSel.value : null,
                events_loaded: window.activeJobEvents ? window.activeJobEvents.length : 0,
                events_table_rows: rows,
                events_data: window.activeJobEvents || []
            };
        })()""")
        print(f"Metadata for {tc['name']}: camera={meta['selected_camera']}, events_loaded={meta['events_loaded']}")

        # Synchronize to target evaluation timestamp
        seek_script = f"""(() => {{
            const v = document.getElementById('videoPlayer');
            if (typeof window.seekVideoPlayer === 'function') {{
                window.seekVideoPlayer({tc['seek_time']});
            }} else if (typeof window.syncDashboardToVideoTime === 'function') {{
                if (v) v.currentTime = {tc['seek_time']};
                window.syncDashboardToVideoTime({tc['seek_time']});
            }}
            return {{ currentTime: v ? v.currentTime : null, src: v ? v.src : null }};
        }})()"""
        seek_res = await cdp.evaluate(seek_script)
        print(f"Seek result at t={tc['seek_time']}s:", seek_res)
        await asyncio.sleep(0.5)

        # Inspect Dashboard telemetry
        hud = await cdp.evaluate("""(() => {
            const banner = document.getElementById('statusBanner');
            const icon = document.getElementById('statusIcon');
            const headline = document.getElementById('statusHeadline');
            const subtext = document.getElementById('statusSubtext');
            const telemState = document.getElementById('telemState');
            const telemPosture = document.getElementById('telemPosture');
            const telemZone = document.getElementById('telemZone');
            const telemTimer = document.getElementById('telemTimer');
            const soundBtn = document.getElementById('btnToggleSound');
            const alarmActive = window.alarmCtrl ? window.alarmCtrl.pulseInterval !== null : false;

            return {
                banner_class: banner ? banner.className : '',
                banner_icon: icon ? icon.innerText.trim() : '',
                banner_headline: headline ? headline.innerText.trim() : '',
                banner_subtext: subtext ? subtext.innerText.trim() : '',
                telem_state: telemState ? telemState.innerText.trim() : '',
                telem_posture: telemPosture ? telemPosture.innerText.trim() : '',
                telem_zone: telemZone ? telemZone.innerText.trim() : '',
                telem_timer: telemTimer ? telemTimer.innerText.trim() : '',
                alarm_audio_active: alarmActive,
                sound_btn_text: soundBtn ? soundBtn.innerText.trim() : ''
            };
        })()""")
        print(f"Telemetry HUD at t={tc['seek_time']}s:\n", json.dumps(hud, indent=2))

        # Capture screenshot
        screenshot_path = SCREENSHOT_DIR / tc["screenshot"]
        await cdp.capture_screenshot(screenshot_path)

        camera_match = (meta["selected_camera"] == tc["expected_camera"])
        if tc["expected_alert"]:
            alert_correct = ("PERSON DOWN ALERT" in hud["banner_headline"]) and (hud["telem_posture"] == "LYING") and (hud["telem_state"] == "PERSON_DOWN_CANDIDATE") and (hud["alarm_audio_active"] == True)
        else:
            alert_correct = ("NORMAL" in hud["banner_headline"]) and (hud["telem_state"] == "NORMAL") and (hud["alarm_audio_active"] == False)

        test_result = {
            "test_case": tc,
            "meta": meta,
            "hud": hud,
            "camera_match": camera_match,
            "alert_status_correct": alert_correct,
            "screenshot": str(screenshot_path)
        }
        results["tests"].append(test_result)
        print(f"Result for {tc['name']}: Camera Match={camera_match}, Alert Correct={alert_correct}")

    await cdp.close()

    # Save results
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n==========================================")
    print(f"UI Verification completed. Report written to: {REPORT_PATH}")
    print(f"==========================================")

if __name__ == "__main__":
    asyncio.run(run_ui_verification())
