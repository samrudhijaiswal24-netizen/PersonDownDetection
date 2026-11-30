#!/usr/bin/env python3
"""
Phase 5.3: End-to-End Application Demonstration & Verification Script.

Executes a complete suite of validation checks against the live running FastAPI server:
1. Health and UI Page routes check
2. Video Upload & Processing: floor_fall.mp4 (Fall in floor_zone)
3. Video Upload & Processing: normal_ward.mp4 (Negative control: 0 alerts)
4. Benchmark Processing: mcfd_chute14_cam1.avi (MCFD True Positive Fall)
5. Video Streaming & Playback verification (annotated MP4s)
6. Event timeline & CSV export verification
7. JSON Report download verification (complete_mcfd_evaluation_report.json & job report)
8. Two concurrent video processing jobs (State Isolation verification)
9. Error handling verification (unsupported format, empty file, path traversal, 404s)
"""

import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict
import requests

BASE_URL = "http://127.0.0.1:8000"
PROJECT_ROOT = Path(__file__).resolve().parent.parent

def log_section(title: str):
    print("\n" + "=" * 78)
    print(f" {title.upper()}")
    print("=" * 78)

def check_status(response: requests.Response, expected: int = 200, desc: str = ""):
    if response.status_code != expected:
        print(f"[-] FAILED: {desc} (Expected HTTP {expected}, got {response.status_code})")
        print(f"    Body: {response.text[:200]}")
        raise AssertionError(f"{desc} failed: {response.status_code}")
    print(f"[+] PASSED: {desc} -> HTTP {response.status_code}")

def poll_job_until_complete(job_id: str, timeout_sec: int = 180, interval: float = 0.8) -> Dict[str, Any]:
    print(f"[*] Polling job {job_id} until completion (timeout: {timeout_sec}s)...")
    start = time.time()
    last_pct = -1.0
    while time.time() - start < timeout_sec:
        r = requests.get(f"{BASE_URL}/api/jobs/{job_id}")
        assert r.status_code == 200, f"Failed to get job status: {r.status_code}"
        data = r.json()
        status = data.get("status")
        pct = data.get("progress_percent", 0.0)
        fps = data.get("processing_fps", 0.0)
        curr_f = data.get("current_frame", 0)
        tot_f = data.get("total_frames", 0)
        posture = data.get("current_posture", "N/A")
        events_cnt = data.get("events_detected_count", 0)

        if abs(pct - last_pct) >= 15.0 or status in ("COMPLETED", "FAILED", "CANCELLED"):
            print(f"    [{status}] Progress: {pct:5.1f}% ({curr_f}/{tot_f} frames, {fps:.1f} FPS) | Posture: {posture} | Events: {events_cnt}")
            last_pct = pct

        if status == "COMPLETED":
            duration = time.time() - start
            print(f"[+] Job {job_id} COMPLETED in {duration:.2f}s!")
            return data
        elif status in ("FAILED", "CANCELLED"):
            raise RuntimeError(f"Job {job_id} ended with status: {status}. Error: {data.get('error_message')}")

        time.sleep(interval)

    raise TimeoutError(f"Job {job_id} timed out after {timeout_sec}s")


def main():
    print(f"Connecting to Person Down Detection server at: {BASE_URL}")

    # =========================================================================
    # Step 1: Health & Diagnostics
    # =========================================================================
    log_section("Step 1: System Health & Multi-Page Web UI Routes")
    r = requests.get(f"{BASE_URL}/api/status")
    check_status(r, 200, "API /api/status")
    status_data = r.json()
    print(f"    Status: {status_data['status']}")
    print(f"    Model: {status_data['model_name']}")
    print(f"    Hardware: {status_data['hardware_device']}")
    print(f"    Configured Cameras: {status_data['configured_cameras']}")

    r_diag = requests.get(f"{BASE_URL}/api/system/diagnostics")
    check_status(r_diag, 200, "API /api/system/diagnostics")
    diag_data = r_diag.json()
    print(f"    PyTorch CUDA Available: {diag_data.get('cuda_available')}")
    print(f"    CUDA Device Name: {diag_data.get('cuda_device_name')}")
    print(f"    PyTorch Version: {diag_data.get('torch_version')}")

    # Verify Multi-Page HTML routes
    pages = ["/", "/monitoring", "/dataset", "/alerts", "/evaluation", "/zones", "/diagnostics"]
    for p in pages:
        res = requests.get(f"{BASE_URL}{p}")
        check_status(res, 200, f"HTML Page '{p}'")
        assert "Person Down Detection" in res.text, f"Missing title in page {p}"

    # =========================================================================
    # Step 2: Upload and Process floor_fall.mp4 (Fall in floor_zone)
    # =========================================================================
    log_section("Step 2: Video Upload & Processing — floor_fall.mp4 (Fall Event)")
    floor_fall_path = PROJECT_ROOT / "data" / "samples" / "floor_fall.mp4"
    assert floor_fall_path.exists(), f"Missing {floor_fall_path}"

    with open(floor_fall_path, "rb") as f:
        files = {"video_file": ("floor_fall.mp4", f, "video/mp4")}
        data = {"camera_id": "cam1"}
        r_upload = requests.post(f"{BASE_URL}/api/upload", files=files, data=data)
    check_status(r_upload, 200, "Upload floor_fall.mp4")
    upload_res = r_upload.json()
    job_floor = upload_res["job_id"]
    print(f"    Assigned Job ID: {job_floor}")

    job_floor_res = poll_job_until_complete(job_floor)
    events_floor = job_floor_res.get("detected_events", [])
    print(f"    Detected Events Count: {len(events_floor)}")
    assert len(events_floor) >= 1, "Expected at least 1 fall event in floor_fall.mp4!"
    ev = events_floor[0]
    print(f"    Event 1 Details: Trigger Frame={ev.get('trigger_frame')}, Posture={ev.get('peak_posture')}, Zone={ev.get('zone_name')}, Duration={ev.get('duration_seconds')}s")
    assert ev.get("peak_posture") == "LYING", f"Expected LYING posture, got {ev.get('peak_posture')}"
    assert ev.get("zone_name") == "floor_zone", f"Expected floor_zone, got {ev.get('zone_name')}"

    # Verify annotated video playback
    vid_floor = job_floor_res.get("video_filename") or job_floor_res.get("result", {}).get("output_video", {}).get("filename")
    assert vid_floor, "Missing output video filename"
    r_stream = requests.get(f"{BASE_URL}/api/videos/{vid_floor}", stream=True)
    check_status(r_stream, 200, f"Stream annotated video /api/videos/{vid_floor}")
    content_len = len(r_stream.content)
    print(f"    Annotated Video Size: {content_len / (1024*1024):.2f} MB")
    assert content_len > 10000, "Annotated video payload is suspiciously small!"

    # Verify Job Report Download
    r_job_rep = requests.get(f"{BASE_URL}/api/jobs/{job_floor}/report")
    check_status(r_job_rep, 200, f"Download Job Report /api/jobs/{job_floor}/report")
    assert "temporal_summary" in r_job_rep.json()

    # =========================================================================
    # Step 3: Upload and Process normal_ward.mp4 (Negative Control: 0 Falls)
    # =========================================================================
    log_section("Step 3: Video Upload & Processing — normal_ward.mp4 (Negative Control)")
    ward_path = PROJECT_ROOT / "data" / "samples" / "normal_ward.mp4"
    assert ward_path.exists(), f"Missing {ward_path}"

    with open(ward_path, "rb") as f:
        files = {"video_file": ("normal_ward.mp4", f, "video/mp4")}
        data = {"camera_id": "cam1"}
        r_ward_up = requests.post(f"{BASE_URL}/api/upload", files=files, data=data)
    check_status(r_ward_up, 200, "Upload normal_ward.mp4")
    job_ward = r_ward_up.json()["job_id"]
    print(f"    Assigned Job ID: {job_ward}")

    job_ward_res = poll_job_until_complete(job_ward)
    events_ward = job_ward_res.get("detected_events", [])
    print(f"    Detected Events Count: {len(events_ward)}")
    assert len(events_ward) == 0, f"False alarm detected in normal_ward.mp4! Events: {events_ward}"
    print("[+] Verified ZERO false alarms on negative control normal_ward.mp4!")

    # Verify annotated video
    vid_ward = job_ward_res.get("video_filename") or job_ward_res.get("result", {}).get("output_video", {}).get("filename")
    r_ward_stream = requests.get(f"{BASE_URL}/api/videos/{vid_ward}", stream=True)
    check_status(r_ward_stream, 200, f"Stream annotated video /api/videos/{vid_ward}")
    print(f"    Annotated Ward Video Size: {len(r_ward_stream.content) / (1024*1024):.2f} MB")

    # =========================================================================
    # Step 4: Process MCFD Benchmark Fall Video — mcfd_chute14_cam1.avi
    # =========================================================================
    log_section("Step 4: MCFD Benchmark Fall Processing — mcfd_chute14_cam1.avi")
    # Queue via /api/process with sample path
    req_body = {
        "sample_path": "samples/mcfd/mcfd_chute14_cam1.avi",
        "camera_id": "cam1",
        "max_frames": None,
    }
    r_mcfd = requests.post(f"{BASE_URL}/api/process", json=req_body)
    check_status(r_mcfd, 200, "Queue mcfd_chute14_cam1.avi via /api/process")
    job_mcfd = r_mcfd.json()["job_id"]
    print(f"    Assigned Job ID: {job_mcfd}")

    job_mcfd_res = poll_job_until_complete(job_mcfd, timeout_sec=240)
    events_mcfd = job_mcfd_res.get("detected_events", [])
    print(f"    Detected Events Count: {len(events_mcfd)}")
    assert len(events_mcfd) == 1, f"Expected exactly 1 fall event in chute14_cam1, got {len(events_mcfd)}"
    ev_mcfd = events_mcfd[0]
    trig_f = ev_mcfd.get("trigger_frame")
    print(f"    Fall Event Trigger Frame: {trig_f} (Ground Truth: 1089, Detection Delay: {(trig_f - 1089)/30.0:.2f}s)")
    print(f"    Posture: {ev_mcfd.get('peak_posture')}, Zone: {ev_mcfd.get('zone_name')}")
    assert abs(trig_f - 1116) <= 5, f"Unexpected trigger frame {trig_f} (expected ~1116)"
    assert ev_mcfd.get("peak_posture") == "LYING"

    # =========================================================================
    # Step 5: Event Timeline & CSV Export
    # =========================================================================
    log_section("Step 5: Event Timeline & CSV Export Verification")
    r_events = requests.get(f"{BASE_URL}/api/events")
    check_status(r_events, 200, "Get Event Timeline /api/events")
    events_data = r_events.json()
    total_evs = events_data["total_events"]
    print(f"    Total Candidate Events in Timeline: {total_evs}")
    assert total_evs >= 3, f"Expected at least 3 events in timeline, got {total_evs}"

    # Filter by posture
    r_lying = requests.get(f"{BASE_URL}/api/events?posture=LYING")
    check_status(r_lying, 200, "Filter Events by Posture=LYING")
    print(f"    Lying Events Count: {r_lying.json()['filtered_events']}")

    # Export CSV
    r_csv = requests.get(f"{BASE_URL}/api/events/export/csv")
    check_status(r_csv, 200, "Export Events CSV /api/events/export/csv")
    csv_text = r_csv.text
    csv_lines = [l for l in csv_text.splitlines() if l.strip()]
    print(f"    CSV Header: {csv_lines[0]}")
    print(f"    Total CSV Rows: {len(csv_lines)} (Header + {len(csv_lines)-1} event records)")
    assert len(csv_lines) >= 4, "CSV export should contain header + at least 3 events"

    # =========================================================================
    # Step 6: Evaluations & JSON Report Downloads
    # =========================================================================
    log_section("Step 6: Evaluation Summary & Report Downloads")
    r_eval = requests.get(f"{BASE_URL}/api/evaluations")
    check_status(r_eval, 200, "Get Evaluation Summary /api/evaluations")
    eval_data = r_eval.json()
    reports_list = [r["filename"] for r in eval_data.get("available_reports", [])]
    print(f"    Available Reports ({len(reports_list)}): {', '.join(reports_list[:5])}...")

    # Download complete_mcfd_evaluation_report.json
    r_rep1 = requests.get(f"{BASE_URL}/api/evaluations/download/complete_mcfd_evaluation_report.json")
    check_status(r_rep1, 200, "Download /api/evaluations/download/complete_mcfd_evaluation_report.json")
    rep1_json = r_rep1.json()
    agg_metrics = rep1_json.get("aggregate_event_metrics", {})
    print(f"    Complete MCFD Report Scope: {rep1_json.get('scope')}")
    print(f"    Aggregate Event Recall: {agg_metrics.get('event_recall') * 100:.1f}%")
    print(f"    Aggregate Event Precision: {agg_metrics.get('event_precision') * 100:.1f}%")
    print(f"    Aggregate Event F1: {agg_metrics.get('event_f1'):.4f}")
    print(f"    Mean Detection Delay: {agg_metrics.get('mean_detection_delay_seconds')}s")

    # Download phase6_detection_improvement_report.json
    r_rep2 = requests.get(f"{BASE_URL}/api/evaluations/download/phase6_detection_improvement_report.json")
    check_status(r_rep2, 200, "Download /api/evaluations/download/phase6_detection_improvement_report.json")

    # =========================================================================
    # Step 7: Multi-Job State Isolation
    # =========================================================================
    log_section("Step 7: Concurrent Video Processing & Multi-Job State Isolation")
    print("[*] Submitting two concurrent processing jobs simultaneously:")
    print("    Job A: floor_fall.mp4 (Fall expected)")
    print("    Job B: normal_ward.mp4 (No fall expected)")

    req_a = {"sample_path": "samples/floor_fall.mp4", "camera_id": "cam1", "max_frames": 120}
    req_b = {"sample_path": "samples/normal_ward.mp4", "camera_id": "cam1", "max_frames": 120}

    r_ja = requests.post(f"{BASE_URL}/api/process", json=req_a)
    r_jb = requests.post(f"{BASE_URL}/api/process", json=req_b)
    check_status(r_ja, 200, "Submit Job A (floor_fall)")
    check_status(r_jb, 200, "Submit Job B (normal_ward)")

    id_a = r_ja.json()["job_id"]
    id_b = r_jb.json()["job_id"]
    print(f"    Job A ID: {id_a}")
    print(f"    Job B ID: {id_b}")
    assert id_a != id_b, "Job IDs must be distinct"

    # Poll both concurrently
    done_a, done_b = False, False
    res_a, res_b = None, None
    for _ in range(60):
        if not done_a:
            sa = requests.get(f"{BASE_URL}/api/jobs/{id_a}").json()
            if sa["status"] == "COMPLETED":
                done_a = True
                res_a = sa
        if not done_b:
            sb = requests.get(f"{BASE_URL}/api/jobs/{id_b}").json()
            if sb["status"] == "COMPLETED":
                done_b = True
                res_b = sb
        if done_a and done_b:
            break
        time.sleep(0.5)

    assert done_a and done_b, "Concurrent jobs did not complete in time"
    evs_a = res_a.get("detected_events", [])
    evs_b = res_b.get("detected_events", [])
    print(f"[+] Job A ({id_a}) completed: {len(evs_a)} fall events detected.")
    print(f"[+] Job B ({id_b}) completed: {len(evs_b)} fall events detected.")
    assert len(evs_a) >= 1, "Job A should detect fall event"
    assert len(evs_b) == 0, "Job B should have 0 false alerts"
    print("[+] STATE ISOLATION VERIFIED: Parallel pipelines executed cleanly without state contamination!")

    # =========================================================================
    # Step 8: Error Handling & Security Boundary Safeguards
    # =========================================================================
    log_section("Step 8: Error Handling & Security Boundary Safeguards")

    # 1. Unsupported file extension
    r_bad_ext = requests.post(
        f"{BASE_URL}/api/upload",
        files={"video_file": ("malicious_script.sh", b"#!/bin/bash\necho hack", "text/plain")},
        data={"camera_id": "cam1"},
    )
    check_status(r_bad_ext, 400, "Reject unsupported file extension (.sh)")
    print(f"    Error message: {r_bad_ext.json()['detail']}")

    # 2. Empty 0-byte file
    r_empty = requests.post(
        f"{BASE_URL}/api/upload",
        files={"video_file": ("empty.mp4", b"", "video/mp4")},
        data={"camera_id": "cam1"},
    )
    check_status(r_empty, 400, "Reject empty 0-byte video")
    print(f"    Error message: {r_empty.json()['detail']}")

    # 3. Path traversal attack via /api/process
    r_traversal = requests.post(
        f"{BASE_URL}/api/process",
        json={"sample_path": "../../windows/system32/cmd.exe", "camera_id": "cam1"},
    )
    check_status(r_traversal, 400, "Reject path traversal attack")
    print(f"    Error message: {r_traversal.json()['detail']}")

    # 4. Non-existent file via /api/process
    r_notfound = requests.post(
        f"{BASE_URL}/api/process",
        json={"sample_path": "samples/does_not_exist_xyz.mp4", "camera_id": "cam1"},
    )
    check_status(r_notfound, 404, "Return 404 for non-existent video")
    print(f"    Error message: {r_notfound.json()['detail']}")

    # 5. Non-existent Job ID
    r_bad_job = requests.get(f"{BASE_URL}/api/jobs/job_99999999_nonexistent")
    check_status(r_bad_job, 404, "Return 404 for non-existent Job ID")

    # 6. Non-existent Video stream
    r_bad_vid = requests.get(f"{BASE_URL}/api/videos/non_existent_output.mp4")
    check_status(r_bad_vid, 404, "Return 404 for non-existent Video stream")

    # 7. Non-existent Report download
    r_bad_rep = requests.get(f"{BASE_URL}/api/evaluations/download/nonexistent_report.json")
    check_status(r_bad_rep, 404, "Return 404 for non-existent Report file")

    log_section("Phase 5.3 End-to-End Application Verification Completed Successfully!")
    print("\nSummary of Verification:")
    print("  1. Web UI & Health Endpoints: PASSED (7 HTML pages + diagnostics)")
    print("  2. Video Upload & HUD Telemetry: PASSED (floor_fall.mp4, 1 fall detected in floor_zone)")
    print("  3. False Alert Suppression: PASSED (normal_ward.mp4, 0 false alarms)")
    print("  4. Benchmark Fall Processing: PASSED (mcfd_chute14_cam1.avi, fall detected at frame 1116)")
    print("  5. Annotated Video Streaming: PASSED (HTML5 MP4 video delivery verified)")
    print("  6. Event Timeline & CSV Export: PASSED (CSV generated and formatted properly)")
    print("  7. Report Download: PASSED (complete_mcfd_evaluation_report.json verified)")
    print("  8. Multi-Job State Isolation: PASSED (Concurrent jobs executed without cross-talk)")
    print("  9. Error Handling & Security: PASSED (All negative inputs safely handled)")


if __name__ == "__main__":
    main()
