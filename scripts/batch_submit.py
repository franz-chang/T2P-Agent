"""Submit Batch file to BigModel, monitor, and download results.

Usage:
  python3 scripts/batch_submit.py \
    --requests pilots/batch_increment18k/batch_requests.jsonl \
    --output-dir pilots/batch_increment18k \
    --wait-minutes 240  # max 4h wait for 18k requests
"""
import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path


def post_json(url, data, headers=None):
    body = json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/json", **(headers or {})})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def get_url(url, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def _ssl_context(ca_bundle=None):
    import ssl
    if ca_bundle and os.path.isfile(ca_bundle):
        return ssl.create_default_context(cafile=ca_bundle)
    ctx = ssl.create_default_context()
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def upload_file(base_url, api_key, file_path, ssl_ctx=None):
    """Upload file via multipart/form-data."""
    import http.client
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    filename = os.path.basename(file_path)
    with open(file_path, "rb") as f:
        content = f.read()
    parts = []
    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/jsonl\r\n\r\n".encode())
    parts.append(content)
    parts.append(f"\r\n--{boundary}\r\nContent-Disposition: form-data; name=\"purpose\"\r\n\r\nbatch\r\n".encode())
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)

    url_parts = urllib.parse.urlparse(base_url)
    conn = http.client.HTTPSConnection(url_parts.hostname, url_parts.port or 443, timeout=300, context=ssl_ctx)
    path = url_parts.path.rstrip("/") + "/files"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": f"multipart/form-data; boundary={boundary}"}
    conn.request("POST", path, body, headers)
    resp = conn.getresponse()
    data = json.loads(resp.read())
    conn.close()
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--requests", required=True, help="Batch JSONL file path")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--base-url", default="https://open.bigmodel.cn/api/paas/v4")
    p.add_argument("--wait-minutes", type=int, default=240)
    args = p.parse_args()

    api_key = os.environ.get("ZAI_API_KEY")
    if not api_key:
        # try .env
        env_file = Path(__file__).resolve().parents[1] / ".env"
        if env_file.exists():
            for line in env_file.read_text().splitlines():
                if line.startswith("ZAI_API_KEY="):
                    api_key = line.split("=", 1)[1].strip().strip("\"'")
    if not api_key:
        raise RuntimeError("Set ZAI_API_KEY env or add to .env")

    ca_bundle = "/etc/ssl/certs/ca-certificates.crt"
    ssl_ctx = _ssl_context(ca_bundle)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = out_dir / "batch_state.json"

    import ssl as _ssl
    _ssl._create_default_https_context = lambda: ssl_ctx

    if state_file.exists():
        state = json.loads(state_file.read_text())
        print(f"resuming state: {state}")
    else:
        state = {}

    headers = {"Authorization": f"Bearer {api_key}"}
    base = args.base_url.rstrip("/")

    # Step 1: upload
    if "file_id" not in state:
        print("=== UPLOADING ===", args.requests)
        resp = upload_file(base, api_key, args.requests, ssl_ctx=ssl_ctx)
        print(f"upload response: {resp}")
        if "id" not in resp:
            raise RuntimeError(f"upload failed: {resp}")
        state["file_id"] = resp["id"]
        state_file.write_text(json.dumps(state, indent=2))

    # Step 2: create batch
    if "batch_id" not in state:
        print("=== CREATING BATCH ===")
        resp = post_json(f"{base}/batches", {
            "file_id": state["file_id"],
            "endpoint": "/v4/chat/completions"}, headers=headers)
        print(f"batch create: {resp}")
        if "id" not in resp:
            raise RuntimeError(f"batch create failed: {resp}")
        state["batch_id"] = resp["id"]
        state_file.write_text(json.dumps(state, indent=2))

    # Step 3: monitor
    print(f"=== MONITORING batch_id={state['batch_id']} ===")
    start = time.time()
    while time.time() - start < args.wait_minutes * 60:
        resp = get_url(f"{base}/batches/{state['batch_id']}", headers=headers)
        status = resp.get("status", "unknown")
        counts = resp.get("request_counts", {})
        print(f"[{int(time.time()-start)}s] status={status} counts={counts}")
        if status == "completed":
            state["result_file_id"] = resp.get("output_file_id") or resp.get("result_file_id")
            state_file.write_text(json.dumps(state, indent=2))
            break
        if status in ("failed", "cancelled", "expired"):
            raise RuntimeError(f"batch {state['batch_id']} failed: {resp}")
        time.sleep(30)

    # Step 4: download results
    print("=== DOWNLOADING ===")
    if "result_file_id" in state:
        # Download file content
        url = f"{base}/files/{state['result_file_id']}/content"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=300) as r:
            content = r.read()
        result_path = out_dir / "batch_results.jsonl"
        result_path.write_bytes(content)
        print(f"downloaded {len(content)} bytes → {result_path}")
    else:
        print("WARNING: no result_file_id found, batch may not have completed fully")

    print("DONE")


if __name__ == "__main__":
    main()
