"""Resilient HF snapshot download — retries+resumes through transient timeouts / DNS blips (WSL2 networking).
Usage: python _dl_72b.py [repo_id]. Each retry resumes from the cache; completed shards are never re-fetched."""
import os, sys, time
os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "120"          # patient per-chunk read timeout (default 10s is too low here)
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
from huggingface_hub import snapshot_download

repo = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-72B-Instruct"
for attempt in range(1, 501):
    try:
        path = snapshot_download(repo, max_workers=3)      # fewer parallel streams -> fewer timeouts
        print("DOWNLOAD_DONE", path, flush=True)
        break
    except Exception as e:
        print(f"[attempt {attempt}] {type(e).__name__}: {str(e)[:160]} -- resume in 15s", flush=True)
        time.sleep(15)
else:
    print("DOWNLOAD_GAVE_UP after 500 attempts", flush=True)
    sys.exit(1)
