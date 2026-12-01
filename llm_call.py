"""
llm_call.py — model calls.

Same return shape eureka.py expects from a chat completion: messages in,
n completions out. image_urls carries demonstration frames when a call
uses them.

Auth: REPLICATE_API_TOKEN environment variable.
"""

import os
import logging
import subprocess
import tempfile
from typing import Optional

import replicate
import httpx

logger = logging.getLogger(__name__)


def _call_gemini_parallel(args, k):
    """k identical predictions at once; returns the lowest-index success, so the answer is
    distributed like sequential retries (Replicate kills predictions at ~630 s)."""
    from concurrent.futures import ThreadPoolExecutor
    ex = ThreadPoolExecutor(k)
    futs = [ex.submit(_call_gemini_once, *args) for _ in range(k)]
    err = None
    try:
        for f in futs:
            try:
                return f.result()
            except Exception as e:
                err = e
        raise err
    finally:
        ex.shutdown(wait=False)


def _call_gemini_retry(*args, attempts=8, base_sleep=30.0, cap=600.0):
    import time as _t
    k = int(os.environ.get("H2Q_LLM_PARALLEL", "1")) if _llm_provider() == "replicate" else 1
    for _i in range(attempts):
        try:
            return _call_gemini_parallel(args, k) if k > 1 else _call_gemini_once(*args)
        except Exception as _e:
            if _i >= attempts - 1:
                raise
            _w = min(base_sleep * (2 ** _i), cap)
            logger.warning(f"[gemini] call failed (attempt {_i+1}/{attempts}): {_e}; retrying in {_w:.0f}s")
            _t.sleep(_w)


def call_gemini_chat(
    messages: list,
    model: str = "google/gemini-3.1-pro",
    n: int = 1,
    temperature: float = 1.0,
    image_urls: Optional[list] = None,
    timeout_read: float = 300.0,
) -> dict:
    """Returns OpenAI-shaped dict for compatibility with upstream Eureka call sites."""
    prompt = _serialize_messages(messages)
    contents = [
        _call_gemini_retry(prompt, model, image_urls, temperature, timeout_read)
        for _ in range(n)
    ]
    prompt_tokens = len(prompt) // 4
    completion_tokens = sum(len(c) for c in contents) // 4
    return {
        "choices": [{"message": {"role": "assistant", "content": c}} for c in contents],
        "usage": {
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens":      prompt_tokens + completion_tokens,
        },
    }


def _call_gemini_once(prompt, model, image_urls, temperature, timeout_read):
    if not os.environ.get("REPLICATE_API_TOKEN"):
        raise RuntimeError("REPLICATE_API_TOKEN is not set.")
    input_dict = {"prompt": prompt}
    if image_urls:
        input_dict["images"] = image_urls
    input_dict["temperature"] = temperature

    logger.info(f"[gemini] calling {model}...")
    # Raw HTTP: replicate 1.0.7's Prediction model rejects version=null on official models, and its
    # blocking "Prefer: wait" request has a fixed ~60 s timeout that ignores timeout_read.
    import time as _t
    headers = {"Authorization": f"Bearer {os.environ['REPLICATE_API_TOKEN']}"}
    with httpx.Client(base_url="https://api.replicate.com", headers=headers,
                      timeout=httpx.Timeout(connect=10.0, read=60.0, write=30.0, pool=10.0)) as http:
        r = http.post(f"/v1/models/{model}/predictions", json={"input": input_dict})
        r.raise_for_status()
        pred = r.json()
        deadline = _t.time() + max(timeout_read, 900.0)
        while pred.get("status") not in ("succeeded", "failed", "canceled"):
            if _t.time() > deadline:
                http.post(f"/v1/predictions/{pred['id']}/cancel")
                raise TimeoutError(f"prediction {pred['id']} not done after {max(timeout_read, 900.0):.0f}s")
            _t.sleep(2.0)
            r = http.get(f"/v1/predictions/{pred['id']}")
            r.raise_for_status()
            pred = r.json()
    if pred["status"] != "succeeded":
        raise RuntimeError(f"prediction {pred['id']} {pred['status']}: {pred.get('error')}")
    output = pred.get("output") or []
    if isinstance(output, str):
        output = [output]

    chunks = []
    chunk_count = 0
    for chunk in output:
        chunks.append(str(chunk))
        chunk_count += 1
        if chunk_count == 1 or chunk_count % 10 == 0:
            logger.info(f"[gemini] received {chunk_count} chunks ({sum(len(c) for c in chunks)} chars)")

    text = "".join(chunks)
    if not text.strip():
        raise RuntimeError("Gemini returned empty response")
    logger.info(f"[gemini] complete: {len(text)} chars")
    return text


def _serialize_messages(messages):
    parts = []
    for msg in messages:
        role = msg.get("role", "user").upper()
        content = msg.get("content", "")
        parts.append(f"[{role}]\n{content}")
    return "\n\n".join(parts) + "\n\n[ASSISTANT]\n"


# Frame extraction for the demonstration video.

def extract_frames(video_path: str, out_dir: str, n_frames: int = 10) -> list:
    """ffmpeg-extract n_frames evenly-spaced JPGs to out_dir."""
    os.makedirs(out_dir, exist_ok=True)

    downloaded = None
    if video_path.startswith(("http://", "https://")):
        import requests
        logger.info(f"[frames] downloading {video_path[:80]}...")
        session = requests.Session()
        resp = session.get(video_path, stream=True, timeout=120)
        resp.raise_for_status()
        tf = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                tf.write(chunk)
        tf.close()
        downloaded = tf.name
        # Drive serves a virus-scan HTML page for this demo instead of the mp4.
        # Follow that page's confirm form so the launch still gets the video.
        with open(downloaded, "rb") as _f:
            _head = _f.read(64).lstrip().lower()
        if _head.startswith(b"<!doctype") or _head.startswith(b"<html"):
            import re as _re
            _html = open(downloaded, errors="replace").read()
            _action = _re.search(r'<form[^>]*action="([^"]+)"', _html)
            _fields = dict(_re.findall(r'name="([^"]+)" value="([^"]*)"', _html))
            if not (_action and _fields):
                raise RuntimeError("demo download returned an HTML page and no confirm form")
            resp = session.get(_action.group(1), params=_fields, stream=True, timeout=180)
            resp.raise_for_status()
            with open(downloaded, "wb") as _out:
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        _out.write(chunk)
        video_path = downloaded

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
         "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", video_path],
        capture_output=True, text=True, check=False,
    )
    try:
        total = int((probe.stdout or "0").strip())
    except (ValueError, AttributeError):
        total = 0

    select_filter = (f"select=not(mod(n\\,{max(1, total // n_frames)}))" if total > 0 else "fps=1")
    cmd = ["ffmpeg", "-i", video_path, "-vf", select_filter, "-vsync", "vfr",
           "-q:v", "3", "-y", os.path.join(out_dir, "frame_%03d.jpg")]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-500:]}")

    frames = sorted(os.path.join(out_dir, f) for f in os.listdir(out_dir)
                    if f.startswith("frame_") and f.endswith(".jpg"))
    if len(frames) > n_frames:
        keep = [int(i * len(frames) / n_frames) for i in range(n_frames)]
        frames = [frames[i] for i in keep]

    if downloaded:
        try:
            os.unlink(downloaded)
        except OSError:
            pass
    return frames


def upload_frames_to_replicate(frame_paths: list) -> list:
    urls = []
    for i, fp in enumerate(frame_paths, 1):
        with open(fp, "rb") as f:
            file_obj = replicate.files.create(file=f)
        url = file_obj.urls.get("get")
        if not url:
            raise RuntimeError(f"replicate.files.create returned no 'get' URL for {fp}")
        urls.append(url)
        logger.info(f"[upload] {i}/{len(frame_paths)} {os.path.basename(fp)}")
    return urls


# ---------------------------------------------------------------------------
# OpenRouter provider. Opt-in via env; default stays Replicate/Gemini.
#   H2Q_LLM_PROVIDER=openrouter   -> all LLM calls go to OpenRouter (OpenAI-compatible)
#   H2Q_LLM_MODEL=<slug>          -> overrides the model at EVERY call site
#                                    (incl. micro_iter's hard-coded refinement model)
#   OPENROUTER_API_KEY            -> auth
# Frames are sent inline as base64 data URIs instead of Replicate uploads.
# ---------------------------------------------------------------------------
def _llm_provider():
    return os.environ.get("H2Q_LLM_PROVIDER", "replicate").lower()


def _frames_as_data_uris(frame_paths):
    import base64
    out = []
    for p in frame_paths:
        with open(str(p), "rb") as f:
            out.append("data:image/jpeg;base64," + base64.b64encode(f.read()).decode())
    return out


_orig_upload_frames_to_replicate = upload_frames_to_replicate


def upload_frames_to_replicate(frame_paths, *args, **kwargs):
    if _llm_provider() == "openrouter":
        uris = _frames_as_data_uris(frame_paths)
        logger.info(f"[llm] openrouter: {len(uris)} frames inlined as data URIs (no Replicate upload)")
        return uris
    return _orig_upload_frames_to_replicate(frame_paths, *args, **kwargs)


def _call_openrouter_once(prompt, model, image_urls, temperature, timeout_read):
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set.")
    content = [{"type": "text", "text": prompt}]
    for u in (image_urls or []):
        content.append({"type": "image_url", "image_url": {"url": u}})
    body = {"model": model, "messages": [{"role": "user", "content": content}]}
    if not model.startswith("openai/"):      # OpenAI reasoning models reject non-default temperature
        body["temperature"] = temperature
    logger.info(f"[llm] calling {model} via openrouter ({len(image_urls or [])} images)...")
    r = httpx.post("https://openrouter.ai/api/v1/chat/completions",
                   headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                   json=body,
                   timeout=httpx.Timeout(connect=10.0, read=max(timeout_read, 900.0), write=60.0, pool=10.0))
    if r.status_code != 200:
        raise RuntimeError(f"openrouter HTTP {r.status_code}: {r.text[:300]}")
    j = r.json()
    text = (j.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    if not text.strip():
        raise RuntimeError(f"openrouter returned empty response: {str(j)[:300]}")
    logger.info(f"[llm] {model} complete: {len(text)} chars")
    return text


_orig_call_gemini_once = _call_gemini_once


def _call_gemini_once(prompt, model, image_urls, temperature, timeout_read):
    model = os.environ.get("H2Q_LLM_MODEL", model)
    if _llm_provider() == "openrouter":
        return _call_openrouter_once(prompt, model, image_urls, temperature, timeout_read)
    return _orig_call_gemini_once(prompt, model, image_urls, temperature, timeout_read)
