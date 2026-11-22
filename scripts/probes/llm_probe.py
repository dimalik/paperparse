"""Thin client for the local llama.cpp server (OpenAI-compatible)."""
import base64, io, time, json, urllib.request
import pymupdf

BASE = "http://localhost:9931"


def render_page(pdf_path, page_no, dpi=144):
    doc = pymupdf.open(pdf_path)
    pix = doc[page_no].get_pixmap(dpi=dpi)
    return pix.tobytes("png"), (pix.width, pix.height)


def chat(messages, *, think=False, max_tokens=8192, temperature=0.2, json_schema=None, timeout=1800):
    body = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.95,
        "top_k": 20,
        "reasoning_format": "deepseek",          # split thinking into reasoning_content
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if json_schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "out", "schema": json_schema}}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.load(r)
    msg = out["choices"][0]["message"]
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "usage": out.get("usage", {}),
        "timings": out.get("timings", {}),
        "finish": out["choices"][0].get("finish_reason"),
        "secs": time.time() - t,
    }


def image_part(png_bytes):
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png_bytes).decode()}}
