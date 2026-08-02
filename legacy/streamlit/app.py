#!/usr/bin/env python3
"""Preserved Image Telephone v1 Streamlit prototype."""

from __future__ import annotations

import base64
import io
import os
import subprocess
import tempfile
import time
import uuid

import openai
import requests
import streamlit as st
from PIL import Image

DEFAULT_PROMPT = (
    "recreate this image without changing anything at all about the image, "
    "make sure to use the same colors and tinting, without adding any filters "
    "or sepia tones unless already there in the original image"
)
FPS = 6
IMAGE_MODEL = "gpt-image-1"
ALLOWED_SIZES = {"1024x1024", "1024x1536", "1536x1024"}
MAX_RETRIES = 5
RETRY_DELAY = 1
OUTPUT_DIR = os.path.join(os.getcwd(), "output")
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images")
VIDEOS_DIR = os.path.join(OUTPUT_DIR, "videos")
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(VIDEOS_DIR, exist_ok=True)


def recreate_frame(last_frame: Image.Image, prompt: str, iteration: int, model: str = IMAGE_MODEL) -> Image.Image:
    logs = st.session_state.logs
    source_rgba = last_frame.convert("RGBA")
    width, height = source_rgba.size
    mask = Image.new("RGBA", (width, height), (255, 255, 255, 255))
    img_buf = io.BytesIO()
    source_rgba.save(img_buf, format="PNG")
    img_buf.name = "image.png"
    img_buf.seek(0)
    mask_buf = io.BytesIO()
    mask.save(mask_buf, format="PNG")
    mask_buf.name = "mask.png"
    mask_buf.seek(0)
    url = "https://api.openai.com/v1/images/edits"
    headers = {"Authorization": f"Bearer {openai.api_key}"}
    files = {"image": (img_buf.name, img_buf, "image/png"), "mask": (mask_buf.name, mask_buf, "image/png")}
    raw_size = f"{width}x{height}"
    data = {"model": model, "prompt": prompt, "n": 1, "size": raw_size if raw_size in ALLOWED_SIZES else "auto"}
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.post(url, headers=headers, files=files, data=data, timeout=30)
            response.raise_for_status()
            break
        except requests.exceptions.HTTPError as error:
            code = error.response.status_code
            message = error.response.json().get("error", {}).get("message", error.response.text)
            if 400 <= code < 500:
                logs.append(f"Client error {code}: {message}")
                st.error(f"Edit failed: {message}")
                return last_frame
            logs.append(f"Server error {code}: {message}, retrying...")
        except requests.exceptions.RequestException as error:
            logs.append(f"Attempt {attempt}: network error ({error}), retrying...")
        if attempt < MAX_RETRIES:
            time.sleep(RETRY_DELAY * (2 ** (attempt - 1)))
    else:
        st.error("Unable to fetch edit after multiple attempts.")
        return last_frame
    entry = response.json().get("data", [{}])[0]
    if "b64_json" in entry:
        image_bytes = base64.b64decode(entry["b64_json"])
    else:
        download = requests.get(entry["url"], timeout=30)
        download.raise_for_status()
        image_bytes = download.content
    frame = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    frame.save(os.path.join(IMAGES_DIR, f"frame_{iteration:03d}_{uuid.uuid4().hex[:8]}.png"))
    return frame


def create_video_ffmpeg(frames: list[Image.Image], fps: int, out_path: str) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        for index, frame in enumerate(frames, start=1):
            frame.save(os.path.join(tmpdir, f"frame_{index:04d}.png"))
        subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i", os.path.join(tmpdir, "frame_%04d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", out_path], check=True)


def main() -> None:
    st.set_page_config(page_title="Image Telephone", layout="wide")
    with st.sidebar:
        st.header("Settings")
        key = st.text_input("OpenAI API Key", type="password")
        if not key:
            st.warning("Please provide your OpenAI API key.")
            return
        openai.api_key = key
        prompt = st.text_area("Edit Prompt", value=DEFAULT_PROMPT, height=120)
        max_iter = st.number_input("Max iterations", min_value=1, max_value=200, value=5)
    st.title("Image Telephone")
    upload = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
    if not upload:
        return
    original = Image.open(upload).convert("RGBA")
    st.image(original, caption="Original", width=300)
    if "frames" not in st.session_state:
        st.session_state.frames = [original]
        st.session_state.started = False
        st.session_state.done = False
        st.session_state.logs = []
    if not st.session_state.started and st.button("Start Iterations"):
        st.session_state.started = True
    elif st.session_state.started and not st.session_state.done:
        for index in range(1, max_iter + 1):
            st.session_state.frames.append(recreate_frame(st.session_state.frames[-1], prompt, index))
        st.session_state.done = True
    if st.session_state.done:
        index = st.slider("Select frame", 0, len(st.session_state.frames) - 1, 0)
        st.image(st.session_state.frames[index], caption=f"Frame {index}", width=400)
        if st.button("Export Video"):
            path = os.path.join(VIDEOS_DIR, f"video_{int(time.time())}.mp4")
            create_video_ffmpeg(st.session_state.frames, FPS, path)
            st.video(path)


if __name__ == "__main__":
    main()
