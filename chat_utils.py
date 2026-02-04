# utils/chat_utils.py

import os
import ast
import json
import time
import tempfile

import numpy as np
import cv2
from io import BytesIO
from PIL import Image

from arguments import get_args
import utils.visualization as vu
from utils.minicpm_api import MiniCPMClient, extract_first_json_object


args = get_args()

# ---- MiniCPM FastAPI client (NO API KEY) ----
_MINICPM = MiniCPMClient(
    base_url=os.environ.get("MINICPM_URL", "http://127.0.0.1:8001"),
    timeout_s=int(os.environ.get("MINICPM_TIMEOUT_S", "300")),
)


def transform_rgb_bgr(image):
    return image[:, :, [2, 1, 0]]


def get_all_candidate_maps(target_edge_map, top_view_map, pose):
    candidate_map_list = []
    for i in range(int(target_edge_map.max())):
        map_with_frontier = top_view_map.copy()
        path_map = np.zeros(target_edge_map.shape)
        path_map[target_edge_map == i + 1] = 1

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        path_map = cv2.dilate((path_map).astype("uint8"), kernel)

        map_with_frontier[path_map == 1] = [255, 0, 0]
        map_with_frontier = np.flipud(map_with_frontier)
        map_with_pose = vu.write_number(map_with_frontier, pose, i)

        buffered = BytesIO()
        map_with_pose.save(buffered, format="JPEG")
        candidate_map_list.append(buffered)

        opencv_image = np.array(map_with_pose)
        opencv_image = cv2.cvtColor(opencv_image, cv2.COLOR_RGB2BGR)
        cv2.imshow("candidate_{}".format(i), opencv_image)
        cv2.waitKey(1)

    return candidate_map_list


def get_all_candidate_obs_maps(target_edge_map, top_view_map, pose):
    candidate_map_list = []
    for i in range(int(target_edge_map.max())):
        map_with_frontier = top_view_map.copy()
        mask = np.any(top_view_map != 0, axis=-1)
        map_with_frontier[mask] = [255, 255, 255]

        path_map = np.zeros(target_edge_map.shape)
        path_map[target_edge_map == i + 1] = 1

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        path_map = cv2.dilate((path_map).astype("uint8"), kernel)

        map_with_frontier[path_map == 1] = [255, 0, 0]
        map_with_frontier = np.flipud(map_with_frontier)

        map_with_pose = vu.write_number(map_with_frontier, pose, i)

        buffered = BytesIO()
        map_with_pose.save(buffered, format="JPEG")
        candidate_map_list.append(buffered)

    return candidate_map_list


def get_all_candidate_full_maps(image_id, target_edge_map, top_view_map, pose):
    candidate_map_list = []
    for i in range(int(target_edge_map.max())):
        map_with_frontier = top_view_map.copy()

        path_map = np.zeros(target_edge_map.shape)
        path_map[target_edge_map == i + 1] = 1

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        path_map = cv2.dilate((path_map).astype("uint8"), kernel)

        map_with_frontier[path_map == 1] = [255, 0, 0]
        map_with_frontier = np.flipud(map_with_frontier)

        frontier_image = image_id[i]
        np_image = np.asarray(frontier_image)

        resized_image1 = cv2.resize(np_image, (480, 480))
        resized_image2 = cv2.resize(np.asarray(map_with_frontier), (480, 480))

        combined_image = np.hstack((resized_image2, resized_image1))
        map_with_pose = vu.write_number_full(combined_image, pose, i)

        cv2.imshow("map_with_pose_" + str(i), transform_rgb_bgr(np.asarray(map_with_pose)))
        cv2.waitKey(1)

        buffered = BytesIO()
        map_with_pose.save(buffered, format="JPEG")
        candidate_map_list.append(buffered)

    return candidate_map_list


# ---------------- MiniCPM adaptation helpers ----------------

def _bytesio_list_to_grid_image(candidate_map_list, cols=3):
    """
    candidate_map_list: list[BytesIO] containing JPEG bytes.
    Returns a PIL Image grid containing all candidates, preserving per-candidate labels drawn by vu.write_number*.
    """
    ims = []
    for b in candidate_map_list:
        b.seek(0)
        ims.append(Image.open(b).convert("RGB"))

    if len(ims) == 0:
        raise ValueError("No candidate images to send to MiniCPM")

    w, h = ims[0].size
    cols = max(1, min(cols, len(ims)))
    rows = (len(ims) + cols - 1) // cols

    grid = Image.new("RGB", (cols * w, rows * h), (0, 0, 0))
    for idx, im in enumerate(ims):
        r = idx // cols
        c = idx % cols
        grid.paste(im, (c * w, r * h))
    return grid


def _build_minicpm_prompt(system_prompt, navigation_instruct, num_frontiers, num_agents):
    """
    Force JSON-only output. Downstream code expects exactly num_agents+1 keys (robot_i + one extra like reason).
    """
    return f"""
{system_prompt}

Two robots need to find a {navigation_instruct}.

You are given ONE image containing multiple candidate panels. Each panel has a frontier index label.

Return ONLY a JSON object with exactly {num_agents + 1} keys:
- "robot_0": "frontier_<k>"
- "robot_1": "frontier_<k>"
- ...
- "reason": "<short>"

Constraints:
- k must be an integer in [0, {num_frontiers - 1}]
- No markdown, no code fences, no extra text.
""".strip()


# ---------------- Compatibility layer ----------------
# Keep the old call pattern:
#   chat_history = message_prepare(prompt, candidate_map_list, navigation_instruct)
#   ground_json  = chat_with_gpt4v(chat_history)
#
# We now return a dict "chat_history" instead of OpenAI messages.

def message_prepare(prompt, candidate_map_list, navigation_instruct):
    """
    Previously: returned OpenAI message list with base64 images.
    Now: returns a dict with a temp image path + the prompt text to send to MiniCPM /infer.
    """
    num_frontiers = len(candidate_map_list)

    grid = _bytesio_list_to_grid_image(candidate_map_list, cols=3)

    # Persist temp file across functions (chat_with_gpt4v will delete it)
    tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    tmp_path = tmp.name
    tmp.close()

    grid.save(tmp_path, format="JPEG", quality=90)

    prompt_text = _build_minicpm_prompt(
        system_prompt=prompt,
        navigation_instruct=navigation_instruct,
        num_frontiers=num_frontiers,
        num_agents=args.num_agents,
    )

    return {
        "prompt_text": prompt_text,
        "image_path": tmp_path,
        "num_frontiers": num_frontiers,
        "navigation_instruct": navigation_instruct,
    }


def chat_with_gpt4v(chat_history, gpt_type=args.gpt_type):
    """
    Previously: OpenAI GPT-4o Vision call.
    Now: calls local MiniCPM FastAPI server POST /infer (prompt + single image file).

    chat_history is the dict produced by message_prepare().
    Returns dict like:
      {"robot_0":"frontier_k","robot_1":"frontier_k","reason":"..."}
    """
    image_path = chat_history["image_path"]
    prompt_text = chat_history["prompt_text"]
    num_frontier = int(chat_history["num_frontiers"])

    retries = 5
    last_err = None

    # Use a stable per-process session id if present, else default
    session_id = os.environ.get("MINICPM_SESSION_ID", "default")

    try:
        while retries > 0:
            try:
                raw = _MINICPM.infer(prompt=prompt_text, image_path=image_path, session_id=session_id)

                # Parse JSON robustly from text
                ground_json = extract_first_json_object(raw)

                # Validate schema: expects num_agents + 1 keys
                if isinstance(ground_json, dict) and len(ground_json) == args.num_agents + 1:
                    is_valid = True
                    for i in range(args.num_agents):
                        key = f"robot_{i}"
                        if key not in ground_json:
                            is_valid = False
                            break
                        v = str(ground_json[key])
                        if not v.startswith("frontier_"):
                            is_valid = False
                            break
                        try:
                            k = int(v.split("_")[1])
                        except Exception:
                            is_valid = False
                            break
                        if k < 0 or k >= num_frontier:
                            is_valid = False
                            break

                    if is_valid:
                        return ground_json

                # If parsing worked but schema not right, fall through to retry
                last_err = f"Invalid schema or out-of-range frontier. Output: {str(ground_json)[:300]}"

            except Exception as e:
                last_err = str(e)

            retries -= 1
            time.sleep(0.2)

    finally:
        # Always cleanup temp image file
        try:
            if image_path and os.path.exists(image_path):
                os.remove(image_path)
        except Exception:
            pass

    # Fallback (matches original behavior)
    ground_json = {
        "robot_0": "frontier_0",
        "robot_1": "frontier_0",
        "reason": "fallback" if last_err is None else f"fallback: {last_err[:120]}",
    }
    return ground_json
