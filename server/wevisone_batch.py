"""X-AnyLabeling-Server model: WeVisOne-VL on a resident vLLM, whole folder in one batched run ("video" mode).

One vLLM for every dataset; each dataset is a profile (profiles/<id>.yaml) and shows up in the
client as a task. Profiles are re-read when changed, so adding one needs no restart.

Client flow (X-AnyLabeling video batch mode, with client/patch_client_autosession.py):
  Ctrl+B -> /v1/video/init (every image in the folder, one POST) -> init_session
         -> /v1/video/prompt (params.current_task = selected profile) -> add_prompt: binds the profile, runs one image
         -> /v1/video/propagate/stream -> propagate_stream: chunks through vLLM, progress per chunk, all results at the end.
The text in the prompt box is ignored; the prompt comes from the profile.
"""
from collections import Counter
import threading
import time
import uuid
from pathlib import Path

from loguru import logger
from PIL import Image

from . import BaseModel
from .vlm_core import SYSTEM_PROMPT, load_profiles, parse_boxes, parse_classify, postprocess, smooth_sequence
from app.core.registry import register_model
from app.schemas.shape import Shape


@register_model("wevisone_batch")
class WeVisOneBatchModel(BaseModel):
    def load(self):
        from vllm import LLM, SamplingParams

        p = self.params
        self.profiles_dir = Path(p.get("profiles_dir", "/opt/xal/profiles"))
        self._prof_sig, self.profiles = None, {}
        self._refresh_profiles()
        self.default_profile = p.get("default_profile") or next(iter(self.profiles))
        assert self.default_profile in self.profiles, f"default_profile '{self.default_profile}' not found"
        self.chunk = int(p.get("chunk", 64))  # KV cache fills at ~58-64 concurrent images on a 24 GB card
        t = time.time()
        self.llm = LLM(p["model_path"], dtype=p.get("dtype", "bfloat16"),
                       max_model_len=p.get("max_model_len", 8192),
                       gpu_memory_utilization=p.get("gpu_memory_utilization", 0.85),
                       limit_mm_per_prompt={"image": 1}, enable_prefix_caching=False,
                       mm_processor_kwargs={"max_pixels": p.get("max_pixels", 1003520),
                                            "min_pixels": p.get("min_pixels", 16384)})
        self.sp = SamplingParams(temperature=p.get("temperature", 0.0), max_tokens=p.get("max_new_tokens", 4096),
                                 top_p=p.get("top_p", 0.95), top_k=p.get("top_k", 50),
                                 repetition_penalty=p.get("repetition_penalty", 1.05), skip_special_tokens=False,
                                 stop=["<|im_end|>"])
        self.sp_cls = SamplingParams(temperature=0.0, max_tokens=16, skip_special_tokens=True, stop=["<|im_end|>"])
        self.lock = threading.Lock()  # LLM is not thread-safe
        self.sessions = {}
        self.max_sessions = int(p.get("max_sessions", 2))
        logger.info(f"wevisone_batch loaded ({time.time() - t:.1f} s), profiles: {list(self.profiles)}")

    def unload(self):
        del self.llm

    # --- profiles ---
    def _refresh_profiles(self):
        files = sorted(self.profiles_dir.glob("*.y*ml"))
        sig = tuple((f.name, f.stat().st_mtime_ns) for f in files)
        if sig == self._prof_sig:
            return
        try:
            profiles = load_profiles(self.profiles_dir)
            assert profiles, f"no profile in {self.profiles_dir}"
        except Exception as e:  # a broken edit must not take down a running server
            if not self.profiles:
                raise
            logger.error(f"profiles not reloaded, keeping the previous set: {e}")
            return
        self.profiles, self._prof_sig = profiles, sig
        logger.info(f"profiles: {list(profiles)}")

    def _profile(self, pid):
        self._refresh_profiles()
        if pid not in self.profiles:
            if pid:
                logger.warning(f"unknown profile '{pid}', using '{self.default_profile}'")
            pid = self.default_profile
        return pid, self.profiles[pid]

    def get_metadata(self):
        self._refresh_profiles()
        md = super().get_metadata()
        md["params"] = {"profiles": list(self.profiles), "default_profile": self.default_profile}
        md["batch_processing_mode"] = "video"
        md["available_tasks"] = [dict(
            id=pid, name=pr["name"], description=pr.get("description", pr["name"]), batch_processing_mode="video",
            active_widgets={"edit_text": {}, "button_send": {}, "toggle_preserve_existing_annotations": {}})
            for pid, pr in self.profiles.items()]
        return md

    # --- core: images -> shape lists ---
    def _run(self, imgs, prof):
        convs = [[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": [{"type": "image_pil", "image_pil": im},
                                               {"type": "text", "text": prof["prompt"]}]}] for im in imgs]
        with self.lock:
            outs = self.llm.chat(convs, self.sp, use_tqdm=False)
        per_img = []
        for im, o in zip(imgs, outs):
            w, h = im.size
            boxes, _ = postprocess(parse_boxes(o.outputs[0].text, w, h), prof, w, h)
            per_img.append(boxes)

        c_cfg = prof.get("classify")
        if c_cfg:
            src = c_cfg["source_class"]
            pads = [float(x) for x in c_cfg["pads"]] if c_cfg.get("pads") else [float(c_cfg.get("pad", 0.12))]
            prompts = list(c_cfg["prompts"]) if c_cfg.get("prompts") else [c_cfg["prompt"]]
            jobs, c_convs = [], []
            for ii, (im, boxes) in enumerate(zip(imgs, per_img)):
                w, h = im.size
                for bi, (lab, (x1, y1, x2, y2)) in enumerate(boxes):
                    if lab != src:
                        continue
                    bw, bh = x2 - x1, y2 - y1
                    for pad in pads:
                        cx1 = max(0, int(x1 - bw * pad))
                        cy1 = max(0, int(y1 - bh * pad))
                        cx2 = min(w, int(x2 + bw * pad))
                        cy2 = min(h, int(y2 + bh * pad))
                        crop = im.crop((cx1, cy1, max(cx1 + 1, cx2), max(cy1 + 1, cy2)))
                        for prompt in prompts:
                            jobs.append((ii, bi))
                            c_convs.append([
                                {"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": [{"type": "image_pil", "image_pil": crop},
                                                             {"type": "text", "text": prompt}]},
                            ])
            if c_convs:
                c_outs = []
                with self.lock:
                    for off in range(0, len(c_convs), self.chunk):
                        c_outs.extend(self.llm.chat(c_convs[off:off + self.chunk], self.sp_cls, use_tqdm=False))
                votes = {}
                for (ii, bi), co in zip(jobs, c_outs):
                    votes.setdefault((ii, bi), []).append(parse_classify(co.outputs[0].text, c_cfg))
                def _vote(vs, default):
                    mc = Counter(vs).most_common(2)
                    if len(mc) > 1 and mc[0][1] == mc[1][1]:
                        return default
                    return mc[0][0]
                updates = {k: _vote(vs, c_cfg.get("default")) for k, vs in votes.items()}
                for ii, boxes in enumerate(per_img):
                    new_boxes = []
                    for bi, (lab, b) in enumerate(boxes):
                        if (ii, bi) in updates:
                            nlab = updates[(ii, bi)]
                            if nlab is not None:
                                new_boxes.append((nlab, b))
                        else:
                            new_boxes.append((lab, b))
                    per_img[ii] = new_boxes

        res = []
        for boxes in per_img:
            res.append([Shape(label=lab, shape_type="rectangle",
                              points=[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]).model_dump()
                        for lab, (x1, y1, x2, y2) in boxes])
        return res

    @staticmethod
    def _pil(bgr):
        return Image.fromarray(bgr[:, :, ::-1].copy())

    def predict(self, image, params):  # single image (non-video path)
        _, prof = self._profile(params.get("current_task"))
        return {"shapes": self._run([self._pil(image)], prof)[0], "description": ""}

    # --- video session ---
    def init_session(self, frames, start_frame_index):
        sid = str(uuid.uuid4())
        while len(self.sessions) >= self.max_sessions:
            self.sessions.pop(next(iter(self.sessions)))
        self.sessions[sid] = {"frames": [self._pil(f) for f in frames], "start": start_frame_index,
                              "profile": self.default_profile}
        logger.info(f"session {sid}: {len(frames)} images")
        return {"session_id": sid, "num_frames": len(frames), "start_frame_index": start_frame_index}

    def add_prompt(self, session_id, text_prompt, frame_index, params):
        s = self.sessions.get(session_id)
        if not s:
            return {"error": f"Session {session_id} not found"}
        rel = frame_index - s["start"]
        if not 0 <= rel < len(s["frames"]):
            return {"error": f"Frame index {frame_index} out of range"}
        s["profile"], prof = self._profile((params or {}).get("current_task"))  # text ignored; prompt from profile
        shapes = self._run([s["frames"][rel]], prof)[0]
        return {"frame_index": frame_index, "masks": shapes, "num_objects": len(shapes)}

    def add_point_prompt(self, *a, **k):
        return {"error": "Point prompts are not supported"}

    def propagate_stream(self, session_id, start_frame=None, end_frame=None):
        s = self.sessions.get(session_id)
        if not s:
            yield {"type": "error", "message": f"Session {session_id} not found"}
            return
        pid, prof = self._profile(s["profile"])
        n, off = len(s["frames"]), s["start"]
        lo = max(0, (start_frame if start_frame is not None else off) - off)
        hi = min(n, (end_frame - off + 1) if end_frame is not None else n)  # end_frame inclusive
        yield {"type": "started", "total_frames": n, "start_frame_index": off}
        t, results = time.time(), {}
        for c in range(lo, hi, self.chunk):
            idx = list(range(c, min(hi, c + self.chunk)))
            for i, shapes in zip(idx, self._run([s["frames"][i] for i in idx], prof)):
                results[i + off] = {"masks": shapes}
            # the client computes progress from current_frame; one event per chunk is enough
            yield {"type": "progress", "current_frame": idx[-1] + off, "total_frames": n,
                   "progress": (idx[-1] + 1 - lo) / max(1, hi - lo)}
        win = int(prof.get("temporal_smooth", 0) or 0)
        if win > 1:
            smooth_sequence(results, win)
        dt = time.time() - t
        logger.info(f"session {session_id} [{pid}]: {hi - lo} images {dt:.1f} s ({dt / max(1, hi - lo):.3f} s/img)")
        yield {"type": "completed", "results": results}

    def cleanup_session(self, session_id):
        return self.sessions.pop(session_id, None) is not None
