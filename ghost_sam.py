"""SAM 2 cut-out of the ghost racer (OVERLAY, video 2).

Owner + William chose the "solid" ghost on 2026-11-08 (test-results/ghost-styles/): a sharp SAM 2 cut-out of the racer
(body, skis and poles) at 90 %, no coloured outline (the soft shadow was dropped 2026-11-27). The YOLO mask used before is coarse
and loses the skis. Here:
  1. overlay.render() runs YOLO on every B frame first (it needs that anyway) and hands the boxes in.
  2. pick_prompt(): one clear frame of the racer (big, confident, not cut by the picture edge).
  3. track(): SAM 2 (facebook/sam2.1-hiera-small via transformers) follows that racer forwards and backwards from the
     prompt frame, prompted with the racer's box widened for the skis.
  4. A frame where SAM 2 lost the racer or drifted onto someone else (no overlap with YOLO's racer) uses the YOLO mask.

Needs torch + transformers (requirements-gpu.txt). GPU (Cloud Run NVIDIA L4) when there is one, else CPU (~0.7 s per
frame on a 16-thread PC). Switched on with OVERLAY_SAM=1; any SAM failure falls back to the YOLO ghost, never fails the
overlay. Apache-2.0 model (Meta).
"""
import os
import time

import cv2
import numpy as np

SAM_MODEL = os.environ.get("SAM_MODEL") or "facebook/sam2.1-hiera-small"
SAM_MAX_SIDE = int(os.environ.get("SAM_MAX_SIDE") or 1920)   # frames kept for SAM (JPEG in memory) are at most this big
# SAM 2 sees its picture at 1024 px and makes masks at 1/4 of that: on a whole 1080p frame one mask point is ~7 px,
# so a 3–5 px pole vanished (Birk/Bakkevig 2026-11-27, owner: "I only see Birk's poles"). Now SAM gets a square
# crop round the racer, CROP_K × the racer's height (at least CROP_MIN px), moving with the racer.
CROP_K = float(os.environ.get("SAM_CROP_K") or 2.6)
BOX_SIDE = float(os.environ.get("SAM_BOX_SIDE") or 0.8)
CROP_MIN = int(os.environ.get("SAM_CROP_MIN") or 320)
# A mask bigger than this (in racer heights squared) is snow, not a racer. Measured on Birk / Jacob (Hintertux GS,
# production job 748c5277, 2026-11-29): real cut-outs are 0.1-0.5 (median 0.30), the blocks of snow 1.0-4.1, nothing between.
BIG_AREA = float(os.environ.get("SAM_BIG_AREA") or 0.8)

_m = {}


def enabled():
    return os.environ.get("OVERLAY_SAM") == "1"


def _load(log=print):
    if "model" in _m:
        return _m
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float32
    if dev == "cuda" and os.environ.get("SAM_DTYPE", "bfloat16") == "bfloat16":
        dtype = torch.bfloat16
    if dev == "cpu":
        torch.set_num_threads(int(os.environ.get("OVERLAY_THREADS") or 0) or os.cpu_count() or 4)
    t0 = time.time()
    path = os.environ.get("SAM_MODEL_DIR") or SAM_MODEL
    model = Sam2VideoModel.from_pretrained(path).to(dev, dtype=dtype).eval()
    proc = Sam2VideoProcessor.from_pretrained(path)
    _m.update(model=model, proc=proc, dev=dev, dtype=dtype, torch=torch)
    log(f"sam: {path} on {dev} {str(dtype).replace('torch.', '')}, loaded in {time.time() - t0:.1f}s")
    return _m


def preload(log=print):
    """load the model at worker start so the first overlay doesn't wait (ignored when it fails)"""
    if enabled():
        try:
            _load(log)
        except Exception as e:  # noqa: BLE001
            log(f"sam: preload failed: {e}")


class FrameStore:
    """B frames for SAM, JPEG-compressed in memory (a 40 s 1080p clip as raw frames would need ~7 GB)."""

    def __init__(self, w, h):
        self.s = min(1.0, SAM_MAX_SIDE / max(w, h))
        self.frames = {}

    def add(self, j, frame):
        if j in self.frames:
            return
        f = frame if self.s >= 1 else cv2.resize(frame, None, fx=self.s, fy=self.s, interpolation=cv2.INTER_AREA)
        self.frames[j] = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 93])[1]

    def get(self, j):
        return cv2.imdecode(self.frames[j], cv2.IMREAD_COLOR)


def pick_prompt(yolo, wB, hB):
    """yolo: {j: (box_full, conf)}. The frame where the racer is seen best: confident, big, not touching the edge."""
    best = None
    edge = 0.015
    for j, (bx, conf) in yolo.items():
        x0, y0, x1, y1 = [float(v) for v in bx]
        if x0 < edge * wB or y0 < edge * hB or x1 > (1 - edge) * wB or y1 > (1 - edge) * hB:
            continue
        if conf < 0.45:
            continue
        score = (y1 - y0) * (0.5 + conf)
        if best is None or score > best[0]:
            best = (score, j)
    if best is None and yolo:
        best = (0, max(yolo, key=lambda j: yolo[j][1]))
    return None if best is None else best[1]


def ski_box(bx, wB, hB):
    """racer box widened for skis and poles. ±25 % sideways (2026-11-08 test) left the poles out (Birk/Bakkevig
    2026-11-27); ±80 % + a bit above the head takes both poles in, without the gate poles next to the racer."""
    x0, y0, x1, y1 = [float(v) for v in bx]
    w, h = x1 - x0, y1 - y0
    k = BOX_SIDE
    return [max(0.0, x0 - k * w), max(0.0, y0 - 0.1 * h), min(wB - 1.0, x1 + k * w), min(hB - 1.0, y1 + 0.15 * h)]


def crop_plan(part, yolo, wB, hB, s, ref=None):
    """square crop per frame (store px) round the racer: {j: (x0, y0, side)}. Centres from YOLO's racer (gaps filled
    in between), smoothed so the crop glides; one side for the whole chunk."""
    hs = [yolo[j][0][3] - yolo[j][0][1] for j in part if j in yolo]
    if not hs:
        return None
    W, H = wB * s, hB * s
    side = int(min(min(W, H), max(CROP_MIN, CROP_K * float(np.percentile(hs, 90)) * s)))
    if side >= 0.9 * min(W, H):
        return None                                  # racer big in the picture anyway: whole frame
    known = [(i, _centre(yolo[j][0])) for i, j in enumerate(part) if j in yolo]
    xs, ys = [], []
    for i, j in enumerate(part):
        ks = [k for k, _ in known]
        known_i = (float(np.interp(i, ks, [c[0] for _, c in known])), float(np.interp(i, ks, [c[1] for _, c in known])))
        xs.append(known_i[0] * s)
        ys.append(known_i[1] * s)
    n = 5
    ker = np.ones(2 * n + 1) / (2 * n + 1)
    xs = np.convolve(np.pad(xs, n, mode="edge"), ker, mode="valid")
    ys = np.convolve(np.pad(ys, n, mode="edge"), ker, mode="valid")
    plan = {}
    for i, j in enumerate(part):
        x0 = int(np.clip(xs[i] - side / 2, 0, W - side))
        y0 = int(np.clip(ys[i] - side / 2, 0, H - side))
        plan[j] = (x0, y0, side)
    return plan


def track(store, order_all, jp, box_full, log=print, plan=None, foot=None):
    """SAM 2 from frame jp (prompt = box, full px) forwards and backwards over `order_all` (frame numbers).
    plan: {j: (x0, y0, side)} crop per frame in store px (crop_plan) or None = whole frame.
    foot: (x, y) full px, a "this is the racer too" point between the boots — keeps the skis in the mask more often
    (one-frame test 2026-11-27: the box alone often stopped at the boots).
    Returns {j: (mask uint8 crop, x0, y0) in store pixels} (missing = SAM saw nothing)."""
    m = _load(log)
    torch, model, proc, dev, dtype = m["torch"], m["model"], m["proc"], m["dev"], m["dtype"]
    s = store.s
    res = {}

    def run(order):
        sess = proc.init_video_session(inference_device=dev, dtype=dtype)
        for k, j in enumerate(order):
            img = store.get(j)
            cx0 = cy0 = 0
            if plan is not None:
                cx0, cy0, side = plan[j]
                img = img[cy0:cy0 + side, cx0:cx0 + side]
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            inp = proc(images=rgb, device=dev, return_tensors="pt")
            if k == 0:
                box = [box_full[0] * s - cx0, box_full[1] * s - cy0, box_full[2] * s - cx0, box_full[3] * s - cy0]
                kw = {}
                if foot is not None:
                    kw = dict(input_points=[[[[foot[0] * s - cx0, foot[1] * s - cy0]]]], input_labels=[[[1]]])
                proc.add_inputs_to_inference_session(inference_session=sess, frame_idx=0, obj_ids=1,
                                                     input_boxes=[[box]], original_size=inp.original_sizes[0], **kw)
            with torch.inference_mode():
                o = model(inference_session=sess, frame=inp.pixel_values[0].to(dtype))
            mk = proc.post_process_masks([o.pred_masks.float()], original_sizes=inp.original_sizes, binarize=False)[0][0, 0]
            # sharper edge: probability 0.25..0.75 → 0..1 (thin poles sit near 0.5 and looked half see-through)
            mk = (np.clip((torch.sigmoid(mk).float().cpu().numpy() - 0.25) * 2.0, 0, 1) * 255).astype(np.uint8)
            ys, xs = np.nonzero(mk > 30)
            if len(xs):
                x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
                res[j] = (mk[y0:y1, x0:x1].copy(), int(x0) + cx0, int(y0) + cy0)

    fw = [j for j in order_all if j >= jp]
    bw = [j for j in reversed(order_all) if j <= jp]
    run(fw)
    if len(bw) > 1:
        run(bw)
    return res


def iou(a, b):
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    i = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def to_full(sam_item, s, wB, hB):
    """(mask crop, x0, y0) in store px → (mask crop, x0, y0, box) in full B px, like overlay.segment()"""
    mk, x0, y0 = sam_item
    if s < 1:
        h, w = mk.shape
        X0, Y0 = int(round(x0 / s)), int(round(y0 / s))
        W, H = max(1, int(round(w / s))), max(1, int(round(h / s)))
        W, H = min(W, wB - X0), min(H, hB - Y0)
        if W <= 0 or H <= 0:
            return None
        mk = cv2.resize(mk, (W, H), interpolation=cv2.INTER_LINEAR)
        x0, y0 = X0, Y0
    ys, xs = np.nonzero(mk > 100)
    if len(xs) < 20:
        return None
    box = np.float32([xs.min() + x0, ys.min() + y0, xs.max() + x0 + 1, ys.max() + y0 + 1])
    return mk, x0, y0, box


def _centre(b):
    return (b[0] + b[2]) / 2, (b[1] + b[3]) / 2


def ghost_masks(store, yolo_res, wB, hB, log=print, ref=None):
    """All B frames in `store`: SAM 2 mask where it is sure and agrees with YOLO's racer, else the YOLO mask.
    yolo_res: {j: (mask, x0, y0, box, conf) or None}. ref(j) → the racer's (x, y) in B px from the AI ZOOM track, or None.
    Returns ({j: seg_res or None}, stats)."""
    order = sorted(store.frames)
    yolo = {j: (r[3], r[4]) for j, r in yolo_res.items() if r is not None}
    out = {j: (r[:4] if r is not None else None) for j, r in yolo_res.items()}
    st = {"sam": 0, "yolo": 0, "none": 0, "lost": 0, "drift": 0, "small": 0, "big": 0}
    big = []          # masks thrown away as "not a racer": [frame, width / racer height, height / racer height, fill]
    dbg = []          # drift rejections: [frame, iou, SAM box, YOLO box] (checked by hand while tuning)
    # A fresh prompt every CHUNK frames (~2 s): one prompt for a whole 20 s clip lost the racer in 418 of 500 frames
    # (beta 2026-11-27, slalom from far away) — SAM 2 drops a small racer that turns away or is hidden by spray.
    # 2026-11-27 owner: "Skiene er også synlig bare av og til" — SAM keeps the skis right after a prompt and drops them
    # a second later in spray / blur, so a fresh prompt every 0.8 s (costs ~10 % more SAM time).
    chunk = int(os.environ.get("SAM_CHUNK") or 20)
    t0 = time.time()
    sam, prompts, hp, crops = {}, [], {}, []
    for c0 in range(0, len(order), chunk):
        part = order[c0:c0 + chunk]
        yp = {j: yolo[j] for j in part if j in yolo}
        jp = pick_prompt(yp, wB, hB)
        if jp is None:
            continue
        prompts.append(int(jp))
        plan = crop_plan(part, yolo, wB, hB, store.s, ref) if os.environ.get("SAM_CROP", "1") == "1" else None
        if plan is not None:
            crops.append(plan[jp][2])
        b = yolo[jp][0]
        foot = (float(b[0] + b[2]) / 2, float(b[3] - 0.04 * (b[3] - b[1]))) if os.environ.get("SAM_FOOT", "1") == "1" else None
        got = track(store, part, jp, ski_box(b, wB, hB), log, plan, foot)
        # The prompt took a block of snow instead of the racer? (5 of 25 prompts on Birk / Jacob - each one hid the
        # ghost for 0.8 s.) The "this is the racer too" point between the boots lands on snow or shadow when the racer
        # leans or stands wide; then SAM 2 marks the snow. Ask again with the box alone.
        hj = (b[3] - b[1]) * store.s
        if foot is not None and jp in got and float((got[jp][0] > 100).sum()) > BIG_AREA * hj * hj:
            again = track(store, part, jp, ski_box(b, wB, hB), log, plan, None)
            ok = jp in again and float((again[jp][0] > 100).sum()) <= BIG_AREA * hj * hj
            log(f"sam: prompt at frame {jp} took snow, asked again without the foot point: {'ok' if ok else 'still snow'}")
            st["reprompt"] = st.get("reprompt", 0) + 1
            if ok:
                got = again
        sam.update(got)
        for j in part:
            hp[j] = yolo[jp][0][3] - yolo[jp][0][1]
    if not prompts:
        log("sam: no clear frame of the racer to start from — YOLO ghost")
        return out, {"sam_pct": 0}
    log(f"sam: {len(sam)}/{len(order)} frames, {len(prompts)} prompts, {time.time() - t0:.1f}s "
        f"({(time.time() - t0) / max(1, len(order)):.2f}s/frame)")
    for j in order:
        r = to_full(sam[j], store.s, wB, hB) if j in sam else None
        y = yolo_res.get(j)
        if r is None:
            st["lost"] += 1
        if r is not None and y is not None:
            # drifted onto someone else? Only when SAM and YOLO disagree, and then whoever is nearer the racer's track
            # wins (no track: YOLO). Two racers in the picture (2026-11-27 beta test): YOLO's pick jumped, SAM's didn't.
            ov = iou(r[3], y[3])
            p = ref(j) if (ov < 0.08 and ref) else None
            if p is not None:
                ds, dy_ = (np.hypot(*np.subtract(_centre(r[3]), p)), np.hypot(*np.subtract(_centre(y[3]), p)))
                if ds <= dy_:
                    ov = 1.0                    # SAM is on the tracked racer: keep it
            if ov < 0.08:
                dbg.append([int(j), round(float(ov), 3)] + [round(float(v)) for v in r[3]] + [round(float(v)) for v in y[3]])
                r = None
                st["drift"] += 1
        if r is not None:
            h = r[3][3] - r[3][1]
            if y is not None and j in hp and h < 0.25 * hp[j]:
                r = None                        # shrunk to a part of the racer
                st["small"] += 1
        if r is not None and j in hp:
            # Grown into the background (Birk / Jacob, Hintertux GS, production 2026-11-29 — owner: "Jacob veldig ofte
            # er skjult … av og til synes en firkant"): in spray or next to a gate panel and its shadow SAM 2 let go of
            # the racer and marked a block of snow — up to the whole square crop. Pasted at 90 % that is a see-through
            # square that hides BOTH racers. Such a mask is several times the area a racer with skis and poles can
            # have (BIG_AREA): not used - the frame falls back to the YOLO cut-out.
            bw_, bh_ = float(r[3][2] - r[3][0]), float(r[3][3] - r[3][1])
            fill = float((r[0] > 100).mean())
            if os.environ.get("SAM_SHAPE_LOG"):
                log(f"samshape {j} {bw_ / hp[j]:.2f} {bh_ / hp[j]:.2f} {fill:.2f}")
            if bw_ * bh_ * fill > BIG_AREA * hp[j] * hp[j]:
                big.append([int(j), round(float(bw_ / hp[j]), 2), round(float(bh_ / hp[j]), 2), round(float(fill), 2)])  # plain floats: numpy float32 cannot be stored as JSON (beta job a2818726 failed at the very end, 2026-11-29)
                r = None
                st["big"] += 1
        if r is None and y is not None and ref:
            # YOLO fallback far from the racer's track = someone else (a coach in a group the racer skis past,
            # beta 2026-11-27): no ghost is better than the wrong person
            p = ref(j)
            if p is not None:
                bh = y[3][3] - y[3][1]
                if np.hypot(*np.subtract(_centre(y[3]), p)) > max(2.0 * bh, 0.1 * wB):
                    out[j] = y = None
                    st["off_track"] = st.get("off_track", 0) + 1
        if r is not None:
            out[j] = r
            st["sam"] += 1
        elif y is not None:
            st["yolo"] += 1
        else:
            st["none"] += 1
    n = max(1, len(order))
    stats = {"sam_pct": round(100 * st["sam"] / n, 1), "sam_yolo_pct": round(100 * st["yolo"] / n, 1),
             "sam_s": round(time.time() - t0, 1), "sam_device": _m.get("dev"), "sam_dtype": str(_m.get("dtype")).replace("torch.", ""),
             "sam_lost": st["lost"], "yolo_off_track": st.get("off_track", 0), "sam_drift": st["drift"], "sam_small": st["small"], "sam_big": st["big"], "sam_reprompt": st.get("reprompt", 0), "sam_big_dbg": big[:60], "sam_prompts": prompts,
             "sam_frames": n, "sam_crops": crops, "sam_dbg": dbg[:120]}
    log(f"sam: ghost from SAM {st['sam']}, YOLO {st['yolo']}, none {st['none']} of {n}")
    return out, stats
