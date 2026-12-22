"""
YANI v2 — 4K Apparel & Depth-Map GPU Pipeline (Google Colab A100 / L4 / T4)
Uses `spandrel` for Real-ESRGAN 4x loading — ZERO basicsr / torchvision compatibility crashes!

Models:
  1. BiRefNet (ZhengPeng7/BiRefNet) -> crisp alpha cutouts without white fleece halo
  2. Real-ESRGAN 4x (RealESRGAN_x4plus.pth via spandrel) -> true 2400px studio & 2048px macros
  3. Depth Anything V2 Large -> alpha-masked smooth depth maps for Three.js 2.5D Depth-Mesh
"""
from __future__ import annotations

import gc
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageSegmentation, pipeline
from spandrel import ModelLoader

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[YANI 4K] Python {sys.version.split()[0]} | PyTorch {torch.__version__} | Device: {DEVICE}")
if DEVICE == "cuda":
    print(f"[YANI 4K] GPU: {torch.cuda.get_device_name(0)}")

# Auto-detect raw asset root (cloned GitHub repo OR uploaded ZIP workspace)
CANDIDATES = [
    Path("/content/repo/assets-raw"),
    Path("/content/yani_4k_work/assets-raw"),
    Path(__file__).resolve().parent.parent / "assets-raw",
]
RAW_DIR = next((p for p in CANDIDATES if p.exists()), None)
if RAW_DIR is None:
    raise FileNotFoundError(f"assets-raw folder not found in any of: {CANDIDATES}")
print(f"[YANI 4K] Using RAW_DIR: {RAW_DIR}")

WORK_ROOT = Path("/content/yani_4k_work")
CUTOUT_DIR = WORK_ROOT / "cutouts"
UPSCALE_DIR = WORK_ROOT / "upscaled"
DEPTH_DIR = WORK_ROOT / "depth"
OUT_DIR = WORK_ROOT / "public" / "assets"
WEIGHTS_DIR = WORK_ROOT / "weights"

for d in (CUTOUT_DIR, UPSCALE_DIR, DEPTH_DIR, OUT_DIR, WEIGHTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

SKUS = ["hoodie-black", "hoodie-grey", "pants-black", "pants-grey"]


def free_vram() -> None:
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. BiRefNet High-Res Alpha Cutouts
# ---------------------------------------------------------------------------
def refine_alpha_no_halo(alpha_np: np.ndarray) -> np.ndarray:
    a = alpha_np.astype(np.float32) / 255.0
    a = np.clip((a - 0.08) / 0.86, 0.0, 1.0)
    mask_u8 = (a * 255.0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    eroded = cv2.erode(mask_u8, kernel, iterations=1)
    return cv2.GaussianBlur(eroded, (3, 3), 0.7)


def run_birefnet() -> None:
    print("\n=== [1/4] BiRefNet Alpha Cutouts ===")
    model = AutoModelForImageSegmentation.from_pretrained(
        "ZhengPeng7/BiRefNet",
        trust_remote_code=True,
    ).to(DEVICE).eval()
    if DEVICE == "cuda":
        model.half()

    preprocess = transforms.Compose([
        transforms.Resize((1024, 1024)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    for sku in SKUS:
        for side in ("front", "back"):
            src = RAW_DIR / "products" / sku / f"{side}.png"
            dst = CUTOUT_DIR / sku / f"{side}.png"
            img = Image.open(src).convert("RGB")
            ow, oh = img.size
            inp = preprocess(img).unsqueeze(0).to(DEVICE)
            if DEVICE == "cuda":
                inp = inp.half()
            with torch.no_grad():
                pred = model(inp)[-1].sigmoid().cpu().float()[0].squeeze().numpy()
            mask_u8 = (np.clip(pred, 0.0, 1.0) * 255.0).astype(np.uint8)
            mask_u8 = cv2.resize(mask_u8, (ow, oh), interpolation=cv2.INTER_CUBIC)
            alpha = refine_alpha_no_halo(mask_u8)
            rgba = np.dstack([np.asarray(img), alpha])
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgba, mode="RGBA").save(dst, format="PNG")
            print(f"  [BiRefNet] {sku}/{side}.png -> fg {(alpha > 128).mean()*100:.1f}%")

    del model
    free_vram()


# ---------------------------------------------------------------------------
# 2. Real-ESRGAN 4x Upscaling via `spandrel` (tiled, zero basicsr)
# ---------------------------------------------------------------------------
def spandrel_upscale_tiled(model, rgb_np: np.ndarray, tile: int = 512, overlap: int = 32, scale: int = 4) -> np.ndarray:
    """Clean overlapping tiled 4x upscale in pure PyTorch with feathered tile blending."""
    h, w, c = rgb_np.shape
    if h <= tile and w <= tile:
        tensor = torch.from_numpy(rgb_np).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(DEVICE)
        with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
            out = model(tensor)
        return (out.squeeze(0).permute(1, 2, 0).clamp(0, 1).float().cpu().numpy() * 255.0).round().astype(np.uint8)

    out_h, out_w = h * scale, w * scale
    acc = np.zeros((out_h, out_w, c), dtype=np.float32)
    weights = np.zeros((out_h, out_w, 1), dtype=np.float32)

    stride = tile - overlap * 2
    ys = list(range(0, max(1, h - tile) + 1, stride))
    xs = list(range(0, max(1, w - tile) + 1, stride))
    if ys[-1] + tile < h:
        ys.append(max(0, h - tile))
    if xs[-1] + tile < w:
        xs.append(max(0, w - tile))

    # Build smooth cosine feather window for tile edges
    win_y = np.ones((tile * scale,), dtype=np.float32)
    win_x = np.ones((tile * scale,), dtype=np.float32)
    pad = overlap * scale
    if pad > 0:
        ramp = 0.5 * (1.0 - np.cos(np.linspace(0, np.pi, pad, dtype=np.float32)))
        win_y[:pad] = ramp
        win_y[-pad:] = ramp[::-1]
        win_x[:pad] = ramp
        win_x[-pad:] = ramp[::-1]
    win2d = (win_y[:, None] * win_x[None, :])[..., None]

    for y0 in ys:
        y1 = min(h, y0 + tile)
        ph = y1 - y0
        for x0 in xs:
            x1 = min(w, x0 + tile)
            pw = x1 - x0
            patch = rgb_np[y0:y1, x0:x1]
            tensor = torch.from_numpy(patch).permute(2, 0, 1).float().div_(255.0).unsqueeze(0).to(DEVICE)
            with torch.no_grad(), torch.amp.autocast("cuda", enabled=(DEVICE == "cuda")):
                pred = model(tensor)
            pred_np = pred.squeeze(0).permute(1, 2, 0).clamp(0, 1).float().cpu().numpy() * 255.0
            w_tile = win2d[: ph * scale, : pw * scale]
            acc[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += pred_np * w_tile
            weights[y0 * scale : y1 * scale, x0 * scale : x1 * scale] += w_tile

    out = acc / np.maximum(weights, 1e-5)
    return np.clip(out, 0, 255).round().astype(np.uint8)


def resize_max_side(arr: np.ndarray, max_side: int) -> np.ndarray:
    h, w = arr.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return arr
    sc = max_side / float(m)
    return cv2.resize(arr, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA)


def run_esrgan() -> None:
    print("\n=== [2/4] Real-ESRGAN 4x Upscaling (spandrel) ===")
    model_url = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth"
    model_path = WEIGHTS_DIR / "RealESRGAN_x4plus.pth"
    if not model_path.exists():
        print("  Downloading RealESRGAN_x4plus.pth ...")
        urllib.request.urlretrieve(model_url, model_path)

    model = ModelLoader(device=DEVICE).load_from_file(str(model_path)).eval()
    if DEVICE == "cuda":
        model.to(DEVICE)

    def up_rgb(src: Path, dst: Path, max_side: int) -> None:
        rgb = np.asarray(Image.open(src).convert("RGB"))
        out = spandrel_upscale_tiled(model, rgb)
        out = resize_max_side(out, max_side)
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out, mode="RGB").save(dst, format="PNG")
        print(f"  [ESRGAN] {src.parent.name}/{src.name} -> {out.shape[1]}x{out.shape[0]}")

    def up_rgba(src: Path, dst: Path, max_side: int) -> None:
        arr = np.asarray(Image.open(src).convert("RGBA"))
        rgb, alpha = arr[..., :3], arr[..., 3]
        out_rgb = spandrel_upscale_tiled(model, rgb)
        out_alpha = cv2.resize(alpha, (out_rgb.shape[1], out_rgb.shape[0]), interpolation=cv2.INTER_CUBIC)
        out = resize_max_side(np.dstack([out_rgb, out_alpha]), max_side)
        out[out[..., 3] < 2, :3] = 0
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out, mode="RGBA").save(dst, format="PNG")
        print(f"  [ESRGAN+A] {src.parent.name}/{src.name} -> {out.shape[1]}x{out.shape[0]}")

    for sku in SKUS:
        for side in ("front", "back"):
            up_rgba(CUTOUT_DIR / sku / f"{side}.png", UPSCALE_DIR / "products" / sku / f"{side}.png", 2400)
        up_rgb(RAW_DIR / "products" / sku / "hero.png", UPSCALE_DIR / "products" / sku / "hero.png", 2048)
        for macro in sorted((RAW_DIR / "products" / sku).glob("macro-*.png")):
            if macro.name.endswith("-raw.png"):
                continue
            up_rgb(macro, UPSCALE_DIR / "products" / sku / macro.name, 2048)

    for suit in ("opera-black-suit-look.png", "opera-grey-suit-look.png"):
        src = RAW_DIR / "suits" / suit
        if src.exists():
            up_rgb(src, UPSCALE_DIR / "suits" / suit, 2200)

    opera_src = RAW_DIR / "intro" / "opera-start-frame-clean.png"
    if not opera_src.exists():
        opera_src = RAW_DIR / "intro" / "opera-exterior-original.webp"
    if opera_src.exists():
        up_rgb(opera_src, UPSCALE_DIR / "intro" / "opera-start-frame.png", 2800)

    del model
    free_vram()


# ---------------------------------------------------------------------------
# 3. Depth Anything V2 Large (Alpha-Masked Smooth Depth Maps)
# ---------------------------------------------------------------------------
def run_depth() -> None:
    print("\n=== [3/4] Depth Anything V2 Large ===")
    depth_pipe = pipeline(
        task="depth-estimation",
        model="depth-anything/Depth-Anything-V2-Large-hf",
        device=0 if DEVICE == "cuda" else -1,
        torch_dtype=torch.float16 if DEVICE == "cuda" else torch.float32,
    )

    for sku in SKUS:
        for side in ("front", "back"):
            src = UPSCALE_DIR / "products" / sku / f"{side}.png"
            dst = DEPTH_DIR / "products" / sku / f"{side}-depth.png"
            arr = np.asarray(Image.open(src).convert("RGBA"))
            alpha = arr[..., 3].astype(np.float32) / 255.0
            bg = np.full_like(arr[..., :3], 235, dtype=np.float32)
            comp = (arr[..., :3].astype(np.float32) * alpha[..., None] + bg * (1.0 - alpha[..., None])).astype(np.uint8)
            depth = np.asarray(depth_pipe(Image.fromarray(comp))["depth"], dtype=np.float32)
            depth = cv2.resize(depth, (arr.shape[1], arr.shape[0]), interpolation=cv2.INTER_CUBIC)
            fg = alpha > 0.5
            if fg.any():
                p_lo, p_hi = np.percentile(depth[fg], [5, 98])
                norm = np.clip((depth - p_lo) / max(1e-5, p_hi - p_lo), 0.0, 1.0)
            else:
                norm = (depth - depth.min()) / max(1e-5, depth.max() - depth.min())
            edge_soft = cv2.GaussianBlur(alpha, (15, 15), 4.0)
            norm = cv2.GaussianBlur(norm * edge_soft, (9, 9), 2.2)
            out_u8 = (np.clip(norm, 0.0, 1.0) * 255.0).astype(np.uint8)
            out_u8 = resize_max_side(out_u8, 1024)
            dst.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(out_u8, mode="L").save(dst, format="PNG")
            print(f"  [DepthV2] {sku}/{side}-depth.png -> {out_u8.shape[1]}x{out_u8.shape[0]}")

    opera_up = UPSCALE_DIR / "intro" / "opera-start-frame.png"
    if opera_up.exists():
        img = Image.open(opera_up).convert("RGB")
        depth = np.asarray(depth_pipe(img)["depth"], dtype=np.float32)
        depth = cv2.resize(depth, img.size, interpolation=cv2.INTER_CUBIC)
        p_lo, p_hi = np.percentile(depth, [2, 98])
        norm = np.clip((depth - p_lo) / max(1e-5, p_hi - p_lo), 0.0, 1.0)
        out_u8 = resize_max_side((norm * 255.0).astype(np.uint8), 1280)
        dst = DEPTH_DIR / "intro" / "opera-depth.png"
        dst.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(out_u8, mode="L").save(dst, format="PNG")
        print(f"  [DepthV2 Scene] opera-depth.png -> {out_u8.shape[1]}x{out_u8.shape[0]}")

    del depth_pipe
    free_vram()


# ---------------------------------------------------------------------------
# 4. Budget-Locked WebP Export + Manifest + ZIP Download
# ---------------------------------------------------------------------------
def export_budget_webp(src: Path, dst: Path, max_kb: int, is_rgba: bool = False, q_hi: int = 92, q_lo: int = 66) -> dict:
    dst.parent.mkdir(parents=True, exist_ok=True)
    img = Image.open(src).convert("RGBA" if is_rgba else "RGB")
    lo, hi = q_lo, q_hi
    best_data, best_q = None, q_lo
    while lo <= hi:
        mid = (lo + hi) // 2
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=mid, method=6)
        data = buf.getvalue()
        if len(data) <= max_kb * 1024:
            best_data, best_q = data, mid
            lo = mid + 1
        else:
            hi = mid - 1
    if best_data is None:
        buf = io.BytesIO()
        img.save(buf, format="WEBP", quality=q_lo, method=6)
        best_data, best_q = buf.getvalue(), q_lo
    dst.write_bytes(best_data)
    rel = str(dst.relative_to(OUT_DIR)).replace("\\", "/")
    print(f"  [WEBP] {rel:<52} {img.size[0]}x{img.size[1]}  q={best_q}  {len(best_data)//1024:>4} KB")
    return {"path": f"/assets/{rel}", "width": img.size[0], "height": img.size[1], "bytes": len(best_data), "quality": best_q}


def run_export() -> Path:
    print("\n=== [4/4] Budget-Locked WebP Export ===")
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {"assets": []}

    if (RAW_DIR / "brand").exists():
        (OUT_DIR / "brand").mkdir(parents=True, exist_ok=True)
        for svg in sorted((RAW_DIR / "brand").glob("*.svg")):
            shutil.copy2(svg, OUT_DIR / "brand" / svg.name)
            manifest["assets"].append({"path": f"/assets/brand/{svg.name}", "bytes": svg.stat().st_size})

    for sku in SKUS:
        for side in ("front", "back"):
            manifest["assets"].append(export_budget_webp(UPSCALE_DIR / "products" / sku / f"{side}.png", OUT_DIR / "products" / sku / f"{side}.webp", 420, is_rgba=True))
            manifest["assets"].append(export_budget_webp(DEPTH_DIR / "products" / sku / f"{side}-depth.png", OUT_DIR / "products" / sku / f"{side}-depth.webp", 140, q_hi=88, q_lo=60))
        manifest["assets"].append(export_budget_webp(UPSCALE_DIR / "products" / sku / "hero.png", OUT_DIR / "products" / sku / "hero.webp", 340))
        for macro_png in sorted((UPSCALE_DIR / "products" / sku).glob("macro-*.png")):
            manifest["assets"].append(export_budget_webp(macro_png, OUT_DIR / "products" / sku / macro_png.name.replace(".png", ".webp"), 280))

    for suit_name in ("opera-black-suit-look", "opera-grey-suit-look"):
        src = UPSCALE_DIR / "suits" / f"{suit_name}.png"
        if src.exists():
            manifest["assets"].append(export_budget_webp(src, OUT_DIR / "suits" / f"{suit_name}.webp", 340))

    opera_up = UPSCALE_DIR / "intro" / "opera-start-frame.png"
    if opera_up.exists():
        manifest["assets"].append(export_budget_webp(opera_up, OUT_DIR / "intro" / "opera-start-frame.webp", 460))
    opera_dp = DEPTH_DIR / "intro" / "opera-depth.png"
    if opera_dp.exists():
        manifest["assets"].append(export_budget_webp(opera_dp, OUT_DIR / "intro" / "opera-depth.webp", 140))

    total_bytes = sum(a["bytes"] for a in manifest["assets"])
    manifest["totalBytes"] = total_bytes
    manifest["totalMB"] = round(total_bytes / (1024 * 1024), 2)
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    zip_out = Path("/content/yani-4k-public-assets.zip") if Path("/content").exists() else WORK_ROOT / "yani-4k-public-assets.zip"
    with zipfile.ZipFile(zip_out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(OUT_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(Path("public/assets") / fp.relative_to(OUT_DIR)))

    print(f"\nDONE! {len(manifest['assets'])} assets | {manifest['totalMB']} MB -> {zip_out}")
    return zip_out


def main() -> None:
    run_birefnet()
    run_esrgan()
    run_depth()
    zip_out = run_export()
    try:
        from google.colab import files
        files.download(str(zip_out))
        print("Download triggered automatically.")
    except Exception:
        print(f"ZIP ready locally at: {zip_out}")


if __name__ == "__main__":
    main()
