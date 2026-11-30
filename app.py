import os
import io
import threading

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # lets Mac GPU skip unsupported ops safely

import torch
from flask import Flask, request, send_file, render_template, jsonify
from PIL import Image, ImageOps
from torchvision.transforms import Compose, ToTensor, Normalize, Resize, InterpolationMode

from res2netmodel.syn_model import MX
from Eval import resolve_model_path, apply_color_control  # same logic as the command-line version

MAX_SIDE = 1600  # long side limit, keeps an 8 GB Mac from running out of memory

if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")

transform = Compose([
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])

app = Flask(__name__)
models = {}
lock = threading.Lock()


def get_model(tag):
    """Load a model the first time it is needed, then keep it in memory."""
    if tag not in models:
        path = resolve_model_path(tag, None)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Weight file not found: {path}. Put it in the weight folder.")
        model = MX().to(device)
        model.load_state_dict(torch.load(path, map_location=device))
        model.eval()
        models[tag] = model
    return models[tag]


def infer(model, x01):
    """x01: (3,H,W) tensor in [0,1]. Returns the dehazed (3,H,W) tensor in [0,1]."""
    x = Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))(x01).unsqueeze(0)
    h, w = x.shape[2], x.shape[3]
    hs, ws = max(16, (h // 16) * 16), max(16, (w // 16) * 16)
    x = Resize((hs, ws), interpolation=InterpolationMode.BICUBIC, antialias=True)(x)
    out = model(x)[0].squeeze(0)
    out = Resize((h, w), interpolation=InterpolationMode.BICUBIC, antialias=True)(out)
    return torch.clamp(out, 0.0, 1.0)


def auto_levels(img, strength):
    """Stretch each color channel so the darkest and brightest pixels reach full range.
    This lifts the gray veil that thick haze leaves behind. strength: 0 = off, 1 = full."""
    if strength <= 0:
        return img
    flat = img.reshape(3, -1)
    lo = torch.quantile(flat, 0.005, dim=1).view(3, 1, 1)
    hi = torch.quantile(flat, 0.995, dim=1).view(3, 1, 1)
    stretched = ((img - lo) / (hi - lo).clamp(min=1e-3)).clamp(0, 1)
    return (1 - strength) * img + strength * stretched


def run(img, tag, cfg, passes=1, contrast=0.0):
    model = get_model(tag)
    w0, h0 = img.size
    scale = MAX_SIDE / max(w0, h0)
    if scale < 1:
        img = img.resize((round(w0 * scale), round(h0 * scale)), Image.LANCZOS)
    with torch.no_grad():
        original = ToTensor()(img).to(device)
        out = infer(model, original)
        if passes >= 2:  # second pass on the cleaned image to remove leftover haze
            out = infer(model, out)
        out = auto_levels(out.cpu(), contrast).to(device)
        out = apply_color_control(out, original, cfg)
    arr = (out.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype("uint8")
    return Image.fromarray(arr)


@app.route("/")
def index():
    return render_template("index.html", device=device.type)


@app.route("/dehaze", methods=["POST"])
def dehaze_route():
    try:
        file = request.files["image"]
        tag = "bl" if request.form.get("model", "bl").lower() == "bl" else "pre"
        cfg = {
            "saturation": max(float(request.form.get("saturation", 1.0)), 0.0),
            "white_balance": min(max(float(request.form.get("white_balance", 0.0)), 0.0), 1.0),
            "blend": min(max(float(request.form.get("blend", 0.0)), 0.0), 1.0),
            "gamma": max(float(request.form.get("gamma", 1.0)), 0.1),
        }
        img = ImageOps.exif_transpose(Image.open(file.stream)).convert("RGB")
        passes = 2 if request.form.get("passes") == "2" else 1
        contrast = min(max(float(request.form.get("contrast", 0.0)), 0.0), 1.0)
        with lock:  # one image at a time
            result = run(img, tag, cfg, passes, contrast)
        buf = io.BytesIO()
        result.save(buf, format="PNG")
        buf.seek(0)
        return send_file(buf, mimetype="image/png")
    except Exception as e:
        return jsonify(error=str(e)), 500


if __name__ == "__main__":
    print(f"Running on device: {device}")
    app.run(host="127.0.0.1", port=5000, debug=False)
