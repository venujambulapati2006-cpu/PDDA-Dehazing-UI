import os
import glob
import argparse
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import torchvision
# pyrefly: ignore [missing-import]
from PIL import Image, ImageOps
from tqdm import tqdm
# pyrefly: ignore [missing-import]
from torchvision.transforms import Compose, ToTensor, Normalize, Resize, InterpolationMode
from res2netmodel.syn_model import MX

DEFAULT_MODEL = 'bl'
DEFAULT_INPUT_FOLDER = './dataset/'

# Starting values used when you pass --natural (tune these by looking at your outputs)
NATURAL_PRESET = {'saturation': 0.8, 'white_balance': 0.0, 'blend': 0.0, 'gamma': 1.3}


def resolve_model_path(model_choice, model_path_arg):
    if model_path_arg:
        candidates = [
            model_path_arg,
            os.path.join('./weight', os.path.basename(model_path_arg)),
            os.path.join('.', os.path.basename(model_path_arg)),
        ]
        for c in candidates:
            if os.path.exists(c):
                return c

    # Based on model choice
    target_name = 'BL.pth' if (model_choice and model_choice.lower() == 'bl') else 'Pre.pth'
    search_paths = [
        os.path.join('./weight', target_name),
        os.path.join('./weight', target_name.lower()),
        os.path.join('.', target_name),
        os.path.join('.', target_name.lower()),
    ]
    for sp in search_paths:
        if os.path.exists(sp):
            return sp

    return os.path.join('./weight', target_name)


# ---------------------------------------------------------------------------
# Natural color control (post-processing, no retraining needed)
# All functions take and return a (3, H, W) tensor with values in [0, 1]
# ---------------------------------------------------------------------------

def gray_world_balance(img, strength):
    """Remove color cast by making the average color of the image neutral gray."""
    if strength <= 0:
        return img
    channel_mean = img.mean(dim=(1, 2), keepdim=True)           # average of R, G, B
    gray_mean = channel_mean.mean()                              # overall average
    gain = gray_mean / (channel_mean + 1e-6)                     # how much to scale each channel
    balanced = torch.clamp(img * gain, 0.0, 1.0)
    return (1 - strength) * img + strength * balanced


def adjust_saturation(img, factor):
    """factor < 1 mutes colors, 1 leaves them alone, > 1 boosts them."""
    if factor == 1.0:
        return img
    weights = torch.tensor([0.299, 0.587, 0.114], device=img.device).view(3, 1, 1)
    gray = (img * weights).sum(dim=0, keepdim=True)              # grayscale version
    out = gray + (img - gray) * factor                           # move toward / away from gray
    return torch.clamp(out, 0.0, 1.0)


def blend_with_input(dehazed, original, amount):
    """Mix a little of the original hazy image back in for a softer, more natural look."""
    if amount <= 0:
        return dehazed
    return (1 - amount) * dehazed + amount * original


def adjust_gamma(img, gamma):
    """gamma > 1 darkens the image, gamma < 1 brightens it, 1 leaves it alone."""
    if gamma == 1.0:
        return img
    return torch.clamp(img, 0.0, 1.0) ** gamma


def apply_color_control(out, original, cfg):
    out = gray_world_balance(out, cfg['white_balance'])
    out = adjust_saturation(out, cfg['saturation'])
    out = adjust_gamma(out, cfg['gamma'])
    out = blend_with_input(out, original, cfg['blend'])
    return torch.clamp(out, 0.0, 1.0)


def dehaze(model, image_path, folder, device, transform, color_cfg):
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")
        haze = transform(img).unsqueeze(0).to(device)
        original = ToTensor()(img).to(device)       # un-normalized copy, used for color control
    h, w = haze.shape[2], haze.shape[3]
    h_scaled = max(16, (h // 16) * 16)
    w_scaled = max(16, (w // 16) * 16)
    haze = Resize((h_scaled, w_scaled), interpolation=InterpolationMode.BICUBIC, antialias=True)(haze)
    out = model(haze)[0].squeeze(0)
    out = Resize((h, w), interpolation=InterpolationMode.BICUBIC, antialias=True)(out)
    out = torch.clamp(out, 0.0, 1.0)
    out = apply_color_control(out, original, color_cfg)
    torchvision.utils.save_image(out, os.path.join(folder, os.path.basename(image_path)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="PDDA Image Dehazing Evaluation")
    parser.add_argument('--model', type=str, choices=['bl', 'pre', 'BL', 'Pre'], default=DEFAULT_MODEL,
                        help="Model type: 'bl' for domain-adapted real-world dehazing (recommended), or 'pre' for synthetic baseline")
    parser.add_argument('--model_path', type=str, default=None, help='Explicit path to model weights (.pth file)')
    parser.add_argument('--input_folder', type=str, default=DEFAULT_INPUT_FOLDER, help='Input folder or image file path')
    parser.add_argument('--output_folder', type=str, default=None, help='Output folder for dehazed images (default: ./outputs/<model_type>)')

    # New: natural color control options
    parser.add_argument('--natural', action='store_true',
                        help='Use the built-in natural color preset (less saturated, balanced colors)')
    parser.add_argument('--saturation', type=float, default=None,
                        help='Color strength: 1.0 = unchanged, below 1.0 = more muted (try 0.8 to 0.95)')
    parser.add_argument('--white_balance', type=float, default=None,
                        help='Gray-world color cast removal from 0.0 (off) to 1.0 (full)')
    parser.add_argument('--blend', type=float, default=None,
                        help='Fraction of the original hazy image mixed back in, 0.0 to 0.5 (try 0.05 to 0.2)')
    parser.add_argument('--gamma', type=float, default=None,
                        help='Brightness curve: 1.0 = unchanged, above 1.0 = darker (try 1.1 to 1.4), below 1.0 = brighter')
    args = parser.parse_args()

    # Work out the color settings: explicit values win, then the preset, then "off"
    color_cfg = {}
    for key, off_value in (('saturation', 1.0), ('white_balance', 0.0), ('blend', 0.0), ('gamma', 1.0)):
        value = getattr(args, key)
        if value is None:
            value = NATURAL_PRESET[key] if args.natural else off_value
        color_cfg[key] = value
    color_cfg['white_balance'] = min(max(color_cfg['white_balance'], 0.0), 1.0)
    color_cfg['blend'] = min(max(color_cfg['blend'], 0.0), 1.0)
    color_cfg['saturation'] = max(color_cfg['saturation'], 0.0)
    color_cfg['gamma'] = max(color_cfg['gamma'], 0.1)
    color_active = (color_cfg['saturation'] != 1.0 or color_cfg['white_balance'] > 0
                    or color_cfg['blend'] > 0 or color_cfg['gamma'] != 1.0)

    # Determine model path
    model_path = resolve_model_path(args.model, args.model_path)
    model_tag = 'BL' if 'bl' in model_path.lower() else 'Pre'

    # Determine output folder (separate folder when color control is on, so old outputs are not overwritten)
    default_folder = f'./outputs/{model_tag}_natural' if color_active else f'./outputs/{model_tag}'
    output_folder = args.output_folder or default_folder

    transform = Compose([
        ToTensor(),
        Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
    ])

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Running on device: {device}")
    if color_active:
        print(f"Color control ON: {color_cfg}")

    model = MX().to(device)

    if os.path.exists(model_path):
        print(f"Loading checkpoint from {model_path} ({model_tag} model)...")
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print("=" * 70)
        print(f"NOTICE: Model weight file '{model_path}' was not found.")
        print("To obtain the official paper weights:")
        print("  1. Download 'Pre.pth' or 'BL.pth' from Baidu Netdisk:")
        print("     https://pan.baidu.com/s/1xO6ddmlDO_iom7uGxACLqA (pwd: 0519)")
        print("  2. Place the downloaded files into the './weight/' folder.")
        print("Running demonstration with initialized Res2Net backbone weights...")
        print("=" * 70)
        backbone_path = './pre_model/res2net101_v1b_26w_4s-0812c246.pth'
        if os.path.exists(backbone_path):
            from NBL import Pre_Res2Net
            from res2netmodel import syn_model
            res2net101 = Pre_Res2Net(syn_model.Bottle2neck, [3, 4, 23, 3], baseWidth=26, scale=4)
            res2net101.load_state_dict(torch.load(backbone_path, map_location='cpu'))
            pretrained_dict = res2net101.state_dict()
            model_dict = model.encoder.state_dict()
            key_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
            model_dict.update(key_dict)
            model.encoder.load_state_dict(model_dict)
            print(f"Loaded {len(key_dict)} backbone weights from {backbone_path}.")

    model.eval()

    os.makedirs(output_folder, exist_ok=True)

    # Image collection (supports single file or folder, case-insensitive)
    images = []
    valid_exts = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
    if os.path.isfile(args.input_folder):
        images = [args.input_folder]
    elif os.path.isdir(args.input_folder):
        for root, _, files in os.walk(args.input_folder):
            for f in files:
                if f.lower().endswith(valid_exts):
                    images.append(os.path.join(root, f))
        images.sort()
    else:
        print(f"Error: Input path '{args.input_folder}' does not exist.")
        exit(1)

    print(f"Found {len(images)} image(s) from {args.input_folder}")
    if not images:
        print(f"No valid images found in {args.input_folder} with extensions {valid_exts}")
        exit(0)

    bar_format = "{l_bar}{bar}| {n_fmt}/{total_fmt} | Elapsed: {elapsed} | Rate: {rate_fmt} items/sec"
    success_count = 0
    with torch.no_grad():
        for image in tqdm(images, bar_format=bar_format, desc=f"Dehazing with {model_tag} 😊 :"):
            try:
                dehaze(model, image, output_folder, device, transform, color_cfg)
                success_count += 1
            except Exception as e:
                print(f"\n[Error processing {image}]: {e}")

    print(f"\nDehazing complete! Successfully processed {success_count}/{len(images)} images. Saved to: {output_folder}")