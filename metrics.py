"""
Compare dehazed outputs against ground-truth (GT) images using PSNR and SSIM.

Needs only numpy and Pillow (already in your venv).

Folder layout it expects:
    ./gt/01_GT.png, ./gt/02_GT.png            <- ground-truth photos
    ./dataset/01_hazy.png, 02_hazy.png ...    <- hazy inputs (used as a baseline row)
    ./outputs/BL/01_hazy.png ...              <- plain BL results
    ./outputs/BL_natural/01_hazy.png ...      <- color-controlled results

Matching rule: the part of the file name before the first underscore decides the pair,
so 01_hazy.png is compared with 01_GT.png. Images without a GT file are skipped.

Do NOT put the GT images inside ./dataset/, because Eval.py would try to dehaze them.

Usage:
    python metrics.py
    python metrics.py --pred_folders ./outputs/BL ./outputs/sat075 ./outputs/gamma12
"""
import os
import csv
import argparse
import numpy as np
from PIL import Image

VALID_EXTS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')


def load_rgb(path, size=None):
    img = Image.open(path).convert('RGB')
    if size is not None and img.size != size:
        img = img.resize(size, Image.BICUBIC)
    return np.asarray(img, dtype=np.float64)


def psnr(a, b):
    """Higher is better. Measures pixel-level error in decibels."""
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float('inf')
    return 10.0 * np.log10(255.0 ** 2 / mse)


def _gaussian_kernel(size=11, sigma=1.5):
    ax = np.arange(size) - (size - 1) / 2.0
    k = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    return k / k.sum()


def _blur_valid(channel, k):
    """Separable Gaussian blur that keeps only the fully-covered region."""
    n = len(k)
    h, w = channel.shape
    tmp = sum(k[i] * channel[i:h - n + 1 + i, :] for i in range(n))
    return sum(k[j] * tmp[:, j:w - n + 1 + j] for j in range(n))


def ssim(a, b):
    """Higher is better (max 1.0). Measures how similar structure and contrast are."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    k = _gaussian_kernel()
    scores = []
    for ch in range(3):
        x, y = a[:, :, ch], b[:, :, ch]
        mu_x, mu_y = _blur_valid(x, k), _blur_valid(y, k)
        var_x = _blur_valid(x * x, k) - mu_x ** 2
        var_y = _blur_valid(y * y, k) - mu_y ** 2
        cov = _blur_valid(x * y, k) - mu_x * mu_y
        num = (2 * mu_x * mu_y + c1) * (2 * cov + c2)
        den = (mu_x ** 2 + mu_y ** 2 + c1) * (var_x + var_y + c2)
        scores.append(np.mean(num / den))
    return float(np.mean(scores))


def list_images(folder):
    if not os.path.isdir(folder):
        return {}
    files = {}
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(VALID_EXTS):
            files[f] = os.path.join(folder, f)
    return files


def key_of(filename):
    return os.path.splitext(filename)[0].split('_')[0].lower()


def find_gt_files(gt_folder):
    gt = {}
    for f, p in list_images(gt_folder).items():
        if 'gt' not in os.path.splitext(f)[0].lower():
            print(f"[ignored] {p}: ground-truth files must have GT in the name, like 01_GT.png")
            continue
        gt[key_of(f)] = p
    return gt


def evaluate_folder(label, folder, gt_map):
    rows = []
    for fname, path in list_images(folder).items():
        key = key_of(fname)
        if key not in gt_map:
            continue
        gt_img = load_rgb(gt_map[key])
        h, w = gt_img.shape[:2]
        pred = load_rgb(path, size=(w, h))
        rows.append((label, fname, psnr(pred, gt_img), ssim(pred, gt_img)))
    return rows


def main():
    parser = argparse.ArgumentParser(description='PSNR and SSIM against ground truth')
    parser.add_argument('--gt_folder', default='./gt', help='Folder with 01_GT.png, 02_GT.png ...')
    parser.add_argument('--hazy_folder', default='./dataset',
                        help='Hazy inputs, shown as a baseline row (set to "" to skip)')
    parser.add_argument('--pred_folders', nargs='+', default=['./outputs/BL', './outputs/BL_natural'],
                        help='One or more folders of dehazed results')
    parser.add_argument('--csv', default='metrics_results.csv', help='Where to save the table')
    args = parser.parse_args()

    gt_map = find_gt_files(args.gt_folder)
    if not gt_map:
        print(f"No ground-truth images found in '{args.gt_folder}'.")
        print("Create that folder and put 01_GT.png and 02_GT.png inside it (GT must be in the name).")
        return

    folders = []
    if args.hazy_folder:
        folders.append(('input (hazy)', args.hazy_folder))
    for p in args.pred_folders:
        folders.append((os.path.basename(os.path.normpath(p)), p))

    all_rows = []
    for label, folder in folders:
        rows = evaluate_folder(label, folder, gt_map)
        if not rows:
            print(f"[skipped] '{folder}': no images matched a GT file (or folder missing)")
            continue
        all_rows.extend(rows)

    if not all_rows:
        return

    print(f"\n{'Method':<22}{'Image':<18}{'PSNR (dB)':>11}{'SSIM':>9}")
    print('-' * 60)
    summary = []
    for label, _ in folders:
        rows = [r for r in all_rows if r[0] == label]
        if not rows:
            continue
        for _, fname, p, s in rows:
            print(f"{label:<22}{fname:<18}{p:>11.2f}{s:>9.4f}")
        mean_p = float(np.mean([r[2] for r in rows]))
        mean_s = float(np.mean([r[3] for r in rows]))
        print(f"{label:<22}{'MEAN':<18}{mean_p:>11.2f}{mean_s:>9.4f}")
        print('-' * 60)
        summary.append((label, 'MEAN', mean_p, mean_s))

    with open(args.csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['method', 'image', 'psnr_db', 'ssim'])
        for row in all_rows + summary:
            writer.writerow([row[0], row[1], f"{row[2]:.4f}", f"{row[3]:.4f}"])
    print(f"Saved table to {args.csv}")


if __name__ == '__main__':
    main()