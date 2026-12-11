import argparse, os, sys, csv, torch

# Run from anywhere: the official PGMamba code is in the repository root (one level up).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from torch.utils.data import DataLoader
from models.pmgmamba import PMGMamba
from data import test_dataloader
from data.data_load import DeblurDataset
from skimage.metrics import peak_signal_noise_ratio
from pytorch_msssim import ssim

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--data_dir", default="/kaggle/working/UIEB")
ap.add_argument("--split", default="valid", choices=["train", "valid", "test"])
ap.add_argument("--out_csv", default="")
a = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PMGMamba().to(dev)
model.load_state_dict(torch.load(a.ckpt, map_location=dev)["model"])
model.eval()

def tf(x, k, f):
    if f: x = torch.flip(x, dims=[3])
    return torch.rot90(x, k, dims=[2, 3]).contiguous()

def itf(x, k, f):
    x = torch.rot90(x, -k, dims=[2, 3])
    if f: x = torch.flip(x, dims=[3])
    return x

if a.split in ("train", "valid"):
    # The official valid_dataloader reads the test split, so build train/valid loaders directly.
    loader = DataLoader(DeblurDataset(os.path.join(a.data_dir, a.split), is_test=True), batch_size=1)
else:
    loader = test_dataloader(a.data_dir)

rows = []
with torch.no_grad():
    for img, d, g, label, name in loader:
        img, d, g, label = img.to(dev), d.to(dev), g.to(dev), label.to(dev)
        plain = model(img, d, g)
        outs = [itf(model(tf(img, k, f), tf(d, k, f), tf(g, k, f)), k, f)
                for f in (False, True) for k in range(4)]
        tta = torch.stack(outs).mean(0)
        row = {"name": name[0]}
        for key, pred in (("plain", plain), ("tta8", tta)):
            p = torch.clamp(pred, 0, 1)
            row[f"psnr_{key}"] = float(peak_signal_noise_ratio(p.squeeze(0).cpu().numpy(),
                                                               label.squeeze(0).cpu().numpy(), data_range=1))
            row[f"ssim_{key}"] = float(ssim(p, label, data_range=1, size_average=True).item())
        rows.append(row)

for key in ("plain", "tta8"):
    ps = sum(r[f"psnr_{key}"] for r in rows) / len(rows)
    ss = sum(r[f"ssim_{key}"] for r in rows) / len(rows)
    print(f"[{a.split}] {key:5s}  PSNR = {ps:.4f}  SSIM = {ss:.4f}")

if a.out_csv:
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
