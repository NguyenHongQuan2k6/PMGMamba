import argparse, ast, os, random, shutil, sys, time
from multiprocessing import Pool

import cv2
import numpy as np
from PIL import Image

# This script lives in uieb/; the official generate_depth_grad.py is in the repository root.
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GEN = os.path.join(REPO, "generate_depth_grad.py")
EXTS = {".png", ".jpg", ".jpeg", ".bmp"}
SUBS = ["raw", "raw_depth", "raw_grad", "reference"]
_fn = None


def load_process_image():
    """Chỉ chạy phần import và định nghĩa hàm của generate_depth_grad.py, bỏ qua đoạn xử lý cuối file."""
    with open(GEN, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    keep = [n for n in tree.body
            if isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef))]
    ns = {"__name__": "gen_depth_grad"}
    exec(compile(ast.Module(body=keep, type_ignores=[]), GEN, "exec"), ns)
    return ns["process_image"]


def _init():
    global _fn
    cv2.setNumThreads(1)
    _fn = load_process_image()


def _work(job):
    src, d_dst, g_dst = job
    try:
        _, _, depth, grad = _fn(src)
        notes = []
        for name, arr in (("depth", depth), ("grad", grad)):
            if not np.isfinite(arr).all():
                notes.append(name + " co NaN/Inf, da thay bang 0")
        depth = np.nan_to_num(depth, nan=0.0, posinf=1.0, neginf=0.0)
        grad = np.nan_to_num(grad, nan=0.0, posinf=1.0, neginf=0.0)
        ok1 = cv2.imwrite(d_dst, np.clip(depth * 255, 0, 255).round().astype(np.uint8))
        ok2 = cv2.imwrite(g_dst, np.clip(grad * 255, 0, 255).round().astype(np.uint8))
        if not (ok1 and ok2):
            return os.path.basename(src), "error", ["cv2.imwrite that bai"]
        return os.path.basename(src), "ok", notes
    except Exception as e:
        return os.path.basename(src), "error", [repr(e)]


def list_images(d):
    return sorted(f for f in os.listdir(d) if os.path.splitext(f)[1].lower() in EXTS)


def validate(out_dir, splits):
    problems = 0
    sets = {}
    for sp in splits:
        names = {}
        for sub in SUBS:
            d = os.path.join(out_dir, sp, sub)
            names[sub] = set(list_images(d)) if os.path.isdir(d) else set()
        base = names["raw"]
        sets[sp] = base
        print(f"[{sp}] so luong:", {k: len(v) for k, v in names.items()})
        for sub in SUBS:
            if names[sub] != base:
                print(f"  LOI: ten file o '{sub}' khong khop 'raw'")
                problems += 1
        for sub in ("raw_depth", "raw_grad"):
            for n in sorted(names[sub]):
                try:
                    with Image.open(os.path.join(out_dir, sp, sub, n)) as im:
                        im.verify()
                except Exception as e:
                    print("  LOI anh hong:", sub, n, e)
                    problems += 1
    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            common = sets[splits[i]] & sets[splits[j]]
            if common:
                print(f"  LOI: co {len(common)} anh trung giua {splits[i]} va {splits[j]}")
                problems += 1
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw_dir", required=True)
    ap.add_argument("--ref_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_test", type=int, default=90)
    ap.add_argument("--n_val", type=int, default=0, help="so anh valid (0 = khong tao tap valid)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="chay thu: chi lay N anh moi tap")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()

    if os.path.isdir(a.out_dir) and os.listdir(a.out_dir):
        sys.exit(f"Thu muc dau ra '{a.out_dir}' da co noi dung. Doi ten hoac xoa truoc khi chay lai.")

    raw_names, ref_names = list_images(a.raw_dir), list_images(a.ref_dir)
    print("raw:", len(raw_names), "| reference:", len(ref_names))
    if set(raw_names) != set(ref_names):
        sys.exit("Ten file raw va reference khong khop nhau.")

    rng = random.Random(a.seed)
    shuffled = raw_names[:]
    rng.shuffle(shuffled)
    test = sorted(shuffled[:a.n_test])
    val = sorted(shuffled[a.n_test:a.n_test + a.n_val])
    train = sorted(shuffled[a.n_test + a.n_val:])
    if a.limit:
        train, val, test = train[:a.limit], val[:a.limit], test[:a.limit]

    splits = {"train": train, "test": test}
    if a.n_val > 0:
        splits["valid"] = val
    print(f"seed={a.seed} | train={len(train)} | valid={len(val) if a.n_val > 0 else 0} | test={len(test)}")

    for sp, names in splits.items():
        for sub in SUBS:
            os.makedirs(os.path.join(a.out_dir, sp, sub), exist_ok=True)
        for n in names:
            shutil.copy2(os.path.join(a.raw_dir, n), os.path.join(a.out_dir, sp, "raw", n))
            shutil.copy2(os.path.join(a.ref_dir, n), os.path.join(a.out_dir, sp, "reference", n))
        with open(os.path.join(a.out_dir, f"split_{sp}.txt"), "w") as f:
            f.write("\n".join(names))

    jobs = []
    for sp, names in splits.items():
        for n in names:
            jobs.append((os.path.join(a.out_dir, sp, "raw", n),
                         os.path.join(a.out_dir, sp, "raw_depth", n),
                         os.path.join(a.out_dir, sp, "raw_grad", n)))

    t0, errors, warns = time.time(), [], []
    with Pool(a.workers, initializer=_init) as pool:
        for i, (name, status, notes) in enumerate(pool.imap_unordered(_work, jobs, chunksize=4), 1):
            if status == "error":
                errors.append((name, notes))
            elif notes:
                warns.append((name, notes))
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} anh | {time.time() - t0:.0f}s", flush=True)

    print(f"Tao depth/grad xong sau {time.time() - t0:.0f}s | loi: {len(errors)} | canh bao: {len(warns)}")
    for name, notes in errors[:20]:
        print("  LOI:", name, notes)
    for name, notes in warns[:20]:
        print("  CANH BAO:", name, notes)

    problems = validate(a.out_dir, list(splits.keys()))
    if errors or problems:
        sys.exit(f"CO VAN DE: {len(errors)} anh loi, {problems} van de khi kiem tra.")
    print("DATASET OK")


if __name__ == "__main__":
    main()
