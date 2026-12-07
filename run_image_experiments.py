"""
run_image_experiments.py
Eksperimen enkripsi citra AES-128 dengan S-box kustom vs S-box AES standar.
Metrik: entropi, NPCR/UACI (ubah 1 piksel & 1 bit kunci), korelasi horizontal/vertikal/diagonal.
Keluaran: results/image_metrics.csv, results/image_metrics.md, results/image_cipher_*.png

Pemakaian: python run_image_experiments.py [--size 128]
"""
import argparse, json, os
import numpy as np
import pandas as pd
from PIL import Image
import custom_aes as ca

BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "results")
os.makedirs(OUT, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=128, help="sisi maksimum citra (px)")
args = ap.parse_args()

SB = json.load(open(os.path.join(BASE, "sbox_data.json")))["sboxes"]
KEY = ca.derive_key("kunci-uas-kriptografi")
IV = {"CBC": bytes(range(16)), "CTR": bytes(range(8))}   # tetap agar hasil reproducible
sdir = os.path.join(BASE, "sample_images")

rows = []
for fn in sorted(os.listdir(sdir)):
    im = Image.open(os.path.join(sdir, fn)).convert("L")
    im.thumbnail((args.size, args.size))
    img = np.array(im, dtype=np.uint8)
    for sname in ("GA-hibrid", "SA-permutasi", "AES", "S-box44"):
        for mode in ("CBC", "CTR"):
            s = SB[sname]["sbox"]
            c, iv = ca.encrypt_image(img, KEY, s, mode, IV[mode])
            enc = ca.cipher_to_image(c, img.shape)
            lossless = bool(np.array_equal(ca.decrypt_image(c, img.shape, KEY, s, mode, iv), img))
            npcr_p, uaci_p = ca.npcr_uaci_pixel_change(img, KEY, s, mode, iv, (0, 0))
            npcr_k, uaci_k = ca.npcr_uaci_key_change(img, KEY, s, mode, iv)
            rows.append({
                "Citra": fn, "S-box": sname, "Mode": mode, "Lossless": lossless,
                "Entropi asli": ca.entropy(img), "Entropi enkripsi": ca.entropy(enc),
                "NPCR piksel (%)": npcr_p, "UACI piksel (%)": uaci_p,
                "NPCR kunci (%)": npcr_k, "UACI kunci (%)": uaci_k,
                "Korelasi H": ca.correlation(enc, "horizontal"),
                "Korelasi V": ca.correlation(enc, "vertical"),
                "Korelasi D": ca.correlation(enc, "diagonal"),
            })
            if sname == "GA-hibrid":
                Image.fromarray(enc).save(os.path.join(OUT, f"image_cipher_{os.path.splitext(fn)[0]}_{mode}.png"))
    print("selesai:", fn, img.shape)

df = pd.DataFrame(rows)
df.to_csv(os.path.join(OUT, "image_metrics.csv"), index=False)
with open(os.path.join(OUT, "image_metrics.md"), "w", encoding="utf-8") as f:
    f.write(df.round(4).to_markdown(index=False))
print(df.round(4).to_string(index=False))
