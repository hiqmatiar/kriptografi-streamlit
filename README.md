# Proyek UAS Kriptografi — S-Box 8-bit (Optimasi) & Enkripsi Citra AES

| File | Isi |
|---|---|
| `app.py` | Aplikasi Streamlit (3 tab: S-box & inverse, evaluasi/komparasi, simulasi enkripsi citra) |
| `sbox_metrics.py` | Penguji S-box: Bijektif, Balance, NL, SAC, BIC-NL, BIC-SAC, LAP, DAP, S-value, SV |
| `evaluator.py` | Penguji mandiri (FWHT) sebagai pembanding silang `sbox_metrics.py`; hasilnya identik |
| `gf_affine.py`, `reference_sboxes.py` | Aritmetika GF(2^8), transformasi afin, S-box AES & S-box44 |
| `sbox_generator.py`, `run_construction.py` | SA-permutasi dan GA-hibrid (konstruksi S-box) |
| `custom_aes.py` | AES-128 dengan S-box kustom, mode CBC/CTR, metrik citra (Entropi, NPCR, UACI, korelasi) |
| `sbox_data.json` | S-box + inverse + metrik (GA-hibrid, SA-permutasi, AES, S-box44) |
| `run_image_experiments.py` | Eksperimen enkripsi citra (4 S-box x CBC/CTR x citra uji) -> `results/image_metrics.csv/.md` |
| `test_project.py` | Tes otomatis (FIPS-197, metrik vs paper, bijektif/inverse, roundtrip CBC/CTR) |
| `sample_images/` | Citra uji bawaan |
| `results/` | Keluaran konstruksi S-box (tabel, laporan detail, grafik konvergensi) |

## Jalankan lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deploy ke Streamlit Community Cloud
1. Buat repo GitHub, unggah seluruh isi folder ini (root repo = folder ini).
2. Buka https://share.streamlit.io → *New app* → pilih repo & branch.
3. *Main file path*: `app.py` → Deploy.

## Validasi
- `custom_aes.py` dengan S-box AES cocok dengan vektor uji FIPS-197 (Appendix B dan C.1).
- Enkripsi → dekripsi citra (CBC dan CTR) identik dengan citra asli.

## Tes & eksperimen
```bash
python test_project.py                 # tes otomatis
python run_image_experiments.py        # tabel metrik citra untuk laporan
```
