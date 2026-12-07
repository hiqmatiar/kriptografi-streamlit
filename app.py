"""
app.py — Streamlit: S-box 8-bit hasil optimasi & enkripsi citra AES-128 (CBC/CTR)
Proyek UAS Kriptografi
Jalankan lokal:  streamlit run app.py
"""
import io
import json
import os
import time

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import sbox_metrics as sm
import custom_aes as ca

BASE = os.path.dirname(os.path.abspath(__file__))
st.set_page_config(page_title="S-Box 8-bit & AES Enkripsi Citra", page_icon="🔐", layout="wide")


# ------------------------------------------------------------------ data
@st.cache_data
def load_data():
    with open(os.path.join(BASE, "sbox_data.json"), encoding="utf-8") as f:
        return json.load(f)


DATA = load_data()
SBOXES = DATA["sboxes"]
NAMES = list(SBOXES)
MAIN = DATA.get("main", NAMES[0])


@st.cache_data
def cached_eval(sbox_tuple):
    return sm.evaluate(list(sbox_tuple))


def parse_user_sbox(text):
    vals = [int(v) for v in text.replace(",", " ").split()]
    if len(vals) != 256:
        raise ValueError(f"Jumlah nilai = {len(vals)}, harus 256")
    if any(v < 0 or v > 255 for v in vals):
        raise ValueError("Nilai harus di rentang 0–255")
    return vals


def table16(values, fmt):
    arr = np.asarray(values).reshape(16, 16)
    cells = [[(f"{v:02X}" if fmt == "Heksadesimal" else str(int(v))) for v in row] for row in arr]
    cols = [f"{c:X}" for c in range(16)]
    idx = [f"{r:X}" for r in range(16)]
    return pd.DataFrame(cells, columns=cols, index=idx)


TARGET = {
    "NL (min)": "112", "SAC": "0.5000", "BIC-NL (min)": "112",
    "BIC-SAC": "0.5000", "LAP": "0.0625 (↓)", "DAP": "0.015625 (↓)",
    "S-value": "0 (↓)", "SV": "16 (↓)",
}


def metrics_frame(names_to_sboxes):
    rows = {}
    for n, s in names_to_sboxes.items():
        m = cached_eval(tuple(int(v) for v in s))
        rows[n] = {
            "Bijektif": "Ya" if m["Bijektif"] else "Tidak",
            "Balance": "Ya" if m["Balance"] else "Tidak",
            "NL (min)": m["NL (min)"],
            "SAC": f"{m['SAC']:.5f}",
            "BIC-NL (min)": m["BIC-NL (min)"],
            "BIC-SAC": f"{m['BIC-SAC']:.5f}",
            "LAP": f"{m['LAP']:.5f}",
            "DAP": f"{m['DAP']:.6f}",
            "S-value": f"{m['S-value']:.5f}",
            "SV": f"{m['SV']:.5f}",
        }
    df = pd.DataFrame(rows).astype(str)
    tgt = {"Bijektif": "Ya", "Balance": "Ya (128:128)", **TARGET}
    df.insert(0, "Target ideal", pd.Series(tgt))
    return df


# ------------------------------------------------------------------ header
st.title("🔐 S-Box 8-bit berbasis Optimasi & Enkripsi Citra AES")
st.caption(
    "Proyek UAS Kriptografi — konstruksi S-box dengan Genetic Algorithm di GF(2⁸) "
    "dan implementasinya pada AES-128 (mode CBC/CTR) untuk enkripsi citra."
)

tab1, tab2, tab3, tab4 = st.tabs(
    ["📋 Matriks S-Box & Inverse", "📊 Evaluasi & Komparasi S-Box",
     "🖼️ Simulasi Enkripsi Citra", "📝 Enkripsi Teks"]
)

# ================================================================== TAB 1
with tab1:
    c1, c2 = st.columns([2, 1])
    with c1:
        sel = st.selectbox("Pilih S-box", NAMES, index=NAMES.index(MAIN), key="t1_sel")
    with c2:
        fmt = st.radio("Format tampilan", ["Heksadesimal", "Desimal"], horizontal=True)
    entry = SBOXES[sel]
    st.info(entry.get("description", ""))

    if "polynomial" in entry:
        st.markdown(
            f"**Parameter konstruksi:** polinomial irreducible `{entry['polynomial']}`, "
            f"konstanta afin `{entry['constant']}`"
        )
        st.markdown("Matriks afin 8×8 (baris 0..7):")
        st.code("\n".join(entry["affine_matrix_rows"]))

    a, b = st.columns(2)
    with a:
        st.subheader("S-Box (16×16)")
        st.caption("Baris = 4 bit atas input, kolom = 4 bit bawah input.")
        st.dataframe(table16(entry["sbox"], fmt), width="stretch")
    with b:
        st.subheader("Inverse S-Box (16×16)")
        st.caption("inv_sbox[sbox[x]] = x")
        st.dataframe(table16(entry["inverse_sbox"], fmt), width="stretch")

    s = np.array(entry["sbox"]); inv = np.array(entry["inverse_sbox"])
    ok_inv = bool(np.all(inv[s] == np.arange(256)))
    st.success(f"Verifikasi inverse: inv_sbox[sbox[x]] = x untuk semua x → {'LULUS' if ok_inv else 'GAGAL'}")

    st.download_button(
        "⬇️ Unduh S-box & Inverse (JSON)",
        data=json.dumps({"name": sel, "sbox": entry["sbox"], "inverse_sbox": entry["inverse_sbox"]}, indent=1),
        file_name=f"sbox_{sel}.json", mime="application/json",
    )

# ================================================================== TAB 2
with tab2:
    st.subheader("Komparasi 8 kriteria S-box")
    chosen = st.multiselect("S-box yang dibandingkan", NAMES, default=NAMES)
    cmp = {n: SBOXES[n]["sbox"] for n in chosen}

    with st.expander("➕ Uji S-box sendiri (tempel 256 angka 0–255)"):
        txt = st.text_area("Pisahkan dengan spasi/koma", height=100, key="user_sbox")
        if txt.strip():
            try:
                cmp["S-box buatan sendiri"] = parse_user_sbox(txt)
            except Exception as e:
                st.error(str(e))

    if cmp:
        with st.spinner("Menghitung metrik..."):
            st.dataframe(metrics_frame(cmp), width="stretch")
        st.caption(
            "NL, BIC-NL: semakin besar semakin baik (ideal 112). SAC, BIC-SAC: ideal 0.5. "
            "LAP, DAP: semakin kecil semakin baik. Fungsi penguji divalidasi terhadap Tabel 19 paper "
            "Alamsyah dkk. (2024) untuk S-box AES dan S-box44."
        )

        st.subheader("Jarak SAC & BIC-SAC terhadap 0.5")
        dev = pd.DataFrame({
            n: {
                "|SAC − 0.5|": abs(cached_eval(tuple(int(v) for v in s))["SAC"] - 0.5),
                "|BIC-SAC − 0.5|": abs(cached_eval(tuple(int(v) for v in s))["BIC-SAC"] - 0.5),
            } for n, s in cmp.items()
        }).T
        st.bar_chart(dev)

        st.subheader("Matriks SAC (8×8)")
        pick = st.selectbox("S-box", list(cmp), key="sac_pick")
        mat = sm.sac_matrix(cmp[pick])
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        im = ax.imshow(mat, cmap="coolwarm", vmin=0.4, vmax=0.6)
        ax.set_xlabel("bit output"); ax.set_ylabel("bit input flip")
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6)
        fig.colorbar(im, ax=ax, fraction=0.046)
        st.pyplot(fig); plt.close(fig)

# ================================================================== TAB 3
with tab3:
    st.subheader("Enkripsi citra dengan AES-128 + S-box kustom")

    left, right = st.columns([1, 1])
    with left:
        src = st.radio("Sumber citra", ["Contoh bawaan", "Unggah sendiri"], horizontal=True)
        img_pil = None
        if src == "Contoh bawaan":
            samples = sorted(os.listdir(os.path.join(BASE, "sample_images")))
            sname = st.selectbox("Citra contoh", samples)
            img_pil = Image.open(os.path.join(BASE, "sample_images", sname))
        else:
            up = st.file_uploader("Unggah citra (PNG/JPG/BMP)", type=["png", "jpg", "jpeg", "bmp"])
            if up is not None:
                img_pil = Image.open(up)
        gray = st.checkbox("Ubah ke grayscale", value=True)
        max_side = st.select_slider("Ukuran maksimum sisi (px) — makin besar makin lama untuk CBC",
                                    options=[64, 128, 256, 384, 512], value=256)
    with right:
        sbox_name = st.selectbox("S-box untuk AES", NAMES, index=NAMES.index(MAIN), key="t3_sbox")
        mode = st.radio("Mode operasi", ["CBC", "CTR"], horizontal=True)
        key_text = st.text_input("Kunci (teks bebas, atau 32 karakter hex = 16 byte)", value="kunci-uas-kriptografi")
        compare_aes = st.checkbox("Bandingkan dengan S-box AES standar", value=True)
        st.caption("Mode ECB sengaja tidak disediakan karena pola citra tetap terlihat.")

    run = st.button("🔒 Enkripsi & Analisis", type="primary", disabled=img_pil is None)

    if run and img_pil is not None:
        im = img_pil.convert("L" if gray else "RGB")
        im.thumbnail((max_side, max_side))
        img = np.array(im, dtype=np.uint8)
        key = ca.derive_key(key_text)
        sbox = SBOXES[sbox_name]["sbox"]

        with st.spinner("Mengenkripsi..."):
            t0 = time.time()
            iv = os.urandom(16 if mode == "CBC" else 8)
            cipher, iv = ca.encrypt_image(img, key, sbox, mode, iv)
            t_enc = time.time() - t0
            enc_img = ca.cipher_to_image(cipher, img.shape)
            dec_img = ca.decrypt_image(cipher, img.shape, key, sbox, mode, iv)
            lossless = bool(np.array_equal(dec_img, img))

        st.session_state["res"] = dict(
            img=img, enc=enc_img, dec=dec_img, cipher=cipher, iv=iv, key=key, mode=mode,
            sbox_name=sbox_name, lossless=lossless, t_enc=t_enc, compare_aes=compare_aes,
            key_text=key_text,
        )

    res = st.session_state.get("res")
    if res:
        img, enc_img, dec_img = res["img"], res["enc"], res["dec"]
        sbox = SBOXES[res["sbox_name"]]["sbox"]
        mode_r, key_r, iv_r = res["mode"], res["key"], res["iv"]

        st.markdown(
            f"**S-box:** {res['sbox_name']} · **Mode:** {mode_r} · "
            f"**Ukuran:** {img.shape[1]}×{img.shape[0]} · **Waktu enkripsi:** {res['t_enc']:.2f} s · "
            f"**IV/Nonce:** `{iv_r.hex()}`"
        )
        if res["lossless"]:
            st.success("Dekripsi berhasil dan identik dengan citra asli (lossless).")
        else:
            st.error("Dekripsi tidak identik dengan citra asli!")

        cA, cB, cC = st.columns(3)
        cA.image(img, caption="Citra asli", width="stretch", clamp=True)
        cB.image(enc_img, caption="Citra terenkripsi", width="stretch", clamp=True)
        cC.image(dec_img, caption="Citra hasil dekripsi", width="stretch", clamp=True)

        # ----- histogram
        st.subheader("Histogram")
        def hist_fig(arr, title):
            fig, ax = plt.subplots(figsize=(5, 2.8))
            if arr.ndim == 2:
                ax.hist(arr.ravel(), bins=256, range=(0, 255), color="gray")
            else:
                for ch, col in enumerate(["red", "green", "blue"]):
                    ax.hist(arr[..., ch].ravel(), bins=256, range=(0, 255), color=col, alpha=0.5)
            ax.set_title(title); ax.set_xlabel("intensitas"); ax.set_ylabel("frekuensi")
            fig.tight_layout()
            return fig
        h1, h2 = st.columns(2)
        f1 = hist_fig(img, "Histogram citra asli"); h1.pyplot(f1); plt.close(f1)
        f2 = hist_fig(enc_img, "Histogram citra terenkripsi"); h2.pyplot(f2); plt.close(f2)

        # ----- metrik
        st.subheader("Metrik keamanan citra")
        h, w = img.shape[:2]
        pos_opt = st.selectbox(
            "Posisi piksel yang diubah untuk uji NPCR/UACI",
            ["Pojok kiri atas (0,0)", "Tengah", "Dekat akhir", "Rata-rata 5 posisi acak"],
        )
        def positions():
            if pos_opt.startswith("Pojok"):
                return [(0, 0)]
            if pos_opt == "Tengah":
                return [(h // 2, w // 2)]
            if pos_opt == "Dekat akhir":
                return [(h - 1, w - 1)]
            rng = np.random.default_rng(1)
            return [(int(rng.integers(0, h)), int(rng.integers(0, w))) for _ in range(5)]

        def analyze(sbox_vals, label):
            with st.spinner(f"Menghitung metrik ({label})..."):
                if label == res["sbox_name"]:
                    enc_l = enc_img; cipher_l = res["cipher"]; iv_l = iv_r
                else:
                    cipher_l, iv_l = ca.encrypt_image(img, key_r, sbox_vals, mode_r, iv_r)
                    enc_l = ca.cipher_to_image(cipher_l, img.shape)
                vals = [ca.npcr_uaci_pixel_change(img, key_r, sbox_vals, mode_r, iv_l, p) for p in positions()]
                npcr_p = float(np.mean([v[0] for v in vals])); uaci_p = float(np.mean([v[1] for v in vals]))
                npcr_k, uaci_k = ca.npcr_uaci_key_change(img, key_r, sbox_vals, mode_r, iv_l)
                g_orig = img if img.ndim == 2 else img[..., 0]
                g_enc = enc_l if enc_l.ndim == 2 else enc_l[..., 0]
                return {
                    "Entropi asli": ca.entropy(img),
                    "Entropi terenkripsi": ca.entropy(enc_l),
                    "NPCR ubah 1 piksel (%)": npcr_p,
                    "UACI ubah 1 piksel (%)": uaci_p,
                    "NPCR ubah 1 bit kunci (%)": npcr_k,
                    "UACI ubah 1 bit kunci (%)": uaci_k,
                    "Korelasi horizontal (asli)": ca.correlation(g_orig, "horizontal"),
                    "Korelasi horizontal (enkripsi)": ca.correlation(g_enc, "horizontal"),
                    "Korelasi vertikal (enkripsi)": ca.correlation(g_enc, "vertical"),
                }

        rows = {res["sbox_name"]: analyze(sbox, res["sbox_name"])}
        if res["compare_aes"] and res["sbox_name"] != "AES":
            rows["AES"] = analyze(SBOXES["AES"]["sbox"], "AES")
        dfm = pd.DataFrame(rows)
        ideal = pd.Series({
            "Entropi asli": "—", "Entropi terenkripsi": "≈ 8.0",
            "NPCR ubah 1 piksel (%)": "≈ 99.6", "UACI ubah 1 piksel (%)": "≈ 33.46",
            "NPCR ubah 1 bit kunci (%)": "≈ 99.6", "UACI ubah 1 bit kunci (%)": "≈ 33.46",
            "Korelasi horizontal (asli)": "—", "Korelasi horizontal (enkripsi)": "≈ 0",
            "Korelasi vertikal (enkripsi)": "≈ 0",
        })
        dfm.insert(0, "Target ideal", ideal)
        st.dataframe(dfm.style.format({c: "{:.4f}" for c in rows}), width="stretch")

        st.info(
            "**Catatan membaca NPCR/UACI.** Pada **CBC**, mengubah piksel awal merambat ke seluruh blok "
            "sesudahnya (NPCR ≈ 99.6%, UACI ≈ 33.4%), sedangkan piksel di tengah/akhir hanya memengaruhi "
            "blok sesudahnya, sehingga nilainya lebih kecil. Pada **CTR** (stream cipher), mengubah 1 piksel "
            "hanya mengubah 1 byte ciphertext, sehingga NPCR/UACI ubah-piksel ≈ 0 — ini sifat mode, bukan "
            "kelemahan S-box. Uji **ubah 1 bit kunci** valid untuk kedua mode."
        )

        # ----- uji kunci salah
        with st.expander("🔑 Coba dekripsi dengan kunci yang salah"):
            wrong = st.text_input("Kunci salah", value="kunci-salah")
            if st.button("Dekripsi dengan kunci ini"):
                try:
                    bad = ca.decrypt_image(res["cipher"], img.shape, ca.derive_key(wrong), sbox, mode_r, iv_r)
                    st.image(bad, caption="Hasil dekripsi dengan kunci salah", width=256, clamp=True)
                except ValueError as e:
                    st.warning(f"Dekripsi ditolak: {e}")

        # ----- unduhan
        buf = io.BytesIO(); Image.fromarray(enc_img).save(buf, format="PNG")
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Unduh citra terenkripsi (PNG)", buf.getvalue(), "terenkripsi.png", "image/png")
        d2.download_button("⬇️ Unduh ciphertext lengkap (BIN)", res["cipher"], "ciphertext.bin")

# ================================================================== TAB 4
with tab4:
    st.subheader("Enkripsi & dekripsi teks dengan AES-128 + S-box kustom")
    st.caption("Teks di-encode UTF-8 lalu dienkripsi. CBC memakai padding PKCS#7; CTR tanpa padding. "
               "Keluaran dikirim sebagai IV/nonce + ciphertext (hex atau Base64).")

    cfg1, cfg2, cfg3 = st.columns(3)
    t_sbox = cfg1.selectbox("S-box untuk AES", NAMES, index=NAMES.index(MAIN), key="t4_sbox")
    t_mode = cfg2.radio("Mode operasi", ["CBC", "CTR"], horizontal=True, key="t4_mode")
    t_key = cfg3.text_input("Kunci (teks bebas, atau 32 karakter hex)", value="kunci-uas-kriptografi", key="t4_key")
    t_sb = SBOXES[t_sbox]["sbox"]

    enc_col, dec_col = st.columns(2)

    # ---------------- enkripsi
    with enc_col:
        st.markdown("#### 🔒 Enkripsi")
        plain = st.text_area("Plaintext", value="Halo, ini pesan rahasia untuk UAS Kriptografi!",
                             height=140, key="t4_plain")
        if st.button("Enkripsi teks", type="primary", key="t4_enc_btn", disabled=not plain):
            k = ca.derive_key(t_key)
            iv0 = os.urandom(16 if t_mode == "CBC" else 8)
            ct, iv0 = ca.encrypt_text(plain, k, t_sb, t_mode, iv0)
            st.session_state["t4_res"] = dict(
                plain=plain, ct=ct, iv=iv0, mode=t_mode, sbox=t_sbox, key=k,
            )
            import base64 as _b64   # isi otomatis kotak dekripsi dengan paket terbaru
            st.session_state["t4_pkg"] = _b64.b64encode(ca.pack_message(iv0, ct)).decode()

        r4 = st.session_state.get("t4_res")
        if r4:
            blob = ca.pack_message(r4["iv"], r4["ct"])
            st.markdown(f"**Mode:** {r4['mode']} · **S-box:** {r4['sbox']} · "
                        f"**Panjang plaintext:** {len(r4['plain'].encode('utf-8'))} byte · "
                        f"**Panjang ciphertext:** {len(r4['ct'])} byte")
            st.markdown("**IV / Nonce (hex):**"); st.code(r4["iv"].hex())
            st.markdown("**Ciphertext (hex):**"); st.code(r4["ct"].hex())
            st.markdown("**Paket Base64 (IV + ciphertext) — salin ini untuk didekripsi:**")
            import base64
            st.code(base64.b64encode(blob).decode())

    # ---------------- dekripsi
    with dec_col:
        st.markdown("#### 🔓 Dekripsi")
        import base64
        pkg = st.text_area("Paket Base64 (IV + ciphertext)", height=140, key="t4_pkg")
        dec_key = st.text_input("Kunci untuk dekripsi", value=t_key, key="t4_dec_key")
        if st.button("Dekripsi teks", key="t4_dec_btn", disabled=not pkg.strip()):
            try:
                blob = base64.b64decode(pkg.strip(), validate=True)
                iv_d, ct_d = ca.unpack_message(blob, t_mode)
                out = ca.decrypt_text(ct_d, ca.derive_key(dec_key), t_sb, t_mode, iv_d)
                st.success("Dekripsi selesai.")
                st.text_area("Hasil dekripsi", value=out, height=140, key="t4_out")
                if ca.derive_key(dec_key) != ca.derive_key(t_key) and t_mode == "CTR":
                    st.warning("Kunci berbeda dari yang dipakai untuk enkripsi. Pada CTR tidak ada "
                               "pemeriksaan padding, jadi hasilnya berupa teks acak.")
            except ValueError as e:
                st.error(f"Dekripsi gagal: {e}")
            except Exception:
                st.error("Paket bukan Base64 yang valid.")

    # ---------------- analisis
    r4 = st.session_state.get("t4_res")
    if r4:
        st.divider()
        st.markdown("#### 📈 Analisis ciphertext")
        sbox_r = SBOXES[r4["sbox"]]["sbox"]
        raw = r4["plain"].encode("utf-8")
        ct_arr = np.frombuffer(r4["ct"], dtype=np.uint8)

        ok = ca.decrypt_text(r4["ct"], r4["key"], sbox_r, r4["mode"], r4["iv"]) == r4["plain"]
        (st.success if ok else st.error)(
            "Round-trip enkripsi → dekripsi identik dengan plaintext." if ok
            else "Round-trip GAGAL: hasil dekripsi berbeda dari plaintext.")

        m1, m2, m3 = st.columns(3)
        m1.metric("Entropi plaintext (bit/byte)", f"{ca.entropy(np.frombuffer(raw, dtype=np.uint8)):.4f}")
        m2.metric("Entropi ciphertext (bit/byte)", f"{ca.entropy(ct_arr):.4f}")
        bit_pos = m3.slider("Bit yang dibalik pada byte pertama", 0, 7, 0, key="t4_bit")
        bits_pct, bytes_pct = ca.text_avalanche(r4["plain"], r4["key"], sbox_r, r4["mode"], r4["iv"], 0, bit_pos)
        a1, a2 = st.columns(2)
        a1.metric("Bit ciphertext berubah (ideal ≈ 50%)", f"{bits_pct:.2f}%")
        a2.metric("Byte ciphertext berubah (ideal ≈ 99.6%)", f"{bytes_pct:.2f}%")
        st.caption("Entropi pada teks pendek tidak akan mendekati 8.0 karena jumlah sampel kecil; "
                   "gunakan teks lebih dari beberapa ratus byte untuk melihat kecenderungannya. "
                   "Uji avalanche membalik 1 bit plaintext dengan kunci & IV tetap. Pada CBC perubahan "
                   "di byte awal merambat ke seluruh blok sesudahnya, sedangkan pada CTR hanya 1 byte "
                   "ciphertext yang berubah (sifat stream cipher, bukan kelemahan S-box).")

        fig, ax = plt.subplots(figsize=(6, 2.6))
        ax.hist(ct_arr, bins=64, range=(0, 255), color="gray")
        ax.set_title("Histogram byte ciphertext"); ax.set_xlabel("nilai byte"); ax.set_ylabel("frekuensi")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)

st.divider()
st.caption("Kode: sbox_generator (sbox_generator.py), sbox_metrics.py, custom_aes.py. "
           "Implementasi AES divalidasi dengan vektor uji FIPS-197.")
