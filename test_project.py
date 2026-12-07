"""Tes otomatis: jalankan dengan  python -m pytest -q  (atau  python test_project.py)."""
import json, os
import numpy as np
import custom_aes as ca
import sbox_metrics as sm
from reference_sboxes import AES_SBOX, SBOX44, SBOX44_PAPER_ROW0

BASE = os.path.dirname(os.path.abspath(__file__))
SB = json.load(open(os.path.join(BASE, "sbox_data.json")))["sboxes"]


def test_aes_sbox_standar():
    assert [int(v) for v in AES_SBOX[:4]] == [0x63, 0x7C, 0x77, 0x7B]

def test_sbox44_cocok_paper():
    assert [int(v) for v in SBOX44[:16]] == SBOX44_PAPER_ROW0

def test_fips197_appendix_c1():
    aes = ca.AES128(bytes(range(16)), AES_SBOX)
    pt = np.frombuffer(bytes.fromhex("00112233445566778899aabbccddeeff"), dtype=np.uint8).reshape(1, 16)
    assert aes.encrypt_blocks(pt).tobytes().hex() == "69c4e0d86a7b0430d8cdb78070b4c55a"

def test_metrik_aes_sesuai_tabel19_paper():
    m = sm.evaluate(AES_SBOX)
    assert m["NL (min)"] == 112 and m["BIC-NL (min)"] == 112
    assert abs(m["SAC"] - 0.50488) < 1e-5 and abs(m["BIC-SAC"] - 0.50460) < 1e-5
    assert m["LAP"] == 0.0625 and m["DAP"] == 0.015625

def test_semua_sbox_bijektif_dan_inverse():
    for e in SB.values():
        s, inv = np.array(e["sbox"]), np.array(e["inverse_sbox"])
        assert sm.is_bijective(s) and sm.balance(s)[0]
        assert np.all(inv[s] == np.arange(256))

def test_sbox_utama_ga_memenuhi_target():
    m = sm.evaluate(SB["GA-hibrid"]["sbox"])
    assert m["NL (min)"] == 112 and m["BIC-NL (min)"] == 112
    assert m["LAP"] == 0.0625 and m["DAP"] == 0.015625
    assert abs(m["SAC"] - 0.5) < 1e-3

def test_roundtrip_citra_cbc_ctr_semua_sbox():
    img = np.random.default_rng(1).integers(0, 256, (33, 17, 3), dtype=np.uint8)  # ukuran tidak kelipatan 16
    key = b"0123456789abcdef"
    for e in SB.values():
        for mode in ("CBC", "CTR"):
            c, iv = ca.encrypt_image(img, key, e["sbox"], mode)
            assert np.array_equal(ca.decrypt_image(c, img.shape, key, e["sbox"], mode, iv), img)

def test_kunci_salah_tidak_menghasilkan_citra_asli():
    img = np.random.default_rng(2).integers(0, 256, (32, 32), dtype=np.uint8)
    s = SB["GA-hibrid"]["sbox"]
    c, iv = ca.encrypt_image(img, b"A" * 16, s, "CTR")
    bad = ca.decrypt_image(c, img.shape, b"B" * 16, s, "CTR", iv)
    assert not np.array_equal(bad, img)

def test_evaluator_py_sama_dengan_sbox_metrics():
    import evaluator as ev
    from reference_sboxes import SBOX44
    for s in (AES_SBOX, SBOX44, SB["GA-hibrid"]["sbox"], SB["SA-permutasi"]["sbox"]):
        a, b = ev.evaluate_sbox(list(map(int, s))), sm.evaluate(s)
        assert a["NL"] == b["NL (min)"] and a["BIC-NL"] == b["BIC-NL (min)"]
        assert abs(a["SAC"] - b["SAC"]) < 1e-5 and abs(a["BIC-SAC"] - b["BIC-SAC"]) < 1e-5
        assert abs(a["LAP"] - b["LAP"]) < 1e-5 and abs(a["DAP"] - b["DAP"]) < 1e-6
        assert abs(a["SV"] - b["SV"]) < 1e-5

def test_sbox44_nl_112_sesuai_paper():
    from reference_sboxes import SBOX44
    m = sm.evaluate(SBOX44)
    assert m["NL (min)"] == 112 and m["LAP"] == 0.0625 and abs(m["SAC"] - 0.50073) < 1e-5

def test_roundtrip_teks_cbc_ctr_semua_sbox():
    key = ca.derive_key("kunci-uji")
    for text in ["", "a", "Halo dunia!", "Teks Unicode: é ñ 日本語 🔐", "x" * 1000]:
        if text == "":
            continue
        for e in SB.values():
            for mode in ("CBC", "CTR"):
                ct, iv = ca.encrypt_text(text, key, e["sbox"], mode)
                assert ca.decrypt_text(ct, key, e["sbox"], mode, iv) == text

def test_cbc_vektor_nist_sp800_38a():
    # NIST SP 800-38A F.2.1 (CBC-AES128), blok pertama, dengan S-box AES standar
    key = bytes.fromhex("2b7e151628aed2a6abf7158809cf4f3c")
    iv = bytes.fromhex("000102030405060708090a0b0c0d0e0f")
    pt = bytes.fromhex("6bc1bee22e409f96e93d7e117393172a")
    ct = ca.cbc_encrypt(ca.AES128(key, AES_SBOX), pt, iv)
    assert ct[:16].hex() == "7649abac8119b246cee98e9b12e9197d"

def test_teks_kunci_salah_cbc_ditolak_atau_beda():
    key = ca.derive_key("benar"); bad = ca.derive_key("salah")
    s = SB["GA-hibrid"]["sbox"]
    ct, iv = ca.encrypt_text("rahasia", key, s, "CBC")
    try:
        assert ca.decrypt_text(ct, bad, s, "CBC", iv) != "rahasia"
    except ValueError:
        pass

def test_teks_avalanche_cbc_sekitar_50_persen():
    key = ca.derive_key("k"); s = SB["GA-hibrid"]["sbox"]
    iv = bytes(range(16))
    bits, _ = ca.text_avalanche("pesan uji avalanche pada AES-CBC dengan S-box kustom", key, s, "CBC", iv, 0, 0)
    assert 40 < bits < 60


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("LULUS", n)
