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

if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("LULUS", n)
