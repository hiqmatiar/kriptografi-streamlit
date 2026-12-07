"""
custom_aes.py
AES-128 dengan S-box kustom (mode CBC dan CTR) + metrik keamanan citra
(Entropi, NPCR, UACI, korelasi, histogram).

Catatan desain:
- S-box dan Inverse S-box dapat diganti lewat parameter `sbox`.
- Key expansion (SubWord) memakai S-box yang sama dengan SubBytes.
- ShiftRows, MixColumns, dan Rcon tetap standar AES (polinomial 0x11B).
- Inti AES divektorisasi dengan numpy (state: N blok x 16 byte), sehingga
  CTR (enkripsi/dekripsi) dan CBC-dekripsi berjalan paralel pada semua blok.
  CBC-enkripsi bersifat sekuensial (blok i butuh ciphertext blok i-1).
"""
import os
import numpy as np

# ------------------------------------------------------------------ tabel dasar
def _xtime(a):
    a = np.asarray(a, dtype=np.uint16)
    a = a << 1
    a = np.where(a & 0x100, a ^ 0x11B, a)
    return (a & 0xFF).astype(np.uint8)

_ALL = np.arange(256, dtype=np.uint8)
MUL2 = _xtime(_ALL)
MUL3 = MUL2 ^ _ALL
MUL4 = _xtime(MUL2)
MUL8 = _xtime(MUL4)
MUL9 = MUL8 ^ _ALL
MUL11 = MUL8 ^ MUL2 ^ _ALL
MUL13 = MUL8 ^ MUL4 ^ _ALL
MUL14 = MUL8 ^ MUL4 ^ MUL2

RCON = [0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36]

# Indeks ShiftRows pada state column-major (byte ke-(4*c + r))
SHIFT_IDX = np.array([(4 * ((c + r) % 4) + r) for c in range(4) for r in range(4)])
INV_SHIFT_IDX = np.empty(16, dtype=int)
INV_SHIFT_IDX[SHIFT_IDX] = np.arange(16)


def inverse_sbox(sbox):
    inv = np.zeros(256, dtype=np.uint8)
    inv[np.asarray(sbox, dtype=np.uint8)] = np.arange(256, dtype=np.uint8)
    return inv


# ------------------------------------------------------------------ AES inti
class AES128:
    def __init__(self, key: bytes, sbox):
        if len(key) != 16:
            raise ValueError("Kunci AES-128 harus tepat 16 byte")
        self.sbox = np.asarray(sbox, dtype=np.uint8)
        if len(set(self.sbox.tolist())) != 256:
            raise ValueError("S-box harus permutasi 0..255 (bijektif)")
        self.inv_sbox = inverse_sbox(self.sbox)
        self.round_keys = self._expand_key(key)  # (11, 16) uint8

    def _expand_key(self, key):
        w = [list(key[4 * i:4 * i + 4]) for i in range(4)]
        for i in range(4, 44):
            t = list(w[i - 1])
            if i % 4 == 0:
                t = t[1:] + t[:1]
                t = [int(self.sbox[b]) for b in t]
                t[0] ^= RCON[i // 4 - 1]
            w.append([w[i - 4][j] ^ t[j] for j in range(4)])
        rk = np.array([sum(w[4 * r:4 * r + 4], []) for r in range(11)], dtype=np.uint8)
        return rk

    @staticmethod
    def _mix(s, inverse=False):
        s = s.reshape(-1, 4, 4)  # (N, kolom, baris)
        a0, a1, a2, a3 = s[:, :, 0], s[:, :, 1], s[:, :, 2], s[:, :, 3]
        if not inverse:
            r0 = MUL2[a0] ^ MUL3[a1] ^ a2 ^ a3
            r1 = a0 ^ MUL2[a1] ^ MUL3[a2] ^ a3
            r2 = a0 ^ a1 ^ MUL2[a2] ^ MUL3[a3]
            r3 = MUL3[a0] ^ a1 ^ a2 ^ MUL2[a3]
        else:
            r0 = MUL14[a0] ^ MUL11[a1] ^ MUL13[a2] ^ MUL9[a3]
            r1 = MUL9[a0] ^ MUL14[a1] ^ MUL11[a2] ^ MUL13[a3]
            r2 = MUL13[a0] ^ MUL9[a1] ^ MUL14[a2] ^ MUL11[a3]
            r3 = MUL11[a0] ^ MUL13[a1] ^ MUL9[a2] ^ MUL14[a3]
        return np.stack([r0, r1, r2, r3], axis=2).reshape(-1, 16)

    def encrypt_blocks(self, blocks):
        """blocks: array (N,16) uint8 -> (N,16) uint8."""
        s = blocks ^ self.round_keys[0]
        for r in range(1, 10):
            s = self.sbox[s]
            s = s[:, SHIFT_IDX]
            s = self._mix(s)
            s = s ^ self.round_keys[r]
        s = self.sbox[s][:, SHIFT_IDX] ^ self.round_keys[10]
        return s

    def decrypt_blocks(self, blocks):
        s = blocks ^ self.round_keys[10]
        for r in range(9, 0, -1):
            s = s[:, INV_SHIFT_IDX]
            s = self.inv_sbox[s]
            s = s ^ self.round_keys[r]
            s = self._mix(s, inverse=True)
        s = self.inv_sbox[s[:, INV_SHIFT_IDX]] ^ self.round_keys[0]
        return s


# ------------------------------------------------------------------ padding & mode
def pkcs7_pad(data: bytes) -> bytes:
    n = 16 - (len(data) % 16)
    return data + bytes([n]) * n


def pkcs7_unpad(data: bytes) -> bytes:
    n = data[-1]
    if not 1 <= n <= 16 or data[-n:] != bytes([n]) * n:
        raise ValueError("Padding tidak valid (kunci/IV salah atau data rusak)")
    return data[:-n]


def _to_blocks(b: bytes):
    return np.frombuffer(b, dtype=np.uint8).reshape(-1, 16)


def cbc_encrypt(aes: AES128, data: bytes, iv: bytes) -> bytes:
    blocks = _to_blocks(pkcs7_pad(data))
    out = np.empty_like(blocks)
    prev = np.frombuffer(iv, dtype=np.uint8).reshape(1, 16)
    for i in range(len(blocks)):
        prev = aes.encrypt_blocks(blocks[i:i + 1] ^ prev)
        out[i] = prev[0]
    return out.tobytes()


def cbc_decrypt(aes: AES128, ct: bytes, iv: bytes) -> bytes:
    blocks = _to_blocks(ct)
    dec = aes.decrypt_blocks(blocks)
    prevs = np.vstack([np.frombuffer(iv, dtype=np.uint8).reshape(1, 16), blocks[:-1]])
    return pkcs7_unpad((dec ^ prevs).tobytes())


def _ctr_keystream(aes: AES128, nonce: bytes, n_blocks: int):
    """Counter block = nonce(8 byte) || counter 64-bit big-endian."""
    ctr = np.zeros((n_blocks, 16), dtype=np.uint8)
    ctr[:, :8] = np.frombuffer(nonce[:8], dtype=np.uint8)
    idx = np.arange(n_blocks, dtype=np.uint64)
    for k in range(8):
        ctr[:, 15 - k] = ((idx >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    return aes.encrypt_blocks(ctr).reshape(-1)


def ctr_crypt(aes: AES128, data: bytes, nonce: bytes) -> bytes:
    """Enkripsi = dekripsi pada CTR. Tanpa padding."""
    n_blocks = (len(data) + 15) // 16
    ks = _ctr_keystream(aes, nonce, n_blocks)[:len(data)]
    return (np.frombuffer(data, dtype=np.uint8) ^ ks).tobytes()


# ------------------------------------------------------------------ API tingkat tinggi
def derive_key(text: str) -> bytes:
    """Ubah teks kunci menjadi 16 byte (hex 32 karakter dipakai apa adanya, selain itu di-hash SHA-256)."""
    import hashlib
    t = text.strip()
    if len(t) == 32:
        try:
            return bytes.fromhex(t)
        except ValueError:
            pass
    return hashlib.sha256(t.encode()).digest()[:16]


def encrypt_image(img: np.ndarray, key: bytes, sbox, mode="CBC", iv=None):
    """
    img: array uint8 (H,W) atau (H,W,C).
    Return: (cipher_bytes, iv_or_nonce). cipher_bytes bisa lebih panjang 1..16 byte (padding CBC).
    """
    aes = AES128(key, sbox)
    data = np.ascontiguousarray(img, dtype=np.uint8).tobytes()
    if mode == "CBC":
        iv = iv or os.urandom(16)
        return cbc_encrypt(aes, data, iv), iv
    elif mode == "CTR":
        iv = iv or os.urandom(8)
        return ctr_crypt(aes, data, iv), iv
    raise ValueError("Mode harus CBC atau CTR")


def decrypt_image(cipher: bytes, shape, key: bytes, sbox, mode, iv) -> np.ndarray:
    aes = AES128(key, sbox)
    if mode == "CBC":
        data = cbc_decrypt(aes, cipher, iv)
    else:
        data = ctr_crypt(aes, cipher, iv)
    return np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()


def cipher_to_image(cipher: bytes, shape) -> np.ndarray:
    """Potong ciphertext ke ukuran citra agar bisa divisualisasikan."""
    n = int(np.prod(shape))
    return np.frombuffer(cipher[:n], dtype=np.uint8).reshape(shape).copy()


# ------------------------------------------------------------------ metrik citra
def entropy(img: np.ndarray) -> float:
    hist = np.bincount(np.asarray(img, dtype=np.uint8).ravel(), minlength=256).astype(float)
    p = hist[hist > 0] / hist.sum()
    return float(-(p * np.log2(p)).sum())


def npcr(c1: np.ndarray, c2: np.ndarray) -> float:
    return float(np.mean(c1 != c2) * 100)


def uaci(c1: np.ndarray, c2: np.ndarray) -> float:
    d = np.abs(c1.astype(np.int16) - c2.astype(np.int16))
    return float(np.mean(d / 255.0) * 100)


def correlation(img2d: np.ndarray, direction="horizontal", n=5000, seed=0) -> float:
    """Koefisien korelasi antar piksel bertetangga (citra 2D / kanal tunggal)."""
    rng = np.random.default_rng(seed)
    h, w = img2d.shape
    if direction == "horizontal":
        ys = rng.integers(0, h, n); xs = rng.integers(0, w - 1, n)
        a, b = img2d[ys, xs], img2d[ys, xs + 1]
    elif direction == "vertical":
        ys = rng.integers(0, h - 1, n); xs = rng.integers(0, w, n)
        a, b = img2d[ys, xs], img2d[ys + 1, xs]
    else:
        ys = rng.integers(0, h - 1, n); xs = rng.integers(0, w - 1, n)
        a, b = img2d[ys, xs], img2d[ys + 1, xs + 1]
    a = a.astype(float); b = b.astype(float)
    if a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def flip_one_pixel(img: np.ndarray, pos=(0, 0)) -> np.ndarray:
    """Ubah nilai satu piksel (semua kanal) sebesar +1 (mod 256)."""
    out = img.copy()
    y, x = pos
    out[y, x] = (out[y, x].astype(np.int16) + 1) % 256
    return out.astype(np.uint8)


def npcr_uaci_pixel_change(img, key, sbox, mode, iv, pos=(0, 0)):
    """NPCR/UACI antara cipher(img) dan cipher(img dengan 1 piksel diubah), kunci & IV sama."""
    c1, _ = encrypt_image(img, key, sbox, mode, iv)
    c2, _ = encrypt_image(flip_one_pixel(img, pos), key, sbox, mode, iv)
    a = np.frombuffer(c1, dtype=np.uint8); b = np.frombuffer(c2, dtype=np.uint8)
    return npcr(a, b), uaci(a, b)


def npcr_uaci_key_change(img, key, sbox, mode, iv):
    """NPCR/UACI antara cipher dengan kunci K dan kunci K dengan 1 bit dibalik."""
    k2 = bytearray(key); k2[0] ^= 0x01
    c1, _ = encrypt_image(img, key, sbox, mode, iv)
    c2, _ = encrypt_image(img, bytes(k2), sbox, mode, iv)
    a = np.frombuffer(c1, dtype=np.uint8); b = np.frombuffer(c2, dtype=np.uint8)
    return npcr(a, b), uaci(a, b)


# ------------------------------------------------------------------ enkripsi teks
def encrypt_text(plaintext: str, key: bytes, sbox, mode="CBC", iv=None):
    """
    Enkripsi string (UTF-8) dengan AES-128 + S-box kustom.
    Return: (ciphertext_bytes, iv_or_nonce). CBC memakai padding PKCS#7, CTR tanpa padding.
    """
    aes = AES128(key, sbox)
    data = plaintext.encode("utf-8")
    if mode == "CBC":
        iv = iv or os.urandom(16)
        return cbc_encrypt(aes, data, iv), iv
    elif mode == "CTR":
        iv = iv or os.urandom(8)
        return ctr_crypt(aes, data, iv), iv
    raise ValueError("Mode harus CBC atau CTR")


def decrypt_text(cipher: bytes, key: bytes, sbox, mode, iv) -> str:
    """
    Dekripsi ke string. Bila kunci salah pada CBC -> ValueError (padding tidak valid);
    pada CTR hasilnya acak, karakter yang tidak valid UTF-8 diganti U+FFFD.
    """
    aes = AES128(key, sbox)
    if mode == "CBC":
        if len(cipher) == 0 or len(cipher) % 16 != 0:
            raise ValueError("Panjang ciphertext CBC harus kelipatan 16 byte")
        data = cbc_decrypt(aes, cipher, iv)
    elif mode == "CTR":
        data = ctr_crypt(aes, cipher, iv)
    else:
        raise ValueError("Mode harus CBC atau CTR")
    return data.decode("utf-8", errors="replace")


def pack_message(iv: bytes, cipher: bytes) -> bytes:
    """Format kirim: IV/nonce || ciphertext (mode tidak disimpan; penerima harus tahu mode)."""
    return iv + cipher


def unpack_message(blob: bytes, mode: str):
    n = 16 if mode == "CBC" else 8
    if len(blob) < n:
        raise ValueError("Data terlalu pendek untuk memuat IV/nonce")
    return blob[:n], blob[n:]


def bit_change_rate(a: bytes, b: bytes) -> float:
    """Persentase bit yang berbeda antara dua ciphertext (dibandingkan pada panjang minimum)."""
    n = min(len(a), len(b))
    x = np.frombuffer(a[:n], dtype=np.uint8) ^ np.frombuffer(b[:n], dtype=np.uint8)
    return float(np.unpackbits(x).mean() * 100)


def text_avalanche(plaintext: str, key: bytes, sbox, mode, iv, byte_pos=0, bit=0):
    """
    Balik 1 bit plaintext (byte ke-byte_pos, bit ke-bit), enkripsi ulang dengan kunci & IV sama.
    Return: (% bit ciphertext yang berubah, % byte ciphertext yang berubah).
    """
    data = bytearray(plaintext.encode("utf-8"))
    byte_pos = min(byte_pos, len(data) - 1)
    data[byte_pos] ^= (1 << bit)
    aes = AES128(key, sbox)
    c1, _ = encrypt_text(plaintext, key, sbox, mode, iv)
    if mode == "CBC":
        c2 = cbc_encrypt(aes, bytes(data), iv)
    else:
        c2 = ctr_crypt(aes, bytes(data), iv)
    a = np.frombuffer(c1, dtype=np.uint8); b = np.frombuffer(c2, dtype=np.uint8)
    n = min(len(a), len(b))
    return bit_change_rate(c1, c2), float(np.mean(a[:n] != b[:n]) * 100)
