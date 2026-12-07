"""
run_construction.py
Menjalankan konstruksi S-box (SA permutasi + GA hibrid), menguji hasilnya,
membandingkan dengan AES & S-box44, lalu menyimpan semua hasil ke folder results/.

Pemakaian:
    python run_construction.py               # default (sekitar 10-15 menit)
    python run_construction.py --quick       # uji cepat (~1 menit)
"""
import argparse, json, os, time
from multiprocessing import Pool
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sbox_metrics import (evaluate, print_table, format_sbox, sac_matrix, bic_sac_matrix,
                          bic_nl_matrix, nonlinearity, nonlinearity_all_components, balance, lat, ddt)
from sbox_generator import simulated_annealing, genetic_algorithm
from reference_sboxes import AES_SBOX, SBOX44

OUT = "results"


def _sa_job(args):
    it, seed = args
    return seed, *simulated_annealing(iterations=it, seed=seed)


def save_sbox(name, sbox, extra=None):
    s = [int(v) for v in sbox]
    inv = [0] * 256
    for x, y in enumerate(s):
        inv[y] = x
    data = {"name": name, "sbox": s, "inverse_sbox": inv,
            "sbox_16x16": [s[r * 16:(r + 1) * 16] for r in range(16)]}
    if extra:
        data.update(extra)
    with open(os.path.join(OUT, f"{name}.json"), "w") as f:
        json.dump(data, f, indent=1)
    with open(os.path.join(OUT, f"{name}.txt"), "w") as f:
        f.write(format_sbox(sbox) + "\n")


def detail_report(name, sbox):
    _, counts = balance(sbox)
    L = np.abs(lat(sbox)); L[0, 0] = 0
    D = ddt(sbox)
    lines = [f"===== {name} =====", format_sbox(sbox), "",
             "Balance (nol, satu) per bit: " + ", ".join(f"f{i}={c}" for i, c in enumerate(counts)),
             "NL per bit f0..f7: " + str([int(v) for v in nonlinearity(sbox)]),
             f"NL seluruh 255 komponen (min): {nonlinearity_all_components(sbox)}",
             f"Maks |LAT| = {int(L[1:, 1:].max())}  -> LAP = {L[1:, 1:].max() / 256:.6f}",
             f"Maks DDT   = {int(D[1:].max())}  -> DAP = {D[1:].max() / 256:.6f}",
             f"Fixed point S(x)=x: {int(np.sum(np.asarray(sbox) == np.arange(256)))}, "
             f"opposite fixed point S(x)=~x: {int(np.sum(np.asarray(sbox) == 255 - np.arange(256)))}",
             "", "Matriks SAC (baris = bit input, kolom = bit output):",
             np.array2string(sac_matrix(sbox), precision=5, max_line_width=200),
             "", "Matriks BIC-NL:", np.array2string(bic_nl_matrix(sbox), precision=0, max_line_width=200),
             "", "Matriks BIC-SAC:", np.array2string(bic_sac_matrix(sbox), precision=5, max_line_width=200), ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--sa-iter", type=int, default=200_000)
    ap.add_argument("--sa-seeds", type=int, default=2)
    ap.add_argument("--ga-gen", type=int, default=120)
    ap.add_argument("--ga-pop", type=int, default=60)
    a = ap.parse_args()
    if a.quick:
        a.sa_iter, a.ga_gen, a.ga_pop = 5000, 15, 20
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()

    # ---------- A. SA permutasi (beberapa seed paralel, ambil yang terbaik)
    print(f"[A] Simulated Annealing permutasi: {a.sa_seeds} seed x {a.sa_iter} iterasi")
    with Pool(min(a.sa_seeds, os.cpu_count())) as pool:
        runs = pool.map(_sa_job, [(a.sa_iter, s) for s in range(a.sa_seeds)])
    best_seed, sbox_sa, hist_sa = min(runs, key=lambda r: r[2][-1][2])
    print(f"    seed terbaik = {best_seed}")

    # ---------- B. GA hibrid
    print(f"[B] Genetic Algorithm hibrid: pop {a.ga_pop} x {a.ga_gen} generasi")
    best_ind, hist_ga = genetic_algorithm(pop_size=a.ga_pop, generations=a.ga_gen, seed=0)
    sbox_ga = best_ind.sbox

    # ---------- evaluasi & perbandingan
    res = {"AES": evaluate(AES_SBOX), "S-box44 (paper)": evaluate(SBOX44),
           "SA-permutasi": evaluate(sbox_sa), "GA-hibrid": evaluate(sbox_ga)}
    for k, s in [("AES", AES_SBOX), ("S-box44 (paper)", SBOX44), ("SA-permutasi", sbox_sa), ("GA-hibrid", sbox_ga)]:
        res[k]["NL semua komponen"] = nonlinearity_all_components(s)
    print()
    print_table(res)

    save_sbox("sbox_sa_permutation", sbox_sa, {"method": "Simulated Annealing (permutasi)",
              "seed": best_seed, "iterations": a.sa_iter, "metrics": res["SA-permutasi"]})
    save_sbox("sbox_ga_hybrid", sbox_ga, {"method": "GA hibrid (affine + invers GF(2^8))",
              "polynomial": hex(best_ind.poly), "affine_matrix_rows": [format(r, "08b") for r in best_ind.rows],
              "constant": hex(best_ind.const), "metrics": res["GA-hibrid"]})
    with open(os.path.join(OUT, "comparison.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(os.path.join(OUT, "detail_report.txt"), "w") as f:
        for name, s in [("SA-permutasi", sbox_sa), ("GA-hibrid", sbox_ga), ("AES", AES_SBOX)]:
            f.write(detail_report(name, s) + "\n")
        f.write(f"GA-hibrid: polinomial {hex(best_ind.poly)}, konstanta {hex(best_ind.const)}\n"
                "Matriks affine:\n" + "\n".join(format(r, "08b") for r in best_ind.rows) + "\n")

    # ---------- grafik konvergensi
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    h = np.array(hist_sa)
    ax[0].plot(h[:, 0], h[:, 1], lw=0.8, color="#9aa7b8", label="cost saat ini")
    ax[0].plot(h[:, 0], h[:, 2], lw=1.8, color="#1f5aa6", label="cost terbaik")
    ax[0].set_yscale("log"); ax[0].set_xlabel("Iterasi"); ax[0].set_ylabel("Cost (log)")
    ax[0].set_title("A. Simulated Annealing (permutasi)"); ax[0].legend(frameon=False)
    g = np.array(hist_ga)
    ax[1].plot(g[:, 0], g[:, 2], lw=1, color="#9aa7b8", label="rata-rata populasi")
    ax[1].plot(g[:, 0], g[:, 1], lw=1.8, color="#b0412e", label="terbaik")
    ax[1].set_xlabel("Generasi"); ax[1].set_ylabel("|0.5-SAC| + |0.5-BIC-SAC|")
    ax[1].set_title("B. Genetic Algorithm (hibrid)"); ax[1].legend(frameon=False)
    for x in ax:
        x.spines[["top", "right"]].set_visible(False); x.grid(alpha=0.25)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "convergence.png"), dpi=150)
    print(f"\nSelesai dalam {time.time() - t0:.0f} detik. Hasil di folder '{OUT}/'.")


if __name__ == "__main__":
    main()
