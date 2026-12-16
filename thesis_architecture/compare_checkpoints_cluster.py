r"""
compare_checkpoints.py
=======================
Vergleicht zwei Start-konditionierte Checkpoints auf dem val-Split von
ergodic_dataset_improved_final.db: fuer jede Zieldichte werden n_samples
Trajektorien erzeugt (gleiche Partikelwolke + Startpunkt fuer beide
Checkpoints), auf die B-Spline-Kurve gerendert und der ergodische
Fourier-Fehler (K=10, dieselbe Formel wie der Solver) gegen die Zieldichte
gemessen. Niedriger ist besser.
"""
import sys, json, sqlite3, os
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

sys.path.insert(0, '/home/stud_schonfeld/Master_thesis/thesis_architecture')
sys.path.insert(0, '/home/stud_schonfeld/Master_thesis/thesis_architecture/ergodic_dataset_generator')

from model_zoo import load_model, generate
from shape_library import pdf_on_grid
from ergodic_energy_torch import make_k_grid, target_coeffs_from_grid, coeffs_from_points
from obstacles import bspline_basis_matrix
from flow_matching_runner_start import sample_particles

DB = '/home/stud_schonfeld/Master_thesis/thesis_architecture/ergodic_dataset_generator/ergodic_dataset_improved_final.db'
OLD_CKPT = '/home/stud_schonfeld/Master_thesis/thesis_architecture/checkpoints/cond_particles_crossattn_flow_matching_particle_ergodic_date_08_26_04h30min_nxi25_D384_N256_C75_flip0.0_START_FLAT400_L500_ERGLOSS-SINKHORN-w1300-blur0.05-tp2_final.pt'
NEW_CKPT = '/home/stud_schonfeld/Master_thesis/thesis_architecture/checkpoints/cond_particles_crossattn_flow_matching_particle_ergodic_date_10_07_21h32min_nxi25_D384_N256_C5_flip0.0_START_FLAT1200_FTSHORT15x200_ERGLOSS-SINKHORN-w1300-blur0.05-tp2_final.pt'
VIZ_DIR = '/home/stud_schonfeld/Master_thesis/thesis_architecture/compare_viz'
N_VIZ = 6

N_SAMPLES = 3
STEPS = 100
K = 10
GRID_RES = 128
DEVICE = 'cuda'


def main():
    device = torch.device(DEVICE)
    print("Lade Checkpoints...")
    model_old, kind_old, meta_old = load_model(OLD_CKPT, device)
    model_new, kind_new, meta_new = load_model(NEW_CKPT, device)
    print(f"  alt : start_cond={meta_old['start_cond']} length_cond={meta_old['length_cond']}")
    print(f"  neu : start_cond={meta_new['start_cond']} length_cond={meta_new['length_cond']}")

    con = sqlite3.connect(DB)
    cur = con.cursor()
    cur.execute("SELECT shape_name, density_params, x0 FROM ergodic_pairs WHERE split='val'")
    rows = cur.fetchall()
    print(f"  {len(rows)} val-Zieldichten")

    k_idx, Lambda = make_k_grid(K)
    k_idx_t = torch.from_numpy(k_idx).float().to(device)
    Lambda_t = torch.from_numpy(Lambda).float().to(device)
    basis = torch.from_numpy(bspline_basis_matrix(25, 256, 5)).float().to(device)

    rng = np.random.default_rng(0)

    def err_for(model, kind, meta, particles, start):
        cps, _ = generate(model, kind, particles, N_SAMPLES, meta, STEPS, device, seed=0, start=start)
        curve = torch.einsum('ti,bid->btd', basis, cps.float())
        c = coeffs_from_points(curve, k_idx_t)
        diff = c - phi_k.unsqueeze(0)
        e = 0.5 * (Lambda_t * diff.pow(2)).sum(dim=-1)
        return e.mean().item(), cps

    os.makedirs(VIZ_DIR, exist_ok=True)
    _inferno = plt.colormaps['inferno'](np.linspace(0.0, 1.0, 256))
    for ii in range(40):
        t = ii / 40
        _inferno[ii] = (1 - t) * np.array([1, 1, 1, 1]) + t * _inferno[40]
    WHITE_INFERNO = mcolors.LinearSegmentedColormap.from_list('wi', _inferno)

    def draw(d_map, cps_old, cps_new, start, path):
        fig, ax = plt.subplots(figsize=(4, 4), dpi=110, facecolor='white')
        ax.imshow(d_map, origin='lower', extent=[0, 1, 0, 1], cmap=WHITE_INFERNO,
                  vmin=0, vmax=1, alpha=0.55, zorder=0)
        curve_old = (basis.cpu() @ cps_old[0].cpu()).numpy()
        curve_new = (basis.cpu() @ cps_new[0].cpu()).numpy()
        ax.plot(curve_old[:, 0], curve_old[:, 1], color='#1565C0', lw=2.2, alpha=0.9, label='old (L500)')
        ax.plot(curve_new[:, 0], curve_new[:, 1], color='#00C853', lw=2.2, alpha=0.95, label='new (FTSHORT 200ep)')
        ax.scatter([start[0]], [start[1]], color='white', edgecolors='black', marker='*', s=100, zorder=5)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_xticks([]); ax.set_yticks([])
        ax.legend(loc='upper right', fontsize=7)
        fig.tight_layout(pad=0.2)
        fig.savefig(path, facecolor='white')
        plt.close(fig)

    results = []
    for i, (name, dp_str, x0_str) in enumerate(rows):
        shape_def = json.loads(dp_str)
        x0 = json.loads(x0_str)

        d_map, _, _ = pdf_on_grid(shape_def, resolution=GRID_RES)
        phi_k = target_coeffs_from_grid(
            torch.from_numpy(np.asarray(d_map)).float().to(device), k_idx_t)

        grid_t = torch.from_numpy(np.asarray(d_map)).float().unsqueeze(0)
        idx_t = torch.tensor([0], dtype=torch.long)
        particles = sample_particles(grid_t, idx_t, 256, device='cpu', mode='uniform')[0]
        start_t = torch.tensor(x0, dtype=torch.float32)

        e_old, cps_old = err_for(model_old, kind_old, meta_old, particles, start_t)
        e_new, cps_new = err_for(model_new, kind_new, meta_new, particles, start_t)
        results.append((name, e_old, e_new))
        if i < N_VIZ:
            draw(d_map, cps_old, cps_new, x0, os.path.join(VIZ_DIR, f"{i:02d}_{name}.png"))
        if (i + 1) % 10 == 0:
            print(f"  [{i+1}/{len(rows)}] {name:<28} alt={e_old:.4f}  neu={e_new:.4f}  "
                  f"{'neu besser' if e_new < e_old else 'alt besser'}", flush=True)

    old_errs = np.array([r[1] for r in results])
    new_errs = np.array([r[2] for r in results])
    n_better = int((new_errs < old_errs).sum())
    print(f"\n=== Ergebnis ueber {len(results)} val-Zieldichten ===")
    print(f"  alt:  mean={old_errs.mean():.4f}  median={np.median(old_errs):.4f}")
    print(f"  neu:  mean={new_errs.mean():.4f}  median={np.median(new_errs):.4f}")
    print(f"  neu besser bei {n_better}/{len(results)} ({n_better/len(results):.0%}) Zieldichten")
    rel = (new_errs.mean() - old_errs.mean()) / old_errs.mean()
    print(f"  relative Aenderung (neu vs alt): {rel:+.1%}")


if __name__ == '__main__':
    main()
