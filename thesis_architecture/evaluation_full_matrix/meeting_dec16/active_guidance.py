"""Compare pure spectral guidance inside the DiT flow with a paired unguided flow."""
import time
from types import SimpleNamespace
import torch
import pandas as pd
from controls import pilot, synthetic, sam, kappa_schedule, Evaluator, ExploreExploitErgodic
from belief_guidance import SpectralInfoGuide


def run():
    torch.set_num_threads(1)
    planner = pilot.load_2d_planner("dit630", steps=8, device="cpu")
    ee = ExploreExploitErgodic(K=10, device="cpu")
    assert planner.start_cond
    rows = []
    targets = pilot.load_holdout_shapes(25, 96)
    for i, (name, grid) in enumerate(targets + list(synthetic())):
        if name not in ("A", "a_lc", "line_0", "line_1", "islands_0", "islands_1"):
            continue
        truth = torch.from_numpy(grid).float()
        evaluator = Evaluator(truth, ee, "cpu")
        for weight in ([0., .5] if len(rows) % 20 == 0 else [.5, 0.]):
            args = pilot._mission_args("rbf", "cpu")
            def path(r, start, phi):
                nonlocal elapsed, calls
                calls = 0
                t = time.perf_counter()
                cloud = torch.where(phi >= .2*phi.max(), phi, torch.zeros_like(phi))
                parts = sam.acb.phi_particles(cloud, args.n_particles, mode=args.phi_mode,
                                              quantile=args.phi_quantile, device="cpu")
                # Pure guidance never uses GP covariance or ground truth.
                guide = SpectralInfoGuide(SimpleNamespace(device="cpu", noise=args.gp_noise),
                                          phi, ee, planner.B, beta=0.) if weight else None
                def grad(cps):
                    nonlocal calls
                    calls += 1
                    return guide.grad(cps)
                with torch.no_grad():
                    cps, _ = planner._gen(planner.model, parts, num_samples=1, nxi=planner.nxi,
                                          steps=planner.steps, device="cpu", cfg_weight=2., start=start,
                                          inpaint_start=planner.start_inpaint, guide=grad if weight else None,
                                          guide_weight=weight, guide_t_start=.3)
                    curve = planner.render(cps)[0]
                elapsed = time.perf_counter() - t
                assert calls == (5 if weight else 0)
                assert torch.isfinite(curve).all() and torch.allclose(curve[0], start, atol=1e-5)
                return curve

            elapsed, calls = 0., 0
            def observe(r, belief, segments, diag):
                rec, _, _ = evaluator.round_metrics(torch.cat(segments), segments[-1],
                                                      torch.cat(segments[:-1]) if r else None, belief, diag)
                rows.append(dict(shape=name, round=r, weight=weight, calls=calls, plan_s=elapsed,
                                 **{k: float(rec[k]) for k in ("path_len","belief_rmse","swept06","E_truth")}))
            sam.run_mission(name, truth, None, None, ee, planner.B, args, "cpu", n_rounds=5, n_init=1,
                            n_iters=0, kappas=[float(kappa_schedule(r,5,1.,.05)) for r in range(5)],
                            start_pos=(.06,.06), seed=2000+i*31, cutoff=.2, on_round=observe,
                            path_fn=path, seg_budget=4.)
            pd.DataFrame(rows).to_csv("active_guidance.csv", index=False)


if __name__ == "__main__":
    run()
