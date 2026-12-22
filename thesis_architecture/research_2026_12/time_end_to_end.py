"""E2.2T warm, synchronized wall clock at real budgets, excluding model loading."""
import run_prior_quality as rq


def timing(a, method, n, steps, phi, start, streams, obstacle, walls):
    for name in a.solvers:
        for k in [0] + rq.checkpoints(name, a.budgets):
            def pipeline():
                coeffs = rq.sa.compute_phi_k(phi)
                _, _, cp, _, _ = rq.initial(a, method, n, steps, phi, start, streams, obstacle)
                if k:
                    _, x = next(rq.solve(name, cp, phi, coeffs[0], start, [k], a.device,
                                         obstacle=obstacle, record=False, **rq.tsvec_kwargs(a)))
                else:
                    x = rq.sa.render_control_points(cp, rq.B)
                j, _, _ = rq.choose(x, coeffs, obstacle, walls)
                result[:] = [x, coeffs, j]

            result = []
            pipeline()
            for rep in range(a.repeats):
                elapsed = rq.bench_cells._timed(pipeline, a.device)
                x, coeffs, j = result
                metrics = rq.describe(x, coeffs, start, obstacle, walls)
                assert metrics["winner"] == j
                yield dict(solver=name, iterations=k, repeat=rep, measured_seconds=elapsed, **metrics)


if __name__ == "__main__":
    rq.run("timing", timing)

