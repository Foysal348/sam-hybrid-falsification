"""Sharpness-aware hybrid model learning (arXiv 2602.06837), DUFFING OSCILLATOR, Table 1.

The paper picks every method's hyperparameter by the best theta-error averaged over seeds, which uses the true alpha
(Appendix E). The claim card's criterion asks what happens when the hyperparameter is chosen by validation prediction
error instead. The authors' code is not public, so this is my reimplementation of Appendix D.3 and E.

Data (D.3): v'' + gamma v' + alpha v - beta v^3 = 0, alpha = 1, beta = -1, gamma = 0.05. RK45 with time step 0.005,
subsampled by 20 (dt = 0.1); x = [v, v'](0), y = [v, v'](dt..10 dt); 100/100/100 train/val/test pairs; Gaussian
noise sd 0.01. The paper does not state the initial-condition distribution; I use (v, v')(0) ~ U(-a, a)^2 with a chosen
by `--mode calib` so that the paper's own Appendix F.6 numbers are reproduced (least-squares alpha of the residual on
the training data ~1.42, RMS residual at alpha = 1 ~0.22).
Model (D.3): v'' + alpha_t v + g_phi(v, v') = 0, g_phi = MLP 2-128-128-1 (ReLU). Integrated with RK4, 2 steps per dt
(the paper does not name its solver for training; `--mode solvercheck` shows the RK4 error against RK45 is far
below the data noise). float32.
Training (E): Adam lr 1e-4, cosine annealing to 1e-6 over 20000 full-batch iterations, final iterate, slight weight
decay (1e-6 here; the value is not given). Methods (Sec. 5.3):
  erm    MSE
  p-reg  MSE + lambda_p ||phi||^2
  f-reg  MSE + lambda_f mean ||g_phi(v)||^2 over the states of the predicted trajectories
  sam    SAM perturbing phi only: eps = rho grad_phi / ||grad_phi||; update (theta, phi) with the gradient at phi + eps
  asam   adaptive SAM (Kwon et al.), phi only: eps = rho T^2 g / ||T g||, T = |phi| + 0.01
  fsam   same with a diagonal-Fisher geometry: eps = rho F^-1 g / sqrt(g^T F^-1 g), F = 1 + eta g^2, eta = 1
Metrics: theta-error = |alpha_t - 1| (alpha = 1, so absolute = relative); y-error = test RMSE (also per-sequence RMSE, sqrt of
the mean squared Frobenius norm over pairs). Both also on validation.

Modes:
  calib                       pick the initial-condition range a
  run --method M --hp H --seed S [--a A]     one training run -> JSON
  all --workers N [--a A] [--shard i/n]   the full grid (or shard i of n) in parallel (one thread per run)
  summarize                   selection by theta-error (paper) and by validation y-error (criterion)
"""
import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--mode", required=True, choices=["calib", "run", "all", "summarize", "verdict", "timing", "solvercheck"])
p.add_argument("--method", default="erm")
p.add_argument("--hp", type=float, default=0.0)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--a", type=float, default=None, help="initial-condition half-range (default: read calib.json)")
p.add_argument("--iters", type=int, default=20000)
p.add_argument("--workers", type=int, default=os.cpu_count())
p.add_argument("--out", default="results")
p.add_argument("--substeps", type=int, default=2)
p.add_argument("--shard", default="0/1", help="i/n: run only every n-th config starting at i (split the grid over n machines)")
args = p.parse_args()
os.makedirs(args.out, exist_ok=True)

ALPHA, BETA, GAMMA = 1.0, -1.0, 0.05
DT, MY, NOISE, NPAIR = 0.1, 10, 0.01, 100
SEEDS = [0, 1, 2, 3, 4]
GRID = {  # the grids legible on the paper's Figure 5(c) (Duffing), arXiv v2 HTML
    "erm": [0.0],
    "p-reg": [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
    "f-reg": [0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0],
    "sam": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
    "asam": [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],
    "fsam": [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0],
}


# ------------------------------------------------------------------------------------------------------------ data
def simulate(x0):
    from scipy.integrate import solve_ivp
    f = lambda t, s: [s[1], -GAMMA * s[1] - ALPHA * s[0] + BETA * s[0] ** 3]
    t_eval = np.arange(0, MY * 20 + 1) * 0.005
    sol = solve_ivp(f, (0, t_eval[-1]), x0, method="RK45", t_eval=t_eval, rtol=1e-10, atol=1e-12)
    return sol.y.T[::20]  # [MY+1, 2]: v(0), v(dt), ..., v(MY dt)


def make_data(a, data_seed=12345):
    """Same data for every method and training seed (the seeds vary the model initialization)."""
    rng = np.random.default_rng(data_seed)
    out = {}
    for split in ["train", "val", "test"]:
        x0 = rng.uniform(-a, a, (NPAIR, 2))
        traj = np.stack([simulate(x) for x in x0])  # [N, MY+1, 2]
        clean = traj.copy()
        traj = traj + rng.normal(0, NOISE, traj.shape)
        out[split] = dict(x=traj[:, 0], y=traj[:, 1:], clean=clean)
    return out


def calib():
    """Appendix F.6: g must represent (alpha - a_t) v - beta v^3 + gamma v'; its mean square over the training data is
    minimized at a_t = alpha + (-beta E[v^4] + gamma E[v v']) / E[v^2] (~1.42 in the paper), RMS at a_t = 1 ~0.22."""
    rows = []
    for a in np.round(np.arange(0.3, 2.01, 0.05), 3):
        d = make_data(a)["train"]["clean"].reshape(-1, 2)
        v, vd = d[:, 0], d[:, 1]
        amin = ALPHA + (-BETA * np.mean(v ** 4) + GAMMA * np.mean(v * vd)) / np.mean(v ** 2)
        rms1 = math.sqrt(np.mean((-BETA * v ** 3 + GAMMA * vd) ** 2))
        rows.append(dict(a=float(a), alpha_min=float(amin), rms_at_alpha1=rms1))
        print(f"a={a:.2f}  alpha_min={amin:.3f}  rms_at_alpha1={rms1:.3f}", flush=True)
    best = min(rows, key=lambda r: abs(r["alpha_min"] - 1.42))
    print("chosen (closest to alpha_min = 1.42):", best, flush=True)
    json.dump(dict(chosen=best, scan=rows), open(os.path.join(args.out, "calib.json"), "w"), indent=1)


def get_a():
    if args.a is not None:
        return args.a
    return json.load(open(os.path.join(args.out, "calib.json")))["chosen"]["a"]


# ----------------------------------------------------------------------------------------------------------- model
def train_one(method, hp, seed, a, iters):
    import torch
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:  # already set in this worker process
        pass
    torch.manual_seed(seed)
    D = make_data(a)
    T = {s: {k: torch.tensor(v, dtype=torch.float32) for k, v in D[s].items()} for s in D}
    g = torch.nn.Sequential(torch.nn.Linear(2, 128), torch.nn.ReLU(), torch.nn.Linear(128, 128), torch.nn.ReLU(),
                            torch.nn.Linear(128, 1))
    alpha_t = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float32))  # initial guess, same for all methods
    phi = list(g.parameters())
    opt = torch.optim.Adam([alpha_t] + phi, lr=1e-4, weight_decay=1e-6)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=1e-6)

    def rhs(s):
        return torch.cat([s[:, 1:2], -alpha_t * s[:, 0:1] - g(s)], dim=1)

    def predict(x, keep_states=False):
        s, outs, states, h = x, [], [x], DT / args.substeps
        for _ in range(MY):
            for _ in range(args.substeps):
                k1 = rhs(s)
                k2 = rhs(s + 0.5 * h * k1)
                k3 = rhs(s + 0.5 * h * k2)
                k4 = rhs(s + h * k3)
                s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            outs.append(s)
            states.append(s)
        y = torch.stack(outs, 1)
        return (y, torch.cat(states, 0)) if keep_states else y

    def loss_fn():
        x, y = T["train"]["x"], T["train"]["y"]
        if method == "f-reg":
            yp, st = predict(x, True)
            return ((yp - y) ** 2).mean() + hp * (g(st) ** 2).mean()
        yp = predict(x)
        l = ((yp - y) ** 2).mean()
        if method == "p-reg":
            l = l + hp * sum((w ** 2).sum() for w in phi)
        return l

    t0 = time.time()
    diverged_at = None
    for it in range(iters):
        opt.zero_grad()
        if method in ("sam", "asam", "fsam"):
            l = loss_fn()
            gr = torch.autograd.grad(l, phi)
            with torch.no_grad():
                if method == "sam":
                    nrm = torch.sqrt(sum((q ** 2).sum() for q in gr)) + 1e-12
                    eps = [hp * q / nrm for q in gr]
                elif method == "asam":
                    tw = [w.abs() + 0.01 for w in phi]
                    nrm = torch.sqrt(sum(((t * q) ** 2).sum() for t, q in zip(tw, gr))) + 1e-12
                    eps = [hp * t * t * q / nrm for t, q in zip(tw, gr)]
                else:
                    finv = [1.0 / (1.0 + q ** 2) for q in gr]
                    nrm = torch.sqrt(sum((fi * q ** 2).sum() for fi, q in zip(finv, gr))) + 1e-12
                    eps = [hp * fi * q / nrm for fi, q in zip(finv, gr)]
                for w, e in zip(phi, eps):
                    w.add_(e)
            loss_fn().backward()  # gradient at (theta, phi + eps) for both theta and phi
            with torch.no_grad():
                for w, e in zip(phi, eps):
                    w.sub_(e)
        else:
            l = loss_fn()
            l.backward()
        opt.step()
        sched.step()
        if not math.isfinite(float(l.detach())) or not math.isfinite(float(alpha_t.detach())):
            diverged_at = it
            break
    with torch.no_grad():
        res = dict(method=method, hp=hp, seed=seed, a=a, iters=iters, alpha_hat=float(alpha_t),
                   theta_error=abs(float(alpha_t) - ALPHA), train_loss=float(l.detach()), wall_s=time.time() - t0,
                   diverged=diverged_at is not None, diverged_at=diverged_at)
        for s in ["val", "test"]:
            yp = predict(T[s]["x"])
            res[f"{s}_rmse"] = float(torch.sqrt(((yp - T[s]["y"]) ** 2).mean()))
            res[f"{s}_rmse_clean"] = float(torch.sqrt(((yp - T[s]["clean"][:, 1:]) ** 2).mean()))
            # per-sequence RMSE: sqrt(mean over pairs of ||y - y_hat||_F^2), the likely scale of the paper's y-error
            res[f"{s}_rmse_seq"] = float(torch.sqrt(((yp - T[s]["y"]) ** 2).sum((1, 2)).mean()))
    if res["diverged"] or not all(math.isfinite(res[k]) for k in ("theta_error", "val_rmse", "test_rmse")):
        # a diverged run can never be selected: its errors are +inf, never NaN (NaN breaks min())
        res["diverged"] = True
        for k in ("theta_error", "val_rmse", "test_rmse", "val_rmse_seq", "test_rmse_seq", "val_rmse_clean",
                  "test_rmse_clean"):
            res[k] = float("inf")
    return res


def run_cfg(cfg):
    method, hp, seed, a, iters = cfg
    f = os.path.join(args.out, "runs", f"{method}_{hp:g}_s{seed}.json")
    if os.path.exists(f):
        return json.load(open(f))
    try:
        r = train_one(method, hp, seed, a, iters)
    except Exception as e:  # noqa: BLE001
        r = dict(method=method, hp=hp, seed=seed, error=repr(e))
    with open(f + ".tmp", "w") as fh:  # atomic: a killed worker never leaves a truncated result file
        json.dump(r, fh, indent=1)
    os.replace(f + ".tmp", f)
    print(json.dumps(r), flush=True)
    return r


# ------------------------------------------------------------------------------------------------------- summarize
def summarize():
    R_all = [json.load(open(f)) for f in glob.glob(os.path.join(args.out, "runs", "*.json"))]
    R = [r for r in R_all if "error" not in r]
    for r in R:  # files from an older script version have no "diverged" field: non-finite errors mean diverged
        if not all(math.isfinite(float(r.get(k, float("nan")))) for k in ("theta_error", "val_rmse", "test_rmse")):
            r["diverged"] = True
    n_err = len(R_all) - len(R)
    n_div = sum(1 for r in R if r.get("diverged"))
    out = {}
    for m in GRID:
        cells = {}
        for hp in GRID[m]:
            rs = [r for r in R if r["method"] == m and abs(r["hp"] - hp) < 1e-12]
            if len(rs) < len(SEEDS):
                continue
            if any(r.get("diverged") for r in rs):
                continue  # a hyperparameter with any diverged seed is not selectable (reported in the counts)
            te = np.array([r["theta_error"] for r in rs])
            cells[hp] = dict(theta_mean=te.mean(), theta_sd=te.std(ddof=1), val_rmse=np.mean([r["val_rmse"] for r in rs]),
                             test_rmse=np.mean([r["test_rmse"] for r in rs]),
                             test_rmse_seq=np.mean([r["test_rmse_seq"] for r in rs]), n=len(rs))
        if not cells:
            continue
        by_theta = min(cells, key=lambda h: cells[h]["theta_mean"])   # the paper's selection (uses the true alpha)
        by_val = min(cells, key=lambda h: cells[h]["val_rmse"])       # the criterion's selection (no true alpha)
        out[m] = dict(cells={f"{h:g}": c for h, c in cells.items()},
                      select_by_theta=dict(hp=by_theta, **cells[by_theta]),
                      select_by_val=dict(hp=by_val, **cells[by_val]))
    print("\nmethod   | paper selection (true alpha): hp, theta-err x1e-2 (mean +- sd), test RMSE x1e-2 "
          "| criterion selection (val RMSE): hp, theta-err x1e-2, test RMSE x1e-2")
    for m, o in out.items():
        a, b = o["select_by_theta"], o["select_by_val"]
        print(f"{m:8s} | {a['hp']:<6g} {100 * a['theta_mean']:6.2f} +- {100 * a['theta_sd']:5.2f}  {100 * a['test_rmse']:6.3f} "
              f"| {b['hp']:<6g} {100 * b['theta_mean']:6.2f} +- {100 * b['theta_sd']:5.2f}  {100 * b['test_rmse']:6.3f}")
    print("paper Table 1 (x1e-2): erm 30.8+-2.25, p-reg 13.4+-2.41, f-reg 18.7+-3.67, sam 1.32+-0.65, asam 3.22, "
          "fsam 1.32+-0.91; y-error 6.74, 6.45, 6.75, 6.43, 6.46, 6.43")
    print(f"runs: {len(R_all)} files, {n_err} with an error field, {n_div} diverged")
    json.dump(out, open(os.path.join(args.out, "summary.json"), "w"), indent=1, default=float)
    return out, len(R_all), n_err, n_div


def verdict():
    """The README decision rule, applied mechanically to the merged results/runs/ of all shards."""
    out, n_files, n_err, n_div = summarize()
    expected = sum(len(v) for v in GRID.values()) * len(SEEDS)
    print(f"\nVERDICT INPUT: {n_files} run files (expected {expected}), {n_err} errors, {n_div} diverged")
    if n_files != expected or any(m not in out for m in ("erm", "p-reg", "f-reg", "sam", "fsam")):
        print("VERDICT: cannot be evaluated (missing runs or methods)")
        return
    th = {m: out[m]["select_by_theta"] for m in out}
    worst_base = min(th["p-reg"]["theta_mean"], th["f-reg"]["theta_mean"])
    gate = all(3 * th[m]["theta_mean"] <= worst_base for m in ("sam", "fsam")) and \
        all(th["erm"]["theta_mean"] >= th[m]["theta_mean"] for m in out if m != "erm")
    print(f"GATE (theta selection): sam {th['sam']['theta_mean']:.4f}, fsam {th['fsam']['theta_mean']:.4f}, "
          f"p-reg {th['p-reg']['theta_mean']:.4f}, f-reg {th['f-reg']['theta_mean']:.4f}, erm {th['erm']['theta_mean']:.4f}"
          f" -> {'PASS' if gate else 'FAIL'}")
    va = {m: out[m]["select_by_val"] for m in out}
    base = min(("p-reg", "f-reg"), key=lambda m: va[m]["theta_mean"])
    b = va[base]
    keeps = {}
    for m in ("sam", "fsam"):
        s_ = va[m]
        ratio = b["theta_mean"] / s_["theta_mean"] if s_["theta_mean"] > 0 else float("inf")
        overlap = (s_["theta_mean"] + s_["theta_sd"]) >= (b["theta_mean"] - b["theta_sd"])
        keeps[m] = ratio >= 3 and not overlap
        print(f"STEP 2 (val selection): {m} hp {s_['hp']:g} theta {s_['theta_mean']:.4f} +- {s_['theta_sd']:.4f} vs {base} "
              f"hp {b['hp']:g} theta {b['theta_mean']:.4f} +- {b['theta_sd']:.4f}: ratio {ratio:.2f}x, "
              f"intervals {'overlap' if overlap else 'separate'} -> {'KEEPS' if keeps[m] else 'LOSES'} advantage")
    if not gate:
        v = "INCONCLUSIVE (fidelity gate failed)"
    else:
        lost = sum(not k for k in keeps.values())
        v = {2: "FALSIFIED", 1: "PARTIALLY FALSIFIED", 0: "NOT FALSIFIED"}[lost]
    print("VERDICT:", v, flush=True)


def solvercheck():
    """RK4 with --substeps steps per dt on the TRUE vector field vs the RK45 reference trajectories (clean data)."""
    d = make_data(get_a())["train"]["clean"]
    s, h, worst = d[:, 0].copy(), DT / args.substeps, 0.0
    f = lambda s: np.stack([s[:, 1], -GAMMA * s[:, 1] - ALPHA * s[:, 0] + BETA * s[:, 0] ** 3], 1)
    for k in range(MY):
        for _ in range(args.substeps):
            k1 = f(s); k2 = f(s + 0.5 * h * k1); k3 = f(s + 0.5 * h * k2); k4 = f(s + h * k3)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        worst = max(worst, float(np.abs(s - d[:, k + 1]).max()))
    print(f"RK4 {args.substeps} steps/dt vs RK45 reference: max abs error {worst:.2e} (data noise sd {NOISE})")


if __name__ == "__main__":
    if args.mode == "solvercheck":
        solvercheck()
    elif args.mode == "calib":
        calib()
    elif args.mode == "run":
        os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
        run_cfg((args.method, args.hp, args.seed, get_a(), args.iters))
    elif args.mode == "timing":
        r = train_one(args.method, args.hp or 0.05, 0, get_a(), args.iters)
        print(f"{args.method}: {args.iters} iters in {r['wall_s']:.1f} s -> {r['wall_s'] / args.iters * 20000 / 60:.1f} min "
              f"per 20000-iteration run", flush=True)
    elif args.mode == "all":
        import multiprocessing as mp
        os.makedirs(os.path.join(args.out, "runs"), exist_ok=True)
        a = get_a()
        cfgs = [(m, hp, s, a, args.iters) for m in GRID for hp in GRID[m] for s in SEEDS]
        cfgs.sort(key=lambda c: c[0] not in ("sam", "asam", "fsam"))  # the slower SAM runs first
        si, sn = map(int, args.shard.split("/"))
        cfgs = cfgs[si::sn]
        print(f"shard {args.shard}: {len(cfgs)} runs on {args.workers} workers, a = {a}", flush=True)
        with mp.get_context("spawn").Pool(args.workers) as pool:
            list(pool.imap_unordered(run_cfg, cfgs))
        summarize()
    elif args.mode == "verdict":
        verdict()
    else:
        summarize()
