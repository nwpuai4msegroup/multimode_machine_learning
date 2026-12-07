"""NSGA-II multi-objective optimization over the process search space (Fig. 7).

Evolves a population of heat-treatment schedules to maximize yield strength and
uniform elongation simultaneously. Each candidate is evaluated by the virtual
lab (DDPM generation -> DenseNet121 descriptors -> SVR prediction). All
evaluated candidates are cached in an archive for deduplication, and the
hypervolume indicator over the archive Pareto front is tracked as the
convergence metric.

Checkpointing: the state is saved every ``SAVE_EVERY`` generation to
``nsga2_state.pkl``; re-running resumes from the last checkpoint. To start a
completely fresh run, delete ``nsga2_state.pkl`` first.

Run from the repository root:

    python optimization/nsga2_optimizer.py
"""
import ast
import json
import os
import pickle
import shutil
import sys

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

matplotlib.use("Agg")  # headless backend (must be set before importing pyplot)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import config
from optimization.virtual_lab import (
    alphas,
    alphas_cumprod,
    betas,
    device,
    get_densenet_features_from_ddpm,
    predict_performance_with_svr,
    train_max,
    train_min,
    unet_model,
    IMG_SIZE,
    TIMESTEPS,
)

# ---------------------------------------------------------------------------
# Global configuration
# ---------------------------------------------------------------------------
SEED = 42
HV_REF_POINT = np.array([0.0, 0.0])  # fixed physical reference point (both targets > 0)

matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans"]
plt.rcParams["xtick.direction"] = "in"
plt.rcParams["ytick.direction"] = "in"
plt.rcParams["axes.unicode_minus"] = False

BOUNDS_LOW = config.PROCESS_MIN.copy()
BOUNDS_HIGH = config.PROCESS_MAX.copy()
QUANT_STEPS = np.array([5.0, 0.1, 5.0, 0.1], dtype=np.float32)

POP_SIZE = 20
MAX_GENERATIONS = 100
NUM_SAMPLES = 3
ETA_C = 15
ETA_M = 20
P_CROSS = 0.9
P_MUT = 0.25
SAVE_EVERY = 1

OUTPUT_DIR = config.NSGA2_OUTPUT_DIR
os.makedirs(OUTPUT_DIR, exist_ok=True)
ARCHIVE_IMG_DIR = os.path.join(OUTPUT_DIR, "archive_images")
os.makedirs(ARCHIVE_IMG_DIR, exist_ok=True)

ARCHIVE_PATH = os.path.join(OUTPUT_DIR, "nsga2_archive.json")
STATE_PATH = os.path.join(OUTPUT_DIR, "nsga2_state.pkl")


# ---------------------------------------------------------------------------
# Batch DDPM sampling (randomness controlled by the global seed)
# ---------------------------------------------------------------------------
@torch.no_grad()
def generate_ddpm_images_batch(process_conds, num_samples=3):
    """Generate ``num_samples`` micrographs per condition with CFG scale 2."""
    B = process_conds.shape[0]
    denom = train_max - train_min
    denom[denom == 0] = 1e-8
    norm_conds = (process_conds - train_min) / denom

    c_cond = torch.tensor(norm_conds, device=device).float()
    c_cond = c_cond.unsqueeze(1).repeat(1, num_samples, 1).view(B * num_samples, 4)
    c_uncond = unet_model.null_condition.unsqueeze(0).expand(B * num_samples, -1)

    x = torch.randn((B * num_samples, 1, IMG_SIZE, IMG_SIZE), device=device)
    guide_scale = 2.0

    for i in tqdm(reversed(range(TIMESTEPS)), desc="DDPM Batch",
                  leave=False, total=TIMESTEPS, ncols=80):
        t = torch.full((B * num_samples,), i, device=device, dtype=torch.long)
        noise_cond = unet_model(x, t, c_cond)
        noise_uncond = unet_model(x, t, c_uncond)
        predicted_noise = noise_uncond + guide_scale * (noise_cond - noise_uncond)

        alpha = alphas[i]
        alpha_hat = alphas_cumprod[i]
        beta = betas[i]
        noise = torch.randn_like(x) if i > 0 else torch.zeros_like(x)

        sqrt_alpha = torch.sqrt(torch.clamp(alpha, min=1e-5))
        sqrt_one_minus_alpha_hat = torch.sqrt(torch.clamp(1.0 - alpha_hat, min=1e-5))
        sqrt_alpha_hat = torch.sqrt(torch.clamp(alpha_hat, min=1e-5))

        pred_x0 = (x - sqrt_one_minus_alpha_hat * predicted_noise) / sqrt_alpha_hat
        pred_x0 = torch.clamp(pred_x0, min=-1.0, max=1.0)
        safe_predicted_noise = (x - sqrt_alpha_hat * pred_x0) / sqrt_one_minus_alpha_hat

        x = (1 / sqrt_alpha) * (x - ((1 - alpha) / sqrt_one_minus_alpha_hat) * safe_predicted_noise) \
            + torch.sqrt(beta) * noise

        if torch.isnan(x).any() or torch.isinf(x).any():
            x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=-1.0)

    return torch.clamp(x, -1.0, 1.0)


def save_raw_images(group_tensor, proc, out_dir):
    """Save the individual 512x512 samples of one candidate (no tiling)."""
    paths = []
    base = f"T1_{proc[0]:.0f}_t1_{proc[1]:.1f}_T2_{proc[2]:.0f}_t2_{proc[3]:.1f}"
    for j in range(group_tensor.shape[0]):
        img = (group_tensor[j].cpu().detach().squeeze() + 1.0) / 2.0
        img = torch.clamp(img, 0.0, 1.0).numpy()
        fname = f"{base}_sample{j}.png"
        fpath = os.path.join(out_dir, fname)
        plt.imsave(fpath, img, cmap="gray")
        paths.append(fpath)
    return paths


def evaluate_population_batch(pop_np, num_samples=3, save_images=False):
    """Generate images for the whole population and predict both properties."""
    N = pop_np.shape[0]
    if N == 0:
        return np.zeros((0, 2), dtype=np.float64), []

    imgs = generate_ddpm_images_batch(pop_np, num_samples=num_samples)
    results = []
    img_dirs = []

    for i in range(N):
        group = imgs[i * num_samples:(i + 1) * num_samples]
        proc = pop_np[i]

        if save_images:
            grid_key_str = f"T1_{proc[0]:.0f}_t1_{proc[1]:.1f}_T2_{proc[2]:.0f}_t2_{proc[3]:.1f}"
            img_subdir = os.path.join(ARCHIVE_IMG_DIR, grid_key_str)
            os.makedirs(img_subdir, exist_ok=True)
            save_raw_images(group, proc, img_subdir)
            img_dirs.append(img_subdir)
        else:
            img_dirs.append(None)

        feats = get_densenet_features_from_ddpm(group)
        y, e = predict_performance_with_svr(proc, feats)
        results.append([y, e])

    return np.array(results, dtype=np.float64), img_dirs


def eval_population(pop_arr, archive):
    """Evaluate a population, reusing cached archive results for known grids."""
    N = pop_arr.shape[0]
    eval_objs = np.zeros((N, 2), dtype=np.float64)
    to_eval_idx = []
    to_eval_x = []

    for i, x in enumerate(pop_arr):
        k = get_grid_key(x)
        if k in archive:
            eval_objs[i] = archive[k]["obj"]
        else:
            to_eval_idx.append(i)
            to_eval_x.append(x)

    if len(to_eval_x) > 0:
        to_eval_x = np.array(to_eval_x, dtype=np.float32)
        print(f"  [evaluate] {len(to_eval_x)} new candidates need DDPM generation ...")
        res, img_dirs = evaluate_population_batch(to_eval_x, num_samples=NUM_SAMPLES, save_images=True)
        for idx, x, r, d in zip(to_eval_idx, to_eval_x, res, img_dirs):
            eval_objs[idx] = r
            archive[get_grid_key(x)] = {"obj": r.copy(), "img_dir": d}

    return eval_objs


# ---------------------------------------------------------------------------
# NSGA-II operators
# ---------------------------------------------------------------------------
def quantize(x):
    return np.round(x / QUANT_STEPS) * QUANT_STEPS


def get_grid_key(x):
    return tuple(np.round(x / QUANT_STEPS).astype(np.int64).tolist())


def non_dominated_sort(objs):
    N = objs.shape[0]
    S = [[] for _ in range(N)]
    n = [0] * N
    rank = [0] * N
    fronts = [[]]

    for p in range(N):
        for q in range(N):
            if p == q:
                continue
            if np.all(objs[p] >= objs[q]) and np.any(objs[p] > objs[q]):
                S[p].append(q)
            elif np.all(objs[q] >= objs[p]) and np.any(objs[q] > objs[p]):
                n[p] += 1
        if n[p] == 0:
            rank[p] = 0
            fronts[0].append(p)

    i = 0
    while len(fronts[i]) > 0:
        Q = []
        for p in fronts[i]:
            for q in S[p]:
                n[q] -= 1
                if n[q] == 0:
                    rank[q] = i + 1
                    Q.append(q)
        i += 1
        fronts.append(Q)
    if len(fronts[-1]) == 0:
        fronts.pop()
    return np.array(rank), fronts


def crowding_distance(objs, fronts):
    N = objs.shape[0]
    dist = np.zeros(N)
    for front in fronts:
        if len(front) <= 2:
            dist[front] = np.inf
            continue
        front_objs = objs[front]
        for m in range(front_objs.shape[1]):
            order = np.argsort(front_objs[:, m])[::-1]
            ordered_front = [front[j] for j in order]
            dist[ordered_front[0]] = np.inf
            dist[ordered_front[-1]] = np.inf
            f_max = front_objs[order[0], m]
            f_min = front_objs[order[-1], m]
            if abs(f_max - f_min) < 1e-10:
                continue
            for k in range(1, len(ordered_front) - 1):
                dist[ordered_front[k]] += (
                    front_objs[order[k - 1], m] - front_objs[order[k + 1], m]
                ) / (f_max - f_min)
    return dist


def tournament_selection(pop, ranks, crowding, k=2):
    N = pop.shape[0]
    selected_idx = []
    for _ in range(N):
        contestants = np.random.choice(N, k, replace=False)
        best = contestants[0]
        for c in contestants[1:]:
            if ranks[c] < ranks[best]:
                best = c
            elif ranks[c] == ranks[best] and crowding[c] > crowding[best]:
                best = c
        selected_idx.append(best)
    return pop[selected_idx]


def sbx_crossover(p1, p2, low, high, eta=15, prob=0.9):
    if np.random.rand() > prob:
        return p1.copy(), p2.copy()
    u = np.random.rand(len(p1))
    beta = np.where(u <= 0.5,
                    (2 * u) ** (1.0 / (eta + 1)),
                    (1.0 / (2 * (1 - u))) ** (1.0 / (eta + 1)))
    c1 = 0.5 * ((1 + beta) * p1 + (1 - beta) * p2)
    c2 = 0.5 * ((1 - beta) * p1 + (1 + beta) * p2)
    return np.clip(c1, low, high), np.clip(c2, low, high)


def poly_mutation(ind, low, high, eta=20, prob=0.25):
    mutated = ind.copy()
    for i in range(len(ind)):
        if np.random.rand() <= prob:
            delta = np.random.rand()
            if delta <= 0.5:
                delta_q = (2 * delta) ** (1.0 / (eta + 1)) - 1
            else:
                delta_q = 1 - (2 * (1 - delta)) ** (1.0 / (eta + 1))
            mutated[i] = ind[i] + delta_q * (high[i] - low[i])
    return np.clip(mutated, low, high)


def environmental_selection(pop, objs, pop_size):
    ranks, fronts = non_dominated_sort(objs)
    dist = crowding_distance(objs, fronts)
    new_pop = []
    new_objs = []
    for front in fronts:
        if len(new_pop) + len(front) <= pop_size:
            new_pop.extend(pop[front])
            new_objs.extend(objs[front])
        else:
            remaining = pop_size - len(new_pop)
            front_dist = dist[front]
            sorted_idx = np.argsort(front_dist)[::-1]
            chosen = np.asarray(front)[sorted_idx[:remaining]]
            new_pop.extend(pop[chosen])
            new_objs.extend(objs[chosen])
            break
    return np.array(new_pop), np.array(new_objs)


def unique_by_grid(pop, objs):
    """Deduplicate by quantized grid; identical grids share the same objectives."""
    seen = {}
    keep_idx = []
    for i, p in enumerate(pop):
        key = get_grid_key(p)
        if key not in seen:
            seen[key] = i
            keep_idx.append(i)
    return pop[keep_idx], objs[keep_idx]


# ---------------------------------------------------------------------------
# Hypervolume (raw units, fixed physical reference point)
# ---------------------------------------------------------------------------
def compute_hv_2d(pareto_objs, ref_point=HV_REF_POINT):
    """2D hypervolume for a two-objective maximization problem."""
    if len(pareto_objs) == 0:
        return 0.0
    order = np.argsort(pareto_objs[:, 0])[::-1]
    s = pareto_objs[order]
    hv = 0.0
    for i in range(len(s)):
        w = s[i, 0] - (s[i + 1, 0] if i < len(s) - 1 else ref_point[0])
        h = s[i, 1] - ref_point[1]
        if w > 0 and h > 0:
            hv += w * h
    return hv


def get_pareto_mask(objs):
    """Boolean mask of non-dominated solutions (both objectives maximized)."""
    N = objs.shape[0]
    mask = np.ones(N, dtype=bool)
    for i in range(N):
        if not mask[i]:
            continue
        ge = np.all(objs >= objs[i], axis=1)
        gt = np.any(objs > objs[i], axis=1)
        dominated = ge & gt
        dominated[i] = False
        if dominated.any():
            mask[i] = False
    return mask


# ---------------------------------------------------------------------------
# Checkpoint / archive management (with full RNG state)
# ---------------------------------------------------------------------------
def get_rng_state():
    state = {"np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    np.random.set_state(state["np"])
    torch.set_rng_state(state["torch"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def save_checkpoint(state_dict, generation):
    tmp = STATE_PATH + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(state_dict, f)
    os.replace(tmp, STATE_PATH)  # atomic replace avoids half-written files
    print(f"  [checkpoint] state saved (gen {generation})")


def load_checkpoint():
    if os.path.exists(STATE_PATH):
        with open(STATE_PATH, "rb") as f:
            return pickle.load(f)
    return None


def save_archive_json(archive):
    serializable = {
        str(k): {"obj": v["obj"].tolist(), "img_dir": v.get("img_dir", None)}
        for k, v in archive.items()
    }
    tmp = ARCHIVE_PATH + ".tmp"
    with open(tmp, "w") as f:
        json.dump(serializable, f)
    os.replace(tmp, ARCHIVE_PATH)


def load_archive_json():
    if not os.path.exists(ARCHIVE_PATH):
        return {}
    try:
        with open(ARCHIVE_PATH, "r") as f:
            raw = json.load(f)
        archive = {}
        for k, v in raw.items():
            key = tuple(ast.literal_eval(k)) if k.startswith("(") else k
            if isinstance(v, list):  # legacy format {key: [y, e]}
                archive[key] = {"obj": np.array(v, dtype=np.float64), "img_dir": None}
            else:
                archive[key] = {
                    "obj": np.array(v["obj"], dtype=np.float64),
                    "img_dir": v.get("img_dir", None),
                }
        return archive
    except Exception as e:
        print(f"Warning: failed to load archive ({e}); rebuilding.")
        return {}


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def run_nsga2():
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    print(f">>> NSGA-II | device: {device} | seed: {SEED}")
    print(f">>> population: {POP_SIZE} | max generations: {MAX_GENERATIONS} | "
          f"checkpoint every {SAVE_EVERY} gen")

    state = load_checkpoint()
    if state is not None:
        print(f">>> resuming from generation {state['generation']} ...")
        start_gen = state["generation"]
        pop = state["pop"]
        objs = state["objs"]
        archive = state["archive"]
        hv_history = state["hv_history"]
        used_keys = state["used_keys"]
        init_Y = state.get("init_Y", None)
        set_rng_state(state["rng_state"])  # reproduce the original run exactly
        pareto_mask = get_pareto_mask(objs)
        print(f"    resumed HV={hv_history[-1]:.4f}, Pareto={pareto_mask.sum()}, "
              f"archive={len(archive)}")
    else:
        print(">>> no checkpoint; starting fresh ...")
        start_gen = 0

        init_path = config.INITIAL_POP_CSV
        if not os.path.exists(init_path):
            raise FileNotFoundError(f"Initial population not found: {init_path}")

        df_init = pd.read_csv(init_path)
        init_X = df_init[["T1", "t1", "T2", "t2"]].values.astype(np.float32)
        init_Y = df_init[["Yield_Strength", "Elongation"]].values.astype(np.float64)
        init_X = quantize(init_X)

        archive = load_archive_json()
        if len(archive) == 0:
            for x, y in zip(init_X, init_Y):
                archive[get_grid_key(x)] = {"obj": y.copy(), "img_dir": None}
            save_archive_json(archive)
            print(f">>> archive created with {len(init_X)} initial experimental points")
        else:
            print(f">>> archive loaded with {len(archive)} entries")

        unique_init = []
        used_keys = set()
        for x in init_X:
            k = get_grid_key(x)
            if k not in used_keys:
                unique_init.append(x.copy())
                used_keys.add(k)

        pop_list = []
        np.random.shuffle(unique_init)
        for x in unique_init:
            if len(pop_list) < POP_SIZE:
                pop_list.append(x.copy())

        trial = 0
        while len(pop_list) < POP_SIZE and trial < 5000:
            rnd = np.random.rand(4) * (BOUNDS_HIGH - BOUNDS_LOW) + BOUNDS_LOW
            rnd = quantize(rnd)
            k = get_grid_key(rnd)
            if k not in used_keys:
                pop_list.append(rnd)
                used_keys.add(k)
            trial += 1

        if len(pop_list) < POP_SIZE:
            raise RuntimeError(f"Could not fill population size {POP_SIZE}")

        pop = np.array(pop_list, dtype=np.float32)
        objs = eval_population(pop, archive)

        hv_history = []
        archive_Y = np.array([v["obj"] for v in archive.values()], dtype=np.float64)
        archive_pareto_mask = get_pareto_mask(archive_Y)
        hv_history.append(compute_hv_2d(archive_Y[archive_pareto_mask]))
        print(f"\n>>> initial HV: {hv_history[-1]:.4f} | "
              f"archive Pareto solutions: {archive_pareto_mask.sum()}")

    # ---- NSGA-II generations ----
    for gen in range(start_gen, MAX_GENERATIONS):
        ranks, fronts = non_dominated_sort(objs)
        dist = crowding_distance(objs, fronts)

        mating_pool = tournament_selection(pop, ranks, dist, k=2)
        offspring_list = []
        i = 0
        max_trials = POP_SIZE * 10
        trial_count = 0

        while len(offspring_list) < POP_SIZE and trial_count < max_trials:
            p1 = mating_pool[i % len(mating_pool)]
            p2 = mating_pool[(i + 1) % len(mating_pool)]
            c1, c2 = sbx_crossover(p1, p2, BOUNDS_LOW, BOUNDS_HIGH, ETA_C, P_CROSS)
            c1 = poly_mutation(c1, BOUNDS_LOW, BOUNDS_HIGH, ETA_M, P_MUT)
            c2 = poly_mutation(c2, BOUNDS_LOW, BOUNDS_HIGH, ETA_M, P_MUT)
            c1, c2 = quantize(c1), quantize(c2)

            for c in [c1, c2]:
                if len(offspring_list) >= POP_SIZE:
                    break
                k = get_grid_key(c)
                if k not in used_keys and k not in archive:
                    offspring_list.append(c.copy())
                    used_keys.add(k)
            i += 2
            trial_count += 1

        fill_trials = 0
        while len(offspring_list) < POP_SIZE and fill_trials < 10000:
            rnd = np.random.rand(4) * (BOUNDS_HIGH - BOUNDS_LOW) + BOUNDS_LOW
            rnd = quantize(rnd)
            k = get_grid_key(rnd)
            if k not in used_keys and k not in archive:
                offspring_list.append(rnd.copy())
                used_keys.add(k)
            fill_trials += 1

        if len(offspring_list) < POP_SIZE:
            raise RuntimeError("Random fill could not complete the offspring population; "
                               "check bounds and step size.")

        offspring = np.array(offspring_list, dtype=np.float32)
        off_objs = eval_population(offspring, archive)

        combined_pop = np.vstack([pop, offspring])
        combined_objs = np.vstack([objs, off_objs])
        combined_pop, combined_objs = unique_by_grid(combined_pop, combined_objs)
        pop, objs = environmental_selection(combined_pop, combined_objs, POP_SIZE)
        used_keys = {get_grid_key(x) for x in pop}

        archive_Y = np.array([v["obj"] for v in archive.values()], dtype=np.float64)
        archive_pareto_mask = get_pareto_mask(archive_Y)
        hv = compute_hv_2d(archive_Y[archive_pareto_mask])
        hv_history.append(hv)

        best_yield = archive_Y[:, 0].max()
        best_elong = archive_Y[:, 1].max()
        print(f"Gen {gen + 1:02d}: HV={hv:.4f} | Pareto={archive_pareto_mask.sum():2d} | "
              f"Best_Y={best_yield:.1f} | Best_E={best_elong:.2f} | Archive={len(archive)}")

        current_state = {
            "generation": gen + 1,
            "pop": pop.copy(),
            "objs": objs.copy(),
            "archive": archive.copy(),
            "hv_history": hv_history.copy(),
            "used_keys": used_keys.copy(),
            "init_Y": init_Y.copy() if init_Y is not None else None,
            "rng_state": get_rng_state(),
        }
        if (gen + 1) % SAVE_EVERY == 0:
            save_checkpoint(current_state, gen + 1)
            save_archive_json(archive)

    save_archive_json(archive)

    # ---- Save results from the archive Pareto front ----
    all_X = np.array([np.array(k) * QUANT_STEPS for k in archive.keys()], dtype=np.float32)
    all_Y = np.array([v["obj"] for v in archive.values()], dtype=np.float64)

    archive_pareto_mask = get_pareto_mask(all_Y)
    final_pareto_X = all_X[archive_pareto_mask]
    final_pareto_Y = all_Y[archive_pareto_mask]

    df_all = pd.DataFrame(
        np.hstack([all_X, all_Y]),
        columns=["T1", "t1", "T2", "t2", "Yield_Strength", "Elongation"],
    )
    df_all.to_csv(os.path.join(OUTPUT_DIR, "NSGA2_All_Results.csv"), index=False)

    df_pareto = pd.DataFrame(
        np.hstack([final_pareto_X, final_pareto_Y]),
        columns=["T1", "t1", "T2", "t2", "Yield_Strength", "Elongation"],
    )
    df_pareto.to_csv(os.path.join(OUTPUT_DIR, "NSGA2_Pareto_Front.csv"), index=False)

    np.save(os.path.join(OUTPUT_DIR, "NSGA2_HV_History.npy"), np.array(hv_history))
    np.save(os.path.join(OUTPUT_DIR, "NSGA2_Pareto_Y.npy"), final_pareto_Y)

    init_Y_plot = init_Y if init_Y is not None else np.empty((0, 2), dtype=np.float64)
    np.save(os.path.join(OUTPUT_DIR, "NSGA2_Init_Y.npy"), init_Y_plot)

    # ---- Copy Pareto validation images from the archive ----
    print("\n>>> collecting Pareto-front validation images from the archive ...")
    pareto_img_dir = os.path.join(OUTPUT_DIR, "pareto_images")
    os.makedirs(pareto_img_dir, exist_ok=True)

    missing_count = 0
    for idx, x in enumerate(final_pareto_X):
        entry = archive.get(get_grid_key(x), {})
        src_dir = entry.get("img_dir", None)
        if src_dir and os.path.exists(src_dir):
            for fname in sorted(os.listdir(src_dir)):
                if fname.endswith(".png"):
                    src = os.path.join(src_dir, fname)
                    dst = os.path.join(pareto_img_dir, f"pareto_{idx + 1:02d}_{fname}")
                    shutil.copy2(src, dst)
        else:
            missing_count += 1

    if missing_count > 0:
        print(f"  Warning: {missing_count} Pareto points have no archived images.")

    # ---- Plot 1: Pareto front ----
    fig, ax = plt.subplots(figsize=(7, 6), dpi=600)
    ax.scatter(init_Y_plot[:, 0], init_Y_plot[:, 1], color="#8ebcdb",
               edgecolors="#2c3e50", s=80, alpha=0.7, linewidth=1.2,
               label="Initial points", zorder=2)
    if len(final_pareto_Y) > 0:
        pareto_sorted = final_pareto_Y[np.argsort(final_pareto_Y[:, 0])]
        ax.scatter(pareto_sorted[:, 0], pareto_sorted[:, 1], marker="s", c="#fe9f69",
                   alpha=0.5, s=120, edgecolors="black", linewidth=1.2,
                   label="Pareto front", zorder=4)
        ax.step(pareto_sorted[:, 0], pareto_sorted[:, 1], where="pre", linestyle="--",
                linewidth=2, alpha=0.8, color="grey", zorder=3)
    ax.set_xlabel("Yield strength (MPa)", fontsize=22, fontweight="bold", labelpad=10, color="black")
    ax.set_ylabel("Uniform elongation (%)", fontsize=22, fontweight="bold", labelpad=10, color="black")
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")
    ax.tick_params(axis="x", which="major", direction="in", bottom=True, top=False,
                   length=6, width=1.2, labelsize=20, colors="black")
    ax.tick_params(axis="y", which="major", direction="in", left=True, right=False,
                   length=6, width=1.2, labelsize=20, colors="black")
    ax.minorticks_off()
    ax.legend(fontsize=20, loc="lower left", frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "NSGA2_Pareto_Front.png"),
                bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)

    # ---- Plot 2: HV convergence curve ----
    fig, ax = plt.subplots(figsize=(7, 6), dpi=600)
    iterations = np.arange(len(hv_history))
    ax.plot(iterations, hv_history, color="#8ebcdb", linewidth=4.0, zorder=3)
    ax.set_xlabel("Generation (0 = initial data)", fontsize=22, fontweight="bold",
                  labelpad=10, color="black")
    ax.set_ylabel("Hypervolume indicator", fontsize=22, fontweight="bold",
                  labelpad=10, color="black")
    ax.set_xlim(left=0)
    for spine in ax.spines.values():
        spine.set_linewidth(2)
        spine.set_color("black")
    ax.tick_params(axis="x", which="major", direction="in", bottom=True, top=False,
                   length=6, width=1.2, labelsize=20, colors="black")
    ax.tick_params(axis="y", which="major", direction="in", left=True, right=False,
                   length=6, width=1.2, labelsize=20, colors="black")
    ax.minorticks_off()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "NSGA2_HV_Convergence.png"),
                bbox_inches="tight", dpi=600, facecolor="white")
    plt.close(fig)

    print("\n>>> NSGA-II complete. Outputs:")
    print(f"  1. all results CSV   : {OUTPUT_DIR}/NSGA2_All_Results.csv")
    print(f"  2. Pareto front CSV  : {OUTPUT_DIR}/NSGA2_Pareto_Front.csv")
    print(f"  3. HV history NPY    : {OUTPUT_DIR}/NSGA2_HV_History.npy")
    print(f"  4. Pareto Y NPY      : {OUTPUT_DIR}/NSGA2_Pareto_Y.npy")
    print(f"  5. initial Y NPY     : {OUTPUT_DIR}/NSGA2_Init_Y.npy")
    print(f"  6. Pareto front plot : {OUTPUT_DIR}/NSGA2_Pareto_Front.png")
    print(f"  7. HV convergence    : {OUTPUT_DIR}/NSGA2_HV_Convergence.png")
    print(f"  8. archived images   : {ARCHIVE_IMG_DIR}/")
    print(f"  9. Pareto images     : {pareto_img_dir}/")
    print(f" 10. archive JSON      : {ARCHIVE_PATH}")
    print(f" 11. checkpoint state  : {STATE_PATH}")


if __name__ == "__main__":
    run_nsga2()
