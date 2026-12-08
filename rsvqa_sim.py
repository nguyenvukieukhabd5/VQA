# -*- coding: utf-8 -*-
"""Bo du lieu VQA vien tham da phuong thuc mo phong (Mini-RSVQA-Sim)."""
import numpy as np
from scipy import ndimage as ndi

CLASSES = ["water", "vegetation", "buildings", "soil"]
AREA_TYPES = ["urban", "coastal", "forest", "farmland"]
PRIORS = {"urban":    [0.08, 0.17, 0.55, 0.20],
          "coastal":  [0.40, 0.20, 0.15, 0.25],
          "forest":   [0.10, 0.68, 0.07, 0.15],
          "farmland": [0.08, 0.37, 0.10, 0.45]}
RGB = np.array([[0.10, 0.25, 0.50], [0.15, 0.50, 0.20], [0.62, 0.58, 0.55], [0.55, 0.42, 0.28]])
MS = np.array([[0.08, 0.12, 0.10, 0.04],
               [0.05, 0.10, 0.06, 0.55],
               [0.25, 0.28, 0.30, 0.32],
               [0.18, 0.25, 0.32, 0.38]])
SAR_DB = np.array([[-22., -29.], [-13., -19.], [-6., -14.], [-17., -24.]])
REG, PATCH, CTX = 96, 48, 24
ANSWERS = ["yes", "no", "0", "1", "2", "3+", "water", "vegetation", "buildings", "soil",
           "0-25", "25-50", "50-75", "75-100", "urban", "coastal", "forest", "farmland"]
A2I = {a: i for i, a in enumerate(ANSWERS)}
QTYPES = ["presence", "count", "comparison", "land_cover", "percentage", "area_type"]
TEMPL = {
    "presence":   ["is there {c} in the image ?", "does the image contain {c} ?"],
    "count":      ["how many {c} areas are in the image ?", "what is the number of {c} areas ?"],
    "comparison": ["are there more {c} than {d} ?", "is the area of {c} larger than {d} ?"],
    "land_cover": ["which land cover occupies the largest area ?", "what is the dominant land cover ?",
                   "which land cover occupies the smallest area ?"],
    "percentage": ["what percentage of the image is {c} ?", "how much of the image is covered by {c} ?"],
    "area_type":  ["what kind of area is shown in the image ?", "what is the type of the surrounding region ?"],
}
VOCAB = ["<pad>"] + sorted({w for t in TEMPL.values() for s in t for w in s.replace("{c}", "").replace("{d}", "").split()}
                           | set(CLASSES))
W2I = {w: i for i, w in enumerate(VOCAB)}
MAXLEN = 12

def smooth_field(rng, size=REG, grid=6):
    return ndi.zoom(rng.normal(size=(grid, grid)), size / grid, order=1)

def make_region(rng, atype):
    prior = rng.dirichlet(np.array(PRIORS[atype]) * 10 + 0.5)
    score = np.stack([2.2 * smooth_field(rng, grid=5) + 1.0 * smooth_field(rng, grid=12) + np.log(p + 1e-3) * 1.3
                      for p in prior])
    return score.argmax(0)

def components(mask, min_px=15):
    lab, n = ndi.label(mask)
    if n == 0: return 0
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    return int((sizes >= min_px).sum())

def render(rng, lc, cloud_prob):
    h = REG
    tex = ndi.zoom(rng.normal(size=(h // 2, h // 2)), 2, order=1)
    rgb_full = RGB[lc] + 0.06 * rng.normal(size=(h, h, 3)) + (lc == 2)[..., None] * 0.10 * tex[..., None]
    rgb_full = rgb_full * (0.9 + 0.2 * rng.random())
    ms_full = MS[lc] + 0.04 * rng.normal(size=(h, h, 4))
    cloud = np.zeros((h, h))
    if rng.random() < cloud_prob:
        f = smooth_field(rng, grid=4) + 0.5 * smooth_field(rng, grid=10)
        thr = np.quantile(f, rng.uniform(0.35, 0.7))
        cloud = np.clip((f - thr) * 3.0, 0, 1) * 0.95
    rgb_full = rgb_full * (1 - cloud[..., None]) + 0.92 * cloud[..., None]
    ms_full = ms_full * (1 - cloud[..., None]) + 0.60 * cloud[..., None]
    o = (REG - PATCH) // 2
    vhr = np.clip(rgb_full[o:o + PATCH, o:o + PATCH], 0, 1)
    ms = np.clip(ms_full.reshape(CTX, 4, CTX, 4, 4).mean((1, 3)), 0, 1)
    db = SAR_DB[lc] + 2.8 * rng.normal(size=(h, h, 2)) + (lc == 2)[..., None] * 2.5 * rng.normal(size=(h, h, 2))
    sar = db.reshape(CTX, 4, CTX, 4, 2).mean((1, 3))
    sar = (sar + 17.) / 8.
    return vhr.astype(np.float32), ms.astype(np.float32), sar.astype(np.float32), float(cloud.mean())

def tokenize(s):
    ids = [W2I[w] for w in s.split()][:MAXLEN]
    return ids + [0] * (MAXLEN - len(ids))

def make_questions(rng, lc, atype):
    p = lc[(REG - PATCH) // 2:(REG - PATCH) // 2 + PATCH, (REG - PATCH) // 2:(REG - PATCH) // 2 + PATCH]
    area = np.array([(p == k).mean() for k in range(4)])
    qs = []
    present = [k for k in range(4) if area[k] >= 0.04]; absent = [k for k in range(4) if area[k] < 0.04]
    want_yes = rng.random() < 0.5
    pool = present if (want_yes and present) or not absent else absent
    c = int(rng.choice(pool))
    qs.append(("presence", TEMPL["presence"][rng.integers(2)].format(c=CLASSES[c]), "yes" if area[c] >= 0.04 else "no"))
    c = int(rng.choice([0, 1, 2]))
    n = components(p == c)
    qs.append(("count", TEMPL["count"][rng.integers(2)].format(c=CLASSES[c]), str(n) if n < 3 else "3+"))
    c, d = rng.choice(4, 2, replace=False)
    qs.append(("comparison", TEMPL["comparison"][rng.integers(2)].format(c=CLASSES[c], d=CLASSES[d]),
               "yes" if area[c] > area[d] else "no"))
    t = int(rng.integers(3))
    if t == 2:
        cand = [k for k in range(4) if area[k] > 0]; k = min(cand, key=lambda j: area[j])
    else:
        k = int(area.argmax())
    qs.append(("land_cover", TEMPL["land_cover"][t], CLASSES[k]))
    c = int(rng.integers(4)); b = min(int(area[c] * 4), 3)
    qs.append(("percentage", TEMPL["percentage"][rng.integers(2)].format(c=CLASSES[c]), ["0-25", "25-50", "50-75", "75-100"][b]))
    qs.append(("area_type", TEMPL["area_type"][rng.integers(2)], atype))
    return qs

def generate(n, seed, cloud_prob=0.3, force_cloud=None):
    rng = np.random.default_rng(seed)
    V = np.zeros((n, PATCH, PATCH, 3), np.float32); M = np.zeros((n, CTX, CTX, 4), np.float32)
    S = np.zeros((n, CTX, CTX, 2), np.float32); Q = np.zeros((n, 6, MAXLEN), np.int32); Y = np.zeros((n, 6), np.int32)
    cl = np.zeros(n, np.float32)
    for i in range(n):
        atype = AREA_TYPES[i % 4]
        lc = make_region(rng, atype)
        V[i], M[i], S[i], cl[i] = render(rng, lc, cloud_prob if force_cloud is None else force_cloud)
        for j, (qt, text, ans) in enumerate(make_questions(rng, lc, atype)):
            Q[i, j] = tokenize(text); Y[i, j] = A2I[ans]
    perm = rng.permutation(n)
    return dict(vhr=V[perm], ms=M[perm], sar=S[perm], q=Q[perm], y=Y[perm], cloud=cl[perm])

def sample_text(rng_seed=0, k=6):
    rng = np.random.default_rng(rng_seed); atype = "coastal"; lc = make_region(rng, atype)
    return lc, make_questions(rng, lc, atype)
