# -*- coding: utf-8 -*-
"""Huan luyen va danh gia cac mo hinh VQA tren Mini-RSVQA-Sim."""
import os, time, json, numpy as np
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
import rsvqa_sim as R

N_TRAIN, N_VAL, N_TEST = (int(os.environ.get(k, v)) for k, v in [("N_TRAIN", 4000), ("N_VAL", 500), ("N_TEST", 1000)])
SEEDS = [int(s) for s in os.environ.get("SEEDS", "0,1,2").split(",")]
EPOCHS = int(os.environ.get("EPOCHS", 12))
MODEL_NAMES = os.environ.get("MODELS", "blind,vhr,vhr_ms,vhr_sar,ms_sar,full").split(",")
USES = {"blind": (), "vhr": ("vhr",), "vhr_ms": ("vhr", "ms"), "vhr_sar": ("vhr", "sar"),
        "ms_sar": ("ms", "sar"), "full": ("vhr", "ms", "sar")}
SHAPES = {"vhr": (R.PATCH, R.PATCH, 3), "ms": (R.CTX, R.CTX, 4), "sar": (R.CTX, R.CTX, 2)}
NA = len(R.ANSWERS)

def load_split(name, n, seed, **kw):
    path = f"data/{name}_{n}.npz"
    if not os.path.exists(path):
        os.makedirs("data", exist_ok=True); d = R.generate(n, seed, **kw)
        np.savez_compressed(path, vhr=np.round(d["vhr"] * 255).astype(np.uint8), ms=np.round(d["ms"] * 255).astype(np.uint8),
                            sar=d["sar"].astype(np.float16), q=d["q"].astype(np.int8), y=d["y"].astype(np.int8), cloud=d["cloud"])
    z = np.load(path)
    return dict(vhr=z["vhr"].astype(np.float32) / 255, ms=z["ms"].astype(np.float32) / 255, sar=z["sar"].astype(np.float32),
                q=z["q"].astype(np.int32), y=z["y"].astype(np.int32), cloud=z["cloud"])

def encoder(shape, name):
    x = i = layers.Input(shape)
    for f in (16, 32, 64) if shape[0] == R.PATCH else (16, 32):
        x = layers.Conv2D(f, 3, padding="same", activation="relu")(x); x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x); x = layers.Dense(128, activation="relu")(x)
    return models.Model(i, x, name=name)

def build(uses):
    q_in = layers.Input((6, R.MAXLEN), dtype="int32", name="q")
    qenc = models.Sequential([layers.Embedding(len(R.VOCAB), 48, mask_zero=True), layers.GRU(128)])
    qf = layers.TimeDistributed(qenc)(q_in)
    inputs = {"q": q_in}
    if uses:
        feats = []
        for u in uses:
            inputs[u] = layers.Input(SHAPES[u], name=u); feats.append(encoder(SHAPES[u], "enc_" + u)(inputs[u]))
        v = feats[0] if len(feats) == 1 else layers.Concatenate()(feats)
        v = layers.Dense(128, activation="relu")(v)
        v = layers.Lambda(lambda t: tf.repeat(t[:, None, :], 6, axis=1))(v)
        h = layers.Multiply()([v, qf])
    else:
        h = qf
    h = layers.Dense(256, activation="relu")(h); h = layers.Dropout(0.3)(h)
    out = layers.Dense(NA, activation="softmax")(h)
    return models.Model(inputs, out)

def split_inputs(d, uses):
    x = {"q": d["q"]}
    for u in uses: x[u] = d[u]
    return x

def metrics(model, d, uses):
    p = model.predict(split_inputs(d, uses), batch_size=64, verbose=0).argmax(-1)
    ok = (p == d["y"])
    per_type = ok.mean(0)
    return dict(OA=float(ok.mean()), AA=float(per_type.mean()), per_type={t: float(a) for t, a in zip(R.QTYPES, per_type)})

if __name__ == "__main__":
    t0 = time.time()
    train = load_split("train", N_TRAIN, 100, cloud_prob=0.3); val = load_split("val", N_VAL, 101, cloud_prob=0.3)
    tests = {"sach_may": load_split("test_sach_may", N_TEST, 102, force_cloud=0.0),
             "co_may": load_split("test_co_may", N_TEST, 103, force_cloud=1.0)}
    print(f"Sinh du lieu: {time.time() - t0:.1f}s | train {N_TRAIN} canh x 6 cau hoi", flush=True)
    OUTF = os.environ.get("OUT", "ket_qua_vqa.json"); BUDGET = float(os.environ.get("BUDGET", 1e9))
    results = json.load(open(OUTF)) if os.path.exists(OUTF) else []
    done = {(r["model"], r["seed"]) for r in results}
    for name in MODEL_NAMES:
        uses = USES[name]
        for seed in SEEDS:
            if (name, seed) in done: continue
            if time.time() - t0 > BUDGET: print("Het ngan sach thoi gian, chay lai de tiep tuc."); raise SystemExit
            tf.keras.utils.set_random_seed(seed)
            m = build(uses); m.compile(tf.keras.optimizers.Adam(2e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
            es = callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
            t1 = time.time()
            h = m.fit(split_inputs(train, uses), train["y"], validation_data=(split_inputs(val, uses), val["y"]),
                      epochs=EPOCHS, batch_size=32, callbacks=[es], verbose=0)
            tt = time.time() - t1
            row = dict(model=name, seed=seed, epochs=len(h.history["loss"]), train_time_s=round(tt, 1),
                       params=int(m.count_params()),
                       history={k: [float(x) for x in v] for k, v in h.history.items()})
            for cond, d in tests.items(): row[cond] = metrics(m, d, uses)
            results.append(row)
            print(f"{name:8s} seed={seed} ep={row['epochs']:2d} t={tt:6.1f}s  OA sach={row['sach_may']['OA']:.4f} "
                  f"co_may={row['co_may']['OA']:.4f}  AA sach={row['sach_may']['AA']:.4f}", flush=True)
            json.dump(results, open(OUTF, "w"), ensure_ascii=False)
    print("Tong thoi gian:", round(time.time() - t0), "s")
