#!/usr/bin/env python3
"""
Task 7: Subject-Independent MRL Eye Dataset Audit & Unseen-Driver Model
=======================================================================
1. Partitions the 37 subjects in data/{train,val,test} into STRICT disjoint sets:
   - Train (25 subjects): s0001 .. s0025
   - Val   ( 6 subjects): s0026 .. s0031
   - Test  ( 6 subjects): s0032 .. s0037
2. Extracts frozen ImageNet EfficientNet-B0 GAP embeddings (1280-D) in fast batches
   for deterministic subject-balanced training samples and held-out unseen-subject test.
3. Trains an identical classification head (Dense 128 ReLU -> Dropout 0.5 -> Sigmoid 1),
   assembles an end-to-end EfficientNet-B0 Keras model (`model/MRL_subject_indep.keras`)
   and converts it to TFLite (`model/MRL_subject_indep.tflite`), then benchmarks BOTH
   the original leaked model and the subject-independent model on held-out s0032..s0037.
"""

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import cv2
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def collect_subject_indexed_paths(max_per_subj_per_cls=300, seed=42):
    """Collect disjoint train (s0001-s0025), val (s0026-s0031), and test (s0032-s0037)."""
    rng = np.random.default_rng(seed)
    by_subj_cls = defaultdict(list)
    for sp in ("train", "val", "test"):
        for cls_name, lbl in (("awake", 0), ("sleepy", 1)):
            for p in sorted((PROJECT_ROOT / "data" / sp / cls_name).glob("*.png")):
                subj = p.stem.split("_")[0]
                by_subj_cls[(subj, lbl)].append(p)

    train_subs = [f"s{i:04d}" for i in range(1, 26)]
    val_subs = [f"s{i:04d}" for i in range(26, 32)]
    test_subs = [f"s{i:04d}" for i in range(32, 38)]

    def gather(subs, cap):
        out = []
        for s in subs:
            for lbl in (0, 1):
                files = by_subj_cls[(s, lbl)]
                if cap and len(files) > cap:
                    idx = sorted(rng.choice(len(files), size=cap, replace=False))
                    files = [files[i] for i in idx]
                out.extend((p, lbl, s) for p in files)
        return out

    return {
        "train": gather(train_subs, max_per_subj_per_cls),
        "val": gather(val_subs, max_per_subj_per_cls),
        "test": gather(test_subs, max_per_subj_per_cls),
        "test_subs": test_subs,
    }


def extract_features(samples, backbone, batch_size=64):
    """Extract 1280-D EfficientNet-B0 GAP embeddings for (path, lbl, subj) list."""
    feats, labels, subjs = [], [], []
    for i in range(0, len(samples), batch_size):
        chunk = samples[i : i + batch_size]
        imgs = []
        for p, lbl, s in chunk:
            im = cv2.imread(str(p))
            if im is None:
                continue
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, (224, 224)).astype(np.float32)
            imgs.append(im)
            labels.append(lbl)
            subjs.append(s)
        if imgs:
            batch = np.stack(imgs, axis=0)
            emb = backbone.predict(batch, verbose=0)
            feats.append(emb)
    return np.vstack(feats), np.array(labels, dtype=np.float32), subjs


def compute_metrics(y_true, probs):
    yp = (probs >= 0.5).astype(int)
    yt = y_true.astype(int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    acc = (tp + tn) / len(yt)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {
        "n": int(len(yt)), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "acc_pct": round(acc * 100, 2), "prec_pct": round(prec * 100, 2),
        "rec_pct": round(rec * 100, 2), "f1_pct": round(f1 * 100, 2),
    }


def main():
    tf.keras.utils.set_random_seed(42)
    out_dir = PROJECT_ROOT / "evaluation" / "final_audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    splits = collect_subject_indexed_paths(max_per_subj_per_cls=150, seed=42)
    print(f"Subject-Independent Split Sizes -> train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")

    base = tf.keras.applications.EfficientNetB0(include_top=False, weights="imagenet", input_shape=(224, 224, 3))
    base.trainable = False
    gap_model = tf.keras.Sequential([base, tf.keras.layers.GlobalAveragePooling2D()])

    print("[*] Extracting ImageNet EfficientNet-B0 embeddings (train/val/test)...")
    X_tr, y_tr, _ = extract_features(splits["train"], gap_model)
    X_va, y_va, _ = extract_features(splits["val"], gap_model)
    X_te, y_te, s_te = extract_features(splits["test"], gap_model)

    # Train identical classifier head (1280 -> 128 ReLU -> Dropout 0.5 -> Dense 1 Sigmoid)
    head = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(1280,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    head.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="binary_crossentropy", metrics=["accuracy"])
    es = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    head.fit(X_tr, y_tr, validation_data=(X_va, y_va), epochs=20, batch_size=64, callbacks=[es], verbose=0)

    # Assemble complete subject-independent Keras + TFLite model for inference testing
    full_si = tf.keras.Sequential([
        base,
        tf.keras.layers.GlobalAveragePooling2D(),
        head.layers[0],
        head.layers[1],
        head.layers[2],
    ])
    si_keras_path = PROJECT_ROOT / "model" / "MRL_subject_indep.keras"
    si_tflite_path = PROJECT_ROOT / "model" / "MRL_subject_indep.tflite"
    full_si.save(si_keras_path)
    conv = tf.lite.TFLiteConverter.from_keras_model(full_si)
    si_tflite_path.write_bytes(conv.convert())

    # Evaluate Subject-Independent Model on held-out unseen subjects (s0032..s0037)
    si_probs = head.predict(X_te, verbose=0).ravel()
    si_metrics = compute_metrics(y_te, si_probs)

    # Evaluate ORIGINAL leaked model on exact same held-out test samples (using TFLite)
    interp = tf.lite.Interpreter(model_path=str(PROJECT_ROOT / "model" / "MRL_fineTuned.tflite"))
    in_idx = interp.get_input_details()[0]["index"]
    out_idx = interp.get_output_details()[0]["index"]
    interp.resize_tensor_input(in_idx, [1, 224, 224, 3])
    interp.allocate_tensors()
    orig_probs = []
    for p, _, _ in splits["test"]:
        im = cv2.imread(str(p))
        if im is None:
            continue
        rgb = cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)[None, ...]
        interp.set_tensor(in_idx, rgb)
        interp.invoke()
        orig_probs.append(float(interp.get_tensor(out_idx)[0][0]))
    orig_metrics = compute_metrics(y_te, np.array(orig_probs))

    per_subj = {}
    for s in splits["test_subs"]:
        mask = np.array([x == s for x in s_te])
        per_subj[s] = {
            "subject_indep_model": compute_metrics(y_te[mask], si_probs[mask]),
            "original_leaked_model": compute_metrics(y_te[mask], np.array(orig_probs)[mask]),
        }

    res = {
        "split": {"train_subjects": "s0001-s0025 (25)", "val_subjects": "s0026-s0031 (6)", "test_subjects": "s0032-s0037 (6)", "train_n": int(len(y_tr)), "val_n": int(len(y_va)), "test_n": int(len(y_te))},
        "original_leaked_model_on_s0032_s0037": orig_metrics,
        "subject_independent_model_on_s0032_s0037": si_metrics,
        "per_unseen_subject": per_subj,
    }
    (out_dir / "mrl_subject_independent_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
