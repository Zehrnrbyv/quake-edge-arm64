"""Train the embedded 1D-CNN P-wave vs False-Trigger classifier & export INT8 weights.

Architecture (designed for 16-byte aligned ARM64 NEON / SDOT kernels, NHWC layout):
  Input:  256 x 4  int8   ([hp_Z, hp_N, hp_E, L1_env], 2.56 s @ 100 Hz)
  Conv1:  4 -> 16, K=8, stride=2, pad=3  (dot len = 32)  -> ReLU -> MaxPool(2) -> 64 x 16
  Conv2: 16 -> 32, K=5, stride=1, pad=2  (dot len = 80)  -> ReLU -> MaxPool(2) -> 32 x 32
  Conv3: 32 -> 32, K=5, stride=1, pad=2  (dot len = 160) -> ReLU               -> 32 x 32
  GAP:   GlobalAvgPool over 32 steps ((sum + 16) >> 5)                         -> 32
  Dense: 32 -> 2   (dot len = 32) -> [noise_logit, pwave_logit]

Total INT8 weights: 512 + 2560 + 5120 + 64 = 8,256 bytes (~8.1 KB).
Exports:
  - include/qe_weights.h   (const int8_t / int32_t C arrays, zero dynamic memory)
  - tests/golden_cnn.h     (bit-exact INT8 golden inputs & expected INT32 logits)
  - docs/img/cnn_eval.png  (confusion matrix & score distribution)
"""
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "dataset_tr.npz"
WEIGHTS_H = ROOT / "include" / "qe_weights.h"
GOLDEN_H = ROOT / "tests" / "golden_cnn.h"
PLOT_PATH = ROOT / "docs" / "img" / "cnn_eval.png"

SHIFT = 20


class QuakeCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(4, 16, kernel_size=8, stride=2, padding=3)
        self.pool1 = nn.MaxPool1d(2, stride=2)
        self.conv2 = nn.Conv1d(16, 32, kernel_size=5, stride=1, padding=2)
        self.pool2 = nn.MaxPool1d(2, stride=2)
        self.conv3 = nn.Conv1d(32, 32, kernel_size=5, stride=1, padding=2)
        self.fc = nn.Linear(32, 2)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor, collect_acts: bool = False):
        # x: (N, 4, 256) float in [-1, 1]
        a1 = self.relu(self.conv1(x))          # (N, 16, 128)
        p1 = self.pool1(a1)                    # (N, 16, 64)
        a2 = self.relu(self.conv2(p1))         # (N, 32, 64)
        p2 = self.pool2(a2)                    # (N, 32, 32)
        a3 = self.relu(self.conv3(p2))         # (N, 32, 32)
        gap = a3.mean(dim=2)                   # (N, 32)
        out = self.fc(gap)                     # (N, 2)
        if collect_acts:
            return out, (a1, a2, a3)
        return out


def event_level_split(ev_ids: np.ndarray, seed: int = 42):
    """Split strictly by earthquake event ID so zero leakage occurs across splits."""
    uniq = np.unique(ev_ids)
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)
    tr_ev = set(uniq[:n_train])
    va_ev = set(uniq[n_train : n_train + n_val])
    te_ev = set(uniq[n_train + n_val :])
    tr_idx = np.array([i for i, e in enumerate(ev_ids) if e in tr_ev])
    va_idx = np.array([i for i, e in enumerate(ev_ids) if e in va_ev])
    te_idx = np.array([i for i, e in enumerate(ev_ids) if e in te_ev])
    return tr_idx, va_idx, te_idx


def quantize_conv_nhwc(conv: nn.Conv1d, s_in: float, s_out: float):
    """Permute PyTorch (Cout, Cin, K) -> NHWC (Cout, K, Cin) and quantize to INT8/INT32."""
    w = conv.weight.detach().cpu().permute(0, 2, 1).contiguous().numpy()  # (Cout, K, Cin)
    b = conv.bias.detach().cpu().numpy()
    w_flat = w.reshape(w.shape[0], -1)
    w_max = float(np.max(np.abs(w_flat)))
    s_w = max(w_max / 127.0, 1e-8)
    q_w = np.clip(np.round(w_flat / s_w), -127, 127).astype(np.int8)
    q_b = np.round(b / (s_in * s_w)).astype(np.int32)
    mult = int(round((s_in * s_w / s_out) * (1 << SHIFT)))
    return q_w, q_b, mult, s_w


def sim_conv1d_int8(x_nhwc: np.ndarray, q_w: np.ndarray, q_b: np.ndarray,
                    mult: int, ksz: int, stride: int, pad: int) -> np.ndarray:
    """Bit-exact reference of the C / ARM64 integer-only 1D convolution + ReLU."""
    l_in, c_in = x_nhwc.shape
    c_out = q_w.shape[0]
    x_pad = np.zeros((l_in + 2 * pad, c_in), dtype=np.int8)
    x_pad[pad : pad + l_in] = x_nhwc
    l_out = (l_in + 2 * pad - ksz) // stride + 1
    out = np.zeros((l_out, c_out), dtype=np.int8)
    d_len = ksz * c_in
    flat_pad = x_pad.reshape(-1).astype(np.int32)
    w_i32 = q_w.astype(np.int32)

    for t in range(l_out):
        base = t * stride * c_in
        patch = flat_pad[base : base + d_len]
        acc = q_b + (w_i32 @ patch)  # exact int32 dot product
        for oc in range(c_out):
            v = int(acc[oc])
            if v <= 0:
                out[t, oc] = 0
            else:
                rq = (v * mult + (1 << (SHIFT - 1))) >> SHIFT
                out[t, oc] = 127 if rq > 127 else rq
    return out


def sim_maxpool2_int8(x_nhwc: np.ndarray) -> np.ndarray:
    l_in, ch = x_nhwc.shape
    return np.maximum(x_nhwc[0 : l_in : 2], x_nhwc[1 : l_in : 2])


def sim_full_int8(x_q: np.ndarray, params: dict) -> np.ndarray:
    """Run full integer-only inference on one (256, 4) int8 window -> (2,) int32 logits."""
    a1 = sim_conv1d_int8(x_q, params["w1"], params["b1"], params["m1"], ksz=8, stride=2, pad=3)
    p1 = sim_maxpool2_int8(a1)
    a2 = sim_conv1d_int8(p1, params["w2"], params["b2"], params["m2"], ksz=5, stride=1, pad=2)
    p2 = sim_maxpool2_int8(a2)
    a3 = sim_conv1d_int8(p2, params["w3"], params["b3"], params["m3"], ksz=5, stride=1, pad=2)
    # Global average pool over 32 steps: exact rounded right shift by 5
    gap = ((np.sum(a3.astype(np.int32), axis=0) + 16) >> 5).astype(np.int8)
    logits = params["bfc"] + (params["wfc"].astype(np.int32) @ gap.astype(np.int32))
    return logits.astype(np.int32)


def fmt_c_array(name: str, ctype: str, arr: np.ndarray, per_line: int = 16) -> str:
    flat = arr.reshape(-1)
    lines = [f"static const {ctype} {name}[{len(flat)}] __attribute__((aligned(16))) = {{"]
    for i in range(0, len(flat), per_line):
        chunk = ", ".join(str(int(v)) for v in flat[i : i + per_line])
        lines.append(f"    {chunk},")
    lines.append("};\n")
    return "\n".join(lines)


def main() -> None:
    torch.manual_seed(42)
    np.random.seed(42)

    d = np.load(DATA_PATH)
    X_i8 = d["X"]       # (N, 256, 4) int8
    y = d["y"]          # (N,)
    ev_ids = d["ev_ids"]

    tr_idx, va_idx, te_idx = event_level_split(ev_ids)
    print(f"Dataset split (by event): train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

    # PyTorch expects NCHW float in [-1, 1] with exact int8 grid (x_i8 / 127.0)
    X_f = np.transpose(X_i8.astype(np.float32) / 127.0, (0, 2, 1))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tr_ds = TensorDataset(torch.from_numpy(X_f[tr_idx]), torch.from_numpy(y[tr_idx]))
    va_x = torch.from_numpy(X_f[va_idx]).to(device)
    va_y = torch.from_numpy(y[va_idx]).to(device)
    te_x = torch.from_numpy(X_f[te_idx]).to(device)
    te_y = y[te_idx]

    loader = DataLoader(tr_ds, batch_size=32, shuffle=True)
    model = QuakeCNN().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
    crit = nn.CrossEntropyLoss()

    best_state = None
    best_val_acc = -1.0
    for ep in range(1, 46):
        model.train()
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            opt.zero_grad()
            loss = crit(model(bx), by)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            v_pred = model(va_x).argmax(dim=1)
            v_acc = float((v_pred == va_y).float().mean().item())
            if v_acc >= best_val_acc:
                best_val_acc = v_acc
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.cpu().eval()

    with torch.no_grad():
        fp_logits_te = model(te_x.cpu()).numpy()
        fp_preds = fp_logits_te.argmax(axis=1)
        fp_acc = float(np.mean(fp_preds == te_y))
        _, (a1_cal, a2_cal, a3_cal) = model(torch.from_numpy(X_f[tr_idx]), collect_acts=True)

    print(f"FP32 accuracy: val={best_val_acc * 100:.2f}%, unseen-events test={fp_acc * 100:.2f}%")

    # Calibrate post-ReLU activation scales (99.9th percentile)
    s_x0 = 1.0 / 127.0
    s_a1 = max(float(np.percentile(a1_cal.numpy(), 99.9)) / 127.0, 1e-6)
    s_a2 = max(float(np.percentile(a2_cal.numpy(), 99.9)) / 127.0, 1e-6)
    s_a3 = max(float(np.percentile(a3_cal.numpy(), 99.9)) / 127.0, 1e-6)

    w1, b1, m1, _ = quantize_conv_nhwc(model.conv1, s_x0, s_a1)
    w2, b2, m2, _ = quantize_conv_nhwc(model.conv2, s_a1, s_a2)
    w3, b3, m3, _ = quantize_conv_nhwc(model.conv3, s_a2, s_a3)

    fc_w = model.fc.weight.detach().numpy()  # (2, 32)
    fc_b = model.fc.bias.detach().numpy()    # (2,)
    s_wfc = max(float(np.max(np.abs(fc_w))) / 127.0, 1e-8)
    wfc = np.clip(np.round(fc_w / s_wfc), -127, 127).astype(np.int8)
    bfc = np.round(fc_b / (s_a3 * s_wfc)).astype(np.int32)
    logit_scale = float(s_a3 * s_wfc)

    params = {"w1": w1, "b1": b1, "m1": m1,
              "w2": w2, "b2": b2, "m2": m2,
              "w3": w3, "b3": b3, "m3": m3,
              "wfc": wfc, "bfc": bfc, "logit_scale": logit_scale}

    # Evaluate bit-exact INT8 integer-only simulator on unseen test split
    i8_logits = np.stack([sim_full_int8(X_i8[idx], params) for idx in te_idx], axis=0)
    i8_preds = (i8_logits[:, 1] > i8_logits[:, 0]).astype(np.int64)
    i8_acc = float(np.mean(i8_preds == te_y))

    tp = int(np.sum((i8_preds == 1) & (te_y == 1)))
    tn = int(np.sum((i8_preds == 0) & (te_y == 0)))
    fp = int(np.sum((i8_preds == 1) & (te_y == 0)))
    fn = int(np.sum((i8_preds == 0) & (te_y == 1)))
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    print(f"INT8 accuracy: unseen-events test={i8_acc * 100:.2f}% "
          f"(TP={tp}, TN={tn}, FP={fp}, FN={fn} | Precision={prec*100:.1f}%, Recall={rec*100:.1f}%)")

    # Export C header include/qe_weights.h
    total_w_bytes = w1.nbytes + w2.nbytes + w3.nbytes + wfc.nbytes
    total_b_bytes = b1.nbytes + b2.nbytes + b3.nbytes + bfc.nbytes
    hdr = [
        "/* Auto-generated by tools/train_cnn.py - DO NOT EDIT MANUALLY.",
        f" * INT8 quantized 1D-CNN weights ({total_w_bytes} B weights + {total_b_bytes} B biases).",
        f" * Unseen-event test accuracy: FP32={fp_acc*100:.2f}%, INT8={i8_acc*100:.2f}%",
        " */",
        "#ifndef QE_WEIGHTS_H",
        "#define QE_WEIGHTS_H",
        "",
        "#include <stdint.h>",
        "",
        f"#define QE_CNN_SHIFT      {SHIFT}",
        f"#define QE_CONV1_MULT     {m1}",
        f"#define QE_CONV2_MULT     {m2}",
        f"#define QE_CONV3_MULT     {m3}",
        f"#define QE_LOGIT_SCALE    {logit_scale:.9e}f",
        "",
        fmt_c_array("qe_conv1_w", "int8_t", w1),
        fmt_c_array("qe_conv1_b", "int32_t", b1),
        fmt_c_array("qe_conv2_w", "int8_t", w2),
        fmt_c_array("qe_conv2_b", "int32_t", b2),
        fmt_c_array("qe_conv3_w", "int8_t", w3),
        fmt_c_array("qe_conv3_b", "int32_t", b3),
        fmt_c_array("qe_fc_w", "int8_t", wfc),
        fmt_c_array("qe_fc_b", "int32_t", bfc),
        "#endif /* QE_WEIGHTS_H */",
        "",
    ]
    WEIGHTS_H.parent.mkdir(parents=True, exist_ok=True)
    WEIGHTS_H.write_text("\n".join(hdr), encoding="utf-8")
    print(f"Exported {WEIGHTS_H} ({total_w_bytes + total_b_bytes} bytes total)")

    # Export 4 golden test vectors (2 noise/transient + 2 P-wave) for C/ASM bit-exact verification
    neg_te = [idx for idx in te_idx if y[idx] == 0][:2]
    pos_te = [idx for idx in te_idx if y[idx] == 1][:2]
    gold_idx = neg_te + pos_te
    gold_x = X_i8[gold_idx]
    gold_y = y[gold_idx]
    gold_l = np.stack([sim_full_int8(gx, params) for gx in gold_x], axis=0)

    ghdr = [
        "/* Auto-generated golden test vectors for bit-exact C & ARM64 NEON verification. */",
        "#ifndef QE_GOLDEN_CNN_H",
        "#define QE_GOLDEN_CNN_H",
        "#include <stdint.h>",
        f"#define QE_NUM_GOLDEN {len(gold_idx)}",
        fmt_c_array("qe_golden_inputs", "int8_t", gold_x),
        fmt_c_array("qe_golden_labels", "int32_t", gold_y),
        fmt_c_array("qe_golden_logits", "int32_t", gold_l),
        "#endif",
        "",
    ]
    GOLDEN_H.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN_H.write_text("\n".join(ghdr), encoding="utf-8")
    print(f"Exported {GOLDEN_H} ({len(gold_idx)} bit-exact test vectors)")

    # Save evaluation plot
    diffs = (i8_logits[:, 1] - i8_logits[:, 0]) * logit_scale
    probs = 1.0 / (1.0 + np.exp(-np.clip(diffs, -30, 30)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))
    cm = np.array([[tn, fp], [fn, tp]])
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks([0, 1], ["Pred: Noise/False", "Pred: Earthquake P"])
    ax1.set_yticks([0, 1], ["True: Noise/False", "True: Earthquake P"])
    for r in range(2):
        for c in range(2):
            ax1.text(c, r, f"{cm[r, c]}", ha="center", va="center",
                     fontsize=14, fontweight="bold",
                     color="white" if cm[r, c] > cm.max() * 0.55 else "#111827")
    ax1.set_title(f"INT8 1D-CNN Confusion Matrix (Test Acc: {i8_acc*100:.1f}%)")
    fig.colorbar(im, ax=ax1, fraction=0.046)

    ax2.hist(probs[te_y == 0], bins=20, alpha=0.75, color="#64748b", label="False triggers / Noise")
    ax2.hist(probs[te_y == 1], bins=20, alpha=0.75, color="#16a34a", label="Real Earthquake P-wave")
    ax2.axvline(0.5, color="#dc2626", ls="--", lw=1.4, label="Decision threshold (0.50)")
    ax2.set_xlabel("INT8 Model P-wave Probability")
    ax2.set_ylabel("Window Count")
    ax2.set_title("Unseen Turkish Events - Score Separation")
    ax2.legend()
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOT_PATH, dpi=130)
    print(f"Saved {PLOT_PATH}")


if __name__ == "__main__":
    main()
