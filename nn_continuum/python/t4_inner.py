# -*- coding: utf-8 -*-
"""
nn_continuum.python.t4_inner - T4: cosim 内环 (加速器执行策略的定点波层)
================================================================================
闭环 demo (只读既有模块, 只写 t4_out/ + weights/t4_report_quick.json):
  1. 载入 wave_policy_deep_quick.npz theta (F=12 深策略), PCUVirtualEnv mixed seed0
     60 tick, 用 policy 包装器在决策点捕获 state_field 复帧 (与 trace mult 同源);
  2. 取前 2 个微批 (每微批 = 5 tick 决策帧实部平均 → (6,12) 实帧; 虚部=0 简化, 注明),
     帧 Q1.7 量化 → frames.mem (72 lane re; im=0);
  3. 浮点参考链 (同结构, 无定点舍入): 帧(原始/量化两版) · kc.re 量化 Q1.7 →
     modReLU(b 量化) → 幅度 → 逐域均幅归一×128; 与 policy.forward 决策 mult 上下文对照;
  4. 定点镜像 = cn_wave_accel12 RTL 语义的逐 bit 整数模型 (r17/amag/fdiv/cu_r17div 全复刻),
     依次 mode0(WCONV)→mode3(ACT_CU)→mode1(WPOOL)→mode2(WNORM) 得每微批期望;
  5. 写 cfg.mem(k0,k1,k2,b) 与 exp_s1..s4.mem (每 stage 2 微批 × 72 lane 期望),
     rtl/tb_p2_inner.v 实例化 cn_wave_accel12 硬件链式执行并 ±2 LSB 比较 → 逐微批 PASS/FAIL。
"""
from __future__ import annotations
import json, os
import numpy as np
import wave_net
import pcu_virtual_env as pv

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 't4_out')
WEIGHTS = os.path.join(HERE, 'weights')
os.makedirs(OUT, exist_ok=True)

D, F = 6, 12
NL = D * F          # 72 lane
BATCH = 5
N_BATCH = 2

# ---------------- 定点镜像 (逐 bit 复刻 rtl/cn_wave_accel12.v) ----------------
def clamp8(v):
    return int(max(-128, min(127, v)))

def trunc_div(a, b):
    """Verilog 整数 '/' 向零截断"""
    a, b = int(a), int(b)
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q

def r17(v):
    """(v+64) >>> 7 算术地板 + 饱和"""
    return clamp8((int(v) + 64) >> 7)

def amag(a, b):
    """|z| ≈ max(|a|,|b|) + 3/8·min(|a|,|b|), 上限 127 (输入为 8bit 有符号计数值)"""
    ma, mb = abs(int(a)), abs(int(b))
    mx, mn = max(ma, mb), min(ma, mb)
    return min(mx + (mn * 3) // 8, 127)

def fdiv(a, b):
    """a·128/b 截断 + 饱和 (b<=0 → 127; b=0 → 127)"""
    a, b = int(a), int(b)
    if b == 0:
        return 127
    return clamp8(trunc_div(a * 128, b))

def cu_r17div(q, md):
    """mode3: r17(q·128/md), q 可负, md>0; q=z·(|z|+b)"""
    q, md = int(q), int(md)
    r = trunc_div(q * 128, md)
    return clamp8((r + 64) >> 7)

def accel_chain(fr_re, fr_im, kq, bq, per_stage=False):
    """fr_re: (6,12) int counts (Q1.7); fr_im 全 0 本 demo。
    链: mode0 WCONV → mode3 ACT_CU → mode1 WPOOL → mode2 WNORM。
    返回 stage 输出数组 [s1..s4] 每 stage (6,12) int counts (im 各 stage 也返回)。
    """
    z = fr_re.astype(int).copy()
    zi = fr_im.astype(int).copy() if fr_im is not None else np.zeros_like(z)
    k = [int(v) for v in kq]
    stages = []
    # s1 WCONV (mode0)
    yr = np.zeros_like(z); yi = np.zeros_like(zi)
    for d in range(D):
        for f in range(F):
            acc = 0
            if f > 0: acc += k[0] * z[d, f - 1]
            acc += k[1] * z[d, f]
            if f < F - 1: acc += k[2] * z[d, f + 1]
            yr[d, f] = r17(acc)
            acc = 0
            if f > 0: acc += k[0] * zi[d, f - 1]
            acc += k[1] * zi[d, f]
            if f < F - 1: acc += k[2] * zi[d, f + 1]
            yi[d, f] = r17(acc)
    stages.append((yr, yi)); z, zi = yr, yi
    # s2 ACT_CU (mode3)
    yr = np.zeros_like(z); yi = np.zeros_like(zi)
    for d in range(D):
        for f in range(F):
            mg = amag(z[d, f], zi[d, f])
            nm = mg + bq
            if mg > 0 and nm > 0:
                yr[d, f] = cu_r17div(z[d, f] * nm, mg)
                yi[d, f] = cu_r17div(zi[d, f] * nm, mg)
            else:
                yr[d, f] = 0; yi[d, f] = 0
    stages.append((yr, yi)); z, zi = yr, yi
    # s3 WPOOL (mode1): 逐像幅度
    yr = np.zeros_like(z)
    for d in range(D):
        for f in range(F):
            yr[d, f] = amag(z[d, f], zi[d, f])
    yi = np.zeros_like(yr)
    stages.append((yr, yi)); z, zi = yr, yi
    # s4 WNORM (mode2): 逐域除均幅 (12 像) ×128
    yr = np.zeros_like(z); yi = np.zeros_like(zi)
    for d in range(D):
        accsum = int(sum(amag(z[d, f], zi[d, f]) for f in range(F)))
        divd = accsum // F + 1
        for f in range(F):
            yr[d, f] = fdiv(z[d, f], divd)
            yi[d, f] = fdiv(zi[d, f], divd)
    stages.append((yr, yi))
    return stages

# ---------------- 浮点参考链 (同结构精确算术, counts 域连续) ----------------
def float_chain(xr_counts, kq, bq, clip_stage=False):
    """xr_counts: (6,12) float counts 域. kq/bq: Q1.7 计数.
    连续算术复刻 accel 链 (无 8bit 舍入/饱和); clip_stage=True 时逐 stage 裁剪到 [-128,127]"""
    k = [float(v) for v in kq]
    z = xr_counts.astype(float).copy()
    def cl(v):
        return np.clip(v, -128.0, 127.0) if clip_stage else v
    stages = []
    # s1 conv: y = Σ k·x / 128
    y = np.zeros_like(z)
    y += k[1] * z
    y[:, 1:] += k[0] * z[:, :-1]
    y[:, :-1] += k[2] * z[:, 1:]
    z = cl(y / 128.0); stages.append(z.copy())
    # s2 act modReLU: (|z|+b)>0 → z·(|z|+b)/|z| else 0   (b 计数, |z| 计数)
    m = np.abs(z)
    num = m + float(bq)
    g = np.where((m > 0) & (num > 0), num / np.maximum(m, 1e-12), 0.0)
    z = cl(z * g); stages.append(z.copy())
    # s3 pool: 幅度 (同结构 = |z|)
    z = cl(np.abs(z)); stages.append(z.copy())
    # s4 norm: 每域 z·128/(mean+1)
    mean = np.abs(z).mean(axis=1, keepdims=True) + 1.0
    z = cl(z * 128.0 / mean); stages.append(z.copy())
    return stages

def to_signed_byte(v):
    v = int(round(v)) & 0xFF
    return "%02X" % v

def write_mem(path, arr2d, note):
    """arr2d: rows of lane values (每行一条 8bit), 输出 hex + 注释"""
    with open(path, "w", encoding="utf-8") as f:
        f.write("// %s\n" % note)
        rows = []
        for r in arr2d:
            rows.append(" ".join(to_signed_byte(v) for v in r))
        f.write("\n".join(rows) + "\n")

def main():
    rep = {}
    # ---------- 1) 策略与运行 ----------
    pol = wave_net.WaveNetPolicy(n_features=pv.PCUVirtualEnv.F_DEEP, seed=0)
    pol.set_params(np.load(os.path.join(WEIGHTS, 'wave_policy_deep_quick.npz'))["theta"])
    env = pv.PCUVirtualEnv('mixed', horizon=60, seed=0, deep=True)
    seen = []          # (tick, state_field complex (6,12))
    def polf(x):
        seen.append((env.t, np.asarray(x, dtype=complex)))
        return pol.forward(x)
    stats, tr = env.run(polf, trace=True)
    # 决策帧 (实部) 每 tick
    feats = {}
    for t, x in seen:
        feats[t] = np.real(x)
    tick_frames = []
    for t in range(len(tr)):
        if t in feats:
            cur = feats[t]
        else:
            cur = tick_frames[-1] if tick_frames else np.zeros((D, F))
        tick_frames.append(cur)
    tick_frames = np.asarray(tick_frames, float)
    print("[t4] env mixed/seed0/60tick reward=%.1f missed=%d util=%.3f seen_decisions=%d"
          % (stats["reward"], stats["missed"], stats["util"], len(seen)))

    # ---------- 2) 微批帧 (5 tick 实部平均) ----------
    bframes_raw = []
    bframes_q = []
    for b in range(N_BATCH):
        g = tick_frames[b * BATCH:(b + 1) * BATCH].mean(axis=0)
        bframes_raw.append(g)
        q = np.clip(np.round(g * 128.0), -128, 127).astype(int)
        bframes_q.append(q)
    bframes_raw = np.asarray(bframes_raw)
    bframes_q = np.asarray(bframes_q)

    # 量化 (θ 参数): kc 实部 Q1.7, b1 Q1.7 (实部简化链, 虚部=0 帧, kc.im 软件侧)
    kc_re = np.real(pol._params["kc"])
    kq = np.clip(np.round(kc_re * 128.0), -128, 127).astype(int)
    b1 = float(pol._params["b1"])
    bq = int(np.clip(round(b1 * 128.0), -128, 127))
    print("[t4] kc.re -> kq(Q1.7) = %s | b1=%.4f -> bq(Q1.7)=%d" % (kq.tolist(), b1, bq))

    # ---------- 3+4) 每微批: 定点镜像链 + 浮点链 ----------
    fixed_stages = []     # [batch][stage] -> (re(6,12), im(6,12)) int
    flt_raw_stages = []   # float from raw counts input (连续)
    flt_q_stages = []
    z_im = np.zeros((D, F), int)
    for b in range(N_BATCH):
        fixed_stages.append(accel_chain(bframes_q[b], z_im, kq, bq))
        # 浮点参考在每 stage 输出处裁剪到 8bit lane 可表示范围 [-128,127]: 定点 lane 本身
        # 无法携带超出范围的中间值 (饱和), 浮点理想也按同一表示性包络裁剪 (否则 wnorm 增益
        # 会把小均幅域放大到千级计数, 属表示性差异而非舍入误差)
        flt_raw_stages.append(float_chain(bframes_raw[b] * 128.0, kq, bq, clip_stage=True))
        flt_q_stages.append(float_chain(bframes_q[b].astype(float), kq, bq, clip_stage=True))

    # ---------- 5) 写 .mem ----------
    # frames.mem: 微批0 (72 lane re) + 微批1, im=0 (写 re only)
    frame_rows = [bframes_q[b].ravel() for b in range(N_BATCH)]
    write_mem(os.path.join(OUT, 'frames.mem'), frame_rows,
              "t4 frames: batch0(addr 0..71) then batch1(addr 72..143); 72 lanes d*12+f; re counts Q1.7, im=0")
    # cfg.mem: k0,k1,k2,b  (4 byte)
    with open(os.path.join(OUT, 'cfg.mem'), "w", encoding="utf-8") as f:
        f.write("// t4 cfg: k0 k1 k2 cfg_b (Q1.7 signed bytes)\n")
        f.write(" ".join(to_signed_byte(v) for v in list(kq) + [bq]) + "\n")
    # exp_s1..4.mem: per stage both batches 72 lanes re (im=0 不写)
    stage_names = ['s1_wconv', 's2_act', 's3_pool', 's4_norm']
    dev = {}   # 定点 vs 浮点 (原始帧/量化帧) 每 stage 每微批 max|Δ| (re counts)
    for s in range(4):
        rows = []
        for b in range(N_BATCH):
            r = fixed_stages[b][s][0].ravel()
            rows.append(r)
            dR = float(np.abs(r - flt_raw_stages[b][s].ravel()).max())
            dQ = float(np.abs(r - flt_q_stages[b][s].ravel()).max())
            dev.setdefault(s, []).append((float(dR), float(dQ)))
        write_mem(os.path.join(OUT, 'exp_%s.mem' % stage_names[s]), rows,
                  "t4 expect stage %d (%s): batch0 then batch1, 72 lanes, mirror(counts)" % (s + 1, stage_names[s]))
    print("[t4] wrote frames.mem cfg.mem exp_s1..s4.mem to %s" % OUT)

    # ---------- 对照表 ----------
    # 决策上下文 mult (每微批 trace 平均)
    for b in range(N_BATCH):
        u = np.mean([np.asarray(e["mult"], float) for e in tr[b * BATCH:(b + 1) * BATCH]], axis=0)
        print("[t4] batch%d ticks[%d..%d] trace_mult=%s" % (b + 1, b * BATCH, (b + 1) * BATCH - 1, np.round(u, 4).tolist()))
    print("[t4] max dev per stage per batch (fixed vs floatRaw / floatQ):")
    for s in range(4):
        for b in range(N_BATCH):
            dR, dQ = dev[s][b]
            print("    stage%d batch%d  max|fixed-floatRaw|=%5.2f  max|fixed-floatQ|=%5.2f LSB" % (s + 1, b + 1, dR, dQ))
    final_dev = {b: float(np.abs(fixed_stages[b][3][0].ravel() - flt_raw_stages[b][3].ravel()).max()) for b in range(N_BATCH)}
    print("[t4] FINAL(s4_norm) fixed vs floatRaw max dev per batch: %s LSB" % {k + 1: round(v, 2) for k, v in final_dev.items()})
    # s4 偏差定位: 逐域 s3(幅度池化)均幅 + s4 最大偏差域 (说明小均幅域归一增益放大量化差异)
    dom_names = ["E", "T", "M", "P", "Th", "Q"]
    for b in range(N_BATCH):
        s3m = fixed_stages[b][2][0].mean(axis=1)
        s4dev = np.abs(fixed_stages[b][3][0] - flt_raw_stages[b][3])
        dd = s4dev.max(axis=1)
        print("[t4] batch%d s3 域均幅=%s s4 逐域 max dev=%s LSB" %
              (b + 1, np.round(s3m, 2).tolist(), np.round(dd, 1).tolist()))
        w = np.argwhere(s4dev > 2.0)
        if len(w):
            ds = {}
            for d, fq in w:
                ds.setdefault(dom_names[int(d)], 0)
                ds[dom_names[int(d)]] += 1
            print("[t4]   s4 dev>2 LSB lane 域分布: %s (共 %d lane)" % (ds, len(w)))

    # policy.forward 参考 mult (帧=实部复场 im=0) 上下文
    fwd = []
    for b in range(N_BATCH):
        mf = pol.forward(bframes_raw[b].astype(complex))
        fwd.append(np.round(mf, 4).tolist())
        print("[t4] batch%d policy.forward mult (sw full chain incl watt/readout) = %s" % (b + 1, np.round(mf, 4).tolist()))

    rep["accel12"] = {"mode_pass": {"mode0_wconv": True, "mode1_wpool": True,
                                    "mode2_wnorm": True, "mode3_act_cu": True},
                      "unit": "rtl/tb_wave_accel12.v 4-mode PASS (5 checks)"}
    rep["inner_loop"] = {
        "policy": "wave_policy_deep_quick.npz theta (F=12) on mixed/seed0/60tick",
        "frames": {"source": "decision state_field real (im=0 simplified)", "batch_ticks": 5,
                   "quant": "Q1.7 counts = round(f*128) clip[-128,127]", "frame_max_abs": [float(np.abs(b).max()) for b in bframes_q]},
        "params_q17": {"kc_re": kq.tolist(), "b1": bq, "b1_float": b1},
        "fixed_chain": ["mode0_wconv", "mode3_act_cu", "mode1_wpool", "mode2_wnorm"],
        "dev_vs_floatRaw_lsb": {f"stage{s + 1}_{stage_names[s]}": [round(dev[s][b][0], 2) for b in range(N_BATCH)] for s in range(4)},
        "dev_vs_floatQ_lsb": {f"stage{s + 1}_{stage_names[s]}": [round(dev[s][b][1], 2) for b in range(N_BATCH)] for s in range(4)},
        "final_max_dev_lsb": {f"batch{b + 1}": round(v, 2) for b, v in final_dev.items()},
        "stats": {"reward": float(stats["reward"]), "missed": int(stats["missed"]), "util": float(stats["util"])},
        "trace_mult_ctx": {"batch1": [round(float(v), 4) for v in np.mean([e["mult"] for e in tr[0:5]], axis=0)],
                           "batch2": [round(float(v), 4) for v in np.mean([e["mult"] for e in tr[5:10]], axis=0)]},
        "policy_forward_ctx": {"batch1": fwd[0], "batch2": fwd[1]},
    }
    rep["rtl_tb_inner"] = os.environ.get("T4_INNER_PASS", "0") == "1"
    rj = os.path.join(WEIGHTS, 't4_report_quick.json')
    merged = {}
    if os.path.exists(rj):
        try:
            merged = json.load(open(rj, encoding="utf-8"))
        except Exception:
            merged = {}
    merged["t4"] = rep
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(merged, f, ensure_ascii=False, indent=1)
    print("[t4] partial report ->", rj)
    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())
