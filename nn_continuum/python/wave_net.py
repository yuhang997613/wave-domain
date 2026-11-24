# -*- coding: utf-8 -*-
"""
nn_continuum.python.wave_net — 复域波网络调度策略 (qsl/nnqs 自建, QIS 波算子族加速语义)

策略 = 一个"连续化复域波网络":
    输入: 调度状态场 X ∈ C^{D×F}   (D=域通道 E/T/M/P/Th/Q, F=特征像)
    处理: 逐层 = nnqs net 程序的 layer 语句, 层算子即 QIS-1 波算子族:
          wconv → WCONV 0x10  (特征流方向复卷积)
          watt  → WATT  0x14  (跨域复注意力)
          wpool → WPOOL 0x18  (幅度池化)
          wnorm → WNORM 0x1C  (归一)
          act   → 复数量化 CU (dewdrop 类, 提案伪指令 ACT_CU)
          readout → MRT 0x24 (紧迫度路由到调度器)
    输出: 每域紧迫度 u_d ∈ R^D → 调度器动作 (mult_d = 1 + softplus(u_d))

参数全部为复域张量 (实部/虚部独立可训); 训练即在这些复参数上做进化搜索 (CEM),
网络结构本身由 nnqs 程序声明 (examples/wave_policy.nnqs), 与既有工具链对齐。
"""
from __future__ import annotations
import numpy as np

# ---- 可允许层算子 (与 QIS 波算子族 + CU 的映射见 docs/MAPPING.md) ----
WAVE_OPS = {"wconv", "watt", "wpool", "wnorm", "act", "readout"}

def softplus(x):
    return np.log1p(np.exp(np.clip(x, -30, 30)))

class WaveNetPolicy:
    """由 nnqs 程序结构自建的策略网络 (复域)。
    程序管线: wconv → act → watt → wpool → wnorm → readout (readout 必须收尾)。
    """

    def __init__(self, n_domains: int = 6, n_features: int = 7, layers=None, seed: int = 0):
        self.D = n_domains
        self.F = n_features
        self.layers = layers if layers is not None else ["wconv", "act", "watt", "wpool", "wnorm"]
        rng = np.random.default_rng(seed)
        # 复域参数: (实, 虚) 平铺便于 CEM 搜索
        self._params = {}
        # wconv: 特征流方向 3 抽头复核
        self._params["kc"] = (rng.normal(0, 0.2, 3) + 1j * rng.normal(0, 0.2, 3)).astype(complex)
        # act: modReLU 偏置 (实)
        self._params["b1"] = np.array(0.05)
        # watt: 上下文向量 u 与 值投影 v (复, F 维)
        self._params["u"] = (rng.normal(0, 0.2, self.F) + 1j * rng.normal(0, 0.2, self.F)).astype(complex)
        self._params["v"] = (rng.normal(0, 0.2, self.F) + 1j * rng.normal(0, 0.2, self.F)).astype(complex)
        # readout: 复权重 r (D,) + 实偏置 b (D,)
        self._params["r"] = (rng.normal(0, 0.2, self.D) + 1j * rng.normal(0, 0.2, self.D)).astype(complex)
        self._params["b"] = np.zeros(self.D)

    # ---------- 参数向量化 (CEM 搜索空间) ----------
    def param_vector(self) -> np.ndarray:
        parts = [self._params["kc"].real, self._params["kc"].imag,
                 np.array([self._params["b1"]]),
                 self._params["u"].real, self._params["u"].imag,
                 self._params["v"].real, self._params["v"].imag,
                 self._params["r"].real, self._params["r"].imag,
                 self._params["b"]]
        return np.concatenate([p.ravel().astype(float) for p in parts])

    def set_params(self, theta: np.ndarray):
        i = 0
        def take(n):
            nonlocal i
            v = theta[i:i + n]; i += n; return v
        self._params["kc"] = (take(3) + 1j * take(3)).astype(complex)
        self._params["b1"] = np.array(take(1)[0])
        self._params["u"] = (take(self.F) + 1j * take(self.F)).astype(complex)
        self._params["v"] = (take(self.F) + 1j * take(self.F)).astype(complex)
        self._params["r"] = (take(self.D) + 1j * take(self.D)).astype(complex)
        self._params["b"] = take(self.D)

    @property
    def n_params(self) -> int:
        return len(self.param_vector())

    # ---------- 复域前向 (逐层对应 nnqs layer 语句) ----------
    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: (D,F) 复域状态场 → urg: (D,) 每域紧迫度 (实数, >0 乘子)"""
        z = np.asarray(x, dtype=complex)
        for op in self.layers:
            if op == "wconv":
                z = self._wconv(z)
            elif op == "act":
                z = modrelu_field(z, float(self._params["b1"]))
            elif op == "watt":
                z = self._watt(z)
            elif op == "wpool":
                z = self._wpool(z)
            elif op == "wnorm":
                z = self._wnorm(z)
            else:
                raise ValueError(op)
        u = np.real(self._params["r"] * z[:, 0]) + self._params["b"]
        return 1.0 + softplus(u)          # mult_d ∈ (1, ∞)

    def _wconv(self, x):
        """特征流方向 3 抽头复卷积 (WCONV 语义), pad 1:
        out[f] = kc0·x[f-1] + kc1·x[f] + kc2·x[f+1]  (越界补零)"""
        k = self._params["kc"]
        out = k[1] * x
        out[:, 1:] += k[0] * x[:, :-1]
        out[:, :-1] += k[2] * x[:, 1:]
        return out

    def _watt(self, x):
        """跨域复注意力 (WATT): e_d = Re Σ conj(u_f) x_df; β = softmax(e);
        z_d = β_d · Σ_f conj(v_f) x_df (复标量, 广播回 F 维)"""
        e = np.real(np.conj(self._params["u"]) @ x.T)          # (D,)
        e = e - e.max()
        beta = np.exp(e) / (np.sum(np.exp(e)) + 1e-12)         # (D,)
        h = np.conj(self._params["v"]) @ x.T                   # (D,) 复
        gated = beta * h                                       # (D,)
        return gated[:, None] * np.ones((1, self.F), dtype=complex)

    def _wpool(self, x):
        """幅度池化 (WPOOL): 每域取特征像幅度均值 → (D,1)"""
        return np.mean(np.abs(x), axis=1, keepdims=True).astype(complex)

    def _wnorm(self, x):
        """波归一 (WNORM): 每域向量除模长 (保持相位)"""
        n = np.abs(x[:, 0]) + 1e-12
        return (x[:, 0] / n)[:, None].astype(complex)

def modrelu_field(z, b: float):
    """复域激活 (modReLU): relu(|z|+b)·z/|z| — 相位保持, 只压幅度 (complex_act 同族)"""
    m = np.abs(z)
    g = np.maximum(m + b, 0.0) / (m + 1e-12)
    return z * g

# ---- 由 nnqs 程序构建 (qsl 自建入口) ----
def build_from_program(prog, n_domains: int = 6, n_features: int = 7, seed: int = 0):
    """从 toolchain.Parser 解析出的 net 程序构建策略网络。
    程序: net <id>;  layer …;  readout …;   (wconv/watt/wpool/wnorm/act 层 + readout 收尾)
    返回 (policy, net_name)"""
    layers = []
    net_name = None
    for s in prog.stmts:
        if s.kind == "net":
            net_name = s.args["name"]
        elif s.kind == "layer":
            op = s.args["op"]
            if op in ("wconv", "watt", "wpool", "wnorm", "act"):
                layers.append(op)
            else:
                raise ValueError(f"layer op {op} not supported by wave net")
        elif s.kind == "readout":
            break   # readout 是读出层, 网络前向隐含执行
    if net_name is None or not layers:
        raise ValueError("net program must declare net <id>; and >=1 layer")
    return WaveNetPolicy(n_domains, n_features, layers=layers, seed=seed), net_name

if __name__ == "__main__":
    p = WaveNetPolicy()
    x = np.random.default_rng(1).standard_normal((6, 6)) + 1j * np.random.default_rng(2).standard_normal((6, 6))
    u = p.forward(x)
    print("params:", p.n_params, "urgency:", np.round(u, 3))