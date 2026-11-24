# 理论物理高级主题与计算工具集成综合参考文档

## 目录

1. [弦场论](#一弦场论)
   - 1.1 Witten 开弦场论
   - 1.2 闭弦场论
   - 1.3 超弦场论
2. [AdS/CFT 对应](#二-adscft-对应)
   - 2.1 全息对偶
   - 2.2 规范/引力对偶
   - 2.3 应用 (QCD 和凝聚态物理)
3. [数值相对论](#三数值相对论)
   - 3.1 黑洞并合模拟
   - 3.2 引力波形建模
4. [外部工具集成](#四外部工具集成)
   - 4.1 CAMB/CLASS (CMB 功率谱)
   - 4.2 MadGraph (对撞机物理)
   - 4.3 SageMath (符号计算)
   - 4.4 Mathematica (解析计算)

---

# 一、弦场论

弦场论 (String Field Theory, SFT) 是弦理论的量子场论公式化，它将弦视为基本自由度而非点粒子。

## 1.1 Witten 开弦场论

### 理论框架

Witten 开弦场论 (1986) 是基于共形场论 (CFT) 的协变量子化方法，适用于开弦的玻色弦理论。

#### 基本假设

1. **弦场** `|Ψ⟩`: 希尔伯特空间中的态矢量，包含所有弦激发模式
2. **鬼数** (Ghost Number): 弦场具有鬼数 1
3. **作用量**: 具有规范不变性的 Chern-Simons 型作用量

### 数学表述

#### 作用量公式

Witten 作用量具有 Chern-Simons 形式：

$$S = -\frac{1}{g_o^2} \left[ \frac{1}{2} \langle \Psi, Q_B \Psi \rangle + \frac{1}{3} \langle \Psi, \Psi * \Psi \rangle \right]$$

其中：
- $g_o$: 开弦耦合常数
- $Q_B$: BRST 荷 (Becchi-Rouet-Stora-Tyutin)
- $\langle \cdot, \cdot \rangle$: BPZ 内积 (Belavin-Polyakov-Zamolodchikov)
- $*$: 星积 (star product)，描述弦的相互作用

#### BRST 荷

BRST 荷的表达式：

$$Q_B = \oint \frac{dz}{2\pi i} \left[ c(z) T^m(z) + \frac{1}{2} :c(z) T^{gh}(z): + \frac{3}{2} \partial^2 c(z) \right]$$

其中：
- $c(z)$: 鬼场
- $T^m(z)$: 物质部分的能量 - 动量张量
- $T^{gh}(z)$: 鬼场部分的能量 - 动量张量

#### 星积代数

星积满足结合律但不满足交换律：

$$(\Psi_1 * \Psi_2) * \Psi_3 = \Psi_1 * (\Psi_2 * \Psi_3)$$
$$\Psi_1 * \Psi_2 \neq \Psi_2 * \Psi_1$$

星积的 CFT 描述：

$$\langle \Psi_1 * \Psi_2, \Psi_3 \rangle = \langle f_1 \circ \Psi_1(0) f_2 \circ \Psi_2(0) f_3 \circ \Psi_3(0) \rangle_{CFT}$$

其中 $f_i$ 是共形映射，将三个弦的端点映射到单位圆盘上。

### 规范对称性

作用量在以下规范变换下不变：

$$\delta \Psi = Q_B \Lambda + \Psi * \Lambda - \Lambda * \Psi$$

其中 $\Lambda$ 是鬼数为 0 的规范参数弦场。

### 运动方程

变分原理给出运动方程：

$$Q_B \Psi + \Psi * \Psi = 0$$

这是非线性方程，描述了弦的自相互作用。

### 真空解与 D-膜

**微扰真空**: $\Psi = 0$

**非微扰真空**: 存在非平凡解 $\Psi_0$ 满足：

$$Q_B \Psi_0 + \Psi_0 * \Psi_0 = 0$$

这些解对应 D-膜构型。

#### Sen 猜想

Sen (1999) 提出：
1. 开弦场论存在非微扰真空解
2. 真空能量抵消 D-膜张力
3. 闭弦真空没有开弦激发

### 关键性质

1. **背景无关性**: 理论不依赖于特定的背景度规
2. **非定域性**: 弦的延展性导致非定域相互作用
3. **无限自由度**: 包含所有弦振动模式
4. **规范/引力对应**: 与闭弦场论通过开 - 闭对偶联系

### 应用示例

```python
# 弦场论计算示例 (伪代码)
from string_field_theory import WittenSFT, StarProduct

# 创建弦场
psi = WittenSFT.create_string_field(level=2)

# 计算星积
psi_squared = StarProduct.multiply(psi, psi)

# BRST 变换
Q_psi = WittenSFT.brst_transform(psi)

# 作用量计算
action = -1/(2*g_o**2) * inner_product(psi, Q_psi) \
         -1/(3*g_o**2) * inner_product(psi, psi_squared)
```

---

## 1.2 闭弦场论

### 基本概念

闭弦场论比开弦场论更复杂，因为闭弦具有左右移动两个独立的部分。

#### 闭弦场

闭弦场 $|\Phi\rangle$ 是左右移动模的直积：

$$|\Phi\rangle = \sum_{i,j} \phi_{ij} |i\rangle_L \otimes |j\rangle_R$$

其中 $|i\rangle_L$ 和 $|j\rangle_R$ 分别是左移和右移的 Fock 空间基矢。

### Lagrangian 公式化

#### Zwiebach 闭弦场论

Zwiebach (1992) 提出了基于量子 Master Equation 的闭弦场论。

作用量满足量子 Master Equation：

$$\frac{1}{2}(S, S) + i\hbar \Delta S = 0$$

其中：
- $(\cdot, \cdot)$: BV 反对称括号 (Batalin-Vilkovisky)
- $\Delta$: BV Laplacian

#### 微扰展开

作用量可以微扰展开：

$$S = S^{(0)} + g_s S^{(1)} + g_s^2 S^{(2)} + \cdots$$

其中 $g_s$ 是闭弦耦合常数。

#### 树图级作用量

在树图级 (tree-level)：

$$S^{(0)} = \frac{1}{2} \langle \Phi, c_0^- L_0^- \Phi \rangle + \sum_{n=3}^{\infty} \frac{g_s^{n-2}}{n!} \{\Phi^n\}$$

其中：
- $c_0^- = c_0 - \bar{c}_0$
- $L_0^- = L_0 - \bar{L}_0$
- $\{\Phi^n\}$: n 点相互作用顶点

### 量子化方法

#### 规范固定

需要引入规范固定条件。常用的规范：

**Siegel 规范**:
$$b_0 |\Phi\rangle = 0$$

其中 $b_0$ 是反鬼场。

#### Faddeev-Popov 鬼

规范固定后引入鬼场：

$$S_{ghost} = \langle \bar{c}, c_0^- Q_B c \rangle$$

#### 传播子

在 Siegel 规范下，传播子为：

$$\mathcal{P} = \frac{b_0 \bar{b}_0}{L_0 + \bar{L}_0 - 2}$$

### 相互作用顶点

#### 3 点顶点

3 点相互作用由下式给出：

$$\{\Phi^3\} = \langle V_3 | \Phi \rangle^{\otimes 3}$$

其中 $|V_3\rangle$ 是 3 弦顶点态。

#### 高阶顶点

4 点及更高阶顶点需要满足：

$$\sum_{\text{因子化}} \{\Phi^n\} = \text{模空间积分}$$

### 与开弦场论的关系

#### 开 - 闭对偶

开弦场论的非微扰解产生闭弦：

$$\text{Open SFT Vacuum} \rightarrow \text{Closed String Vacuum}$$

#### KLT 关系

Kawai-Lewellen-Tye (KLT) 关系：

$$\text{闭弦振幅} \sim (\text{开弦振幅}) \times (\text{开弦振幅})$$

### 应用

1. **弦气体宇宙学**: 早期宇宙的弦理论描述
2. **黑洞微观态**: 通过弦场论计数黑洞熵
3. **非微扰效应**: 瞬子和膜的产生

---

## 1.3 超弦场论

### 超对称扩展

超弦场论将玻色弦场论扩展到包含费米子自由度。

#### 超空间公式化

引入 Grassmann 坐标 $\theta^\alpha$:

$$(X^\mu, \theta^\alpha) \rightarrow \text{超空间坐标}$$

超弦场是超空间的函数：

$$\Psi = \Psi(X, \theta) = \phi(X) + \theta \psi(X) + \theta^2 F(X)$$

### 分量场

#### NS-NS  sector

Neveu-Schwarz  sector 包含：

- **度规** $g_{\mu\nu}$: 自旋 2
- **反对称张量** $B_{\mu\nu}$: 自旋 1
- **膨胀子** $\phi$: 自旋 0

#### R-R sector

Ramond-Ramond sector 包含：

- **p-形式场** $C_{p}$: D-膜耦合

#### NS-R and R-N S sectors

包含引力微子和 dilatino:

- **引力微子** $\psi_\mu$: 自旋 3/2
- **Dilatino** $\lambda$: 自旋 1/2

### 超对称代数

#### 10 维 N=2 超代数

Type IIA/IIB 超弦的超代数：

$$\{Q_\alpha, Q_\beta\} = (\Gamma^\mu C)_{\alpha\beta} P_\mu + \sum_p (\Gamma^{\mu_1\cdots\mu_p} C)_{\alpha\beta} Z_{\mu_1\cdots\mu_p}$$

其中：
- $Q_\alpha$: 超荷
- $P_\mu$: 动量算符
- $Z_{\mu_1\cdots\mu_p}$: p-膜荷
- $\Gamma^\mu$: 10 维 Gamma 矩阵
- $C$: 电荷共轭矩阵

### Type II 超弦场论

#### Type IIA

非手征理论，左右移动具有相反的手征性：

$$Q_L^\alpha: \text{左手}, \quad Q_R^\alpha: \text{右手}$$

质量less 谱：
- NS-NS: $(g_{\mu\nu}, B_{\mu\nu}, \phi)$
- R-R: $(C_1, C_3)$
- 费米子：$(\psi_\mu, \lambda)$

#### Type IIB

手征理论，左右移动具有相同的手征性：

$$Q_L^\alpha, Q_R^\alpha: \text{都是左手}$$

质量less 谱：
- NS-NS: $(g_{\mu\nu}, B_{\mu\nu}, \phi)$
- R-R: $(C_0, C_2, C_4^+)$
- 费米子：$(\psi_\mu, \lambda)$

### Heterotic 超弦场论

#### E8 × E8 Heterotic

左移：26 维玻色弦 (紧致化到 10 维)
右移：10 维超弦

规范群：$E_8 \times E_8$

#### SO(32) Heterotic

规范群：$SO(32)$

### 对称性质

#### 超对称变换

超对称变换将玻色子和费米子联系起来：

$$\delta_\epsilon \phi = \bar{\epsilon} \psi$$
$$\delta_\epsilon \psi = \Gamma^\mu \epsilon \partial_\mu \phi + \cdots$$

#### T-对偶

Type IIA 和 Type IIB 通过 T-对偶联系：

$$\text{Type IIA on } S^1(R) \leftrightarrow \text{Type IIB on } S^1(1/R)$$

#### S-对偶

强弱耦合对偶：

$$\text{Type IIB at } g_s \leftrightarrow \text{Type IIB at } 1/g_s$$

### BPS 态

BPS (Bogomol'nyi-Prasad-Sommerfield) 态满足：

$$M = |Z|$$

其中 $M$ 是质量，$Z$ 是中心荷。

BPS 态保持部分超对称性，对量子修正稳定。

### 应用

1. **膜物理**: D-膜动力学和相互作用
2. **AdS/CFT**: 超引力/超共形场论对偶
3. **弦宇宙学**: 早期宇宙的超弦描述
4. **黑洞物理**: 超对称黑洞的微观态计数

---

# 二、AdS/CFT 对应

## 2.1 全息对偶

### 数学基础

AdS/CFT 对应 (Maldacena, 1997) 是反德西特 (Anti-de Sitter) 空间中的引力理论与边界上的共形场论之间的对偶关系。

#### AdS 空间度规

$d+1$ 维 AdS 空间的度规：

$$ds^2 = \frac{L^2}{z^2} \left( dz^2 + \eta_{\mu\nu} dx^\mu dx^\nu \right)$$

其中：
- $L$: AdS 半径
- $z$: 额外维度坐标 ($z>0$)
- $\eta_{\mu\nu}$: $d$ 维 Minkowski 度规

边界位于 $z \to 0$。

#### 等距群

$AdS_{d+1}$ 的等距群是 $SO(d, 2)$，与 $d$ 维共形群同构。

### GKPW 公式

Gubser-Klebanov-Polyakov-Witten (GKPW) 公式建立了 AdS 体 (bulk) 与 CFT 边界的对应：

$$\langle \exp\left( \int d^d x \, \phi_0(x) \mathcal{O}(x) \right) \rangle_{CFT} = Z_{string}[\phi|_{boundary} = \phi_0]$$

其中：
- $\phi_0(x)$: 边界值
- $\mathcal{O}(x)$: CFT 算符
- $Z_{string}$: 弦配分函数

### 词典 (Dictionary)

| AdS 侧 (d+1 维) | CFT 侧 (d 维) |
|----------------|---------------|
| 引力场 $g_{\mu\nu}$ | 能量 - 动量张量 $T_{\mu\nu}$ |
| 标量场 $\phi$ | 标量算符 $\mathcal{O}$ |
| 规范场 $A_\mu$ | 守恒流 $J_\mu$ |
| 黑洞 | 热态 |
| 径向坐标 $z$ | 能标 $\mu$ |

### 质量 - 维度关系

AdS 中标量场的质量与 CFT 中算符的维度关系：

$$\Delta(\Delta - d) = m^2 L^2$$

解为：

$$\Delta = \frac{d}{2} \pm \sqrt{\frac{d^2}{4} + m^2 L^2}$$

### 全息原理

全息原理指出：

**一个体积内的引力自由度可以用边界上的量子场论描述。**

信息密度上限：

$$S \leq \frac{A}{4G_N}$$

其中 $A$ 是边界面积。

---

## 2.2 规范/引力对偶

### 对应关系

#### Type IIB 弦论 on $AdS_5 \times S^5$

对偶于：

**4 维 N=4 超对称 Yang-Mills 理论**

参数对应：

$$\frac{L^4}{\alpha'^2} = \lambda = g_{YM}^2 N$$
$$g_s = \frac{g_{YM}^2}{4\pi}$$

其中：
- $\lambda$: 't Hooft 耦合
- $N$: 规范群 $SU(N)$ 的秩
- $g_{YM}$: Yang-Mills 耦合

#### 强弱对偶

当 CFT 侧强耦合 ($\lambda \gg 1$) 时，AdS 侧是弱耦合的经典引力：

$$\lambda \gg 1 \Rightarrow \text{Classical Supergravity}$$
$$\lambda \ll 1 \Rightarrow \text{Perturbative Gauge Theory}$$

### 相关函数计算

#### 2 点函数

标量算符的 2 点函数：

$$\langle \mathcal{O}(x) \mathcal{O}(0) \rangle = \frac{C_\Delta}{|x|^{2\Delta}}$$

通过 AdS 传播子计算。

#### 3 点函数

3 点函数由 AdS 中的 3 点顶点给出：

$$\langle \mathcal{O}_1(x_1) \mathcal{O}_2(x_2) \mathcal{O}_3(x_3) \rangle = \int_{AdS} dz d^d x \, K_{\Delta_1}(z,x;x_1) K_{\Delta_2}(z,x;x_2) K_{\Delta_3}(z,x;x_3)$$

其中 $K_\Delta$ 是 bulk-to-boundary 传播子。

### Wilson 圈

Wilson 圈算符：

$$W(C) = \text{Tr} \, P \exp\left( i \oint_C dx^\mu A_\mu \right)$$

在 AdS 侧对应极小曲面：

$$\langle W(C) \rangle \sim e^{-S_{string}}$$
$$S_{string} = \frac{1}{2\pi\alpha'} \int d^2\sigma \sqrt{\det g_{induced}}$$

### 纠缠熵

Ryu-Takayanagi 公式：

$$S_A = \frac{\text{Area}(\gamma_A)}{4G_N}$$

其中 $\gamma_A$ 是边界区域 $A$ 的极小曲面。

---

## 2.3 应用

### QCD 应用

#### AdS/QCD

通过破坏共形对称性模拟 QCD：

**硬墙模型 (Hard Wall)**:

$$ds^2 = \frac{L^2}{z^2} \left( dz^2 + \eta_{\mu\nu} dx^\mu dx^\nu \right), \quad 0 < z < z_{IR}$$

在 $z_{IR}$ 处截断，引入质量间隙。

**软墙模型 (Soft Wall)**:

引入膨胀子背景：

$$\phi(z) = c z^2$$

产生线性 Regge 轨迹：

$$m_n^2 \sim n$$

#### 夸克 - 胶子等离子体

有限温度 AdS/CFT：

$$ds^2 = \frac{L^2}{z^2} \left( -f(z) dt^2 + d\vec{x}^2 + \frac{dz^2}{f(z)} \right)$$
$$f(z) = 1 - \frac{z^4}{z_h^4}$$

温度：

$$T = \frac{1}{\pi z_h}$$

#### 输运系数

剪切粘度与熵密度比：

$$\frac{\eta}{s} = \frac{1}{4\pi}$$

这是全息流体的普适结果，接近 QGP 实验值。

### 凝聚态物理应用

#### AdS/CMT

应用全息对偶研究强关联电子系统。

#### 超导模型

Holographic Superconductor (Hartnoll et al., 2008):

**模型**:
- AdS 中的带电标量场 $\psi$
- 规范场 $A_\mu$

**作用量**:

$$S = \int d^4x \sqrt{-g} \left[ \frac{1}{16\pi G_N}(R + \frac{6}{L^2}) - \frac{1}{4}F_{\mu\nu}F^{\mu\nu} - |D\psi|^2 - m^2|\psi|^2 \right]$$

**相变**:
- 高温：$\psi = 0$ (正常相)
- 低温：$\psi \neq 0$ (超导相)

#### 非费米液体

全息非费米液体：

$$G_R(\omega, k) \sim \frac{1}{\omega^{2\nu_k} - v_F(k - k_F)}$$

其中 $\nu_k$ 依赖于动量。

#### 量子相变

在零温下的量子临界点：

$$ds^2 = \frac{L^2}{z^2} \left( -\frac{dt^2}{z^{2(z-1)}} + d\vec{x}^2 + dz^2 \right)$$

其中 $z$ 是动力学临界指数。

### 量子信息应用

#### 量子纠错

AdS/CFT 作为量子纠错码：

- **体算符**: 逻辑算符
- **边界**: 物理量子比特
- **冗余**: 全息编码提供容错

#### 复杂度 - 体积猜想

量子计算复杂度与 AdS 体积的关系：

$$\mathcal{C} = \frac{V}{G_N L}$$

#### 火墙悖论

AdS/CFT 为黑洞信息悖论提供新视角：

- 信息存储在边界
- 通过纠缠恢复

---

# 三、数值相对论

## 3.1 黑洞并合模拟

### 计算方法

#### ADM 公式化

Arnowitt-Deser-Misner (ADM) 分解：

$$ds^2 = -\alpha^2 dt^2 + \gamma_{ij}(dx^i + \beta^i dt)(dx^j + \beta^j dt)$$

其中：
- $\alpha$: Lapse 函数
- $\beta^i$: Shift 矢量
- $\gamma_{ij}$: 3 维度规

#### 约束方程

**Hamiltonian 约束**:

$$R + K^2 - K_{ij}K^{ij} = 16\pi\rho$$

**Momentum 约束**:

$$D_j(K^{ij} - \gamma^{ij}K) = 8\pi S^i$$

其中：
- $R$: 3 维 Ricci 标量
- $K_{ij}$: 外蕴曲率
- $K = \gamma^{ij}K_{ij}$: 迹
- $\rho, S^i$: 物质源

#### 演化方程

$$\partial_t \gamma_{ij} = -2\alpha K_{ij} + \mathcal{L}_\beta \gamma_{ij}$$
$$\partial_t K_{ij} = -D_i D_j \alpha + \alpha(R_{ij} - 2K_{ik}K^k_j + KK_{ij}) + \mathcal{L}_\beta K_{ij}$$

### BSSN 公式化

Baumgarte-Shapiro-Shibata-Nakamura (BSSN) 改进稳定性。

#### 变量定义

**共形度规**:

$$\tilde{\gamma}_{ij} = e^{-4\phi} \gamma_{ij}, \quad \det \tilde{\gamma}_{ij} = 1$$

**共形因子**:

$$\phi = \frac{1}{12} \ln(\det \gamma_{ij})$$

**迹分离**:

$$A_{ij} = K_{ij} - \frac{1}{3}\gamma_{ij}K$$
$$\tilde{A}_{ij} = e^{-4\phi} A_{ij}$$

**联络函数**:

$$\tilde{\Gamma}^i = -\partial_j \tilde{\gamma}^{ij}$$

### 初始条件

#### 单黑洞 (Schwarzschild)

**各向同性坐标**:

$$ds^2 = -\left( \frac{1-M/2r}{1+M/2r} \right)^2 dt^2 + \left( 1 + \frac{M}{2r} \right)^4 (dx^2 + dy^2 + dz^2)$$

#### 双黑洞 (Bowen-York)

**初始数据**:

$$\tilde{\gamma}_{ij} = \delta_{ij}$$
$$K = 0$$
$$\tilde{A}_{ij} = \frac{3}{2r^2} [P_i n_j + P_j n_i - (\delta_{ij} - n_i n_j) P^k n_k]$$

其中 $P^i$ 是线动量，$n^i = x^i/r$。

### 规范条件

#### 1+log Slicing

$$\partial_t \alpha = -2\alpha K$$

#### Gamma Driver Shift

$$\partial_t \beta^i = \frac{3}{4} \tilde{\Gamma}^i$$
$$\partial_t \tilde{\Gamma}^i = \partial_t \tilde{\Gamma}^i - \eta \partial_t \beta^i$$

### 数值方法

#### 有限差分

空间离散化：

$$\partial_x f(x_i) \approx \frac{f(x_{i+1}) - f(x_{i-1})}{2\Delta x}$$

#### 自适应网格细化 (AMR)

根据解的梯度动态调整网格分辨率。

#### 稳定性分析

CFL 条件：

$$\frac{\Delta t}{\Delta x} \leq C_{CFL}$$

典型值：$C_{CFL} \approx 0.25-0.5$

---

## 3.2 引力波形建模

### 波形提取

#### Newman-Penrose 标量

引力辐射由 $\Psi_4$ 描述：

$$\Psi_4 = -C_{\alpha\beta\gamma\delta} n^\alpha \bar{m}^\beta n^\gamma \bar{m}^\delta$$

其中 $C_{\alpha\beta\gamma\delta}$ 是 Weyl 张量。

#### 应变

引力波应变：

$$h(t) = h_+(t) - i h_\times(t)$$

与 $\Psi_4$ 的关系：

$$\Psi_4 = \ddot{h}_+ - i \ddot{h}_\times$$

对时间积分两次得到 $h(t)$。

### 波形模型

#### 后牛顿近似 (PN)

适用于旋进阶段 (inspiral)。

**应变展开**:

$$h(t) = \sum_{n=0}^{\infty} x^{n/2} h^{(n/2)PN}(t)$$

其中 $x = (GM\omega/c^3)^{2/3}$。

#### 有效单体 (EOB)

将双体问题映射到有效单体问题。

**有效哈密顿量**:

$$H_{eff} = \mu \sqrt{A(r) \left( 1 + \frac{p_\phi^2}{r^2} + \frac{p_r^2}{B(r)} \right)}$$

其中 $A(r), B(r)$ 是势函数。

#### 数值相对论校准

将 PN/EOB 与 NR 波形匹配。

**校准参数**:

$$\{a_i\}: \text{通过 NR 数据拟合确定}$$

### 波形模板

#### IMR 波形

Inspiral-Merger-Ringdown 完整波形。

**旋进阶段**:

$$h_{inspiral}(t) = A(t) e^{i\Phi(t)}$$

**并合阶段**:

数值拟合公式。

**铃宕阶段**:

准正模 (QNM) 叠加：

$$h_{ringdown} = \sum_n C_n e^{-t/\tau_n} \cos(\omega_n t + \phi_n)$$

### 与观测数据对比

#### 匹配滤波

信噪比 (SNR):

$$\text{SNR}^2 = 4 \int_0^\infty \frac{|\tilde{h}(f)|^2}{S_n(f)} df$$

其中 $S_n(f)$ 是探测器噪声功率谱。

#### 参数估计

贝叶斯推断：

$$p(\theta|d) \propto p(d|\theta) p(\theta)$$

其中 $\theta$ 是源参数。

#### 模型选择

贝叶斯因子：

$$B_{12} = \frac{p(d|M_1)}{p(d|M_2)}$$

### 应用

1. **LIGO/Virgo数据分析**: 实时波形生成
2. **参数估计**: 质量、自旋、距离
3. **检验广义相对论**: 偏离 GR 的搜索
4. **宇宙学**: 标准汽笛测量 Hubble 常数

---

# 四、外部工具集成

## 9.2 推荐集成

### CAMB/CLASS: CMB 功率谱计算

#### 实现指南

**CAMB (Code for Anisotropies in the Microwave Background)**

安装：

```bash
# 从源码安装
git clone https://github.com/cmbant/camb.git
cd camb
python setup.py install
```

**使用示例**:

```python
import camb

# 设置宇宙学参数
pars = camb.CAMBparams()
pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122)
pars.set_matter_power(redshifts=[0.], kmax=10.0)

# 计算功率谱
results = camb.get_results(pars)
powers = results.get_cmb_power_spectra(pars, CMB_unit='muK')

# 获取 TT 谱
tt_spectrum = powers.total[0]

# 绘图
import matplotlib.pyplot as plt
ells = powers.lens_potential[:, 0]
plt.plot(ells, tt_spectrum)
plt.xlabel('Multipole l')
plt.ylabel('C_l^{TT} (muK^2)')
plt.show()
```

**与弦理论集成**:

```python
from src.phenomenology import Inflation

# 从弦理论获取暴胀参数
inflation = Inflation(potential_type='starobinsky')
n_s = inflation.compute_spectral_index()
r = inflation.compute_tensor_scalar_ratio()
A_s = inflation.compute_amplitude()

# 设置 CAMB 参数
pars.set_initial_power(n_s=n_s, r=r, A_s=A_s)

# 计算 CMB 谱
results = camb.get_results(pars)
```

---

### MadGraph: 对撞机物理模拟

#### 集成工作流

**安装**:

```bash
# 下载 MadGraph5_aMC@NLO
wget https://launchpad.net/mg5amcnlo/2.9/2.9.x/+download/MG5_aMC_v2.9.x.tar.gz
tar -xzf MG5_aMC_v2.9.x.tar.gz
cd MG5_aMC_v3
./bin/mg5_aMC
```

**工作流程示例**:

```bash
# MadGraph 命令行
generate p p > t t~
output ttbar_production
launch
```

**Python 接口**:

```python
from madgraph import MG5aMC

# 创建模型
mg = MG5aMC()
mg.import_model('sm')

# 定义过程
mg.generate('p p > t t~')

# 设置对撞机参数
mg.set('ebeam1', 6500)  # GeV
mg.set('ebeam2', 6500)
mg.set('lumi', 140)     # fb^-1

# 运行模拟
mg.launch()

# 获取截面
sigma = mg.get_cross_section()
print(f"σ(ttbar) = {sigma:.2f} pb")
```

**与唯象学模块集成**:

```python
from src.phenomenology import LHCPhysics, Supersymmetry

# 创建超对称模型
susy = Supersymmetry(m_SUSY=2000.0)

# 计算胶微子产生截面
lhc = LHCPhysics(sqrt_s=13.6e3)
sigma_gluino = lhc.compute_sparticle_cross_section('gluino', 2000)

# 生成 MadGraph 卡片
with open('run_card.dat', 'w') as f:
    f.write(f"# 胶微子质量\n{2000.0}\n")
    f.write(f"# 截面 {sigma_gluino:.2e} fb\n")
```

---

### SageMath: 符号计算

#### 理论物理问题集成

**安装**:

```bash
# Ubuntu/Debian
sudo apt-get install sagemath

# 或使用 Docker
docker run -it sagemath/sagemath
```

**弦理论计算示例**:

```python
# SageMath 代码
from sage.all import *

# 定义流形
M = Manifold(10, 'M', structure='Lorentzian')

# 定义度规
g = M.metric()
g[0,0] = -1
g[1,1] = 1
# ... (其他分量)

# 计算曲率
ricci = g.ricci()
scalar_curvature = g.ricci_scalar()

print(f"Ricci 标量：{scalar_curvature}")

# Calabi-Yau 条件
if ricci.is_zero():
    print("✓ Ricci 平坦流形")
```

**与 Python 模块集成**:

```python
# 在 Python 中调用 SageMath
import subprocess

def run_sage_calculation(code_string):
    """运行 SageMath 计算"""
    result = subprocess.run(
        ['sage', '-c', code_string],
        capture_output=True,
        text=True
    )
    return result.stdout

# 计算 Christoffel 符号
sage_code = """
M = Manifold(4, 'M')
g = M.metric()
g[0,0] = -1; g[1,1] = 1; g[2,2] = 1; g[3,3] = 1
nabla = g.connection()
print(nabla.display())
"""

result = run_sage_calculation(sage_code)
print(result)
```

---

### Mathematica: 解析计算

#### 实现方案

**安装**:

需要 Wolfram Mathematica 许可证。

**Python 接口 (Wolfram Language)**:

```python
from wolframclient.evaluation import WolframLanguageSession
from wolframclient.language import wl

# 创建会话
session = WolframLanguageSession()

# 计算弦振动模式
result = session.evaluate(wl.Solve(
    wl.Eq(wl.D(wl.X(wl.Sigma, wl.t), {wl.t, 2}), 
          wl.D(wl.X(wl.Sigma, wl.t), {wl.Sigma, 2})),
    wl.X(wl.Sigma, wl.t)
))

print(result)

# 计算超对称代数
susy_algebra = session.evaluate(wl.Comm(
    wl.Q[alpha], wl.Q[beta]
))
```

**超引力计算示例**:

```mathematica
(* Mathematica 代码 *)
(* 11 维超引力作用量 *)
S = Integrate[
  Sqrt[-g] (R - 1/48 F[4]^2) - 1/6 A[3] \[Wedge] F[4] \[Wedge] F[4],
  {x, 0, 10}
];

(* 变分得到运动方程 *)
eqns = VariationalMethods`EulerEquations[S, {g, A[3]}, {x}];
```

**与 Python 集成**:

```python
# 从 Mathematica 导入结果
import wolframclient.function as wlf

# 计算 Feynman 图
diagram = wlf.wl_evaluate('''
FeynCalc`FeynAmp[
  FeynCalc`FCI[Quark[p1] -> Quark[p2] + Gluon[k]],
  GaugeRules -> {FeynCalc`FeynmanGauge}
]
''')

# 在 Python 中使用
amplitude = diagram['amplitude']
cross_section = calculate_cross_section(amplitude)
```

---

## 集成架构示例

### 完整工作流

```python
"""
弦理论唯象学完整计算工作流
"""

from src.m_theory import MTheory
from src.compactification import CalabiYauManifold
from src.phenomenology import StandardModel, Inflation, LHCPhysics
import camb
from madgraph import MG5aMC

# 1. M 理论紧致化
print("="*60)
print("步骤 1: M 理论紧致化")
print("="*60)

m_theory = MTheory(dimensions=11)
cy = CalabiYauManifold(dimension=6, hodge_numbers=(1, 101))

# 获取模空间参数
moduli_params = cy.get_moduli_parameters()
print(f"Kähler 模：{moduli_params['kahler']}")
print(f"复结构模：{moduli_params['complex_structure']}")

# 2. 维度约化
print("\n步骤 2: 维度约化到 4 维")
print("="*60)

# 从紧致化得到 4 维有效理论
gauge_couplings = cy.compute_gauge_couplings()
yukawa_couplings = cy.compute_yukawa_couplings()

print(f"规范耦合：{gauge_couplings}")

# 3. 唯象学预测
print("\n步骤 3: 唯象学预测")
print("="*60)

sm = StandardModel()
inflation = Inflation(potential_type='starobinsky')

# 计算暴胀参数
n_s = inflation.compute_spectral_index()
r = inflation.compute_tensor_scalar_ratio()

print(f"谱指数 n_s = {n_s:.4f}")
print(f"张量比 r = {r:.4e}")

# 4. CMB 功率谱 (CAMB)
print("\n步骤 4: CMB 功率谱计算 (CAMB)")
print("="*60)

pars = camb.CAMBparams()
pars.set_cosmology(H0=67.5, ombh2=0.022, omch2=0.122)
pars.set_initial_power(n_s=n_s, r=r, A_s=2.1e-9)

results = camb.get_results(pars)
powers = results.get_cmb_power_spectra(pars)

print("✓ CMB TT 谱计算完成")

# 5. LHC 预测 (MadGraph)
print("\n步骤 5: LHC 预测 (MadGraph)")
print("="*60)

lhc = LHCPhysics(sqrt_s=13.6e3, luminosity=140.0)

# 超对称粒子产生
sigma_gluino = lhc.compute_sparticle_cross_section('gluino', 2000)
sigma_stop = lhc.compute_sparticle_cross_section('stop', 1500)

print(f"胶微子产生截面：{sigma_gluino:.2f} fb")
print(f"Stop 产生截面：{sigma_stop:.2f} fb")

# 6. 与实验对比
print("\n步骤 6: 实验验证")
print("="*60)

from src.phenomenology import ExperimentalConstraints

constraints = ExperimentalConstraints()

# 检查限制
particle_constraints = constraints.check_particle_constraints({
    'h': 125.1,
    'gluino': 2000,
    'stop': 1500
})

cosmo_constraints = constraints.check_cosmology_constraints(
    omega_dm=0.265,
    n_s=n_s,
    r=r
)

# 打印总结
constraints.print_constraint_summary(particle_constraints)
constraints.print_constraint_summary(cosmo_constraints)

print("\n✓ 完整工作流完成")
```

---

## 参考文献

### 弦场论

1. Witten, E. (1986). "Non-commutative Geometry and String Field Theory". Nucl. Phys. B268, 253.
2. Zwiebach, B. (1992). "Closed String Field Theory: Quantum Action and the Batalin-Vilkovisky Master Equation". Nucl. Phys. B390, 33.
3. Sen, A. (1999). "Non-perturbative Background Independent Field Theory of Open Superstrings". Int. J. Mod. Phys. A14, 4061.

### AdS/CFT

4. Maldacena, J. (1997). "The Large N Limit of Superconformal Field Theories and Supergravity". Adv. Theor. Math. Phys. 2, 231.
5. Gubser, S.S., Klebanov, I.R., Polyakov, A.M. (1998). "Gauge Theory Correlators from Non-critical String Theory". Phys. Lett. B428, 105.
6. Ryu, S., Takayanagi, T. (2006). "Holographic Derivation of Entanglement Entropy from AdS/CFT". Phys. Rev. Lett. 96, 181602.

### 数值相对论

7. Baumgarte, T.W., Shapiro, S.L. (1998). "Numerical Integration of Einstein's Field Equations". Phys. Rev. D59, 024007.
8. Campanelli, M. et al. (2006). "Accurate Evolutions of Orbiting Black-Hole Binaries without Excision". Phys. Rev. Lett. 96, 111101.
9. Buonanno, A., Damour, T. (1999). "Effective One-Body Approach to General Relativistic Two-Body Dynamics". Phys. Rev. D59, 084006.

### 计算工具

10. Lewis, A., Challinor, A., Lasenby, A. (1999). "Efficient Computation of CMB Anisotropies". Astrophys. J. 538, 473. (CAMB)
11. Alipour, J. et al. (2014). "MadGraph 5: Going Beyond". JHEP 06, 128.
12. Stein, W.A. et al. (2012). "Sage Mathematics Software". Open Source Mathematics.

---

**文档版本**: 1.0.0  
**生成日期**: 2026-04-10  
**适用对象**: 高级物理学学生和研究人员  
**前置知识**: 广义相对论、量子场论、弦理论基础
