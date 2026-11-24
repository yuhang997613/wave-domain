"""
涌现可视化模块 — 纯文本/ASCII 渲染

不依赖 matplotlib，使用 Unicode 方框字符和块字符生成终端可视化。
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Any
from datetime import datetime

# ── 块字符 (从浅到深) ──
BLOCKS = [' ', '▁', '▂', '▃', '▄', '▅', '▆', '▇', '█']
# ── 双色块字符 (用于热力图) ──
HEAT_BLOCKS = [' ', '░', '▒', '▓', '█']

# ── 角色颜色标记 ──
ROLE_MARKS = {
    'LEADER':   '◆',
    'FOLLOWER': '●',
    'BRIDGE':   '▲',
    'ISOLATE':  '○',
}


class EmergenceVisualizer:
    """
    涌现可视化器 — 纯 ASCII/Unicode 渲染

    使用方框字符 (│├└┬┼─) 和块字符 (█▄▀▌▐) 生成终端可视化。
    无需 matplotlib 或任何外部依赖。
    """

    def __init__(self, width: int = 80, height: int = 20):
        self.width = width
        self.height = height

    # ─────────────────────────────────────────────────────────────────
    # 核心渲染原语
    # ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize(data, out_min: float = 0.0, out_max: float = 1.0):
        """归一化数据到 [out_min, out_max]"""
        data = np.asarray(data, dtype=np.float64)
        d_min, d_max = data.min(), data.max()
        if d_max - d_min < 1e-10:
            return np.full_like(data, (out_min + out_max) / 2)
        return out_min + (data - d_min) / (d_max - d_min) * (out_max - out_min)

    @staticmethod
    def _to_scalar(x) -> float:
        """安全地将任意值转为 float"""
        if isinstance(x, (int, float)):
            return float(x)
        if torch.is_tensor(x):
            return float(x.detach().cpu().item())
        if isinstance(x, np.ndarray):
            return float(x.item())
        return float(x)

    # ─────────────────────────────────────────────────────────────────
    # plot_emergence_strength — ASCII 折线图
    # ─────────────────────────────────────────────────────────────────

    def plot_emergence_strength(self, history: List[Dict]) -> str:
        """
        绘制涌现强度随时间变化的 ASCII 折线图。

        Args:
            history: List[Dict], 每个元素包含 'emergence_strength' 等键

        Returns:
            str: 多行 ASCII 折线图
        """
        if not history:
            return "(无数据)"

        # 提取涌现强度序列
        values = []
        for h in history:
            es = h.get('emergence_strength', 0.0)
            values.append(self._to_scalar(es))

        return self._ascii_line_chart(
            values,
            title="涌现强度 (Emergence Strength)",
            y_label="强度",
            y_min=0.0,
            y_max=1.0,
        )

    # ─────────────────────────────────────────────────────────────────
    # plot_sync_order — 同步序参量 ASCII 折线图
    # ─────────────────────────────────────────────────────────────────

    def plot_sync_order(self, history: List[float]) -> str:
        """
        绘制同步序参量随时间变化的 ASCII 折线图。

        Args:
            history: List[float], 同步序参量历史

        Returns:
            str: 多行 ASCII 折线图
        """
        if not history:
            return "(无数据)"

        values = [self._to_scalar(v) for v in history]
        return self._ascii_line_chart(
            values,
            title="同步序参量 (Sync Order Parameter)",
            y_label="r",
            y_min=0.0,
            y_max=1.0,
        )

    # ─────────────────────────────────────────────────────────────────
    # plot_emotion_heatmap — ASCII 热力图
    # ─────────────────────────────────────────────────────────────────

    def plot_emotion_heatmap(self, emotions: torch.Tensor) -> str:
        """
        绘制 Agent 情感热力图，使用块字符。

        Args:
            emotions: torch.Tensor [n_agents, emotion_dim]

        Returns:
            str: 多行 ASCII 热力图
        """
        if emotions is None or emotions.numel() == 0:
            return "(无数据)"

        data = emotions.detach().cpu().numpy()
        if data.ndim == 1:
            data = data.reshape(1, -1)

        n_agents, dim = data.shape
        # 裁剪显示维度
        max_dim = min(dim, 40)
        data = data[:, :max_dim]

        # 归一化
        normed = self._normalize(data, 0, 1)

        lines = []
        lines.append(f"┌{'─' * (max_dim + 12)}┐")
        lines.append(f"│ 情感热力图 (Emotion Heatmap)  agents={n_agents} dim={dim}{' ' * (max_dim - 28)}│")
        lines.append(f"├{'─' * (max_dim + 12)}┤")

        for i in range(min(n_agents, 30)):
            row = normed[i]
            chars = ''.join(self._block_char(v) for v in row)
            label = f"A{i:<3}"
            lines.append(f"│ {label} {chars} │")

        if n_agents > 30:
            lines.append(f"│ ... 共 {n_agents} 个 Agent (仅显示前30) {' ' * (max_dim - 20)}│")

        lines.append(f"└{'─' * (max_dim + 12)}┘")
        return '\n'.join(lines)

    # ─────────────────────────────────────────────────────────────────
    # plot_social_network — ASCII 社交网络图
    # ─────────────────────────────────────────────────────────────────

    def plot_social_network(self, adjacency: torch.Tensor, roles: List[str]) -> str:
        """
        绘制 ASCII 社交网络图。

        Args:
            adjacency: torch.Tensor [n_agents, n_agents] 邻接矩阵
            roles: List[str] 每个 Agent 的角色

        Returns:
            str: 多行 ASCII 社交网络图
        """
        if adjacency is None or adjacency.numel() == 0:
            return "(无数据)"

        adj = adjacency.detach().cpu().numpy()
        n = adj.shape[0]
        max_display = min(n, 24)

        lines = []
        lines.append(f"╔══════════════════════════════════════════════════════╗")
        lines.append(f"║  社交网络图 (Social Network)  n={n}                  ║")
        lines.append(f"╠══════════════════════════════════════════════════════╣")

        # 邻接矩阵 (截断显示)
        lines.append(f"║  邻接矩阵 (前{max_display}×{max_display}):")
        header = "    " + ''.join(f"{j:>3}" for j in range(max_display))
        lines.append(f"║  {header}")

        for i in range(max_display):
            row_vals = [min(adj[i, j], 0.999) for j in range(max_display)]
            row_chars = ''.join(self._block_char(v) for v in row_vals)
            role = roles[i] if i < len(roles) else '?'
            mark = ROLE_MARKS.get(role, '?')
            lines.append(f"║ {mark}{i:<3}{row_chars}")

        # 角色图例
        lines.append(f"║")
        lines.append(f"║  角色分布:")
        for role, mark in ROLE_MARKS.items():
            count = roles.count(role) if roles else 0
            lines.append(f"║    {mark} {role:<10} ×{count}")

        # 网络统计
        in_degree = adj.sum(axis=0)
        out_degree = adj.sum(axis=1)
        lines.append(f"║")
        lines.append(f"║  入度:  avg={in_degree.mean():.2f}  max={in_degree.max():.1f}")
        lines.append(f"║  出度:  avg={out_degree.mean():.2f}  max={out_degree.max():.1f}")
        lines.append(f"║  边密度: {(adj > 0.01).sum() / (n*n):.3f}")

        lines.append(f"╚══════════════════════════════════════════════════════╝")
        return '\n'.join(lines)

    # ─────────────────────────────────────────────────────────────────
    # plot_cultural_distance_matrix — ASCII 距离矩阵
    # ─────────────────────────────────────────────────────────────────

    def plot_cultural_distance_matrix(self, distances: torch.Tensor) -> str:
        """
        绘制 ASCII 文化距离矩阵。

        Args:
            distances: torch.Tensor [n_agents, n_agents]

        Returns:
            str: 多行 ASCII 距离矩阵
        """
        if distances is None or distances.numel() == 0:
            return "(无数据)"

        dist = distances.detach().cpu().numpy()
        n = dist.shape[0]
        max_display = min(n, 20)

        lines = []
        lines.append(f"┌{'─' * 54}┐")
        lines.append(f"│  文化距离矩阵 (Cultural Distance Matrix)  n={n}  {' ' * 4}│")
        lines.append(f"├{'─' * 54}┤")

        if n <= max_display:
            # 完整显示
            header = "     " + ''.join(f"{j:>4}" for j in range(n))
            lines.append(f"│ {header} │")
            for i in range(n):
                row_str = ' '.join(f"{dist[i, j]:.2f}" for j in range(n))
                lines.append(f"│ {i:>3} [{row_str}] │")
        else:
            # 截断显示
            header = "     " + ''.join(f"{j:>4}" for j in range(max_display))
            lines.append(f"│ {header} ... │")
            for i in range(max_display):
                row_str = ' '.join(f"{dist[i, j]:.2f}" for j in range(max_display))
                lines.append(f"│ {i:>3} [{row_str}] ... │")
            lines.append(f"│ ...  (共 {n}×{n}，仅显示前 {max_display}×{max_display}){' ' * 8}│")

        # 统计
        mean_d = dist.mean()
        std_d = dist.std()
        triu = dist[np.triu_indices(n, k=1)]
        lines.append(f"├{'─' * 54}┤")
        lines.append(f"│  μ={mean_d:.4f}  σ={std_d:.4f}  max={triu.max():.4f}  min={triu.min():.4f}  {' ' * 4}│")
        lines.append(f"└{'─' * 54}┘")
        return '\n'.join(lines)

    # ─────────────────────────────────────────────────────────────────
    # plot_role_distribution — ASCII 柱状图
    # ─────────────────────────────────────────────────────────────────

    def plot_role_distribution(self, role_counts: Dict[str, int]) -> str:
        """
        绘制角色分布的 ASCII 柱状图。

        Args:
            role_counts: Dict[str, int], 如 {'LEADER': 3, 'FOLLOWER': 5, ...}

        Returns:
            str: 多行 ASCII 柱状图
        """
        if not role_counts:
            return "(无数据)"

        total = sum(role_counts.values())
        max_val = max(role_counts.values()) if role_counts else 1
        # 固定角色顺序
        role_order = ['LEADER', 'FOLLOWER', 'BRIDGE', 'ISOLATE']
        ordered = [(r, role_counts.get(r, 0)) for r in role_order if r in role_counts]
        # 追加未在预设顺序中的角色
        for r, c in role_counts.items():
            if r not in role_order:
                ordered.append((r, c))

        bar_width = 40
        lines = []
        lines.append(f"┌{'─' * 60}┐")
        lines.append(f"│  角色分布 (Role Distribution)  total={total}  {' ' * 16}│")
        lines.append(f"├{'─' * 60}┤")

        for role, count in ordered:
            pct = count / total * 100 if total > 0 else 0
            filled = int(count / max_val * bar_width) if max_val > 0 else 0
            bar = '█' * filled + '░' * (bar_width - filled)
            mark = ROLE_MARKS.get(role, ' ')
            lines.append(f"│ {mark} {role:<10} {bar} {count:>4} ({pct:5.1f}%) │")

        lines.append(f"└{'─' * 60}┘")
        return '\n'.join(lines)

    # ─────────────────────────────────────────────────────────────────
    # render_dashboard — 完整文本仪表盘
    # ─────────────────────────────────────────────────────────────────

    def render_dashboard(self, state: Dict) -> str:
        """
        渲染完整的文本仪表盘，包含所有指标。

        Args:
            state: Dict, 包含 emergence, sync, metrics, agent_states 等

        Returns:
            str: 多行文本仪表盘
        """
        lines = []
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # ── 头部 ──
        lines.append("╔" + "═" * 68 + "╗")
        lines.append("║" + "  🌊 全域波域涌现仪表盘 (WaveDomain Emergence Dashboard)".center(66) + "║")
        lines.append("║" + f"  {ts}".ljust(67) + "║")
        lines.append("╠" + "═" * 68 + "╣")

        # ── 系统概览 ──
        lines.append("║  ┌─ 系统概览 ".ljust(67) + "║")
        step = state.get('step', state.get('n_steps', '?'))
        n_agents = state.get('n_agents', '?')
        elapsed = state.get('elapsed_time', state.get('total_time', 0.0))
        lines.append(f"║  │  Step: {step}  |  Agents: {n_agents}  |  耗时: {elapsed:.3f}s".ljust(67) + "║")

        # ── 涌现指标 ──
        emergence = state.get('emergence', {})
        if emergence:
            lines.append("║  ├─ 涌现指标 ".ljust(67) + "║")
            es = self._to_scalar(emergence.get('emergence_strength', 0))
            lines.append(f"║  │  │  涌现强度:  {self._bar_30(es)} {es:.3f}".ljust(67) + "║")

            behavior = emergence.get('behavior_mode', emergence.get('emergent_behavior', '?'))
            lines.append(f"║  │  │  行为模式:  {behavior}".ljust(67) + "║")

            if 'polarization' in emergence:
                pol = emergence['polarization']
                if isinstance(pol, dict):
                    pd_val = self._to_scalar(pol.get('polarization_degree', 0))
                    lines.append(f"║  │  │  极化程度:  {self._bar_30(pd_val)} {pd_val:.3f}".ljust(67) + "║")
                else:
                    lines.append(f"║  │  │  极化程度:  {self._to_scalar(pol):.3f}".ljust(67) + "║")

            if 'metrics' in emergence:
                m = emergence['metrics']
                if 'creativity_novelty' in m:
                    cn = self._to_scalar(m['creativity_novelty'])
                    lines.append(f"║  │  │  创造力:    {self._bar_30(cn)} {cn:.3f}".ljust(67) + "║")

            if 'social_result' in emergence:
                sr = emergence['social_result']
                if 'role_counts' in sr:
                    rc = sr['role_counts']
                    lines.append(f"║  │  │  角色: L={rc.get('LEADER',0)} F={rc.get('FOLLOWER',0)} B={rc.get('BRIDGE',0)} I={rc.get('ISOLATE',0)}".ljust(67) + "║")
                if 'hierarchy_depth' in sr:
                    lines.append(f"║  │  │  层级深度:  {sr['hierarchy_depth']}".ljust(67) + "║")

            if 'cultural_result' in emergence:
                cr = emergence['cultural_result']
                if 'displacement' in cr:
                    lines.append(f"║  │  │  文化位移:  {cr['displacement']:.4f}".ljust(67) + "║")

            if 'resonance_result' in emergence:
                rr = emergence['resonance_result']
                res = self._to_scalar(rr.get('resonance_strength', 0))
                lines.append(f"║  │  │  共鸣强度:  {self._bar_30(res)} {res:.3f}".ljust(67) + "║")

        # ── 同步指标 ──
        sync = state.get('sync', {})
        if sync:
            lines.append("║  ├─ 同步指标 ".ljust(67) + "║")
            if hasattr(sync, 'order_parameter'):
                r = self._to_scalar(sync.order_parameter)
                lines.append(f"║  │  │  序参量 r:  {self._bar_30(r)} {r:.3f}".ljust(67) + "║")
            if hasattr(sync, 'coherence'):
                lines.append(f"║  │  │  相干性:    {sync.coherence:.3f}".ljust(67) + "║")
            if hasattr(sync, 'cluster_order_params') and sync.cluster_order_params:
                cop = sync.cluster_order_params
                lines.append(f"║  │  │  簇序参量:  μ={np.mean(cop):.3f} σ={np.std(cop):.3f}".ljust(67) + "║")

        # ── Agent 状态 ──
        agent_states = state.get('agent_states', {})
        if agent_states:
            lines.append("║  ├─ Agent 状态 ".ljust(67) + "║")
            if isinstance(agent_states, dict):
                tensions = []
                valences = []
                for aid, ws in agent_states.items():
                    if hasattr(ws, 'get_tension_level'):
                        tensions.append(ws.get_tension_level())
                    if hasattr(ws, 'get_emotion_valence'):
                        valences.append(ws.get_emotion_valence())
                if tensions:
                    lines.append(f"║  │  │  张力:      μ={np.mean(tensions):.3f} σ={np.std(tensions):.3f}".ljust(67) + "║")
                if valences:
                    lines.append(f"║  │  │  效价:      μ={np.mean(valences):.3f} σ={np.std(valences):.3f}".ljust(67) + "║")

        # ── 性能指标 ──
        metrics = state.get('metrics', {})
        if metrics:
            lines.append("║  ├─ 性能指标 ".ljust(67) + "║")
            if 'avg_step_time' in metrics:
                lines.append(f"║  │  │  平均步时:  {metrics['avg_step_time']:.4f}s".ljust(67) + "║")

        # ── 底部 ──
        lines.append("╚" + "═" * 68 + "╝")

        return '\n'.join(lines)

    # ─────────────────────────────────────────────────────────────────
    # export_html_report — 生成 HTML 报告
    # ─────────────────────────────────────────────────────────────────

    def export_html_report(self, history: List[Dict], output_path: str):
        """
        生成独立的 HTML 报告（内嵌 CSS，无外部依赖）。

        Args:
            history: List[Dict], 每步的完整状态
            output_path: str, 输出文件路径
        """
        # 提取数据
        steps = []
        emergence_strengths = []
        sync_orders = []
        resonance_strengths = []
        polarizations = []
        behavior_modes = []
        creativity_novelties = []

        for i, h in enumerate(history):
            steps.append(i)
            emergence = h.get('emergence', {})
            emergence_strengths.append(self._to_scalar(emergence.get('emergence_strength', 0)))

            sync = h.get('sync', {})
            if hasattr(sync, 'order_parameter'):
                sync_orders.append(self._to_scalar(sync.order_parameter))
            else:
                sync_orders.append(0.0)

            resonance = emergence.get('resonance_result', {})
            resonance_strengths.append(self._to_scalar(resonance.get('resonance_strength', 0)))

            polarization = emergence.get('polarization', {})
            if isinstance(polarization, dict):
                polarizations.append(self._to_scalar(polarization.get('polarization_degree', 0)))
            else:
                polarizations.append(0.0)

            behavior_modes.append(emergence.get('behavior_mode', emergence.get('emergent_behavior', '?')))

            creative = emergence.get('creative_result', {})
            creativity_novelties.append(self._to_scalar(creative.get('novelty_score', 0)))

        # 构建 HTML
        html = self._build_html(
            steps=steps,
            emergence_strengths=emergence_strengths,
            sync_orders=sync_orders,
            resonance_strengths=resonance_strengths,
            polarizations=polarizations,
            behavior_modes=behavior_modes,
            creativity_novelties=creativity_novelties,
            n_steps=len(history),
        )

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html)

    # ─────────────────────────────────────────────────────────────────
    # 内部辅助方法
    # ─────────────────────────────────────────────────────────────────

    def _ascii_line_chart(self, values: List[float], title: str,
                          y_label: str, y_min: float = 0.0, y_max: float = 1.0) -> str:
        """通用 ASCII 折线图渲染器"""
        n = len(values)
        if n == 0:
            return "(无数据)"

        plot_width = min(self.width - 12, max(40, n))
        plot_height = self.height

        # 降采样
        if n > plot_width:
            indices = np.linspace(0, n - 1, plot_width, dtype=int)
            plot_vals = np.array([values[i] for i in indices])
            x_labels = [f"{i}" for i in indices]
        else:
            plot_vals = np.array(values)
            x_labels = [f"{i}" for i in range(n)]
            plot_width = n

        # 裁剪到 [y_min, y_max]
        plot_vals = np.clip(plot_vals, y_min, y_max)

        # 构建画布
        canvas = [[' ' for _ in range(plot_width)] for _ in range(plot_height)]

        # 绘制数据点
        for x, v in enumerate(plot_vals):
            y = int((1.0 - (v - y_min) / (y_max - y_min)) * (plot_height - 1))
            y = max(0, min(plot_height - 1, y))
            canvas[y][x] = '█'

        # 渲染
        lines = []
        lines.append(f"┌{'─' * (plot_width + 10)}┐")
        lines.append(f"│ {title}{' ' * max(0, plot_width + 8 - len(title))}│")
        lines.append(f"├{'─' * (plot_width + 10)}┤")

        for row_idx in range(plot_height):
            y_val = y_max - (y_max - y_min) * row_idx / (plot_height - 1) if plot_height > 1 else y_max
            label = f"{y_val:.2f}"
            line = ''.join(canvas[row_idx])
            lines.append(f"│ {label:<4}│{line}│")

        # X 轴
        lines.append(f"│      ├{'─' * plot_width}┤")
        # X 轴标签 (每隔一定间隔)
        step = max(1, plot_width // 10)
        x_label_line = "│      │"
        for i in range(plot_width):
            if i % step == 0:
                x_label_line += '┬'
            else:
                x_label_line += '─'
        x_label_line += '│'
        lines.append(x_label_line)

        # 数值标签
        x_val_line = "│      "
        for i in range(plot_width):
            if i % step == 0:
                lbl = x_labels[i]
                x_val_line += lbl[:1]
            else:
                x_val_line += ' '
        if len(x_val_line) < plot_width + 7:
            x_val_line += ' ' * (plot_width + 7 - len(x_val_line))
        x_val_line += '│'
        lines.append(x_val_line)

        lines.append(f"└{'─' * (plot_width + 10)}┘")
        return '\n'.join(lines)

    @staticmethod
    def _block_char(value: float) -> str:
        """将 [0, 1] 值映射到块字符"""
        v = max(0.0, min(1.0, value))
        idx = int(v * (len(BLOCKS) - 1))
        return BLOCKS[idx]

    @staticmethod
    def _bar_30(value: float) -> str:
        """生成 30 字符宽的进度条"""
        v = max(0.0, min(1.0, value))
        filled = int(v * 30)
        return '█' * filled + '░' * (30 - filled)

    # ─────────────────────────────────────────────────────────────────
    # HTML 报告构建
    # ─────────────────────────────────────────────────────────────────

    def _build_html(self, steps, emergence_strengths, sync_orders,
                    resonance_strengths, polarizations, behavior_modes,
                    creativity_novelties, n_steps) -> str:
        """构建独立的 HTML 报告"""

        # SVG 折线图生成函数
        def make_svg_line(data, color, label, y_min=0.0, y_max=1.0, width=700, height=150):
            if not data:
                return ''
            n = len(data)
            x_step = width / max(1, n - 1)
            points = []
            for i, v in enumerate(data):
                x = i * x_step
                y = height - ((v - y_min) / max(1e-10, y_max - y_min)) * height
                points.append(f"{x:.1f},{y:.1f}")
            polyline = ' '.join(points)
            return (
                f'<svg width="{width}" height="{height}" class="chart">'
                f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{polyline}"/>'
                f'<text x="5" y="15" class="chart-label">{label}</text>'
                f'</svg>'
            )

        svg_emergence = make_svg_line(emergence_strengths, '#ff6b6b', 'Emergence Strength')
        svg_sync = make_svg_line(sync_orders, '#4ecdc4', 'Sync Order')
        svg_resonance = make_svg_line(resonance_strengths, '#ffe66d', 'Resonance Strength')
        svg_polarization = make_svg_line(polarizations, '#a29bfe', 'Polarization')
        svg_creativity = make_svg_line(creativity_novelties, '#fd79a8', 'Creativity')

        # 行为模式统计
        behavior_counts = {}
        for bm in behavior_modes:
            behavior_counts[bm] = behavior_counts.get(bm, 0) + 1
        behavior_rows = ''.join(
            f'<tr><td>{bm}</td><td>{cnt}</td><td>{cnt/n_steps*100:.1f}%</td></tr>'
            for bm, cnt in sorted(behavior_counts.items(), key=lambda x: -x[1])
        )

        # 最终值
        final_emergence = emergence_strengths[-1] if emergence_strengths else 0
        final_sync = sync_orders[-1] if sync_orders else 0
        final_polarization = polarizations[-1] if polarizations else 0
        final_creativity = creativity_novelties[-1] if creativity_novelties else 0

        return f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>WaveDomain 涌现报告</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', 'Microsoft YaHei', sans-serif;
    background: #0a0a1a;
    color: #e0e0e0;
    padding: 20px;
  }}
  .container {{ max-width: 900px; margin: 0 auto; }}
  h1 {{
    text-align: center;
    color: #4ecdc4;
    margin-bottom: 5px;
    font-size: 28px;
  }}
  .subtitle {{
    text-align: center;
    color: #888;
    margin-bottom: 30px;
    font-size: 14px;
  }}
  .cards {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 15px;
    margin-bottom: 30px;
  }}
  .card {{
    background: #12122a;
    border: 1px solid #2a2a4a;
    border-radius: 10px;
    padding: 18px;
    text-align: center;
  }}
  .card .value {{
    font-size: 32px;
    font-weight: bold;
    margin: 8px 0;
  }}
  .card .label {{
    font-size: 12px;
    color: #888;
    text-transform: uppercase;
  }}
  .chart-container {{
    background: #12122a;
    border: 1px solid #2a2a4a;
    border-radius: 10px;
    padding: 20px;
    margin-bottom: 20px;
  }}
  .chart-container h2 {{
    color: #ccc;
    font-size: 16px;
    margin-bottom: 15px;
  }}
  .chart {{ width: 100%; overflow: hidden; }}
  .chart-label {{ font-size: 11px; fill: #888; }}
  .behavior-table {{
    width: 100%;
    border-collapse: collapse;
    margin-top: 10px;
  }}
  .behavior-table th, .behavior-table td {{
    padding: 8px 12px;
    border-bottom: 1px solid #2a2a4a;
    text-align: left;
  }}
  .behavior-table th {{ color: #888; font-size: 12px; }}
  .footer {{
    text-align: center;
    color: #555;
    font-size: 12px;
    margin-top: 30px;
  }}
  .em-color {{ color: #ff6b6b; }}
  .sync-color {{ color: #4ecdc4; }}
  .pol-color {{ color: #a29bfe; }}
  .crea-color {{ color: #fd79a8; }}
</style>
</head>
<body>
<div class="container">
  <h1>🌊 WaveDomain 涌现报告</h1>
  <p class="subtitle">生成时间: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}  |  总步数: {n_steps}</p>

  <div class="cards">
    <div class="card">
      <div class="label">涌现强度</div>
      <div class="value em-color">{final_emergence:.3f}</div>
    </div>
    <div class="card">
      <div class="label">同步序参量</div>
      <div class="value sync-color">{final_sync:.3f}</div>
    </div>
    <div class="card">
      <div class="label">极化程度</div>
      <div class="value pol-color">{final_polarization:.3f}</div>
    </div>
    <div class="card">
      <div class="label">创造力</div>
      <div class="value crea-color">{final_creativity:.3f}</div>
    </div>
  </div>

  <div class="chart-container">
    <h2>📈 涌现强度</h2>
    {svg_emergence}
  </div>

  <div class="chart-container">
    <h2>📈 同步序参量</h2>
    {svg_sync}
  </div>

  <div class="chart-container">
    <h2>📈 共鸣强度</h2>
    {svg_resonance}
  </div>

  <div class="chart-container">
    <h2>📈 极化程度</h2>
    {svg_polarization}
  </div>

  <div class="chart-container">
    <h2>📈 创造力</h2>
    {svg_creativity}
  </div>

  <div class="chart-container">
    <h2>📊 行为模式分布</h2>
    <table class="behavior-table">
      <tr><th>模式</th><th>次数</th><th>占比</th></tr>
      {behavior_rows}
    </table>
  </div>

  <p class="footer">WaveDomain Emergence Report — Generated by EmergenceVisualizer</p>
</div>
</body>
</html>'''