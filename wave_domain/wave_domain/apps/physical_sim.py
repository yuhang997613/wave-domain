"""
物理世界模拟 — 弦论世界

模块:
- StringObject: 振动弦 (位置/振动模式/张力/质量)
- StringWorld: 3D 弦世界 (多个弦 + 环境)
- EnvironmentEvolution: 环境演化 (温度/引力/电磁场随时间变化)
- ObjectInteraction: 弦的碰撞 / 聚变 / 裂变
- ObserverEffect: 观测者效应 — 测量会扰动世界

物理模型:
  弦振动: y(x,t) = Σ_n A_n · sin(nπx/L) · cos(ω_n · t + φ_n)
  弦张力: T
  振动频率: ω_n = nπ·√(T/μ) / L
  碰撞: 距离 < R1 + R2 → 触发 interaction
  聚变: 两个弦合并, 振动模式叠加
  裂变: 一个弦分裂, 振动模式拆分
  观测: 测量会扰动波函数 (collapse to eigenstate)
"""

import math
import random
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field

import torch
import numpy as np

from wave_domain.core.wave_tensor import ComplexWaveTensor


# ============================================================
# 弦对象
# ============================================================

@dataclass
class VibrationMode:
    """单阶振动模式"""
    n: int            # 模数 n
    amplitude: float  # 振幅 A_n
    phase: float      # 相位 φ_n
    omega: float      # 频率 ω_n


class StringObject:
    """
    弦对象: 一个简化的"一维弦"嵌入 3D 空间

    属性:
    - object_id, position: 标识和位置
    - length, mass, tension: 物理参数
    - vibration_modes: 振动模式列表
    - velocity: 移动速度
    """

    def __init__(self,
                 object_id: int,
                 position: Tuple[float, float, float] = (0.0, 0.0, 0.0),
                 length: float = 1.0,
                 mass: float = 1.0,
                 tension: float = 1.0,
                 n_modes: int = 4,
                 seed: Optional[int] = None):
        if seed is not None:
            rng = random.Random(seed)
        else:
            rng = random.Random()
        self.object_id = object_id
        self.position = np.array(position, dtype=np.float64)
        self.length = length
        self.mass = mass
        self.tension = tension
        self.velocity = np.zeros(3, dtype=np.float64)
        self.alive = True
        self.creation_time = 0.0

        # 线密度
        self.linear_density = mass / length

        # 振动模式
        self.vibration_modes: List[VibrationMode] = []
        for n in range(1, n_modes + 1):
            # ω_n = nπ·√(T/μ)/L
            omega = n * math.pi * math.sqrt(tension / (self.linear_density + 1e-9)) / length
            mode = VibrationMode(
                n=n,
                amplitude=rng.uniform(0.05, 0.3),
                phase=rng.uniform(0, 2 * math.pi),
                omega=omega,
            )
            self.vibration_modes.append(mode)

        # 半径 (用于碰撞检测)
        self.radius = 0.5 * (length + 0.5)

    def vibrate(self, t: float) -> float:
        """
        计算弦在中点的位移 y(L/2, t)

        y(x,t) = Σ A_n · sin(nπx/L) · cos(ω_n t + φ_n)

        使用 x = L/2: sin(nπ/2) = [1, 0, -1, 0, 1, ...]
        """
        displacement = 0.0
        for mode in self.vibration_modes:
            x_factor = math.sin(mode.n * math.pi / 2)
            t_factor = math.cos(mode.omega * t + mode.phase)
            displacement += mode.amplitude * x_factor * t_factor
        return displacement

    def energy(self) -> float:
        """弦的总振动能量"""
        e = 0.0
        for mode in self.vibration_modes:
            e += 0.5 * self.mass * mode.omega ** 2 * mode.amplitude ** 2
        return e

    def perturb(self, magnitude: float = 0.1, rng: Optional[random.Random] = None):
        """扰动: 给每个振动模式增加随机扰动"""
        if rng is None:
            rng = random.Random()
        for mode in self.vibration_modes:
            mode.amplitude += rng.uniform(-magnitude, magnitude)
            mode.amplitude = max(0.0, mode.amplitude)
            mode.phase += rng.uniform(-magnitude * 2, magnitude * 2)

    def distance_to(self, other: "StringObject") -> float:
        """到另一个弦的距离"""
        return float(np.linalg.norm(self.position - other.position))

    def to_dict(self) -> Dict:
        return {
            "object_id": self.object_id,
            "position": self.position.tolist(),
            "length": self.length,
            "mass": self.mass,
            "tension": self.tension,
            "energy": self.energy(),
            "n_modes": len(self.vibration_modes),
        }


# ============================================================
# 环境演化
# ============================================================

class EnvironmentEvolution:
    """
    环境演化 — 温度/引力/电磁场随时间变化

    温度影响振动幅度, 引力影响位置, 电磁场影响相位
    """

    def __init__(self,
                 initial_temperature: float = 1.0,
                 initial_gravity: Tuple[float, float, float] = (0.0, -1.0, 0.0),
                 initial_em_field: Tuple[float, float, float] = (0.0, 0.0, 0.0)):
        self.temperature = initial_temperature
        self.gravity = np.array(initial_gravity, dtype=np.float64)
        self.em_field = np.array(initial_em_field, dtype=np.float64)

        self.t = 0.0
        self.history: List[Dict] = []

    def step(self, dt: float = 0.1):
        """演化一步"""
        self.t += dt
        # 温度: 慢正弦波动
        self.temperature = 1.0 + 0.3 * math.sin(self.t * 0.5)
        # 引力: 缓慢方向变化
        gx = 0.1 * math.sin(self.t * 0.2)
        gz = 0.1 * math.cos(self.t * 0.3)
        self.gravity = np.array([gx, -1.0, gz])
        # 电磁场: 随机扰动
        em_amp = 0.05
        self.em_field = self.em_field + np.random.randn(3) * em_amp * dt
        self.em_field = np.clip(self.em_field, -1.0, 1.0)

        self.history.append({
            "t": self.t,
            "temperature": self.temperature,
            "gravity": self.gravity.tolist(),
            "em_field": self.em_field.tolist(),
        })

    def apply_to(self, obj: StringObject, dt: float = 0.1):
        """将环境作用于弦对象"""
        # 温度: 影响振动幅度
        thermal_noise = 0.02 * self.temperature
        obj.perturb(magnitude=thermal_noise * dt)

        # 引力: 影响位置 (F = m·g)
        accel = self.gravity
        obj.velocity += accel * dt
        # 阻尼
        obj.velocity *= 0.98
        obj.position += obj.velocity * dt

        # 电磁场: 影响振动相位
        em_mag = float(np.linalg.norm(self.em_field))
        if em_mag > 1e-3:
            for mode in obj.vibration_modes:
                mode.phase += em_mag * dt * 0.1

    def get_state(self) -> Dict:
        return {
            "t": self.t,
            "temperature": self.temperature,
            "gravity": self.gravity.tolist(),
            "em_field": self.em_field.tolist(),
        }


# ============================================================
# 弦世界
# ============================================================

class StringWorld:
    """
    弦世界 — 包含多个 StringObject 的 3D 世界

    元素:
    - objects: 弦对象字典
    - environment: 环境演化
    - bounds: 世界边界 (中心对称立方体)
    """

    def __init__(self,
                 bounds: float = 10.0,
                 initial_objects: int = 4,
                 seed: Optional[int] = None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.bounds = bounds
        self.environment = EnvironmentEvolution()
        self.objects: Dict[int, StringObject] = {}
        self.time = 0.0
        self._next_id = 0
        self.history: List[Dict] = []

        # 创建初始对象
        for i in range(initial_objects):
            pos = np.random.uniform(-bounds * 0.5, bounds * 0.5, 3)
            obj = StringObject(
                object_id=self._next_id,
                position=tuple(pos),
                length=random.uniform(0.5, 1.5),
                mass=random.uniform(0.5, 2.0),
                tension=random.uniform(0.5, 2.0),
                n_modes=4,
                seed=seed,
            )
            self.objects[self._next_id] = obj
            self._next_id += 1

    def add_object(self, obj: StringObject):
        obj.object_id = self._next_id
        self.objects[self._next_id] = obj
        self._next_id += 1

    def remove_object(self, object_id: int):
        if object_id in self.objects:
            del self.objects[object_id]

    def get_alive_objects(self) -> List[StringObject]:
        return [o for o in self.objects.values() if o.alive]

    def step(self, dt: float = 0.1) -> Dict:
        """世界演化一步"""
        # 1) 环境演化
        self.environment.step(dt)
        # 2) 环境作用于对象
        for obj in self.get_alive_objects():
            self.environment.apply_to(obj, dt)
        # 3) 边界处理
        for obj in self.get_alive_objects():
            for i in range(3):
                if obj.position[i] > self.bounds:
                    obj.position[i] = self.bounds
                    obj.velocity[i] *= -0.5
                elif obj.position[i] < -self.bounds:
                    obj.position[i] = -self.bounds
                    obj.velocity[i] *= -0.5
        # 4) 时间步进
        self.time += dt
        # 5) 状态
        state = self.get_state()
        self.history.append(state)
        return state

    def get_state(self) -> Dict:
        return {
            "time": self.time,
            "n_objects": len(self.get_alive_objects()),
            "objects": [o.to_dict() for o in self.get_alive_objects()],
            "environment": self.environment.get_state(),
        }


# ============================================================
# 物体交互
# ============================================================

class ObjectInteraction:
    """
    物体交互 — 碰撞检测 / 聚变 / 裂变

    碰撞: 当距离 < R1 + R2 时触发
    聚变: 两个弦合并, 振动模式叠加
    裂变: 一个弦分裂为两个
    """

    def __init__(self, world: StringWorld):
        self.world = world
        self.interaction_history: List[Dict] = []
        self.collision_count = 0
        self.fusion_count = 0
        self.fission_count = 0

    def detect_collisions(self) -> List[Tuple[StringObject, StringObject]]:
        """检测所有碰撞对"""
        objs = self.world.get_alive_objects()
        collisions = []
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                dist = objs[i].distance_to(objs[j])
                if dist < objs[i].radius + objs[j].radius:
                    collisions.append((objs[i], objs[j]))
        return collisions

    def handle_collisions(self, restitution: float = 0.5):
        """处理所有碰撞: 弹性反弹"""
        for a, b in self.detect_collisions():
            self.collision_count += 1
            # 计算法向量
            delta = a.position - b.position
            dist = float(np.linalg.norm(delta))
            if dist < 1e-9:
                continue
            n = delta / dist
            # 相对速度
            rel_v = a.velocity - b.velocity
            vn = float(np.dot(rel_v, n))
            if vn > 0:
                continue  # 已经分离
            # 弹性碰撞
            m1, m2 = a.mass, b.mass
            j = -(1 + restitution) * vn / (1 / m1 + 1 / m2)
            impulse = j * n
            a.velocity += impulse / m1
            b.velocity -= impulse / m2
            # 推开一点
            overlap = (a.radius + b.radius) - dist
            a.position += n * (overlap / 2)
            b.position -= n * (overlap / 2)
            self.interaction_history.append({
                "type": "collision",
                "a": a.object_id, "b": b.object_id,
                "distance": dist,
            })

    def fuse(self, a: StringObject, b: StringObject) -> StringObject:
        """
        聚变: a + b → c (新对象)

        合并规则:
        - 质量相加
        - 张力取平均
        - 长度取平均
        - 振动模式叠加
        """
        if not a.alive or not b.alive:
            return a
        self.fusion_count += 1
        # 创建合并对象
        new_mass = a.mass + b.mass
        new_tension = (a.tension + b.tension) / 2
        new_length = (a.length + b.length) / 2
        new_pos = (a.position + b.position) / 2
        new_vel = (a.velocity * a.mass + b.velocity * b.mass) / new_mass

        new_obj = StringObject(
            object_id=-1,  # 临时 ID
            position=tuple(new_pos),
            length=new_length,
            mass=new_mass,
            tension=new_tension,
            n_modes=max(len(a.vibration_modes), len(b.vibration_modes)),
        )
        # 合并振动模式
        for i in range(len(new_obj.vibration_modes)):
            amp_a = a.vibration_modes[i].amplitude if i < len(a.vibration_modes) else 0
            amp_b = b.vibration_modes[i].amplitude if i < len(b.vibration_modes) else 0
            phase_a = a.vibration_modes[i].phase if i < len(a.vibration_modes) else 0
            phase_b = b.vibration_modes[i].phase if i < len(b.vibration_modes) else 0
            omega_a = a.vibration_modes[i].omega if i < len(a.vibration_modes) else 1.0
            omega_b = b.vibration_modes[i].omega if i < len(b.vibration_modes) else 1.0
            new_obj.vibration_modes[i].amplitude = math.sqrt(amp_a ** 2 + amp_b ** 2)
            new_obj.vibration_modes[i].phase = (phase_a + phase_b) / 2
            new_obj.vibration_modes[i].omega = (omega_a * amp_a + omega_b * amp_b) / (amp_a + amp_b + 1e-9)

        new_obj.velocity = new_vel

        # 注册到世界
        a.alive = False
        b.alive = False
        self.world.add_object(new_obj)
        self.interaction_history.append({
            "type": "fusion",
            "a": a.object_id, "b": b.object_id,
            "new_id": new_obj.object_id,
            "new_mass": new_mass,
        })
        return new_obj

    def fission(self, obj: StringObject) -> Tuple[StringObject, StringObject]:
        """
        裂变: a → b + c (两个子对象)

        拆分规则:
        - 质量均分 (基于振动模式能量)
        - 振动模式均分
        - 位置略偏移
        """
        if not obj.alive:
            return obj, obj
        self.fission_count += 1
        # 计算子对象参数
        half_mass = obj.mass / 2
        half_length = obj.length * 0.7
        offset = np.array([0.5, 0, 0])

        child1 = StringObject(
            object_id=-1,
            position=tuple(obj.position - offset),
            length=half_length,
            mass=half_mass,
            tension=obj.tension,
            n_modes=len(obj.vibration_modes),
        )
        child2 = StringObject(
            object_id=-1,
            position=tuple(obj.position + offset),
            length=half_length,
            mass=half_mass,
            tension=obj.tension,
            n_modes=len(obj.vibration_modes),
        )
        # 拆分振动模式 (奇偶分给两个子对象)
        for i, mode in enumerate(obj.vibration_modes):
            if i % 2 == 0:
                child1.vibration_modes[i].amplitude = mode.amplitude
                child1.vibration_modes[i].phase = mode.phase
                child1.vibration_modes[i].omega = mode.omega
            else:
                child2.vibration_modes[i].amplitude = mode.amplitude
                child2.vibration_modes[i].phase = mode.phase
                child2.vibration_modes[i].omega = mode.omega
        # 反向速度
        child1.velocity = obj.velocity + np.array([0.1, 0, 0])
        child2.velocity = obj.velocity - np.array([0.1, 0, 0])

        obj.alive = False
        self.world.add_object(child1)
        self.world.add_object(child2)
        self.interaction_history.append({
            "type": "fission",
            "parent": obj.object_id,
            "child1": child1.object_id, "child2": child2.object_id,
        })
        return child1, child2

    def get_stats(self) -> Dict:
        return {
            "n_collisions": self.collision_count,
            "n_fusions": self.fusion_count,
            "n_fissions": self.fission_count,
            "n_interactions": len(self.interaction_history),
        }


# ============================================================
# 观测者效应
# ============================================================

class ObserverEffect:
    """
    观测者效应 — 智能体测量时扰动波函数

    物理原理:
    - 量子测量会"塌缩"波函数到本征态
    - 这里简化为: 测量后振幅归一化 + 相位锁定
    - 测量强度越大, 扰动越大

    接口:
    - measure(obj, precision): 返回测量结果, 同时扰动对象
    - get_measurement_log(): 历史测量记录
    """

    def __init__(self):
        self.measurement_log: List[Dict] = []
        self.total_perturbations: float = 0.0

    def measure(self, obj: StringObject, precision: float = 0.5) -> Dict:
        """
        测量弦对象

        Args:
            obj: 被测量的弦对象
            precision: 测量精度 (0~1), 越高越精确但扰动越大

        Returns:
            测量结果字典
        """
        # 测量值
        result = {
            "object_id": obj.object_id,
            "position": obj.position.tolist(),
            "energy": obj.energy(),
            "vibration": obj.vibrate(self._world_time(obj)),
            "modes": [
                {
                    "n": m.n,
                    "amplitude": m.amplitude,
                    "phase": m.phase,
                    "omega": m.omega,
                }
                for m in obj.vibration_modes
            ],
            "precision": precision,
        }

        # 观测者扰动: 高精度 → 大扰动
        perturbation = 0.05 * precision
        obj.perturb(magnitude=perturbation)
        self.total_perturbations += perturbation

        # 相位锁定: 高精度测量 → 相位趋于一致
        if precision > 0.7:
            target_phase = result["modes"][0]["phase"] if result["modes"] else 0
            for mode in obj.vibration_modes:
                mode.phase = mode.phase * (1 - precision * 0.1) + target_phase * (precision * 0.1)

        self.measurement_log.append(result)
        return result

    def _world_time(self, obj: StringObject) -> float:
        """获取对象所在世界的时间 (若未注册则用 0)"""
        # 简化: 使用对象创建时间戳 + 测量间隔
        return obj.creation_time + len(self.measurement_log) * 0.1

    def measure_world(self, world: StringWorld, precision: float = 0.5) -> List[Dict]:
        """测量整个世界所有对象"""
        results = []
        for obj in world.get_alive_objects():
            results.append(self.measure(obj, precision))
        return results

    def get_summary(self) -> Dict:
        if not self.measurement_log:
            return {"n_measurements": 0}
        avg_precision = float(np.mean([m["precision"] for m in self.measurement_log]))
        return {
            "n_measurements": len(self.measurement_log),
            "avg_precision": avg_precision,
            "total_perturbation": self.total_perturbations,
        }
