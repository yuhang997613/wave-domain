//! 连续动态 kernel-OS (轻量镜像) — 流式作业 + 连续调度 + PI 调控 gain
//! 完整实现见 python/kernel_os.py; 此处复刻其"校准演示"核心:
//! 每轮: reset → evolve (绕 X 转 π·gain) → sample (p1 = sin²(π·gain/2));
//! PI 控制器把流式 p1 均值调优到 target。语义对齐 rtl/cn_qtm_sched.v tune 端口。

pub struct KernelOS {
    pub gain: f64,
    pub served: u32,
    pub missed: u32,
    pub stream_mean: f64,
    pub stream_n: u32,
    pub kp: f64,
    pub ki: f64,
    pub int_err: f64,
}

impl KernelOS {
    pub fn new() -> Self {
        KernelOS {
            gain: 1.0,
            served: 0,
            missed: 0,
            stream_mean: 0.0,
            stream_n: 0,
            kp: 2.0,
            ki: 0.5,
            int_err: 0.0,
        }
    }

    /// 一轮流式作业: 单 Q 槽位 evolve(绕 X 转 π·gain) + sample; 返回本轮 p1
    pub fn epoch(&mut self, target: f64) -> f64 {
        // exp(−i(θ/2)X)|0⟩ = cos(θ/2)|0⟩ − i·sin(θ/2)|1⟩,  θ = π·gain
        let (_c, s) = ((std::f64::consts::PI * self.gain / 2.0).cos(),
                       (std::f64::consts::PI * self.gain / 2.0).sin());
        let p1 = s * s;
        self.served += 1;
        // 流式理解域: Welford 增量均值
        self.stream_n += 1;
        self.stream_mean += (p1 - self.stream_mean) / self.stream_n as f64;
        // PI 调控 (动态直接调控调优): err = target − p1
        let err = target - p1;
        self.int_err += err;
        self.gain = (self.gain + self.kp * err * 0.5 + self.ki * self.int_err * 0.05).clamp(0.05, 4.0);
        p1
    }

    /// 多轮校准: 返回 (最终 gain, 流均值, 末轮 p1, 收敛?)
    pub fn calibrate(&mut self, target: f64, epochs: usize) -> (f64, f64, f64, bool) {
        let mut last = 0.0;
        for _ in 0..epochs {
            last = self.epoch(target);
        }
        let converged = (target - self.stream_mean).abs() <= 0.03
            && self.gain > 0.05
            && self.gain < 4.0
            && self.missed == 0;
        (self.gain, self.stream_mean, last, converged)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn calibrates_to_target() {
        let mut os = KernelOS::new();
        let (g, m, _p, ok) = os.calibrate(0.85, 16);
        assert!(ok, "gain={g} mean={m}");
    }
}
