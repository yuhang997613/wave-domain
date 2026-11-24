//! 多维多像泛域波场 (轻量镜像, 供 main 自检) — 六域复场立方体 + 反馈链耦合

pub const DOMAINS: [&str; 6] = ["E", "T", "M", "P", "Th", "Q"];
/// qis_pcu_v3 反馈链: P→E, E→M, M→Q, Q→Th, Th→M (域索引 0..5)
pub const FEEDBACK: [(usize, usize); 5] = [(3, 0), (0, 1), (1, 5), (5, 4), (4, 1)];

pub type Cube = Vec<Vec<Vec<f64>>>; // [domain][y][x] — 实部幅度立方体 (演示用)

pub fn seeded(ny: usize, nx: usize) -> Cube {
    let mut c: Cube = Vec::new();
    for k in 0..6 {
        let (cy, cx) = match k {
            0 => (0.30, 0.30), 1 => (0.70, 0.30), 2 => (0.30, 0.70),
            3 => (0.70, 0.70), 4 => (0.50, 0.50), _ => (0.15, 0.85),
        };
        let mut dom = Vec::new();
        for y in 0..ny {
            let mut row = Vec::new();
            for x in 0..nx {
                let yy = y as f64 / ny as f64;
                let xx = x as f64 / nx as f64;
                let g = (-((yy - cy).powi(2) + (xx - cx).powi(2)) / (2.0 * 0.06f64.powi(2))).exp();
                let phase = (2.0 * std::f64::consts::PI * (3.0 * xx + 1.7 * yy) + 0.31 * k as f64).cos();
                row.push(g * (0.5 + 0.5 * phase));
            }
            dom.push(row);
        }
        c.push(dom);
    }
    c
}

/// 反馈链耦合一步 (扩散 + 单向注入), 返回域间相干度
pub fn couple_evolve(mut cube: &mut Cube, steps: usize, rate: f64) -> f64 {
    let (ny, nx) = (cube[0].len(), cube[0][0].len());
    for _ in 0..steps {
        let src = cube.clone();
        for (a, b) in FEEDBACK {
            for y in 0..ny {
                for x in 0..nx {
                    let d = src[a][y][x] - src[b][y][x];
                    cube[b][y][x] += rate * d;
                    cube[a][y][x] -= rate * d;
                }
            }
        }
    }
    // 域间相干: 平均两域向量点积 (归一化)
    let mut tot = 0.0;
    let mut cnt = 0.0;
    for i in 0..6 {
        for j in (i + 1)..6 {
            let mut dot = 0.0;
            let mut n1 = 0.0;
            let mut n2 = 0.0;
            for y in 0..ny {
                for x in 0..nx {
                    dot += cube[i][y][x] * cube[j][y][x];
                    n1 += cube[i][y][x] * cube[i][y][x];
                    n2 += cube[j][y][x] * cube[j][y][x];
                }
            }
            tot += dot / (n1.sqrt() * n2.sqrt() + 1e-12);
            cnt += 1.0;
        }
    }
    tot / cnt
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn field_evolves() {
        let mut c = seeded(24, 24);
        let coh = couple_evolve(&mut c, 4, 0.03);
        assert!(coh.abs() < 1.0);
        let e: f64 = c.iter().flatten().flatten().map(|v| v * v).sum();
        assert!(e > 0.0);
    }
}
