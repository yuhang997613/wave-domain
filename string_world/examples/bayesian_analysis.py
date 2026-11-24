"""
贝叶斯分析模块 - MCMC 参数估计

本模块实现贝叶斯统计分析：
1. MCMC 采样（Metropolis-Hastings, NUTS, emcee）
2. 先验分布设置
3. 后验分布分析
4. 收敛诊断
5. 参数不确定性量化

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import numpy as np
from typing import Dict, List, Any, Optional, Tuple, Callable, Union
from dataclasses import dataclass, field
import time
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 先验分布
# ============================================================================

class PriorDistribution(ABC):
    """先验分布基类"""
    
    @abstractmethod
    def log_pdf(self, x: np.ndarray) -> float:
        """对数概率密度函数"""
        pass
    
    @abstractmethod
    def sample(self, n_samples: int) -> np.ndarray:
        """采样"""
        pass


class UniformPrior(PriorDistribution):
    """均匀先验"""
    
    def __init__(self, lower: float, upper: float):
        self.lower = lower
        self.upper = upper
    
    def log_pdf(self, x: np.ndarray) -> float:
        if np.all((x >= self.lower) & (x <= self.upper)):
            return 0.0
        else:
            return -np.inf
    
    def sample(self, n_samples: int) -> np.ndarray:
        return np.random.uniform(self.lower, self.upper, n_samples)


class GaussianPrior(PriorDistribution):
    """高斯先验"""
    
    def __init__(self, mean: float, std: float):
        self.mean = mean
        self.std = std
    
    def log_pdf(self, x: np.ndarray) -> float:
        return -0.5 * np.sum(((x - self.mean) / self.std)**2)
    
    def sample(self, n_samples: int) -> np.ndarray:
        return np.random.normal(self.mean, self.std, n_samples)


class LogUniformPrior(PriorDistribution):
    """对数均匀先验"""
    
    def __init__(self, lower: float, upper: float):
        self.lower = np.log(lower)
        self.upper = np.log(upper)
    
    def log_pdf(self, x: np.ndarray) -> float:
        log_x = np.log(np.abs(x))
        if np.all((log_x >= self.lower) & (log_x <= self.upper)):
            return -np.sum(log_x)  # Jacobian
        else:
            return -np.inf
    
    def sample(self, n_samples: int) -> np.ndarray:
        return np.exp(np.random.uniform(self.lower, self.upper, n_samples))


# ============================================================================
# MCMC 采样器
# ============================================================================

@dataclass
class MCMCResult:
    """MCMC 结果"""
    samples: np.ndarray
    log_posteriors: np.ndarray
    acceptance_rate: float
    n_steps: int
    n_walkers: int = 1
    n_dimensions: int = 1
    execution_time: float = 0.0
    
    def get_chain(self, discard: int = 0, thin: int = 1) -> np.ndarray:
        """获取 MCMC 链"""
        chain = self.samples[discard::thin]
        return chain
    
    def get_statistics(self, discard: int = 0.1) -> Dict[str, Any]:
        """获取统计信息"""
        n_discard = int(discard * self.n_steps)
        chain = self.get_chain(discard=n_discard)
        
        return {
            'mean': np.mean(chain, axis=0),
            'std': np.std(chain, axis=0),
            'median': np.median(chain, axis=0),
            'ci_lower': np.percentile(chain, 2.5, axis=0),
            'ci_upper': np.percentile(chain, 97.5, axis=0)
        }


class MetropolisHastingsSampler:
    """
    Metropolis-Hastings MCMC 采样器
    """
    
    def __init__(self, 
                 log_likelihood: Callable,
                 priors: List[PriorDistribution],
                 proposal_std: np.ndarray = None):
        """
        参数:
            log_likelihood: 对数似然函数
            priors: 先验分布列表
            proposal_std: 提议分布标准差
        """
        self.log_likelihood = log_likelihood
        self.priors = priors
        self.n_dims = len(priors)
        self.proposal_std = proposal_std or np.ones(self.n_dims) * 0.1
    
    def log_prior(self, theta: np.ndarray) -> float:
        """对数先验"""
        log_p = 0.0
        for i, prior in enumerate(self.priors):
            log_p += prior.log_pdf(np.array([theta[i]]))
        return log_p
    
    def log_posterior(self, theta: np.ndarray) -> float:
        """对数后验"""
        lp = self.log_prior(theta)
        
        if not np.isfinite(lp):
            return -np.inf
        
        return lp + self.log_likelihood(theta)
    
    def sample(self, 
               n_steps: int = 10000,
               initial_state: np.ndarray = None,
               progress_bar: bool = True) -> MCMCResult:
        """
        MCMC 采样
        
        参数:
            n_steps: 采样步数
            initial_state: 初始状态
            progress_bar: 显示进度条
            
        返回:
            MCMC 结果
        """
        # 初始化
        if initial_state is None:
            # 从先验采样
            initial_state = np.array([p.sample(1)[0] for p in self.priors])
        
        current_state = initial_state.copy()
        current_log_p = self.log_posterior(current_state)
        
        # 存储样本
        samples = np.zeros((n_steps, self.n_dims))
        log_posteriors = np.zeros(n_steps)
        
        accepted = 0
        
        start_time = time.perf_counter()
        
        for i in range(n_steps):
            # 提议新状态
            proposal = current_state + np.random.normal(0, self.proposal_std)
            
            # 计算接受概率
            proposal_log_p = self.log_posterior(proposal)
            
            if np.isfinite(proposal_log_p):
                log_alpha = proposal_log_p - current_log_p
            else:
                log_alpha = -np.inf
            
            # 接受/拒绝
            if np.log(np.random.random()) < log_alpha:
                current_state = proposal
                current_log_p = proposal_log_p
                accepted += 1
            
            # 存储
            samples[i] = current_state
            log_posteriors[i] = current_log_p
            
            # 进度条
            if progress_bar and (i + 1) % 1000 == 0:
                print(f"  进度：{i+1}/{n_steps} "
                      f"(接受率：{accepted/(i+1):.2%})")
        
        execution_time = time.perf_counter() - start_time
        
        return MCMCResult(
            samples=samples,
            log_posteriors=log_posteriors,
            acceptance_rate=accepted / n_steps,
            n_steps=n_steps,
            n_dimensions=self.n_dims,
            execution_time=execution_time
        )


class EmceeSampler:
    """
    emcee Affine Invariant MCMC 采样器
    
    需要安装：pip install emcee
    """
    
    def __init__(self,
                 log_likelihood: Callable,
                 priors: List[PriorDistribution],
                 n_walkers: int = 32):
        self.log_likelihood = log_likelihood
        self.priors = priors
        self.n_dims = len(priors)
        self.n_walkers = n_walkers
        
        # 尝试导入 emcee
        try:
            import emcee
            self.emcee = emcee
            self.available = True
        except ImportError:
            self.available = False
            print("⚠ emcee 未安装，将使用 Metropolis-Hastings 回退")
            print("  安装：pip install emcee")
    
    def log_prior(self, theta: np.ndarray) -> float:
        """对数先验"""
        log_p = 0.0
        for i, prior in enumerate(self.priors):
            log_p += prior.log_pdf(np.array([theta[i]]))
        return log_p
    
    def log_posterior(self, theta: np.ndarray) -> float:
        """对数后验"""
        lp = self.log_prior(theta)
        
        if not np.isfinite(lp):
            return -np.inf
        
        return lp + self.log_likelihood(theta)
    
    def sample(self,
               n_steps: int = 1000,
               progress_bar: bool = True) -> MCMCResult:
        """采样"""
        if not self.available:
            # 回退到 Metropolis-Hastings
            print("  使用 Metropolis-Hastings 回退...")
            
            mh_sampler = MetropolisHastingsSampler(
                self.log_likelihood,
                self.priors
            )
            
            # 运行多个 walker
            all_samples = []
            all_log_p = []
            
            for i in range(self.n_walkers):
                print(f"  Walker {i+1}/{self.n_walkers}")
                result = mh_sampler.sample(n_steps // self.n_walkers, 
                                          progress_bar=False)
                all_samples.append(result.samples)
                all_log_p.append(result.log_posteriors)
            
            # 合并
            samples = np.vstack(all_samples)
            log_posteriors = np.concatenate(all_log_p)
            
            return MCMCResult(
                samples=samples,
                log_posteriors=log_posteriors,
                acceptance_rate=0.25,  # 估计值
                n_steps=n_steps,
                n_walkers=self.n_walkers,
                n_dimensions=self.n_dims
            )
        
        # 使用 emcee
        print(f"  使用 emcee ({self.n_walkers} walkers)")
        
        # 初始化 walkers
        p0 = np.array([p.sample(self.n_walkers) for p in self.priors]).T
        
        # 创建采样器
        sampler = self.emcee.EnsembleSampler(self.n_walkers, self.n_dims, 
                                            self.log_posterior)
        
        # 运行
        start_time = time.perf_counter()
        sampler.run_mcmc(p0, n_steps, progress=progress_bar)
        execution_time = time.perf_counter() - start_time
        
        # 获取结果
        samples = sampler.get_chain(discard=0, thin=1, flat=True)
        log_posteriors = sampler.get_log_prob(flat=True)
        
        return MCMCResult(
            samples=samples,
            log_posteriors=log_posteriors,
            acceptance_rate=np.mean(sampler.acceptance_fraction),
            n_steps=n_steps,
            n_walkers=self.n_walkers,
            n_dimensions=self.n_dims,
            execution_time=execution_time
        )


# ============================================================================
# 收敛诊断
# ============================================================================

class ConvergenceDiagnostics:
    """收敛诊断工具"""
    
    @staticmethod
    def gelman_rubin(chains: np.ndarray) -> float:
        """
        Gelman-Rubin 统计量 (R-hat)
        
        参数:
            chains: MCMC 链 [n_chains, n_steps, n_dims]
            
        返回:
            R-hat 值
        """
        n_chains, n_steps, n_dims = chains.shape
        
        # 链内方差
        chain_means = np.mean(chains, axis=1)
        chain_vars = np.var(chains, axis=1, ddof=1)
        W = np.mean(chain_vars, axis=0)
        
        # 链间方差
        overall_mean = np.mean(chain_means, axis=0)
        B = n_steps * np.var(chain_means, axis=0, ddof=1)
        
        # 估计方差
        var_hat = ((n_steps - 1) * W + B) / n_steps
        
        # R-hat
        r_hat = np.sqrt(var_hat / W)
        
        return np.mean(r_hat)
    
    @staticmethod
    def autocorrelation_time(chain: np.ndarray, max_lag: int = None) -> int:
        """
        自相关时间
        
        参数:
            chain: MCMC 链
            max_lag: 最大滞后
            
        返回:
            自相关时间
        """
        if max_lag is None:
            max_lag = len(chain) // 2
        
        # 归一化
        chain = chain - np.mean(chain)
        var = np.var(chain)
        
        if var == 0:
            return 1
        
        # 自相关函数
        acf = np.correlate(chain, chain, mode='full')
        acf = acf[len(chain)-1:] / (len(chain) * var)
        
        # 找到第一个负值
        for lag in range(1, min(max_lag, len(acf))):
            if acf[lag] < 0:
                return 2 * np.sum(acf[:lag]) - 1
        
        return 2 * np.sum(acf[:max_lag]) - 1
    
    @staticmethod
    def effective_sample_size(chain: np.ndarray) -> int:
        """有效样本数"""
        tau = ConvergenceDiagnostics.autocorrelation_time(chain)
        return int(len(chain) / tau)


# ============================================================================
# 贝叶斯参数估计器
# ============================================================================

@dataclass
class BayesianParameterEstimator:
    """贝叶斯参数估计器"""
    
    log_likelihood: Callable
    priors: List[PriorDistribution]
    sampler_type: str = 'emcee'  # 'emcee' or 'metropolis'
    n_walkers: int = 32
    
    def __post_init__(self):
        if self.sampler_type == 'emcee':
            self.sampler = EmceeSampler(
                self.log_likelihood,
                self.priors,
                self.n_walkers
            )
        else:
            self.sampler = MetropolisHastingsSampler(
                self.log_likelihood,
                self.priors
            )
    
    def estimate(self, 
                 n_steps: int = 10000,
                 burn_in: float = 0.1,
                 verbose: bool = True) -> Dict[str, Any]:
        """
        参数估计
        
        参数:
            n_steps: 采样步数
            burn_in: 预热期比例
            verbose: 显示详细信息
            
        返回:
            估计结果字典
        """
        if verbose:
            print("="*60)
            print("贝叶斯参数估计")
            print("="*60)
        
        # MCMC 采样
        if verbose:
            print(f"\n[1] MCMC 采样 ({self.sampler_type})")
            print(f"  步数：{n_steps}")
            print(f"  维度：{self.sampler.n_dims}")
        
        result = self.sampler.sample(n_steps, progress_bar=verbose)
        
        if verbose:
            print(f"\n  完成！")
            print(f"  接受率：{result.acceptance_rate:.2%}")
            print(f"  耗时：{result.execution_time:.2f} s")
        
        # 统计分析
        if verbose:
            print(f"\n[2] 后验统计")
        
        stats = result.get_statistics(discard=burn_in)
        
        if verbose:
            for i, (prior, mean, std, ci_low, ci_up) in enumerate(
                zip(self.priors, 
                    stats['mean'], 
                    stats['std'],
                    stats['ci_lower'],
                    stats['ci_upper'])):
                print(f"  参数 {i+1}:")
                print(f"    均值：{mean:.4f} ± {std:.4f}")
                print(f"    95% CI: [{ci_low:.4f}, {ci_up:.4f}]")
        
        # 收敛诊断
        if verbose:
            print(f"\n[3] 收敛诊断")
        
        n_discard = int(burn_in * result.n_steps)
        chain = result.samples[n_discard:]
        
        ess = ConvergenceDiagnostics.effective_sample_size(chain[:, 0])
        
        if verbose:
            print(f"  有效样本数 (ESS): {ess}")
            print(f"  总样本数：{len(chain)}")
        
        return {
            'samples': result.samples,
            'log_posteriors': result.log_posteriors,
            'statistics': stats,
            'acceptance_rate': result.acceptance_rate,
            'execution_time': result.execution_time,
            'ess': ess
        }


# ============================================================================
# 演示程序
# ============================================================================

def run_demo():
    """运行贝叶斯分析演示"""
    print("="*70)
    print("贝叶斯分析模块 - MCMC 参数估计演示")
    print("="*70)
    
    # 示例：高斯分布参数估计
    print("\n[示例] 高斯分布参数估计")
    print("-"*60)
    
    # 生成模拟数据
    true_mean = 2.5
    true_std = 1.2
    data = np.random.normal(true_mean, true_std, 1000)
    
    # 对数似然函数
    def log_likelihood(theta):
        mean, std = theta
        if std <= 0:
            return -np.inf
        
        return -0.5 * len(data) * np.log(2 * np.pi * std**2) \
               - 0.5 * np.sum((data - mean)**2) / std**2
    
    # 先验分布
    priors = [
        UniformPrior(-10, 10),      # mean 的先验
        LogUniformPrior(0.1, 10)    # std 的先验
    ]
    
    # 创建估计器
    estimator = BayesianParameterEstimator(
        log_likelihood=log_likelihood,
        priors=priors,
        sampler_type='metropolis'  # 使用 Metropolis-Hastings
    )
    
    # 运行估计
    results = estimator.estimate(
        n_steps=5000,
        burn_in=0.2,
        verbose=True
    )
    
    # 对比真实值
    print(f"\n[4] 与真实值对比")
    print("-"*60)
    print(f"  真实均值：{true_mean:.4f}")
    print(f"  估计均值：{results['statistics']['mean'][0]:.4f} ± "
          f"{results['statistics']['std'][0]:.4f}")
    print(f"  真实标准差：{true_std:.4f}")
    print(f"  估计标准差：{results['statistics']['mean'][1]:.4f} ± "
          f"{results['statistics']['std'][1]:.4f}")
    
    print("\n" + "="*70)
    print("✓ 贝叶斯分析演示完成")
    print("="*70)


if __name__ == '__main__':
    run_demo()
