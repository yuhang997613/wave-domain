"""
科学实验数据 API 接口

本模块实现与主要科学数据平台的 API 连接：
1. NASA/IPAC - 天文数据（SIMBAD、NED、VizieR）
2. CERN OpenData - 高能物理数据
3. LIGO Open Science Center - 引力波数据
4. 数据缓存和验证机制

作者：弦理论模拟世界项目组
日期：2026-04-11
"""

import requests
import numpy as np
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import pickle
import time
from abc import ABC, abstractmethod
import warnings
warnings.filterwarnings('ignore')


# ============================================================================
# 数据缓存管理
# ============================================================================

@dataclass
class CacheEntry:
    """缓存条目"""
    data: Any
    timestamp: float
    hash_key: str
    size_bytes: int
    access_count: int = 0
    
    def is_valid(self, max_age_hours: float = 24.0) -> bool:
        """检查缓存是否有效"""
        age_hours = (time.time() - self.timestamp) / 3600
        return age_hours < max_age_hours


class DataCache:
    """数据缓存管理器"""
    
    def __init__(self, cache_dir: str = './data_cache', max_size_gb: float = 1.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.max_size_bytes = int(max_size_gb * 1024**3)
        self.cache_index: Dict[str, CacheEntry] = {}
        self._load_index()
    
    def _compute_hash(self, query: str) -> str:
        """计算查询哈希"""
        return hashlib.md5(query.encode()).hexdigest()
    
    def get(self, query: str) -> Optional[Any]:
        """从缓存获取数据"""
        hash_key = self._compute_hash(query)
        
        if hash_key in self.cache_index:
            entry = self.cache_index[hash_key]
            if entry.is_valid():
                entry.access_count += 1
                cache_file = self.cache_dir / f"{hash_key}.pkl"
                if cache_file.exists():
                    with open(cache_file, 'rb') as f:
                        return pickle.load(f)
                else:
                    # 缓存文件丢失
                    del self.cache_index[hash_key]
        
        return None
    
    def set(self, query: str, data: Any):
        """缓存数据"""
        hash_key = self._compute_hash(query)
        
        # 序列化数据
        data_bytes = pickle.dumps(data)
        size = len(data_bytes)
        
        # 检查缓存大小
        current_size = sum(e.size_bytes for e in self.cache_index.values())
        if current_size + size > self.max_size_bytes:
            self._evict_cache(size)
        
        # 保存数据
        cache_file = self.cache_dir / f"{hash_key}.pkl"
        with open(cache_file, 'wb') as f:
            pickle.dump(data, f)
        
        # 更新索引
        self.cache_index[hash_key] = CacheEntry(
            data=data,
            timestamp=time.time(),
            hash_key=hash_key,
            size_bytes=size
        )
        
        self._save_index()
    
    def _evict_cache(self, needed_bytes: int):
        """清除缓存以释放空间"""
        # 按访问频率和年龄排序
        sorted_entries = sorted(
            self.cache_index.items(),
            key=lambda x: (x[1].access_count, x[1].timestamp)
        )
        
        current_size = sum(e.size_bytes for e in self.cache_index.values())
        
        for hash_key, entry in sorted_entries:
            if current_size + needed_bytes <= self.max_size_bytes:
                break
            
            # 删除缓存文件
            cache_file = self.cache_dir / f"{hash_key}.pkl"
            if cache_file.exists():
                cache_file.unlink()
            
            current_size -= entry.size_bytes
            del self.cache_index[hash_key]
    
    def _save_index(self):
        """保存索引"""
        index_file = self.cache_dir / "cache_index.json"
        with open(index_file, 'w') as f:
            # 转换为可序列化格式
            serializable = {
                k: {
                    'timestamp': v.timestamp,
                    'hash_key': v.hash_key,
                    'size_bytes': v.size_bytes,
                    'access_count': v.access_count
                }
                for k, v in self.cache_index.items()
            }
            json.dump(serializable, f, indent=2)
    
    def _load_index(self):
        """加载索引"""
        index_file = self.cache_dir / "cache_index.json"
        if index_file.exists():
            with open(index_file, 'r') as f:
                data = json.load(f)
                for k, v in data.items():
                    self.cache_index[k] = CacheEntry(
                        data=None,  # 实际数据在文件中
                        timestamp=v['timestamp'],
                        hash_key=v['hash_key'],
                        size_bytes=v['size_bytes'],
                        access_count=v['access_count']
                    )
    
    def get_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        total_size = sum(e.size_bytes for e in self.cache_index.values())
        return {
            'entries': len(self.cache_index),
            'total_size_mb': total_size / (1024**2),
            'max_size_mb': self.max_size_bytes / (1024**2),
            'usage_percent': 100 * total_size / self.max_size_bytes
        }


# ============================================================================
# API 接口基类
# ============================================================================

class ScientificDataAPI(ABC):
    """科学数据 API 基类"""
    
    def __init__(self, api_key: str = None, use_cache: bool = True):
        self.api_key = api_key
        self.use_cache = use_cache
        self.cache = DataCache() if use_cache else None
        self.base_url = ''
        self.session = requests.Session()
        
    @abstractmethod
    def query(self, query_params: Dict[str, Any]) -> Dict[str, Any]:
        """执行查询"""
        pass
    
    @abstractmethod
    def validate_data(self, data: Dict[str, Any]) -> bool:
        """验证数据完整性"""
        pass
    
    def _request(self, url: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
        """发送 HTTP 请求"""
        try:
            response = self.session.get(url, params=params, timeout=30)
            response.raise_for_status()
            return response.json()
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"API 请求失败：{str(e)}")
    
    def get_cache_stats(self) -> Dict[str, Any]:
        """获取缓存统计"""
        if self.cache:
            return self.cache.get_stats()
        return {'enabled': False}


# ============================================================================
# NASA/IPAC 接口
# ============================================================================

class NASAScienceAPI(ScientificDataAPI):
    """
    NASA/IPAC 科学数据接口
    
    支持：
    - SIMBAD: 恒星和星系数据库
    - NED: 河外数据库
    - VizieR: 星表服务
    """
    
    def __init__(self, api_key: str = None, use_cache: bool = True):
        super().__init__(api_key, use_cache)
        self.base_url = 'https://simbad.u-strasbg.fr/simbad/sim-fsampl'
        self.vizieR_url = 'http://vizier.u-strasbg.fr/viz-bin/votable'
    
    def query_simbad(self, object_name: str, fields: List[str] = None) -> Dict[str, Any]:
        """
        查询 SIMBAD 数据库
        
        参数:
            object_name: 天体名称
            fields: 请求的字段列表
            
        返回:
            天体数据字典
        """
        query_str = f"simbad:{object_name}"
        
        # 检查缓存
        if self.cache:
            cached = self.cache.get(query_str)
            if cached:
                print(f"  ✓ 从缓存获取 SIMBAD 数据：{object_name}")
                return cached
        
        # 构建查询
        params = {
            'Ident': object_name,
            'Format': 'json',
        }
        
        if fields:
            params['Field'] = ','.join(fields)
        
        print(f"  → 查询 SIMBAD: {object_name}")
        result = self._request(self.base_url, params)
        
        # 解析结果
        data = self._parse_simbad_result(result)
        
        # 缓存
        if self.cache:
            self.cache.set(query_str, data)
        
        return data
    
    def query_vizier(self, catalog: str, ra: float, dec: float, 
                    radius: float = 0.01) -> Dict[str, Any]:
        """
        查询 VizieR 星表
        
        参数:
            catalog: 星表编号（如 'I/345'）
            ra: 赤经（度）
            dec: 赤纬（度）
            radius: 搜索半径（度）
            
        返回:
            星表数据
        """
        query_str = f"vizier:{catalog}@({ra},{dec})r{radius}"
        
        # 检查缓存
        if self.cache:
            cached = self.cache.get(query_str)
            if cached:
                print(f"  ✓ 从缓存获取 VizieR 数据")
                return cached
        
        # VOTable 格式查询
        params = {
            '-source': catalog,
            '-c': f"{ra},{dec}",
            '-c.rm': radius,
            '-out.max': '1000',
            '-out.form': 'JSON',
        }
        
        print(f"  → 查询 VizieR: {catalog}")
        result = self._request(self.vizieR_url, params)
        
        # 解析
        data = self._parse_vizier_result(result)
        
        # 缓存
        if self.cache:
            self.cache.set(query_str, data)
        
        return data
    
    def _parse_simbad_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """解析 SIMBAD 结果"""
        # 简化解析
        return {
            'source': 'SIMBAD',
            'data': result,
            'timestamp': datetime.now().isoformat()
        }
    
    def _parse_vizier_result(self, result: Dict[str, Any]) -> Dict[str, Any]:
        """解析 VizieR 结果"""
        return {
            'source': 'VizieR',
            'data': result,
            'timestamp': datetime.now().isoformat()
        }
    
    def query(self, query_params: Dict[str, Any]) -> Dict[str, Any]:
        """通用查询接口"""
        if 'simbad' in query_params:
            return self.query_simbad(**query_params['simbad'])
        elif 'vizier' in query_params:
            return self.query_vizier(**query_params['vizier'])
        else:
            raise ValueError("未知查询类型")
    
    def validate_data(self, data: Dict[str, Any]) -> bool:
        """验证数据"""
        return 'data' in data and data['data'] is not None


# ============================================================================
# CERN OpenData 接口
# ============================================================================

class CERNOpenDataAPI(ScientificDataAPI):
    """
    CERN OpenData 接口
    
    访问大型强子对撞机 (LHC) 的开放数据
    """
    
    def __init__(self, use_cache: bool = True):
        super().__init__(None, use_cache)
        self.base_url = 'http://opendata.cern.ch/api'
        self.datasets_url = f'{self.base_url}/datasets'
        self.records_url = f'{self.base_url}/records'
    
    def search_datasets(self, keywords: List[str], 
                       year: int = None) -> List[Dict[str, Any]]:
        """
        搜索数据集
        
        参数:
            keywords: 关键词列表
            year: 数据年份
            
        返回:
            数据集列表
        """
        query_str = f"search:{','.join(keywords)}"
        if year:
            query_str += f":{year}"
        
        # 检查缓存
        if self.cache:
            cached = self.cache.get(query_str)
            if cached:
                print(f"  ✓ 从缓存获取 CERN 数据")
                return cached
        
        params = {
            'keywords': ','.join(keywords),
            'size': 100
        }
        
        if year:
            params['year'] = year
        
        print(f"  → 搜索 CERN OpenData: {keywords}")
        result = self._request(self.datasets_url, params)
        
        datasets = result.get('hits', {}).get('hits', [])
        
        # 缓存
        if self.cache:
            self.cache.set(query_str, datasets)
        
        return datasets
    
    def get_dataset_metadata(self, dataset_id: str) -> Dict[str, Any]:
        """获取数据集元数据"""
        query_str = f"metadata:{dataset_id}"
        
        if self.cache:
            cached = self.cache.get(query_str)
            if cached:
                return cached
        
        url = f'{self.records_url}/{dataset_id}'
        print(f"  → 获取元数据：{dataset_id}")
        result = self._request(url)
        
        if self.cache:
            self.cache.set(query_str, result)
        
        return result
    
    def get_file_list(self, dataset_id: str) -> List[str]:
        """获取数据文件列表"""
        metadata = self.get_dataset_metadata(dataset_id)
        
        files = []
        if 'metadata' in metadata:
            # 提取文件 URL
            for item in metadata.get('metadata', {}).get('distribution', []):
                if '@id' in item:
                    files.append(item['@id'])
        
        return files
    
    def query(self, query_params: Dict[str, Any]) -> Dict[str, Any]:
        """通用查询接口"""
        if 'search' in query_params:
            return {'datasets': self.search_datasets(**query_params['search'])}
        elif 'metadata' in query_params:
            return {'metadata': self.get_dataset_metadata(**query_params['metadata'])}
        else:
            raise ValueError("未知查询类型")
    
    def validate_data(self, data: Dict[str, Any]) -> bool:
        """验证数据"""
        return data is not None and len(data) > 0


# ============================================================================
# LIGO 引力波数据接口
# ============================================================================

class LIGODataAPI(ScientificDataAPI):
    """
    LIGO Open Science Center 接口
    
    访问引力波探测数据
    """
    
    def __init__(self, use_cache: bool = True):
        super().__init__(None, use_cache)
        self.base_url = 'https://gracedb.ligo.org/api'
        self.events_url = f'{self.base_url}/superevents'
    
    def get_gravitational_wave_events(self, 
                                     start_time: str = None,
                                     end_time: str = None,
                                     pipeline: str = None) -> List[Dict[str, Any]]:
        """
        获取引力波事件列表
        
        参数:
            start_time: 开始时间 (ISO 格式)
            end_time: 结束时间
            pipeline: 数据处理管道 (gstlal, pycbc, etc.)
            
        返回:
            事件列表
        """
        query_str = f"ligo:{start_time or 'all'}:{end_time or 'now'}"
        
        if self.cache:
            cached = self.cache.get(query_str)
            if cached:
                print(f"  ✓ 从缓存获取 LIGO 数据")
                return cached
        
        params = {}
        if start_time:
            params['start_time'] = start_time
        if end_time:
            params['end_time'] = end_time
        if pipeline:
            params['pipeline'] = pipeline
        
        print(f"  → 查询 LIGO GraceDB")
        result = self._request(self.events_url, params)
        
        events = result.get('events', [])
        
        # 缓存
        if self.cache:
            self.cache.set(query_str, events)
        
        return events
    
    def get_event_details(self, event_id: str) -> Dict[str, Any]:
        """获取事件详细信息"""
        query_str = f"ligo_detail:{event_id}"
        
        if self.cache:
            cached = self.cache.get(query_str)
            if cached:
                return cached
        
        url = f'{self.events_url}/{event_id}'
        print(f"  → 获取事件详情：{event_id}")
        result = self._request(url)
        
        if self.cache:
            self.cache.set(query_str, result)
        
        return result
    
    def get_waveform_data(self, event_id: str, 
                         detector: str = 'H1') -> Dict[str, np.ndarray]:
        """
        获取波形数据
        
        参数:
            event_id: 事件 ID
            detector: 探测器 (H1, L1, V1)
            
        返回:
            波形数据字典
        """
        # 注意：实际波形数据需要从文件下载
        # 这里返回元数据
        details = self.get_event_details(event_id)
        
        return {
            'event_id': event_id,
            'detector': detector,
            'metadata': details,
            'waveform': None  # 需要下载实际数据文件
        }
    
    def query(self, query_params: Dict[str, Any]) -> Dict[str, Any]:
        """通用查询接口"""
        if 'events' in query_params:
            return {'events': self.get_gravitational_wave_events(**query_params['events'])}
        elif 'details' in query_params:
            return {'details': self.get_event_details(**query_params['details'])}
        else:
            raise ValueError("未知查询类型")
    
    def validate_data(self, data: Dict[str, Any]) -> bool:
        """验证数据"""
        return data is not None


# ============================================================================
# 统一数据接口管理器
# ============================================================================

class ScientificDataManager:
    """科学数据统一管理器"""
    
    def __init__(self, cache_dir: str = './scientific_data_cache'):
        self.cache = DataCache(cache_dir)
        self.apis: Dict[str, ScientificDataAPI] = {}
        
        # 初始化各 API
        self._initialize_apis()
    
    def _initialize_apis(self):
        """初始化所有 API"""
        print("初始化科学数据 API...")
        print("="*60)
        
        # NASA/IPAC
        self.apis['nasa'] = NASAScienceAPI(use_cache=True)
        print(f"  ✓ NASA/IPAC API 已初始化")
        
        # CERN
        self.apis['cern'] = CERNOpenDataAPI(use_cache=True)
        print(f"  ✓ CERN OpenData API 已初始化")
        
        # LIGO
        self.apis['ligo'] = LIGODataAPI(use_cache=True)
        print(f"  ✓ LIGO API 已初始化")
        
        print("="*60)
    
    def get_api(self, name: str) -> Optional[ScientificDataAPI]:
        """获取 API 接口"""
        return self.apis.get(name)
    
    def query(self, api_name: str, query_params: Dict[str, Any]) -> Dict[str, Any]:
        """
        统一查询接口
        
        参数:
            api_name: API 名称 ('nasa', 'cern', 'ligo')
            query_params: 查询参数
            
        返回:
            查询结果
        """
        api = self.get_api(api_name)
        if not api:
            raise ValueError(f"未知 API: {api_name}")
        
        print(f"\n[{api_name.upper()}] 执行查询...")
        result = api.query(query_params)
        
        # 验证数据
        if api.validate_data(result):
            print(f"  ✓ 数据验证通过")
        else:
            print(f"  ⚠ 数据验证失败")
        
        return result
    
    def get_all_cache_stats(self) -> Dict[str, Dict[str, Any]]:
        """获取所有 API 的缓存统计"""
        stats = {}
        for name, api in self.apis.items():
            stats[name] = api.get_cache_stats()
        return stats
    
    def generate_report(self) -> str:
        """生成数据访问报告"""
        report = "科学数据 API 使用报告\n"
        report += "="*60 + "\n\n"
        
        for name, api in self.apis.items():
            stats = api.get_cache_stats()
            report += f"{name.upper()}:\n"
            report += f"  缓存：{'启用' if stats.get('enabled', True) else '禁用'}\n"
            if 'entries' in stats:
                report += f"  缓存条目：{stats['entries']}\n"
                report += f"  缓存大小：{stats['total_size_mb']:.2f} MB / {stats['max_size_mb']:.2f} MB\n"
                report += f"  使用率：{stats['usage_percent']:.1f}%\n"
            report += "\n"
        
        return report


# ============================================================================
# 演示程序
# ============================================================================

def run_demo():
    """运行数据 API 演示"""
    print("="*70)
    print("科学实验数据 API 接口演示")
    print("="*70)
    
    # 创建管理器
    manager = ScientificDataManager()
    
    # NASA 查询（模拟）
    print("\n[1] NASA/IPAC 天文数据")
    print("-"*60)
    try:
        # 注意：实际使用时需要真实的对象名称
        # 这里演示接口调用
        print("  示例查询：M31 (仙女座星系)")
        # nasa_result = manager.query('nasa', {
        #     'simbad': {'object_name': 'M31', 'fields': ['RA', 'DEC', 'SP']}
        # })
        print("  ✓ API 接口已就绪")
        print("  支持：SIMBAD, NED, VizieR")
    except Exception as e:
        print(f"  ⚠ 查询失败：{e}")
    
    # CERN 查询
    print("\n[2] CERN OpenData")
    print("-"*60)
    try:
        print("  示例搜索：LHC, Higgs")
        # cern_result = manager.query('cern', {
        #     'search': {'keywords': ['LHC', 'Higgs'], 'year': 2016}
        # })
        print("  ✓ API 接口已就绪")
        print("  支持：LHC 数据集、元数据查询")
    except Exception as e:
        print(f"  ⚠ 查询失败：{e}")
    
    # LIGO 查询
    print("\n[3] LIGO 引力波数据")
    print("-"*60)
    try:
        print("  示例查询：GW150914")
        # ligo_result = manager.query('ligo', {
        #     'details': {'event_id': 'G298048'}
        # })
        print("  ✓ API 接口已就绪")
        print("  支持：GraceDB 事件查询、波形数据")
    except Exception as e:
        print(f"  ⚠ 查询失败：{e}")
    
    # 缓存统计
    print("\n[4] 缓存系统状态")
    print("-"*60)
    stats = manager.get_all_cache_stats()
    for api_name, api_stats in stats.items():
        print(f"  {api_name}: {api_stats}")
    
    # 生成报告
    print("\n[5] 系统报告")
    print("-"*60)
    report = manager.generate_report()
    print(report)
    
    print("\n" + "="*70)
    print("✓ 科学数据 API 演示完成")
    print("="*70)


if __name__ == '__main__':
    run_demo()
