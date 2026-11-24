"""
完整的工作流持久化模块

支持：
1. YAML 格式导出/导入
2. JSON 格式导出/导入
3. 工作流版本控制
4. 工作流模板库
"""

import json
import yaml
import pickle
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
import hashlib


class WorkflowSerializer:
    """工作流序列化器"""
    
    @staticmethod
    def to_dict(workflow) -> Dict[str, Any]:
        """将工作流转换为字典"""
        return {
            'name': workflow.name,
            'description': getattr(workflow, 'description', ''),
            'created_at': getattr(workflow, 'created_at', datetime.now().isoformat()),
            'tasks': {
                name: {
                    'name': task.name,
                    'func_name': task.func.__name__ if hasattr(task.func, '__name__') else 'lambda',
                    'args': task.args,
                    'kwargs': task.kwargs,
                    'dependencies': task.dependencies
                }
                for name, task in workflow.tasks.items()
            },
            'version': '1.0',
            'metadata': {
                'exported_at': datetime.now().isoformat(),
                'exporter': 'WorkflowSerializer v1.0'
            }
        }
    
    @staticmethod
    def from_dict(data: Dict[str, Any], func_registry: Dict[str, Any] = None):
        """从字典重建工作流"""
        from automation_workflow import WorkflowBuilder
        
        builder = WorkflowBuilder(data['name'])
        
        # 重建任务
        for task_name, task_data in data['tasks'].items():
            # 从注册表获取函数
            func_name = task_data['func_name']
            if func_registry and func_name in func_registry:
                func = func_registry[func_name]
            else:
                # 占位函数
                func = lambda *args, **kwargs: None
            
            builder.task(task_name, func, *task_data['args'], **task_data['kwargs'])
            
            # 设置依赖
            if task_data['dependencies']:
                builder.depends_on(task_name, *task_data['dependencies'])
        
        workflow = builder.build()
        workflow.description = data.get('description', '')
        
        return workflow
    
    @staticmethod
    def save_json(workflow, filepath: str, func_registry: Dict[str, Any] = None):
        """保存为 JSON"""
        data = WorkflowSerializer.to_dict(workflow)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 工作流已保存到：{filepath}")
    
    @staticmethod
    def load_json(filepath: str, func_registry: Dict[str, Any] = None):
        """从 JSON 加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        workflow = WorkflowSerializer.from_dict(data, func_registry)
        print(f"✓ 工作流已从 {filepath} 加载")
        
        return workflow
    
    @staticmethod
    def save_yaml(workflow, filepath: str, func_registry: Dict[str, Any] = None):
        """保存为 YAML"""
        data = WorkflowSerializer.to_dict(workflow)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            yaml.dump(data, f, allow_unicode=True, default_flow_style=False)
        
        print(f"✓ 工作流已保存到：{filepath}")
    
    @staticmethod
    def load_yaml(filepath: str, func_registry: Dict[str, Any] = None):
        """从 YAML 加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)
        
        workflow = WorkflowSerializer.from_dict(data, func_registry)
        print(f"✓ 工作流已从 {filepath} 加载")
        
        return workflow
    
    @staticmethod
    def save_binary(workflow, filepath: str):
        """保存为二进制文件（pickle）"""
        with open(filepath, 'wb') as f:
            pickle.dump(workflow, f)
        
        print(f"✓ 工作流已二进制保存到：{filepath}")
    
    @staticmethod
    def load_binary(filepath: str):
        """从二进制文件加载"""
        with open(filepath, 'rb') as f:
            workflow = pickle.load(f)
        
        print(f"✓ 工作流已从 {filepath} 加载")
        
        return workflow


class WorkflowVersionControl:
    """工作流版本控制"""
    
    def __init__(self, storage_dir: str = 'workflow_versions'):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(exist_ok=True)
    
    def save_version(self, workflow, version_name: str = None, 
                    message: str = '') -> str:
        """
        保存新版本
        
        返回:
            版本 ID
        """
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        if version_name is None:
            version_name = f"v{timestamp}"
        
        # 生成版本 ID
        version_id = f"{workflow.name}_{version_name}"
        
        # 计算工作流哈希
        workflow_hash = self._compute_workflow_hash(workflow)
        
        # 保存元数据
        metadata = {
            'version_id': version_id,
            'workflow_name': workflow.name,
            'version_name': version_name,
            'timestamp': timestamp,
            'message': message,
            'hash': workflow_hash,
            'task_count': len(workflow.tasks)
        }
        
        # 保存元数据
        metadata_file = self.storage_dir / f"{version_id}.meta.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        # 保存工作流
        workflow_file = self.storage_dir / f"{version_id}.yaml"
        WorkflowSerializer.save_yaml(workflow, str(workflow_file))
        
        print(f"✓ 版本已保存：{version_id}")
        
        return version_id
    
    def load_version(self, version_id: str, 
                    func_registry: Dict[str, Any] = None):
        """加载指定版本"""
        metadata_file = self.storage_dir / f"{version_id}.meta.json"
        
        if not metadata_file.exists():
            raise FileNotFoundError(f"版本 {version_id} 不存在")
        
        # 加载元数据
        with open(metadata_file, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        # 加载工作流
        workflow_file = self.storage_dir / f"{version_id}.yaml"
        workflow = WorkflowSerializer.load_yaml(str(workflow_file), func_registry)
        
        print(f"✓ 版本已加载：{version_id}")
        print(f"  时间：{metadata['timestamp']}")
        print(f"  消息：{metadata['message']}")
        
        return workflow, metadata
    
    def list_versions(self, workflow_name: str = None) -> List[Dict[str, Any]]:
        """列出所有版本"""
        versions = []
        
        for meta_file in self.storage_dir.glob('*.meta.json'):
            with open(meta_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            
            if workflow_name is None or metadata['workflow_name'] == workflow_name:
                versions.append(metadata)
        
        # 按时间排序
        versions.sort(key=lambda x: x['timestamp'], reverse=True)
        
        return versions
    
    def compare_versions(self, version_id1: str, version_id2: str) -> Dict[str, Any]:
        """比较两个版本"""
        _, meta1 = self.load_version(version_id1)
        _, meta2 = self.load_version(version_id2)
        
        diff = {
            'version1': version_id1,
            'version2': version_id2,
            'task_count_diff': meta1['task_count'] - meta2['task_count'],
            'hash_match': meta1['hash'] == meta2['hash'],
            'time_diff_seconds': None  # 需要解析时间戳
        }
        
        return diff
    
    def _compute_workflow_hash(self, workflow) -> str:
        """计算工作流哈希"""
        data = WorkflowSerializer.to_dict(workflow)
        # 移除时间相关字段
        data.pop('created_at', None)
        data.pop('metadata', None)
        
        # 计算哈希
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()[:16]


class WorkflowTemplateLibrary:
    """工作流模板库"""
    
    def __init__(self):
        self.templates: Dict[str, Dict[str, Any]] = {}
        self.template_dir = Path('workflow_templates')
        self.template_dir.mkdir(exist_ok=True)
    
    def register_template(self, name: str, workflow_class, 
                         description: str = '', params: Dict[str, Any] = None):
        """注册模板"""
        self.templates[name] = {
            'name': name,
            'workflow_class': workflow_class,
            'description': description,
            'params': params or {},
            'registered_at': datetime.now().isoformat()
        }
        
        print(f"✓ 模板已注册：{name}")
    
    def create_from_template(self, template_name: str, **kwargs) -> Any:
        """从模板创建工作流"""
        if template_name not in self.templates:
            raise KeyError(f"模板 {template_name} 不存在")
        
        template = self.templates[template_name]
        workflow_class = template['workflow_class']
        
        # 合并参数
        params = {**template['params'], **kwargs}
        
        # 创建工作流实例
        workflow = workflow_class(**params)
        
        return workflow
    
    def save_template(self, workflow, template_name: str, 
                     description: str = ''):
        """保存工作流为模板"""
        template_file = self.template_dir / f"{template_name}.yaml"
        
        WorkflowSerializer.save_yaml(workflow, str(template_file))
        
        # 保存模板元数据
        meta = {
            'name': template_name,
            'description': description,
            'created_at': datetime.now().isoformat(),
            'task_count': len(workflow.tasks)
        }
        
        meta_file = self.template_dir / f"{template_name}.meta.json"
        with open(meta_file, 'w', encoding='utf-8') as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        
        print(f"✓ 模板已保存：{template_name}")
    
    def load_template(self, template_name: str, 
                     func_registry: Dict[str, Any] = None):
        """加载模板"""
        template_file = self.template_dir / f"{template_name}.yaml"
        
        if not template_file.exists():
            raise FileNotFoundError(f"模板 {template_name} 不存在")
        
        workflow = WorkflowSerializer.load_yaml(str(template_file), func_registry)
        
        print(f"✓ 模板已加载：{template_name}")
        
        return workflow
    
    def list_templates(self) -> List[Dict[str, Any]]:
        """列出所有模板"""
        templates = []
        
        for meta_file in self.template_dir.glob('*.meta.json'):
            with open(meta_file, 'r', encoding='utf-8') as f:
                meta = json.load(f)
            templates.append(meta)
        
        return templates


# ============================================================================
# 演示程序
# ============================================================================

def run_workflow_persistence_demo():
    """运行工作流持久化演示"""
    print("="*70)
    print("工作流持久化演示")
    print("="*70)
    
    from automation_workflow import WorkflowBuilder
    import time
    
    # 定义示例函数
    def sample_task(x, delay=0.1):
        time.sleep(delay)
        return x ** 2
    
    # 创建工作流
    builder = WorkflowBuilder('demo_workflow')
    builder.task('task1', sample_task, 1, 0.1)
    builder.task('task2', sample_task, 2, 0.1)
    builder.task('task3', sample_task, 3, 0.1)
    builder.depends_on('task2', 'task1')
    builder.depends_on('task3', 'task2')
    
    workflow = builder.build()
    workflow.description = "演示工作流"
    
    print("\n[1] JSON 导出/导入")
    print("-"*60)
    
    # 保存为 JSON
    WorkflowSerializer.save_json(workflow, 'demo_workflow.json')
    
    # 从 JSON 加载
    loaded_workflow = WorkflowSerializer.load_json('demo_workflow.json')
    print(f"  加载的工作流：{loaded_workflow.name}")
    print(f"  任务数：{len(loaded_workflow.tasks)}")
    
    print("\n[2] YAML 导出/导入")
    print("-"*60)
    
    # 保存为 YAML
    WorkflowSerializer.save_yaml(workflow, 'demo_workflow.yaml')
    
    # 从 YAML 加载
    loaded_workflow2 = WorkflowSerializer.load_yaml('demo_workflow.yaml')
    print(f"  加载的工作流：{loaded_workflow2.name}")
    print(f"  任务数：{len(loaded_workflow2.tasks)}")
    
    print("\n[3] 版本控制")
    print("-"*60)
    
    vcs = WorkflowVersionControl()
    
    # 保存版本
    version_id = vcs.save_version(workflow, 'initial', '初始版本')
    
    # 修改工作流
    builder.task('task4', sample_task, 4, 0.1)
    workflow2 = builder.build()
    
    # 保存新版本
    version_id2 = vcs.save_version(workflow2, 'updated', '添加 task4')
    
    # 列出版本
    versions = vcs.list_versions()
    print(f"  版本列表：")
    for v in versions:
        print(f"    - {v['version_id']} ({v['message']})")
    
    print("\n[4] 模板库")
    print("-"*60)
    
    lib = WorkflowTemplateLibrary()
    
    # 保存模板
    lib.save_template(workflow, 'batch_processing', '批量处理模板')
    
    # 列出模板
    templates = lib.list_templates()
    print(f"  可用模板：")
    for t in templates:
        print(f"    - {t['name']}: {t['description']}")
    
    # 加载模板
    template_workflow = lib.load_template('batch_processing')
    print(f"  加载的模板：{template_workflow.name}")
    
    print("\n" + "="*70)
    print("✓ 工作流持久化演示完成")
    print("="*70)


if __name__ == '__main__':
    run_workflow_persistence_demo()
