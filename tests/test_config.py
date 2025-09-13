"""
配置系统测试
"""

import pytest
import tempfile
import yaml
from pathlib import Path

from src.utils.config import ConfigManager, get_config, Config


class TestConfigManager:
    """配置管理器测试"""
    
    @pytest.fixture
    def sample_config_file(self):
        """创建示例配置文件"""
        config_data = {
            'alibaba_cloud': {
                'access_key_id': 'test_key_id',
                'access_key_secret': 'test_key_secret', 
                'region': 'cn-shanghai',
                'app_key': 'test_app_key'
            },
            'fishaudio': {
                'api_key': 'test_fish_key',
                'base_url': 'https://api.fish.audio',
                'voice_id': 'default'
            },
            'siliconflow': {
                'api_key': 'test_silicon_key',
                'base_url': 'https://api.siliconflow.cn',
                'model': 'deepseek-chat'
            },
            'audio': {
                'sample_rate': 16000,
                'chunk_length_s': 30,
                'min_segment_duration': 5.0,
                'max_segment_duration': 300.0
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config_data, f, default_flow_style=False)
            temp_path = Path(f.name)
        
        yield temp_path
        
        # 清理
        if temp_path.exists():
            temp_path.unlink()
    
    def test_load_config(self, sample_config_file):
        """测试配置加载"""
        config_manager = ConfigManager(str(sample_config_file))
        config = config_manager.load_config()
        
        assert isinstance(config, Config)
        assert config.alibaba_cloud.access_key_id == 'test_key_id'
        assert config.fishaudio.api_key == 'test_fish_key'
        assert config.siliconflow.api_key == 'test_silicon_key'
        assert config.audio.sample_rate == 16000
    
    def test_validate_api_credentials(self, sample_config_file):
        """测试API凭据验证"""
        config_manager = ConfigManager(str(sample_config_file))
        config_manager.load_config()
        
        validation_results = config_manager.validate_api_credentials()
        
        # 所有API密钥都应该是有效的（不是默认占位符）
        assert validation_results['alibaba_cloud'] is True
        assert validation_results['fishaudio'] is True
        assert validation_results['siliconflow'] is True
    
    def test_config_with_defaults(self):
        """测试默认配置值"""
        # 创建最小配置
        minimal_config_data = {
            'alibaba_cloud': {
                'access_key_id': 'test_key',
                'access_key_secret': 'test_secret',
                'app_key': 'test_app_key'
            },
            'fishaudio': {
                'api_key': 'test_fish_key'
            },
            'siliconflow': {
                'api_key': 'test_silicon_key'
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(minimal_config_data, f)
            temp_path = Path(f.name)
        
        try:
            config_manager = ConfigManager(str(temp_path))
            config = config_manager.load_config()
            
            # 检查默认值
            assert config.audio.sample_rate == 16000
            assert config.diarization.min_speakers == 1
            assert config.content_analysis.importance_threshold == 0.7
            assert config.output.format == "mp3"
            
        finally:
            if temp_path.exists():
                temp_path.unlink()
    
    def test_missing_config_file(self):
        """测试配置文件不存在的情况"""
        config_manager = ConfigManager("nonexistent_config.yaml")
        
        with pytest.raises(FileNotFoundError):
            config_manager.load_config()
    
    def test_get_config_singleton(self, sample_config_file):
        """测试配置单例"""
        config1 = get_config(str(sample_config_file))
        config2 = get_config(str(sample_config_file))
        
        # 应该返回同一个实例
        assert config1 is config2


class TestConfigValidation:
    """配置验证测试"""
    
    def test_invalid_audio_config(self):
        """测试无效音频配置"""
        invalid_config_data = {
            'alibaba_cloud': {
                'access_key_id': 'test_key',
                'access_key_secret': 'test_secret',
                'app_key': 'test_app_key'
            },
            'fishaudio': {
                'api_key': 'test_fish_key'
            },
            'siliconflow': {
                'api_key': 'test_silicon_key'
            },
            'audio': {
                'sample_rate': -1,  # 无效值
                'min_segment_duration': -5.0  # 无效值
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(invalid_config_data, f)
            temp_path = Path(f.name)
        
        try:
            config_manager = ConfigManager(str(temp_path))
            
            # 应该抛出验证错误
            with pytest.raises(Exception):  # pydantic会抛出验证错误
                config_manager.load_config()
                
        finally:
            if temp_path.exists():
                temp_path.unlink()
    
    def test_missing_required_fields(self):
        """测试缺少必需字段"""
        incomplete_config_data = {
            'alibaba_cloud': {
                'access_key_id': 'test_key'
                # 缺少 access_key_secret 和 app_key
            }
        }
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(incomplete_config_data, f)
            temp_path = Path(f.name)
        
        try:
            config_manager = ConfigManager(str(temp_path))
            
            # 应该抛出验证错误
            with pytest.raises(Exception):
                config_manager.load_config()
                
        finally:
            if temp_path.exists():
                temp_path.unlink()