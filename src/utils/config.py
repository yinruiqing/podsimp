"""
配置管理模块
处理配置文件加载、验证和环境变量覆盖
"""

import os
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, List
from pydantic import BaseModel, Field, validator
from dotenv import load_dotenv


class AlibabaCloudConfig(BaseModel):
    """阿里云配置"""
    access_key_id: str
    access_key_secret: str
    region: str = "cn-shanghai"
    app_key: str


class FishAudioConfig(BaseModel):
    """FishAudio配置"""
    api_key: str
    base_url: str = "https://api.fish.audio"
    voice_id: str = "default"


class SiliconFlowConfig(BaseModel):
    """硅基流动配置"""
    api_key: str
    base_url: str = "https://api.siliconflow.cn"
    model: str = "deepseek-chat"


class DeepLConfig(BaseModel):
    """DeepL翻译配置"""
    api_key: str
    base_url: str = "https://api-free.deepl.com"
    formality: str = "default"
    preserve_formatting: bool = True


class AudioConfig(BaseModel):
    """音频处理参数"""
    sample_rate: int = 16000
    chunk_length_s: int = 30
    min_segment_duration: float = 5.0
    max_segment_duration: float = 300.0


class DiarizationConfig(BaseModel):
    """Speaker Diarization参数"""
    min_speakers: int = 1
    max_speakers: int = 10
    embedding_model: str = "wespeaker/voxceleb_resnet34_LM"
    clustering_threshold: float = 0.7


class ContentAnalysisConfig(BaseModel):
    """内容分析参数"""
    importance_threshold: float = 0.7
    context_window: int = 50
    overlap_ratio: float = 0.2


class OutputConfig(BaseModel):
    """输出参数"""
    format: str = "mp3"
    bitrate: str = "192k"
    fade_duration: float = 1.0
    silence_duration: float = 0.5


class TranslationConfig(BaseModel):
    """翻译参数"""
    enable_voice_cloning: bool = True
    voice_similarity_threshold: float = 0.8
    chunk_size: int = 1000
    preserve_speaker_mapping: bool = True
    supported_languages: List[str] = ["EN", "DE", "FR", "ES", "IT", "JA", "KO", "PT", "RU"]


class LoggingConfig(BaseModel):
    """日志配置"""
    level: str = "INFO"
    file: str = "logs/podsimp.log"
    max_size: str = "10MB"
    backup_count: int = 5


class Config(BaseModel):
    """主配置类"""
    alibaba_cloud: AlibabaCloudConfig
    fishaudio: FishAudioConfig
    siliconflow: SiliconFlowConfig
    deepl: DeepLConfig
    audio: AudioConfig = AudioConfig()
    diarization: DiarizationConfig = DiarizationConfig()
    content_analysis: ContentAnalysisConfig = ContentAnalysisConfig()
    output: OutputConfig = OutputConfig()
    translation: TranslationConfig = TranslationConfig()
    logging: LoggingConfig = LoggingConfig()


class ConfigManager:
    """配置管理器"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config_path = config_path or "config.yaml"
        self._config: Optional[Config] = None
        
        # 加载环境变量
        load_dotenv()
        
    def load_config(self) -> Config:
        """加载配置文件"""
        if self._config is not None:
            return self._config
            
        config_file = Path(self.config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"配置文件不存在: {config_file}")
            
        with open(config_file, 'r', encoding='utf-8') as f:
            config_data = yaml.safe_load(f)
            
        # 使用环境变量覆盖配置
        config_data = self._override_with_env_vars(config_data)
        
        self._config = Config(**config_data)
        return self._config
    
    def _override_with_env_vars(self, config_data: Dict[str, Any]) -> Dict[str, Any]:
        """使用环境变量覆盖配置"""
        env_mappings = {
            # 阿里云
            "ALIBABA_ACCESS_KEY_ID": ["alibaba_cloud", "access_key_id"],
            "ALIBABA_ACCESS_KEY_SECRET": ["alibaba_cloud", "access_key_secret"],
            "ALIBABA_REGION": ["alibaba_cloud", "region"],
            "ALIBABA_APP_KEY": ["alibaba_cloud", "app_key"],
            
            # FishAudio
            "FISHAUDIO_API_KEY": ["fishaudio", "api_key"],
            "FISHAUDIO_BASE_URL": ["fishaudio", "base_url"],
            "FISHAUDIO_VOICE_ID": ["fishaudio", "voice_id"],
            
            # 硅基流动
            "SILICONFLOW_API_KEY": ["siliconflow", "api_key"],
            "SILICONFLOW_BASE_URL": ["siliconflow", "base_url"],
            "SILICONFLOW_MODEL": ["siliconflow", "model"],
            
            # DeepL翻译
            "DEEPL_API_KEY": ["deepl", "api_key"],
            "DEEPL_BASE_URL": ["deepl", "base_url"],
        }
        
        for env_var, config_path in env_mappings.items():
            env_value = os.getenv(env_var)
            if env_value:
                self._set_nested_value(config_data, config_path, env_value)
                
        return config_data
    
    def _set_nested_value(self, data: Dict[str, Any], path: list, value: Any):
        """设置嵌套字典值"""
        current = data
        for key in path[:-1]:
            if key not in current:
                current[key] = {}
            current = current[key]
        current[path[-1]] = value
    
    def get_config(self) -> Config:
        """获取配置实例"""
        if self._config is None:
            self._config = self.load_config()
        return self._config
    
    def validate_api_credentials(self) -> Dict[str, bool]:
        """验证API凭据"""
        config = self.get_config()
        validation_results = {}
        
        # 检查阿里云凭据
        validation_results["alibaba_cloud"] = all([
            config.alibaba_cloud.access_key_id != "YOUR_ACCESS_KEY_ID",
            config.alibaba_cloud.access_key_secret != "YOUR_ACCESS_KEY_SECRET",
            config.alibaba_cloud.app_key != "YOUR_APP_KEY"
        ])
        
        # 检查FishAudio凭据
        validation_results["fishaudio"] = (
            config.fishaudio.api_key != "YOUR_FISHAUDIO_API_KEY"
        )
        
        # 检查硅基流动凭据
        validation_results["siliconflow"] = (
            config.siliconflow.api_key != "YOUR_SILICONFLOW_API_KEY"
        )
        
        # 检查DeepL凭据
        validation_results["deepl"] = (
            config.deepl.api_key != "YOUR_DEEPL_API_KEY"
        )
        
        return validation_results


# 全局配置实例
_config_manager = None

def get_config_manager(config_path: Optional[str] = None) -> ConfigManager:
    """获取配置管理器单例"""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager(config_path)
    return _config_manager

def get_config(config_path: Optional[str] = None) -> Config:
    """获取配置实例的便捷函数"""
    return get_config_manager(config_path).get_config()