"""
Paraformer ASR集成测试
"""

import pytest
import tempfile
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock

from src.audio_processing.transcription import (
    ParaformerASR, ASRManager, TranscriptionSegment, 
    TranscriptionResult, PARAFORMER_AVAILABLE
)
from src.utils.audio_utils import AudioSegmentInfo


@pytest.fixture
def mock_config():
    """模拟配置"""
    config = Mock()
    config.audio.sample_rate = 16000
    config.audio.chunk_length_s = 30
    return config


@pytest.fixture
def test_audio_file():
    """创建测试音频文件"""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        temp_path = Path(f.name)
    
    # 生成测试音频数据并保存
    from src.utils.audio_utils import AudioProcessor
    processor = AudioProcessor()
    sample_rate = 16000
    duration = 2.0  # 2秒
    t = np.linspace(0, duration, int(sample_rate * duration))
    audio_data = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    
    processor.save_audio(audio_data, temp_path, sample_rate)
    
    yield temp_path
    
    # 清理
    if temp_path.exists():
        temp_path.unlink()


class TestParaformerASR:
    """Paraformer ASR测试"""
    
    @pytest.mark.skipif(not PARAFORMER_AVAILABLE, reason="ModelScope not available")
    def test_paraformer_initialization(self, mock_config):
        """测试Paraformer初始化"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.pipeline') as mock_pipeline:
                # 模拟pipeline创建
                mock_pipeline.return_value = MagicMock()
                
                paraformer = ParaformerASR()
                
                assert paraformer.model_id == "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
                assert paraformer.pipeline is not None
                mock_pipeline.assert_called_once()
    
    @pytest.mark.skipif(not PARAFORMER_AVAILABLE, reason="ModelScope not available")
    def test_paraformer_transcribe_audio(self, mock_config, test_audio_file):
        """测试Paraformer音频转录"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.pipeline') as mock_pipeline:
                # 模拟pipeline和转录结果
                mock_instance = MagicMock()
                mock_instance.return_value = {
                    "text": "这是一段测试音频的转录结果。"
                }
                mock_pipeline.return_value = mock_instance
                
                paraformer = ParaformerASR()
                result = paraformer.transcribe_audio(test_audio_file, "zh-CN")
                
                assert isinstance(result, TranscriptionResult)
                assert len(result.segments) > 0
                assert result.language == "zh-CN"
                assert result.total_duration > 0
                
                # 验证第一个片段
                first_segment = result.segments[0]
                assert isinstance(first_segment, TranscriptionSegment)
                assert first_segment.text == "这是一段测试音频的转录结果。"
    
    def test_paraformer_parse_result_with_text(self, mock_config):
        """测试Paraformer结果解析 - 文本结果"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.pipeline'):
                paraformer = ParaformerASR()
                
                # 测试字典格式结果
                result_dict = {"text": "这是测试文本。"}
                segments = paraformer._parse_paraformer_result(result_dict)
                
                assert len(segments) == 1
                assert segments[0].text == "这是测试文本。"
                
                # 测试字符串格式结果
                result_str = "这是字符串结果。"
                segments = paraformer._parse_paraformer_result(result_str)
                
                assert len(segments) == 1
                assert segments[0].text == "这是字符串结果。"
    
    def test_paraformer_parse_result_with_timestamps(self, mock_config):
        """测试Paraformer结果解析 - 带时间戳结果"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.pipeline'):
                paraformer = ParaformerASR()
                
                # 测试带时间戳的结果
                result_with_timestamps = {
                    "text": "今天天气很好。明天可能下雨。",
                    "timestamps": [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5]
                }
                
                segments = paraformer._parse_paraformer_result(result_with_timestamps)
                
                # 应该根据句号分割成多个片段
                assert len(segments) >= 2
                assert "今天天气很好" in segments[0].text
                assert "明天可能下雨" in segments[1].text


class TestASRManager:
    """ASR管理器测试"""
    
    def test_asr_manager_alibaba_initialization(self, mock_config):
        """测试ASR管理器阿里云初始化"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.AlibabaCloudASR') as mock_alibaba:
                mock_alibaba.return_value = MagicMock()
                
                manager = ASRManager(asr_type="alibaba")
                
                assert manager.asr_type == "alibaba"
                assert manager.asr_client is not None
                mock_alibaba.assert_called_once()
    
    @pytest.mark.skipif(not PARAFORMER_AVAILABLE, reason="ModelScope not available")
    def test_asr_manager_paraformer_initialization(self, mock_config):
        """测试ASR管理器Paraformer初始化"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.ParaformerASR') as mock_paraformer:
                mock_paraformer.return_value = MagicMock()
                
                manager = ASRManager(asr_type="paraformer")
                
                assert manager.asr_type == "paraformer"
                assert manager.asr_client is not None
                mock_paraformer.assert_called_once()
    
    def test_asr_manager_invalid_type(self, mock_config):
        """测试ASR管理器无效类型"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with pytest.raises(ValueError, match="不支持的ASR类型"):
                ASRManager(asr_type="invalid_type")
    
    def test_asr_manager_transcribe_delegation(self, mock_config):
        """测试ASR管理器转录委托"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.AlibabaCloudASR') as mock_alibaba:
                mock_client = MagicMock()
                mock_alibaba.return_value = mock_client
                
                manager = ASRManager(asr_type="alibaba")
                
                # 测试转录音频委托
                manager.transcribe_audio("test.wav", "zh-CN")
                mock_client.transcribe_audio.assert_called_once_with("test.wav", "zh-CN")
                
                # 测试转录片段委托
                segments = [AudioSegmentInfo(0, 10, "speaker1")]
                manager.transcribe_segments("test.wav", segments, "zh-CN")
                mock_client.transcribe_segments.assert_called_once_with("test.wav", segments, "zh-CN")
    
    def test_asr_manager_get_info(self, mock_config):
        """测试ASR管理器信息获取"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.AlibabaCloudASR') as mock_alibaba:
                mock_client = MagicMock()
                mock_client.get_model_info.return_value = {"model": "alibaba_cloud"}
                mock_alibaba.return_value = mock_client
                
                manager = ASRManager(asr_type="alibaba")
                info = manager.get_asr_info()
                
                assert info["asr_type"] == "alibaba"
                assert info["online"] == True
                assert info["offline"] == False


class TestASRIntegration:
    """ASR集成测试"""
    
    def test_create_asr_client_function(self, mock_config):
        """测试ASR客户端创建函数"""
        from src.audio_processing.transcription import create_asr_client
        
        with patch('src.audio_processing.transcription.ASRManager') as mock_manager:
            mock_manager.return_value = MagicMock()
            
            client = create_asr_client("alibaba")
            
            mock_manager.assert_called_once_with(None, "alibaba")
            assert client is not None
    
    @pytest.mark.skipif(not PARAFORMER_AVAILABLE, reason="ModelScope not available")
    def test_paraformer_error_handling(self, mock_config):
        """测试Paraformer错误处理"""
        with patch('src.audio_processing.transcription.get_config', return_value=mock_config):
            with patch('src.audio_processing.transcription.pipeline') as mock_pipeline:
                # 模拟pipeline抛出异常
                mock_pipeline.side_effect = Exception("Model loading failed")
                
                with pytest.raises(RuntimeError, match="Paraformer模型初始化失败"):
                    ParaformerASR()


if __name__ == "__main__":
    pytest.main([__file__])