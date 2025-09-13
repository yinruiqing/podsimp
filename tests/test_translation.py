"""
翻译功能测试
"""

import pytest
import asyncio
from unittest.mock import Mock, AsyncMock, patch
from pathlib import Path

from src.content_analysis.translator import (
    DeepLTranslator, SiliconFlowTranslator, TranslationManager, 
    TranslationResult, TranslationSegment
)
from src.audio_processing.voice_cloning import VoiceCloningManager, VoiceProfile, VoiceMappingResult
from src.content_analysis.segment_extractor import ExtractedSegment
from src.audio_processing.transcription import TranscriptionSegment, TranscriptionResult


@pytest.fixture
def mock_config():
    """模拟配置"""
    return Mock()


@pytest.fixture
def sample_transcription_segments():
    """示例转录片段"""
    return [
        TranscriptionSegment(
            text="今天我们来讨论人工智能的发展趋势",
            start_time=0.0,
            end_time=5.0,
            speaker_id="speaker_1"
        ),
        TranscriptionSegment(
            text="机器学习和深度学习是核心技术",
            start_time=5.0,
            end_time=10.0,
            speaker_id="speaker_2"
        )
    ]


@pytest.fixture
def sample_transcription_result(sample_transcription_segments):
    """示例转录结果"""
    return TranscriptionResult(
        segments=sample_transcription_segments,
        full_text=" ".join([seg.text for seg in sample_transcription_segments]),
        total_duration=10.0,
        language="zh-CN"
    )


@pytest.fixture
def sample_extracted_segments():
    """示例提取的片段"""
    return [
        ExtractedSegment(
            segment_id="seg_1",
            text="今天我们来讨论人工智能的发展趋势",
            start_time=0.0,
            end_time=5.0,
            speaker_id="speaker_1",
            importance_score=0.8,
            key_points=["人工智能", "发展趋势"]
        ),
        ExtractedSegment(
            segment_id="seg_2", 
            text="机器学习和深度学习是核心技术",
            start_time=5.0,
            end_time=10.0,
            speaker_id="speaker_2",
            importance_score=0.9,
            key_points=["机器学习", "深度学习"]
        )
    ]


class TestDeepLTranslator:
    """DeepL翻译器测试"""
    
    @pytest.mark.asyncio
    async def test_translate_text(self, mock_config):
        """测试文本翻译"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            mock_config.deepl.api_key = "test_key"
            mock_config.deepl.base_url = "https://api-free.deepl.com"
            mock_config.deepl.formality = "default"
            mock_config.deepl.preserve_formatting = True
            
            translator = DeepLTranslator()
            
            # 模拟HTTP客户端响应
            mock_response = Mock()
            mock_response.json.return_value = {
                "translations": [{"text": "Today we discuss AI development trends"}]
            }
            mock_response.raise_for_status.return_value = None
            
            translator.client.post = AsyncMock(return_value=mock_response)
            
            result = await translator.translate_text(
                "今天我们来讨论人工智能的发展趋势", 
                "EN"
            )
            
            assert result == "Today we discuss AI development trends"
    
    @pytest.mark.asyncio
    async def test_translate_extracted_segments(self, mock_config, sample_extracted_segments):
        """测试提取片段翻译"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            mock_config.deepl.api_key = "test_key"
            mock_config.deepl.base_url = "https://api-free.deepl.com"
            mock_config.deepl.formality = "default"
            mock_config.deepl.preserve_formatting = True
            
            translator = DeepLTranslator()
            
            # 模拟批量翻译响应
            mock_response = Mock()
            mock_response.json.return_value = {
                "translations": [
                    {"text": "Today we discuss AI development trends"},
                    {"text": "Machine learning and deep learning are core technologies"}
                ]
            }
            mock_response.raise_for_status.return_value = None
            
            translator.client.post = AsyncMock(return_value=mock_response)
            
            result = await translator.translate_extracted_segments(
                sample_extracted_segments, "EN", "zh-CN"
            )
            
            assert isinstance(result, TranslationResult)
            assert len(result.segments) == 2
            assert result.target_language == "EN"
            assert result.source_language == "zh-CN"
            
            # 验证第一个翻译片段
            first_segment = result.segments[0]
            assert first_segment.translated_text == "Today we discuss AI development trends"
            assert first_segment.original_text == "今天我们来讨论人工智能的发展趋势"
            assert first_segment.speaker_id == "speaker_1"


class TestSiliconFlowTranslator:
    """硅基流动翻译器测试"""
    
    @pytest.mark.asyncio
    async def test_translate_text(self, mock_config):
        """测试文本翻译"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            mock_config.siliconflow.api_key = "test_key"
            mock_config.siliconflow.base_url = "https://api.siliconflow.cn"
            mock_config.siliconflow.model = "deepseek-chat"
            mock_config.translation = Mock()
            
            translator = SiliconFlowTranslator()
            
            # 模拟HTTP客户端响应
            mock_response = Mock()
            mock_response.json.return_value = {
                "choices": [{
                    "message": {
                        "content": "Today we discuss the development trends of artificial intelligence"
                    }
                }]
            }
            mock_response.raise_for_status.return_value = None
            
            translator.client.post = AsyncMock(return_value=mock_response)
            
            result = await translator.translate_text(
                "今天我们来讨论人工智能的发展趋势", 
                "en"
            )
            
            assert result == "Today we discuss the development trends of artificial intelligence"
    
    @pytest.mark.asyncio
    async def test_translate_batch(self, mock_config):
        """测试批量翻译"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            mock_config.siliconflow.api_key = "test_key"
            mock_config.siliconflow.base_url = "https://api.siliconflow.cn"
            mock_config.siliconflow.model = "deepseek-chat"
            mock_config.translation = Mock()
            
            translator = SiliconFlowTranslator()
            
            # 模拟多个翻译响应
            responses = [
                {
                    "choices": [{
                        "message": {
                            "content": "Today we discuss AI development trends"
                        }
                    }]
                },
                {
                    "choices": [{
                        "message": {
                            "content": "Machine learning and deep learning are core technologies"
                        }
                    }]
                }
            ]
            
            mock_response_objects = []
            for resp in responses:
                mock_resp = Mock()
                mock_resp.json.return_value = resp
                mock_resp.raise_for_status.return_value = None
                mock_response_objects.append(mock_resp)
            
            translator.client.post = AsyncMock(side_effect=mock_response_objects)
            
            texts = [
                "今天我们来讨论人工智能的发展趋势",
                "机器学习和深度学习是核心技术"
            ]
            
            results = await translator.translate_batch(texts, "en", "zh")
            
            assert len(results) == 2
            assert results[0] == "Today we discuss AI development trends"
            assert results[1] == "Machine learning and deep learning are core technologies"
    
    @pytest.mark.asyncio
    async def test_translate_extracted_segments(self, mock_config, sample_extracted_segments):
        """测试提取片段翻译"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            mock_config.siliconflow.api_key = "test_key"
            mock_config.siliconflow.base_url = "https://api.siliconflow.cn"
            mock_config.siliconflow.model = "deepseek-chat"
            mock_config.translation = Mock()
            
            translator = SiliconFlowTranslator()
            
            # 模拟批量翻译响应
            responses = [
                {
                    "choices": [{
                        "message": {
                            "content": "Today we discuss AI development trends"
                        }
                    }]
                },
                {
                    "choices": [{
                        "message": {
                            "content": "Machine learning and deep learning are core technologies"
                        }
                    }]
                }
            ]
            
            mock_response_objects = []
            for resp in responses:
                mock_resp = Mock()
                mock_resp.json.return_value = resp
                mock_resp.raise_for_status.return_value = None
                mock_response_objects.append(mock_resp)
            
            translator.client.post = AsyncMock(side_effect=mock_response_objects)
            
            result = await translator.translate_extracted_segments(
                sample_extracted_segments, "en", "zh"
            )
            
            assert isinstance(result, TranslationResult)
            assert len(result.segments) == 2
            assert result.target_language == "en"
            assert result.source_language == "zh"
            
            # 验证第一个翻译片段
            first_segment = result.segments[0]
            assert first_segment.translated_text == "Today we discuss AI development trends"
            assert first_segment.original_text == "今天我们来讨论人工智能的发展趋势"
            assert first_segment.speaker_id == "speaker_1"


class TestTranslationManager:
    """翻译管理器测试"""
    
    @pytest.mark.asyncio
    async def test_manager_deepl_initialization(self, mock_config):
        """测试翻译管理器DeepL初始化"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            with patch('src.content_analysis.translator.DeepLTranslator') as mock_deepl:
                mock_deepl.return_value = Mock()
                
                manager = TranslationManager(service="deepl")
                
                assert manager.service == "deepl"
                assert manager.translator is not None
                mock_deepl.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_manager_siliconflow_initialization(self, mock_config):
        """测试翻译管理器硅基流动初始化"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            with patch('src.content_analysis.translator.SiliconFlowTranslator') as mock_siliconflow:
                mock_siliconflow.return_value = Mock()
                
                manager = TranslationManager(service="siliconflow")
                
                assert manager.service == "siliconflow"
                assert manager.translator is not None
                mock_siliconflow.assert_called_once()
    
    def test_manager_invalid_service(self, mock_config):
        """测试翻译管理器无效服务"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            with pytest.raises(ValueError, match="不支持的翻译服务"):
                TranslationManager(service="invalid_service")
    
    @pytest.mark.asyncio
    async def test_manager_translate_delegation(self, mock_config):
        """测试翻译管理器翻译委托"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            with patch('src.content_analysis.translator.SiliconFlowTranslator') as mock_siliconflow:
                mock_translator = Mock()
                mock_siliconflow.return_value = mock_translator
                
                manager = TranslationManager(service="siliconflow")
                
                # 测试文本翻译委托
                manager.translate_text("test", "en", "zh")
                mock_translator.translate_text.assert_called_once_with("test", "en", "zh")
                
                # 测试批量翻译委托
                manager.translate_batch(["test1", "test2"], "en", "zh")
                mock_translator.translate_batch.assert_called_once_with(["test1", "test2"], "en", "zh")
    
    def test_manager_get_service_info(self, mock_config):
        """测试翻译管理器服务信息获取"""
        with patch('src.content_analysis.translator.get_config', return_value=mock_config):
            with patch('src.content_analysis.translator.SiliconFlowTranslator') as mock_siliconflow:
                mock_translator = Mock()
                mock_translator.siliconflow_config = Mock()
                mock_translator.siliconflow_config.model = "deepseek-chat"
                mock_siliconflow.return_value = mock_translator
                
                manager = TranslationManager(service="siliconflow")
                info = manager.get_service_info()
                
                assert info["service"] == "siliconflow"
                assert info["online"] == True
                assert info["supports_batch"] == True


class TestVoiceCloningManager:
    """音色克隆管理器测试"""
    
    def test_select_best_voice(self, mock_config):
        """测试最佳声音选择"""
        with patch('src.audio_processing.voice_cloning.get_config', return_value=mock_config):
            mock_config.audio.sample_rate = 16000
            
            voice_manager = VoiceCloningManager()
            
            # 测试男声选择
            male_characteristics = {
                "gender_estimate": "male",
                "pitch_mean": 100.0,
                "energy_mean": 0.02,
                "speech_rate": 3.5
            }
            
            voice_id = voice_manager._select_best_voice(male_characteristics, "EN")
            assert voice_id in ["english_male_1", "english_male_2", "professional_male"]
            
            # 测试女声选择
            female_characteristics = {
                "gender_estimate": "female", 
                "pitch_mean": 200.0,
                "energy_mean": 0.015,
                "speech_rate": 4.0
            }
            
            voice_id = voice_manager._select_best_voice(female_characteristics, "EN")
            assert voice_id in ["english_female_1", "english_female_2", "professional_female"]
    
    def test_calculate_similarity_score(self, mock_config):
        """测试相似度评分"""
        with patch('src.audio_processing.voice_cloning.get_config', return_value=mock_config):
            mock_config.audio.sample_rate = 16000
            
            voice_manager = VoiceCloningManager()
            
            characteristics = {
                "gender_estimate": "male",
                "pitch_mean": 100.0,
                "voice_activity_ratio": 0.8,
                "speech_rate": 3.0
            }
            
            score = voice_manager._calculate_similarity_score(
                characteristics, "english_male_1", "EN"
            )
            
            assert 0.0 <= score <= 1.0
            assert score > 0.7  # 应该有较高的基础分数


class TestTranslationIntegration:
    """翻译功能集成测试"""
    
    @pytest.mark.asyncio
    async def test_full_translation_workflow(self, mock_config, sample_extracted_segments):
        """测试完整翻译工作流"""
        # 这是一个集成测试，模拟从提取片段到最终翻译音频的完整流程
        
        with patch.multiple(
            'src.content_analysis.translator',
            get_config=Mock(return_value=mock_config)
        ), patch.multiple(
            'src.audio_processing.voice_cloning',
            get_config=Mock(return_value=mock_config)
        ):
            # 配置模拟
            mock_config.deepl.api_key = "test_key"
            mock_config.deepl.base_url = "https://api-free.deepl.com"
            mock_config.deepl.formality = "default"
            mock_config.deepl.preserve_formatting = True
            mock_config.audio.sample_rate = 16000
            
            # 1. 模拟翻译
            translator = DeepLTranslator()
            mock_response = Mock()
            mock_response.json.return_value = {
                "translations": [
                    {"text": "Today we discuss AI development trends"},
                    {"text": "Machine learning and deep learning are core technologies"}
                ]
            }
            mock_response.raise_for_status.return_value = None
            translator.client.post = AsyncMock(return_value=mock_response)
            
            translation_result = await translator.translate_extracted_segments(
                sample_extracted_segments, "EN", "zh-CN"
            )
            
            # 验证翻译结果
            assert len(translation_result.segments) == 2
            assert translation_result.segments[0].translated_text == "Today we discuss AI development trends"
            
            # 2. 模拟音色映射
            voice_manager = VoiceCloningManager()
            
            # 创建模拟的音色档案
            voice_profiles = {
                "speaker_1": VoiceProfile(
                    speaker_id="speaker_1",
                    voice_characteristics={"gender_estimate": "male", "pitch_mean": 100},
                    cloned_voice_id="english_male_1",
                    similarity_score=0.85,
                    language="EN"
                ),
                "speaker_2": VoiceProfile(
                    speaker_id="speaker_2", 
                    voice_characteristics={"gender_estimate": "female", "pitch_mean": 200},
                    cloned_voice_id="english_female_1",
                    similarity_score=0.80,
                    language="EN"
                )
            }
            
            voice_mapping = VoiceMappingResult(
                original_speakers=["speaker_1", "speaker_2"],
                voice_profiles=voice_profiles,
                mapping_quality={"speaker_1": 0.85, "speaker_2": 0.80}
            )
            
            # 验证音色映射
            assert voice_mapping.get_best_voice_for_speaker("speaker_1") == "english_male_1"
            assert voice_mapping.get_best_voice_for_speaker("speaker_2") == "english_female_1"
            
            # 清理
            await translator.close()
            await voice_manager.close()


if __name__ == "__main__":
    pytest.main([__file__])