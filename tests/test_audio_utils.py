"""
音频工具模块测试
"""

import pytest
import numpy as np
import tempfile
from pathlib import Path

from src.utils.audio_utils import AudioProcessor, AudioSegmentInfo, format_duration


class TestAudioProcessor:
    """音频处理器测试"""
    
    def setup_method(self):
        """测试前设置"""
        self.processor = AudioProcessor(sample_rate=16000)
        
    def test_format_duration(self):
        """测试时长格式化"""
        assert format_duration(65.5) == "01:05.50"
        assert format_duration(3665.25) == "01:01:05.25"
        assert format_duration(0) == "00:00.00"
        
    def test_audio_segment_info(self):
        """测试音频片段信息"""
        segment = AudioSegmentInfo(10.5, 25.3, "SPEAKER_01")
        
        assert segment.start_time == 10.5
        assert segment.end_time == 25.3
        assert segment.duration == 14.8
        assert segment.speaker_id == "SPEAKER_01"
        
    def test_extract_segment(self):
        """测试音频片段提取"""
        # 创建测试音频数据（1秒的正弦波）
        sample_rate = 16000
        duration = 1.0
        t = np.linspace(0, duration, int(sample_rate * duration))
        audio_data = np.sin(2 * np.pi * 440 * t).astype(np.float32)
        
        # 提取前半段
        segment = self.processor.extract_segment(audio_data, 0.0, 0.5, sample_rate)
        
        assert len(segment) == sample_rate // 2
        
    def test_combine_segments(self):
        """测试音频片段组合"""
        # 创建两个测试片段
        segment1 = np.ones(1000, dtype=np.float32) * 0.5
        segment2 = np.ones(1000, dtype=np.float32) * 0.3
        
        segments = [(segment1, 1.0), (segment2, 1.0)]
        combined = self.processor.combine_segments(segments, 16000)
        
        # 检查合并后的长度（包含静音间隔）
        assert len(combined) > len(segment1) + len(segment2)
        
    def test_normalize_audio(self):
        """测试音频标准化"""
        # 创建测试音频数据
        audio_data = np.array([0.1, 0.5, -0.8, 0.9, -0.3], dtype=np.float32)
        
        normalized = self.processor.normalize_audio(audio_data)
        
        # 检查标准化后的最大值
        assert np.max(np.abs(normalized)) <= 0.7  # 目标峰值
        
    def test_detect_silence(self):
        """测试静音检测"""
        # 创建包含静音的测试音频
        sample_rate = 16000
        
        # 前1秒：有声音，中间1秒：静音，后1秒：有声音
        segment1 = np.sin(2 * np.pi * 440 * np.linspace(0, 1, sample_rate)) * 0.5
        silence = np.zeros(sample_rate)
        segment2 = np.sin(2 * np.pi * 880 * np.linspace(0, 1, sample_rate)) * 0.5
        
        audio_data = np.concatenate([segment1, silence, segment2])
        
        silence_segments = self.processor.detect_silence(
            audio_data, sample_rate, silence_threshold=0.01, min_silence_duration=0.5
        )
        
        # 应该检测到中间的静音段
        assert len(silence_segments) >= 1
        
        # 检查检测到的静音时间范围
        silence_start, silence_end = silence_segments[0]
        assert 0.8 <= silence_start <= 1.2  # 允许一些误差
        assert 1.8 <= silence_end <= 2.2


class TestAudioFileOperations:
    """音频文件操作测试（需要实际文件）"""
    
    @pytest.fixture
    def test_audio_file(self):
        """创建测试音频文件"""
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            temp_path = Path(f.name)
        
        # 生成测试音频数据并保存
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
    
    def test_load_save_audio(self, test_audio_file):
        """测试音频加载和保存"""
        processor = AudioProcessor()
        
        # 加载音频
        audio_data, sample_rate = processor.load_audio(test_audio_file)
        
        assert len(audio_data) > 0
        assert sample_rate > 0
        
        # 保存到新文件
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            output_path = Path(f.name)
        
        try:
            processor.save_audio(audio_data, output_path, sample_rate)
            assert output_path.exists()
            
            # 再次加载验证
            reloaded_data, reloaded_sr = processor.load_audio(output_path)
            assert len(reloaded_data) == len(audio_data)
            assert reloaded_sr == sample_rate
            
        finally:
            if output_path.exists():
                output_path.unlink()
    
    def test_get_audio_info(self, test_audio_file):
        """测试获取音频信息"""
        processor = AudioProcessor()
        
        info = processor.get_audio_info(test_audio_file)
        
        assert 'duration' in info
        assert 'sample_rate' in info
        assert 'channels' in info
        assert 'format' in info
        assert 'size_bytes' in info
        
        assert info['duration'] > 0
        assert info['sample_rate'] > 0
        assert info['channels'] > 0