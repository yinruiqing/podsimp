"""
音频工具模块
提供音频文件的加载、保存、格式转换、切片等基础功能
"""

import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
from typing import Tuple, List, Optional, Union
from pydub import AudioSegment
from pydub.effects import normalize
import tempfile
import os


class AudioSegmentInfo:
    """音频片段信息"""
    
    def __init__(self, start_time: float, end_time: float, 
                 speaker_id: Optional[str] = None):
        self.start_time = start_time
        self.end_time = end_time
        self.duration = end_time - start_time
        self.speaker_id = speaker_id
    
    def __repr__(self):
        return f"AudioSegment({self.start_time:.2f}-{self.end_time:.2f}s, speaker={self.speaker_id})"


class AudioProcessor:
    """音频处理工具类"""
    
    def __init__(self, sample_rate: int = 16000):
        self.sample_rate = sample_rate
    
    def load_audio(self, file_path: Union[str, Path], 
                   target_sr: Optional[int] = None) -> Tuple[np.ndarray, int]:
        """
        加载音频文件
        
        Args:
            file_path: 音频文件路径
            target_sr: 目标采样率，None使用默认采样率
            
        Returns:
            (audio_data, sample_rate): 音频数据和采样率
        """
        if target_sr is None:
            target_sr = self.sample_rate
            
        try:
            audio_data, sr = librosa.load(file_path, sr=target_sr, mono=True)
            return audio_data, sr
        except Exception as e:
            raise RuntimeError(f"加载音频文件失败 {file_path}: {str(e)}")
    
    def save_audio(self, audio_data: np.ndarray, file_path: Union[str, Path], 
                   sample_rate: int, format: str = "wav") -> None:
        """
        保存音频文件
        
        Args:
            audio_data: 音频数据
            file_path: 输出文件路径
            sample_rate: 采样率
            format: 输出格式 (wav, mp3, flac等)
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            if format.lower() == "wav":
                sf.write(file_path, audio_data, sample_rate)
            else:
                # 使用pydub处理其他格式
                with tempfile.NamedTemporaryFile(suffix=".wav") as temp_file:
                    sf.write(temp_file.name, audio_data, sample_rate)
                    audio_segment = AudioSegment.from_wav(temp_file.name)
                    audio_segment.export(file_path, format=format)
        except Exception as e:
            raise RuntimeError(f"保存音频文件失败 {file_path}: {str(e)}")
    
    def convert_format(self, input_path: Union[str, Path], 
                      output_path: Union[str, Path], 
                      format: str = "mp3", 
                      bitrate: str = "192k") -> None:
        """
        转换音频格式
        
        Args:
            input_path: 输入文件路径
            output_path: 输出文件路径
            format: 目标格式
            bitrate: 比特率
        """
        try:
            audio_segment = AudioSegment.from_file(input_path)
            audio_segment.export(output_path, format=format, bitrate=bitrate)
        except Exception as e:
            raise RuntimeError(f"音频格式转换失败: {str(e)}")
    
    def extract_segment(self, audio_data: np.ndarray, 
                       start_time: float, end_time: float, 
                       sample_rate: int) -> np.ndarray:
        """
        提取音频片段
        
        Args:
            audio_data: 原始音频数据
            start_time: 开始时间(秒)
            end_time: 结束时间(秒)
            sample_rate: 采样率
            
        Returns:
            提取的音频片段
        """
        start_sample = int(start_time * sample_rate)
        end_sample = int(end_time * sample_rate)
        
        # 边界检查
        start_sample = max(0, start_sample)
        end_sample = min(len(audio_data), end_sample)
        
        if start_sample >= end_sample:
            return np.array([])
        
        return audio_data[start_sample:end_sample]
    
    def combine_segments(self, segments: List[Tuple[np.ndarray, float]], 
                        sample_rate: int,
                        fade_duration: float = 1.0,
                        silence_duration: float = 0.5) -> np.ndarray:
        """
        组合多个音频片段
        
        Args:
            segments: [audio_data, ...] 音频片段列表
            sample_rate: 采样率
            fade_duration: 淡入淡出时长(秒)
            silence_duration: 片段间静音时长(秒)
            
        Returns:
            合并后的音频数据
        """
        if not segments:
            return np.array([])
        
        combined_audio = []
        fade_samples = int(fade_duration * sample_rate)
        silence_samples = int(silence_duration * sample_rate)
        silence = np.zeros(silence_samples)
        
        for i, audio_segment in enumerate(segments):
            if len(audio_segment) == 0:
                continue
                
            # 应用淡入淡出效果
            if len(audio_segment) > 2 * fade_samples:
                # 淡入
                fade_in = np.linspace(0, 1, fade_samples)
                audio_segment[:fade_samples] *= fade_in
                
                # 淡出
                fade_out = np.linspace(1, 0, fade_samples)
                audio_segment[-fade_samples:] *= fade_out
            
            combined_audio.append(audio_segment)
            
            # 添加静音间隔（除了最后一个片段）
            if i < len(segments) - 1:
                combined_audio.append(silence)
        
        return np.concatenate(combined_audio) if combined_audio else np.array([])
    
    def normalize_audio(self, audio_data: np.ndarray, 
                       target_lufs: float = -23.0) -> np.ndarray:
        """
        音频标准化
        
        Args:
            audio_data: 音频数据
            target_lufs: 目标响度 (LUFS)
            
        Returns:
            标准化后的音频数据
        """
        # 简单的峰值标准化
        max_val = np.max(np.abs(audio_data))
        if max_val > 0:
            # 标准化到 -3dB 以避免削峰
            target_peak = 0.7
            audio_data = audio_data * (target_peak / max_val)
        
        return audio_data
    
    def detect_silence(self, audio_data: np.ndarray, sample_rate: int,
                      silence_threshold: float = 0.01,
                      min_silence_duration: float = 0.5) -> List[Tuple[float, float]]:
        """
        检测静音片段
        
        Args:
            audio_data: 音频数据
            sample_rate: 采样率
            silence_threshold: 静音阈值
            min_silence_duration: 最小静音持续时间(秒)
            
        Returns:
            静音片段列表 [(start_time, end_time), ...]
        """
        # 计算音频能量
        frame_length = int(0.025 * sample_rate)  # 25ms frames
        hop_length = int(0.010 * sample_rate)    # 10ms hop
        
        energy = []
        for i in range(0, len(audio_data) - frame_length, hop_length):
            frame = audio_data[i:i + frame_length]
            frame_energy = np.mean(frame ** 2)
            energy.append(frame_energy)
        
        energy = np.array(energy)
        
        # 找到静音帧
        silence_frames = energy < silence_threshold
        
        # 转换为时间段
        silence_segments = []
        in_silence = False
        silence_start = 0
        
        for i, is_silent in enumerate(silence_frames):
            time_pos = i * hop_length / sample_rate
            
            if is_silent and not in_silence:
                # 静音开始
                in_silence = True
                silence_start = time_pos
            elif not is_silent and in_silence:
                # 静音结束
                in_silence = False
                silence_duration = time_pos - silence_start
                if silence_duration >= min_silence_duration:
                    silence_segments.append((silence_start, time_pos))
        
        # 处理音频结尾的静音
        if in_silence:
            silence_duration = len(audio_data) / sample_rate - silence_start
            if silence_duration >= min_silence_duration:
                silence_segments.append((silence_start, len(audio_data) / sample_rate))
        
        return silence_segments
    
    def get_audio_info(self, file_path: Union[str, Path]) -> dict:
        """
        获取音频文件信息
        
        Args:
            file_path: 音频文件路径
            
        Returns:
            音频文件信息字典
        """
        try:
            # 使用librosa获取基本信息
            duration = librosa.get_duration(path=file_path)
            
            # 使用pydub获取详细信息
            audio_segment = AudioSegment.from_file(file_path)
            
            return {
                "duration": duration,
                "sample_rate": audio_segment.frame_rate,
                "channels": audio_segment.channels,
                "sample_width": audio_segment.sample_width,
                "frame_count": audio_segment.frame_count(),
                "format": file_path.suffix.lower().lstrip('.'),
                "size_bytes": Path(file_path).stat().st_size
            }
        except Exception as e:
            raise RuntimeError(f"获取音频信息失败 {file_path}: {str(e)}")


def time_to_samples(time_seconds: float, sample_rate: int) -> int:
    """时间转换为采样点数"""
    return int(time_seconds * sample_rate)

def samples_to_time(samples: int, sample_rate: int) -> float:
    """采样点数转换为时间"""
    return samples / sample_rate

def format_duration(seconds: float) -> str:
    """格式化时长显示"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:05.2f}"
    else:
        return f"{minutes:02d}:{secs:05.2f}"