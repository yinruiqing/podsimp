"""
Speaker Diarization 模块
使用 pyannote-audio 进行说话人分离和识别
"""

import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
from pyannote.audio import Pipeline
from pyannote.core import Segment, Annotation
from pyannote.audio.pipelines.speaker_diarization import SpeakerDiarization
import tempfile
import warnings

from ..utils.audio_utils import AudioSegmentInfo, AudioProcessor
from ..utils.config import get_config

# 忽略一些不重要的警告
warnings.filterwarnings("ignore", category=UserWarning)


class SpeakerDiarizationResult:
    """说话人分离结果"""
    
    def __init__(self, segments: List[AudioSegmentInfo], 
                 speaker_embeddings: Optional[Dict[str, np.ndarray]] = None):
        self.segments = segments
        self.speaker_embeddings = speaker_embeddings or {}
        self.speakers = list(set(seg.speaker_id for seg in segments if seg.speaker_id))
    
    def get_segments_by_speaker(self, speaker_id: str) -> List[AudioSegmentInfo]:
        """获取指定说话人的所有片段"""
        return [seg for seg in self.segments if seg.speaker_id == speaker_id]
    
    def get_speaker_duration(self, speaker_id: str) -> float:
        """获取指定说话人的总时长"""
        segments = self.get_segments_by_speaker(speaker_id)
        return sum(seg.duration for seg in segments)
    
    def get_total_duration(self) -> float:
        """获取总时长"""
        if not self.segments:
            return 0.0
        return max(seg.end_time for seg in self.segments)
    
    def filter_by_duration(self, min_duration: float = 1.0) -> 'SpeakerDiarizationResult':
        """过滤掉时长太短的片段"""
        filtered_segments = [seg for seg in self.segments if seg.duration >= min_duration]
        return SpeakerDiarizationResult(filtered_segments, self.speaker_embeddings)
    
    def merge_adjacent_segments(self, max_gap: float = 0.5) -> 'SpeakerDiarizationResult':
        """合并同一说话人的相邻片段"""
        if not self.segments:
            return self
        
        # 按开始时间排序
        sorted_segments = sorted(self.segments, key=lambda x: x.start_time)
        merged_segments = []
        
        current_segment = sorted_segments[0]
        
        for next_segment in sorted_segments[1:]:
            # 如果是同一说话人且间隔很小，则合并
            if (current_segment.speaker_id == next_segment.speaker_id and
                next_segment.start_time - current_segment.end_time <= max_gap):
                # 合并片段
                current_segment = AudioSegmentInfo(
                    start_time=current_segment.start_time,
                    end_time=next_segment.end_time,
                    speaker_id=current_segment.speaker_id
                )
            else:
                # 保存当前片段，开始新片段
                merged_segments.append(current_segment)
                current_segment = next_segment
        
        # 添加最后一个片段
        merged_segments.append(current_segment)
        
        return SpeakerDiarizationResult(merged_segments, self.speaker_embeddings)
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            "segments": [
                {
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "speaker_id": seg.speaker_id
                }
                for seg in self.segments
            ],
            "speakers": self.speakers,
            "total_duration": self.get_total_duration()
        }


class SpeakerDiarizer:
    """说话人分离器"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        self.pipeline = None
        self._initialize_pipeline()
    
    def _initialize_pipeline(self):
        """初始化分离管道"""
        try:
            # 检查是否有GPU可用
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            
            # 加载预训练模型
            self.pipeline = Pipeline.from_pretrained(
                "pyannote/speaker-diarization-3.1",
                use_auth_token=None  # 如果需要HuggingFace token，在这里设置
            )
            
            # 设置设备
            self.pipeline.to(device)
            
            # 设置参数
            diarization_config = self.config.diarization
            self.pipeline.clustering.min_cluster_size = diarization_config.min_speakers
            self.pipeline.clustering.max_num_speakers = diarization_config.max_speakers
            
            print(f"Speaker diarization 管道已加载到 {device}")
            
        except Exception as e:
            print(f"警告: 无法加载 pyannote 管道，将使用简单的分离方法: {e}")
            self.pipeline = None
    
    def diarize_audio(self, audio_file: Union[str, Path], 
                     num_speakers: Optional[int] = None) -> SpeakerDiarizationResult:
        """
        对音频文件进行说话人分离
        
        Args:
            audio_file: 音频文件路径
            num_speakers: 期望的说话人数量，None表示自动检测
            
        Returns:
            说话人分离结果
        """
        audio_file = Path(audio_file)
        
        if not audio_file.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_file}")
        
        try:
            if self.pipeline is not None:
                return self._diarize_with_pyannote(audio_file, num_speakers)
            else:
                return self._diarize_simple(audio_file)
        except Exception as e:
            print(f"说话人分离失败，使用简单分离方法: {e}")
            return self._diarize_simple(audio_file)
    
    def _diarize_with_pyannote(self, audio_file: Path, 
                              num_speakers: Optional[int] = None) -> SpeakerDiarizationResult:
        """使用 pyannote 进行分离"""
        # 设置说话人数量
        if num_speakers is not None:
            self.pipeline.clustering.min_cluster_size = num_speakers
            self.pipeline.clustering.max_num_speakers = num_speakers
        
        # 执行分离
        diarization = self.pipeline(str(audio_file))
        
        # 转换结果
        segments = []
        for segment, _, speaker in diarization.itertracks(yield_label=True):
            seg_info = AudioSegmentInfo(
                start_time=segment.start,
                end_time=segment.end,
                speaker_id=str(speaker)
            )
            segments.append(seg_info)
        
        return SpeakerDiarizationResult(segments)
    
    def _diarize_simple(self, audio_file: Path) -> SpeakerDiarizationResult:
        """简单的分离方法（基于静音检测）"""
        try:
            # 加载音频
            audio_data, sample_rate = self.audio_processor.load_audio(audio_file)
            
            # 检测静音片段
            silence_segments = self.audio_processor.detect_silence(
                audio_data, sample_rate,
                silence_threshold=0.001,
                min_silence_duration=1.0
            )
            
            # 基于静音切分生成简单的说话片段
            segments = []
            
            if not silence_segments:
                # 没有检测到静音，整个音频作为一个片段
                duration = len(audio_data) / sample_rate
                segments.append(AudioSegmentInfo(
                    start_time=0.0,
                    end_time=duration,
                    speaker_id="SPEAKER_00"
                ))
            else:
                # 在静音间隔间创建说话片段
                current_time = 0.0
                speaker_counter = 0
                
                for silence_start, silence_end in silence_segments:
                    if silence_start > current_time:
                        # 添加说话片段
                        segments.append(AudioSegmentInfo(
                            start_time=current_time,
                            end_time=silence_start,
                            speaker_id=f"SPEAKER_{speaker_counter:02d}"
                        ))
                        speaker_counter = (speaker_counter + 1) % 2  # 简单地在两个说话人间切换
                    
                    current_time = silence_end
                
                # 添加最后一个片段
                duration = len(audio_data) / sample_rate
                if current_time < duration:
                    segments.append(AudioSegmentInfo(
                        start_time=current_time,
                        end_time=duration,
                        speaker_id=f"SPEAKER_{speaker_counter:02d}"
                    ))
            
            return SpeakerDiarizationResult(segments)
            
        except Exception as e:
            raise RuntimeError(f"简单说话人分离失败: {e}")
    
    def diarize_audio_segments(self, audio_file: Union[str, Path], 
                              time_segments: List[Tuple[float, float]]) -> List[SpeakerDiarizationResult]:
        """
        对音频的多个时间段进行分离
        
        Args:
            audio_file: 音频文件路径
            time_segments: 时间段列表 [(start, end), ...]
            
        Returns:
            每个时间段的分离结果列表
        """
        results = []
        
        # 加载完整音频
        audio_data, sample_rate = self.audio_processor.load_audio(audio_file)
        
        for start_time, end_time in time_segments:
            # 提取时间段
            segment_data = self.audio_processor.extract_segment(
                audio_data, start_time, end_time, sample_rate
            )
            
            if len(segment_data) == 0:
                continue
            
            # 保存临时文件
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                temp_path = Path(temp_file.name)
                self.audio_processor.save_audio(segment_data, temp_path, sample_rate)
                
                try:
                    # 对段进行分离
                    result = self.diarize_audio(temp_path)
                    
                    # 调整时间偏移
                    adjusted_segments = []
                    for seg in result.segments:
                        adjusted_seg = AudioSegmentInfo(
                            start_time=seg.start_time + start_time,
                            end_time=seg.end_time + start_time,
                            speaker_id=seg.speaker_id
                        )
                        adjusted_segments.append(adjusted_seg)
                    
                    adjusted_result = SpeakerDiarizationResult(
                        adjusted_segments, result.speaker_embeddings
                    )
                    results.append(adjusted_result)
                    
                finally:
                    # 清理临时文件
                    if temp_path.exists():
                        temp_path.unlink()
        
        return results
    
    def get_speaker_statistics(self, result: SpeakerDiarizationResult) -> Dict[str, Dict]:
        """获取说话人统计信息"""
        stats = {}
        
        for speaker in result.speakers:
            segments = result.get_segments_by_speaker(speaker)
            duration = result.get_speaker_duration(speaker)
            
            stats[speaker] = {
                "total_duration": duration,
                "segment_count": len(segments),
                "average_segment_duration": duration / len(segments) if segments else 0,
                "speaking_ratio": duration / result.get_total_duration() if result.get_total_duration() > 0 else 0
            }
        
        return stats


def analyze_speakers_in_audio(audio_file: Union[str, Path], 
                            config_path: Optional[str] = None) -> SpeakerDiarizationResult:
    """
    便捷函数：分析音频文件中的说话人
    
    Args:
        audio_file: 音频文件路径
        config_path: 配置文件路径
        
    Returns:
        说话人分离结果
    """
    diarizer = SpeakerDiarizer(config_path)
    result = diarizer.diarize_audio(audio_file)
    
    # 应用后处理
    config = get_config(config_path)
    result = result.filter_by_duration(config.audio.min_segment_duration)
    result = result.merge_adjacent_segments()
    
    return result