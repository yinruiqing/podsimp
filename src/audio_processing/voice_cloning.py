"""
音色映射和语音克隆模块
实现说话人音色分析、映射和克隆功能
"""

import asyncio
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass
import json
import tempfile

from ..utils.audio_utils import AudioProcessor, AudioSegmentInfo
from ..audio_processing.diarization import SpeakerDiarizationResult
from ..audio_processing.synthesis import FishAudioTTS, SynthesisResult
from ..utils.config import get_config


@dataclass
class VoiceProfile:
    """音色档案"""
    speaker_id: str
    voice_characteristics: Dict  # 音色特征
    sample_audio_path: Optional[Path] = None
    cloned_voice_id: Optional[str] = None  # FishAudio中的克隆声音ID
    similarity_score: float = 0.0  # 与原声的相似度
    language: str = "zh-CN"
    
    def to_dict(self) -> Dict:
        return {
            "speaker_id": self.speaker_id,
            "voice_characteristics": self.voice_characteristics,
            "sample_audio_path": str(self.sample_audio_path) if self.sample_audio_path else None,
            "cloned_voice_id": self.cloned_voice_id,
            "similarity_score": self.similarity_score,
            "language": self.language
        }


@dataclass
class VoiceMappingResult:
    """音色映射结果"""
    original_speakers: List[str]
    voice_profiles: Dict[str, VoiceProfile]
    mapping_quality: Dict[str, float]  # 每个说话人的映射质量评分
    
    def get_best_voice_for_speaker(self, speaker_id: str) -> Optional[str]:
        """获取说话人的最佳匹配声音ID"""
        profile = self.voice_profiles.get(speaker_id)
        if profile and profile.cloned_voice_id:
            return profile.cloned_voice_id
        return None
    
    def to_dict(self) -> Dict:
        return {
            "original_speakers": self.original_speakers,
            "voice_profiles": {k: v.to_dict() for k, v in self.voice_profiles.items()},
            "mapping_quality": self.mapping_quality
        }


class VoiceCloningManager:
    """音色克隆管理器"""
    
    # 预定义的语言-声音映射
    LANGUAGE_VOICE_MAPPING = {
        "zh-CN": {
            "male": ["chinese_male_1", "chinese_male_2", "narrator_male"],
            "female": ["chinese_female_1", "chinese_female_2", "narrator_female"],
            "neutral": ["chinese_neutral", "default"]
        },
        "EN": {
            "male": ["english_male_1", "english_male_2", "professional_male"],
            "female": ["english_female_1", "english_female_2", "professional_female"],
            "neutral": ["english_neutral", "narrator_neutral"]
        },
        "JA": {
            "male": ["japanese_male", "anime_male"],
            "female": ["japanese_female", "anime_female"],
            "neutral": ["japanese_neutral"]
        },
        "KO": {
            "male": ["korean_male"],
            "female": ["korean_female"],
            "neutral": ["korean_neutral"]
        }
    }
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        self.tts_client = FishAudioTTS(config_path)
        self.translation_config = self.config.translation
    
    async def analyze_speaker_characteristics(self, audio_file: Union[str, Path],
                                            speaker_segments: List[AudioSegmentInfo]) -> Dict[str, Dict]:
        """
        分析说话人音色特征
        
        Args:
            audio_file: 音频文件路径
            speaker_segments: 说话人分离结果
            
        Returns:
            每个说话人的音色特征字典
        """
        # 加载音频
        audio_data, sample_rate = self.audio_processor.load_audio(audio_file)
        
        speaker_characteristics = {}
        
        # 按说话人分组片段
        speakers = {}
        for segment in speaker_segments:
            if segment.speaker_id not in speakers:
                speakers[segment.speaker_id] = []
            speakers[segment.speaker_id].append(segment)
        
        for speaker_id, segments in speakers.items():
            # 选择最长的几个片段来分析音色
            segments_sorted = sorted(segments, key=lambda x: x.duration, reverse=True)
            top_segments = segments_sorted[:5]  # 取前5个最长片段
            
            # 提取音频特征
            characteristics = await self._extract_voice_features(
                audio_data, sample_rate, top_segments
            )
            
            speaker_characteristics[speaker_id] = characteristics
        
        return speaker_characteristics
    
    async def _extract_voice_features(self, audio_data: np.ndarray, sample_rate: int,
                                    segments: List[AudioSegmentInfo]) -> Dict:
        """提取语音特征"""
        combined_audio = []
        
        # 合并该说话人的音频片段
        for segment in segments:
            segment_audio = self.audio_processor.extract_segment(
                audio_data, segment.start_time, segment.end_time, sample_rate
            )
            if len(segment_audio) > 0:
                combined_audio.append(segment_audio)
        
        if not combined_audio:
            return self._get_default_voice_characteristics()
        
        # 合并所有片段
        full_speaker_audio = np.concatenate(combined_audio)
        
        # 基础音频特征分析
        characteristics = {
            "duration": len(full_speaker_audio) / sample_rate,
            "pitch_mean": self._estimate_pitch(full_speaker_audio, sample_rate),
            "energy_mean": np.mean(full_speaker_audio ** 2),
            "spectral_centroid": self._compute_spectral_centroid(full_speaker_audio, sample_rate),
            "voice_activity_ratio": self._compute_voice_activity_ratio(full_speaker_audio),
            "gender_estimate": self._estimate_gender(full_speaker_audio, sample_rate),
            "speech_rate": self._estimate_speech_rate(full_speaker_audio, sample_rate)
        }
        
        return characteristics
    
    def _estimate_pitch(self, audio: np.ndarray, sample_rate: int) -> float:
        """估算音调（基频）"""
        # 简单的自相关方法估算基频
        # 实际应用中可以使用更准确的算法如YIN, RAPT等
        
        # 预处理：应用窗函数
        windowed = audio * np.hanning(len(audio))
        
        # 自相关
        correlation = np.correlate(windowed, windowed, mode='full')
        correlation = correlation[len(correlation)//2:]
        
        # 寻找第一个局部最大值（排除零延迟）
        min_period = int(sample_rate / 500)  # 最高500Hz
        max_period = int(sample_rate / 50)   # 最低50Hz
        
        if len(correlation) <= max_period:
            return 150.0  # 默认基频
        
        # 在合理范围内寻找最大值
        peak_region = correlation[min_period:max_period]
        if len(peak_region) > 0:
            peak_idx = np.argmax(peak_region) + min_period
            fundamental_freq = sample_rate / peak_idx
            return fundamental_freq
        
        return 150.0  # 默认基频
    
    def _compute_spectral_centroid(self, audio: np.ndarray, sample_rate: int) -> float:
        """计算谱重心"""
        # 简化的频谱重心计算
        fft = np.abs(np.fft.fft(audio))
        freqs = np.fft.fftfreq(len(fft), 1/sample_rate)
        
        # 只取正频率部分
        positive_freqs = freqs[:len(freqs)//2]
        positive_fft = fft[:len(fft)//2]
        
        # 计算谱重心
        if np.sum(positive_fft) > 0:
            centroid = np.sum(positive_freqs * positive_fft) / np.sum(positive_fft)
            return centroid
        return 1000.0  # 默认值
    
    def _compute_voice_activity_ratio(self, audio: np.ndarray) -> float:
        """计算语音活动比率"""
        # 简单的基于能量的语音活动检测
        frame_size = 1024
        hop_size = 512
        
        energy_threshold = 0.01 * np.max(audio ** 2)
        
        active_frames = 0
        total_frames = 0
        
        for i in range(0, len(audio) - frame_size, hop_size):
            frame = audio[i:i + frame_size]
            energy = np.mean(frame ** 2)
            
            total_frames += 1
            if energy > energy_threshold:
                active_frames += 1
        
        return active_frames / total_frames if total_frames > 0 else 0.0
    
    def _estimate_gender(self, audio: np.ndarray, sample_rate: int) -> str:
        """估算说话人性别"""
        pitch = self._estimate_pitch(audio, sample_rate)
        
        # 简单的基于基频的性别判断
        if pitch < 120:
            return "male"
        elif pitch > 180:
            return "female"
        else:
            return "neutral"
    
    def _estimate_speech_rate(self, audio: np.ndarray, sample_rate: int) -> float:
        """估算语速"""
        # 简化的语速估算
        duration = len(audio) / sample_rate
        
        # 基于能量变化检测可能的音节数
        frame_size = int(0.025 * sample_rate)  # 25ms
        hop_size = int(0.010 * sample_rate)    # 10ms
        
        energy = []
        for i in range(0, len(audio) - frame_size, hop_size):
            frame_energy = np.mean(audio[i:i + frame_size] ** 2)
            energy.append(frame_energy)
        
        energy = np.array(energy)
        
        # 检测能量峰值（粗略的音节检测）
        threshold = 0.1 * np.max(energy)
        peaks = 0
        
        for i in range(1, len(energy) - 1):
            if energy[i] > threshold and energy[i] > energy[i-1] and energy[i] > energy[i+1]:
                peaks += 1
        
        # 估算语速（音节/秒）
        speech_rate = peaks / duration if duration > 0 else 0
        return speech_rate
    
    def _get_default_voice_characteristics(self) -> Dict:
        """获取默认音色特征"""
        return {
            "duration": 0.0,
            "pitch_mean": 150.0,
            "energy_mean": 0.01,
            "spectral_centroid": 1000.0,
            "voice_activity_ratio": 0.5,
            "gender_estimate": "neutral",
            "speech_rate": 3.0
        }
    
    async def create_voice_profiles(self, audio_file: Union[str, Path],
                                  diarization_result: SpeakerDiarizationResult,
                                  target_language: str = "zh-CN") -> VoiceMappingResult:
        """
        创建音色档案并映射到目标语言的声音
        
        Args:
            audio_file: 音频文件路径
            diarization_result: 说话人分离结果
            target_language: 目标语言
            
        Returns:
            音色映射结果
        """
        # 分析每个说话人的音色特征
        characteristics = await self.analyze_speaker_characteristics(
            audio_file, diarization_result.segments
        )
        
        voice_profiles = {}
        mapping_quality = {}
        
        # 为每个说话人创建音色档案
        for speaker_id, char in characteristics.items():
            # 选择最佳匹配的声音
            best_voice_id = self._select_best_voice(char, target_language)
            
            # 创建音色档案
            profile = VoiceProfile(
                speaker_id=speaker_id,
                voice_characteristics=char,
                cloned_voice_id=best_voice_id,
                similarity_score=self._calculate_similarity_score(char, best_voice_id, target_language),
                language=target_language
            )
            
            voice_profiles[speaker_id] = profile
            mapping_quality[speaker_id] = profile.similarity_score
        
        return VoiceMappingResult(
            original_speakers=list(characteristics.keys()),
            voice_profiles=voice_profiles,
            mapping_quality=mapping_quality
        )
    
    def _select_best_voice(self, characteristics: Dict, target_language: str) -> str:
        """根据音色特征选择最佳匹配的声音"""
        gender = characteristics.get("gender_estimate", "neutral")
        
        # 获取该语言和性别的可用声音
        lang_voices = self.LANGUAGE_VOICE_MAPPING.get(target_language, 
                                                     self.LANGUAGE_VOICE_MAPPING["zh-CN"])
        
        available_voices = lang_voices.get(gender, lang_voices.get("neutral", ["default"]))
        
        if not available_voices:
            return "default"
        
        # 简单选择：基于音调选择
        pitch = characteristics.get("pitch_mean", 150)
        
        if gender == "male":
            # 男声：较低音调选择深沉声音，较高音调选择年轻声音
            if pitch < 110:
                return available_voices[0] if available_voices else "default"
            else:
                return available_voices[-1] if len(available_voices) > 1 else available_voices[0]
        elif gender == "female":
            # 女声：类似逻辑
            if pitch > 200:
                return available_voices[0] if available_voices else "default"
            else:
                return available_voices[-1] if len(available_voices) > 1 else available_voices[0]
        else:
            # 中性：选择中间选项
            mid_idx = len(available_voices) // 2
            return available_voices[mid_idx]
    
    def _calculate_similarity_score(self, characteristics: Dict, voice_id: str, 
                                  target_language: str) -> float:
        """计算音色相似度评分"""
        # 简化的相似度计算
        base_score = 0.7  # 基础分数
        
        gender = characteristics.get("gender_estimate", "neutral")
        pitch = characteristics.get("pitch_mean", 150)
        
        # 根据性别匹配度调整分数
        lang_voices = self.LANGUAGE_VOICE_MAPPING.get(target_language, {})
        if voice_id in lang_voices.get(gender, []):
            base_score += 0.2
        
        # 根据其他特征调整（简化逻辑）
        if characteristics.get("voice_activity_ratio", 0.5) > 0.7:
            base_score += 0.05  # 清晰的语音
        
        if characteristics.get("speech_rate", 3.0) > 2.0:
            base_score += 0.05  # 合适的语速
        
        return min(1.0, max(0.0, base_score))
    
    async def synthesize_with_cloned_voice(self, text: str, speaker_id: str,
                                         voice_mapping: VoiceMappingResult,
                                         target_language: str = "zh-CN") -> Optional[SynthesisResult]:
        """
        使用克隆的声音合成语音
        
        Args:
            text: 要合成的文本
            speaker_id: 说话人ID
            voice_mapping: 音色映射结果
            target_language: 目标语言
            
        Returns:
            合成结果
        """
        if not text.strip():
            return None
        
        # 获取该说话人的最佳匹配声音
        voice_id = voice_mapping.get_best_voice_for_speaker(speaker_id)
        
        if not voice_id:
            # 如果没有匹配的声音，使用默认声音
            voice_id = "default"
        
        try:
            # 获取音色特征以调整合成参数
            profile = voice_mapping.voice_profiles.get(speaker_id)
            
            # 调整语速和音调（基于原始特征）
            speed = 1.0
            emotion = "neutral"
            
            if profile:
                characteristics = profile.voice_characteristics
                
                # 根据原始语速调整
                original_rate = characteristics.get("speech_rate", 3.0)
                if original_rate > 4.0:
                    speed = 1.1  # 稍快
                elif original_rate < 2.0:
                    speed = 0.9  # 稍慢
                
                # 根据能量水平调整情感色彩
                energy = characteristics.get("energy_mean", 0.01)
                if energy > 0.05:
                    emotion = "energetic"
                elif energy < 0.005:
                    emotion = "calm"
            
            # 合成语音
            result = await self.tts_client.synthesize_text(
                text=text,
                voice_id=voice_id,
                speed=speed,
                emotion=emotion
            )
            
            return result
            
        except Exception as e:
            print(f"警告: 使用克隆声音合成失败 {speaker_id}: {e}")
            # 备选方案：使用默认声音
            return await self.tts_client.synthesize_text(text, "default")
    
    async def batch_synthesize_with_mapping(self, text_speaker_pairs: List[Tuple[str, str]],
                                          voice_mapping: VoiceMappingResult,
                                          target_language: str = "zh-CN") -> List[Optional[SynthesisResult]]:
        """
        批量使用映射的声音合成
        
        Args:
            text_speaker_pairs: (文本, 说话人ID) 对列表
            voice_mapping: 音色映射结果
            target_language: 目标语言
            
        Returns:
            合成结果列表
        """
        tasks = []
        for text, speaker_id in text_speaker_pairs:
            task = self.synthesize_with_cloned_voice(text, speaker_id, voice_mapping, target_language)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常结果
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"警告: 合成第{i}个文本失败: {result}")
                processed_results.append(None)
            else:
                processed_results.append(result)
        
        return processed_results
    
    def save_voice_mapping(self, mapping: VoiceMappingResult, file_path: Union[str, Path]):
        """保存音色映射结果"""
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(mapping.to_dict(), f, ensure_ascii=False, indent=2)
    
    def load_voice_mapping(self, file_path: Union[str, Path]) -> Optional[VoiceMappingResult]:
        """加载音色映射结果"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            return None
        
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 重构VoiceProfile对象
            voice_profiles = {}
            for speaker_id, profile_data in data.get("voice_profiles", {}).items():
                profile = VoiceProfile(
                    speaker_id=profile_data["speaker_id"],
                    voice_characteristics=profile_data["voice_characteristics"],
                    sample_audio_path=Path(profile_data["sample_audio_path"]) if profile_data.get("sample_audio_path") else None,
                    cloned_voice_id=profile_data.get("cloned_voice_id"),
                    similarity_score=profile_data.get("similarity_score", 0.0),
                    language=profile_data.get("language", "zh-CN")
                )
                voice_profiles[speaker_id] = profile
            
            return VoiceMappingResult(
                original_speakers=data.get("original_speakers", []),
                voice_profiles=voice_profiles,
                mapping_quality=data.get("mapping_quality", {})
            )
            
        except Exception as e:
            print(f"警告: 加载音色映射失败: {e}")
            return None
    
    async def close(self):
        """关闭资源"""
        await self.tts_client.close()


async def create_voice_mapping_for_translation(audio_file: Union[str, Path],
                                             diarization_result: SpeakerDiarizationResult,
                                             target_language: str,
                                             config_path: Optional[str] = None) -> VoiceMappingResult:
    """
    便捷函数：为翻译创建音色映射
    
    Args:
        audio_file: 音频文件路径
        diarization_result: 说话人分离结果
        target_language: 目标语言
        config_path: 配置文件路径
        
    Returns:
        音色映射结果
    """
    voice_manager = VoiceCloningManager(config_path)
    
    try:
        mapping = await voice_manager.create_voice_profiles(
            audio_file, diarization_result, target_language
        )
        return mapping
    finally:
        await voice_manager.close()