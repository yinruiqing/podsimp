"""
音频组装器
将提取的关键片段与合成的旁白组合成最终的播客精华版
"""

import asyncio
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
import numpy as np
from dataclasses import dataclass

from ..utils.audio_utils import AudioProcessor
from ..audio_processing.synthesis import SynthesisResult, FishAudioTTS, TransitionGenerator
from ..content_analysis.segment_extractor import ExtractedSegment, ExtractionResult
from ..utils.config import get_config


@dataclass
class AudioElement:
    """音频元素"""
    element_type: str  # 'content', 'narration', 'transition', 'opening', 'closing'
    audio_data: np.ndarray
    duration: float
    text: str = ""
    metadata: Dict = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class AssemblyResult:
    """音频组装结果"""
    final_audio: np.ndarray
    sample_rate: int
    total_duration: float
    elements: List[AudioElement]
    statistics: Dict
    
    def save_to_file(self, file_path: Union[str, Path], audio_processor: AudioProcessor):
        """保存最终音频到文件"""
        audio_processor.save_audio(
            self.final_audio, file_path, self.sample_rate, format="mp3"
        )
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "total_duration": self.total_duration,
            "sample_rate": self.sample_rate,
            "element_count": len(self.elements),
            "statistics": self.statistics,
            "elements": [
                {
                    "type": elem.element_type,
                    "duration": elem.duration,
                    "text": elem.text,
                    "metadata": elem.metadata
                }
                for elem in self.elements
            ]
        }


class PodcastAssembler:
    """播客音频组装器"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        self.tts_client = FishAudioTTS(config_path)
        self.transition_generator = TransitionGenerator(self.tts_client)
        
        # 组装配置
        self.fade_duration = self.config.output.fade_duration
        self.silence_duration = self.config.output.silence_duration
    
    async def assemble_podcast(self, 
                             original_audio_file: Union[str, Path],
                             extraction_result: ExtractionResult,
                             include_narration: bool = True,
                             voice_id: Optional[str] = None) -> AssemblyResult:
        """
        组装播客精华版
        
        Args:
            original_audio_file: 原始音频文件
            extraction_result: 内容提取结果
            include_narration: 是否包含旁白
            voice_id: 旁白声音ID
            
        Returns:
            组装结果
        """
        # 加载原始音频
        original_audio, sample_rate = self.audio_processor.load_audio(original_audio_file)
        
        # 创建音频元素列表
        audio_elements = []
        
        # 1. 添加开场旁白
        if include_narration and extraction_result.summary:
            opening_element = await self._create_opening_narration(
                extraction_result, voice_id
            )
            audio_elements.append(opening_element)
        
        # 2. 处理提取的内容片段
        content_elements = await self._process_content_segments(
            original_audio, sample_rate, extraction_result.extracted_segments, 
            include_narration, voice_id
        )
        audio_elements.extend(content_elements)
        
        # 3. 添加结尾旁白
        if include_narration:
            closing_element = await self._create_closing_narration(
                extraction_result, voice_id
            )
            audio_elements.append(closing_element)
        
        # 4. 组装最终音频
        final_audio = self._assemble_audio_elements(audio_elements)
        
        # 5. 后处理
        final_audio = self._post_process_audio(final_audio)
        
        # 6. 生成统计信息
        statistics = self._generate_statistics(audio_elements, extraction_result)
        
        return AssemblyResult(
            final_audio=final_audio,
            sample_rate=sample_rate,
            total_duration=len(final_audio) / sample_rate,
            elements=audio_elements,
            statistics=statistics
        )
    
    async def _create_opening_narration(self, 
                                      extraction_result: ExtractionResult,
                                      voice_id: Optional[str] = None) -> AudioElement:
        """创建开场旁白"""
        summary_text = extraction_result.summary.get("one_sentence", "播客精华内容")
        
        opening_audio = await self.transition_generator.create_opening_narration(
            summary_text, extraction_result.original_duration, voice_id
        )
        
        return AudioElement(
            element_type="opening",
            audio_data=opening_audio.audio_data,
            duration=opening_audio.duration,
            text=opening_audio.text,
            metadata={"voice_id": opening_audio.voice_id}
        )
    
    async def _create_closing_narration(self,
                                      extraction_result: ExtractionResult,
                                      voice_id: Optional[str] = None) -> AudioElement:
        """创建结尾旁白"""
        closing_audio = await self.transition_generator.create_closing_narration(
            extraction_result.compression_ratio, voice_id
        )
        
        return AudioElement(
            element_type="closing",
            audio_data=closing_audio.audio_data,
            duration=closing_audio.duration,
            text=closing_audio.text,
            metadata={"voice_id": closing_audio.voice_id}
        )
    
    async def _process_content_segments(self,
                                      original_audio: np.ndarray,
                                      sample_rate: int,
                                      segments: List[ExtractedSegment],
                                      include_narration: bool = True,
                                      voice_id: Optional[str] = None) -> List[AudioElement]:
        """处理内容片段"""
        elements = []
        
        for i, segment in enumerate(segments):
            # 1. 提取原始音频片段
            segment_audio = self.audio_processor.extract_segment(
                original_audio, segment.start_time, segment.end_time, sample_rate
            )
            
            if len(segment_audio) == 0:
                continue
            
            # 2. 添加前置过渡（如果有）
            if include_narration and segment.transition_before:
                transition_audio = await self.tts_client.synthesize_text(
                    segment.transition_before, voice_id, speed=0.9
                )
                
                transition_element = AudioElement(
                    element_type="transition",
                    audio_data=transition_audio.audio_data,
                    duration=transition_audio.duration,
                    text=transition_audio.text,
                    metadata={
                        "segment_id": segment.segment_id,
                        "position": "before",
                        "voice_id": voice_id
                    }
                )
                elements.append(transition_element)
            
            # 3. 添加内容片段
            content_element = AudioElement(
                element_type="content",
                audio_data=segment_audio,
                duration=segment.duration,
                text=segment.text,
                metadata={
                    "segment_id": segment.segment_id,
                    "speaker_id": segment.speaker_id,
                    "importance_score": segment.importance_score,
                    "content_type": segment.content_type,
                    "keywords": segment.keywords
                }
            )
            elements.append(content_element)
            
            # 4. 添加后置过渡（如果有且不是最后一个）
            if (include_narration and segment.transition_after and 
                i < len(segments) - 1):
                
                transition_audio = await self.tts_client.synthesize_text(
                    segment.transition_after, voice_id, speed=0.9
                )
                
                transition_element = AudioElement(
                    element_type="transition",
                    audio_data=transition_audio.audio_data,
                    duration=transition_audio.duration,
                    text=transition_audio.text,
                    metadata={
                        "segment_id": segment.segment_id,
                        "position": "after",
                        "voice_id": voice_id
                    }
                )
                elements.append(transition_element)
        
        return elements
    
    def _assemble_audio_elements(self, elements: List[AudioElement]) -> np.ndarray:
        """组装音频元素"""
        if not elements:
            return np.array([], dtype=np.float32)
        
        combined_segments = []
        
        for i, element in enumerate(elements):
            if len(element.audio_data) == 0:
                continue
            
            # 应用音频处理
            processed_audio = self._process_audio_element(element)
            
            combined_segments.append(processed_audio)
            
            # 在元素间添加短暂静音（除了最后一个）
            if i < len(elements) - 1:
                silence_duration = self._get_silence_duration(
                    elements[i], elements[i + 1]
                )
                if silence_duration > 0:
                    silence_samples = int(silence_duration * self.config.audio.sample_rate)
                    silence = np.zeros(silence_samples, dtype=np.float32)
                    combined_segments.append((silence, 1.0))
        
        # 使用音频工具组合片段
        if combined_segments:
            return self.audio_processor.combine_segments(
                combined_segments,
                self.config.audio.sample_rate,
                fade_duration=self.fade_duration,
                silence_duration=0  # 已经手动添加了静音
            )
        else:
            return np.array([], dtype=np.float32)
    
    def _process_audio_element(self, element: AudioElement) -> np.ndarray:
        """处理单个音频元素"""
        audio = element.audio_data.copy()
        
        # 标准化音频
        audio = self.audio_processor.normalize_audio(audio)
        
        # 根据元素类型应用不同的处理
        if element.element_type == "narration":
            # 旁白音频稍微降低音量
            audio *= 0.9
        elif element.element_type == "transition":
            # 过渡音频音量更低
            audio *= 0.8
        elif element.element_type == "content":
            # 内容音频保持原音量
            pass
        
        # 应用淡入淡出
        fade_samples = int(self.fade_duration * self.config.audio.sample_rate)
        if len(audio) > 2 * fade_samples:
            # 淡入
            fade_in = np.linspace(0, 1, fade_samples)
            audio[:fade_samples] *= fade_in
            
            # 淡出
            fade_out = np.linspace(1, 0, fade_samples)
            audio[-fade_samples:] *= fade_out
        
        return audio
    
    def _get_silence_duration(self, current_element: AudioElement, 
                            next_element: AudioElement) -> float:
        """获取两个元素间的静音时长"""
        # 根据元素类型决定静音时长
        type_combinations = {
            ("opening", "content"): 0.5,
            ("content", "content"): 0.3,
            ("content", "transition"): 0.2,
            ("transition", "content"): 0.2,
            ("content", "closing"): 0.5,
            ("narration", "content"): 0.3,
            ("content", "narration"): 0.3,
        }
        
        key = (current_element.element_type, next_element.element_type)
        return type_combinations.get(key, self.silence_duration)
    
    def _post_process_audio(self, audio: np.ndarray) -> np.ndarray:
        """后处理音频"""
        if len(audio) == 0:
            return audio
        
        # 最终标准化
        audio = self.audio_processor.normalize_audio(audio)
        
        # 添加整体淡入淡出
        fade_samples = int(2.0 * self.config.audio.sample_rate)  # 2秒淡入淡出
        if len(audio) > 2 * fade_samples:
            # 开头淡入
            fade_in = np.linspace(0, 1, fade_samples)
            audio[:fade_samples] *= fade_in
            
            # 结尾淡出
            fade_out = np.linspace(1, 0, fade_samples)
            audio[-fade_samples:] *= fade_out
        
        return audio
    
    def _generate_statistics(self, elements: List[AudioElement],
                           extraction_result: ExtractionResult) -> Dict:
        """生成统计信息"""
        stats = {
            "total_elements": len(elements),
            "content_segments": sum(1 for e in elements if e.element_type == "content"),
            "narration_segments": sum(1 for e in elements if e.element_type in ["opening", "closing", "narration"]),
            "transition_segments": sum(1 for e in elements if e.element_type == "transition"),
            "total_content_duration": sum(e.duration for e in elements if e.element_type == "content"),
            "total_narration_duration": sum(e.duration for e in elements if e.element_type != "content"),
            "original_duration": extraction_result.original_duration,
            "compression_ratio": extraction_result.compression_ratio,
            "time_saved_minutes": (extraction_result.original_duration - 
                                 sum(e.duration for e in elements)) / 60
        }
        
        return stats
    
    async def create_chapters(self, elements: List[AudioElement]) -> List[Dict]:
        """创建章节信息"""
        chapters = []
        current_time = 0.0
        chapter_index = 1
        
        for element in elements:
            if element.element_type == "content":
                chapter = {
                    "index": chapter_index,
                    "start_time": current_time,
                    "end_time": current_time + element.duration,
                    "title": element.metadata.get("summary", f"第{chapter_index}段")[:50],
                    "keywords": element.metadata.get("keywords", []),
                    "importance_score": element.metadata.get("importance_score", 0.0)
                }
                chapters.append(chapter)
                chapter_index += 1
            
            current_time += element.duration
        
        return chapters
    
    async def close(self):
        """关闭资源"""
        await self.tts_client.close()


async def assemble_podcast_highlights(original_audio_file: Union[str, Path],
                                    extraction_result: ExtractionResult,
                                    output_file: Union[str, Path],
                                    include_narration: bool = True,
                                    voice_id: Optional[str] = None,
                                    config_path: Optional[str] = None) -> AssemblyResult:
    """
    便捷函数：组装播客精华版
    
    Args:
        original_audio_file: 原始音频文件
        extraction_result: 内容提取结果
        output_file: 输出文件路径
        include_narration: 是否包含旁白
        voice_id: 旁白声音ID
        config_path: 配置文件路径
        
    Returns:
        组装结果
    """
    assembler = PodcastAssembler(config_path)
    
    try:
        # 组装音频
        result = await assembler.assemble_podcast(
            original_audio_file, extraction_result, include_narration, voice_id
        )
        
        # 保存到文件
        result.save_to_file(output_file, assembler.audio_processor)
        
        # 生成章节信息
        chapters = await assembler.create_chapters(result.elements)
        result.statistics["chapters"] = chapters
        
        return result
        
    finally:
        await assembler.close()


class TranslatedPodcastAssembler:
    """翻译版播客组装器
    
    专门处理翻译后的内容，使用音色映射进行语音合成
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.config_path = config_path
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        
    async def assemble_translated_podcast(self, original_audio: Union[str, Path],
                                        extraction_result: ExtractionResult,
                                        translation_result,
                                        voice_mapping,
                                        output_file: Union[str, Path],
                                        target_language: str = "EN",
                                        enable_narration: bool = True) -> AssemblyResult:
        """
        组装翻译后的播客
        
        Args:
            original_audio: 原始音频文件
            extraction_result: 内容提取结果
            translation_result: 翻译结果
            voice_mapping: 音色映射结果
            output_file: 输出文件
            target_language: 目标语言
            enable_narration: 是否启用旁白
            
        Returns:
            组装结果
        """
        from ..audio_processing.voice_cloning import VoiceCloningManager
        
        # 加载原始音频
        original_audio_data, sample_rate = self.audio_processor.load_audio(original_audio)
        
        # 初始化音色克隆管理器
        voice_manager = VoiceCloningManager(self.config_path)
        
        elements = []
        
        try:
            # 为每个翻译片段生成合成语音
            for i, translation_segment in enumerate(translation_result.segments):
                # 找到对应的原始片段
                original_segment = None
                for seg in extraction_result.extracted_segments:
                    if seg.segment_id == translation_segment.segment_id:
                        original_segment = seg
                        break
                
                if not original_segment:
                    continue
                
                # 使用音色映射合成翻译后的语音
                synthesis_result = await voice_manager.synthesize_with_cloned_voice(
                    text=translation_segment.translated_text,
                    speaker_id=translation_segment.speaker_id,
                    voice_mapping=voice_mapping,
                    target_language=target_language
                )
                
                if synthesis_result and synthesis_result.audio_data is not None:
                    # 添加翻译后的语音片段
                    element = AudioElement(
                        element_type="translated_content",
                        audio_data=synthesis_result.audio_data,
                        duration=len(synthesis_result.audio_data) / sample_rate,
                        text=translation_segment.translated_text,
                        metadata={
                            "original_text": translation_segment.original_text,
                            "speaker_id": translation_segment.speaker_id,
                            "importance_score": original_segment.importance_score,
                            "voice_similarity": voice_mapping.mapping_quality.get(
                                translation_segment.speaker_id, 0.0)
                        }
                    )
                    elements.append(element)
                    
                    # 添加过渡旁白（如果启用且存在）
                    if (enable_narration and 
                        hasattr(translation_segment, 'metadata') and
                        translation_segment.metadata and
                        'transition_after' in translation_segment.metadata):
                        
                        transition_text = translation_segment.metadata['transition_after']
                        if transition_text.strip():
                            # 使用中性旁白声音合成过渡文本
                            narrator_voice = self._get_narrator_voice_for_language(target_language)
                            
                            transition_synthesis = await voice_manager.tts_client.synthesize_text(
                                text=transition_text,
                                voice_id=narrator_voice
                            )
                            
                            if transition_synthesis and transition_synthesis.audio_data is not None:
                                transition_element = AudioElement(
                                    element_type="translated_narration",
                                    audio_data=transition_synthesis.audio_data,
                                    duration=len(transition_synthesis.audio_data) / sample_rate,
                                    text=transition_text,
                                    metadata={"narrator_voice": narrator_voice}
                                )
                                elements.append(transition_element)
            
            # 组合所有音频元素
            final_audio = self._combine_audio_elements(elements, sample_rate)
            
            # 计算统计信息
            total_duration = len(final_audio) / sample_rate
            original_duration = extraction_result.original_duration
            
            statistics = {
                "total_elements": len(elements),
                "translated_segments": len([e for e in elements if e.element_type == "translated_content"]),
                "narration_segments": len([e for e in elements if e.element_type == "translated_narration"]),
                "compression_ratio": (original_duration - total_duration) / original_duration if original_duration > 0 else 0,
                "time_saved_minutes": (original_duration - total_duration) / 60,
                "target_language": target_language,
                "voice_mapping_quality": {
                    speaker_id: voice_mapping.mapping_quality.get(speaker_id, 0.0)
                    for speaker_id in voice_mapping.original_speakers
                }
            }
            
            result = AssemblyResult(
                final_audio=final_audio,
                sample_rate=sample_rate,
                total_duration=total_duration,
                elements=elements,
                statistics=statistics
            )
            
            return result
            
        finally:
            await voice_manager.close()
    
    def _get_narrator_voice_for_language(self, language: str) -> str:
        """获取指定语言的旁白声音"""
        voice_mapping = {
            "EN": "narrator_neutral",
            "DE": "german_neutral", 
            "FR": "french_neutral",
            "ES": "spanish_neutral",
            "IT": "italian_neutral",
            "JA": "japanese_neutral",
            "KO": "korean_neutral"
        }
        return voice_mapping.get(language, "narrator_neutral")
    
    def _combine_audio_elements(self, elements: List[AudioElement], sample_rate: int) -> np.ndarray:
        """组合音频元素"""
        if not elements:
            return np.array([])
        
        # 添加片段间的静音
        silence_duration = self.config.output.silence_duration
        silence_samples = int(silence_duration * sample_rate)
        silence = np.zeros(silence_samples)
        
        combined_audio = []
        
        for i, element in enumerate(elements):
            # 应用淡入淡出
            fade_duration = min(self.config.output.fade_duration, element.duration / 4)
            faded_audio = self.audio_processor.apply_fade(
                element.audio_data, fade_duration, sample_rate
            )
            combined_audio.append(faded_audio)
            
            # 添加片段间静音（除了最后一个片段）
            if i < len(elements) - 1:
                combined_audio.append(silence)
        
        return np.concatenate(combined_audio) if combined_audio else np.array([])
    
    async def close(self):
        """清理资源"""
        pass