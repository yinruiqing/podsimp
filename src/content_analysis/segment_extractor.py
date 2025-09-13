"""
内容片段提取器
基于LLM分析结果提取重要的音频片段
"""

import asyncio
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass

from ..audio_processing.transcription import TranscriptionResult, TranscriptionSegment
from ..audio_processing.diarization import SpeakerDiarizationResult, AudioSegmentInfo
from .llm_analyzer import ContentAnalysisResult, SiliconFlowLLMAnalyzer
from ..utils.config import get_config


@dataclass
class ExtractedSegment:
    """提取的音频片段"""
    segment_id: str
    start_time: float
    end_time: float
    text: str
    speaker_id: Optional[str] = None
    importance_score: float = 0.0
    content_type: str = "key_content"
    summary: str = ""
    keywords: List[str] = None
    transition_before: Optional[str] = None  # 前置过渡文本
    transition_after: Optional[str] = None   # 后置过渡文本
    
    def __post_init__(self):
        if self.keywords is None:
            self.keywords = []
    
    @property
    def duration(self) -> float:
        """片段时长"""
        return self.end_time - self.start_time
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "segment_id": self.segment_id,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "text": self.text,
            "speaker_id": self.speaker_id,
            "importance_score": self.importance_score,
            "content_type": self.content_type,
            "summary": self.summary,
            "keywords": self.keywords,
            "transition_before": self.transition_before,
            "transition_after": self.transition_after
        }


@dataclass
class ExtractionResult:
    """提取结果"""
    original_duration: float
    extracted_segments: List[ExtractedSegment]
    total_extracted_duration: float
    compression_ratio: float  # 压缩比例
    summary: Dict[str, str]
    
    @property
    def segment_count(self) -> int:
        """提取的片段数量"""
        return len(self.extracted_segments)
    
    def get_segments_by_importance(self, min_score: float = 0.7) -> List[ExtractedSegment]:
        """根据重要性分数过滤片段"""
        return [seg for seg in self.extracted_segments if seg.importance_score >= min_score]
    
    def get_segments_by_type(self, content_type: str) -> List[ExtractedSegment]:
        """根据内容类型过滤片段"""
        return [seg for seg in self.extracted_segments if seg.content_type == content_type]
    
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "original_duration": self.original_duration,
            "extracted_segments": [seg.to_dict() for seg in self.extracted_segments],
            "total_extracted_duration": self.total_extracted_duration,
            "compression_ratio": self.compression_ratio,
            "segment_count": self.segment_count,
            "summary": self.summary
        }


class ContentSegmentExtractor:
    """内容片段提取器"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.content_config = self.config.content_analysis
        self.llm_analyzer = SiliconFlowLLMAnalyzer(config_path)
    
    async def extract_key_segments(self,
                                 transcription: TranscriptionResult,
                                 diarization: Optional[SpeakerDiarizationResult] = None,
                                 content_analysis: Optional[List[ContentAnalysisResult]] = None) -> ExtractionResult:
        """
        提取关键内容片段
        
        Args:
            transcription: 转录结果
            diarization: 说话人分离结果（可选）
            content_analysis: 内容分析结果（可选）
            
        Returns:
            提取结果
        """
        # 如果没有提供内容分析结果，则进行分析
        if content_analysis is None:
            content_analysis = await self.llm_analyzer.analyze_content_importance(transcription)
        
        # 合并转录和分析结果
        merged_segments = self._merge_transcription_and_analysis(
            transcription, content_analysis, diarization
        )
        
        # 过滤重要片段
        important_segments = self._filter_important_segments(merged_segments)
        
        # 优化片段边界
        optimized_segments = self._optimize_segment_boundaries(important_segments)
        
        # 生成过渡文本
        segments_with_transitions = await self._add_transitions(optimized_segments)
        
        # 计算统计信息
        original_duration = transcription.total_duration or 0
        extracted_duration = sum(seg.duration for seg in segments_with_transitions)
        compression_ratio = extracted_duration / original_duration if original_duration > 0 else 0
        
        # 生成摘要
        summary = await self.llm_analyzer.summarize_content(transcription)
        
        return ExtractionResult(
            original_duration=original_duration,
            extracted_segments=segments_with_transitions,
            total_extracted_duration=extracted_duration,
            compression_ratio=compression_ratio,
            summary=summary
        )
    
    def _merge_transcription_and_analysis(self,
                                        transcription: TranscriptionResult,
                                        content_analysis: List[ContentAnalysisResult],
                                        diarization: Optional[SpeakerDiarizationResult] = None) -> List[ExtractedSegment]:
        """合并转录、分析和说话人分离结果"""
        merged_segments = []
        
        # 创建说话人信息映射
        speaker_map = {}
        if diarization:
            for seg in diarization.segments:
                # 找到重叠的转录片段
                for trans_seg in transcription.segments:
                    if (seg.start_time <= trans_seg.start_time < seg.end_time or
                        seg.start_time < trans_seg.end_time <= seg.end_time):
                        speaker_map[id(trans_seg)] = seg.speaker_id
        
        # 合并信息
        for i, trans_seg in enumerate(transcription.segments):
            # 找到对应的分析结果
            analysis_result = None
            if i < len(content_analysis):
                analysis_result = content_analysis[i]
            else:
                # 创建默认分析结果
                analysis_result = ContentAnalysisResult(
                    segment_id=f"segment_{i}",
                    importance_score=0.5,
                    content_type="key_content",
                    summary=trans_seg.text[:100],
                    keywords=[],
                    reasoning="默认结果"
                )
            
            # 获取说话人信息
            speaker_id = speaker_map.get(id(trans_seg), trans_seg.speaker_id)
            
            extracted_seg = ExtractedSegment(
                segment_id=analysis_result.segment_id,
                start_time=trans_seg.start_time,
                end_time=trans_seg.end_time,
                text=trans_seg.text,
                speaker_id=speaker_id,
                importance_score=analysis_result.importance_score,
                content_type=analysis_result.content_type,
                summary=analysis_result.summary,
                keywords=analysis_result.keywords
            )
            
            merged_segments.append(extracted_seg)
        
        return merged_segments
    
    def _filter_important_segments(self, segments: List[ExtractedSegment]) -> List[ExtractedSegment]:
        """过滤重要片段"""
        important_segments = []
        
        for segment in segments:
            # 基于重要性分数过滤
            if segment.importance_score >= self.content_config.importance_threshold:
                important_segments.append(segment)
            # 过渡性内容也保留一部分
            elif segment.content_type == "transition" and segment.importance_score >= 0.6:
                important_segments.append(segment)
        
        # 确保最小时长
        filtered_segments = []
        for segment in important_segments:
            if segment.duration >= self.config.audio.min_segment_duration:
                filtered_segments.append(segment)
        
        return filtered_segments
    
    def _optimize_segment_boundaries(self, segments: List[ExtractedSegment]) -> List[ExtractedSegment]:
        """优化片段边界，合并相邻的重要片段"""
        if not segments:
            return segments
        
        # 按时间排序
        sorted_segments = sorted(segments, key=lambda x: x.start_time)
        optimized_segments = []
        
        current_segment = sorted_segments[0]
        
        for next_segment in sorted_segments[1:]:
            # 计算间隔
            gap = next_segment.start_time - current_segment.end_time
            
            # 如果间隔很小且是同一说话人，则考虑合并
            should_merge = (
                gap <= 2.0 and  # 间隔小于2秒
                (current_segment.speaker_id == next_segment.speaker_id or 
                 current_segment.speaker_id is None or 
                 next_segment.speaker_id is None) and
                # 都是重要内容
                min(current_segment.importance_score, next_segment.importance_score) >= 0.7
            )
            
            if should_merge:
                # 合并片段
                merged_text = f"{current_segment.text} {next_segment.text}"
                merged_keywords = list(set(current_segment.keywords + next_segment.keywords))
                
                current_segment = ExtractedSegment(
                    segment_id=f"{current_segment.segment_id}+{next_segment.segment_id}",
                    start_time=current_segment.start_time,
                    end_time=next_segment.end_time,
                    text=merged_text,
                    speaker_id=current_segment.speaker_id or next_segment.speaker_id,
                    importance_score=max(current_segment.importance_score, next_segment.importance_score),
                    content_type=current_segment.content_type,
                    summary=f"{current_segment.summary} {next_segment.summary}",
                    keywords=merged_keywords
                )
            else:
                # 保存当前片段，开始新片段
                optimized_segments.append(current_segment)
                current_segment = next_segment
        
        # 添加最后一个片段
        optimized_segments.append(current_segment)
        
        return optimized_segments
    
    async def _add_transitions(self, segments: List[ExtractedSegment]) -> List[ExtractedSegment]:
        """为片段添加过渡文本"""
        if len(segments) <= 1:
            return segments
        
        segments_with_transitions = []
        
        for i, segment in enumerate(segments):
            # 复制片段
            new_segment = ExtractedSegment(
                segment_id=segment.segment_id,
                start_time=segment.start_time,
                end_time=segment.end_time,
                text=segment.text,
                speaker_id=segment.speaker_id,
                importance_score=segment.importance_score,
                content_type=segment.content_type,
                summary=segment.summary,
                keywords=segment.keywords.copy()
            )
            
            # 为中间的片段生成过渡文本
            if 0 < i < len(segments) - 1:
                try:
                    # 生成前置过渡文本
                    if segments[i-1]:
                        prev_text = segments[i-1].text
                        transition_before = await self.llm_analyzer.generate_transition_text(
                            prev_text, segment.text
                        )
                        new_segment.transition_before = transition_before
                    
                    # 生成后置过渡文本
                    if i < len(segments) - 1:
                        next_text = segments[i+1].text
                        transition_after = await self.llm_analyzer.generate_transition_text(
                            segment.text, next_text
                        )
                        new_segment.transition_after = transition_after
                        
                except Exception as e:
                    print(f"警告: 生成过渡文本失败 {segment.segment_id}: {e}")
            
            segments_with_transitions.append(new_segment)
        
        return segments_with_transitions
    
    def get_extraction_statistics(self, result: ExtractionResult) -> Dict[str, any]:
        """获取提取统计信息"""
        stats = {
            "original_duration_minutes": result.original_duration / 60,
            "extracted_duration_minutes": result.total_extracted_duration / 60,
            "compression_ratio": result.compression_ratio,
            "segment_count": result.segment_count,
            "average_segment_duration": result.total_extracted_duration / result.segment_count if result.segment_count > 0 else 0,
            "importance_distribution": {}
        }
        
        # 重要性分布统计
        importance_ranges = [
            (0.9, 1.0, "very_high"),
            (0.8, 0.9, "high"), 
            (0.7, 0.8, "medium_high"),
            (0.6, 0.7, "medium"),
            (0.0, 0.6, "low")
        ]
        
        for min_score, max_score, label in importance_ranges:
            count = sum(1 for seg in result.extracted_segments 
                       if min_score <= seg.importance_score < max_score)
            stats["importance_distribution"][label] = count
        
        # 内容类型分布
        content_types = {}
        for segment in result.extracted_segments:
            content_type = segment.content_type
            if content_type not in content_types:
                content_types[content_type] = 0
            content_types[content_type] += 1
        
        stats["content_type_distribution"] = content_types
        
        return stats
    
    async def close(self):
        """关闭资源"""
        await self.llm_analyzer.close()


async def extract_podcast_highlights(transcription: TranscriptionResult,
                                   diarization: Optional[SpeakerDiarizationResult] = None,
                                   config_path: Optional[str] = None) -> ExtractionResult:
    """
    便捷函数：提取播客精华片段
    
    Args:
        transcription: 转录结果
        diarization: 说话人分离结果（可选）
        config_path: 配置文件路径
        
    Returns:
        提取结果
    """
    extractor = ContentSegmentExtractor(config_path)
    
    try:
        result = await extractor.extract_key_segments(transcription, diarization)
        return result
    finally:
        await extractor.close()