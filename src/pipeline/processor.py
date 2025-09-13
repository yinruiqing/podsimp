"""
主处理管道
整合所有功能模块，提供完整的播客处理流程
"""

import asyncio
import json
from pathlib import Path
from typing import Dict, List, Optional, Union, Callable
from dataclasses import dataclass, asdict
import time

from ..utils.config import get_config
from ..utils.audio_utils import AudioProcessor
from ..audio_processing.diarization import SpeakerDiarizer, analyze_speakers_in_audio
from ..audio_processing.transcription import AlibabaCloudASR, transcribe_with_speakers, ASRManager
from ..content_analysis.llm_analyzer import SiliconFlowLLMAnalyzer, analyze_podcast_content
from ..content_analysis.segment_extractor import ContentSegmentExtractor, extract_podcast_highlights
from ..content_analysis.translator import TranslationManager, translate_extracted_content
from ..audio_processing.voice_cloning import VoiceCloningManager, create_voice_mapping_for_translation
from ..pipeline.assembler import PodcastAssembler, assemble_podcast_highlights


@dataclass
class ProcessingOptions:
    """处理选项"""
    # 输入输出
    input_file: Union[str, Path]
    output_file: Union[str, Path]
    
    # 功能开关
    enable_diarization: bool = True
    enable_transcription: bool = True
    enable_content_analysis: bool = True
    enable_narration: bool = True
    enable_translation: bool = False  # 是否启用翻译
    
    # 参数配置
    language: str = "zh-CN"
    voice_id: Optional[str] = None
    min_importance_score: float = 0.7
    
    # ASR配置
    asr_type: str = "alibaba"  # ASR类型：alibaba 或 paraformer
    
    # 翻译相关配置
    target_language: Optional[str] = None  # 目标翻译语言
    preserve_original_voices: bool = True  # 是否保持原始音色
    translation_service: str = "deepl"  # 翻译服务类型：deepl 或 siliconflow
    
    # 输出格式
    output_format: str = "mp3"
    save_intermediate: bool = False  # 是否保存中间结果
    
    def __post_init__(self):
        self.input_file = Path(self.input_file)
        self.output_file = Path(self.output_file)


@dataclass
class ProcessingProgress:
    """处理进度"""
    stage: str  # 当前阶段
    progress: float  # 0-1之间的进度
    message: str  # 状态消息
    estimated_remaining: Optional[float] = None  # 预估剩余时间（秒）
    
    def to_dict(self) -> Dict:
        return asdict(self)


@dataclass 
class ProcessingResult:
    """处理结果"""
    success: bool
    output_file: Optional[Path] = None
    statistics: Optional[Dict] = None
    processing_time: Optional[float] = None
    error_message: Optional[str] = None
    intermediate_results: Optional[Dict] = None
    
    def to_dict(self) -> Dict:
        result = asdict(self)
        if result.get("output_file"):
            result["output_file"] = str(result["output_file"])
        return result
    
    def save_report(self, report_file: Union[str, Path]):
        """保存处理报告"""
        report_file = Path(report_file)
        report_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)


class PodcastProcessor:
    """播客处理器"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.config_path = config_path
        
        # 初始化组件
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        self.progress_callback: Optional[Callable[[ProcessingProgress], None]] = None
        
        # 处理阶段定义
        self.stages = [
            ("validation", "验证输入文件", 0.04),
            ("diarization", "说话人分离", 0.15),
            ("transcription", "语音转文字", 0.20),
            ("analysis", "内容分析", 0.15),
            ("extraction", "片段提取", 0.12),
            ("translation", "内容翻译", 0.12),  # 新增翻译阶段
            ("voice_mapping", "音色映射", 0.12),  # 新增音色映射阶段
            ("assembly", "音频组装", 0.10)
        ]
        
    def set_progress_callback(self, callback: Callable[[ProcessingProgress], None]):
        """设置进度回调函数"""
        self.progress_callback = callback
    
    def _update_progress(self, stage: str, progress: float, message: str, 
                        estimated_remaining: Optional[float] = None):
        """更新进度"""
        if self.progress_callback:
            progress_info = ProcessingProgress(
                stage=stage,
                progress=progress,
                message=message,
                estimated_remaining=estimated_remaining
            )
            self.progress_callback(progress_info)
    
    async def process_podcast(self, options: ProcessingOptions) -> ProcessingResult:
        """
        处理播客文件
        
        Args:
            options: 处理选项
            
        Returns:
            处理结果
        """
        start_time = time.time()
        intermediate_results = {}
        
        try:
            # 阶段1: 验证输入
            self._update_progress("validation", 0.0, "验证输入文件...")
            await self._validate_input(options)
            self._update_progress("validation", 1.0, "输入验证完成")
            
            # 阶段2: 说话人分离
            diarization_result = None
            if options.enable_diarization:
                self._update_progress("diarization", 0.0, "开始说话人分离...")
                diarization_result = await self._perform_diarization(options)
                intermediate_results["diarization"] = diarization_result.to_dict()
                self._update_progress("diarization", 1.0, f"说话人分离完成，识别出{len(diarization_result.speakers)}个说话人")
            
            # 阶段3: 语音转文字
            transcription_result = None
            if options.enable_transcription:
                self._update_progress("transcription", 0.0, "开始语音识别...")
                transcription_result = await self._perform_transcription(
                    options, diarization_result
                )
                intermediate_results["transcription"] = transcription_result.to_dict()
                self._update_progress("transcription", 1.0, f"语音识别完成，转录{len(transcription_result.segments)}个片段")
            
            # 阶段4: 内容分析
            content_analysis = None
            if options.enable_content_analysis and transcription_result:
                self._update_progress("analysis", 0.0, "开始内容分析...")
                content_analysis, summary = await self._perform_content_analysis(transcription_result)
                intermediate_results["content_analysis"] = [result.__dict__ for result in content_analysis]
                intermediate_results["summary"] = summary
                self._update_progress("analysis", 1.0, f"内容分析完成，识别{len(content_analysis)}个内容片段")
            
            # 阶段5: 片段提取
            extraction_result = None
            if transcription_result:
                self._update_progress("extraction", 0.0, "开始提取关键片段...")
                extraction_result = await self._perform_extraction(
                    transcription_result, diarization_result, content_analysis
                )
                intermediate_results["extraction"] = extraction_result.to_dict()
                self._update_progress("extraction", 1.0, 
                                    f"片段提取完成，提取{len(extraction_result.extracted_segments)}个关键片段")
            
            # 阶段6: 翻译处理（如果启用）
            translation_result = None
            voice_mapping = None
            if options.enable_translation and options.target_language and extraction_result:
                self._update_progress("translation", 0.0, "开始翻译内容...")
                translation_result = await self._perform_translation(
                    extraction_result, options.target_language, options.language,
                    options.translation_service
                )
                intermediate_results["translation"] = translation_result.to_dict()
                self._update_progress("translation", 1.0, 
                                    f"翻译完成，翻译{len(translation_result.segments)}个片段")
                
                # 阶段7: 音色映射（如果启用翻译和音色保持）
                if options.preserve_original_voices and diarization_result:
                    self._update_progress("voice_mapping", 0.0, "开始音色分析和映射...")
                    voice_mapping = await self._perform_voice_mapping(
                        options, diarization_result, options.target_language
                    )
                    intermediate_results["voice_mapping"] = voice_mapping.to_dict()
                    self._update_progress("voice_mapping", 1.0, 
                                        f"音色映射完成，映射{len(voice_mapping.original_speakers)}个说话人")
            
            # 阶段8: 音频组装
            final_segments = translation_result.segments if translation_result else extraction_result.extracted_segments
            if final_segments:
                self._update_progress("assembly", 0.0, "开始组装最终音频...")
                assembly_result = await self._perform_assembly(
                    options, extraction_result, translation_result, voice_mapping
                )
                intermediate_results["assembly"] = assembly_result.to_dict()
                self._update_progress("assembly", 1.0, 
                                    f"音频组装完成，最终时长{assembly_result.total_duration/60:.1f}分钟")
                
                # 保存中间结果
                if options.save_intermediate:
                    await self._save_intermediate_results(options, intermediate_results)
                
                # 生成统计信息
                statistics = self._generate_final_statistics(
                    intermediate_results, assembly_result, time.time() - start_time
                )
                
                return ProcessingResult(
                    success=True,
                    output_file=options.output_file,
                    statistics=statistics,
                    processing_time=time.time() - start_time,
                    intermediate_results=intermediate_results if options.save_intermediate else None
                )
            else:
                raise RuntimeError("无法提取有效内容片段")
                
        except Exception as e:
            error_msg = f"处理失败: {str(e)}"
            self._update_progress("error", 0.0, error_msg)
            
            return ProcessingResult(
                success=False,
                error_message=error_msg,
                processing_time=time.time() - start_time,
                intermediate_results=intermediate_results if options.save_intermediate else None
            )
    
    async def _validate_input(self, options: ProcessingOptions):
        """验证输入"""
        if not options.input_file.exists():
            raise FileNotFoundError(f"输入文件不存在: {options.input_file}")
        
        # 检查音频文件信息
        try:
            audio_info = self.audio_processor.get_audio_info(options.input_file)
            if audio_info["duration"] < 10:  # 至少10秒
                raise ValueError("音频文件太短，至少需要10秒")
            if audio_info["duration"] > 4 * 3600:  # 最多4小时
                raise ValueError("音频文件太长，最多支持4小时")
        except Exception as e:
            raise ValueError(f"音频文件格式错误: {e}")
        
        # 创建输出目录
        options.output_file.parent.mkdir(parents=True, exist_ok=True)
    
    async def _perform_diarization(self, options: ProcessingOptions):
        """执行说话人分离"""
        return analyze_speakers_in_audio(options.input_file, self.config_path)
    
    async def _perform_transcription(self, options: ProcessingOptions, diarization_result):
        """执行语音转文字"""
        # 创建ASR管理器
        asr_manager = ASRManager(self.config_path, options.asr_type)
        
        if diarization_result:
            # 带说话人分离的转录
            segment_results = asr_manager.transcribe_segments(
                options.input_file,
                diarization_result.segments,
                options.language
            )
            
            # 合并所有片段的转录结果
            all_segments = []
            for result in segment_results:
                all_segments.extend(result.segments)
            
            # 按时间排序
            all_segments.sort(key=lambda x: x.start_time)
            
            # 计算总时长
            total_duration = max(seg.end_time for seg in all_segments) if all_segments else 0
            
            from ..audio_processing.transcription import TranscriptionResult
            return TranscriptionResult(all_segments, options.language, total_duration)
        else:
            # 直接转录整个文件
            return asr_manager.transcribe_audio(options.input_file, options.language)
    
    async def _perform_content_analysis(self, transcription_result):
        """执行内容分析"""
        return await analyze_podcast_content(transcription_result, self.config_path)
    
    async def _perform_extraction(self, transcription_result, diarization_result, content_analysis):
        """执行片段提取"""
        extractor = ContentSegmentExtractor(self.config_path)
        try:
            return await extractor.extract_key_segments(
                transcription_result, diarization_result, content_analysis
            )
        finally:
            await extractor.close()
    
    async def _perform_assembly(self, options: ProcessingOptions, extraction_result, 
                               translation_result=None, voice_mapping=None):
        """执行音频组装"""
        # 如果有翻译结果，使用翻译后的内容组装
        if translation_result and voice_mapping:
            # 使用翻译结果和音色映射组装音频
            return await self._assemble_translated_podcast(
                options, extraction_result, translation_result, voice_mapping
            )
        else:
            # 标准组装流程
            return await assemble_podcast_highlights(
                options.input_file,
                extraction_result,
                options.output_file,
                options.enable_narration,
                options.voice_id,
                self.config_path
            )
    
    async def _save_intermediate_results(self, options: ProcessingOptions, intermediate_results: Dict):
        """保存中间结果"""
        # 创建中间结果目录
        intermediate_dir = options.output_file.parent / f"{options.output_file.stem}_intermediate"
        intermediate_dir.mkdir(exist_ok=True)
        
        # 保存JSON结果
        json_file = intermediate_dir / "results.json"
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(intermediate_results, f, ensure_ascii=False, indent=2)
        
        # 保存转录文本
        if "transcription" in intermediate_results:
            transcript_file = intermediate_dir / "transcript.txt"
            with open(transcript_file, 'w', encoding='utf-8') as f:
                transcription = intermediate_results["transcription"]
                f.write(transcription.get("full_text", ""))
        
        # 保存摘要
        if "summary" in intermediate_results:
            summary_file = intermediate_dir / "summary.txt"
            with open(summary_file, 'w', encoding='utf-8') as f:
                summary = intermediate_results["summary"]
                f.write(f"一句话摘要: {summary.get('one_sentence', '')}\n\n")
                f.write(f"核心观点: {summary.get('key_points', '')}\n\n")
                f.write(f"详细摘要: {summary.get('detailed', '')}\n\n")
                f.write(f"标签: {', '.join(summary.get('tags', []))}\n")
    
    def _generate_final_statistics(self, intermediate_results: Dict, 
                                 assembly_result, processing_time: float) -> Dict:
        """生成最终统计信息"""
        stats = {
            "processing_time_seconds": processing_time,
            "processing_time_minutes": processing_time / 60,
            "original_duration": intermediate_results.get("extraction", {}).get("original_duration", 0),
            "final_duration": assembly_result.total_duration,
            "compression_ratio": assembly_result.statistics.get("compression_ratio", 0),
            "time_saved_minutes": assembly_result.statistics.get("time_saved_minutes", 0),
            "segments_extracted": len(assembly_result.elements),
            "speakers_detected": len(intermediate_results.get("diarization", {}).get("speakers", [])),
        }
        
        # 合并其他统计信息
        if assembly_result.statistics:
            stats.update(assembly_result.statistics)
        
        return stats
    
    async def _perform_translation(self, extraction_result, target_language: str, 
                                 source_language: str = "zh-CN",
                                 translation_service: str = "deepl"):
        """执行内容翻译"""
        translator = TranslationManager(self.config_path, translation_service)
        try:
            return await translator.translate_extracted_segments(
                extraction_result.extracted_segments, 
                target_language, 
                source_language
            )
        finally:
            await translator.close()
    
    async def _perform_voice_mapping(self, options: ProcessingOptions, 
                                   diarization_result, target_language: str):
        """执行音色映射"""
        voice_manager = VoiceCloningManager(self.config_path)
        try:
            return await voice_manager.create_voice_profiles(
                options.input_file,
                diarization_result,
                target_language
            )
        finally:
            await voice_manager.close()
    
    async def _assemble_translated_podcast(self, options: ProcessingOptions,
                                         extraction_result, translation_result, 
                                         voice_mapping):
        """组装翻译后的播客"""
        from ..pipeline.assembler import TranslatedPodcastAssembler
        
        assembler = TranslatedPodcastAssembler(self.config_path)
        try:
            return await assembler.assemble_translated_podcast(
                original_audio=options.input_file,
                extraction_result=extraction_result,
                translation_result=translation_result,
                voice_mapping=voice_mapping,
                output_file=options.output_file,
                target_language=options.target_language,
                enable_narration=options.enable_narration
            )
        finally:
            await assembler.close()
    
    async def process_batch(self, input_files: List[Union[str, Path]],
                          output_dir: Union[str, Path],
                          base_options: ProcessingOptions) -> List[ProcessingResult]:
        """批量处理多个文件"""
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        results = []
        
        for i, input_file in enumerate(input_files):
            input_path = Path(input_file)
            output_file = output_dir / f"{input_path.stem}_simplified{input_path.suffix}"
            
            # 创建处理选项
            options = ProcessingOptions(
                input_file=input_path,
                output_file=output_file,
                enable_diarization=base_options.enable_diarization,
                enable_transcription=base_options.enable_transcription,
                enable_content_analysis=base_options.enable_content_analysis,
                enable_narration=base_options.enable_narration,
                enable_translation=base_options.enable_translation,
                language=base_options.language,
                voice_id=base_options.voice_id,
                min_importance_score=base_options.min_importance_score,
                asr_type=base_options.asr_type,
                target_language=base_options.target_language,
                preserve_original_voices=base_options.preserve_original_voices,
                translation_service=base_options.translation_service,
                output_format=base_options.output_format,
                save_intermediate=base_options.save_intermediate
            )
            
            try:
                self._update_progress(
                    "batch", i / len(input_files), 
                    f"处理文件 {i+1}/{len(input_files)}: {input_path.name}"
                )
                
                result = await self.process_podcast(options)
                results.append(result)
                
            except Exception as e:
                error_result = ProcessingResult(
                    success=False,
                    error_message=f"处理文件 {input_file} 失败: {e}"
                )
                results.append(error_result)
        
        return results
    
    def get_processing_estimate(self, input_file: Union[str, Path]) -> Dict[str, float]:
        """估算处理时间"""
        try:
            audio_info = self.audio_processor.get_audio_info(input_file)
            duration_minutes = audio_info["duration"] / 60
            
            # 基于经验的时间估算（分钟）
            estimates = {
                "diarization": duration_minutes * 0.5,
                "transcription": duration_minutes * 1.0, 
                "content_analysis": duration_minutes * 0.3,
                "extraction": duration_minutes * 0.1,
                "assembly": duration_minutes * 0.2,
                "total": duration_minutes * 2.1  # 总计约为音频时长的2.1倍
            }
            
            return estimates
            
        except Exception:
            return {"total": 10.0}  # 默认估算10分钟


async def process_podcast_file(input_file: Union[str, Path],
                             output_file: Union[str, Path],
                             config_path: Optional[str] = None,
                             progress_callback: Optional[Callable] = None,
                             **kwargs) -> ProcessingResult:
    """
    便捷函数：处理单个播客文件
    
    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径
        config_path: 配置文件路径
        progress_callback: 进度回调函数
        **kwargs: 其他选项参数
        
    Returns:
        处理结果
    """
    processor = PodcastProcessor(config_path)
    
    if progress_callback:
        processor.set_progress_callback(progress_callback)
    
    options = ProcessingOptions(
        input_file=input_file,
        output_file=output_file,
        **kwargs
    )
    
    return await processor.process_podcast(options)