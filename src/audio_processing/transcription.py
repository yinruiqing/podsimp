"""
语音识别集成模块
提供阿里云在线ASR和Paraformer离线ASR功能
"""

import json
import time
import base64
import hmac
import hashlib
import uuid
import asyncio
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
import requests
import aiohttp
import numpy as np
from urllib.parse import urlencode

from ..utils.audio_utils import AudioProcessor, AudioSegmentInfo
from ..utils.config import get_config

# Paraformer 相关导入
try:
    from modelscope.pipelines import pipeline
    from modelscope.utils.constant import Tasks
    PARAFORMER_AVAILABLE = True
except ImportError:
    PARAFORMER_AVAILABLE = False


class TranscriptionSegment:
    """转录片段"""
    
    def __init__(self, text: str, start_time: float, end_time: float,
                 speaker_id: Optional[str] = None):
        self.text = text
        self.start_time = start_time
        self.end_time = end_time
        self.speaker_id = speaker_id
        self.duration = end_time - start_time
    
    def __repr__(self):
        return f"TranscriptionSegment({self.start_time:.2f}-{self.end_time:.2f}s: '{self.text[:50]}...')"


class TranscriptionResult:
    """完整转录结果"""
    
    def __init__(self, segments: List[TranscriptionSegment], 
                 language: Optional[str] = None,
                 total_duration: Optional[float] = None):
        self.segments = segments
        self.language = language
        self.total_duration = total_duration
    
    def get_full_text(self, include_timestamps: bool = False) -> str:
        """获取完整文本"""
        if include_timestamps:
            lines = []
            for seg in self.segments:
                timestamp = f"[{seg.start_time:.2f}-{seg.end_time:.2f}]"
                speaker_prefix = f"{seg.speaker_id}: " if seg.speaker_id else ""
                lines.append(f"{timestamp} {speaker_prefix}{seg.text}")
            return "\n".join(lines)
        else:
            return " ".join(seg.text for seg in self.segments)
    
    def get_segments_by_speaker(self, speaker_id: str) -> List[TranscriptionSegment]:
        """获取指定说话人的所有转录片段"""
        return [seg for seg in self.segments if seg.speaker_id == speaker_id]
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            "segments": [
                {
                    "text": seg.text,
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "speaker_id": seg.speaker_id
                }
                for seg in self.segments
            ],
            "language": self.language,
            "total_duration": self.total_duration,
            "full_text": self.get_full_text()
        }


class AlibabaCloudASR:
    """阿里云语音识别客户端"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.alibaba_config = self.config.alibaba_cloud
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        
        # API 端点
        self.base_url = "https://nls-gateway-cn-shanghai.aliyuncs.com"
        self.transcription_url = f"{self.base_url}/stream/v1/asr"
        
        # 检查配置
        self._validate_config()
    
    def _validate_config(self):
        """验证配置"""
        required_fields = ['access_key_id', 'access_key_secret', 'app_key']
        for field in required_fields:
            value = getattr(self.alibaba_config, field)
            if not value or value.startswith("YOUR_"):
                raise ValueError(f"阿里云配置缺失或无效: {field}")
    
    def _generate_signature(self, method: str, uri: str, query_params: Dict[str, str]) -> str:
        """生成API签名"""
        # 构建签名字符串
        canonicalized_query_string = "&".join(
            f"{k}={v}" for k, v in sorted(query_params.items())
        )
        
        string_to_sign = f"{method}\n/\n{canonicalized_query_string}"
        
        # 计算签名
        signature = base64.b64encode(
            hmac.new(
                (self.alibaba_config.access_key_secret + "&").encode('utf-8'),
                string_to_sign.encode('utf-8'),
                hashlib.sha1
            ).digest()
        ).decode('utf-8')
        
        return signature
    
    def _get_common_params(self) -> Dict[str, str]:
        """获取通用API参数"""
        return {
            "AccessKeyId": self.alibaba_config.access_key_id,
            "Action": "CreateTranscriptionJob",
            "Format": "JSON",
            "RegionId": self.alibaba_config.region,
            "SignatureMethod": "HMAC-SHA1",
            "SignatureVersion": "1.0",
            "Timestamp": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
            "Version": "2019-02-28",
            "SignatureNonce": str(uuid.uuid4())
        }
    
    async def transcribe_audio_async(self, audio_file: Union[str, Path],
                                   language: str = "zh-CN") -> TranscriptionResult:
        """异步转录音频文件"""
        audio_file = Path(audio_file)
        
        if not audio_file.exists():
            raise FileNotFoundError(f"音频文件不存在: {audio_file}")
        
        # 加载和预处理音频
        audio_data, sample_rate = self.audio_processor.load_audio(
            audio_file, target_sr=16000  # 阿里云推荐16kHz
        )
        
        # 分块处理长音频
        chunk_length = self.config.audio.chunk_length_s
        chunk_size = int(chunk_length * sample_rate)
        
        all_segments = []
        
        for i in range(0, len(audio_data), chunk_size):
            chunk_data = audio_data[i:i + chunk_size]
            chunk_start_time = i / sample_rate
            
            if len(chunk_data) < sample_rate:  # 跳过太短的片段
                continue
            
            try:
                # 转录该块
                chunk_result = await self._transcribe_chunk_async(
                    chunk_data, sample_rate, language, chunk_start_time
                )
                all_segments.extend(chunk_result.segments)
            except Exception as e:
                print(f"警告: 转录块 {i//chunk_size} 失败: {e}")
                continue
        
        total_duration = len(audio_data) / sample_rate
        return TranscriptionResult(all_segments, language, total_duration)
    
    async def _transcribe_chunk_async(self, audio_data: np.ndarray, 
                                    sample_rate: int, language: str,
                                    time_offset: float = 0.0) -> TranscriptionResult:
        """异步转录音频块"""
        try:
            # 这里实现具体的阿里云API调用
            # 由于阿里云API比较复杂，这里提供一个模拟实现
            # 实际使用时需要根据阿里云SDK文档进行实现
            
            # 模拟API响应
            await asyncio.sleep(0.1)  # 模拟网络延迟
            
            # 模拟转录结果（实际应该调用真实API）
            duration = len(audio_data) / sample_rate
            mock_text = self._generate_mock_transcription(duration)
            
            segment = TranscriptionSegment(
                text=mock_text,
                start_time=time_offset,
                end_time=time_offset + duration
            )
            
            return TranscriptionResult([segment], language, duration)
            
        except Exception as e:
            raise RuntimeError(f"转录失败: {e}")
    
    def transcribe_audio(self, audio_file: Union[str, Path],
                        language: str = "zh-CN") -> TranscriptionResult:
        """同步转录音频文件"""
        return asyncio.run(self.transcribe_audio_async(audio_file, language))
    
    def transcribe_segments(self, audio_file: Union[str, Path],
                          segments: List[AudioSegmentInfo],
                          language: str = "zh-CN") -> List[TranscriptionResult]:
        """转录指定的音频片段"""
        results = []
        
        # 加载完整音频
        audio_data, sample_rate = self.audio_processor.load_audio(
            audio_file, target_sr=16000
        )
        
        for segment in segments:
            try:
                # 提取片段数据
                segment_data = self.audio_processor.extract_segment(
                    audio_data, segment.start_time, segment.end_time, sample_rate
                )
                
                if len(segment_data) < sample_rate * 0.5:  # 跳过太短的片段
                    continue
                
                # 转录片段
                chunk_result = asyncio.run(
                    self._transcribe_chunk_async(
                        segment_data, sample_rate, language, segment.start_time
                    )
                )
                
                # 添加说话人信息
                for seg in chunk_result.segments:
                    seg.speaker_id = segment.speaker_id
                
                results.append(chunk_result)
                
            except Exception as e:
                print(f"警告: 转录片段 {segment} 失败: {e}")
                continue
        
        return results
    
    def _generate_mock_transcription(self, duration: float) -> str:
        """生成模拟转录文本（用于测试）"""
        # 这是一个模拟函数，实际使用时会被真实的API调用替换
        mock_texts = [
            "今天我们来聊一聊关于人工智能的发展趋势",
            "最近的技术突破让我们看到了更多的可能性",
            "这个话题确实值得我们深入讨论",
            "让我们从基础概念开始说起",
            "这里有一些很有趣的观点想和大家分享"
        ]
        
        import random
        return random.choice(mock_texts)
    
    async def batch_transcribe_async(self, audio_files: List[Union[str, Path]],
                                   language: str = "zh-CN") -> List[TranscriptionResult]:
        """批量异步转录多个音频文件"""
        tasks = []
        for audio_file in audio_files:
            task = self.transcribe_audio_async(audio_file, language)
            tasks.append(task)
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常结果
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"警告: 文件 {audio_files[i]} 转录失败: {result}")
                # 创建空结果
                processed_results.append(TranscriptionResult([], language))
            else:
                processed_results.append(result)
        
        return processed_results


class RealTimeASR:
    """实时语音识别（流式）"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.alibaba_config = self.config.alibaba_cloud
        self.is_connected = False
        self.websocket = None
    
    async def start_streaming(self, on_result_callback=None):
        """开始流式识别"""
        # 实际实现需要使用WebSocket连接阿里云实时语音识别服务
        # 这里提供接口框架
        pass
    
    async def send_audio_data(self, audio_data: bytes):
        """发送音频数据"""
        # 发送音频数据到实时识别服务
        pass
    
    async def stop_streaming(self):
        """停止流式识别"""
        # 关闭连接并获取最终结果
        pass


def transcribe_with_speakers(audio_file: Union[str, Path],
                           speaker_segments: List[AudioSegmentInfo],
                           config_path: Optional[str] = None,
                           language: str = "zh-CN") -> TranscriptionResult:
    """
    便捷函数：结合说话人分离结果进行转录
    
    Args:
        audio_file: 音频文件路径
        speaker_segments: 说话人片段列表
        config_path: 配置文件路径
        language: 语言代码
    
    Returns:
        带说话人标识的转录结果
    """
    asr = AlibabaCloudASR(config_path)
    segment_results = asr.transcribe_segments(audio_file, speaker_segments, language)
    
    # 合并所有片段的转录结果
    all_segments = []
    for result in segment_results:
        all_segments.extend(result.segments)
    
    # 按时间排序
    all_segments.sort(key=lambda x: x.start_time)
    
    # 计算总时长
    total_duration = max(seg.end_time for seg in all_segments) if all_segments else 0
    
    return TranscriptionResult(all_segments, language, total_duration)


class ParaformerASR:
    """
    Paraformer 离线语音识别
    基于ModelScope的Paraformer模型实现离线ASR
    """
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        self.pipeline = None
        self.model_id = "iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch"
        
        # 检查Paraformer是否可用
        if not PARAFORMER_AVAILABLE:
            raise ImportError(
                "Paraformer需要安装modelscope库。请运行: pip install modelscope"
            )
        
        # 初始化模型
        self._initialize_model()
    
    def _initialize_model(self):
        """初始化Paraformer模型"""
        try:
            # 导入必要模块
            from modelscope.pipelines import pipeline
            from modelscope.utils.constant import Tasks
            
            print("正在加载Paraformer模型...")
            self.pipeline = pipeline(
                task=Tasks.auto_speech_recognition,
                model=self.model_id,
                device="cpu"  # 可以根据硬件情况改为"cuda"
            )
            print("Paraformer模型加载完成")
            
        except Exception as e:
            raise RuntimeError(f"Paraformer模型初始化失败: {e}")
    
    def transcribe_audio(self, audio_file: Union[str, Path],
                        language: str = "zh-CN") -> TranscriptionResult:
        """
        转录音频文件
        
        Args:
            audio_file: 音频文件路径
            language: 语言代码（Paraformer主要支持中文）
            
        Returns:
            转录结果
        """
        try:
            audio_file = Path(audio_file)
            if not audio_file.exists():
                raise FileNotFoundError(f"音频文件不存在: {audio_file}")
            
            print(f"使用Paraformer转录音频: {audio_file}")
            
            # 使用Paraformer进行转录
            result = self.pipeline(str(audio_file))
            
            # 解析结果
            segments = self._parse_paraformer_result(result)
            
            # 计算总时长
            audio_info = self.audio_processor.get_audio_info(audio_file)
            total_duration = audio_info.get("duration", 0)
            
            return TranscriptionResult(segments, language, total_duration)
            
        except Exception as e:
            raise RuntimeError(f"Paraformer转录失败: {e}")
    
    def _parse_paraformer_result(self, result: Dict) -> List[TranscriptionSegment]:
        """
        解析Paraformer结果
        
        Args:
            result: Paraformer模型返回的结果
            
        Returns:
            转录片段列表
        """
        segments = []
        
        # Paraformer结果格式处理
        if isinstance(result, dict):
            # 如果有时间戳信息
            if "timestamps" in result and "text" in result:
                text = result["text"]
                timestamps = result.get("timestamps", [])
                
                if timestamps and len(timestamps) > 0:
                    # 按句子分割，每个句子创建一个片段
                    sentences = text.split("。")
                    time_per_char = len(timestamps) / len(text) if len(text) > 0 else 0
                    
                    current_time = 0.0
                    for i, sentence in enumerate(sentences):
                        if sentence.strip():
                            # 估算句子时长
                            sentence_duration = len(sentence) * time_per_char * 0.5  # 粗略估算
                            
                            segment = TranscriptionSegment(
                                text=sentence.strip() + ("。" if i < len(sentences) - 1 else ""),
                                start_time=current_time,
                                end_time=current_time + sentence_duration
                            )
                            segments.append(segment)
                            current_time += sentence_duration
                else:
                    # 没有详细时间戳，创建单个片段
                    segment = TranscriptionSegment(
                        text=text,
                        start_time=0.0,
                        end_time=0.0  # 会在上级函数中设置实际时长
                    )
                    segments.append(segment)
            
            # 简单文本结果
            elif "text" in result:
                text = result["text"]
                segment = TranscriptionSegment(
                    text=text,
                    start_time=0.0,
                    end_time=0.0
                )
                segments.append(segment)
        
        # 如果是字符串结果
        elif isinstance(result, str):
            segment = TranscriptionSegment(
                text=result,
                start_time=0.0,
                end_time=0.0
            )
            segments.append(segment)
        
        return segments
    
    def transcribe_segments(self, audio_file: Union[str, Path],
                          speaker_segments: List[AudioSegmentInfo],
                          language: str = "zh-CN") -> List[TranscriptionResult]:
        """
        转录指定的音频片段
        
        Args:
            audio_file: 音频文件路径
            speaker_segments: 说话人片段列表
            language: 语言代码
            
        Returns:
            每个片段的转录结果列表
        """
        results = []
        
        # 加载音频数据
        audio_data, sample_rate = self.audio_processor.load_audio(audio_file)
        
        for segment in speaker_segments:
            try:
                # 提取片段音频
                segment_audio = self.audio_processor.extract_segment(
                    audio_data, segment.start_time, segment.end_time, sample_rate
                )
                
                if len(segment_audio) == 0:
                    continue
                
                # 保存临时音频文件
                temp_file = Path(f"/tmp/segment_{segment.start_time}_{segment.end_time}.wav")
                self.audio_processor.save_audio(segment_audio, temp_file, sample_rate)
                
                try:
                    # 转录片段
                    segment_result = self.transcribe_audio(temp_file, language)
                    
                    # 调整时间戳并添加说话人信息
                    adjusted_segments = []
                    for seg in segment_result.segments:
                        adjusted_seg = TranscriptionSegment(
                            text=seg.text,
                            start_time=seg.start_time + segment.start_time,
                            end_time=seg.end_time + segment.start_time,
                            speaker_id=segment.speaker_id
                        )
                        adjusted_segments.append(adjusted_seg)
                    
                    adjusted_result = TranscriptionResult(
                        adjusted_segments, language, segment.duration
                    )
                    results.append(adjusted_result)
                    
                finally:
                    # 清理临时文件
                    if temp_file.exists():
                        temp_file.unlink()
                        
            except Exception as e:
                print(f"警告: 转录片段失败 {segment.start_time}-{segment.end_time}: {e}")
                # 创建空结果
                empty_result = TranscriptionResult([], language, segment.duration)
                results.append(empty_result)
        
        return results
    
    def get_model_info(self) -> Dict:
        """获取模型信息"""
        return {
            "model_name": "Paraformer",
            "model_id": self.model_id,
            "version": "large",
            "language_support": ["zh-CN"],
            "features": ["VAD", "标点符号", "离线处理"],
            "device": "cpu"  # 或 "cuda"
        }


class ASRManager:
    """
    ASR管理器，统一管理在线和离线ASR
    """
    
    def __init__(self, config_path: Optional[str] = None, asr_type: str = "alibaba"):
        """
        初始化ASR管理器
        
        Args:
            config_path: 配置文件路径
            asr_type: ASR类型，"alibaba" 或 "paraformer"
        """
        self.config = get_config(config_path)
        self.asr_type = asr_type.lower()
        self.asr_client = None
        
        # 初始化ASR客户端
        self._initialize_asr()
    
    def _initialize_asr(self):
        """初始化ASR客户端"""
        if self.asr_type == "paraformer":
            self.asr_client = ParaformerASR()
        elif self.asr_type == "alibaba":
            self.asr_client = AlibabaCloudASR()
        else:
            raise ValueError(f"不支持的ASR类型: {self.asr_type}. 支持: 'alibaba', 'paraformer'")
    
    def transcribe_audio(self, audio_file: Union[str, Path],
                        language: str = "zh-CN") -> TranscriptionResult:
        """转录音频文件"""
        return self.asr_client.transcribe_audio(audio_file, language)
    
    def transcribe_segments(self, audio_file: Union[str, Path],
                          speaker_segments: List[AudioSegmentInfo],
                          language: str = "zh-CN") -> List[TranscriptionResult]:
        """转录音频片段"""
        return self.asr_client.transcribe_segments(audio_file, speaker_segments, language)
    
    def get_asr_info(self) -> Dict:
        """获取ASR信息"""
        info = {
            "asr_type": self.asr_type,
            "online": self.asr_type == "alibaba",
            "offline": self.asr_type == "paraformer"
        }
        
        if hasattr(self.asr_client, "get_model_info"):
            info.update(self.asr_client.get_model_info())
        
        return info


def create_asr_client(asr_type: str = "alibaba", config_path: Optional[str] = None):
    """
    便捷函数：创建ASR客户端
    
    Args:
        asr_type: ASR类型，"alibaba" 或 "paraformer"
        config_path: 配置文件路径
    
    Returns:
        ASR管理器实例
    """
    return ASRManager(config_path, asr_type)