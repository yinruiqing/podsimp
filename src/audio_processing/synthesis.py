"""
FishAudio TTS 集成模块
用于生成过渡性旁白和连接片段
"""

import asyncio
import tempfile
from pathlib import Path
from typing import List, Dict, Optional, Union, Tuple
import httpx
import numpy as np
from dataclasses import dataclass

from ..utils.audio_utils import AudioProcessor
from ..utils.config import get_config


@dataclass
class SynthesisRequest:
    """TTS合成请求"""
    text: str
    voice_id: str = "default"
    speed: float = 1.0
    pitch: float = 1.0
    volume: float = 1.0
    emotion: str = "neutral"  # neutral, happy, sad, angry, etc.
    
    def to_dict(self) -> Dict:
        return {
            "text": self.text,
            "voice_id": self.voice_id,
            "speed": self.speed,
            "pitch": self.pitch,
            "volume": self.volume,
            "emotion": self.emotion
        }


@dataclass
class SynthesisResult:
    """TTS合成结果"""
    audio_data: np.ndarray
    sample_rate: int
    text: str
    duration: float
    voice_id: str
    
    def save_to_file(self, file_path: Union[str, Path], audio_processor: AudioProcessor):
        """保存音频到文件"""
        audio_processor.save_audio(
            self.audio_data, file_path, self.sample_rate, format="wav"
        )


class FishAudioTTS:
    """FishAudio TTS 客户端"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.fishaudio_config = self.config.fishaudio
        self.audio_processor = AudioProcessor(self.config.audio.sample_rate)
        
        # 验证配置
        self._validate_config()
        
        # 初始化HTTP客户端
        self.client = httpx.AsyncClient(
            base_url=self.fishaudio_config.base_url,
            timeout=120.0,  # TTS可能需要较长时间
            headers={
                "Authorization": f"Bearer {self.fishaudio_config.api_key}",
                "Content-Type": "application/json"
            }
        )
        
        # 可用的声音列表（实际使用时需要从API获取）
        self.available_voices = {
            "default": "默认旁白声音",
            "narrator_male": "男性旁白",
            "narrator_female": "女性旁白", 
            "casual_male": "轻松男声",
            "casual_female": "轻松女声",
            "professional": "专业播音"
        }
    
    def _validate_config(self):
        """验证配置"""
        if (not self.fishaudio_config.api_key or 
            self.fishaudio_config.api_key.startswith("YOUR_")):
            raise ValueError("FishAudio API密钥未配置")
    
    async def synthesize_text(self, text: str, 
                             voice_id: Optional[str] = None,
                             speed: float = 1.0,
                             emotion: str = "neutral") -> SynthesisResult:
        """
        合成单段文本
        
        Args:
            text: 要合成的文本
            voice_id: 声音ID
            speed: 语速 (0.5-2.0)
            emotion: 情感色彩
            
        Returns:
            合成结果
        """
        if not text.strip():
            raise ValueError("合成文本不能为空")
        
        voice_id = voice_id or self.fishaudio_config.voice_id
        
        request = SynthesisRequest(
            text=text,
            voice_id=voice_id,
            speed=speed,
            emotion=emotion
        )
        
        try:
            # 调用FishAudio API
            response = await self._call_tts_api(request)
            
            # 解析响应并返回结果
            return await self._parse_tts_response(response, request)
            
        except Exception as e:
            # 如果API调用失败，生成静音作为后备
            print(f"警告: TTS合成失败，生成静音: {e}")
            return self._generate_fallback_audio(text, voice_id)
    
    async def _call_tts_api(self, request: SynthesisRequest) -> httpx.Response:
        """调用TTS API"""
        try:
            # 实际的FishAudio API调用
            # 这里使用模拟的API端点，实际使用时需要根据FishAudio的API文档调整
            response = await self.client.post(
                "/v1/tts/synthesize",
                json={
                    "text": request.text,
                    "voice": request.voice_id,
                    "speed": request.speed,
                    "pitch": request.pitch,
                    "volume": request.volume,
                    "emotion": request.emotion,
                    "format": "wav",
                    "sample_rate": self.config.audio.sample_rate
                }
            )
            
            response.raise_for_status()
            return response
            
        except httpx.HTTPStatusError as e:
            raise RuntimeError(f"FishAudio API错误 {e.response.status_code}: {e.response.text}")
        except Exception as e:
            raise RuntimeError(f"调用FishAudio API失败: {e}")
    
    async def _parse_tts_response(self, response: httpx.Response, 
                                 request: SynthesisRequest) -> SynthesisResult:
        """解析TTS API响应"""
        try:
            # 检查响应类型
            content_type = response.headers.get("content-type", "")
            
            if "audio" in content_type or "application/octet-stream" in content_type:
                # 直接返回音频数据
                audio_bytes = response.content
                
                # 保存到临时文件并加载
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
                    temp_file.write(audio_bytes)
                    temp_path = Path(temp_file.name)
                
                try:
                    # 加载音频数据
                    audio_data, sample_rate = self.audio_processor.load_audio(
                        temp_path, target_sr=self.config.audio.sample_rate
                    )
                    
                    duration = len(audio_data) / sample_rate
                    
                    return SynthesisResult(
                        audio_data=audio_data,
                        sample_rate=sample_rate,
                        text=request.text,
                        duration=duration,
                        voice_id=request.voice_id
                    )
                    
                finally:
                    # 清理临时文件
                    if temp_path.exists():
                        temp_path.unlink()
            
            else:
                # JSON响应，可能包含音频URL或base64数据
                response_data = response.json()
                
                if "audio_url" in response_data:
                    # 下载音频文件
                    audio_url = response_data["audio_url"]
                    audio_response = await self.client.get(audio_url)
                    audio_response.raise_for_status()
                    
                    # 递归处理音频响应
                    return await self._parse_tts_response(audio_response, request)
                
                elif "audio_data" in response_data:
                    # base64编码的音频数据
                    import base64
                    audio_bytes = base64.b64decode(response_data["audio_data"])
                    
                    # 创建模拟响应对象
                    audio_response = type('MockResponse', (), {
                        'content': audio_bytes,
                        'headers': {'content-type': 'audio/wav'}
                    })()
                    
                    return await self._parse_tts_response(audio_response, request)
                
                else:
                    raise ValueError("响应中未找到音频数据")
        
        except Exception as e:
            raise RuntimeError(f"解析TTS响应失败: {e}")
    
    def _generate_fallback_audio(self, text: str, voice_id: str) -> SynthesisResult:
        """生成后备音频（静音）"""
        # 根据文本长度估算时长（每个字符约0.1秒）
        estimated_duration = max(1.0, len(text) * 0.1)
        
        # 生成对应时长的静音
        sample_count = int(estimated_duration * self.config.audio.sample_rate)
        audio_data = np.zeros(sample_count, dtype=np.float32)
        
        return SynthesisResult(
            audio_data=audio_data,
            sample_rate=self.config.audio.sample_rate,
            text=text,
            duration=estimated_duration,
            voice_id=voice_id
        )
    
    async def synthesize_batch(self, texts: List[str], 
                              voice_id: Optional[str] = None,
                              speed: float = 1.0,
                              emotion: str = "neutral") -> List[SynthesisResult]:
        """
        批量合成文本
        
        Args:
            texts: 文本列表
            voice_id: 声音ID
            speed: 语速
            emotion: 情感色彩
            
        Returns:
            合成结果列表
        """
        tasks = []
        for text in texts:
            if text.strip():  # 跳过空文本
                task = self.synthesize_text(text, voice_id, speed, emotion)
                tasks.append(task)
            else:
                # 为空文本创建静音
                tasks.append(asyncio.create_task(
                    asyncio.coroutine(lambda: self._generate_fallback_audio("", voice_id))()
                ))
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常结果
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                print(f"警告: 合成文本 '{texts[i][:50]}...' 失败: {result}")
                # 创建后备结果
                processed_results.append(
                    self._generate_fallback_audio(texts[i], voice_id)
                )
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def synthesize_transitions(self, transitions: List[str],
                                   voice_id: Optional[str] = None) -> List[SynthesisResult]:
        """
        专门用于合成过渡文本
        
        Args:
            transitions: 过渡文本列表
            voice_id: 声音ID
            
        Returns:
            过渡音频列表
        """
        # 过渡文本使用稍慢的语速和平静的语调
        return await self.synthesize_batch(
            transitions, 
            voice_id, 
            speed=0.9,  # 稍慢的语速
            emotion="neutral"
        )
    
    async def get_available_voices(self) -> Dict[str, str]:
        """获取可用的声音列表"""
        try:
            response = await self.client.get("/v1/voices")
            response.raise_for_status()
            
            voices_data = response.json()
            
            # 解析声音列表
            voices = {}
            for voice in voices_data.get("voices", []):
                voices[voice["id"]] = voice.get("name", voice["id"])
            
            return voices
            
        except Exception as e:
            print(f"警告: 获取声音列表失败: {e}")
            return self.available_voices
    
    def estimate_synthesis_time(self, text: str) -> float:
        """估算合成时间"""
        # 简单估算：每个字符需要约0.1秒的合成时间
        return len(text) * 0.1
    
    async def close(self):
        """关闭HTTP客户端"""
        await self.client.aclose()
    
    def __del__(self):
        """析构函数"""
        if hasattr(self, 'client'):
            try:
                asyncio.create_task(self.client.aclose())
            except:
                pass


class TransitionGenerator:
    """过渡文本生成器"""
    
    def __init__(self, tts_client: FishAudioTTS):
        self.tts_client = tts_client
    
    async def create_opening_narration(self, summary: str, 
                                     original_duration: float,
                                     voice_id: Optional[str] = None) -> SynthesisResult:
        """创建开场旁白"""
        opening_text = f"欢迎收听本期播客精华版。原节目时长{original_duration/60:.1f}分钟，我们为您提取了其中的核心内容。{summary}"
        
        return await self.tts_client.synthesize_text(
            opening_text, voice_id, speed=1.0, emotion="professional"
        )
    
    async def create_closing_narration(self, compression_ratio: float,
                                     voice_id: Optional[str] = None) -> SynthesisResult:
        """创建结尾旁白"""
        closing_text = f"以上就是本期播客的核心内容，为您节省了{(1-compression_ratio)*100:.0f}%的时间。感谢收听！"
        
        return await self.tts_client.synthesize_text(
            closing_text, voice_id, speed=1.0, emotion="professional"
        )
    
    async def create_section_transitions(self, section_summaries: List[str],
                                       voice_id: Optional[str] = None) -> List[SynthesisResult]:
        """创建章节过渡"""
        transition_texts = []
        
        for i, summary in enumerate(section_summaries):
            if i == 0:
                text = f"首先，{summary}"
            elif i == len(section_summaries) - 1:
                text = f"最后，{summary}"
            else:
                text = f"接下来，{summary}"
            
            transition_texts.append(text)
        
        return await self.tts_client.synthesize_batch(
            transition_texts, voice_id, speed=0.95, emotion="neutral"
        )


async def create_narration_audio(text: str, voice_id: Optional[str] = None,
                               config_path: Optional[str] = None) -> SynthesisResult:
    """
    便捷函数：创建旁白音频
    
    Args:
        text: 旁白文本
        voice_id: 声音ID
        config_path: 配置文件路径
        
    Returns:
        合成结果
    """
    tts = FishAudioTTS(config_path)
    
    try:
        result = await tts.synthesize_text(text, voice_id)
        return result
    finally:
        await tts.close()