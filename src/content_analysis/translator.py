"""
DeepL翻译API集成模块
提供文本翻译功能和语言检测
"""

import asyncio
import json
from typing import List, Dict, Optional, Union, Tuple
import httpx
from dataclasses import dataclass

from ..audio_processing.transcription import TranscriptionResult, TranscriptionSegment
from ..content_analysis.segment_extractor import ExtractedSegment
from ..utils.config import get_config


@dataclass
class TranslationSegment:
    """翻译片段"""
    original_text: str
    translated_text: str
    source_language: str
    target_language: str
    segment_id: Optional[str] = None
    speaker_id: Optional[str] = None
    start_time: Optional[float] = None
    end_time: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            "original_text": self.original_text,
            "translated_text": self.translated_text,
            "source_language": self.source_language,
            "target_language": self.target_language,
            "segment_id": self.segment_id,
            "speaker_id": self.speaker_id,
            "start_time": self.start_time,
            "end_time": self.end_time
        }


@dataclass
class TranslationResult:
    """翻译结果"""
    segments: List[TranslationSegment]
    source_language: str
    target_language: str
    total_segments: int
    
    def get_full_translated_text(self) -> str:
        """获取完整翻译文本"""
        return " ".join(seg.translated_text for seg in self.segments)
    
    def get_segments_by_speaker(self, speaker_id: str) -> List[TranslationSegment]:
        """获取指定说话人的翻译片段"""
        return [seg for seg in self.segments if seg.speaker_id == speaker_id]
    
    def to_dict(self) -> Dict:
        """转换为字典格式"""
        return {
            "segments": [seg.to_dict() for seg in self.segments],
            "source_language": self.source_language,
            "target_language": self.target_language,
            "total_segments": self.total_segments,
            "full_translated_text": self.get_full_translated_text()
        }


class DeepLTranslator:
    """DeepL翻译客户端"""
    
    # DeepL支持的语言代码映射
    LANGUAGE_CODES = {
        'zh': 'ZH',      # 中文（简体）
        'zh-cn': 'ZH', 
        'zh-hans': 'ZH',
        'zh-tw': 'ZH-TW',  # 中文（繁体）
        'zh-hant': 'ZH-TW',
        'en': 'EN',      # 英语
        'en-us': 'EN-US',  # 美式英语
        'en-gb': 'EN-GB',  # 英式英语
        'de': 'DE',      # 德语
        'fr': 'FR',      # 法语
        'es': 'ES',      # 西班牙语
        'it': 'IT',      # 意大利语
        'ja': 'JA',      # 日语
        'ko': 'KO',      # 韩语
        'pt': 'PT-PT',   # 葡萄牙语
        'pt-br': 'PT-BR',  # 巴西葡萄牙语
        'ru': 'RU',      # 俄语
        'nl': 'NL',      # 荷兰语
        'pl': 'PL',      # 波兰语
        'sv': 'SV',      # 瑞典语
        'da': 'DA',      # 丹麦语
        'fi': 'FI',      # 芬兰语
        'no': 'NB',      # 挪威语
        'cs': 'CS',      # 捷克语
        'hu': 'HU',      # 匈牙利语
        'ro': 'RO',      # 罗马尼亚语
        'sk': 'SK',      # 斯洛伐克语
        'sl': 'SL',      # 斯洛文尼亚语
        'bg': 'BG',      # 保加利亚语
        'et': 'ET',      # 爱沙尼亚语
        'lv': 'LV',      # 拉脱维亚语
        'lt': 'LT',      # 立陶宛语
        'el': 'EL',      # 希腊语
    }
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.deepl_config = self.config.deepl
        self.translation_config = self.config.translation
        
        # 验证配置
        self._validate_config()
        
        # 初始化HTTP客户端
        self.client = httpx.AsyncClient(
            base_url=self.deepl_config.base_url,
            timeout=60.0,
            headers={
                "Authorization": f"DeepL-Auth-Key {self.deepl_config.api_key}",
                "Content-Type": "application/json"
            }
        )
    
    def _validate_config(self):
        """验证配置"""
        if (not self.deepl_config.api_key or 
            self.deepl_config.api_key.startswith("YOUR_")):
            raise ValueError("DeepL API密钥未配置")
    
    def _normalize_language_code(self, lang_code: str) -> str:
        """标准化语言代码"""
        lang_code = lang_code.lower().strip()
        return self.LANGUAGE_CODES.get(lang_code, lang_code.upper())
    
    async def detect_language(self, text: str) -> str:
        """检测文本语言"""
        # 截取前500个字符用于语言检测
        sample_text = text[:500]
        
        try:
            response = await self.client.post(
                "/v2/translate",
                json={
                    "text": [sample_text],
                    "target_lang": "EN",  # 检测时使用英语作为目标语言
                    "source_lang": None   # 自动检测
                }
            )
            
            response.raise_for_status()
            result = response.json()
            
            if result.get("translations") and len(result["translations"]) > 0:
                detected_lang = result["translations"][0].get("detected_source_language", "")
                return detected_lang
            
            return "ZH"  # 默认中文
            
        except Exception as e:
            print(f"警告: 语言检测失败: {e}")
            return "ZH"  # 默认中文
    
    async def translate_text(self, text: str, target_language: str, 
                           source_language: Optional[str] = None) -> str:
        """
        翻译单段文本
        
        Args:
            text: 要翻译的文本
            target_language: 目标语言代码
            source_language: 源语言代码，None表示自动检测
            
        Returns:
            翻译后的文本
        """
        if not text.strip():
            return ""
        
        # 标准化语言代码
        target_lang = self._normalize_language_code(target_language)
        source_lang = None
        if source_language:
            source_lang = self._normalize_language_code(source_language)
        
        try:
            # 构建请求参数
            request_data = {
                "text": [text],
                "target_lang": target_lang
            }
            
            if source_lang:
                request_data["source_lang"] = source_lang
            
            # 添加其他参数
            if self.deepl_config.formality != "default":
                request_data["formality"] = self.deepl_config.formality
            
            request_data["preserve_formatting"] = self.deepl_config.preserve_formatting
            
            # 调用DeepL API
            response = await self.client.post("/v2/translate", json=request_data)
            response.raise_for_status()
            
            result = response.json()
            
            if result.get("translations") and len(result["translations"]) > 0:
                return result["translations"][0]["text"]
            else:
                raise ValueError("翻译响应格式错误")
                
        except Exception as e:
            print(f"警告: 翻译文本失败: {e}")
            return text  # 返回原文
    
    async def translate_batch(self, texts: List[str], target_language: str,
                            source_language: Optional[str] = None) -> List[str]:
        """
        批量翻译文本
        
        Args:
            texts: 要翻译的文本列表
            target_language: 目标语言代码
            source_language: 源语言代码
            
        Returns:
            翻译后的文本列表
        """
        if not texts:
            return []
        
        # 过滤空文本
        valid_texts = [text for text in texts if text.strip()]
        if not valid_texts:
            return [""] * len(texts)
        
        # 标准化语言代码
        target_lang = self._normalize_language_code(target_language)
        source_lang = None
        if source_language:
            source_lang = self._normalize_language_code(source_language)
        
        try:
            # 分批处理（DeepL API限制）
            batch_size = 50  # DeepL免费版限制
            all_translations = []
            
            for i in range(0, len(valid_texts), batch_size):
                batch_texts = valid_texts[i:i + batch_size]
                
                request_data = {
                    "text": batch_texts,
                    "target_lang": target_lang
                }
                
                if source_lang:
                    request_data["source_lang"] = source_lang
                
                if self.deepl_config.formality != "default":
                    request_data["formality"] = self.deepl_config.formality
                
                request_data["preserve_formatting"] = self.deepl_config.preserve_formatting
                
                response = await self.client.post("/v2/translate", json=request_data)
                response.raise_for_status()
                
                result = response.json()
                
                if result.get("translations"):
                    batch_translations = [t["text"] for t in result["translations"]]
                    all_translations.extend(batch_translations)
                else:
                    # 如果批量失败，尝试逐个翻译
                    for text in batch_texts:
                        translation = await self.translate_text(text, target_language, source_language)
                        all_translations.append(translation)
            
            return all_translations
            
        except Exception as e:
            print(f"警告: 批量翻译失败，尝试逐个翻译: {e}")
            # 备选方案：逐个翻译
            translations = []
            for text in valid_texts:
                translation = await self.translate_text(text, target_language, source_language)
                translations.append(translation)
            return translations
    
    async def translate_transcription(self, transcription: TranscriptionResult,
                                    target_language: str,
                                    source_language: Optional[str] = None) -> TranslationResult:
        """
        翻译转录结果
        
        Args:
            transcription: 转录结果
            target_language: 目标语言
            source_language: 源语言，None表示自动检测
            
        Returns:
            翻译结果
        """
        if not transcription.segments:
            return TranslationResult([], source_language or "ZH", target_language, 0)
        
        # 如果没有指定源语言，自动检测
        if source_language is None:
            full_text = " ".join([seg.text for seg in transcription.segments[:5]])  # 使用前5个片段检测
            source_language = await self.detect_language(full_text)
        
        # 提取所有文本
        texts = [seg.text for seg in transcription.segments]
        
        # 批量翻译
        translated_texts = await self.translate_batch(texts, target_language, source_language)
        
        # 构建翻译片段
        translation_segments = []
        for i, (orig_seg, translated_text) in enumerate(zip(transcription.segments, translated_texts)):
            translation_seg = TranslationSegment(
                original_text=orig_seg.text,
                translated_text=translated_text,
                source_language=source_language,
                target_language=target_language,
                segment_id=f"trans_{i}",
                speaker_id=orig_seg.speaker_id,
                start_time=orig_seg.start_time,
                end_time=orig_seg.end_time
            )
            translation_segments.append(translation_seg)
        
        return TranslationResult(
            segments=translation_segments,
            source_language=source_language,
            target_language=target_language,
            total_segments=len(translation_segments)
        )
    
    async def translate_extracted_segments(self, segments: List[ExtractedSegment],
                                         target_language: str,
                                         source_language: Optional[str] = None) -> TranslationResult:
        """
        翻译提取的内容片段
        
        Args:
            segments: 提取的内容片段
            target_language: 目标语言
            source_language: 源语言
            
        Returns:
            翻译结果
        """
        if not segments:
            return TranslationResult([], source_language or "ZH", target_language, 0)
        
        # 自动检测源语言
        if source_language is None:
            full_text = " ".join([seg.text for seg in segments[:3]])
            source_language = await self.detect_language(full_text)
        
        # 准备翻译文本（包括主要内容和过渡文本）
        texts_to_translate = []
        text_mapping = []  # 记录文本的来源信息
        
        for seg in segments:
            # 主要内容
            texts_to_translate.append(seg.text)
            text_mapping.append(('content', seg))
            
            # 前置过渡文本
            if seg.transition_before:
                texts_to_translate.append(seg.transition_before)
                text_mapping.append(('transition_before', seg))
            
            # 后置过渡文本
            if seg.transition_after:
                texts_to_translate.append(seg.transition_after)
                text_mapping.append(('transition_after', seg))
        
        # 批量翻译
        translated_texts = await self.translate_batch(texts_to_translate, target_language, source_language)
        
        # 构建翻译结果
        translation_segments = []
        text_index = 0
        
        for seg in segments:
            # 主要内容翻译
            main_translation = translated_texts[text_index] if text_index < len(translated_texts) else seg.text
            text_index += 1
            
            # 过渡文本翻译
            transition_before_trans = None
            transition_after_trans = None
            
            if seg.transition_before:
                transition_before_trans = translated_texts[text_index] if text_index < len(translated_texts) else seg.transition_before
                text_index += 1
            
            if seg.transition_after:
                transition_after_trans = translated_texts[text_index] if text_index < len(translated_texts) else seg.transition_after
                text_index += 1
            
            # 创建翻译片段
            translation_seg = TranslationSegment(
                original_text=seg.text,
                translated_text=main_translation,
                source_language=source_language,
                target_language=target_language,
                segment_id=seg.segment_id,
                speaker_id=seg.speaker_id,
                start_time=seg.start_time,
                end_time=seg.end_time
            )
            
            # 添加过渡文本信息到元数据
            if hasattr(translation_seg, 'metadata'):
                translation_seg.metadata = {}
            else:
                translation_seg.metadata = {}
            
            if transition_before_trans:
                translation_seg.metadata['transition_before'] = transition_before_trans
            if transition_after_trans:
                translation_seg.metadata['transition_after'] = transition_after_trans
            
            translation_segments.append(translation_seg)
        
        return TranslationResult(
            segments=translation_segments,
            source_language=source_language,
            target_language=target_language,
            total_segments=len(translation_segments)
        )
    
    async def get_usage_info(self) -> Dict:
        """获取API使用情况"""
        try:
            response = await self.client.get("/v2/usage")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"警告: 获取使用情况失败: {e}")
            return {}
    
    async def get_supported_languages(self) -> List[Dict]:
        """获取支持的语言列表"""
        try:
            response = await self.client.get("/v2/languages")
            response.raise_for_status()
            return response.json()
        except Exception as e:
            print(f"警告: 获取支持语言列表失败: {e}")
            return []
    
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


class SiliconFlowTranslator:
    """硅基流动翻译客户端"""
    
    # 硅基流动支持的语言代码映射
    LANGUAGE_CODES = {
        'zh': 'zh',          # 中文
        'zh-cn': 'zh', 
        'zh-hans': 'zh',
        'zh-tw': 'zh-tw',    # 繁体中文
        'zh-hant': 'zh-tw',
        'en': 'en',          # 英语
        'en-us': 'en',
        'en-gb': 'en',
        'de': 'de',          # 德语
        'fr': 'fr',          # 法语
        'es': 'es',          # 西班牙语
        'it': 'it',          # 意大利语
        'ja': 'ja',          # 日语
        'ko': 'ko',          # 韩语
        'pt': 'pt',          # 葡萄牙语
        'pt-br': 'pt',
        'ru': 'ru',          # 俄语
        'nl': 'nl',          # 荷兰语
        'pl': 'pl',          # 波兰语
        'sv': 'sv',          # 瑞典语
        'da': 'da',          # 丹麦语
        'fi': 'fi',          # 芬兰语
        'no': 'no',          # 挪威语
        'cs': 'cs',          # 捷克语
        'hu': 'hu',          # 匈牙利语
        'ro': 'ro',          # 罗马尼亚语
        'sk': 'sk',          # 斯洛伐克语
        'sl': 'sl',          # 斯洛文尼亚语
        'bg': 'bg',          # 保加利亚语
        'et': 'et',          # 爱沙尼亚语
        'lv': 'lv',          # 拉脱维亚语
        'lt': 'lt',          # 立陶宛语
        'el': 'el',          # 希腊语
        'ar': 'ar',          # 阿拉伯语
        'he': 'he',          # 希伯来语
        'th': 'th',          # 泰语
        'vi': 'vi',          # 越南语
        'id': 'id',          # 印尼语
        'ms': 'ms',          # 马来语
        'hi': 'hi',          # 印地语
        'tr': 'tr',          # 土耳其语
        'uk': 'uk',          # 乌克兰语
    }
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.siliconflow_config = self.config.siliconflow
        self.translation_config = self.config.translation
        
        # 验证配置
        self._validate_config()
        
        # 初始化HTTP客户端
        self.client = httpx.AsyncClient(
            base_url=self.siliconflow_config.base_url,
            timeout=120.0,
            headers={
                "Authorization": f"Bearer {self.siliconflow_config.api_key}",
                "Content-Type": "application/json"
            }
        )
    
    def _validate_config(self):
        """验证配置"""
        if (not self.siliconflow_config.api_key or 
            self.siliconflow_config.api_key.startswith("YOUR_")):
            raise ValueError("硅基流动 API密钥未配置")
    
    def _normalize_language_code(self, lang_code: str) -> str:
        """标准化语言代码"""
        lang_code = lang_code.lower().strip()
        return self.LANGUAGE_CODES.get(lang_code, lang_code)
    
    def _create_translation_prompt(self, text: str, source_lang: str, target_lang: str) -> str:
        """创建翻译提示词"""
        # 语言名称映射
        lang_names = {
            'zh': '中文', 'en': '英语', 'de': '德语', 'fr': '法语', 
            'es': '西班牙语', 'it': '意大利语', 'ja': '日语', 'ko': '韩语',
            'pt': '葡萄牙语', 'ru': '俄语', 'ar': '阿拉伯语', 'hi': '印地语',
            'th': '泰语', 'vi': '越南语', 'tr': '土耳其语'
        }
        
        source_name = lang_names.get(source_lang, source_lang.upper())
        target_name = lang_names.get(target_lang, target_lang.upper())
        
        prompt = f"""你是一个专业的翻译专家。请将以下{source_name}文本准确翻译成{target_name}。

翻译要求：
1. 保持原文的意思和语调
2. 使用自然、流畅的表达方式
3. 对于播客内容，保持口语化的特点
4. 不要添加任何解释或注释
5. 只返回翻译结果，不要其他内容

原文：
{text}

翻译："""
        
        return prompt
    
    async def translate_text(self, text: str, target_language: str, 
                           source_language: Optional[str] = None) -> str:
        """
        翻译单段文本
        
        Args:
            text: 要翻译的文本
            target_language: 目标语言代码
            source_language: 源语言代码
            
        Returns:
            翻译后的文本
        """
        if not text.strip():
            return ""
        
        # 标准化语言代码
        target_lang = self._normalize_language_code(target_language)
        source_lang = self._normalize_language_code(source_language or 'zh')
        
        try:
            # 创建翻译提示词
            prompt = self._create_translation_prompt(text, source_lang, target_lang)
            
            # 构建请求数据
            request_data = {
                "model": self.siliconflow_config.model,
                "messages": [
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                "temperature": 0.3,  # 较低的温度以获得更稳定的翻译结果
                "max_tokens": min(len(text) * 3, 4000),  # 根据原文长度估算
                "top_p": 0.7,
                "stream": False
            }
            
            # 调用硅基流动API
            response = await self.client.post("/v1/chat/completions", json=request_data)
            response.raise_for_status()
            
            result = response.json()
            
            if (result.get("choices") and len(result["choices"]) > 0 and
                result["choices"][0].get("message") and
                result["choices"][0]["message"].get("content")):
                
                translated_text = result["choices"][0]["message"]["content"].strip()
                
                # 清理可能的多余内容
                if translated_text.startswith("翻译："):
                    translated_text = translated_text[3:].strip()
                
                return translated_text
            else:
                raise ValueError("硅基流动翻译响应格式错误")
                
        except Exception as e:
            print(f"警告: 硅基流动翻译失败: {e}")
            return text  # 返回原文
    
    async def translate_batch(self, texts: List[str], target_language: str,
                            source_language: Optional[str] = None) -> List[str]:
        """
        批量翻译文本（并发处理）
        
        Args:
            texts: 要翻译的文本列表
            target_language: 目标语言代码
            source_language: 源语言代码
            
        Returns:
            翻译后的文本列表
        """
        if not texts:
            return []
        
        # 过滤空文本
        valid_indices = []
        valid_texts = []
        for i, text in enumerate(texts):
            if text.strip():
                valid_indices.append(i)
                valid_texts.append(text)
        
        if not valid_texts:
            return [""] * len(texts)
        
        try:
            # 并发翻译，但限制并发数以避免API限制
            semaphore = asyncio.Semaphore(5)  # 最多5个并发请求
            
            async def translate_with_semaphore(text):
                async with semaphore:
                    return await self.translate_text(text, target_language, source_language)
            
            # 执行并发翻译
            translation_tasks = [translate_with_semaphore(text) for text in valid_texts]
            translations = await asyncio.gather(*translation_tasks, return_exceptions=True)
            
            # 处理结果，将异常替换为原文
            final_translations = []
            for i, result in enumerate(translations):
                if isinstance(result, Exception):
                    print(f"警告: 翻译第{i+1}个文本失败: {result}")
                    final_translations.append(valid_texts[i])  # 返回原文
                else:
                    final_translations.append(result)
            
            # 重新组装结果（包含空文本位置）
            result_texts = [""] * len(texts)
            for i, translation in enumerate(final_translations):
                result_texts[valid_indices[i]] = translation
            
            return result_texts
            
        except Exception as e:
            print(f"警告: 批量翻译失败，尝试逐个翻译: {e}")
            # 备选方案：逐个翻译
            translations = []
            for text in valid_texts:
                translation = await self.translate_text(text, target_language, source_language)
                translations.append(translation)
            
            # 重新组装结果
            result_texts = [""] * len(texts)
            for i, translation in enumerate(translations):
                result_texts[valid_indices[i]] = translation
            
            return result_texts
    
    async def translate_transcription(self, transcription: TranscriptionResult,
                                    target_language: str,
                                    source_language: Optional[str] = None) -> TranslationResult:
        """翻译转录结果"""
        texts_to_translate = [seg.text for seg in transcription.segments]
        
        if not texts_to_translate:
            return TranslationResult([], source_language or "zh", target_language, 0)
        
        # 批量翻译
        translated_texts = await self.translate_batch(
            texts_to_translate, target_language, source_language
        )
        
        # 构建翻译片段
        translation_segments = []
        for i, seg in enumerate(transcription.segments):
            translation_seg = TranslationSegment(
                original_text=seg.text,
                translated_text=translated_texts[i] if i < len(translated_texts) else seg.text,
                source_language=source_language or transcription.language or "zh",
                target_language=target_language,
                speaker_id=seg.speaker_id,
                start_time=seg.start_time,
                end_time=seg.end_time
            )
            translation_segments.append(translation_seg)
        
        return TranslationResult(
            segments=translation_segments,
            source_language=source_language or transcription.language or "zh",
            target_language=target_language,
            total_segments=len(translation_segments)
        )
    
    async def translate_extracted_segments(self, segments: List[ExtractedSegment],
                                         target_language: str,
                                         source_language: Optional[str] = None) -> TranslationResult:
        """翻译提取的内容片段"""
        if not segments:
            return TranslationResult([], source_language or "zh", target_language, 0)
        
        # 收集需要翻译的文本
        texts_to_translate = []
        for seg in segments:
            texts_to_translate.append(seg.text)
            # 添加过渡文本
            if hasattr(seg, 'transition_before') and seg.transition_before:
                texts_to_translate.append(seg.transition_before)
            if hasattr(seg, 'transition_after') and seg.transition_after:
                texts_to_translate.append(seg.transition_after)
        
        # 批量翻译
        translated_texts = await self.translate_batch(
            texts_to_translate, target_language, source_language
        )
        
        # 构建翻译片段
        translation_segments = []
        text_index = 0
        
        for seg in segments:
            # 主要文本翻译
            main_translation = translated_texts[text_index] if text_index < len(translated_texts) else seg.text
            text_index += 1
            
            # 过渡文本翻译
            transition_before_trans = None
            transition_after_trans = None
            
            if hasattr(seg, 'transition_before') and seg.transition_before:
                transition_before_trans = translated_texts[text_index] if text_index < len(translated_texts) else seg.transition_before
                text_index += 1
            
            if hasattr(seg, 'transition_after') and seg.transition_after:
                transition_after_trans = translated_texts[text_index] if text_index < len(translated_texts) else seg.transition_after
                text_index += 1
            
            # 创建翻译片段
            translation_seg = TranslationSegment(
                original_text=seg.text,
                translated_text=main_translation,
                source_language=source_language or "zh",
                target_language=target_language,
                segment_id=seg.segment_id,
                speaker_id=seg.speaker_id,
                start_time=seg.start_time,
                end_time=seg.end_time
            )
            
            # 添加过渡文本信息到元数据
            translation_seg.metadata = {}
            if transition_before_trans:
                translation_seg.metadata['transition_before'] = transition_before_trans
            if transition_after_trans:
                translation_seg.metadata['transition_after'] = transition_after_trans
            
            translation_segments.append(translation_seg)
        
        return TranslationResult(
            segments=translation_segments,
            source_language=source_language or "zh",
            target_language=target_language,
            total_segments=len(translation_segments)
        )
    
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


class TranslationManager:
    """翻译管理器 - 统一管理不同的翻译服务"""
    
    def __init__(self, config_path: Optional[str] = None, service: str = "deepl"):
        """
        初始化翻译管理器
        
        Args:
            config_path: 配置文件路径
            service: 翻译服务类型 ("deepl" 或 "siliconflow")
        """
        self.config = get_config(config_path)
        self.service = service.lower()
        self.translator = None
        
        # 初始化翻译器
        self._initialize_translator()
    
    def _initialize_translator(self):
        """初始化翻译器"""
        if self.service == "siliconflow":
            self.translator = SiliconFlowTranslator()
        elif self.service == "deepl":
            self.translator = DeepLTranslator()
        else:
            raise ValueError(f"不支持的翻译服务: {self.service}. 支持: 'deepl', 'siliconflow'")
    
    async def translate_text(self, text: str, target_language: str, 
                           source_language: Optional[str] = None) -> str:
        """翻译文本"""
        return await self.translator.translate_text(text, target_language, source_language)
    
    async def translate_batch(self, texts: List[str], target_language: str,
                            source_language: Optional[str] = None) -> List[str]:
        """批量翻译文本"""
        return await self.translator.translate_batch(texts, target_language, source_language)
    
    async def translate_transcription(self, transcription: TranscriptionResult,
                                    target_language: str,
                                    source_language: Optional[str] = None) -> TranslationResult:
        """翻译转录结果"""
        return await self.translator.translate_transcription(transcription, target_language, source_language)
    
    async def translate_extracted_segments(self, segments: List[ExtractedSegment],
                                         target_language: str,
                                         source_language: Optional[str] = None) -> TranslationResult:
        """翻译提取的内容片段"""
        return await self.translator.translate_extracted_segments(segments, target_language, source_language)
    
    def get_service_info(self) -> Dict:
        """获取翻译服务信息"""
        return {
            "service": self.service,
            "online": True,
            "supports_batch": True,
            "model": getattr(self.translator, 'siliconflow_config', {}).get('model', 'N/A') if self.service == "siliconflow" else "DeepL"
        }
    
    async def close(self):
        """关闭翻译器"""
        if self.translator:
            await self.translator.close()


async def translate_podcast_content(transcription: TranscriptionResult,
                                  target_language: str,
                                  source_language: Optional[str] = None,
                                  config_path: Optional[str] = None,
                                  service: str = "deepl") -> TranslationResult:
    """
    便捷函数：翻译播客内容
    
    Args:
        transcription: 转录结果
        target_language: 目标语言
        source_language: 源语言
        config_path: 配置文件路径
        service: 翻译服务类型 ("deepl" 或 "siliconflow")
        
    Returns:
        翻译结果
    """
    translator = TranslationManager(config_path, service)
    
    try:
        result = await translator.translate_transcription(
            transcription, target_language, source_language
        )
        return result
    finally:
        await translator.close()


async def translate_extracted_content(segments: List[ExtractedSegment],
                                    target_language: str,
                                    source_language: Optional[str] = None,
                                    config_path: Optional[str] = None,
                                    service: str = "deepl") -> TranslationResult:
    """
    便捷函数：翻译提取的内容片段
    
    Args:
        segments: 提取的内容片段
        target_language: 目标语言
        source_language: 源语言
        config_path: 配置文件路径
        service: 翻译服务类型 ("deepl" 或 "siliconflow")
        
    Returns:
        翻译结果
    """
    translator = TranslationManager(config_path, service)
    
    try:
        result = await translator.translate_extracted_segments(
            segments, target_language, source_language
        )
        return result
    finally:
        await translator.close()


def create_translation_client(service: str = "deepl", config_path: Optional[str] = None) -> TranslationManager:
    """
    便捷函数：创建翻译客户端
    
    Args:
        service: 翻译服务类型 ("deepl" 或 "siliconflow")
        config_path: 配置文件路径
        
    Returns:
        翻译管理器实例
    """
    return TranslationManager(config_path, service)