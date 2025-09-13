"""
硅基流动大模型集成模块
用于分析播客内容的重要性和价值
"""

import json
import asyncio
from typing import List, Dict, Optional, Tuple, Union
import httpx
from dataclasses import dataclass

from ..audio_processing.transcription import TranscriptionResult, TranscriptionSegment
from ..utils.config import get_config


@dataclass
class ContentAnalysisResult:
    """内容分析结果"""
    segment_id: str
    importance_score: float  # 0-1之间的重要性分数
    content_type: str  # 'key_content', 'filler', 'transition', 'small_talk'
    summary: str  # 内容摘要
    keywords: List[str]  # 关键词
    reasoning: str  # 判断理由
    
    @property
    def is_important(self) -> bool:
        """是否为重要内容"""
        return self.importance_score >= 0.7 and self.content_type in ['key_content', 'transition']


class SiliconFlowLLMAnalyzer:
    """硅基流动大模型分析器"""
    
    def __init__(self, config_path: Optional[str] = None):
        self.config = get_config(config_path)
        self.siliconflow_config = self.config.siliconflow
        self.content_config = self.config.content_analysis
        
        # 验证配置
        self._validate_config()
        
        # 初始化HTTP客户端
        self.client = httpx.AsyncClient(
            base_url=self.siliconflow_config.base_url,
            timeout=60.0,
            headers={
                "Authorization": f"Bearer {self.siliconflow_config.api_key}",
                "Content-Type": "application/json"
            }
        )
    
    def _validate_config(self):
        """验证配置"""
        if (not self.siliconflow_config.api_key or 
            self.siliconflow_config.api_key.startswith("YOUR_")):
            raise ValueError("硅基流动API密钥未配置")
    
    async def analyze_content_importance(self, transcription: TranscriptionResult) -> List[ContentAnalysisResult]:
        """
        分析转录内容的重要性
        
        Args:
            transcription: 转录结果
            
        Returns:
            内容分析结果列表
        """
        if not transcription.segments:
            return []
        
        # 将转录分段进行分析
        analysis_results = []
        
        # 分批处理，避免单次请求过长
        batch_size = 5
        for i in range(0, len(transcription.segments), batch_size):
            batch_segments = transcription.segments[i:i + batch_size]
            
            try:
                batch_results = await self._analyze_segment_batch(batch_segments)
                analysis_results.extend(batch_results)
            except Exception as e:
                print(f"警告: 分析批次 {i//batch_size} 失败: {e}")
                # 创建默认结果
                for j, segment in enumerate(batch_segments):
                    default_result = ContentAnalysisResult(
                        segment_id=f"segment_{i+j}",
                        importance_score=0.5,  # 中等重要性
                        content_type='key_content',
                        summary=segment.text[:100] + "..." if len(segment.text) > 100 else segment.text,
                        keywords=[],
                        reasoning="分析失败，使用默认评分"
                    )
                    analysis_results.append(default_result)
        
        return analysis_results
    
    async def _analyze_segment_batch(self, segments: List[TranscriptionSegment]) -> List[ContentAnalysisResult]:
        """分析一批转录片段"""
        
        # 构建上下文文本
        context_texts = []
        for i, segment in enumerate(segments):
            speaker_info = f"说话人{segment.speaker_id}: " if segment.speaker_id else ""
            time_info = f"[{segment.start_time:.1f}s-{segment.end_time:.1f}s]"
            context_texts.append(f"{time_info} {speaker_info}{segment.text}")
        
        full_context = "\n".join(context_texts)
        
        # 构建提示词
        prompt = self._build_analysis_prompt(full_context)
        
        # 调用LLM
        response = await self._call_llm(prompt)
        
        # 解析响应
        return self._parse_analysis_response(response, segments)
    
    def _build_analysis_prompt(self, context: str) -> str:
        """构建内容分析的提示词"""
        return f"""你是一个专业的播客内容分析师，请分析以下播客转录内容，判断每个片段的重要性和内容类型。

播客内容：
{context}

请对每个时间片段进行分析，输出JSON格式的结果，包含以下字段：
1. segment_id: 片段标识（使用时间范围）
2. importance_score: 重要性分数（0-1之间的浮点数）
3. content_type: 内容类型，选择以下之一：
   - "key_content": 核心内容、重要观点、有价值的信息
   - "filler": 填充词、重复内容、无意义的内容
   - "transition": 过渡性内容，承上启下的部分
   - "small_talk": 寒暄、闲聊、与主题无关的对话
4. summary: 内容摘要（50字以内）
5. keywords: 关键词列表
6. reasoning: 判断理由（简要说明为什么给出这个评分）

评分标准：
- 0.9-1.0: 非常重要的核心内容、独特见解、关键信息
- 0.7-0.8: 重要内容，有一定价值
- 0.5-0.6: 中等重要性，可保留可删除
- 0.3-0.4: 不太重要，建议删除
- 0.0-0.2: 完全无价值的内容，如寒暄、填充词等

请以JSON数组格式输出结果：
"""
    
    async def _call_llm(self, prompt: str) -> str:
        """调用大模型API"""
        try:
            response = await self.client.post(
                "/v1/chat/completions",
                json={
                    "model": self.siliconflow_config.model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "你是一个专业的播客内容分析师，擅长识别有价值的内容并过滤无用信息。"
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": 0.3,
                    "max_tokens": 2000,
                    "stream": False
                }
            )
            
            response.raise_for_status()
            result = response.json()
            
            return result["choices"][0]["message"]["content"]
            
        except Exception as e:
            raise RuntimeError(f"调用硅基流动API失败: {e}")
    
    def _parse_analysis_response(self, response: str, segments: List[TranscriptionSegment]) -> List[ContentAnalysisResult]:
        """解析LLM分析响应"""
        try:
            # 尝试解析JSON响应
            # 找到JSON数组的开始和结束
            start_idx = response.find('[')
            end_idx = response.rfind(']') + 1
            
            if start_idx == -1 or end_idx == 0:
                raise ValueError("响应中未找到JSON数组")
            
            json_str = response[start_idx:end_idx]
            analysis_data = json.loads(json_str)
            
            results = []
            
            for i, item in enumerate(analysis_data):
                if i >= len(segments):
                    break
                    
                segment = segments[i]
                
                result = ContentAnalysisResult(
                    segment_id=item.get("segment_id", f"segment_{i}"),
                    importance_score=float(item.get("importance_score", 0.5)),
                    content_type=item.get("content_type", "key_content"),
                    summary=item.get("summary", segment.text[:100]),
                    keywords=item.get("keywords", []),
                    reasoning=item.get("reasoning", "无理由")
                )
                
                results.append(result)
            
            return results
            
        except Exception as e:
            print(f"警告: 解析LLM响应失败: {e}")
            # 返回默认结果
            return [
                ContentAnalysisResult(
                    segment_id=f"segment_{i}",
                    importance_score=0.5,
                    content_type='key_content',
                    summary=seg.text[:100],
                    keywords=[],
                    reasoning="解析失败，使用默认值"
                )
                for i, seg in enumerate(segments)
            ]
    
    async def generate_transition_text(self, prev_segment: str, next_segment: str) -> str:
        """
        生成过渡文本，用于连接两个重要片段
        
        Args:
            prev_segment: 前一个片段的文本
            next_segment: 后一个片段的文本
            
        Returns:
            生成的过渡文本
        """
        prompt = f"""请为以下两个播客片段生成简短的过渡文本，让内容更加流畅自然。

前一个片段：
{prev_segment[:200]}...

后一个片段：
{next_segment[:200]}...

要求：
1. 过渡文本要简洁自然，10-30字
2. 能够承上启下，让内容衔接流畅
3. 语调要符合播客的风格
4. 不要重复原内容
5. 直接输出过渡文本，不需要额外说明

过渡文本："""
        
        try:
            response = await self._call_llm(prompt)
            # 清理响应，只保留过渡文本
            transition_text = response.strip().replace("过渡文本：", "").strip()
            
            # 限制长度
            if len(transition_text) > 50:
                transition_text = transition_text[:50] + "..."
            
            return transition_text
            
        except Exception as e:
            print(f"警告: 生成过渡文本失败: {e}")
            return "接下来我们继续聊一聊"
    
    async def summarize_content(self, transcription: TranscriptionResult) -> Dict[str, str]:
        """
        生成内容摘要
        
        Args:
            transcription: 完整转录结果
            
        Returns:
            包含各种摘要的字典
        """
        full_text = transcription.get_full_text()
        
        if len(full_text) > 4000:
            full_text = full_text[:4000] + "..."
        
        prompt = f"""请对以下播客内容进行摘要分析：

播客内容：
{full_text}

请提供以下几种摘要：
1. 一句话摘要（20字以内）
2. 核心观点摘要（100字以内）
3. 详细摘要（300字以内）
4. 主要话题标签（5个以内的关键词）

请以JSON格式输出：
{{
    "one_sentence": "一句话摘要",
    "key_points": "核心观点摘要",
    "detailed": "详细摘要", 
    "tags": ["标签1", "标签2", ...]
}}"""
        
        try:
            response = await self._call_llm(prompt)
            
            # 解析JSON响应
            start_idx = response.find('{')
            end_idx = response.rfind('}') + 1
            
            if start_idx != -1 and end_idx > 0:
                json_str = response[start_idx:end_idx]
                summary_data = json.loads(json_str)
                return summary_data
            else:
                raise ValueError("未找到有效的JSON响应")
                
        except Exception as e:
            print(f"警告: 生成摘要失败: {e}")
            return {
                "one_sentence": "播客内容摘要",
                "key_points": "包含多个讨论话题",
                "detailed": "这是一期包含多个话题讨论的播客节目",
                "tags": ["播客", "讨论"]
            }
    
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


async def analyze_podcast_content(transcription: TranscriptionResult,
                                config_path: Optional[str] = None) -> Tuple[List[ContentAnalysisResult], Dict[str, str]]:
    """
    便捷函数：分析播客内容重要性和生成摘要
    
    Args:
        transcription: 转录结果
        config_path: 配置文件路径
        
    Returns:
        (内容分析结果列表, 摘要字典)
    """
    analyzer = SiliconFlowLLMAnalyzer(config_path)
    
    try:
        # 并行执行内容分析和摘要生成
        content_analysis_task = analyzer.analyze_content_importance(transcription)
        summary_task = analyzer.summarize_content(transcription)
        
        content_analysis, summary = await asyncio.gather(
            content_analysis_task, summary_task
        )
        
        return content_analysis, summary
        
    finally:
        await analyzer.close()