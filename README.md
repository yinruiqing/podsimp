# PodSimp - 播客音频内容提取和重组工具

PodSimp 是一个智能播客处理工具，能够从播客音频中自动提取重点内容，去除寒暄、填充词等无营养的内容，并通过AI语音合成技术添加过渡旁白，生成流畅的播客精华版。

## 功能特色

- **智能说话人分离**: 使用 pyannote-audio 识别不同说话人
- **多种语音识别**: 支持阿里云在线ASR和Paraformer离线ASR
- **AI内容分析**: 使用硅基流动大模型分析内容重要性
- **智能片段提取**: 基于重要性评分提取关键内容
- **AI语音合成**: 使用 FishAudio TTS 生成过渡旁白
- **多语言翻译**: 支持DeepL翻译与音色克隆的跨语言处理
- **智能音频组装**: 无缝拼接关键片段与合成旁白

## 技术架构

### 核心组件

- **音频处理**: librosa、pydub 进行音频加载、处理和保存
- **说话人分离**: pyannote-audio 实现多说话人识别
- **语音识别**: 阿里云语音识别 API / ModelScope Paraformer 离线模型
- **内容分析**: 硅基流动大模型 API
- **语音合成**: FishAudio TTS API
- **多语言翻译**: DeepL 翻译 API
- **命令行界面**: Click + Rich 提供友好的用户体验

### 处理流程

1. **音频预处理**: 加载和格式化原始播客音频
2. **说话人分离**: 识别不同说话人的语音片段
3. **语音转文字**: 将音频转录为带时间戳的文本
4. **内容分析**: 使用大语言模型分析内容重要性
5. **片段提取**: 提取高价值内容片段
6. **旁白生成**: 为片段间生成过渡性旁白
7. **音频组装**: 组合关键片段和旁白，生成最终音频

## 安装配置

### 环境要求

- Python 3.8+
- FFmpeg (用于音频格式转换)

### 安装步骤

1. 克隆仓库:
```bash
git clone <repository-url>
cd podsimp
```

2. 安装依赖:
```bash
pip install -r requirements.txt
```

3. 配置API密钥:
```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env 文件，填入实际的API密钥
# 或者直接编辑 config.yaml 文件
```

### 配置说明

需要配置以下服务的API密钥：

- **阿里云语音识别**: access_key_id, access_key_secret, app_key (如使用在线ASR)
- **FishAudio TTS**: api_key
- **硅基流动大模型**: api_key
- **DeepL翻译**: api_key (如使用DeepL翻译功能)

**注意**: 
- 如果只使用Paraformer离线ASR，则不需要阿里云配置
- 如果使用硅基流动翻译，则可以不配置DeepL API

## 使用方法

### 基础用法

处理单个播客文件：
```bash
python main.py process input.mp3 output.mp3
```

### 高级选项

```bash
# 使用在线ASR处理
python main.py process input.mp3 output.mp3 \
    --language zh-CN \
    --voice narrator_female \
    --importance-threshold 0.8 \
    --save-intermediate

# 使用离线Paraformer ASR处理
python main.py process input.mp3 output.mp3 \
    --asr-type paraformer \
    --language zh-CN

# 翻译播客到英语（使用DeepL）
python main.py translate input.mp3 output.mp3 EN \
    --asr-type paraformer \
    --voice-cloning

# 翻译播客到英语（使用硅基流动）
python main.py translate input.mp3 output.mp3 EN \
    --translation-service siliconflow \
    --asr-type paraformer \
    --voice-cloning
```

### 批量处理

```bash
python main.py batch /path/to/podcasts /path/to/output \
    --pattern "*.mp3" \
    --max-concurrent 2
```

### 配置检查

```bash
python main.py config-check
```

### 音频信息查看

```bash
python main.py info audio_file.mp3
```

## 参数说明

- `--language, -l`: 语音识别语言代码 (默认: zh-CN)
- `--asr-type`: ASR类型，alibaba(在线) 或 paraformer(离线) (默认: alibaba)
- `--voice, -v`: TTS声音ID
- `--importance-threshold`: 重要性阈值 (0-1, 默认: 0.7)
- `--translate-to, -t`: 目标翻译语言 (如 EN, DE, FR, ES 等)
- `--translation-service`: 翻译服务类型，deepl 或 siliconflow (默认: deepl)
- `--no-voice-cloning`: 禁用音色克隆，使用默认声音
- `--no-diarization`: 跳过说话人分离
- `--no-transcription`: 跳过语音识别  
- `--no-analysis`: 跳过内容分析
- `--no-narration`: 跳过AI旁白生成
- `--output-format`: 输出格式 (mp3/wav/flac)
- `--save-intermediate`: 保存中间处理结果
- `--quiet, -q`: 静默模式

## 配置文件

主要配置项在 `config.yaml` 中：

```yaml
# API配置
alibaba_cloud:
  access_key_id: "your_key"
  access_key_secret: "your_secret"
  app_key: "your_app_key"

fishaudio:
  api_key: "your_api_key"
  voice_id: "default"

siliconflow:
  api_key: "your_api_key"
  model: "deepseek-chat"

deepl:
  api_key: "your_api_key"
  base_url: "https://api-free.deepl.com"

# 音频处理参数
audio:
  sample_rate: 16000
  min_segment_duration: 5.0
  max_segment_duration: 300.0

# 内容分析参数  
content_analysis:
  importance_threshold: 0.7
  context_window: 50
```

## 开发和测试

### 运行测试

```bash
# 运行全部测试
pytest

# 运行特定测试
pytest tests/test_audio_utils.py

# 运行测试并查看覆盖率
pytest --cov=src
```

### 代码检查

```bash
# 代码格式化
black src/

# 代码检查
flake8 src/

# 类型检查
mypy src/
```

## 项目结构

```
podsimp/
├── src/
│   ├── audio_processing/        # 音频处理模块
│   │   ├── diarization.py      # 说话人分离
│   │   ├── transcription.py    # 语音识别(阿里云/Paraformer)
│   │   ├── synthesis.py        # 语音合成
│   │   └── voice_cloning.py    # 音色克隆
│   ├── content_analysis/       # 内容分析模块
│   │   ├── llm_analyzer.py     # 大模型分析
│   │   ├── segment_extractor.py # 片段提取
│   │   └── translator.py       # 翻译功能
│   ├── pipeline/               # 处理管道
│   │   ├── processor.py        # 主处理器
│   │   └── assembler.py        # 音频组装
│   └── utils/                  # 工具模块
│       ├── config.py           # 配置管理
│       ├── audio_utils.py      # 音频工具
│       └── logger.py           # 日志系统
├── tests/                      # 测试用例
├── main.py                     # 命令行入口
├── config.yaml                 # 配置文件
└── requirements.txt            # 依赖列表
```

## 性能优化

- **并发处理**: 支持多文件并发处理
- **分块处理**: 大文件自动分块处理，避免内存溢出
- **缓存机制**: API响应缓存，减少重复请求
- **GPU加速**: 支持CUDA加速的说话人分离

## 使用示例

处理一个60分钟的播客，通常能够：
- 压缩到15-25分钟的精华内容
- 节省60-75%的收听时间
- 保留所有核心信息和观点
- 添加流畅的过渡旁白

## 注意事项

1. **API配额**: 注意各服务商的API调用限制
2. **音频质量**: 建议使用清晰的音频文件以获得最佳效果
3. **处理时间**: 处理时间通常为原音频时长的1-3倍
4. **存储空间**: 中间文件可能占用额外存储空间

## 许可证

本项目采用 MIT 许可证。

## 贡献

欢迎提交 Issue 和 Pull Request！

## 联系方式

如有问题或建议，请通过以下方式联系：
- 提交 GitHub Issue
- 发送邮件到项目维护者

---

**PodSimp** - 让播客收听更高效！