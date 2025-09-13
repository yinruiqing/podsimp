# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

PodSimp is a Python-based intelligent podcast audio processing tool that extracts key content from podcast episodes, removing filler content like small talk and creating condensed versions with AI-generated narration to maintain flow. The tool can compress 60-minute podcasts to 15-25 minutes while preserving core information.

## Development Commands

```bash
# Development setup
make dev-install          # Install dev dependencies  
make setup-dev           # Full dev environment setup
make verify              # Verify all modules work

# Testing
make test                # Run all tests
make test-cov           # Run tests with coverage
pytest tests/test_audio_utils.py  # Run specific test file
pytest tests/test_translation.py  # Run translation tests

# Code quality
make lint               # Run flake8 and mypy checks
make format             # Format code with black
black src/ tests/ main.py  # Format specific paths

# Running the application  
python main.py process input.mp3 output.mp3  # Basic podcast processing
python main.py process input.mp3 output.mp3 --asr-type paraformer  # Use offline Paraformer ASR
python main.py translate input.mp3 output.mp3 EN  # Translate to English
python main.py translate input.mp3 output.mp3 EN --asr-type paraformer  # Translate with offline ASR
python main.py process input.mp3 output.mp3 --translate-to EN  # Process with translation
python main.py batch input_dir/ output_dir/ --asr-type paraformer  # Batch processing with offline ASR
make run-example        # Shows example usage
make check-config       # Validate API configurations

# Cleanup
make clean              # Remove temporary files
```

## Core Architecture

### Processing Pipeline
The main processing pipeline (`src.pipeline.processor.PodcastProcessor`) orchestrates:

1. **Audio Loading**: Uses `librosa` and `pydub` for format handling
2. **Speaker Diarization**: `pyannote-audio` separates speakers into segments  
3. **Speech Recognition**: Alibaba Cloud API (online) or Paraformer (offline) transcribes with timestamps
4. **Content Analysis**: SiliconFlow LLM scores segment importance
5. **Segment Extraction**: Filters segments by importance threshold
6. **Narration Generation**: FishAudio TTS creates transitions
7. **Audio Assembly**: Combines segments with narration seamlessly

### Configuration System
- Main config in `config.yaml` with API keys and processing parameters
- Environment variable overrides via `.env` file
- Pydantic models for validation in `src.utils.config`
- Support for different voice IDs, languages, and processing options

### CLI Interface
Built with Click + Rich for user-friendly experience:
- `python main.py process` - Main processing command
- `python main.py batch` - Batch processing multiple files
- `python main.py config-check` - Validate configuration
- `python main.py info` - Show audio file information

## Key Modules

### Audio Processing (`src.audio_processing/`)
- **diarization.py**: Speaker separation using pyannote-audio
- **transcription.py**: ASR integration with Alibaba Cloud (online) and Paraformer (offline) options
- **synthesis.py**: FishAudio TTS for narration generation
- **voice_cloning.py**: Advanced voice synthesis features

### Content Analysis (`src.content_analysis/`)  
- **llm_analyzer.py**: SiliconFlow API integration for content scoring
- **segment_extractor.py**: Logic for extracting high-value segments
- **translator.py**: DeepL integration for multilingual support

### Pipeline (`src.pipeline/`)
- **processor.py**: Main orchestration class with async processing
- **assembler.py**: Audio segment combination and output generation

### Utilities (`src.utils/`)
- **config.py**: Configuration management with Pydantic validation
- **audio_utils.py**: Audio manipulation utilities and format conversion
- **logger.py**: Structured logging system

## ASR (Speech Recognition) Options

The system supports two ASR backends:

### Alibaba Cloud ASR (Online)
- **Default option** for high-quality Chinese speech recognition
- Requires API credentials in `config.yaml`
- Best accuracy for podcast content
- Supports real-time processing

### Paraformer ASR (Offline)
- **Offline option** using ModelScope Paraformer model
- No API keys required, fully local processing
- Based on `iic/speech_paraformer-large-vad-punc_asr_nat-zh-cn-16k-common-vocab8404-pytorch`
- Supports VAD (Voice Activity Detection) and punctuation
- Requires `pip install modelscope` dependency

### Usage
```bash
# Use online Alibaba Cloud ASR (default)
python main.py process input.mp3 output.mp3

# Use offline Paraformer ASR
python main.py process input.mp3 output.mp3 --asr-type paraformer

# Batch processing with offline ASR
python main.py batch input_dir/ output_dir/ --asr-type paraformer
```

## API Integrations Required

API services require configuration in `config.yaml`:

- **Alibaba Cloud**: `access_key_id`, `access_key_secret`, `app_key` for online speech recognition (optional if using Paraformer)
- **FishAudio**: `api_key` for TTS synthesis  
- **SiliconFlow**: `api_key` for LLM content analysis and translation (when using SiliconFlow as translation service)
- **DeepL**: `api_key` for translation (optional, when using DeepL as translation service)

## Testing Framework

Uses pytest with coverage reporting:
- Unit tests for individual components
- Integration tests for full pipeline
- Translation-specific tests in `tests/test_translation.py`
- Paraformer ASR tests in `tests/test_paraformer.py`
- Test markers: `@slow`, `@integration`, `@unit` 
- Coverage reports in HTML format via `htmlcov/`
- Run `make test-cov` to generate coverage reports

## Translation Feature

### Overview
The translation feature allows converting podcast content to different languages while preserving the original speakers' voice characteristics using AI voice cloning. Two translation services are supported:

1. **DeepL API** - Professional translation service with high accuracy
2. **SiliconFlow LLM** - AI-powered translation using large language models

### Supported Languages
- **English** (EN) - Primary target language
- **German** (DE), **French** (FR), **Spanish** (ES), **Italian** (IT)
- **Japanese** (JA), **Korean** (KO), **Portuguese** (PT), **Russian** (RU)
- **Traditional Chinese** (ZH-TW)

### Translation Workflow
1. **Standard Processing** → Extract key content segments from original podcast
2. **Content Translation** → DeepL API translates segment text to target language
3. **Voice Analysis** → Analyze original speakers' voice characteristics
4. **Voice Mapping** → Map speakers to similar voices in target language
5. **Speech Synthesis** → Generate translated speech using FishAudio TTS with voice cloning
6. **Audio Assembly** → Combine translated segments with transitional narration

### Usage Examples

```bash
# Basic translation command (using DeepL)
python main.py translate podcast.mp3 english_version.mp3 EN

# Translation using SiliconFlow
python main.py translate podcast.mp3 english_version.mp3 EN \
  --translation-service siliconflow

# Translation with custom options
python main.py translate podcast.mp3 output.mp3 EN \
  --source-language zh-CN \
  --translation-service siliconflow \
  --importance-threshold 0.8 \
  --no-voice-cloning \
  --save-intermediate

# Process with translation (alternative syntax)
python main.py process podcast.mp3 output.mp3 \
  --translate-to EN \
  --translation-service siliconflow \
  --no-voice-cloning

# Batch translation (processes all files to English)
python main.py batch input_dir/ output_dir/ \
  --translate-to EN \
  --translation-service siliconflow
```

### Configuration
Translation requires API keys in `config.yaml`:
- **DeepL API** for text translation (when using DeepL service)
- **SiliconFlow API** for LLM-based translation (when using SiliconFlow service) and content analysis
- **FishAudio API** for speech synthesis

You can choose translation service in config.yaml:
```yaml
translation:
  service: "siliconflow"  # or "deepl"
```

### Voice Cloning
- Analyzes pitch, spectral characteristics, gender, and speech patterns
- Maps to target language voices with similar characteristics
- Falls back to default voices if mapping quality is too low
- Preserves speaking style and emotional tone across languages