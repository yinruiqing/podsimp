#!/usr/bin/env python3
"""
PodSimp - 播客音频内容提取和重组工具
主程序入口
"""

import asyncio
import sys
import argparse
from pathlib import Path
from typing import Optional
import signal

import click
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TimeRemainingColumn
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

from src.pipeline.processor import PodcastProcessor, ProcessingOptions, ProcessingProgress
from src.utils.config import get_config_manager
from src.utils.audio_utils import format_duration


console = Console()
current_processor: Optional[PodcastProcessor] = None


def signal_handler(signum, frame):
    """处理中断信号"""
    console.print("\n[yellow]正在中断处理...[/yellow]")
    sys.exit(0)


signal.signal(signal.SIGINT, signal_handler)


@click.group()
@click.version_option(version="1.0.0", prog_name="PodSimp")
def cli():
    """PodSimp - 播客音频内容提取和重组工具
    
    从播客音频中提取重点内容，去除寒暄和无营养内容，
    生成带有AI旁白的精华版音频。
    """
    pass


@cli.command()
@click.argument('input_file', type=click.Path(exists=True, path_type=Path))
@click.argument('output_file', type=click.Path(path_type=Path))
@click.option('--config', '-c', type=click.Path(exists=True), help='配置文件路径')
@click.option('--language', '-l', default='zh-CN', help='语音识别语言代码')
@click.option('--voice', '-v', help='TTS声音ID')
@click.option('--no-diarization', is_flag=True, help='跳过说话人分离')
@click.option('--no-transcription', is_flag=True, help='跳过语音识别')
@click.option('--no-analysis', is_flag=True, help='跳过内容分析')
@click.option('--no-narration', is_flag=True, help='跳过AI旁白生成')
@click.option('--translate-to', '-t', help='目标翻译语言 (如 EN, DE, FR, ES, IT, JA, KO)')
@click.option('--translation-service', default='deepl', type=click.Choice(['deepl', 'siliconflow']), help='翻译服务: deepl 或 siliconflow')
@click.option('--no-voice-cloning', is_flag=True, help='禁用音色克隆，使用默认声音')
@click.option('--asr-type', default='alibaba', type=click.Choice(['alibaba', 'paraformer']), help='ASR类型: alibaba(在线) 或 paraformer(离线)')
@click.option('--importance-threshold', type=float, default=0.7, help='重要性阈值(0-1)')
@click.option('--output-format', default='mp3', type=click.Choice(['mp3', 'wav', 'flac']), help='输出格式')
@click.option('--save-intermediate', is_flag=True, help='保存中间处理结果')
@click.option('--quiet', '-q', is_flag=True, help='静默模式')
def process(input_file: Path, output_file: Path, config: Optional[Path], 
           language: str, voice: Optional[str], no_diarization: bool,
           no_transcription: bool, no_analysis: bool, no_narration: bool,
           translate_to: Optional[str], translation_service: str, no_voice_cloning: bool, asr_type: str,
           importance_threshold: float, output_format: str, 
           save_intermediate: bool, quiet: bool):
    """处理播客文件，生成精华版"""
    
    # 验证输入
    if not input_file.exists():
        console.print(f"[red]错误: 输入文件不存在 {input_file}[/red]")
        sys.exit(1)
    
    # 创建输出目录
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 显示处理信息
    if not quiet:
        _show_processing_info(input_file, output_file, {
            'diarization': not no_diarization,
            'transcription': not no_transcription,
            'analysis': not no_analysis,
            'narration': not no_narration,
            'translation': bool(translate_to),
            'target_language': translate_to.upper() if translate_to else None,
            'voice_cloning': not no_voice_cloning
        })
    
    # 验证翻译语言
    if translate_to:
        supported_languages = ["EN", "DE", "FR", "ES", "IT", "JA", "KO", "PT", "RU", "ZH-TW"]
        if translate_to.upper() not in supported_languages:
            console.print(f"[red]错误: 不支持的翻译语言 '{translate_to}'. 支持的语言: {', '.join(supported_languages)}[/red]")
            sys.exit(1)
    
    # 创建处理选项
    options = ProcessingOptions(
        input_file=input_file,
        output_file=output_file,
        enable_diarization=not no_diarization,
        enable_transcription=not no_transcription,
        enable_content_analysis=not no_analysis,
        enable_narration=not no_narration,
        enable_translation=bool(translate_to),
        language=language,
        voice_id=voice,
        min_importance_score=importance_threshold,
        asr_type=asr_type,
        target_language=translate_to.upper() if translate_to else None,
        preserve_original_voices=not no_voice_cloning,
        translation_service=translation_service,
        output_format=output_format,
        save_intermediate=save_intermediate
    )
    
    # 执行处理
    asyncio.run(_process_with_progress(options, config, quiet))


async def _process_with_progress(options: ProcessingOptions, 
                               config_path: Optional[Path], quiet: bool):
    """带进度显示的处理"""
    global current_processor
    
    try:
        # 创建处理器
        processor = PodcastProcessor(str(config_path) if config_path else None)
        current_processor = processor
        
        # 估算处理时间
        if not quiet:
            estimates = processor.get_processing_estimate(options.input_file)
            console.print(f"[blue]预计处理时间: {estimates['total']:.1f} 分钟[/blue]\n")
        
        # 设置进度显示
        if not quiet:
            with Progress(
                SpinnerColumn(),
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
                TimeRemainingColumn(),
                console=console
            ) as progress:
                
                task = progress.add_task("初始化...", total=100)
                
                def update_progress(prog: ProcessingProgress):
                    progress.update(
                        task,
                        completed=prog.progress * 100,
                        description=prog.message
                    )
                
                processor.set_progress_callback(update_progress)
                result = await processor.process_podcast(options)
        else:
            result = await processor.process_podcast(options)
        
        # 显示结果
        if result.success:
            _show_success_result(result, quiet)
        else:
            _show_error_result(result)
            sys.exit(1)
    
    except KeyboardInterrupt:
        console.print("\n[yellow]处理被用户中断[/yellow]")
        sys.exit(0)
    except Exception as e:
        console.print(f"\n[red]处理失败: {e}[/red]")
        sys.exit(1)
    finally:
        current_processor = None


@cli.command()
@click.argument('input_file', type=click.Path(exists=True, path_type=Path))  
@click.argument('output_file', type=click.Path(path_type=Path))
@click.argument('target_language', type=click.Choice(['EN', 'DE', 'FR', 'ES', 'IT', 'JA', 'KO', 'PT', 'RU', 'ZH-TW'], case_sensitive=False))
@click.option('--config', '-c', type=click.Path(exists=True), help='配置文件路径')
@click.option('--source-language', '-s', default='zh-CN', help='源语言代码 (默认: zh-CN)')
@click.option('--voice-cloning/--no-voice-cloning', default=True, help='启用/禁用音色克隆 (默认: 启用)')
@click.option('--translation-service', default='deepl', type=click.Choice(['deepl', 'siliconflow']), help='翻译服务: deepl 或 siliconflow')
@click.option('--asr-type', default='alibaba', type=click.Choice(['alibaba', 'paraformer']), help='ASR类型: alibaba(在线) 或 paraformer(离线)')
@click.option('--importance-threshold', type=float, default=0.7, help='重要性阈值(0-1) (默认: 0.7)')
@click.option('--save-intermediate', is_flag=True, help='保存中间处理结果')
@click.option('--quiet', '-q', is_flag=True, help='静默模式')
def translate(input_file: Path, output_file: Path, target_language: str, config: Optional[Path],
             source_language: str, voice_cloning: bool, translation_service: str, asr_type: str, 
             importance_threshold: float, save_intermediate: bool, quiet: bool):
    """翻译播客到指定语言
    
    将播客内容翻译到目标语言，并使用相似音色进行语音合成。
    
    示例:
        podsimp translate podcast.mp3 translated.mp3 EN
        podsimp translate podcast.mp3 japanese.mp3 JA --no-voice-cloning
    """
    # 验证输入
    if not input_file.exists():
        console.print(f"[red]错误: 输入文件不存在 {input_file}[/red]")
        sys.exit(1)
    
    # 创建输出目录
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    # 显示翻译信息
    if not quiet:
        console.print(Panel.fit(
            f"[bold]翻译播客[/bold]\n"
            f"从 [cyan]{source_language}[/cyan] 翻译到 [green]{target_language.upper()}[/green]\n"
            f"输入: {input_file}\n"
            f"输出: {output_file}\n"
            f"音色克隆: {'✓' if voice_cloning else '✗'}",
            title="翻译任务",
            border_style="blue"
        ))
    
    # 创建处理选项
    options = ProcessingOptions(
        input_file=input_file,
        output_file=output_file,
        enable_diarization=True,  # 翻译需要说话人分离
        enable_transcription=True,  # 翻译需要转录
        enable_content_analysis=True,  # 翻译需要内容分析
        enable_narration=True,  # 启用旁白
        enable_translation=True,
        language=source_language,
        target_language=target_language.upper(),
        preserve_original_voices=voice_cloning,
        min_importance_score=importance_threshold,
        translation_service=translation_service,
        asr_type=asr_type,
        output_format='mp3',
        save_intermediate=save_intermediate
    )
    
    # 执行处理
    asyncio.run(_process_with_progress(options, config, quiet))


@cli.command()
@click.argument('input_dir', type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument('output_dir', type=click.Path(path_type=Path))
@click.option('--pattern', default='*.mp3', help='文件匹配模式')
@click.option('--config', '-c', type=click.Path(exists=True), help='配置文件路径')
@click.option('--language', '-l', default='zh-CN', help='语音识别语言代码')
@click.option('--asr-type', default='alibaba', type=click.Choice(['alibaba', 'paraformer']), help='ASR类型: alibaba(在线) 或 paraformer(离线)')
@click.option('--translate-to', '-t', help='目标翻译语言 (如 EN, DE, FR, ES, IT, JA, KO)')
@click.option('--translation-service', default='deepl', type=click.Choice(['deepl', 'siliconflow']), help='翻译服务: deepl 或 siliconflow')
@click.option('--max-concurrent', type=int, default=2, help='最大并发处理数')
def batch(input_dir: Path, output_dir: Path, pattern: str, 
         config: Optional[Path], language: str, asr_type: str, 
         translate_to: Optional[str], translation_service: str, max_concurrent: int):
    """批量处理多个播客文件"""
    
    # 查找输入文件
    input_files = list(input_dir.glob(pattern))
    
    if not input_files:
        console.print(f"[red]在 {input_dir} 中没有找到匹配 {pattern} 的文件[/red]")
        sys.exit(1)
    
    console.print(f"[blue]找到 {len(input_files)} 个文件待处理[/blue]")
    
    # 创建基础选项
    base_options = ProcessingOptions(
        input_file=Path(),  # 占位符
        output_file=Path(),  # 占位符
        language=language,
        asr_type=asr_type,
        enable_translation=bool(translate_to),
        target_language=translate_to.upper() if translate_to else None,
        translation_service=translation_service
    )
    
    # 执行批处理
    asyncio.run(_batch_process(input_files, output_dir, base_options, 
                              config, max_concurrent))


async def _batch_process(input_files: list, output_dir: Path, 
                        base_options: ProcessingOptions, 
                        config_path: Optional[Path], max_concurrent: int):
    """执行批量处理"""
    processor = PodcastProcessor(str(config_path) if config_path else None)
    
    try:
        results = await processor.process_batch(input_files, output_dir, base_options)
        
        # 显示批处理结果
        _show_batch_results(results)
        
    except Exception as e:
        console.print(f"[red]批处理失败: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.option('--config', '-c', type=click.Path(exists=True), help='配置文件路径')
def config_check(config: Optional[Path]):
    """检查配置文件"""
    try:
        config_manager = get_config_manager(str(config) if config else None)
        cfg = config_manager.get_config()
        
        # 显示配置信息
        _show_config_info(cfg)
        
        # 验证API凭据
        validation_results = config_manager.validate_api_credentials()
        _show_validation_results(validation_results)
        
    except Exception as e:
        console.print(f"[red]配置检查失败: {e}[/red]")
        sys.exit(1)


@cli.command()
@click.argument('audio_file', type=click.Path(exists=True, path_type=Path))
def info(audio_file: Path):
    """显示音频文件信息"""
    try:
        from src.utils.audio_utils import AudioProcessor
        
        processor = AudioProcessor()
        audio_info = processor.get_audio_info(audio_file)
        
        _show_audio_info(audio_file, audio_info)
        
    except Exception as e:
        console.print(f"[red]获取音频信息失败: {e}[/red]")
        sys.exit(1)


def _show_processing_info(input_file: Path, output_file: Path, features: dict):
    """显示处理信息"""
    table = Table(title="处理配置", show_header=True, header_style="bold blue")
    table.add_column("项目")
    table.add_column("值")
    
    table.add_row("输入文件", str(input_file))
    table.add_row("输出文件", str(output_file))
    table.add_row("说话人分离", "✓" if features['diarization'] else "✗")
    table.add_row("语音识别", "✓" if features['transcription'] else "✗")
    table.add_row("内容分析", "✓" if features['analysis'] else "✗")
    table.add_row("AI旁白", "✓" if features['narration'] else "✗")
    
    # 翻译相关信息
    if features.get('translation'):
        table.add_row("内容翻译", f"✓ → {features['target_language']}")
        table.add_row("音色克隆", "✓" if features.get('voice_cloning') else "✗ (使用默认声音)")
    else:
        table.add_row("内容翻译", "✗")
    
    console.print(table)
    console.print()


def _show_success_result(result, quiet: bool = False):
    """显示成功结果"""
    if quiet:
        console.print(f"处理完成: {result.output_file}")
        return
    
    stats = result.statistics or {}
    
    # 创建结果面板
    result_text = f"""[green]✓ 处理完成！[/green]

[bold]文件信息:[/bold]
• 输出文件: {result.output_file}
• 原始时长: {format_duration(stats.get('original_duration', 0))}
• 精华时长: {format_duration(stats.get('final_duration', 0))}
• 压缩比例: {stats.get('compression_ratio', 0):.1%}
• 节省时间: {stats.get('time_saved_minutes', 0):.1f} 分钟

[bold]处理统计:[/bold]
• 处理时间: {stats.get('processing_time_minutes', 0):.1f} 分钟
• 识别说话人: {stats.get('speakers_detected', 0)} 个
• 提取片段: {stats.get('segments_extracted', 0)} 个
"""
    
    panel = Panel(result_text, title="处理结果", border_style="green")
    console.print(panel)


def _show_error_result(result):
    """显示错误结果"""
    error_text = f"[red]✗ 处理失败[/red]\n\n{result.error_message}"
    panel = Panel(error_text, title="错误信息", border_style="red")
    console.print(panel)


def _show_batch_results(results):
    """显示批处理结果"""
    successful = sum(1 for r in results if r.success)
    failed = len(results) - successful
    
    table = Table(title="批处理结果", show_header=True)
    table.add_column("文件")
    table.add_column("状态")
    table.add_column("耗时")
    table.add_column("压缩比")
    
    for result in results:
        if result.success:
            compression = f"{result.statistics.get('compression_ratio', 0):.1%}" if result.statistics else "N/A"
            processing_time = f"{result.processing_time:.1f}s" if result.processing_time else "N/A"
            table.add_row(
                str(result.output_file.name) if result.output_file else "N/A",
                "[green]成功[/green]",
                processing_time,
                compression
            )
        else:
            table.add_row(
                "N/A",
                "[red]失败[/red]",
                "N/A",
                "N/A"
            )
    
    console.print(table)
    console.print(f"\n[green]成功: {successful}[/green] | [red]失败: {failed}[/red]")


def _show_config_info(config):
    """显示配置信息"""
    table = Table(title="配置信息", show_header=True)
    table.add_column("服务")
    table.add_column("配置状态")
    
    # 阿里云
    alibaba_status = "✓ 已配置" if config.alibaba_cloud.access_key_id != "YOUR_ACCESS_KEY_ID" else "✗ 未配置"
    table.add_row("阿里云语音识别", alibaba_status)
    
    # FishAudio
    fish_status = "✓ 已配置" if config.fishaudio.api_key != "YOUR_FISHAUDIO_API_KEY" else "✗ 未配置"
    table.add_row("FishAudio TTS", fish_status)
    
    # 硅基流动
    silicon_status = "✓ 已配置" if config.siliconflow.api_key != "YOUR_SILICONFLOW_API_KEY" else "✗ 未配置"
    table.add_row("硅基流动大模型", silicon_status)
    
    console.print(table)


def _show_validation_results(validation_results):
    """显示验证结果"""
    console.print("\n[bold]API凭据验证结果:[/bold]")
    
    for service, is_valid in validation_results.items():
        status = "[green]✓ 有效[/green]" if is_valid else "[red]✗ 无效或未配置[/red]"
        console.print(f"• {service}: {status}")


def _show_audio_info(audio_file: Path, audio_info: dict):
    """显示音频文件信息"""
    table = Table(title=f"音频文件信息 - {audio_file.name}")
    table.add_column("属性")
    table.add_column("值")
    
    table.add_row("文件路径", str(audio_file))
    table.add_row("时长", format_duration(audio_info.get('duration', 0)))
    table.add_row("采样率", f"{audio_info.get('sample_rate', 0)} Hz")
    table.add_row("声道数", str(audio_info.get('channels', 0)))
    table.add_row("格式", audio_info.get('format', 'Unknown'))
    table.add_row("文件大小", f"{audio_info.get('size_bytes', 0) / 1024 / 1024:.1f} MB")
    
    console.print(table)


if __name__ == '__main__':
    cli()