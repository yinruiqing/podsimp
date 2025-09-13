"""
日志系统模块
提供统一的日志记录功能
"""

import sys
from pathlib import Path
from typing import Optional
from loguru import logger

from .config import get_config


def setup_logging(config_path: Optional[str] = None, log_level: Optional[str] = None):
    """
    设置日志系统
    
    Args:
        config_path: 配置文件路径
        log_level: 日志级别，覆盖配置文件中的设置
    """
    # 移除默认处理器
    logger.remove()
    
    try:
        config = get_config(config_path)
        logging_config = config.logging
    except Exception:
        # 如果无法加载配置，使用默认设置
        logging_config = type('LoggingConfig', (), {
            'level': 'INFO',
            'file': 'logs/podsimp.log',
            'max_size': '10MB',
            'backup_count': 5
        })()
    
    # 使用参数覆盖配置
    level = log_level or logging_config.level
    
    # 控制台输出
    logger.add(
        sys.stdout,
        level=level,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        filter=lambda record: record["level"].name not in ["ERROR", "CRITICAL"]
    )
    
    # 错误输出到stderr
    logger.add(
        sys.stderr,
        level="ERROR",
        format="<red>{time:YYYY-MM-DD HH:mm:ss}</red> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        filter=lambda record: record["level"].name in ["ERROR", "CRITICAL"]
    )
    
    # 文件输出
    log_file = Path(logging_config.file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    
    logger.add(
        log_file,
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
        rotation=logging_config.max_size,
        retention=logging_config.backup_count,
        encoding="utf-8"
    )
    
    logger.info(f"日志系统已初始化，级别: {level}")


def get_logger(name: str = __name__):
    """获取logger实例"""
    return logger.bind(name=name)


# 导出常用的日志记录函数
def info(message: str, **kwargs):
    """记录信息日志"""
    logger.info(message, **kwargs)

def warning(message: str, **kwargs):
    """记录警告日志"""
    logger.warning(message, **kwargs)

def error(message: str, **kwargs):
    """记录错误日志"""
    logger.error(message, **kwargs)

def debug(message: str, **kwargs):
    """记录调试日志"""
    logger.debug(message, **kwargs)

def success(message: str, **kwargs):
    """记录成功日志"""
    logger.success(message, **kwargs)