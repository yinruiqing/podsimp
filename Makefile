.PHONY: install test lint format clean dev-install run-example help

# 默认目标
help:
	@echo "PodSimp 开发命令："
	@echo "  install      - 安装项目依赖"
	@echo "  dev-install  - 安装开发依赖"
	@echo "  test         - 运行测试"
	@echo "  test-cov     - 运行测试并生成覆盖率报告"
	@echo "  lint         - 代码检查"
	@echo "  format       - 代码格式化"
	@echo "  clean        - 清理临时文件"
	@echo "  run-example  - 运行示例"
	@echo "  check-config - 检查配置"
	@echo "  build        - 构建分发包"

# 安装依赖
install:
	pip install -r requirements.txt

# 安装开发依赖
dev-install:
	pip install -r requirements.txt
	pip install pytest pytest-asyncio pytest-cov black flake8 mypy

# 运行测试
test:
	pytest tests/ -v

# 运行测试并生成覆盖率报告
test-cov:
	pytest tests/ --cov=src --cov-report=html --cov-report=term-missing

# 代码检查
lint:
	flake8 src/ tests/ main.py
	mypy src/ --ignore-missing-imports

# 代码格式化
format:
	black src/ tests/ main.py

# 清理临时文件
clean:
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -name ".coverage" -delete

# 运行示例（需要示例音频文件）
run-example:
	@echo "请提供示例音频文件路径："
	@echo "python main.py process example.mp3 output.mp3"

# 检查配置
check-config:
	python main.py config-check

# 构建分发包
build:
	python setup.py sdist bdist_wheel

# 一键开发环境设置
setup-dev: dev-install
	@echo "开发环境已设置完成！"
	@echo "运行 'make test' 来验证安装"

# 验证安装
verify:
	python -c "from src.utils.config import get_config; print('配置模块正常')"
	python -c "from src.utils.audio_utils import AudioProcessor; print('音频工具模块正常')"
	python -c "import main; print('主程序模块正常')"
	@echo "所有核心模块验证通过！"