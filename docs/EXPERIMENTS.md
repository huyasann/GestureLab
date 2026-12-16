# 实验与历史入口

根目录只有保留的常用入口。更早版本的 Windows 启动脚本见 `experiments/windows/`，可双击或在 PowerShell 运行。同一时刻只开一个相机程序。

也可以用 `.venv\Scripts\python.exe launch.py <模块名> [参数]` 从仓库根运行任何源码、实验、测试或工具入口。不要求安装项目包或修改系统环境变量。用 `--demo` 的窗口只显示公开样例，不开摄像头。

`tests/` 下保存可重跑的合成/公开图自测。依赖研究权重的可选识别实验不会由默认恢复安装其权重；见 `UPSTREAM.md`。