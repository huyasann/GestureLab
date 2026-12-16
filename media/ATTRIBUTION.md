# 仿真动画署名

**素材：** `thumb-grasp-sim.gif`。这是 GestureLab 用 MuJoCo 生成的原创仿真序列（张开、收拢、再张开）；不使用真人影像、用户录制、相机或实机。动作、相机位置、照明和文字为动画制作时的调整。

**底层模型：** Pollen Robotics 的 [AmazingHand Enhanced](https://github.com/pollen-robotics/AmazingHand)，固定使用 [Enhanced Demo，提交 eb78a9d](https://github.com/pollen-robotics/AmazingHand/tree/eb78a9dfa67b1cbba288a021eb21d2b939508b18/AmazingHand_Enhanced/Demo) 中的右手机械模型。该项目的 [许可说明](https://github.com/pollen-robotics/AmazingHand/blob/eb78a9dfa67b1cbba288a021eb21d2b939508b18/AmazingHand_Enhanced/README.md) 标明机械设计为 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，Demo 软件为 [Apache-2.0](https://github.com/pollen-robotics/AmazingHand/blob/eb78a9dfa67b1cbba288a021eb21d2b939508b18/AmazingHand_Enhanced/Demo/LICENSE)。动画按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 发布并保留此署名，不暗示 Pollen Robotics 对本项目背书。

复跑：从仓库根目录运行 `.venv\Scripts\python.exe launch.py render_demo_gif`，须先按 README 完成恢复。