# 上游来源与许可

- [Pollen Robotics / AmazingHand Enhanced](https://github.com/pollen-robotics/AmazingHand/tree/Amazing-Hand-Enhanced/AmazingHand_Enhanced) 是官方硬件说明；仿真取 [固定 Enhanced Demo](https://github.com/pollen-robotics/AmazingHand/tree/eb78a9dfa67b1cbba288a021eb21d2b939508b18/AmazingHand_Enhanced/Demo)。源文件通过 Git blob SHA-1 校验，仓库不复制上游 CAD/代码/许可证文本，恢复时从固定官方来源获取。请阅读恢复后的上游 LICENSE：Demo 软件 Apache-2.0，项目机械设计另有 CC-BY 4.0 条款。
- [MediaPipe](https://github.com/google-ai-edge/mediapipe) 与 [官方示例](https://github.com/google-ai-edge/mediapipe-samples)。默认下载版本固定的 MediaPipe model bundle 和少量官方公开示例（哈希见清单），不在 Git 重新分发图与权重。
- [MMPose](https://github.com/open-mmlab/mmpose)、[rtmlib](https://github.com/Tau-J/rtmlib) 是可选 2D/全身推理路径。若需要可选手部 3D、检测、分类或较重模型，见源清单：本仓库不授予它们的素材或权重再分发许可，也不表示测过完整训练、部署或任意用途。
- WiLoR/HaMeR/AnyHand 的 MANO 资源、Sapiens2 约定未代签、未分发。可选的 YOLO、HaGRID、Sapiens 和扩展 RTMPose3D 资源须分别检查上游模型和数据条款，不随默认恢复下载。
- 此仓库是用户私有源码备份，不因上游引用自动产生对本仓库原创内容的公开授权。