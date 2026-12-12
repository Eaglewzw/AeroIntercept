# AeroIntercept

### 端到端视觉策略的无人机拦截仿真平台 (End-to-End Visual UAV Interception in Simulation)

<p align="center">
  <a href="README.md">English</a> | <strong>中文</strong>
</p>

<p align="center">
  <a href="#效果展示"><img src="https://img.shields.io/badge/%E2%96%B6-%E8%A7%82%E7%9C%8B%E6%BC%94%E7%A4%BA-ff69b4?style=for-the-badge" alt="观看演示"></a>
  <a href="https://px4.io/"><img src="https://img.shields.io/badge/PX4-SITL-007ec6.svg" alt="PX4 SITL"></a>
  <a href="https://docs.ros.org/en/humble/"><img src="https://img.shields.io/badge/ROS_2-Humble-97ca00.svg" alt="ROS 2 Humble"></a>
  <a href="https://gazebosim.org/"><img src="https://img.shields.io/badge/Gazebo-Harmonic-97ca00.svg" alt="Gazebo Harmonic"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-BC%20%2F%20PPO-dab100.svg" alt="PyTorch BC / PPO"></a>
</p>

> AeroIntercept 是一个用于研究无人机视觉跟踪与接触式拦截的仿真平台。研究者可以在同一环境中采集专家数据、训练视觉策略，并比较模型在不同运动场景下的表现。

---

## 项目简介

平台基于 ROS 2、PX4 和 Gazebo 搭建。仿真中，一架无人机按指定轨迹飞行，另一架根据机载图像和自身飞行状态做出响应。

- **视觉与状态融合**：结合连续两帧 RGB 图像和本机的线速度和角速度，为策略提供视觉和运动信息。
- **端到端控制**：ResNet-18、空间注意力和 Transformer 直接生成控制指令，无需独立的目标检测器。
- **策略训练**：支持专家数据采集、行为克隆（BC）、非对称 Actor-Critic PPO 训练和模型导出。
- **仿真评估**：覆盖圆周、正弦、平滑随机游走、八字和启停五种轨迹，区分训练场景与留出测试场景。

---

## 效果展示

### 1. 八字轨迹三视图回放

<div align="center">
  <a href="assets/demos/demo_figure_eight.gif"><img src="assets/demos/demo_figure_eight.gif" alt="八字轨迹三视图回放" width="80%"></a>
  <p><em>最小间距 0.427 m · t = 2.46 s</em></p>
</div>


### 2. 圆周与正弦轨迹对比

<table align="center">
  <tr>
    <td align="center" width="50%"><a href="assets/demos/demo_circle.gif"><img src="assets/demos/demo_circle.gif" alt="圆周轨迹回放" width="100%"></a><br><strong>圆周轨迹</strong></td>
    <td align="center" width="50%"><a href="assets/demos/demo_sinusoidal.gif"><img src="assets/demos/demo_sinusoidal.gif" alt="正弦轨迹回放" width="100%"></a><br><strong>正弦轨迹</strong></td>
  </tr>
  <tr>
    <td align="center">最小间距 0.486 m · t = 2.36 s</td>
    <td align="center">最小间距 0.366 m</td>
  </tr>
</table>

---

## 模型架构

<p align="center">
  <a href="https://raw.githubusercontent.com/Eaglewzw/AeroIntercept/refs/heads/main/assets/docs/figures/model-architecture-6d-4d.png"><img src="assets/docs/figures/model-architecture-6d-4d.png" alt="模型架构图，含六维飞行状态与四维输出" width="100%"></a>
</p>

### 图中符号与参数

| 图中标注 | 符号与维度 | 含义 |
| :---: | :---: | :---: |
| **RGB frames** | I<sub>t−1</sub>、I<sub>t</sub> | 前一帧和当前帧，每帧为 640 × 640 像素的 RGB 图像。 |
| **Flight state · 线速度** | v = (v<sub>x</sub>, v<sub>y</sub>, v<sub>z</sub>) | 本机沿 x、y、z 三个轴的线速度，共 3 维。 |
| **Flight state · 角速度** | ω = (ω<sub>x</sub>, ω<sub>y</sub>, ω<sub>z</sub>) | 本机绕 x、y、z 三个轴的角速度，共 3 维。 |
| **ResNet-18** | F<sub>t−1</sub>、F<sub>t</sub> | 从两帧图像中分别提取的多尺度视觉特征。 |
| **Two-frame Transformer** | 2 帧特征 + 6 维飞行状态 | 融合视觉特征与本机运动信息。Actor 不接收目标真值。 |
| **Yaw feedback** | 图中绿色箭头 | 空间注意力提供的偏航反馈。 |
| **Actor output · 3D velocity** | v<sub>x,cmd</sub>、v<sub>y,cmd</sub>、v<sub>z,cmd</sub> | 分别为 x、y、z 三个轴的速度指令，共 3 维。 |
| **Actor output · Yaw rate** | ψ̇<sub>cmd</sub> | 偏航角速度指令，共 1 维，表示航向角的变化率。 |

表中用下标 **cmd** 区分 Actor 的 **4 维指令**与本机的 **6 维状态**。虚线下方的辅助预测头和独立的 PPO Critic 仅用于训练。

---

## 闭环仿真结果

在 Gazebo 公园场景中，两架 x500 无人机接触或最小中心距不超过 0.5 m 即判定成功。

| 目标轨迹 | 种子 10000 | 种子 11000 | 合计 | 成功率 |
| :---: | :---: | :---: | :---: | :---: |
| 圆周 | 3/4 | 3/4 | 6/8 | 75% |
| 正弦 | 4/4 | 3/4 | 7/8 | 87.5% |
| 随机游走 | 3/4 | 1/4 | 4/8 | 50% |
| 八字 | 4/4 | 3/4 | 7/8 | 87.5% |
| 启停 | 3/4 | 4/4 | 7/8 | 87.5% |
| **总体** | **17/20** | **14/20** | **31/40** | **77.5%** |

[查看逐回合数据与验收标准](assets/docs/RESULTS.md)

---

## 快速上手

按[使用指南](assets/docs/GUIDE.md)配置环境，核对[主配置](configs/gazebo_feedback.yaml)中的本机路径。仓库已包含模型权重 `assets/models/best.pt`。

在项目根目录运行以下命令。

```bash
conda activate AeroIntercept

python -m aerointercept.gazebo.scripts.evaluate \
  --launch --device cuda:0 \
  --config configs/gazebo_feedback.yaml \
  --checkpoint assets/models/best.pt \
  --mode circle --episodes 4 --seed 10016 \
  --output "artifacts/runs/experiments/demo_$(date +%Y%m%d_%H%M%S)/evaluation.json"
```
