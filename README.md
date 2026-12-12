# AeroIntercept

### End-to-End Visual UAV Interception in Simulation

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">Simplified Chinese</a>
</p>

<p align="center">
  <a href="#demo"><img src="https://img.shields.io/badge/%E2%96%B6-View%20demos-ff69b4?style=for-the-badge" alt="View demos"></a>
  <a href="https://px4.io/"><img src="https://img.shields.io/badge/PX4-SITL-007ec6.svg" alt="PX4 SITL"></a>
  <a href="https://docs.ros.org/en/humble/"><img src="https://img.shields.io/badge/ROS_2-Humble-97ca00.svg" alt="ROS 2 Humble"></a>
  <a href="https://gazebosim.org/"><img src="https://img.shields.io/badge/Gazebo-Harmonic-97ca00.svg" alt="Gazebo Harmonic"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-BC%20%2F%20PPO-dab100.svg" alt="PyTorch BC / PPO"></a>
</p>

> AeroIntercept is a simulation platform for studying visual tracking and contact interception between UAVs. Researchers can collect expert demonstrations, train vision policies, and compare performance across target motion patterns in the same environment.

---

## Project Overview

The simulation runs on ROS 2, PX4, and Gazebo. One UAV follows a prescribed path while the other responds to onboard images and its own flight state.

- **Vision and flight-state fusion** combines two consecutive RGB frames with the UAV’s linear and angular velocities.
- **End-to-end control** uses ResNet-18, spatial attention, and a Transformer to generate commands without a separate target detector.
- **Policy training** supports expert data collection, behavior cloning (BC), asymmetric Actor-Critic PPO, and model export.
- **Simulation evaluation** covers circular, sinusoidal, smooth random-walk, figure-eight, and stop-and-go trajectories, with separate training and held-out scenarios.

---

## Demo

### 1. Figure-Eight Replay

<div align="center">
  <a href="assets/demos/demo_figure_eight.gif"><img src="assets/demos/demo_figure_eight.gif" alt="Three synchronized views of a figure-eight flight" width="80%"></a>
  <p><em>Minimum separation 0.427 m · t = 2.46 s</em></p>
</div>

The replay synchronizes the onboard view with its attention overlay, the Gazebo spectator view, and a top-down plot of the paths and relative distance.

### 2. Circular and Sinusoidal Flights

<table align="center">
  <tr>
    <td align="center" width="50%"><a href="assets/demos/demo_circle.gif"><img src="assets/demos/demo_circle.gif" alt="Circular flight replay" width="100%"></a><br><strong>Circular</strong></td>
    <td align="center" width="50%"><a href="assets/demos/demo_sinusoidal.gif"><img src="assets/demos/demo_sinusoidal.gif" alt="Sinusoidal flight replay" width="100%"></a><br><strong>Sinusoidal</strong></td>
  </tr>
  <tr>
    <td align="center">Minimum separation 0.486 m · t = 2.36 s</td>
    <td align="center">Minimum separation 0.366 m</td>
  </tr>
</table>

<p align="center"><em>Select any replay to view it at full size.</em></p>

---

## Model Architecture

<p align="center">
  <a href="https://raw.githubusercontent.com/Eaglewzw/AeroIntercept/refs/heads/main/assets/docs/figures/model-architecture-6d-4d.png"><img src="assets/docs/figures/model-architecture-6d-4d.png" alt="Model architecture with six flight-state inputs and four Actor outputs" width="100%"></a>
</p>

### Diagram Symbols and Dimensions

| Diagram label | Symbols and dimensions | Meaning |
| :---: | :---: | :---: |
| **RGB frames** | I<sub>t−1</sub>, I<sub>t</sub> | Previous and current RGB frames, each 640 × 640 pixels. |
| **Flight state · Linear velocity** | v = (v<sub>x</sub>, v<sub>y</sub>, v<sub>z</sub>) | Three components of the UAV’s current velocity along the x, y, and z axes. |
| **Flight state · Angular velocity** | ω = (ω<sub>x</sub>, ω<sub>y</sub>, ω<sub>z</sub>) | Three components of the UAV’s current angular velocity about the x, y, and z axes. |
| **ResNet-18** | F<sub>t−1</sub>, F<sub>t</sub> | Multiscale visual features extracted from the previous and current frames. |
| **Two-frame Transformer** | 2 frames of features + 6D flight state | Combines visual features with the UAV’s own motion. The Actor receives no target ground truth. |
| **Yaw feedback** | Green arrow | Yaw feedback from spatial attention. |
| **Actor output · 3D velocity** | v<sub>x,cmd</sub>, v<sub>y,cmd</sub>, v<sub>z,cmd</sub> | Three commanded velocity components, one along each axis. |
| **Actor output · Yaw rate** | ψ̇<sub>cmd</sub> | One command for the rate of change of heading. |

The subscript **cmd** distinguishes the Actor’s **four commands** from the UAV’s **six state variables**. The auxiliary heads and separate PPO Critic below the dashed line are used only during training.

---

## Closed-Loop Simulation Results

In the Gazebo park scene, an episode counts as a success if the two x500 UAVs touch or their centers come within 0.5 m of each other.

| Target motion | Seed 10000 | Seed 11000 | Total | Success rate |
| :---: | :---: | :---: | :---: | :---: |
| Circular | 3/4 | 3/4 | 6/8 | 75% |
| Sinusoidal | 4/4 | 3/4 | 7/8 | 87.5% |
| Random Walk | 3/4 | 1/4 | 4/8 | 50% |
| Figure Eight | 4/4 | 3/4 | 7/8 | 87.5% |
| Stop and Go | 3/4 | 4/4 | 7/8 | 87.5% |
| **Overall** | **17/20** | **14/20** | **31/40** | **77.5%** |

[Episode results and acceptance criteria](assets/docs/RESULTS.md)

---

## Quick Start

Follow the [Usage Guide](assets/docs/GUIDE.md) to set up the environment and check the local paths in the [configuration](configs/gazebo_feedback.yaml).
The repository includes the model checkpoint at `assets/models/best.pt`.

Run the following commands from the project root.

```bash
conda activate AeroIntercept

python -m aerointercept.gazebo.scripts.evaluate \
  --launch --device cuda:0 \
  --config configs/gazebo_feedback.yaml \
  --checkpoint assets/models/best.pt \
  --mode circle --episodes 4 --seed 10016 \
  --output "artifacts/runs/experiments/demo_$(date +%Y%m%d_%H%M%S)/evaluation.json"
```
