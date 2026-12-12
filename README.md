# AeroIntercept

**English** | [简体中文](README.zh-CN.md)

### End-to-End Interception and Simulation Validation for Autonomous UAVs

<div align="center">

[![Gazebo](https://img.shields.io/badge/Gazebo-Harmonic-F58113.svg)](https://gazebosim.org/)
[![PX4](https://img.shields.io/badge/PX4-SITL-0057B8.svg)](https://px4.io/)
[![ROS 2](https://img.shields.io/badge/ROS_2-Humble-22314E.svg)](https://docs.ros.org/en/humble/)
[![PyTorch](https://img.shields.io/badge/PyTorch-BC%20%2F%20PPO-EE4C2C.svg)](https://pytorch.org/)

</div>

AeroIntercept is a research platform for visual tracking and contact interception of moving UAV targets.
It integrates onboard vision policies, learning algorithms, and Gazebo/PX4 physics simulation
into a trainable and evaluable system. The policy takes consecutive RGB images and the UAV's
own flight state as input, and outputs 3D velocity and yaw-rate commands.

## Key Features

- **Vision and flight-state fusion**: Two RGB frames provide visual information, while linear and angular velocities describe the UAV's own motion.
- **End-to-end control**: ResNet-18 multiscale encoding, spatial attention, and a Transformer jointly produce actions without a separate target detector.
- **Learning and simulation loop**: Includes entry points for expert data collection, behavior cloning (BC), asymmetric Actor-Critic PPO, and model export.
- **Multiple evaluation scenarios**: Supports circular, sinusoidal, smooth random-walk, figure-eight, and stop-and-go target motion, with separate training and held-out scenarios.

## Demo

Synchronized 3-view closed-loop interception demos (**Interceptor FPV with live spatial attention** + **Gazebo 3D spectator view** + **2D top-view trajectory & relative distance**):

<table align="center">
  <tr>
    <td align="center" width="50%">
      <strong>Figure-Eight Target</strong> (<code>min d = 0.427 m</code>, <code>t = 2.46 s</code>)<br>
      <img src="assets/demos/demo_figure_eight.gif" alt="AeroIntercept Figure-Eight 3-view demo" width="100%">
    </td>
    <td align="center" width="50%">
      <strong>Sinusoidal Target</strong> (<code>min d = 0.366 m</code>)<br>
      <img src="assets/demos/demo_sinusoidal.gif" alt="AeroIntercept Sinusoidal 3-view demo" width="100%">
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <strong>Circular Target</strong> (<code>min d = 0.486 m</code>, <code>t = 2.36 s</code>)<br>
      <img src="assets/demos/demo_circle.gif" alt="AeroIntercept Circle 3-view demo" width="100%">
    </td>
    <td align="center" width="50%">
      <strong>More Scenarios</strong><br>
      <!-- Placeholder for 4th demo GIF (e.g., demo_stop_go.gif / demo_random_walk.gif) -->
      <em>Coming Soon</em>
    </td>
  </tr>
</table>

## Model Architecture

![AeroIntercept model architecture: two-frame visual encoding, flight-state fusion, action output, and a separate Critic](assets/docs/figures/current_model_architecture.png)

The Actor takes two **640 × 640 RGB** frames and a **6-dimensional flight state**
(three-axis linear velocity and three-axis angular velocity). ResNet-18 multiscale encoding
and a two-frame Transformer fuse these inputs to produce control actions. Image attention
provides yaw feedback, and auxiliary prediction heads are used only for training supervision.
A separate Critic is used only during PPO training; target ground truth is never fed to the Actor.

## Simulation Environment

Built on **Gazebo Harmonic + PX4 SITL + ROS 2 Humble**, the environment features two x500 UAVs
in a park scene. The target follows constrained cooperative motion, while the interceptor
executes policy velocity commands through the PX4 Offboard interface.
Each episode starts with approximately **10 m** between the UAV centers. Success is defined
as physical contact or a minimum center-to-center distance of **≤0.5 m** within a simulation step.

## Closed-Loop Results

The retained checkpoint (adaptive-lead five-mode expert + DAgger corrective BC with horizontal-flip augmentation and near-target weighting) was evaluated on five target motion patterns, with four episodes per pattern (`contact_intercept_v1`):

| Target Motion | Circular | Sinusoidal | Random Walk | Figure Eight | Stop and Go | Overall |
|---|---|---|---|---|---|---|
| Hit Rate (`seed 10000`) | 3/4 (75%) | **4/4 (100%)** | 3/4 (75%) | **4/4 (100%)** | 3/4 (75%) | **17/20 (85%)** |
| Hit Rate (`seed 11000`) | 3/4 (75%) | 3/4 (75%) | 1/4 (25%) | 3/4 (75%) | **4/4 (100%)** | **14/20 (70%)** |

Successful episodes reached contact in an average of **2.31–2.32 s** of simulation time (40-episode combined hit rate: **31/40 = 77.5%**, up from 22/40 = 55.0%; figure-eight improved from 1/8 to **7/8 = 87.5%**).
See [Results and Acceptance Criteria](assets/docs/RESULTS.md) for formal acceptance criteria
and per-episode data.

## Quick Start

Follow the [Usage Guide](assets/docs/GUIDE.md) to set up simulation dependencies and the Python
environment, then verify the machine-specific paths in the
[main configuration](configs/gazebo_feedback.yaml). Datasets and training artifacts are not
distributed through Git. The retained checkpoint, `assets/models/best.pt`, is included in the repository.

From the project root, activate the environment and launch the visual demo:

```bash
conda activate AeroIntercept

python -m aerointercept.gazebo.scripts.evaluate \
  --launch --device cuda:0 \
  --config configs/gazebo_feedback.yaml \
  --checkpoint assets/models/best.pt \
  --mode circle --episodes 4 --seed 10016 \
  --output "artifacts/runs/experiments/demo_$(date +%Y%m%d_%H%M%S)/evaluation.json"
```

Supported `--mode` values are `circle / sinusoidal / random_walk / figure_eight / stop_go`.
Add `--headless` to disable the graphical interface, or press `Ctrl+C` to stop the run.

## Project Structure

| Directory | Contents |
|---|---|
| `aerointercept/` | Policy models, training algorithms, Gazebo/PX4 interfaces, and 3-view evaluation tools |
| `configs/` | Model, training, and simulation configurations |
| `assets/demos/` | Synchronized 3-view interception demo GIFs |
| `assets/models/` | Retained checkpoint (`best.pt`) and training provenance metadata |
| `assets/docs/` | Usage guide, results ledger, and architecture figures |
| `assets/gazebo/` | Gazebo world and UAV model assets |
| `tests/` | Regression and physics-consistency unit tests |

The local `artifacts/` directory stores datasets, trained checkpoints, and evaluation reports
(not distributed through Git). See [Results and Acceptance Criteria](assets/docs/RESULTS.md)
for training results, closed-loop evaluations, and formal acceptance criteria.
