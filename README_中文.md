# MuJoCo 原生闭环实验代码

用 VS Code 打开整个 `mujoco_handoff_code` 文件夹。建议 Python 3.11；在终端执行 `python -m venv .venv`，激活虚拟环境后运行 `python -m pip install -r requirements.txt`。本包由论文 v14 的原生车辆研究代码和一例真实保存的 MuJoCo 轨迹组成。`PACKAGE_MANIFEST.json` 记录每个文件的 SHA-256。

## 先看一遍

1. `python viewer.py --base examples --seed 85001 --method role_minorant` 回放随包实例。`viewer.py` 读取保存的 `qpos/qvel`，调用 `mj_forward` 渲染；这是回放，不是重新积分。空格暂停，方向键前后跳 2 秒，`C` 切车载相机，`L` 显隐拓扑线。需要可用的图形桌面。
2. `python run_demo.py --seed 85001 --method role_minorant` 新运行一次完整闭环；结果写到 `runs/demo/85001/role_minorant/`，原实例不会被覆盖。MuJoCo 在 `plant_native_v2.py` 中以 1.25 ms 子步调用 `mj_step`。车辆控制周期为 100 ms。
3. `python viewer.py --base runs/demo --seed 85001 --method role_minorant` 回放你自己刚运行的轨迹。

正式 12 世界、三方法实验入口是 `python study_v2.py --out replication_new`。它会执行 36 次原生闭环，时间较长。单次实验和正式批次都使用同一个 `integration_v2.py` 桥接层与 `vendor_controller/` 中的认证代码。模型失配的单世界示例是 `python run_mismatch.py --seed 95001`；省略 `--seed` 会执行六世界乘五条件共 30 次，耗时更长。失配脚本只修改 MuJoCo 植物端参数，控制器与认证器继续使用名义参数。

## 从哪里开始读代码

| 文件 | 作用 |
| --- | --- |
| `plant_native_v2.py` | 12 辆四轮车的 MuJoCo 模型、前轮转向、悬架、接触、驱动与刹车、地形和真实状态采样。 |
| `integration_v2.py` | 把 MuJoCo 的测量状态、几何相机和无线通信接入上层控制器；在每个周期执行控制和认证。 |
| `vendor_controller/algorithm.py` | 候选车辆、路径、槽位与连接锚点的共同提议。 |
| `vendor_controller/role_gate.py` 和 `role_portfolio.py` | 决定新连接权重是否可以推进；按计算预算调用逐边、Taylor 或方向共享认证。 |
| `vendor_controller/minorant_certificate.py`、`fast_shared_certificate.py` | 共享位置几何下界和数值认证。 |
| `vendor_controller/experiment.py` | 任务主循环、就位、软连接、离队、约束和完成条件。 |
| `study_v2.py` | 冻结的12世界三方法批次，含协议和源文件哈希检查。 |
| `run_mismatch.py` | v14 的植物端模型失配研究。 |

实例在 `examples/85001/role_minorant/`，含场景、拓扑决策、物理轨迹、MuJoCo 的 `model.xml`、`hfield.npy`、状态与遥测。随包只放这一例以方便查看；完整历史批次仍在原工作区。`MODEL.md` 有具体车辆和传感模型。

本包使用已冻结的原始控制器源码，保留第三方 OMRS 源码及其 BSD `LICENSE`；本原生三方法批次没有调用 OMRS 完整控制器。MuJoCo 成功运行和采样约束检查不等于实车验证或连续时间安全证明。

## 许可证

本项目自有代码采用 MIT License，见根目录 `LICENSE`。

`vendor_controller/references/omrs_source/` 下的第三方 OMRS 源码继续适用其原有的 BSD 3-Clause License，见该目录中的 `LICENSE`。该第三方许可不因本项目的 MIT 许可而改变。
