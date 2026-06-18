# LLM-agent 服务调度仿真不稳定性 Demo

这是一个最小可运行的 Python research demo，用来观察：在固定服务调度场景中，即使关闭外生随机性，由 LLM 充当的调度员 agent 是否仍会产生单步决策不稳定，以及这种差异是否会在多轮闭环系统中放大。

默认模型为 DeepSeek API 的 `deepseek-v4-flash`，通过 OpenAI SDK 兼容格式调用。代码不会硬编码 API key。

## 安装

推荐 Python >= 3.10。

本项目目录内已经可以使用专用 conda 环境 `.conda`。如果在本机运行：

```bash
conda activate ./llm_agent_service_sim/.conda
```

如果你在 `llm_agent_service_sim/` 目录内：

```bash
conda activate ./.conda
```

也可以自行安装依赖：

```bash
pip install -r requirements.txt
```

## 配置 API key

```bash
cp .env.example .env
```

然后编辑 `.env`：

```bash
DEEPSEEK_API_KEY=your_real_key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-v4-flash
```

不要把真实 API key 粘贴到公开仓库、prompt 或实验日志中。本项目的 `.gitignore` 已排除 `.env` 和真实输出文件。

## 运行单步实验

```bash
python -m src.run_experiment --experiment single --scenario clear --replications 20 --temperature 0
python -m src.run_experiment --experiment single --scenario conflict --replications 20 --temperature 0
python -m src.run_experiment --experiment single --scenario high_coupled --replications 20 --temperature 0
```

输出包括：

```text
outputs/single_{scenario}_raw.jsonl
outputs/single_{scenario}_summary.csv
outputs/single_{scenario}_summary.json
outputs/single_{scenario}_action_distribution.png
```

## 运行闭环实验

```bash
python -m src.run_experiment --experiment closed_loop --replications 20 --temperature 0
```

输出包括：

```text
outputs/closed_loop_raw_steps.jsonl
outputs/closed_loop_replication_results.csv
outputs/closed_loop_summary.json
outputs/closed_loop_trajectories.json
outputs/closed_loop_system_cost_hist.png
outputs/closed_loop_metric_boxplot.png
outputs/closed_loop_divergence_by_step.png
```

## 运行所有实验

```bash
python -m src.run_experiment --experiment all --replications 20 --temperature 0
```

## 无 API 测试

没有 API key 时，可以先用 mock 模式检查工程流程：

```bash
python -m src.run_experiment --experiment all --replications 5 --mock-llm
```

## 参数

```text
--experiment: single, closed_loop, all
--scenario: clear, conflict, high_coupled
--replications: int, default 30
--temperature: float, default 0.0
--thinking: disabled/enabled, default disabled
--output-dir: default outputs
--mock-llm: no-API dry run
```

## 研究设计

Experiment 1 固定一个队列状态，重复调用同一个 LLM dispatcher prompt，记录 action distribution、top action frequency、action entropy、baseline match rate、rule violation rate、invalid JSON rate 等指标。

Experiment 2 从固定初始队列重复运行闭环服务过程。顾客反应由 deterministic rule-based customer model 给出，无外生随机性。实验记录等待时间、投诉、放弃、升级、规则违反、系统成本和 trajectory divergence。
