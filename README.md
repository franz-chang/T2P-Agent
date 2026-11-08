# T2P-Agent

T2P-Agent（Trace-to-Policy Agent）将离线用户–item 交互序列转换为可审计的 GUI 状态–动作训练案例。它先冻结页面和客观状态，再生成教师主观状态，最后读取真实下一 item 标签，从而避免未来行为泄漏进教师输入。

当前原型包含：

- MovieLens 1M 正反馈数据准备与用户级训练、验证、测试切分；
- GRU 下一 item 行为先验 M1；
- 基于 M1 候选的模拟页面回放；
- 智谱 `glm-5.3-flash` 教师状态标注；
- 证据绑定、动作合法性和训练专用 RAG 案例库；
- Qwen-VL 学生 SFT、OPD、GRPO 的接口占位符。

## 因果约束

```text
历史交互 H_t → M1 候选与模拟页面 e_t → 教师主观状态 z_t → 真实 next item 行为标签
```

教师仅接收历史、冻结页面、M1 候选和可用 evidence ID；不会接收真实下一 item 或未来后缀。如果真实目标不在页面可见卡片中，行为动作标为 `NAVIGATE`。

MovieLens 高评分记录只表示“正反馈评分交互”，不表示观测到的网页点击。当前页面均为 `simulated`，直到接入真实日志或可复现页面渲染器。

## 环境与数据

需要 Python 3.8+ 与 PyTorch 2.4+：

```bash
pip install -r requirements.txt
```

原始数据不随仓库发布。将 MovieLens 1M 文件放到：

```text
data/raw/ml-1m/movies.dat
data/raw/ml-1m/ratings.dat
```

## 快速开始

### 准备数据

```bash
python3 -m t2p.data --raw data/raw/ml-1m --out data/processed
```

默认使用评分 `>= 4`，最短序列长度为 3。用户以 SHA256 的确定性 80/10/10 比例切分；`data/processed/manifest.json` 记录切分规则和数据限制。

### 训练 M1 行为先验

```bash
python3 -m t2p.prior --data data/processed --out artifacts --epochs 3
```

输出为 `artifacts/m1_gru.pt`。用户 ID 只用于聚合和切分，不进入模型特征。

### 配置教师模型

```bash
cp config.example.env .env
chmod 600 .env
```

填入智谱标准模型 API Key：

```bash
ZAI_API_KEY=YOUR_ZHIPU_API_KEY
ZAI_API_BASE=https://open.bigmodel.cn/api/paas/v4
```

教师默认使用 `glm-5.3-flash` 和 `POST /chat/completions`。密钥、数据、案例与模型检查点均被 `.gitignore` 排除。

验证教师链路：

```bash
python3 scripts/verify_teacher.py
```

该命令发送一个只含历史前缀的请求，并验证 JSON、证据绑定、意图类别和置信度 schema。

### 生成教师回放案例

```bash
python3 -m t2p.replay \
  --teacher zhipu \
  --data data/processed \
  --checkpoint artifacts/m1_gru.pt \
  --output data/replay/train_cases.jsonl \
  --limit 1000
```

只有 `teacher_status=complete` 的训练用户案例可进入 `CaseMemory`；验证和测试用户不会写入训练记忆库。

### 测试

```bash
python3 -m unittest discover -s tests -v
```

测试覆盖因果隔离、教师请求格式、API 占位符拒绝、证据 ID 标准化和端点覆盖。

## 当前状态

`glm-5.3-flash` 已完成真实调用验证，返回状态能够通过项目 schema。教师调用、回放案例写入和 RAG 记忆库加载也已通过 3 条真实案例的端到端冒烟测试。

当前页面包含结构化卡片与坐标，尚未生成截图，因此教师暂时使用结构化文本输入。后续工作包括页面渲染与截图、Qwen-VL 回放 SFT、学生自主 rollout 的 OPD，以及 GRPO 行为优化。
