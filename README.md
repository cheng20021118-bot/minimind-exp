# MiniMind Experiments

基于 [MiniMind](https://github.com/jingyaogong/minimind) 开源项目的系统性对照实验与分析。

## 实验内容

### 1. 架构消融实验（7 组）

在 9.8M 参数 Transformer 上逐组件验证：

| 实验 | Final Loss | 结论 |
|------|-----------|------|
| baseline (SwiGLU + RoPE) | 5.45 | 基准 |
| no_rope | 5.32 | 无 RoPE 影响有限 |
| act_relu | 5.27 | ReLU 收敛最快 |
| act_gelu | 5.50 | 与 SwiGLU 接近 |
| no_qk_norm | 5.40 | QK-Norm 提供小幅稳定收益 |
| deep_narrow (6层×320d) | 5.10 | 深层优于浅层 |
| shallow_wide (3层×480d) | 5.44 | |

### 2. Scaling Laws 实证分析

训练 3.1M / 9.8M / 24.8M 三个规模，验证幂律关系：
- 3.1M → loss 6.36
- 9.8M → loss 6.10
- 24.8M → loss 5.78

### 3. MLA（Multi-head Latent Attention）复现

参考 DeepSeek-V2 论文实现 KV 压缩注意力：
- 在 9.6M 模型上验证
- KV cache 压缩比：**4.0x**（12.6MB → 3.1MB）
- 保持相近 loss（baseline 5.88 vs MLA 5.86）

### 4. Stanford CS336 对齐训练（SFT + GRPO + DPO）

完整实验报告见 [cs336-alignment/README.md](cs336-alignment/README.md)，图表在 `cs336-alignment/fig/`。核心结果：

- Qwen2.5-Math-1.5B 上实现 SFT → Expert Iteration（STaR）→ GRPO/DPO 完整对齐流程
- GSM8K 零样本约 2% → SFT 后答案奖励 43%（格式奖励 0.98）
- GRPO 仅用 640 个新样本即达约 40% 答案正确率，与 7000+ 条全量 SFT 效果相当

## 项目结构

```
├── experiments/         # 实验脚本
│   ├── exp_runner.py    # 统一实验框架
│   ├── run_ablation.py  # 消融实验
│   ├── run_scaling.py   # Scaling Laws
│   ├── model_mla.py     # MLA 实现
│   ├── run_mla.py       # MLA 对比实验
│   └── visualize.py     # 可视化
├── results/             # 实验数据 & 图表
├── model_minimind.py    # 修改后的模型（含消融配置开关）
├── cs336-alignment/     # Stanford CS336 对齐训练实验报告与图表
└── README.md
```

## 环境要求

- Python 3.10+
- PyTorch 2.0+
- CUDA-capable GPU（RTX 2060 实测可用）
- pip install transformers matplotlib

## 运行实验

```bash
# 全部消融实验
python experiments/run_ablation.py

# Scaling Laws
python experiments/run_scaling.py

# MLA 对比
python experiments/run_mla.py

# 生成图表
python experiments/visualize.py
```
