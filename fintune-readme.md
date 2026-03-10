# Qwen3-VL LoRA 微调脚本使用指南

## 概述

这个脚本使用 **LoRA (Low-Rank Adaptation)** 技术对 **Qwen3-VL** 进行高效微调，适合在资源有限的环境中进行灾难图像分析任务的适配。

## 功能特特点

- ✅ 使用 LoRA 进行参数高效微调（PEFTs）
- ✅ 支持多图像输入（灾前灾后对比）
- ✅ 基于 Flash Attention 2 的优化推理
- ✅ 分布式训练支持
- ✅ 混合精度训练（bfloat16）
- ✅ 自动梯度累积和检查点保存

## 环境要求

```bash
pip install torch torchvision
pip install transformers>=4.40.0
pip install peft
pip install peft[boft]
pip install pillow
pip install tqdm
pip install tensorboard
pip install flash-attn  # 可选，提升推理速度
pip install qwen-vl-utils
```

## 数据准备

### 数据格式

创建一个 `data.json` 文件，包含训练数据：

```json
[
    {
        "pre_image_path": "images/pre_disaster_01.jpg",
        "post_image_path": "images/post_disaster_01.jpg",
        "prompt": "灾害类型是什么？",
        "response": "这是一场地震灾害。"
    },
    {
        "image_path": "images/disaster_02.jpg",
        "prompt": "描述建筑物的损害情况",
        "response": "建筑物遭受严重破坏，屋顶倒塌，墙壁开裂。"
    }
]
```

### 数据目录结构

```
data/
├── data.json
├── images/
│   ├── pre_disaster_01.jpg
│   ├── post_disaster_01.jpg
│   ├── disaster_02.jpg
│   └── ...
```

## 使用方法

### 基础训练

```bash
cd pyscripts
python finetune_lora.py \
    --data_dir /path/to/data \
    --output_dir ./checkpoints/qwen3vl-lora \
    --num_train_epochs 3 \
    --per_device_batch_size 4
```

### 高级配置

```bash
python finetune_lora.py \
    --model_name Qwen/Qwen2-VL-7B-Instruct \
    --data_dir /path/to/data \
    --output_dir ./checkpoints/qwen3vl-lora \
    --num_train_epochs 5 \
    --per_device_batch_size 2 \
    --gradient_accumulation_steps 8 \
    --learning_rate 2e-4 \
    --lora_r 16 \
    --lora_alpha 32 \
    --save_steps 50
```

## 参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--model_name` | Qwen/Qwen2-VL-7B-Instruct | 预训练模型名称 |
| `--data_dir` | 必需 | 训练数据目录 |
| `--output_dir` | 必需 | 输出目录 |
| `--num_train_epochs` | 3 | 训练轮数 |
| `--per_device_batch_size` | 4 | 每个GPU的批大小 |
| `--learning_rate` | 1e-4 | 学习率 |
| `--lora_r` | 8 | LoRA秩（越大越强，越费显存） |
| `--lora_alpha` | 16 | LoRA缩放因子 |
| `--gradient_accumulation_steps` | 4 | 梯度累积步数 |
| `--save_steps` | 100 | 保存检查点的频率 |

## LoRA 参数调整建议

### 显存充足时（>40GB）
```
--lora_r 32 --lora_alpha 64 --per_device_batch_size 8
```

### 显存有限时（16-24GB）
```
--lora_r 8 --lora_alpha 16 --per_device_batch_size 2 --gradient_accumulation_steps 8
```

### 显存严重不足时（<16GB）
```
--lora_r 4 --lora_alpha 8 --per_device_batch_size 1 --gradient_accumulation_steps 16
```

## 训练输出

训练完成后，输出目录将包含：

```
checkpoints/qwen3vl-lora/
├── adapter_config.json       # LoRA 配置
├── adapter_model.bin         # LoRA 权重
├── config.json              # 模型配置
├── preprocessor_config.json # 处理器配置
├── special_tokens_map.json
├── tokenizer.json
├── tokenizer_config.json
└── runs/                    # TensorBoard 日志
```

## 使用微调后的模型进行推理

```python
from peft import AutoPeftModelForCausalLM
from transformers import AutoProcessor

# 加载 LoRA 微调后的模型
model = AutoPeftModelForCausalLM.from_pretrained(
    "./checkpoints/qwen3vl-lora",
    device_map="auto",
    torch_dtype="auto"
)

processor = AutoProcessor.from_pretrained(
    "./checkpoints/qwen3vl-lora"
)

# 使用模型进行推理
# ... 推理代码
```

## 常见问题

### Q1: 如何处理 OOM 错误？
- 降低 `per_device_batch_size`
- 增加 `gradient_accumulation_steps`
- 减小 LoRA 秩 (`lora_r`)
- 使用 16-bit 量化 (已默认使用 bfloat16)

### Q2: 训练速度太慢?
- 确保使用 GPU 训练
- 安装 Flash Attention 2: `pip install flash-attn`
- 增加 `per_device_batch_size`
- 减少 LoRA 秩

### Q3: 如何恢复训练?
- 训练器会自动加载最后一个检查点，继续训练即可

### Q4: 如何合并 LoRA 权重到原模型?
```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

base_model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2-VL-7B-Instruct"
)
model = PeftModel.from_pretrained(
    base_model, 
    "./checkpoints/qwen3vl-lora"
)
model = model.merge_and_unload()
model.save_pretrained("./merged_model")
```

## 性能对比

| 模型 | 显存占用 | 参数量 | 训练速度 |
|------|---------|--------|---------|
| 全量微调 | ~80GB | 100% | 基准 |
| **LoRA (r=8)** | **~20GB** | **0.1%** | **~1.5x** |
| **LoRA (r=16)** | **~28GB** | **0.15%** | **~1.2x** |

## 相关资源

- Qwen 文档: https://github.com/QwenLM/Qwen
- PEFT 文档: https://huggingface.co/docs/peft
- LoRA 论文: https://arxiv.org/abs/2106.09685
