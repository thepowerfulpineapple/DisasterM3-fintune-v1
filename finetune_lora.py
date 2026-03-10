import argparse
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from os.path import dirname, abspath, join

import torch
import torch.distributed as dist
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from tqdm import tqdm
import transformers
from transformers import (
    AutoProcessor,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
    AutoModelForImageTextToText
)
from peft import LoraConfig, TaskType, get_peft_model

PROJECT_ROOT = dirname(dirname(dirname(abspath(__file__))))

# 用户定义的全局提示词模板库
prompt_libs = dict(
    bearing_body="""Analyze both the pre-disaster and post-disaster images to answer the following question. Choose the best option(s) from the candidate options provided.

pre-disaster image:
<image>

post-disaster image:
<image>

Question: {prompt}
Options: {options_str}

Your task is to respond with ONLY the capital letters of the correct options, separated by a comma and a space (e.g., C, D, H). Do not include any explanation or other text.""",
    
    landuse="""Analyze the image to answer the following question. Choose the best option(s) from the candidate options provided.

Question: {prompt}
Options: {options_str}

Your task is to respond with ONLY the capital letters of the correct options, separated by a comma and a space (e.g., C, D, H). Do not include any explanation or other text.""",
    
    single_choice="""Analyze both the pre-disaster and post-disaster images to answer the following question. Choose the best option from the candidate options provided.

pre-disaster image:
<image>

post-disaster image:
<image>

Question: {prompt}
Options: {options_str}

Your task is to respond with ONLY the capital letter of the correct option (e.g., C). Do not include any explanation or other text.""",
    
    relational_reasoning_qa="""Analyze the image to answer the following question. Choose the best option from the candidate options provided.

Question: {prompt}
Options: {options_str}

Your task is to respond with ONLY the capital letter of the correct option (e.g., C). Do not include any explanation or other text.""",
    
    caption="""Your TASK is to analyze the provided pair of pre-disaster and post-disaster remote sensing images. 
You will act as a remote sensing analyst to identify the type of disaster and assess its impact on both built and natural environments across five specific categories.

pre-disaster image:
<image>

post-disaster image:
<image>

Your analysis must be formatted as follows:
DISASTER: [the name of the disaster]
BUILDING: [describe impacts on buildings]
ROAD: [describe impacts on road networks]
VEGETATION: [describe impacts on natural, unmanaged vegetation cover]
WATER_BODY: [describe changes to water bodies]
AGRICULTURE: [describe impacts on managed agricultural land]
CONCLUSION: [provide a concise 1-2 sentence summary synthesizing the overall disaster impacts observed across the categories.]""",
    
    recovery="""Your TASK is to generate concise and integrated recovery recommendations for the affected area based on the provided pre-disaster and post-disaster remote sensing images. Aspects to focus on include infrastructure restoration, housing reconstruction, and ecological and geological environment restoration.

pre-disaster image: 
<image>

post-disaster image: 
<image>

Based on your analysis of the images:
1. First determine if recovery actions are necessary. If no significant damage or impact is observed, clearly state no recovery recommendations due to no discernible impact.
2. If recovery is needed, provide recommendations in the following format:
IMMEDIATE_RECOVERY: [Provide an integrated paragraph within 50 words describing immediate recovery actions. Create a flowing narrative.]
LONG_TERM_RECOVERY: [Provide an integrated paragraph within 50 words describing long-term recovery strategies. Create a flowing narrative.]

Ensure your recommendations are realistic, feasible, and properly prioritized based on the visible damage in the images."""
)

@dataclass
class LoRAConfig:
    """LoRA 配置参数"""
    r: int = 8
    lora_alpha: int = 16
    target_modules: List[str] = field(default_factory=lambda: [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ])
    lora_dropout: float = 0.05
    bias: str = "none"
    task_type: TaskType = TaskType.CAUSAL_LM
    inference_mode: bool = False

class DisasterDataset(Dataset):
    """适配定制 Prompt Libs 的灾难多模态数据集"""
    
    def __init__(
        self,
        data_dir: str,
        processor,
        data_filename: str = "data.json",
        max_length: int = 2048,
        debug: bool = False,
    ):
        self.data_dir = data_dir
        self.processor = processor
        self.max_length = max_length
        self.data_filename = data_filename
        self.debug = debug
        
        self.data_list = self._load_data_list()
    
    def _load_data_list(self) -> List[Dict]:
        """加载数据并过滤掉无需文本微调的掩码分割任务"""
        data_file = join(self.data_dir, self.data_filename)
        
        if not os.path.exists(data_file):
            for fallback in ["data.json", "train.json", "val.json"]:
                if fallback != self.data_filename and os.path.exists(join(self.data_dir, fallback)):
                    data_file = join(self.data_dir, fallback)
                    break
                    
        with open(data_file, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
            
        cleaned_data = []
        skipped_res_count = 0
        
        for item in raw_data:
            # 跳过图像掩码分割任务 (Referring Expression Segmentation)
            if item.get("task") == "Referring Expression Segmentation" or "mask" in str(item.get("ground_truth", "")):
                skipped_res_count += 1
                continue
                
            cleaned_data.append(item)
            
        print(f"📊 加载 {self.data_filename} 完成. 可用样本: {len(cleaned_data)} (已跳过分割任务: {skipped_res_count})")
        return cleaned_data

    def _get_template_key(self, task_name: str, image_count: int) -> str:
        """根据任务名称模糊匹配对应的 prompt 模板键值"""
        task_lower = str(task_name).lower()
        if "bearing" in task_lower:
            return "bearing_body"
        elif "caption" in task_lower:
            return "caption"
        elif "restoration" in task_lower or "recovery" in task_lower or "advice" in task_lower:
            return "recovery"
        elif "scene" in task_lower or "landuse" in task_lower:
            return "landuse"
        
        # Fallback 策略
        if image_count > 1:
            return "single_choice"
        return "relational_reasoning_qa"

    def _build_messages(self, data: Dict, image_count: int) -> tuple:
        """解析模板，提取 <image> 标签并构建 Qwen Chat 格式字典"""
        
        # 提取字段
        task_name = data.get("task", "")
        raw_prompts = data.get("prompts", data.get("prompt", ""))
        prompt_text = raw_prompts[0] if isinstance(raw_prompts, list) else str(raw_prompts)
        options_str = data.get("options_str", "")
        response_text = data.get("training_answer", data.get("response", ""))
        
        # 获取匹配的模板
        template_key = self._get_template_key(task_name, image_count)
        template_str = prompt_libs[template_key]
        
        # 填充文本变量 (忽略不需要的字段，比如 caption 任务没有 {prompt})
        formatted_text = template_str
        if "{prompt}" in formatted_text:
            formatted_text = formatted_text.replace("{prompt}", prompt_text)
        if "{options_str}" in formatted_text:
            formatted_text = formatted_text.replace("{options_str}", options_str)
            
        # 切割 <image> 标签并组合多模态 Content 列表
        parts = formatted_text.split("<image>")
        placeholder_count = len(parts) - 1
        content = []
        
        for i, part in enumerate(parts):
            if part.strip() or part.endswith("\n"): 
                # 保留换行符以维持排版格式
                content.append({"type": "text", "text": part})
            if i < len(parts) - 1:
                content.append({"type": "image"})
                
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": response_text}
        ]
        return messages, template_key, placeholder_count

    def __len__(self) -> int:
        return len(self.data_list)
    
    def __getitem__(self, idx: int) -> Dict:
        data = self.data_list[idx]
        images = []
        image_paths = []
        missing_image_paths = []
        
        for path_key in ["pre_image_path", "post_image_path", "image_path"]:
            if path_key in data:
                img_path = join(self.data_dir, str(data[path_key]).replace("\\", "/"))
                image_paths.append(img_path)
                if os.path.exists(img_path):
                    images.append(Image.open(img_path).convert("RGB"))
                else:
                    missing_image_paths.append(img_path)
        
        messages, template_key, placeholder_count = self._build_messages(data, len(image_paths))
        
        if missing_image_paths:
            raise FileNotFoundError(f"Missing images for idx={idx}, template={template_key}: {missing_image_paths[:5]}")
        
        if placeholder_count != len(images):
            raise ValueError(f"Image placeholder mismatch for idx={idx}, template={template_key}: placeholders={placeholder_count}, images={len(images)}")
        
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        
        inputs = self.processor(
            images=images if images else None,
            text=text,
            return_tensors="pt",
            padding="max_length",
            max_length=self.max_length,
            truncation=True,
        )
        
        input_ids = inputs["input_ids"].squeeze(0)
        labels = input_ids.clone()
        
        # Mask 填充位
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        
        # Mask User Prompt (精确定位 Assistant 回答起点)
        assistant_start_id = self.processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
        for i in range(len(input_ids) - 2):
            if input_ids[i].item() == assistant_start_id:
                sub_seq = self.processor.tokenizer.decode(input_ids[i:i+3])
                if "assistant" in sub_seq:
                    start_idx = i
                    while start_idx < len(input_ids) and "\n" not in self.processor.tokenizer.decode([int(input_ids[start_idx].item())]):
                        start_idx += 1
                    start_idx += 1 
                    labels[:min(start_idx, len(labels))] = -100
                    break

        if self.debug:
            task_name = data.get("task", "")
            masked = int((labels == -100).sum().item())
            total = int(labels.numel())
            print(f"[DatasetDebug] idx={idx} task={task_name} template={template_key} images={len(images)} tokens={int(input_ids.numel())} masked={masked}/{total} text_chars={len(text)}")

        return {
            "input_ids": input_ids,
            "attention_mask": inputs.get("attention_mask", torch.ones_like(input_ids)).squeeze(0),
            "pixel_values": inputs.get("pixel_values", None),
            "image_grid_thw": inputs.get("image_grid_thw", None),
            "labels": labels,
        }

def setup_model_and_processor(model_name: str, device: str = "cuda"):
    print(f"加载模型: {model_name}")
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True,truncation = False,padding = False,max_length = 8192)
    # model = AutoModelForCausalLM.from_pretrained(
    #     model_name,
    #     device_map=device,
    #     torch_dtype=torch.bfloat16,
    #     trust_remote_code=True,
    #     attn_implementation="flash_attention_2",
    # )
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        device_map=device,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    return model, processor

def setup_lora(model, lora_config: LoRAConfig):
    print("配置 LoRA...")
    peft_config = LoraConfig(
        r=lora_config.r,
        lora_alpha=lora_config.lora_alpha,
        target_modules=lora_config.target_modules,
        lora_dropout=lora_config.lora_dropout,
        bias=lora_config.bias,
        task_type=lora_config.task_type,
        inference_mode=lora_config.inference_mode,
    )
    model = get_peft_model(model, peft_config)
    model.print_trainable_parameters()
    return model

def train(
    model_name: str,
    data_dir: str,
    output_dir: str,
    num_train_epochs: int = 3,
    per_device_batch_size: int = 1,
    learning_rate: float = 1e-4,
    warmup_steps: int = 100,
    weight_decay: float = 0.01,
    gradient_accumulation_steps: int = 16,
    max_grad_norm: float = 1.0,
    lora_r: int = 8,
    lora_alpha: int = 16,
    save_steps: int = 100,
    eval_steps: int = 100,
):
    model, processor = setup_model_and_processor(model_name)
    model = setup_lora(model, LoRAConfig(r=lora_r, lora_alpha=lora_alpha))
    
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    
    train_dataset = DisasterDataset(data_dir=data_dir, processor=processor, data_filename="train.json")
    
    eval_dataset = None
    if os.path.exists(join(data_dir, "val.json")):
        eval_dataset = DisasterDataset(data_dir=data_dir, processor=processor, data_filename="val.json")
    
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_train_epochs,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        learning_rate=learning_rate,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        max_grad_norm=max_grad_norm,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=3,
        load_best_model_at_end=True if eval_dataset else False,
        metric_for_best_model="loss" if eval_dataset else None,
        bf16=True,
        ddp_find_unused_parameters=False,
        remove_unused_columns=False,
        report_to=["tensorboard"],
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=default_data_collator,
    )
    
    print("🚀 开始训练...")
    trainer.train()
    
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    print("✅ 训练完成!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen3-VL-7B-Instruct")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=16)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--save_steps", type=int, default=100)
    parser.add_argument("--debug_dataset_items", type=int, default=0)
    parser.add_argument("--debug_dataset_filename", type=str, default="train.json")
    args = parser.parse_args()
    
    if args.debug_dataset_items and args.debug_dataset_items > 0:
        processor = AutoProcessor.from_pretrained(args.model_name, trust_remote_code=True)
        dataset = DisasterDataset(data_dir=args.data_dir, processor=processor, data_filename=args.debug_dataset_filename, debug=True)
        n = min(int(args.debug_dataset_items), len(dataset))
        for i in range(n):
            _ = dataset[i]
        raise SystemExit(0)
    
    train(
        model_name=args.model_name,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_batch_size=args.per_device_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        save_steps=args.save_steps,
    )