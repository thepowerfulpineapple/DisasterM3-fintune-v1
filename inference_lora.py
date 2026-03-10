"""
使用 LoRA 微调后的 Qwen3-VL 进行推理
"""

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import torch
from PIL import Image
from transformers import AutoProcessor, AutoModelForCausalLM
from peft import AutoPeftModel
from tqdm import tqdm


class QwenLoRAInference:
    """Qwen LoRA 微调模型推理器"""
    
    def __init__(
        self,
        lora_model_path: str,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        torch_dtype: torch.dtype = torch.bfloat16,
    ):
        """
        初始化推理器
        
        Args:
            lora_model_path: LoRA 微调模型路径
            device: 计算设备
            torch_dtype: 数据类型
        """
        self.device = device
        self.torch_dtype = torch_dtype
        
        print(f"加载 LoRA 微调模型: {lora_model_path}")
        
        # 加载处理器
        self.processor = AutoProcessor.from_pretrained(
            lora_model_path,
            trust_remote_code=True
        )
        
        # 加载 LoRA 微调模型
        self.model = AutoPeftModel.from_pretrained(
            lora_model_path,
            device_map=device,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            attn_implementation="flash_attention_2",
        )
        
        self.model.eval()
        print(f"✓ 模型已加载到 {device}")
    
    def inference(
        self,
        images: Optional[List[Image.Image]] = None,
        text: str = "",
        max_new_tokens: int = 512,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
    ) -> str:
        """
        执行推理
        
        Args:
            images: 输入图像列表
            text: 输入文本
            max_new_tokens: 最大生成 token 数
            temperature: 温度参数
            top_p: Top-p 采样参数
            repetition_penalty: 重复惩罚
        
        Returns:
            生成的响应文本
        """
        
        # 构建消息
        messages = [{"role": "user", "content": []}]
        
        if images:
            for _ in images:
                messages[0]["content"].append({"type": "image"})
        
        if text:
            messages[0]["content"].append({"type": "text", "text": text})
        
        # 处理输入
        text_input = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        if images:
            inputs = self.processor(
                images=images,
                text=text_input,
                return_tensors="pt",
                padding=True,
            )
        else:
            inputs = self.processor(
                text=text_input,
                return_tensors="pt",
                padding=True,
            )
        
        # 移动到设备
        inputs = {k: v.to(self.device) for k, v in inputs.items() if isinstance(v, torch.Tensor)}
        
        # 生成输出
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                do_sample=True,
                use_cache=True,
            )
        
        # 解码输出
        response = self.processor.batch_decode(
            outputs,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )[0]
        
        # 移除提示文本
        if "assistant" in response:
            response = response.split("assistant")[-1].strip()
        
        return response
    
    def batch_inference(
        self,
        data_file: str,
        image_base_dir: str = "",
        output_file: Optional[str] = None,
        **kwargs
    ) -> List[Dict]:
        """
        批量推理
        
        Args:
            data_file: 数据 JSON 文件
            image_base_dir: 图像基础目录
            output_file: 输出文件路径
            **kwargs: 其他推理参数
        
        Returns:
            推理结果列表
        """
        
        # 加载数据
        with open(data_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            data = [data]
        
        print(f"共 {len(data)} 条数据需要推理")
        
        results = []
        
        for idx, item in enumerate(tqdm(data, desc="推理进度")):
            # 加载图像
            images = []
            
            for image_key in ["image_path", "pre_image_path", "post_image_path"]:
                if image_key in item:
                    image_path = Path(image_base_dir) / item[image_key]
                    if image_path.exists():
                        images.append(Image.open(image_path).convert("RGB"))
                    else:
                        print(f"⚠️  警告：图像文件不存在: {image_path}")
            
            # 获取 prompt
            prompt = item.get("prompt", "")
            
            # 执行推理
            try:
                response = self.inference(images=images if images else None, text=prompt, **kwargs)
                
                result = {
                    "index": idx,
                    "prompt": prompt,
                    "response": response,
                }
                
                # 如果有原始回应，添加到结果用于对比
                if "response" in item:
                    result["ground_truth"] = item["response"]
                
                results.append(result)
                
            except Exception as e:
                print(f"❌ 第 {idx+1} 项推理失败: {str(e)}")
                results.append({
                    "index": idx,
                    "prompt": prompt,
                    "error": str(e)
                })
        
        # 保存结果
        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"✓ 推理结果已保存: {output_file}")
        
        return results


def interactive_inference(model_path: str):
    """交互式推理模式"""
    
    print("初始化模型...")
    inferencer = QwenLoRAInference(model_path)
    
    print("\n开启交互式推理模式 (输入 'quit' 退出)")
    print("-" * 50)
    
    while True:
        # 获取输入
        text = input("\n📝 输入提示 (prompt): ").strip()
        
        if text.lower() == 'quit':
            print("退出推理模式")
            break
        
        if not text:
            print("提示不能为空")
            continue
        
        # 获取图像
        image_paths = input("📸 输入图像路径 (逗号分隔，可选): ").strip()
        images = []
        
        if image_paths:
            for path in image_paths.split(','):
                path = path.strip()
                if os.path.exists(path):
                    try:
                        images.append(Image.open(path).convert("RGB"))
                    except Exception as e:
                        print(f"⚠️  无法加载图像: {path} - {str(e)}")
                else:
                    print(f"⚠️  图像文件不存在: {path}")
        
        # 执行推理
        print("\n⏳ 推理中...")
        try:
            response = inferencer.inference(
                images=images if images else None,
                text=text,
            )
            print(f"\n✓ 响应:\n{response}")
        except Exception as e:
            print(f"\n❌ 推理失败: {str(e)}")


def main():
    parser = argparse.ArgumentParser(
        description="使用 LoRA 微调后的 Qwen3-VL 进行推理"
    )
    
    parser.add_argument(
        "--lora-model-path",
        type=str,
        required=True,
        help="LoRA 微调模型路径"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="batch",
        choices=["interactive", "batch"],
        help="推理模式：interactive (交互模式) 或 batch (批量模式)"
    )
    parser.add_argument(
        "--data-file",
        type=str,
        help="批量模式：输入数据 JSON 文件"
    )
    parser.add_argument(
        "--image-base-dir",
        type=str,
        default="",
        help="批量模式：图像基础目录"
    )
    parser.add_argument(
        "--output-file",
        type=str,
        help="批量模式：输出结果文件路径"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="最大生成 token 数"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="温度参数"
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p 采样参数"
    )
    
    args = parser.parse_args()
    
    if args.mode == "interactive":
        interactive_inference(args.lora_model_path)
    
    elif args.mode == "batch":
        if not args.data_file:
            parser.error("批量模式需要指定 --data-file")
        
        inferencer = QwenLoRAInference(args.lora_model_path)
        
        results = inferencer.batch_inference(
            data_file=args.data_file,
            image_base_dir=args.image_base_dir,
            output_file=args.output_file,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        
        print(f"\n✅ 批量推理完成！共 {len(results)} 条结果")


if __name__ == "__main__":
    main()
