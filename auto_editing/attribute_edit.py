import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
from typing import Optional
import json
import os
from tqdm import tqdm

class Qwen2VLImageEditor:
    def __init__(self, model_path: Optional[str] = None):
        """
        初始化Qwen2.5VL图像编辑器

        Args:
            model_path: 模型路径，如果为None则使用默认路径
        """
        if model_path is None:
            model_path = "Qwen/Qwen2.5-VL-7B-Instruct"
        
        print(f"正在加载模型: {model_path}")
        
        # 加载模型和处理器
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2",
            device_map="auto",
        )
        
        self.processor = AutoProcessor.from_pretrained(model_path)
        
        print("模型加载完成")

    def generate_edit_instruction(self,
                                task_description: str,
                                image_path: str) -> dict:
        """
        生成图像编辑指令

        Args:
            task_description: 统一的任务描述
            image_path: 图像文件路径

        Returns:
            包含分析结果和编辑指令的字典
        """
        try:
            # 加载图像
            image = Image.open(image_path).convert("RGB")
        except FileNotFoundError:
            print(f"错误：文件未找到 -> {image_path}")
            return None
        except Exception as e:
            print(f"打开图片时出错: {e}")
            return None

        # 构建系统提示
        system_prompt = """You are a professional image editing instruction generator. Follow these steps:

1. First, carefully observe the image and identify all entities and elements in the image
2. Analyze the cognitive difficulty of each entity (considering complexity, abstraction level, recognition difficulty, etc.)
3. Determine the entity with the highest cognitive difficulty and suitable to edit
4. Based on the given task description and specific image content, generate a targeted editing instruction

Return JSON format with these fields:
- "image_caption": Detailed description of the original image
- "entity_to_edit": the entity chosen to be removed
- "edit_instruction": Comprehensive editing instruction (see requirements below)
- "origin": the origin state or value of the target attribute (using accurate and brief words)
- "new": the new state of the attrbute after editing (using accurate and brief words)

Requirements for captions:
- Must be extremely detailed and comprehensive
- Include spatial relationships, colors, textures, lighting, composition
- Describe background, foreground, and all visible objects
- Note any subtle details that could help verify successful editing

Requirements for editing instructions:
- Must be concise, clear, and directly usable as a prompt for image editing/generation models
- Must comply with the given task description
- The editing process should not be too hard for generative models
- Avoid lengthy explanations - focus on direct editing commands
- Format as a single, clear sentence or short phrase suitable for AI image editing tools"""

        # 构建用户消息
        user_message = f"""
{system_prompt}

Task Description: {task_description}

Please analyze this image and generate corresponding editing instructions.
"""

        try:
            # 构建消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image",
                            "image": image,
                        },
                        {"type": "text", "text": user_message},
                    ],
                }
            ]

            # 处理输入
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            )
            inputs = inputs.to("cuda")

            # 生成回答
            generated_ids = self.model.generate(**inputs, max_new_tokens=800, temperature=0.1)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            start_idx = output_text.find('{')
            end_idx = output_text.rfind('}')
            
            if start_idx != -1 and end_idx != -1:
                json_str = output_text[start_idx:end_idx + 1]
                result = json.loads(json_str)
                return result
            else:
                print(f"无法找到有效的JSON格式响应: {output_text}")
                return None

        except Exception as e:
            print(f"处理图像{image_path}时出错: {e}")
            return None


def main():
    PROJECT_ROOT = "/workdir"
    IMAGE_DIR = os.path.join(PROJECT_ROOT, "preprocess/processed_images")
    OUTPUT_FILE = os.path.join(PROJECT_ROOT, "auto_editing", "edit_instructions_resize.json")

    try:
        editor = Qwen2VLImageEditor()
    except Exception as e:
        print(f"启动失败：{e}")
        return

    # 统一的任务描述
    task_description = """
    Generate image editing instructions with the following requirements:
    1. Find and locate an unnoticeable object within the picture.
    2. Choose one of the attributes of the target object and change it from the original value/state to the new value/state.
    3. This change to the attribute should be sutle, requiring close inspection to be noticed.
    4. Do not involve changes in lighting or brightness.
    5. Be specific when describing edits. Avoid ambiguous descriptions such as "slightly"!
    """

    # 加载已有结果以支持断点续传
    results = []
    processed_images = set()
    if os.path.exists(OUTPUT_FILE):
        try:
            with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                results = json.load(f)
                if isinstance(results, list):
                    processed_images = {item.get('image_path') for item in results}
                    print(f"已从 {OUTPUT_FILE} 加载 {len(processed_images)} 条已有记录。")
                else:
                    results = [] 
        except (json.JSONDecodeError, IOError) as e:
            print(f"警告：无法读取或解析 {OUTPUT_FILE}。将创建新文件。错误: {e}")
            results = []

    # 获取所有待处理的图片
    try:
        all_image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp'))]
        image_paths_to_process = [os.path.join(IMAGE_DIR, f) for f in all_image_files if os.path.join(IMAGE_DIR, f) not in processed_images]
    except FileNotFoundError:
        print(f"错误：图片目录不存在 -> {IMAGE_DIR}")
        return

    if not image_paths_to_process:
        print("所有图片均已处理完毕。")
        return

    print(f"在 '{IMAGE_DIR}' 中找到 {len(all_image_files)} 张图片，其中 {len(image_paths_to_process)} 张待处理。")

    # 批量处理并实时保存
    for image_path in tqdm(image_paths_to_process, desc="生成编辑指令"):
        response = editor.generate_edit_instruction(task_description, image_path)

        if response:
            new_result = {
                "image_path": image_path,
                "image_caption": response["image_caption"],
                "target_object": response["entity_to_edit"],
                "edit_instruction": response["edit_instruction"],
                "old_value": response["origin"],
                "new_value": response["new"]
            }
            results.append(new_result)

            try:
                with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False, indent=2)
            except Exception as e:
                tqdm.write(f"\n保存结果到文件时出错: {e}")
        else:
            tqdm.write(f"\n处理图片失败: {image_path}")

    print(f"\n批量处理完成！结果已保存至: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()