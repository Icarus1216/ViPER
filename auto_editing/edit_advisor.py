import os
import base64
import json
from io import BytesIO
from typing import Dict, Optional
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from PIL import Image
from tqdm import tqdm



def encode_image_to_base64(image: Image.Image) -> str:
    """
    将PIL图像对象编码为Base64字符串。
    :param image: PIL.Image.Image 对象。
    :return: Base64编码的字符串。
    """
    buffered = BytesIO()
    image.save(buffered, format="JPEG")
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


class HeuristicEditAdvisor:
    """
    使用Qwen2.5VL-7B作为引擎，为给定图像启发式地推荐最适合的细微编辑任务。
    """
    def __init__(self, model_path: Optional[str] = None):
        """
        初始化Qwen2.5VL模型。
        :param model_path: 模型路径，如果为None则使用默认路径。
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

    def _create_prompt(self) -> str:
        """
        构建结构化的文本Prompt。
        """
        prompt_text = """
--- Role and Core Principle ---
You are a creative and insightful visual analyst. Your task is to analyze the provided image and determine the most suitable category of subtle edit for creating challenging VQA (Visual Question Answering) data.

The edit category you choose must be the most suitable to the content of the image, and support fine-grained changes that require careful observation to notice.

--- Task Description ---
First, conduct a thorough analysis of the provided image. Describe all the details.

Next, refer to the "Edit Task Toolkit" below.

Based on your analysis, select the most suitable task category from the toolkit.

Finally, articulate your reasoning for this choice, explaining why this category is superior to others for creating a subtle and effective edit on this specific image.

--- Edit Task Toolkit ---

Deleting Details: If the image contains many elements or objects with complex ingredients, consider removing one of the small-scale objects.

Quantity Change: When an image contains a number of similar objects that are challenging but still possible to count, consider adding or removing a few of them.

Editing Background Elements: If the image is clearly separated into a foreground and background, and the background is rich with elements, consider making edits to an object there.

Attribute Tuning: If the image contains an object with a property that is easy to change, and the change would be subtle enough to require close inspection to notice, consider editing one of the object's properties.

--- Output Format ---
Your output MUST follow the structure below, using json format. Do not include any other commentary or introductory text.

{
"Image Analysis": "[Your detailed analysis of the image in natural language.]",
"Edit Task": "[The name of the task category you chose from the toolkit.]",
"Reasoning": "[Your detailed justification for why this task category is the most suitable for this image, explaining how it enables a subtle and effective edit and why it is superior to other options.]"
}
"""
        return prompt_text

    def get_suggestion(self, image_path: str) -> Optional[Dict[str, str]]:
        """
        为给定图像生成编辑建议。
        :param image_path: 输入图片的本地路径。
        :return: 一个包含分析结果的字典，或在出错时返回None。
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
                        {"type": "text", "text": self._create_prompt()},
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
            generated_ids = self.model.generate(**inputs, max_new_tokens=500, temperature=0.1)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            # 解析JSON响应
            # 尝试提取JSON部分
            start_idx = output_text.find('{')
            end_idx = output_text.rfind('}')
            
            if start_idx != -1 and end_idx != -1:
                json_str = output_text[start_idx:end_idx + 1]
                suggestion = json.loads(json_str)
                return suggestion
            else:
                print(f"无法找到有效的JSON格式响应: {output_text}")
                return None

        except Exception as e:
            print(f"模型推理或解析JSON时出错: {e}")
            return None


if __name__ == "__main__":
    PROJECT_ROOT = "/workdir"
    IMAGE_DIR = os.path.join(PROJECT_ROOT, "downloaded_images")
    OUTPUT_FILE = os.path.join(PROJECT_ROOT, "edit_suggestions.json")

    try:
        advisor = HeuristicEditAdvisor()
    except Exception as e:
        print(f"启动失败：{e}")
        exit(1)

    if not os.path.isdir(IMAGE_DIR):
        print(f"错误：图片目录不存在 -> {IMAGE_DIR}")
    else:
        # 先读取已有的结果，以支持断点续传
        results = []
        processed_images = set()
        if os.path.exists(OUTPUT_FILE):
            try:
                with open(OUTPUT_FILE, 'r', encoding='utf-8') as f:
                    content = f.read()
                    if content:
                        results = json.loads(content)
                        if not isinstance(results, list):
                            print(f"警告：输出文件 {OUTPUT_FILE} 格式不正确，将重新开始。")
                            results = []
                        else:
                            processed_images = {item['image_path'] for item in results if 'image_path' in item}
                            print(f"已从 {OUTPUT_FILE} 加载 {len(processed_images)} 条已有记录。")
            except (json.JSONDecodeError, IOError) as e:
                print(f"警告：无法读取或解析 {OUTPUT_FILE}。将创建一个新文件。错误: {e}")
                results = []

        # 筛选出常见的图片文件格式，并排除已处理过的
        all_image_files = [f for f in os.listdir(IMAGE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp', '.bmp'))]
        image_files_to_process = [f for f in all_image_files if os.path.join(IMAGE_DIR, f) not in processed_images]

        if not image_files_to_process:
            print("所有图片均已处理完毕。")
        else:
            print(f"在 '{IMAGE_DIR}' 目录中找到 {len(all_image_files)} 张图片，其中 {len(image_files_to_process)} 张待处理...")

            for image_name in tqdm(image_files_to_process, desc="处理图片中"):
                image_path = os.path.join(IMAGE_DIR, image_name)
                suggestion = advisor.get_suggestion(image_path)

                if suggestion:
                    results.append({
                        "image_path": image_path,
                        "caption": suggestion["Image Analysis"],
                        "edit_task": suggestion["Edit Task"],
                        "reason": suggestion["Reasoning"]
                    })
                    try:
                        with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
                            json.dump(results, f, ensure_ascii=False, indent=4)
                    except Exception as e:
                        tqdm.write(f"\n保存结果到JSON文件时出错: {e}")
                else:
                    tqdm.write(f"处理出错: {image_path}")

            print(f"\n批量处理完成！所有建议已保存至: {OUTPUT_FILE}")