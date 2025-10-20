import openai
import base64
from typing import Optional
import json
import os
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
from PIL import Image

class Qwen2VLImageEditor:
    def __init__(self, model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct", results_file: str = "replace.json"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
        self.results_file = results_file

    def save_result(self, image_path: str, edit_instruction: dict):
        results = []
        if os.path.exists(self.results_file):
            try:
                with open(self.results_file, 'r', encoding='utf-8') as f:
                    results = json.load(f)
            except (json.JSONDecodeError, FileNotFoundError):
                results = []
        
        results.append({"image_path": image_path, "edit_instruction": edit_instruction})
        
        with open(self.results_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"结果已保存到 {self.results_file}")

    def generate_edit_instruction(self, task_description: str, image_path: str) -> dict:
        system_prompt = """You are a professional image analysis and editing expert. Your task is to:

1. Carefully analyze the image to identify the most difficult-to-distinguish small-scale targets
2. Find a visually extremely similar but different replacement object
3. Generate one precise editing instruction

Return results in JSON format with:
- "original_image_caption": Detailed caption of the original image
- "high_difficulty_entities": Entities with highest cognitive difficulty
- "edit_instruction": Specific editing instruction for replacement
- "edited_image_caption": Caption of the edited image after replacement

Requirements:
- Focus on smallest, most unclear targets
- Replacement must be extremely visually similar
- Maintain overall composition unchanged
- Be concise and specific"""

        user_message = f"""Analyze this image to find difficult-to-distinguish targets and design similar replacements.

Task: {task_description}

Focus on:
1. Smallest, most unclear targets
2. Extremely similar replacement objects
3. Maintain other elements unchanged"""

        try:
            messages = [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user", 
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": user_message}
                    ]
                }
            ]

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

            generated_ids = self.model.generate(**inputs, max_new_tokens=1500)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            try:
                result = json.loads(output_text)
            except json.JSONDecodeError:
                result = {"raw_response": output_text, "error": "响应不是有效的JSON格式"}

            self.save_result(image_path, result)
            return {"success": True, "result": result}

        except Exception as e:
            error_result = {"error": str(e)}
            self.save_result(image_path, error_result)
            return {"success": False, "error": str(e)}

    def batch_process(self, task_description: str, image_paths: list, output_file: Optional[str] = None) -> list:
        results = []
        for i, image_path in enumerate(image_paths):
            print(f"处理第 {i+1}/{len(image_paths)} 张图像: {image_path}")
            
            result = self.generate_edit_instruction(task_description, image_path)
            result["image_path"] = image_path
            results.append(result)
            
            print("✓ 处理成功" if result["success"] else f"✗ 处理失败: {result['error']}")

        if output_file:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=2)
            print(f"结果已保存到: {output_file}")

        return results

def main():
    editor = Qwen2VLImageEditor(results_file="replace.json")
    
    task_description = "Identify the most difficult-to-distinguish small-scale target and replace it with another object visually similar to the original one."

    PROJECT_ROOT = "/workdir"
    image_dir = os.path.join(PROJECT_ROOT, "preprocess/processed_images")

    if os.path.exists(image_dir):
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_paths = [
            os.path.join(image_dir, f) for f in os.listdir(image_dir)
            if any(f.lower().endswith(ext) for ext in image_extensions)
        ]
    
    print(f"找到 {len(image_paths)} 张图片，开始批量处理...")
    
    results = editor.batch_process(
        task_description=task_description,
        image_paths=image_paths,
        output_file="batch_replace_results.json"
    )
    
    success_count = sum(1 for r in results if r["success"])
    failed_count = len(results) - success_count
    
    print(f"\n=== 批量处理完成 ===")
    print(f"总共处理: {len(results)} 张图片")
    print(f"成功: {success_count} 张")
    print(f"失败: {failed_count} 张")
    
    if failed_count > 0:
        print("\n失败的图片:")
        for result in results:
            if not result["success"]:
                print(f"- {result['image_path']}: {result['error']}")

if __name__ == "__main__":
    main()