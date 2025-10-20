import openai
import base64
from typing import Optional
import json
import os
from transformers import Qwen2VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

class Qwen2VLSpatialEditor:
    def __init__(self, model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct", results_file: str = "spatial_edit.json"):
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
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

1. Carefully analyze the image to identify pairs of objects that have clear spatial relationships
2. Select ONE pair of objects whose spatial relationship can be meaningfully changed
3. Generate ONE precise editing instruction to alter their spatial relationship while keeping all other parts unchanged

Please return results in the following JSON format:
{
    "selected_object_pair": {
        "object_1": {
            "description": "Description of the first object",
            "current_location": "Current location/position of object 1"
        },
        "object_2": {
            "description": "Description of the second object", 
            "current_location": "Current location/position of object 2"
        },
        "current_spatial_relationship": "Description of their current spatial relationship"
    },
    "edit_instruction": "Specific editing instruction to change the spatial relationship"
}

Key focus points:
- Select objects that have a clear, identifiable spatial relationship
- The new spatial relationship should be significantly different but realistic
- Only ONE pair of objects should be modified
- All other objects and elements should remain in their original positions"""

        user_message = f"""Please analyze this image to identify pairs of objects with clear spatial relationships, then select ONE pair and design a modification to change their spatial relationship.

Task requirements: {task_description}

Please pay special attention to:
1. Identify objects that have clear spatial relationships (above/below, left/right, in front/behind, etc.)
2. Select only ONE pair of objects to modify
3. Design a realistic but different spatial arrangement for this pair
4. Generate only ONE precise editing instruction for the spatial change
5. Ensure all other objects remain in their original positions"""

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
    editor = Qwen2VLSpatialEditor(results_file="spatial_edit.json")
    
    task_description = "Identify one pair of objects in the image and change their spatial relationship while keeping all other elements unchanged."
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
        output_file="batch_spatial_edit_results.json"
    )
    
    # 统计处理结果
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