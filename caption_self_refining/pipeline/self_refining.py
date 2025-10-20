import openai
import base64
import json
import argparse
import os
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import time


INPUT_JSON_PATH = "captions2refine.json"
OUTPUT_JSON_PATH = "self_refinement.json"

class Qwen2_5VLCaptionRefiner:
    def __init__(self, model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

    def get_refinement_suggestions(self, original_image_path: str, reconstructed_image_path: str, caption: str):
        """
        通过比较原始图像、重构图像和caption，识别caption中的错误和遗漏
        """
        prompt = f"""You are an expert in image caption evaluation. Your task is to identify factual errors and omissions in the provided caption by comparing the original image with its reconstructed version generated from the caption.

**Analysis Method**:
1. **Compare the two images**: Examine differences between the original image and the reconstructed image generated from the caption
2. **Identify caption issues**: Where the reconstructed image differs from or fails to match the original, this indicates problems in the caption
3. **Focus on factual errors**: Look for misidentified objects, missing details, incorrect spatial relationships, unmentioned text, wrong colors/attributes

**Current Caption**: "{caption}"

**Your task**: Compare the original image (first image) with the reconstructed image (second image) and identify where the caption led to inaccuracies in reconstruction.

Return your response as a JSON object with a single key "refinement" containing a list of strings. Each string should describe a specific error or omission identified through the image comparison.

- Focus on factual discrepancies revealed by comparing the two images
- Do NOT comment on artistic style differences
- If the caption accurately captures all important details (images are very similar), return {{"refinement": []}}

Example response:
{{"refinement": ["The car color is incorrect - original shows blue car but reconstruction shows red", "Missing person in background that appears in original", "Sign text 'STOP' not captured, leading to generic sign in reconstruction"]}}"""

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": original_image_path},
                        {"type": "image", "image": reconstructed_image_path}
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

            generated_ids = self.model.generate(**inputs, max_new_tokens=1000, temperature=0.0)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            try:
                content = output_text.strip()
                if content.startswith('```'):
                    content = content.split('```')[1]
                    if content.startswith('json'):
                        content = content[4:]
                
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                if json_start >= 0 and json_end > json_start:
                    json_str = content[json_start:json_end]
                    data = json.loads(json_str)
                    if "refinement" in data and isinstance(data["refinement"], list):
                        return data["refinement"]
                
                # 如果JSON解析失败，尝试直接解析整个输出
                data = json.loads(content)
                if "refinement" in data and isinstance(data["refinement"], list):
                    return data["refinement"]
                else:
                    tqdm.write(f"\n模型返回的JSON格式不正确: {content}")
                    return [f"解析错误: {content}"]
                    
            except json.JSONDecodeError as e:
                tqdm.write(f"\n无法解析模型返回的JSON: {e}, Response: {output_text}")
                return [f"JSON解析错误: {output_text[:200]}..."]

        except FileNotFoundError as e:
            tqdm.write(f"\n错误：找不到图片文件: {e}")
            return [f"文件未找到: {e}"]
        except Exception as e:
            tqdm.write(f"\n处理图像时发生错误: {e}")
            return [f"处理错误: {e}"]

def get_reconstructed_image_path(original_image_path: str, reconstructed_dir: str = "reconstructed_images") -> str:
    """
    根据原始图像路径生成重构图像的路径
    假设重构图像存储在指定目录中，文件名保持一致
    """
    filename = os.path.basename(original_image_path)
    name, ext = os.path.splitext(filename)
    # 重构图像可能有不同的后缀或文件名格式
    possible_names = [
        f"{name}_reconstructed{ext}",
        f"{name}_recon{ext}", 
        f"{name}.png",  # 如果重构图像统一为png格式
        filename  # 如果文件名完全一致
    ]
    
    for possible_name in possible_names:
        reconstructed_path = os.path.join(reconstructed_dir, possible_name)
        if os.path.exists(reconstructed_path):
            return reconstructed_path
    
    # 如果找不到，返回可能的路径（调用者需要处理文件不存在的情况）
    return os.path.join(reconstructed_dir, f"{name}_reconstructed{ext}")

def main():
    refiner = Qwen2_5VLCaptionRefiner()

    try:
        with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            input_data = json.load(f)
    except FileNotFoundError:
        print(f"错误: 输入文件未找到 '{INPUT_JSON_PATH}'")
        return
    except json.JSONDecodeError:
        print(f"错误: 解析JSON失败 '{INPUT_JSON_PATH}'。请检查文件格式。")
        return

    # 加载已有的输出结果以支持断点续传
    results = []
    processed_image_paths = set()
    if os.path.exists(OUTPUT_JSON_PATH):
        try:
            with open(OUTPUT_JSON_PATH, 'r', encoding='utf-8') as f:
                content = f.read()
                if content:
                    results = json.loads(content)
                    if isinstance(results, list):
                        for item in results:
                            if isinstance(item, dict) and "image_path" in item:
                                processed_image_paths.add(item["image_path"])
                        print(f"已加载 {len(results)} 条已处理的结果从 {OUTPUT_JSON_PATH}")
                    else:
                        results = []
        except (json.JSONDecodeError, IOError) as e:
            print(f"警告: 无法加载或解析 {OUTPUT_JSON_PATH}。将创建新文件。错误: {e}")
            results = []

    # 预先筛选出需要处理的新项目
    items_to_process = []
    temp_processed_paths = set(processed_image_paths)
    for item in input_data[:2500]:
        image_path = item.get("image_path")
        if image_path and image_path not in temp_processed_paths:
            items_to_process.append(item)
            temp_processed_paths.add(image_path)

    if not items_to_process:
        print("\n所有项目均已处理完毕，无需操作。")
        return

    print(f"找到 {len(items_to_process)} 个待处理项目，开始优化...")

    # 迭代处理
    for item in tqdm(items_to_process, desc="优化图说中"):
        image_path = item.get("image_path")
        caption = item.get("original_caption")

        if not image_path or not caption:
            tqdm.write(f"\n跳过无效项目（缺少image_path或original_caption）: {item}")
            continue

        # 获取重构图像路径
        reconstructed_image_path = get_reconstructed_image_path(image_path)
        
        if not os.path.exists(reconstructed_image_path):
            tqdm.write(f"\n跳过 {image_path}：找不到对应的重构图像 {reconstructed_image_path}")
            continue

        try:
            suggestions_list = refiner.get_refinement_suggestions(
                image_path, reconstructed_image_path, caption
            )

            new_result = {
                "image_path": image_path,
                "reconstructed_image_path": reconstructed_image_path,
                "original_caption": caption,
                "refinement_suggestions": suggestions_list
            }
            results.append(new_result)

            temp_output_path = OUTPUT_JSON_PATH + ".tmp"
            with open(temp_output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
            os.rename(temp_output_path, OUTPUT_JSON_PATH)

        except Exception as e:
            tqdm.write(f"\n处理 {image_path} 时发生错误，已跳过。错误: {e}")
            continue

    has_suggestions_count = sum(1 for r in results if r.get("refinement_suggestions"))
    no_suggestions_count = len(results) - has_suggestions_count
    
    print(f"\n=== 分析完成 ===")
    print(f"总共处理: {len(results)} 个caption")
    print(f"需要修正: {has_suggestions_count} 个")
    print(f"无需修正: {no_suggestions_count} 个")
    print(f"结果已保存至 '{OUTPUT_JSON_PATH}'")

if __name__ == "__main__":
    main()