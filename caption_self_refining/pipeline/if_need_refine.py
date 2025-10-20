import openai
import base64
import json
import os
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
import time

INPUT_JSON_PATH = "original_captions.json"
OUTPUT_JSON_PATH = "if_need_refine.json"

class Qwen2_5VLCaptionChecker:
    def __init__(self, model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

    def needs_refinement_check(self, image_path: str, caption: str) -> bool:
        prompt = f"""You are a meticulous image description quality checker. Your task is to determine if a caption requires refinement by checking for specific types of errors or omissions.

Please evaluate the caption based on the following criteria:
1. **Accuracy of Descriptions**: Is the description of every object and element in the image completely accurate? Are there any factual errors?
2. **Omission of Details**: Does the caption omit any details, including less obvious objects, specific features of elements (e.g., color, texture, facial expressions), or important background context?
3. **Text in Image**: If there is any visible text in the image, does the caption fail to transcribe or describe its specific content?

**Current Caption**: "{caption}"

Based on a strict evaluation against the criteria above, does this caption need refinement? Please respond with only "1" if it needs refinement, or "0" if it is acceptable. Do not provide any explanation."""

        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image_path},
                        {"type": "text", "text": prompt}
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

            generated_ids = self.model.generate(**inputs, max_new_tokens=5, temperature=0.0)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            content = output_text.strip()
            if content == "1":
                return True
            elif content == "0":
                return False
            else:
                tqdm.write(f"\n模型返回意外内容 '{content}'，默认判断为需要优化")
                return True
                
        except FileNotFoundError:
            tqdm.write(f"\n错误：找不到图片文件 {image_path}")
            return False
        except Exception as e:
            tqdm.write(f"\n处理 {image_path} 时发生错误: {e}")
            return False

def main():
    checker = Qwen2_5VLCaptionChecker()

    try:
        with open(INPUT_JSON_PATH, 'r', encoding='utf-8') as f:
            input_data = json.load(f)
    except FileNotFoundError:
        print(f"错误: 输入文件未找到 '{INPUT_JSON_PATH}'")
        return
    except json.JSONDecodeError:
        print(f"错误: 解析JSON失败 '{INPUT_JSON_PATH}'。请检查文件格式。")
        return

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
                        print(f"已加载 {len(results)} 条已审查的结果从 {OUTPUT_JSON_PATH}")
                    else:
                        results = []
        except (json.JSONDecodeError, IOError):
            results = []

    items_to_process = []
    temp_processed_paths = set(processed_image_paths)
    for item in input_data[:5000]:
        image_path = item.get("image_path")
        if image_path and image_path not in temp_processed_paths:
            items_to_process.append(item)
            temp_processed_paths.add(image_path)

    if not items_to_process:
        print("\n所有项目均已审查完毕，无需操作。")
        return

    print(f"找到 {len(items_to_process)} 个待处理项目，开始审查...")

    # 迭代处理，对图说进行审查
    for item in tqdm(items_to_process, desc="审查图说中"):
        image_path = item.get("image_path")
        caption = item.get("caption")

        if not image_path or not caption:
            tqdm.write(f"\n跳过无效项目（缺少image_path或caption）: {item}")
            continue

        try:
            needs_refine_bool = checker.needs_refinement_check(image_path, caption)
            need_refine_val = 1 if needs_refine_bool else 0

            new_result = {
                "image_path": image_path,
                "original_caption": caption,
                "need_refine": need_refine_val
            }
            results.append(new_result)

            temp_output_path = OUTPUT_JSON_PATH + ".tmp"
            with open(temp_output_path, 'w', encoding='utf-8') as f:
                json.dump(results, f, ensure_ascii=False, indent=4)
            os.rename(temp_output_path, OUTPUT_JSON_PATH)

        except Exception as e:
            tqdm.write(f"\n处理 {image_path} 时发生错误，已跳过。错误: {e}")
            continue

    need_refine_count = sum(1 for r in results if r.get("need_refine") == 1)
    no_refine_count = len(results) - need_refine_count
    
    print(f"\n=== 审查完成 ===")
    print(f"总共审查: {len(results)} 个caption")
    print(f"需要优化: {need_refine_count} 个")
    print(f"无需优化: {no_refine_count} 个")
    print(f"结果已保存至 '{OUTPUT_JSON_PATH}'")

if __name__ == "__main__":
    main()