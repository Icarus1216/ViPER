import openai
import base64
import os
import json
import time
from dotenv import load_dotenv
from typing import List, Dict
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

class Qwen2_5VLCaptionGenerator:
    def __init__(self, model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_path)

    def get_detailed_caption(self, image_path: str) -> str:
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Please provide a detailed, natural language caption for this image. Describe all significant elements, including objects, their attributes (color, texture), their spatial relationships, the background, and any actions or interactions taking place. Be as meticulous as possible. Only output the caption text."
                        },
                        {
                            "type": "image",
                            "image": image_path
                        }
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

            generated_ids = self.model.generate(**inputs, max_new_tokens=500)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            return output_text.strip()

        except FileNotFoundError:
            return "Error: Image file not found."
        except Exception as e:
            tqdm.write(f"\n处理图像时出错 ({os.path.basename(image_path)}): {e}")
            return f"Error: {str(e)}"

def generate_captions_for_directory(directory_path: str, output_file: str):
    if not os.path.isdir(directory_path):
        print(f"错误：目录 '{directory_path}' 不存在。")
        return

    caption_generator = Qwen2_5VLCaptionGenerator()
    
    # 读取已有的结果以支持断点续传
    results: List[Dict[str, str]] = []
    processed_paths = set()
    if os.path.exists(output_file):
        try:
            with open(output_file, 'r', encoding='utf-8') as f:
                results = json.load(f)
                processed_paths = {item['image_path'] for item in results if isinstance(item, dict) and 'image_path' in item}
            print(f"已从 {output_file} 加载 {len(processed_paths)} 条已有结果。")
        except (json.JSONDecodeError, IOError) as e:
            print(f"警告：无法读取或解析 {output_file}。将创建新文件。错误: {e}")
            results = []
            processed_paths = set()


    supported_extensions = ('.png', '.jpg', '.jpeg', '.webp', '.gif', '.bmp', '.tiff')

    # 筛选出未处理的图片
    all_image_files = [f for f in os.listdir(directory_path) if f.lower().endswith(supported_extensions)]
    files_to_process = [f for f in all_image_files if os.path.join(directory_path, f) not in processed_paths]

    if not files_to_process:
        print("所有图片均已处理完毕。")
        return

    print(f"找到 {len(all_image_files)} 张图片，其中 {len(files_to_process)} 张需要处理。")

    for filename in tqdm(files_to_process, desc="生成 Captions"):
        image_path = os.path.join(directory_path, filename)
        
        caption = caption_generator.get_detailed_caption(image_path)
        
        if caption.startswith("Error:"):
            tqdm.write(f"\n处理 {filename} 时发生错误，已跳过: {caption}")
            continue
        
        results.append({
            "image_path": image_path,
            "caption": caption
        })
        
        # 每处理一张图片就立即保存
        try:
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=4, ensure_ascii=False)
        except IOError as e:
            tqdm.write(f"\n错误：在处理 {filename} 后无法写入文件 {output_file}。错误信息: {e}")

    print(f"\n处理完成。所有结果已保存到文件: {output_file}")


if __name__ == "__main__":
    IMAGES_DIRECTORY = "/workdir/preprocess/processed_images"
    OUTPUT_JSON_FILE = "orinigal_captions.json"

    if not os.path.exists(IMAGES_DIRECTORY):
        os.makedirs(IMAGES_DIRECTORY)
    else:
        generate_captions_for_directory(
            directory_path=IMAGES_DIRECTORY,
            output_file=OUTPUT_JSON_FILE
        )