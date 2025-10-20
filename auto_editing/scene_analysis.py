import json
import os
from typing import Dict, List, Any
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch
from PIL import Image

class SceneAnalyzer:
    def __init__(self, model_path: str = "Qwen/Qwen2.5-VL-7B-Instruct"):
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self.processor = AutoProcessor.from_pretrained(model_path)
    
    def generate_scene_graph_prompt(self) -> str:
        return """Please perform a deep analysis of the input image and return a detailed scene graph in JSON format.

Required output structure:

1. **Scene Graph (scene_graph)**:
   - objects: List of all identifiable objects, each containing:
     - id: Unique identifier (format: obj_1, obj_2, ...)
     - name: Object name
     - attributes: Visual attributes (color, material, state, pose, size, etc.)
     - bbox: Bounding box coordinates [x1, y1, x2, y2] (if estimable)
     - confidence: Recognition confidence score
   - relationships: List of relationships between objects, each containing:
     - subject_id: Subject object ID
     - predicate: Relationship type (e.g., "on top of", "near", "contains", etc.)
     - object_id: Object ID
     - confidence: Relationship confidence score

2. **Detailed Caption (detailed_caption)**:
   - Detailed textual description of the entire scene, including environment, atmosphere, main activities, etc.

3. **Scene Metadata (scene_metadata)**:
   - scene_type: Scene type (indoor/outdoor/natural/urban, etc.)
   - lighting: Lighting conditions
   - weather: Weather conditions (if applicable)
   - time_of_day: Time period (if inferable)
   - overall_mood: Overall atmosphere

Please ensure the output is in valid JSON format without any other text."""

    def generate_target_selection_prompt(self, scene_data: Dict[str, Any]) -> str:
        return f"""Based on the following scene analysis results, please select the single target object with the highest recognition difficulty in the image.

Scene analysis results:
{json.dumps(scene_data, ensure_ascii=False, indent=2)}

Please consider the following factors to determine recognition difficulty:
- Is the object blurred, occluded, transparent, or similar to the background?
- Is the object very small, distant, or has a complex shape?
- Is the object in shadow or under poor lighting conditions?
- Does the object overlap or blend with other objects?

Please return your selection in JSON format:

{{
  "selected_target_id": "ID of the selected target object"
}}

Only return the target ID, no other information needed. Please ensure the output is in valid JSON format."""

    def analyze_scene(self, image_path: str) -> Dict[str, Any]:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image_path},
                    {"type": "text", "text": self.generate_scene_graph_prompt()}
                ]
            }
        ]
        
        try:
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

            generated_ids = self.model.generate(**inputs, max_new_tokens=2000)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            return json.loads(output_text)
            
        except json.JSONDecodeError as e:
            print(f"JSON解析错误: {e}")
            return None
        except Exception as e:
            print(f"场景分析错误: {e}")
            return None

    def select_hardest_target(self, scene_data: Dict[str, Any]) -> str:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": self.generate_target_selection_prompt(scene_data)}
                ]
            }
        ]
        
        try:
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

            generated_ids = self.model.generate(**inputs, max_new_tokens=100)
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = self.processor.batch_decode(
                generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )[0]

            selection_result = json.loads(output_text)
            return selection_result.get('selected_target_id')
            
        except Exception as e:
            print(f"目标选择错误: {e}")
            return None

    def batch_analyze(self, image_paths: List[str], output_file: str = "scene_analysis_results.json") -> List[Dict]:
        results = []
        
        for i, image_path in enumerate(image_paths):
            print(f"分析第 {i+1}/{len(image_paths)} 张图像: {image_path}")
            
            scene_data = self.analyze_scene(image_path)
            
            if scene_data:
                target_id = self.select_hardest_target(scene_data)
                
                target_obj = None
                if target_id:
                    objects = scene_data.get('scene_graph', {}).get('objects', [])
                    for obj in objects:
                        if obj.get('id') == target_id:
                            target_obj = obj
                            break
                
                result = {
                    "metadata": {
                        "image_path": image_path,
                        "image_name": os.path.splitext(os.path.basename(image_path))[0]
                    },
                    "scene_analysis": scene_data,
                    "target_selection": {
                        "target_id": target_id,
                        "target_name": target_obj.get('name') if target_obj else None,
                        "target_bbox": target_obj.get('bbox') if target_obj else None,
                        "target_object": target_obj
                    },
                    "success": True
                }
                print("✓ 分析成功")
            else:
                result = {
                    "metadata": {
                        "image_path": image_path,
                        "image_name": os.path.splitext(os.path.basename(image_path))[0]
                    },
                    "success": False,
                    "error": "场景分析失败"
                }
                print("✗ 分析失败")
            
            results.append(result)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"结果已保存到: {output_file}")
        return results

def main():
    analyzer = SceneAnalyzer()
    
    PROJECT_ROOT = "/workdir"
    image_dir = os.path.join(PROJECT_ROOT, "preprocess/processed_images")
    
    if os.path.exists(image_dir):
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_paths = [
            os.path.join(image_dir, f) for f in os.listdir(image_dir)
            if any(f.lower().endswith(ext) for ext in image_extensions)
        ]
    
    print(f"找到 {len(image_paths)} 张图片，开始批量分析...")
    
    results = analyzer.batch_analyze(
        image_paths=image_paths,
        output_file="batch_scene_analysis_results.json"
    )
    
    # 统计结果
    success_count = sum(1 for r in results if r.get("success"))
    failed_count = len(results) - success_count
    
    print(f"\n=== 批量分析完成 ===")
    print(f"总共处理: {len(results)} 张图片")
    print(f"成功: {success_count} 张")
    print(f"失败: {failed_count} 张")
    
    if failed_count > 0:
        print("\n失败的图片:")
        for result in results:
            if not result.get("success"):
                print(f"- {result['metadata']['image_path']}")

def get_target_info(scene_data: Dict[str, Any], target_id: str) -> Dict[str, Any]:
    if not scene_data or not target_id:
        return None
    
    objects = scene_data.get('scene_graph', {}).get('objects', [])
    
    for obj in objects:
        if obj.get('id') == target_id:
            return {
                'id': obj.get('id'),
                'name': obj.get('name'),
                'bbox': obj.get('bbox', []),
                'attributes': obj.get('attributes', {}),
                'confidence': obj.get('confidence', 0.0)
            }
    
    return None

if __name__ == "__main__":
    main()