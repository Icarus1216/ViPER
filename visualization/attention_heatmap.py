from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
import torch
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.patches import Rectangle
import os
import cv2
from matplotlib.colors import Normalize


model_path = ""

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto", 
    trust_remote_code=True,
    output_attentions=True,
    attn_implementation="eager"
)

processor = AutoProcessor.from_pretrained(
    model_path,
    trust_remote_code=True
)

def analyze_single_image_attention(all_attentions, input_ids, tokenizer):
    """
    分析对单张图片不同区域的注意力分布
    """
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    
    print("\n=== 单图片区域注意力分析 ===")
    
    # 找到图片token的位置
    vision_start_pos = None
    vision_end_pos = None
    
    for i, token in enumerate(tokens):
        if '<|vision_start|>' in token:
            vision_start_pos = i
        elif '<|vision_end|>' in token:
            vision_end_pos = i
            break
    
    print(f"图片token范围: {vision_start_pos} - {vision_end_pos}")
    
    if not all_attentions:
        print("没有可供分析的注意力数据。")
        return
    
    # 遍历每个生成步骤的注意力
    for step_idx, step_attentions in enumerate(all_attentions):
        if step_attentions is None:
            continue
        
        # 分析最后一层的注意力
        last_layer_attention = step_attentions[-1][0].float().cpu().numpy()
        avg_attention = np.mean(last_layer_attention, axis=0)
        
        # 当前查询token是该步骤序列中的最后一个
        query_token_idx = avg_attention.shape[0] - 1
        token_attention = avg_attention[query_token_idx]
        
        print(f"\n--- 生成Token {step_idx + 1} 的图片注意力分析 ---")
        
        # 分析对图片的注意力
        if vision_start_pos is not None and vision_end_pos is not None:
            if vision_start_pos < len(token_attention) and vision_end_pos < len(token_attention):
                # 计算对图片的注意力
                img_attention = token_attention[vision_start_pos:vision_end_pos+1]
                img_total_attention = np.sum(img_attention)
                img_max_attention = np.max(img_attention)
                img_avg_attention = np.mean(img_attention)
                
                print(f"  图片注意力统计:")
                print(f"    - 总注意力: {img_total_attention:.4f}")
                print(f"    - 平均注意力: {img_avg_attention:.6f}")
                print(f"    - 最大注意力: {img_max_attention:.6f}")

def visualize_single_image_attention(all_attentions, input_ids, tokenizer, save_dir="single_image_attention"):
    """
    计算所有生成token的平均注意力，可视化最后三层对单张图片的注意力分布
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    
    # 识别图片的token范围
    vision_start_pos = None
    vision_end_pos = None
    
    for i, token in enumerate(tokens):
        if '<|vision_start|>' in token:
            vision_start_pos = i
        elif '<|vision_end|>' in token:
            vision_end_pos = i
            break
    
    print(f"\n=== 单图片平均注意力计算 ===")
    print(f"图片范围: {vision_start_pos} - {vision_end_pos}")
    print(f"计算 {len(all_attentions)} 个生成步骤的平均注意力...")
    
    # 收集每个生成步骤对图片区域的注意力
    layer_image_attentions = {}  # {layer_idx: {step_idx: attention_to_image}}
    
    for step_idx, step_attentions in enumerate(all_attentions):
        if step_attentions is None:
            continue
        
        # 只处理最后三层
        last_three_layers = step_attentions[-3:]
        layer_start_idx = len(step_attentions) - 3
        
        for layer_idx, layer_attention in enumerate(last_three_layers):
            actual_layer_idx = layer_start_idx + layer_idx
            
            # 获取当前步骤的注意力矩阵
            attention_matrix = layer_attention[0].float().cpu().numpy()  # [num_heads, seq_len, seq_len]
            avg_attention = np.mean(attention_matrix, axis=0)  # [seq_len, seq_len]
            
            # 获取当前生成token的位置（序列的最后一个位置）
            current_gen_token_idx = avg_attention.shape[0] - 1
            
            # 提取对图片区域的注意力
            if actual_layer_idx not in layer_image_attentions:
                layer_image_attentions[actual_layer_idx] = {}
            
            # 对图片的注意力
            if vision_start_pos is not None and vision_end_pos is not None:
                img_attention = avg_attention[current_gen_token_idx, vision_start_pos:vision_end_pos+1]
                
                layer_image_attentions[actual_layer_idx][step_idx] = {
                    'img_attention': img_attention,
                    'gen_token_idx': step_idx
                }
    
    print(f"收集了 {len(layer_image_attentions)} 层的图片注意力数据")
    
    # 为每一层生成可视化
    for layer_idx in sorted(layer_image_attentions.keys()):
        layer_data = layer_image_attentions[layer_idx]
        
        if not layer_data:
            continue
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle(f'Layer {layer_idx} - Single Image Attention Analysis', fontsize=16)
        
        img_attentions_all_steps = []
        step_indices = []
        
        for step_idx in sorted(layer_data.keys()):
            step_data = layer_data[step_idx]
            img_attentions_all_steps.append(step_data['img_attention'])
            step_indices.append(step_idx)
        
        # 子图1: 图片的注意力热力图
        if img_attentions_all_steps:
            img_matrix = np.array(img_attentions_all_steps)
            im1 = axes[0, 0].imshow(img_matrix, cmap='Blues', aspect='auto')
            axes[0, 0].set_title('Generated Tokens -> Image Patches')
            axes[0, 0].set_xlabel('Image Token Position')
            axes[0, 0].set_ylabel('Generation Step')
            
            # 添加颜色条
            cbar1 = plt.colorbar(im1, ax=axes[0, 0])
            cbar1.set_label('Attention Weight')
            
            # 添加统计信息
            total_attn = np.sum(img_matrix)
            max_attn = np.max(img_matrix)
            axes[0, 0].text(0.02, 0.98, f'Total: {total_attn:.4f}\nMax: {max_attn:.6f}',
                           transform=axes[0, 0].transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
        
        # 子图2: 每个生成步骤的总注意力
        if img_attentions_all_steps:
            img_totals = [np.sum(attn) for attn in img_attentions_all_steps]
            
            axes[0, 1].plot(range(len(img_totals)), img_totals, 'b-', marker='o', linewidth=2)
            axes[0, 1].set_title('Total Attention per Generation Step')
            axes[0, 1].set_xlabel('Generation Step')
            axes[0, 1].set_ylabel('Total Attention Weight')
            axes[0, 1].grid(True, alpha=0.3)
            
            # 添加趋势信息
            if len(img_totals) > 1:
                trend = "增加" if img_totals[-1] > img_totals[0] else "减少"
                axes[0, 1].text(0.02, 0.98, f'趋势: {trend}\n开始: {img_totals[0]:.4f}\n结束: {img_totals[-1]:.4f}',
                               transform=axes[0, 1].transAxes, verticalalignment='top',
                               bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8))
        
        # 子图3: 注意力分布柱状图
        if img_attentions_all_steps:
            # 计算平均注意力分布
            avg_img_attention = np.mean(img_matrix, axis=0)
            
            axes[1, 0].bar(range(len(avg_img_attention)), avg_img_attention, color='skyblue', alpha=0.7)
            axes[1, 0].set_title('Average Attention Distribution Across Image Patches')
            axes[1, 0].set_xlabel('Image Patch Index')
            axes[1, 0].set_ylabel('Average Attention Weight')
            axes[1, 0].grid(True, alpha=0.3)
        
        # 子图4: 注意力变化趋势
        if img_attentions_all_steps and len(img_attentions_all_steps) > 1:
            # 计算每个patch位置的注意力变化趋势
            patch_trends = []
            for patch_idx in range(img_matrix.shape[1]):
                patch_attention_over_time = img_matrix[:, patch_idx]
                if len(patch_attention_over_time) > 1:
                    trend = patch_attention_over_time[-1] - patch_attention_over_time[0]
                    patch_trends.append(trend)
                else:
                    patch_trends.append(0)
            
            colors = ['red' if t < 0 else 'green' for t in patch_trends]
            axes[1, 1].bar(range(len(patch_trends)), patch_trends, color=colors, alpha=0.7)
            axes[1, 1].set_title('Attention Change Trend per Patch')
            axes[1, 1].set_xlabel('Image Patch Index')
            axes[1, 1].set_ylabel('Attention Change (End - Start)')
            axes[1, 1].axhline(y=0, color='black', linestyle='-', alpha=0.5)
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f"{save_dir}/layer_{layer_idx}_single_image_attention_analysis.png",
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Layer {layer_idx} single image attention analysis saved")
        
        # 输出统计信息
        if img_attentions_all_steps:
            total_img = sum(np.sum(attn) for attn in img_attentions_all_steps)
            avg_per_step = total_img / len(img_attentions_all_steps)
            
            print(f"  - 对图片的总注意力: {total_img:.4f}")
            print(f"  - 平均每步注意力: {avg_per_step:.4f}")

def visualize_attention_on_single_image(all_attentions, input_ids, tokenizer, image, save_dir="single_attention_overlay"):
    """
    Qwen2.5-VL单图像注意力热图可视化 - 使用全部层的平均注意力
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # 定义模型使用的patch尺寸常量
    PATCH_SIZE = 14
    
    tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
    
    # 找到图片token位置
    vision_start_pos = None
    vision_end_pos = None
    
    for i, token in enumerate(tokens):
        if '<|vision_start|>' in token:
            vision_start_pos = i
        elif '<|vision_end|>' in token:
            vision_end_pos = i
            break
    
    if vision_start_pos is None or vision_end_pos is None:
        print("错误: 无法准确识别图片token边界。")
        return
    
    # 使用全部层进行平均
    total_layers = len(all_attentions[0])
    last_n_layers = total_layers  # 使用全部层
    layer_start_idx = 0  # 从第0层开始
    
    print(f"\n使用全部{total_layers}层 (第{layer_start_idx}层到第{total_layers-1}层) 的平均注意力进行可视化...")
    
    # 累积并平均所有生成token对输入token的注意力
    total_attention_on_inputs = None
    num_generated_tokens = len(all_attentions)
    
    for step_idx, step_attentions in enumerate(all_attentions):
        if step_attentions is None:
            continue
        
        # 对全部层计算平均
        layers_to_avg = step_attentions[layer_start_idx:]
        
        # 计算当前步骤全部层的平均注意力
        step_layer_avg = None
        for layer_attention in layers_to_avg:
            attention_matrix = layer_attention[0].float().cpu().numpy()
            avg_attention = np.mean(attention_matrix, axis=0)
            
            if step_layer_avg is None:
                step_layer_avg = avg_attention
            else:
                step_layer_avg += avg_attention
        
        if step_layer_avg is not None:
            step_layer_avg /= len(layers_to_avg)  # 对层进行平均
            
            current_gen_token_idx = step_layer_avg.shape[0] - 1
            attention_vector = step_layer_avg[current_gen_token_idx, :len(tokens)]
            
            if total_attention_on_inputs is None:
                total_attention_on_inputs = attention_vector
            else:
                total_attention_on_inputs += attention_vector
    
    if total_attention_on_inputs is None:
        print("  - 没有可处理的注意力数据。")
        return
    
    total_attention_on_inputs /= num_generated_tokens
    
    # 生成图片热力图
    img_attn_vector = total_attention_on_inputs[vision_start_pos+1:vision_end_pos]
    num_token_patches = len(img_attn_vector)
    
    if num_token_patches == 0:
        print(f"  - 警告: 图片没有找到图像 patch token，跳过可视化。")
        return
    
    w, h = image.size
    if w == 0 or h == 0:
        print(f"  - 错误: 图片尺寸无效，跳过。")
        return
    
    aspect_ratio = h / w
    
    # 基于宽高比和patch总数，估算网格的宽度
    estimated_grid_w = (num_token_patches / aspect_ratio) ** 0.5
    
    # 寻找num_token_patches的整数因子，哪个最接近估算出的grid_w
    best_grid_w = 1
    for i in range(1, int(num_token_patches**0.5) + 1):
        if num_token_patches % i == 0:
            if abs(i - estimated_grid_w) < abs(best_grid_w - estimated_grid_w):
                best_grid_w = i
            if abs(num_token_patches//i - estimated_grid_w) < abs(best_grid_w - estimated_grid_w):
                best_grid_w = num_token_patches//i
    
    grid_w = best_grid_w
    grid_h = num_token_patches // grid_w
    
    print(f"  - 信息: 图片推断出的 patch 网格为 {grid_w}x{grid_h} ({num_token_patches} patches)。")
    
    if grid_w == 0 or grid_h == 0:
        print(f"  - 错误: 图片的网格维度计算错误，跳过可视化。")
        return
    
    # 将一维向量重塑为能反映图像原始宽高比的二维网格
    attention_grid = img_attn_vector.reshape((grid_h, grid_w))
    
    # 使用最近邻插值创建块状热力图
    heatmap = cv2.resize(attention_grid, (w, h), interpolation=cv2.INTER_CUBIC)
    
    # 创建热力图
    cmap = plt.get_cmap('jet')
    norm = Normalize(vmin=heatmap.min(), vmax=heatmap.max())
    heatmap_colored_rgb = (cmap(norm(heatmap))[:, :, :3] * 255).astype(np.uint8)
    heatmap_colored_bgr = cv2.cvtColor(heatmap_colored_rgb, cv2.COLOR_RGB2BGR)
    
    original_img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    overlayed_image = cv2.addWeighted(original_img_cv, 0.6, heatmap_colored_bgr, 0.4, 0)
    
    fig, ax = plt.subplots(figsize=(w/100 + 1.5, h/100), dpi=100)
    ax.imshow(cv2.cvtColor(overlayed_image, cv2.COLOR_BGR2RGB))
    ax.axis('off')
    
    # 添加颜色条
    norm = Normalize(vmin=0, vmax=1)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=0.046, pad=0.04)
    cbar.set_label('Attention Weight (Normalized)', rotation=270, labelpad=20, fontsize=12)
    
    # 保存图片
    output_path = f"{save_dir}/all_{total_layers}_layers_avg_single_image_attention_overlay.png"
    plt.savefig(output_path, bbox_inches='tight', pad_inches=0.1)
    plt.close(fig)
    
    print(f"  - 已保存: {output_path}")

# 主执行代码
if __name__ == "__main__":
    # 单图像路径
    image_path = ""
    image = Image.open(image_path)

    messages = [
        {
            "role": "user", 
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "What is the color scheme of the costumes worn by the men in the parade?Options: A: Red, blue, and black, B: Yellow, red, and gold, C: Green, orange, and white, D: Black, white, and gray\nFIRST think about the reasoning process as an internal monologue and then provide a single word or number as the final answer."},
            ],
        }
    ]

    #\nFIRST think about the reasoning process as an internal monologue and then provide a single word or number as the final answer.
    

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    
    inputs = processor(
        text=[text],
        images=[image],
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to("cuda")
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            pad_token_id=processor.tokenizer.eos_token_id,
            output_attentions=True,
            return_dict_in_generate=True
        )
    
    generated_ids = outputs.sequences
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True
    )
    
    print("生成结果:")
    print(output_text[0])
    print("\n" + "="*50)
    
    # 可视化注意力图
    if hasattr(outputs, 'attentions') and outputs.attentions:
        print("\n" + "="*60)
        print("开始生成单图像注意力热力图叠加...")
        
        visualize_attention_on_single_image(
            outputs.attentions,
            inputs.input_ids,
            processor.tokenizer,
            image,
            save_dir="attention_overlay_7"
        )
        
        print("注意力热力图叠加完成！图片保存在 'attention_overlay' 目录中")
    else:
        print("未能获取注意力权重，请检查模型配置")
        print(f"outputs类型: {type(outputs)}")
        print(f"outputs属性: {dir(outputs)}")