#!/usr/bin/env python3
"""
DAGF 验证脚本（无 overlay，紧凑 PPT）
功能：
  1. 读取配置与验证集
  2. 使用 IQAModel 对 (good, bad) 图像对打分
  3. 计算配对准确率并输出 txt / json
  4. 可选：生成紧凑 PPT（原图 + 质量图，图片无损嵌入）
"""

from __future__ import annotations

import os
import sys
import yaml
import json
import time
import torch
import argparse
import numpy as np
from pathlib import Path
from typing import Dict, List, Any
from tqdm import tqdm
import torch.nn.functional as F 
from torchvision.utils import save_image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dagf.inference import IQAModel
from dagf.data import build_pairs_dataset
from dagf.train.transforms import create_transforms

# ----------------------------- 基础工具 ----------------------------- #
def load_config(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

def pair_accuracy(good: List[float], bad: List[float]) -> float:
    return sum(g > b for g, b in zip(good, bad)) / len(good) if good else 0.0

def summarize(good: List[float], bad: List[float]) -> Dict[str, float]:
    g_mean, g_std = np.mean(good), np.std(good)
    b_mean, b_std = np.mean(bad), np.std(bad)
    diff = g_mean - b_mean
    sep = diff / (g_std + b_std) if (g_std + b_std) > 0 else 0.0
    return {
        'pair_accuracy': float(pair_accuracy(good, bad)),
        'good_score_mean': float(g_mean),
        'good_score_std': float(g_std),
        'bad_score_mean': float(b_mean),
        'bad_score_std': float(b_std),
        'score_difference': float(diff),
        'separation_ratio': float(sep),
    }


def find_brightness_related_channel(x: torch.Tensor, y: torch.Tensor) -> int:
    """
    x: (B, 3, H, W) - RGB images
    y: (B, C, H, W) - feature maps
    Returns: index of the channel in y most correlated with image brightness.
    """
    B, C, H, W = y.shape
    y = y.cuda() 
    x = x.cuda() 
    assert x.shape[0] == B, "Shape mismatch between x and y"
    x = F.interpolate(x, size=(H, W), mode='bilinear', align_corners=False)
    # Step 1: Compute brightness (grayscale) from RGB
    # Use standard luminance weights
    weights = torch.tensor([0.299, 0.587, 0.114], device=x.device, dtype=x.dtype)
    brightness = torch.sum(x * weights.view(1, 3, 1, 1), dim=1)  # (B, H, W)

    # Flatten spatial dimensions for correlation
    brightness_flat = brightness.view(B, -1)  # (B, H*W)
    y_flat = y.view(B, C, -1)                # (B, C, H*W)
    brightness_flat = brightness_flat - brightness_flat.mean() 
    brightness_flat = brightness_flat.abs() 
    
    # Normalize (zero-mean, unit-variance) for Pearson correlation
    brightness_norm = F.layer_norm(brightness_flat, normalized_shape=[brightness_flat.shape[1]])
    y_norm = F.layer_norm(y_flat, normalized_shape=[y_flat.shape[2]])  # normalize over spatial dim per channel
    # brightness_norm = brightness_norm -brightness_norm.mean() 
    # brightness_norm = brightness_norm.abs()  # 以中间值为中心，考虑和偏差的相关性 
    # Compute correlation: (B, C)
    corr = torch.mean(brightness_norm.unsqueeze(1) * y_norm, dim=2)  # (B, C)

    # Average over batch
    mean_corr = corr.mean(dim=0)  # (C,)

    # Get channel with highest absolute correlation (or just correlation if sign matters)
    # Use absolute to find strongest linear relationship regardless of sign
    best_channel = torch.argmax(mean_corr.abs()).item()

    return best_channel ,mean_corr[best_channel].cpu().item()
# ----------------------------- 评估 ----------------------------- #
def evaluate(dataset, model: IQAModel, max_samples: int | None = None,output_dir: str = None):
    total = len(dataset) if max_samples is None else min(len(dataset), max_samples)
    good_scores, bad_scores, samples = [], [], []
    running_acc=0 
    right_count=0 
    pbar = tqdm(range(total), desc='eval')
    model.eval() 
    for idx in pbar:
        good_tensor, bad_tensor, info = dataset[idx]
        # 确保 info 是字典，并正确提取路径
        if isinstance(info, dict):
            gpath = info.get('good_path', '')
            bpath = info.get('bad_path', '')
            # 转换为字符串（如果是 Path 对象）
            if gpath and not isinstance(gpath, str):
                gpath = str(gpath)
            if bpath and not isinstance(bpath, str):
                bpath = str(bpath)
            # 如果路径是空字符串，设置为 None
            gpath = gpath if gpath else None
            bpath = bpath if bpath else None
        else:
            # 如果不是字典，尝试其他方式获取路径
            gpath = getattr(info, 'good_path', None) if hasattr(info, 'good_path') else None
            bpath = getattr(info, 'bad_path', None) if hasattr(info, 'bad_path') else None
            # 转换为字符串（如果是 Path 对象）
            if gpath and not isinstance(gpath, str):
                gpath = str(gpath)
            if bpath and not isinstance(bpath, str):
                bpath = str(bpath)
        g_score, g_qmaps = model.infer(good_tensor.half(), return_map=True)
        b_score, b_qmaps = model.infer(bad_tensor.half(), return_map=True)
        g_score =g_score.item()  
        b_score =b_score.item()
        g_qmaps = g_qmaps.squeeze(0)
        b_qmaps = b_qmaps.squeeze(0) 
        gbase=gpath.split("/")[-1].split(".")[0] if gpath else f"sample{idx}_good"
        bbase=bpath.split("/")[-1].split(".")[0] if bpath else f"sample{idx}_bad" 
        #save quality mapso
        os.makedirs(output_dir, exist_ok=True)
        base = Path(output_dir) / 'quality_maps'
        base.mkdir(parents=True, exist_ok=True)
        if output_dir is not None: 
            for ch in range(min(g_qmaps.size(0), 32)):
                g_map = g_qmaps[ch].float().detach().cpu()
                b_map = b_qmaps[ch].float().detach().cpu()
                os.makedirs(base / gbase, exist_ok=True)
                save_image(g_map, base / gbase / f'good_channel{ch:02d}.png')
                save_image(b_map, base / gbase / f'bad_channel{ch:02d}.png')
        g_score_f, b_score_f = float(g_score), float(b_score)
        good_scores.append(g_score_f)
        bad_scores.append(b_score_f)
        samples.append({
            'index': idx, 
            'good_score': g_score_f,
            'bad_score': b_score_f,
            'good_path': gpath,
            'bad_path': bpath,  
            'is_correct': g_score_f > b_score_f,
            "output_dir": output_dir,
            "qmap_output_dir": str(base / gbase) 
        })
        right_count+= g_score_f > b_score_f
        running_acc=right_count/(idx+1) 
        pbar.set_postfix(acc=f'{running_acc:.4f}')
    return good_scores, bad_scores, samples

# ----------------------------- 结果保存 ----------------------------- #
def save_results(metrics: Dict[str, float], samples: List[Dict[str, Any]],
                 output_path: str, meta: Dict[str, Any]):
    payload = {
        'meta': meta,
        'evaluation_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'metrics': metrics,
        'summary': {
            'total_pairs': len(samples),
            'correct': sum(s['is_correct'] for s in samples),
        },
        'details': samples,
    }
    json_path = output_path.with_suffix('.json')
    txt_path = output_path.with_suffix('.txt')
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    with txt_path.open('w', encoding='utf-8') as f:
        f.write('DAGF Validation (no-overlay)\n')
        for k, v in metrics.items():
            f.write(f'{k}: {v}\n')
        f.write(f"total_pairs: {len(samples)}\ncorrect: {payload['summary']['correct']}\n")
    print(f'✔ JSON -> {json_path}')
    print(f'✔ TXT  -> {txt_path}')

# ----------------------------- PPT 生成（紧凑版） ----------------------------- #
def create_ppt_report(samples: List[Dict[str, Any]], output_path: Path,
                      max_slides: int = 100):
    try:
        from pptx import Presentation
        from pptx.util import Inches
        from pptx.enum.text import PP_ALIGN
    except ImportError:
        print('⚠️  python-pptx 未安装，跳过 PPT 生成')
        return

    prs = Presentation()
    # 16:9 宽屏
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)

    # 紧凑布局参数
    margin = Inches(0.1)
    top_margin = Inches(0.1)
    img_height = Inches(3.0)
    grid_top = top_margin + img_height + Inches(0.2)
    grid_height = prs.slide_height - grid_top - margin
    grid_width = (prs.slide_width - 3 * margin) / 2  # 左右各占一半
 
    for idx, item in tqdm(enumerate(samples[:max_slides]), desc='PPT'):
        slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
        # 标题
        tx = slide.shapes.add_textbox(margin, top_margin - Inches(0.25), prs.slide_width - 2 * margin, Inches(0.3))
        tx.text_frame.text = f"Sample {idx} — Good: {item['good_score']:.3f}  Bad: {item['bad_score']:.3f}"
        tx.text_frame.paragraphs[0].font.size = Inches(0.16)

        # 好图 / 坏图 原图
        good_path, bad_path = item['good_path'], item['bad_path']
        if os.path.exists(good_path):
            slide.shapes.add_picture(good_path, margin, top_margin, height=img_height)
        if os.path.exists(bad_path):
            slide.shapes.add_picture(bad_path, margin + grid_width + margin, top_margin, height=img_height)

        # 质量图网格（仅展示前 32 通道）
        for side, prefix in enumerate(['good', 'bad']):
            base = Path(item['qmap_output_dir'])  
            channels = sorted(base.glob(f'{prefix}_channel*.png'))[:32]

            cols = int(np.ceil(np.sqrt(len(channels))))
            rows = int(np.ceil(len(channels) / cols))
            ch_w = grid_width / cols
            ch_h = grid_height / rows
            left = margin + side * (grid_width + margin)
            for ch_idx, ch_path in enumerate(channels):
                r, c = divmod(ch_idx, cols)
                slide.shapes.add_picture(str(ch_path),
                                         left + c * ch_w + Inches(0.02),
                                         grid_top + r * ch_h + Inches(0.02),
                                         width=ch_w - Inches(0.04),
                                         height=ch_h - Inches(0.04))
 
    prs.save(output_path)
    print(f'✔ PPT -> {output_path}  (slides={min(len(samples), max_slides)})')

def evaluate_corr(dataset, model: IQAModel, max_samples: int | None = None,output_dir: str = None): 
    corr_channels = []
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False) 
    model.eval() 
    for batch_idx, (good_tensor, bad_tensor, info) in enumerate(tqdm(dataloader, desc='eval_corr')):
        # DataLoader 会将字典的值批处理成列表，需要按批次处理
        if isinstance(info, dict):
            gpaths = info.get('good_path', [])
            bpaths = info.get('bad_path', [])
            # 确保是列表格式
            if not isinstance(gpaths, list):
                gpaths = [gpaths] if gpaths else []
            if not isinstance(bpaths, list):
                bpaths = [bpaths] if bpaths else []
        else:
            gpaths = []
            bpaths = []
        
        batch_size = good_tensor.shape[0]
        with torch.no_grad():
            _ , g_features = model.infer(good_tensor.half(), return_map=True)
            _ , b_features = model.infer(bad_tensor.half(), return_map=True)
        
        # 处理批次中的每个样本
        for i in range(batch_size):
            gpath = gpaths[i] if i < len(gpaths) and gpaths[i] else None
            bpath = bpaths[i] if i < len(bpaths) and bpaths[i] else None
            # 处理单个样本
            idx = batch_idx * batch_size + i
            
            # 提取单个样本的特征
            good_single = good_tensor[i:i+1].half()
            bad_single = bad_tensor[i:i+1].half()
            g_feat_single = g_features[i:i+1]
            b_feat_single = b_features[i:i+1]
            
            g_channel, g_corr = find_brightness_related_channel(good_single, g_feat_single)
            b_channel, b_corr = find_brightness_related_channel(bad_single, b_feat_single)
            corr_channels.append({
                'index': idx, 
                'good_brightness_channel': g_channel,
                'bad_brightness_channel': b_channel,
                'good_channel_correlation': g_corr,
                'bad_channel_correlation': b_corr,
                'good_path': gpath,
                'bad_path': bpath,  
            })
    return corr_channels

# ----------------------------- 主入口 ----------------------------- #
def main():
    parser = argparse.ArgumentParser(description='DAGF 验证（无 overlay，可选紧凑 PPT）')
    parser.add_argument('--config', required=True, help='训练配置文件')
    parser.add_argument('--checkpoint_dir', required=True, help='best_model 所在目录')
    parser.add_argument('--device', default='auto')
    parser.add_argument('--max_samples', type=int, default=None)
    parser.add_argument('--output_dir', default='./eval_results')
    parser.add_argument('--export_ppt', action='store_true', help='生成紧凑 PPT')
    parser.add_argument('--ppt_max_slides', type=int, default=100)
    parser.add_argument('--eval_corr', action='store_true', help='评估亮度相关通道') 
    args = parser.parse_args()

    for p in (args.config, args.checkpoint_dir):
        if not os.path.exists(p):
            print(f'❌ 不存在: {p}')
            return

    os.makedirs(args.output_dir, exist_ok=True)

    cfg = load_config(args.config)
    val_cfg = cfg.get('dataset', {}).get('val', {})
    if not val_cfg:
        print('❌ 配置未提供验证集')
        return
    
    # 智能查找检查点路径
    checkpoint_dir = Path(args.checkpoint_dir)
    state_dict_path = None
    
    # 1. 优先查找 best_model 目录
    best_model_path = checkpoint_dir / 'best_model'
    if best_model_path.exists() and (best_model_path / 'model_state.pt').exists():
        state_dict_path = best_model_path
        print(f'✅ 找到 best_model: {state_dict_path}')
    # 2. 其次查找 checkpoint_epoch_10（向后兼容）
    elif (checkpoint_dir / 'checkpoint_epoch_10').exists():
        state_dict_path = checkpoint_dir / 'checkpoint_epoch_10'
        print(f'✅ 找到 checkpoint_epoch_10: {state_dict_path}')
    # 3. 查找最新的 checkpoint_epoch_X
    else:
        epoch_dirs = sorted(
            [d for d in checkpoint_dir.iterdir() 
             if d.is_dir() and d.name.startswith('checkpoint_epoch_')],
            key=lambda x: int(x.name.replace('checkpoint_epoch_', '')) if x.name.replace('checkpoint_epoch_', '').isdigit() else -1,
            reverse=True
        )
        if epoch_dirs:
            state_dict_path = epoch_dirs[0]
            print(f'✅ 找到最新检查点: {state_dict_path}')
    
    if state_dict_path is None:
        print(f'❌ 在 {args.checkpoint_dir} 中未找到检查点文件')
        print('   请确保目录中包含以下之一:')
        print('   - best_model/model_state.pt')
        print('   - checkpoint_epoch_X/ (X 为 epoch 编号)')
        return
    
    # 转换为字符串路径
    state_dict_path = str(state_dict_path)
    
    print('🔧 加载模型...')
    print(f'从 {state_dict_path} 加载权重', '#' * 20)
    model = IQAModel(config_path=args.config,
                     ckpt_path=state_dict_path,
                     device=args.device,
                     fp16=True)
    print('✅ 模型就绪')

    aug_cfg = cfg.get('training', {}).get('augmentation', {})
    val_tfm = create_transforms(aug_cfg, split='val', image_size=aug_cfg.get('image_size', 448))
    val_dataset = build_pairs_dataset(cfg['dataset'], aug_cfg, 'val', tfm=val_tfm)
    print(f'📚 验证集: {len(val_dataset)} 对')
    if args.eval_corr:
        corr_channels = evaluate_corr(val_dataset, model, args.max_samples,output_dir=args.output_dir)
        corr_path = Path(args.output_dir) / 'corr_channels.json'
        corr_path.write_text(json.dumps(corr_channels, indent=2, ensure_ascii=False), encoding='utf-8') 
        print(f'✔ 亮度相关通道结果 -> {corr_path}')
        return
    good, bad, samples = evaluate(val_dataset, model, args.max_samples,output_dir=args.output_dir)
    metrics = summarize(good, bad)
    print(f"🎯 Pair Accuracy: {metrics['pair_accuracy']:.4f} ({metrics['pair_accuracy']*100:.2f}%)")

    ckpt_name = Path(args.checkpoint_dir).name
    out_stem = Path(args.output_dir) / f'eval_{ckpt_name}_best'
    if args.max_samples is not None:
        out_stem = Path(str(out_stem) + f'_samples{args.max_samples}')

    meta = {
        'config_file': args.config,
        'checkpoint_dir': args.checkpoint_dir,
        'device': args.device,
        'max_samples': args.max_samples,
    }
    save_results(metrics, samples, out_stem, meta)

    if args.export_ppt:
        ppt_path = out_stem.with_suffix('.pptx')
        create_ppt_report(samples, ppt_path, args.ppt_max_slides)

    print('✅ 完成')


if __name__ == '__main__':
    main()
