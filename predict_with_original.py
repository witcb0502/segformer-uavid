from pathlib import Path
import argparse
import shutil

import numpy as np
from PIL import Image

from mmseg.apis import init_model, inference_model


PALETTE = np.array([
    [0, 0, 0],          # Background clutter
    [128, 0, 0],        # Building
    [128, 64, 128],     # Road
    [0, 128, 0],        # Tree
    [128, 128, 0],      # Low vegetation
    [64, 0, 128],       # Moving car
    [192, 0, 192],      # Static car
    [64, 64, 0],        # Human
], dtype=np.uint8)


def colorize_mask(mask):
    h, w = mask.shape
    color = np.zeros((h, w, 3), dtype=np.uint8)

    for class_id, rgb in enumerate(PALETTE):
        color[mask == class_id] = rgb

    return color


def overlay_image(image_rgb, pred_color, alpha=0.55):
    return (image_rgb * (1 - alpha) + pred_color * alpha).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True, help='配置文件路径')
    parser.add_argument('--checkpoint', required=True, help='权重文件路径')
    parser.add_argument('--image', required=True, help='输入图片路径')
    parser.add_argument('--out-dir', required=True, help='统一输出文件夹')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--alpha', type=float, default=0.55)
    args = parser.parse_args()

    image_path = Path(args.image)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = image_path.stem

    model = init_model(args.config, args.checkpoint, device=args.device)
    result = inference_model(model, str(image_path))

    pred = result.pred_sem_seg.data.squeeze().cpu().numpy().astype(np.uint8)
    image_rgb = np.array(Image.open(image_path).convert('RGB'))

    pred_color = colorize_mask(pred)
    pred_overlay = overlay_image(image_rgb, pred_color, alpha=args.alpha)

    original_save_path = out_dir / f'{stem}_original.png'
    pred_save_path = out_dir / f'{stem}_pred_overlay.png'

    shutil.copy2(image_path, original_save_path)
    Image.fromarray(pred_overlay).save(pred_save_path)

    print('预测完成')
    print('原图保存到:', original_save_path)
    print('预测图保存到:', pred_save_path)


if __name__ == '__main__':
    main()