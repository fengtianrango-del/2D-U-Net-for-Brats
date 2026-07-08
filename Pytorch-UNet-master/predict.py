import argparse
import logging
import os

import numpy as np
import torch
import torch.nn.functional as F

from unet import UNet
from utils.utils import plot_img_and_mask, connected_component_cleanup


def predict_npy(model, image_path, device):
    """对单个 .npy 切片进行推理"""
    import os
    model.eval()

    image = np.load(image_path).astype(np.float32)
    x = torch.from_numpy(image).unsqueeze(0).to(device=device, dtype=torch.float32)

    with torch.no_grad():
        output = model(x)                            # (1, n_classes, H, W)
        mask = output.argmax(dim=1).squeeze(0)       # (H, W)
        mask = mask.cpu().numpy().astype(np.uint8)

    return mask


def get_args():
    parser = argparse.ArgumentParser(description='Predict masks for BraTS .npy slices')
    parser.add_argument('--model', '-m', default='MODEL.pth', metavar='FILE',
                        help='Specify the model checkpoint file')
    parser.add_argument('--input', '-i', metavar='INPUT', nargs='+',
                        help='.npy slice files to predict', required=True)
    parser.add_argument('--output', '-o', metavar='OUTPUT', nargs='+',
                        help='Output .npy filenames (one per input)')
    parser.add_argument('--viz', '-v', action='store_true',
                        help='Visualize the predictions')
    parser.add_argument('--no-save', '-n', action='store_true',
                        help='Do not save the output masks')
    parser.add_argument('--bilinear', action='store_true', default=False,
                        help='Use bilinear upsampling')
    parser.add_argument('--classes', '-c', type=int, default=4,
                        help='Number of classes')
    parser.add_argument('--attention', action='store_true', default=False,
                        help='Enable attention gates (Attention U-Net)')
    parser.add_argument('--se', action='store_true', default=False,
                        help='Enable Squeeze-and-Excitation channel attention in DoubleConv blocks')
    parser.add_argument('--gabor', action='store_true', default=False,
                        help='Enable Gabor dual-fusion input layer (must match training)')
    parser.add_argument('--cc', action='store_true', default=False,
                        help='Post-process with connected component cleanup (remove small noisy fragments)')
    parser.add_argument('--cc-min-areas', type=int, nargs='+', default=[0, 50, 50, 30],
                        help='Min connected component area per class (4 values for classes 0..3, default: 0 50 50 30)')

    return parser.parse_args()


def get_output_filenames(args):
    def _generate_name(fn):
        return f'{os.path.splitext(fn)[0]}_pred.npy'

    return args.output or list(map(_generate_name, args.input))


if __name__ == '__main__':
    args = get_args()
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

    in_files = args.input
    out_files = get_output_filenames(args)

    # 2D: n_channels=4 (4 模态)
    n_channels = 4
    net = UNet(n_channels=n_channels, n_classes=args.classes, bilinear=args.bilinear, use_attention=args.attention, use_se=args.se, use_gabor=args.gabor)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Loading model {args.model}')
    logging.info(f'Using device {device}')
    logging.info(f'Mode: 2D, n_channels={n_channels}')

    net.to(device=device)
    state_dict = torch.load(args.model, map_location=device)
    net.load_state_dict(state_dict)
    logging.info('Model loaded!')

    for i, filename in enumerate(in_files):
        logging.info(f'Predicting {filename} ...')
        mask = predict_npy(model=net, image_path=filename, device=device)

        if args.cc:
            clean_args = {}
            if len(args.cc_min_areas) == args.classes:
                clean_args['min_areas'] = tuple(args.cc_min_areas)
                clean_args['n_classes'] = args.classes
            mask_before = mask.copy()
            mask = connected_component_cleanup(mask, **clean_args)
            removed = int((mask_before != mask).sum())
            logging.info(f'CC cleanup: removed {removed} pixels across {removed} locations')

        if not args.no_save:
            out_filename = out_files[i]
            np.save(out_filename, mask)
            logging.info(f'Mask saved to {out_filename}')

        if args.viz:
            logging.info(f'Visualizing results, close window to continue...')
            plot_img_and_mask(np.load(filename), mask)
