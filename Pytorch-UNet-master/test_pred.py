import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch
import numpy as np
from unet import UNet

BASE = Path(__file__).resolve().parent

device = torch.device('cuda')
model = UNet(n_channels=4, n_classes=4, bilinear=True)
model.to(device)
ckpt_path = BASE / 'checkpoints' / 'checkpoint_epoch1.pth'
ckpt = torch.load(str(ckpt_path), map_location=device)
model.load_state_dict(ckpt)
model.eval()

img = np.load(str(BASE.parent / 'Task01_BrainTumour' / 'imagesTr_zscore_clahe' / 'slices' / 'BRATS_001' / 'BRATS_001_slice_060.npy'))
img = img.astype(np.float32)
x = torch.from_numpy(img).float().unsqueeze(0).to(device)

with torch.no_grad():
    out = model(x)
    pred = out.argmax(dim=1)
    cls = [(c, (pred==c).sum().item()) for c in range(4)]

gt = np.load(str(BASE.parent / 'Task01_BrainTumour' / 'labelsTr_zscore_clahe' / 'slices' / 'BRATS_001' / 'BRATS_001_slice_060.npy'))
gt_cls = [(c, int(np.sum(gt==c))) for c in range(4)]

print(f'Pred: {cls}')
print(f'GT  : {gt_cls}')