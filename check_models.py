import torch
import sys

def check_model(path):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)

    print(type(ckpt))

    if isinstance(ckpt, dict):
        print(ckpt.keys())

        for k, v in ckpt.items():
            if isinstance(v, dict):
                print(f"\n{k}:")
                total = 0
                for name, x in v.items():
                    if torch.is_tensor(x):
                        size = x.numel() * x.element_size()
                        total += size
                        print(f"  {name}: {tuple(x.shape)} {x.dtype} {size/1024**2:.2f} MB")
                print(f"  TOTAL: {total/1024**2:.2f} MB")
    
    model = torch.load(path, map_location="cpu", weights_only=True)
    model = model['student']
    parm_count = sum(p.numel() for p in model.parameters())
    print(f'parm_count: {parm_count}')

path = sys.argv[1]
check_model(path)