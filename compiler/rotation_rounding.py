"""Compare rotary rounding against the native complex multiply on A100."""
import json
import torch


def compare(dtype):
    torch.manual_seed(1243)
    x = torch.randn(1,4096,12,128, device="cuda", dtype=dtype).float().unflatten(-1, (64,2))
    angles = torch.randn(1,4096,1,64,device="cuda")
    c,s = angles.cos(), angles.sin()
    r,i = x.unbind(-1)
    ref = torch.view_as_real(torch.view_as_complex(x)*torch.complex(c,s))
    real = (r*c-i*s, torch.addcmul(r*c,i,s,value=-1), torch.addcmul(-(i*s),r,c))
    imag = (r*s+i*c, torch.addcmul(r*s,i,c), torch.addcmul(i*c,r,s))
    for k, modes in enumerate((real, imag)):
        y = ref[..., k]
        print(json.dumps(dict(dtype=str(dtype), axis=k, pairs=y.numel(),
                              fp32=[int((z != y).sum()) for z in modes],
                              rounded=[int((z.to(dtype)!=y.to(dtype)).sum()) for z in modes])), flush=True)


if __name__ == "__main__":
    for kind in (torch.bfloat16,torch.float16):
        compare(kind)
