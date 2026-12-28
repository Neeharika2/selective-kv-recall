import json
from pathlib import Path
import torch

report = dict(torch_version=torch.__version__, cuda_build=torch.version.cuda,
              available=torch.cuda.is_available(), count=torch.cuda.device_count(),
              devices=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print(report, flush=True)
if report["available"]:
    a = torch.arange(4, dtype=torch.float32, device="cuda").reshape(2, 2)
    b = a @ a
    torch.cuda.synchronize()
    report.update(device=str(b.device), result=b.cpu().tolist(), passed=b.is_cuda and b.tolist()==[[2,3],[6,11]])
print(json.dumps(report), flush=True)
Path("cuda_report.json").write_text(json.dumps(report, indent=2))
