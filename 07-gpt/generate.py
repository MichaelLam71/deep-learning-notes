import torch
from model import *

Model = GPT().to(device)
Model.load_state_dict(torch.load('gpt.pt', map_location=device))
Model.eval()

with torch.no_grad():
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    print(decode(Model.generate(idx, 500)[0].tolist()))