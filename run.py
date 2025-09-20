from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import requests
import time
import torch
from torchvision import transforms as pth_transforms
from PIL import Image
import matplotlib.pyplot as plt

# 定义预处理流程（与你的代码一致）
preprocess = pth_transforms.Compose([
    pth_transforms.Resize(256, interpolation=pth_transforms.InterpolationMode.BICUBIC),
    pth_transforms.CenterCrop(224),
    pth_transforms.ToTensor(),
    pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


url = 'http://images.cocodataset.org/val2017/000000039769.jpg'
image = Image.open(requests.get(url, stream=True).raw)

processed_tensor = preprocess(image.copy().convert('RGB'))

path = '/workspace/DocLayout-YOLO/dinov2-base'
processor = AutoImageProcessor.from_pretrained(path)
model = AutoModel.from_pretrained(path)

inputs = processor(images=image, return_tensors="pt")

import pdb
pdb.set_trace()
outputs = model(**inputs)

loop = 16
begin = time.time()
for _ in range(loop):
    outputs = model(**inputs)
end = time.time()
print(f"forward time: {1000*(end - begin)/loop:.4f} ms")

import pdb
pdb.set_trace()
output = outputs.pooler_output

print(output[0, 0:16])
