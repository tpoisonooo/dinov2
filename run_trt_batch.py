from torchvision import transforms as pth_transforms
from PIL import Image
import matplotlib.pyplot as plt

import tensorrt as trt
import torch
from collections import OrderedDict, namedtuple
import json
import numpy as np
import sys
import time

Binding = namedtuple("Binding", ("name", "dtype", "shape", "data", "ptr"))
class TensorRTInference:
    def __init__(self, model_path, device=torch.device("cuda:0")):
        self.model_path = model_path
        self.device = device
        self.logger = trt.Logger(trt.Logger.INFO)
        self.load_model()

    def load_model(self):
        # Read file
        with open(self.model_path, "rb") as f, trt.Runtime(self.logger) as runtime:
            meta_len = int.from_bytes(f.read(4), byteorder="little")  # read metadata length
            metadata = json.loads(f.read(meta_len).decode("utf-8"))  # read metadata
            print(metadata)
            self.model = runtime.deserialize_cuda_engine(f.read())  # read engine

        self.context = self.model.create_execution_context()
        self.bindings = OrderedDict()
        self.output_names = []
        self.fp16 = False  # default updated below
        self.dynamic = True

        num_bindings = self.model.num_io_tensors  # TRT 8.0+
        for i in range(num_bindings):
            name = self.model.get_tensor_name(i)
            dtype = trt.nptype(self.model.get_tensor_dtype(name))
            if self.model.get_tensor_mode(name) == trt.TensorIOMode.INPUT:  # input
                if -1 in tuple(self.model.get_tensor_shape(name)):  # dynamic
                    dynamic = True
                    self.context.set_input_shape(name, tuple(self.model.get_tensor_profile_shape(name, i)[2]))
                if dtype == np.float16:
                    fp16 = True
            else:  # output
                self.output_names.append(name)
            shape = tuple(self.context.get_tensor_shape(name))
            im = torch.from_numpy(np.empty(shape, dtype=dtype)).to(device)
            self.bindings[name] = Binding(name, dtype, shape, im, int(im.data_ptr()))

        self.binding_addrs = OrderedDict((n, d.ptr) for n, d in self.bindings.items())

    def forward(self, im):
        input_name = "onnx::Cast_0"
        if self.dynamic and im.shape != self.bindings[input_name].shape:
            self.context.set_input_shape(input_name, im.shape)  # reshape if dynamic
            self.bindings[input_name] = self.bindings[input_name]._replace(shape=im.shape)
            for name in self.output_names:
                self.bindings[name].data.resize_(tuple(self.context.get_tensor_shape(name)))
        s = self.bindings[input_name].shape
        assert im.shape == s, f"input size {im.shape} {'>' if self.dynamic else 'not equal to'} max model size {s}"
        self.binding_addrs[input_name] = int(im.data_ptr())
        self.context.execute_v2(list(self.binding_addrs.values()))
        y = [self.bindings[x].data for x in sorted(self.output_names)]
        return y

# 定义预处理 pipeline
# 0. 转 RGB，再套这个预处理 pipeline (这个 pipeline 输入已经是 [0, 1] 范围之间)
preprocess = pth_transforms.Compose([
    # 1. 短边 resize 到 256
    pth_transforms.Resize(256, interpolation=pth_transforms.InterpolationMode.BICUBIC),
    # 2. 从中间扣一个 224x224
    pth_transforms.CenterCrop(224),
    # 3. 转 Tensor
    pth_transforms.ToTensor(),
    # 4. 减均值，除标准差
    pth_transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])

def img_preprocess(image_path, save_path='debug.png', save=False):
    """测试预处理流程并保存结果"""
    # 1. 读取图片
    image = Image.open(image_path).convert('RGB')
    
    # 2. 预处理
    processed_tensor = preprocess(image)  # 输出为 [C, H, W] 的 Tensor

    # 3. optional 保存结果
    if save:
        image_vis = processed_tensor.clone()
        _min, _max = image_vis.min(), image_vis.max()
        scale = 1 / (_max - _min)
        image_vis = (image_vis - _min) * scale
        
        plt.imsave(save_path, image_vis.permute(1, 2, 0).numpy())
        print(f"预处理后的图片已保存至: {save_path}")
    # chw -> nchw, torch.tensor -> np.array
    return processed_tensor.unsqueeze(0)

# 测试示例
if __name__ == "__main__":
    # Load the model with trt Runtime

    if sys.argv[1] == 'small':
        model_path = "dinov2-small.engine"
    else:
        model_path = "dinov2-base.engine"

    device = torch.device("cuda:0")
    session = TensorRTInference(model_path, device)
    
    input_image = "input.jpg"  # 替换为你的图片路径
    inp = img_preprocess(input_image).to(device)
    batch = 8 
    inp = inp.repeat(batch,1,1,1)

    preds = session.forward(inp)
    loop = 16
    begin = time.time()
    for _ in range(loop):
        preds = session.forward(inp)
    end = time.time()
    print(f"forward time: {1000*(end - begin)/loop:.4f} ms")
    import pdb
    pdb.set_trace()
    print(preds[0][0, 0:16])
 
