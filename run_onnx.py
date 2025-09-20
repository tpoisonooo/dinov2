from torchvision import transforms as pth_transforms
from PIL import Image
import matplotlib.pyplot as plt
import sys
import onnx
import onnxruntime as ort
import numpy as np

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
    return processed_tensor.unsqueeze(0).cpu().numpy()

def get_feature_norm(session, image_path):
    # input_image = "input.jpg"  # 替换为你的图片路径
    inp = img_preprocess(image_path)
    arr = session.run(None, {"onnx::Cast_0": inp})[0]
    # 计算每一行的 L2 范数
    norms = np.linalg.norm(arr, axis=1, keepdims=True)

    # 归一化每一行
    normalized_arr = arr / norms
    return normalized_arr

# 测试示例
if __name__ == "__main__":
    if sys.argv[1] == 'small':
        model = onnx.load('dinov2-small.onnx')
    else:
        model = onnx.load('dinov2-base.onnx')
    session = ort.InferenceSession(model.SerializeToString(), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'] )
    feat1 = get_feature_norm(session=session, image_path='sig.png')
    feat2 = get_feature_norm(session=session, image_path='sig2.png')
    feat3 = get_feature_norm(session=session, image_path='sig3.png')

    print(np.dot(feat1[0], feat2[0]))

    print(np.dot(feat3[0], feat2[0]))

