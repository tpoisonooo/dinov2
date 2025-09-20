import torch
from transformers import Dinov2Model

image_width = 224
image_height = 224
model_size = 'base' # small, base, large, giant
model_path = f'/workspace/DocLayout-YOLO/dinov2-{model_size}'

class Wrapper(torch.nn.Module):
    def __init__(self, dinov2_model):
        super().__init__()
        self.dinov2_model = dinov2_model
    def forward(self, tensor):
        return self.dinov2_model(tensor).last_hidden_state.mean(dim=1)

batch = 8
dummy_input = torch.rand([batch, 3, image_height, image_width]).to('cpu')

dinov2_model = Dinov2Model.from_pretrained(model_path)
model = Wrapper(dinov2_model).to('cpu')

torch.onnx.export(model, dummy_input, f'dinov2-{model_size}.onnx')
