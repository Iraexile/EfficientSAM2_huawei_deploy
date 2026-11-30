# pnnx model stat
# model inputshape = [1,1,4096,256]f32,[1,1,11088,256]f32,[1,1,11088,256]f32
# FLOPS = 47.271G
# memory OPS = 55.354M

import os
import numpy as np
import tempfile, zipfile
import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    import torchvision
    import torchaudio
except:
    pass

class Model(nn.Module):
    def __init__(self):
        super(Model, self).__init__()

        self.F_linear_0 = nn.Linear(bias=True, in_features=256, out_features=256)

        archive = zipfile.ZipFile('C:\Users\hp\EfficientSAM2\pc\structured_memory\gpu_fine_profile\dynamic_models\dynamic_mtp_f007_l0\model.pnnx.bin', 'r')
        self.F_linear_0.bias = self.load_pnnx_bin_as_parameter(archive, 'F_linear_0.bias', (256), 'float32')
        self.F_linear_0.weight = self.load_pnnx_bin_as_parameter(archive, 'F_linear_0.weight', (256,256), 'float32')
        archive.close()

    def load_pnnx_bin_as_parameter(self, archive, key, shape, dtype, requires_grad=True):
        return nn.Parameter(self.load_pnnx_bin_as_tensor(archive, key, shape, dtype), requires_grad)

    def load_pnnx_bin_as_tensor(self, archive, key, shape, dtype):
        fd, tmppath = tempfile.mkstemp()
        with os.fdopen(fd, 'wb') as tmpf, archive.open(key) as keyfile:
            tmpf.write(keyfile.read())
        m = np.memmap(tmppath, dtype=dtype, mode='r', shape=shape).copy()
        os.remove(tmppath)
        return torch.from_numpy(m)

    def forward(self, v_0, v_1, v_2):
        v_3 = F.scaled_dot_product_attention(query=v_0, key=v_1, value=v_2, dropout_p=0.0, is_causal=False)
        v_4 = v_3.permute(dims=(0,2,1,3))
        v_5 = v_4.reshape(1, 4096, 256)
        v_6 = self.F_linear_0(v_5)
        return v_6

def export_torchscript():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 1, 4096, 256, dtype=torch.float)
    v_1 = torch.rand(1, 1, 11088, 256, dtype=torch.float)
    v_2 = torch.rand(1, 1, 11088, 256, dtype=torch.float)

    mod = torch.jit.trace(net, (v_0, v_1, v_2))
    mod.save("C:\Users\hp\EfficientSAM2\pc\structured_memory\gpu_fine_profile\dynamic_models\dynamic_mtp_f007_l0\model_pnnx.py.pt")

def export_onnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 1, 4096, 256, dtype=torch.float)
    v_1 = torch.rand(1, 1, 11088, 256, dtype=torch.float)
    v_2 = torch.rand(1, 1, 11088, 256, dtype=torch.float)

    torch.onnx.export(net, (v_0, v_1, v_2), "C:\Users\hp\EfficientSAM2\pc\structured_memory\gpu_fine_profile\dynamic_models\dynamic_mtp_f007_l0\model_pnnx.py.onnx", export_params=True, operator_export_type=torch.onnx.OperatorExportTypes.ONNX_ATEN_FALLBACK, opset_version=13, input_names=['in0', 'in1', 'in2'], output_names=['out0'])

def export_pnnx():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 1, 4096, 256, dtype=torch.float)
    v_1 = torch.rand(1, 1, 11088, 256, dtype=torch.float)
    v_2 = torch.rand(1, 1, 11088, 256, dtype=torch.float)

    import pnnx
    pnnx.export(net, "C:\Users\hp\EfficientSAM2\pc\structured_memory\gpu_fine_profile\dynamic_models\dynamic_mtp_f007_l0\model_pnnx.py.pt", (v_0, v_1, v_2))

def export_ncnn():
    export_pnnx()

@torch.no_grad()
def test_inference():
    net = Model()
    net.float()
    net.eval()

    torch.manual_seed(0)
    v_0 = torch.rand(1, 1, 4096, 256, dtype=torch.float)
    v_1 = torch.rand(1, 1, 11088, 256, dtype=torch.float)
    v_2 = torch.rand(1, 1, 11088, 256, dtype=torch.float)

    return net(v_0, v_1, v_2)

if __name__ == "__main__":
    print(test_inference())
