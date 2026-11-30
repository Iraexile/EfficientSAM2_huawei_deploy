import numpy as np
import ncnn
import torch

def test_inference():
    torch.manual_seed(0)
    in0 = torch.rand(1, 1, 4096, 256, dtype=torch.float)
    in1 = torch.rand(1, 1, 9260, 256, dtype=torch.float)
    in2 = torch.rand(1, 1, 9260, 256, dtype=torch.float)
    out = []

    with ncnn.Net() as net:
        net.load_param("C:\Users\hp\EfficientSAM2\pc\structured_memory\gpu_fine_profile\dynamic_models\dynamic_topk_f012_l3\model.param")
        net.load_model("C:\Users\hp\EfficientSAM2\pc\structured_memory\gpu_fine_profile\dynamic_models\dynamic_topk_f012_l3\model.bin")

        with net.create_extractor() as ex:
            ex.input("in0", ncnn.Mat(in0.numpy(), batch_index=0).clone())
            ex.input("in1", ncnn.Mat(in1.numpy(), batch_index=0).clone())
            ex.input("in2", ncnn.Mat(in2.numpy(), batch_index=0).clone())

            _, out0 = ex.extract("out0")
            out.append(torch.from_numpy(out0.numpy(batch_index=0)))

    if len(out) == 1:
        return out[0]
    else:
        return tuple(out)

if __name__ == "__main__":
    print(test_inference())
