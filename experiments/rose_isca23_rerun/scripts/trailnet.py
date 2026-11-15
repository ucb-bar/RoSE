"""PyTorch rebuild of the RoSE ISCA'23 trail ResNets (BN folded, as in the shipped ONNX).

Architecture from RoSE isca-ae env/train/resnet.py + train_resnet.py:
  resnet6  = BasicBlock [1,1,1,1], num_layers=2 (layer1, layer2)
  resnet11 = BasicBlock [1,1,1,1], num_layers=3
  resnet14 = BasicBlock [1,1,1,1], num_layers=4
  resnet18 = BasicBlock [2,2,2,2]; resnet34 = BasicBlock [3,4,6,3]
Input 1x3x56x56; two 3-class heads (angular, lateral). The shipped ONNX has BN folded into conv
bias; weights are loaded from the ONNX initializers in graph order (Conv nodes, then Gemm nodes).
`heads="logits"` returns the two pre-softmax logit vectors (softmax is cheap host-side work);
`heads="softmax"` reproduces the ONNX output exactly (concat of the two softmaxes).
"""
import numpy as np, torch, torch.nn as nn
import onnx
from onnx import numpy_helper

CFG = {6: ([1, 1, 1, 1], 2), 11: ([1, 1, 1, 1], 3), 14: ([1, 1, 1, 1], 4),
       18: ([2, 2, 2, 2], 4), 34: ([3, 4, 6, 3], 4)}


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=True)
        self.relu1 = nn.ReLU()
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=True)
        self.down = nn.Conv2d(cin, cout, 1, stride, 0, bias=True) if (stride != 1 or cin != cout) else None
        self.relu2 = nn.ReLU()

    def forward(self, x):
        idt = self.down(x) if self.down is not None else x
        return self.relu2(self.conv2(self.relu1(self.conv1(x))) + idt)


class TrailNet(nn.Module):
    def __init__(self, depth, heads="logits"):
        super().__init__()
        layers, nl = CFG[depth]
        self.heads = heads
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=True)
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        blocks, cin = [], 64
        for i, (w, n) in enumerate(zip([64, 128, 256, 512][:nl], layers[:nl])):
            for j in range(n):
                blocks.append(Block(cin, w, 2 if (i > 0 and j == 0) else 1)); cin = w
        self.blocks = nn.Sequential(*blocks)
        # global average pool as a fixed AvgPool2d (ModelBlaster int8 has no AdaptiveAvgPool2d);
        # 56x56 input -> final map 7 (2 stages), 4 (3 stages), 2 (4 stages)
        self.avgpool = nn.AvgPool2d({2: 7, 3: 4, 4: 2}[nl])
        self.fc_left = nn.Linear(cin, 3)
        self.fc_right = nn.Linear(cin, 3)

    def forward(self, x):
        x = self.maxpool(self.relu(self.conv1(x)))
        x = torch.flatten(self.avgpool(self.blocks(x)), 1)
        l, r = self.fc_left(x), self.fc_right(x)
        if self.heads == "softmax":
            return torch.cat((torch.softmax(l, 1), torch.softmax(r, 1)), 1)
        return l, r


def convs_in_order(m):
    out = [m.conv1]
    for b in m.blocks:
        out += [b.conv1, b.conv2] + ([b.down] if b.down is not None else [])
    return out


def load_onnx(depth, path, heads="logits"):
    m = TrailNet(depth, heads).eval()
    g = onnx.load(path).graph
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}
    conv_nodes = [n for n in g.node if n.op_type == "Conv"]
    gemm_nodes = [n for n in g.node if n.op_type == "Gemm"]
    # ONNX graph order inside a block is conv1, conv2, then downsample, or downsample first;
    # match by shape within each block instead of trusting order.
    mods = convs_in_order(m)
    assert len(conv_nodes) == len(mods), (len(conv_nodes), len(mods))
    pool = [(init[n.input[1]], init[n.input[2]]) for n in conv_nodes]
    for mod in mods:
        k = next(i for i, (w, _) in enumerate(pool) if w.shape == tuple(mod.weight.shape))
        w, b = pool.pop(k)
        mod.weight.data = torch.from_numpy(w.copy()); mod.bias.data = torch.from_numpy(b.copy())
    for fc, n in zip([m.fc_left, m.fc_right], gemm_nodes):
        w = init[n.input[1]]
        attrs = {a.name: a.i for a in n.attribute}
        if not attrs.get("transB", 0): w = w.T
        fc.weight.data = torch.from_numpy(np.ascontiguousarray(w)); fc.bias.data = torch.from_numpy(init[n.input[2]].copy())
    return m
