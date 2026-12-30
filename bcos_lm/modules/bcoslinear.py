"""
Contains a Linear layer which uses the B-cos transform.

NOTE: In case you're wondering why the convolution models do not use
`BcosLinear`, it's because maintaining two versions of essentially
the same thing would be very error-prone during development and testing!
"""
from typing import Union
import math
import torch
import torch.linalg as LA
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .common import BcosModelBase, DynamicMultiplication

__all__ = ["Conv1D", "BcosConv1D", "NormedLinear", "BcosLinear", "BcosGELUActivation"]


class NormedLinear(nn.Linear):
    def __init__(self, in_channels, out_channels):
        super().__init__(in_channels, out_channels, bias=False)

    def forward(self, in_tensor: Tensor) -> Tensor:
        w = self.weight / self.weight.norm(p=2, dim=1, keepdim=True)
        return F.linear(in_tensor, w, self.bias)


class BcosLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        # bcos specific
        b: Union[int, float] = 2,
        max_out: int = 1,
        normalize_weights: bool = True,
        **kwargs,
    ):
        assert max_out > 0, f"max_out should be greater than 0, was {max_out}"
        super().__init__()
        self.linear = NormedLinear(in_features, out_features * max_out)

        self.in_features = in_features
        self.out_features = out_features
        self.b = b
        self.max_out = max_out
        self.normalized_weights = normalize_weights
        self.dynamic_multiplication = DynamicMultiplication()

    def forward(self, in_tensor: Tensor) -> Tensor:
        out = self.linear(in_tensor)

        # max out computation
        if self.max_out > 1:
            M = self.max_out
            D = self.out_features
            out = out.unflatten(dim=-1, sizes=(D, M))
            out = out.max(dim=-1, keepdim=False).values

        weight = None if self.normalized_weights else self.linear.weight
        return _bcos_scale(in_tensor, out, self.b, self.dynamic_multiplication, weight)

    def extra_repr(self) -> str:
        # rest in self.projection
        s = "B={b}, normalized_weights={normalized_weights}"

        if self.max_out > 1:
            s += ", max_out={max_out}"

        # final comma as self.linear is shown in next line
        s += ","

        return s.format(**self.__dict__)
    
class BcosGELUActivation(nn.Module):
    """
    Original Implementation of the GELU activation function in Google BERT repo when initially created. For
    information: OpenAI GPT's GELU is slightly different (and gives slightly different results): 0.5 * x * (1 +
    torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * torch.pow(x, 3)))) This is now written in C in nn.functional
    Also see the Gaussian Error Linear Units paper: https://arxiv.org/abs/1606.08415
    """

    def __init__(self):
        super().__init__()     
        self.act = self._gelu_python
        self.dynamic_multiplication = DynamicMultiplication()


    def _gelu_python(self, input: Tensor) -> Tensor:
        dynamic_scaling = 0.5 * (1.0 + torch.erf(input / math.sqrt(2.0)))
        output = self.dynamic_multiplication(weight=dynamic_scaling, input=input)
        return output

    def forward(self, input: Tensor) -> Tensor:
        return self.act(input)

class BcosNewGELUActivation(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT). Also see
    the Gaussian Error Linear Units paper: https://arxiv.org/abs/1606.08415
    """
    def __init__(self):
        super().__init__()
        self.dynamic_multiplication = DynamicMultiplication()

    def forward(self, input: Tensor) -> Tensor:
        dynamic_scaling = 0.5 * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        output = self.dynamic_multiplication(weight=dynamic_scaling, input=input)
        return output
        # return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))

class BcosSILUActivation(nn.Module):
    """
    Implementation of the GELU activation function currently in Google BERT repo (identical to OpenAI GPT). Also see
    the Gaussian Error Linear Units paper: https://arxiv.org/abs/1606.08415
    """
    def __init__(self):
        super().__init__()
        self.dynamic_multiplication = DynamicMultiplication()

    def forward(self, input: Tensor) -> Tensor:
        dynamic_scaling = torch.nn.functional.sigmoid(input)
        output = self.dynamic_multiplication(weight=dynamic_scaling, input=input)
        return output

def _bcos_scale(x, out, b, multiply, unnormalized_weight=None):
    if b == 1:
        return out
    norm = (x ** 2).sum(dim=-1, keepdim=True).add(1e-6).sqrt()
    if unnormalized_weight is not None:
        norm = norm * unnormalized_weight.norm(p=2, dim=1)
    if b == 2:
        scale = out.abs() / norm
    else:
        scale = ((out / norm).abs() + 1e-6).pow(b - 1)
    return multiply(weight=scale, input=out)


class Conv1D(nn.Module):
    def __init__(self, nf, nx, bias=True):
        super().__init__()
        self.nf = nf
        self.weight = nn.Parameter(torch.empty(nx, nf))
        nn.init.normal_(self.weight, std=0.02)
        self.bias = nn.Parameter(torch.zeros(nf)) if bias else None

    def forward(self, x):
        return F.linear(x, self.weight.t(), self.bias)


class BcosConv1D(Conv1D):
    def __init__(self, nf, nx, b=2):
        super().__init__(nf, nx, bias=False)
        self.b = b
        self.dynamic_multiplication = DynamicMultiplication()

    def forward(self, x):
        weight = F.normalize(self.weight, dim=0)
        out = F.linear(x, weight.t())
        return _bcos_scale(x, out, self.b, self.dynamic_multiplication)
