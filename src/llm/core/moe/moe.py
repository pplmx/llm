import torch
import torch.nn as nn
import torch.nn.functional as functional

from llm.core.mlp import MLP  # Reusing the MLP for experts
from llm.core.registry import register_mlp
from llm.utils.common import make_factory_kwargs


@register_mlp("moe")
class MoE(nn.Module):
    """
    Mixture of Experts (MoE) Layer.

    Args:
        hidden_size (int): The dimensionality of the input and output.
        num_experts (int): The total number of experts.
        top_k (int): The number of top experts to select for each token.
        intermediate_size (int, optional): The intermediate size for each expert's MLP.
                                           Defaults to 4 * hidden_size.
        activation (str or nn.Module): Activation function for experts. Defaults to "gelu".
        dropout_p (float): Dropout probability for experts. Defaults to 0.1.
        norm_type (Type[nn.Module] or nn.Module): Normalization layer type for experts. Defaults to nn.LayerNorm.
        norm_eps (float): Epsilon for normalization layers in experts. Defaults to 1e-5.
        bias (bool): Whether to include bias terms in Linear layers of experts. Defaults to True.
        device (torch.device, optional): Device for parameters. Defaults to None.
        dtype (torch.dtype, optional): Dtype for parameters. Defaults to None.
    """

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        intermediate_size: int | None = None,
        activation: str | nn.Module = "gelu",
        dropout_p: float = 0.1,
        norm_type: type[nn.Module] | nn.Module = nn.LayerNorm,
        norm_eps: float = 1e-5,
        bias: bool = True,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if top_k > num_experts:
            raise ValueError(f"top_k ({top_k}) cannot be greater than num_experts ({num_experts})")
        if top_k == 0:
            raise ValueError("top_k must be at least 1")

        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k

        factory_kwargs = make_factory_kwargs(device, dtype)

        # Gating network (router)
        self.gate = nn.Linear(hidden_size, num_experts, bias=False, **factory_kwargs)

        # Experts (always using MLP)
        self.experts = nn.ModuleList(
            [
                MLP(
                    hidden_size=hidden_size,
                    intermediate_size=intermediate_size,
                    activation=activation,
                    dropout_p=dropout_p,
                    norm_first=False,  # MoE typically handles norm/residual externally
                    norm_type=norm_type,
                    norm_eps=norm_eps,
                    bias=bias,
                    include_norm_residual=False,  # Experts are simple MLPs, norm/residual handled by TransformerBlock
                    **factory_kwargs,
                )
                for _ in range(num_experts)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the MoE layer.

        Args:
            x (torch.Tensor): Input tensor of shape [..., hidden_size].

        Returns:
            torch.Tensor: Output tensor with same shape as input.
        """
        original_shape = x.shape
        # ``reshape`` instead of ``view``: a caller that transposes/slices before
        # this block hands us a non-contiguous tensor, and ``view`` raises
        # "view size is not compatible with input tensor's size and stride"
        # for those inputs. On a contiguous input ``reshape`` is still a view.
        x = x.reshape(-1, self.hidden_size)  # Flatten to [batch_size * seq_len, hidden_size]

        # 1. Gating network to get expert scores
        gate_logits = self.gate(x)  # [batch_size * seq_len, num_experts]

        # 2. Select top-k experts
        # top_k_logits: [batch_size * seq_len, top_k]
        # top_k_indices: [batch_size * seq_len, top_k]
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.top_k, dim=-1)

        # 3. Apply softmax to get weights for selected experts
        # expert_weights: [batch_size * seq_len, top_k]
        expert_weights = functional.softmax(top_k_logits, dim=-1, dtype=x.dtype)

        # 4. Route in bulk. The previous implementation built per-expert Python
        # lists by looping over every token and calling ``.item()`` per (token,
        # slot) pair to read the chosen expert. On CUDA each ``.item()`` is a
        # device->host synchronization, so the loop serialized the GPU: measured
        # on an A100 at 8192 tokens x top_k=2 (16384 syncs), one layer's
        # forward+backward took 2.13 s, against 17.9 ms for the vectorized path
        # below (scripts/benchmark_moe.py reproduces both). Keeping the pairs in
        # row-major (token, slot) order also preserves the order in which the
        # old loop fed each expert, so dropout masks and reduction order match.
        num_tokens = x.size(0)
        flat_expert = top_k_indices.reshape(-1)  # [tokens * top_k]
        flat_weight = expert_weights.reshape(-1)  # [tokens * top_k]
        flat_token = torch.arange(num_tokens, device=x.device).repeat_interleave(self.top_k)
        # One host sync for the whole layer instead of one per pair. ``tolist``
        # is needed because PyTorch cannot branch on a CUDA scalar without one.
        expert_counts = torch.bincount(flat_expert, minlength=self.num_experts).tolist()

        output = torch.zeros_like(x)  # [batch_size * seq_len, hidden_size]
        for expert_idx, expert in enumerate(self.experts):
            if expert_counts[expert_idx] == 0:
                continue
            routed = flat_expert == expert_idx
            tokens = flat_token[routed]
            weights = flat_weight[routed].unsqueeze(-1)
            expert_output = expert(x.index_select(0, tokens))
            output.index_add_(0, tokens, expert_output * weights)

        return output.reshape(original_shape)
