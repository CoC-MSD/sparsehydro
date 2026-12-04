"""Tensor evaluation for the existing additive model compositor."""

import torch

from .ensemble import EnsembleModel
from .torch_model import ITorchModel


class TorchEnsembleModel(EnsembleModel, ITorchModel):
    """Reuse ensemble metadata and constraints with batched Torch children.

    Children must expose forward(x, names), tensor(), and tensor_constraints().
    Output extractors must select the same scalar signal returned by forward.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self._mode != "sum":
            raise ValueError("TorchEnsembleModel supports additive ensembles")
        self._children = torch.nn.ModuleList(self._children)
        self.device, self.dtype = self._children[0].device, self._children[0].dtype
        if any((c.device, c.dtype) != (self.device, self.dtype) for c in self._children):
            raise ValueError("All children must share device and dtype")

    def tensor(self, values):
        return self._children[0].tensor(values)

    def prepare(self, data, **kwargs):
        super().prepare(data, **kwargs)
        self._prepared_df = self._children[0]._prepared_df

    def _tensor_parts(self, x, names):
        if not names or len(set(names)) != len(names) or set(names) - self._scalar_parameters.keys():
            raise ValueError("names must contain distinct registered parameter names")
        x = x.reshape(-1, len(names))
        p = {n: self.tensor(v.value).expand(len(x)) for n, v in self._scalar_parameters.items()}
        p.update(zip(names, x.unbind(-1)))
        values = torch.stack(list(p.values()), 1)
        bounds = self.tensor([(v.lower_bound, v.upper_bound) for v in self._scalar_parameters.values()])
        torch._assert_async((torch.isfinite(values) & (values >= bounds[:, 0]) &
                             (values <= bounds[:, 1])).all(), "Ensemble parameters outside bounds")
        self._sync_to_children()
        children = []
        for child, mapping in zip(self._children, self._param_maps):
            active = [n for n, parent in mapping.items() if parent in names]
            active = active or [next(iter(mapping))]
            children.append((child, torch.stack([p[mapping[n]] for n in active], 1), active))
        weights = torch.stack([p[f"w_{i}"] for i in range(1, len(children) + 1)], 1)
        return children, weights

    def forward(self, x, names):
        children, weights = self._tensor_parts(x, names)
        return sum(weights[:, i, None] * child.forward(values, child_names)
                   for i, (child, values, child_names) in enumerate(children))

    def tensor_constraints(self, x, names):
        children, weights = self._tensor_parts(x, names)
        constraints = [child.tensor_constraints(values, child_names)
                       for child, values, child_names in children]
        if self._normalize_weights:
            constraints.append(weights.sum(1, keepdim=True) - 1)
        return torch.cat(constraints, 1)

    def inequality_constraints(self):
        self._sync_to_children()
        return super().inequality_constraints()

    def validate(self):
        return all(g <= 0 for g in self.inequality_constraints()) and super().validate()

    def finalize(self):
        super().finalize()
        self._prepared_df = None
