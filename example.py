#!/usr/bin/env python3
"""
Example usage of GPU Performance Diagnosis Tool
with an intentionally unoptimized PyTorch model.
"""

import torch
import torch.nn as nn

from main import profile_model


# ----------------------------
# Bad / Unoptimized Model
# ----------------------------

class BadMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        outputs = []

        # ❌ Python loop over batch
        for i in range(x.shape[0]):
            xi = x[i]

            # ❌ Tiny ops, no fusion
            h = self.fc1(xi)
            h = torch.relu(h)

            # ❌ Redundant ops
            h = self.fc2(h)
            h = torch.relu(h)
            h = h + 0.0

            # ❌ Tensor-dependent control flow
            if h.mean().item() > 0:
                h = h * 1.0
            else:
                h = h - 0.0

            out = self.fc3(h)
            outputs.append(out)

        return torch.stack(outputs, dim=0)


# ----------------------------
# Main
# ----------------------------

def main():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for profiling")

    device = "cuda"

    # Create model
    model = BadMLP(
        input_dim=128,
        hidden_dim=256,
        output_dim=10
    ).to(device)

    model.eval()

    batch_size = 32

    # Input generator required by profile_model
    def input_gen():
        return torch.randn(batch_size, 128, device=device)

    # Profile model
    results = profile_model(
        model=model,
        input_generator=input_gen,
        steps=50,
        device=device,
        warmup_steps=5
    )

    # Access diagnosis results
    diagnosis = results["diagnosis"]
    bottlenecks = diagnosis.get("bottlenecks", [])
    primary = diagnosis.get("primary_bottleneck", None)

    print("\nDetected bottlenecks:")
    for b in bottlenecks:
        print(f" - {b}")

    print(f"\nPrimary bottleneck: {primary}")


if __name__ == "__main__":
    main()
