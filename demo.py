#!/usr/bin/env python3
import numpy as np
from transformer import GPTModel, count_parameters


def main():
    print("\nForward Pass & Predictions")

    model = GPTModel(
        vocab_size=50,
        d_model=128,
        num_layers=2,
        num_heads=4,
        d_ff=512,
        max_seq_len=32
    )

    tokens = np.array([[5, 10, 15, 20, 25]])
    print(f"- Input tokens: {tokens}")
    print(f"- Input shape:  {tokens.shape}\n")

    outputs = model.forward(tokens)

    print(f"Logits shape:       {outputs['logits'].shape}")
    print(f"Next token probs:   {outputs['next_token_probs'].shape}")

    top_5 = np.argsort(outputs['next_token_probs'][0])[-5:][::-1]
    print("\nTop 5 next token predictions:")
    for i, tok in enumerate(top_5, 1):
        prob = outputs['next_token_probs'][0, tok]
        print(f"  {i}. Token {tok:2d}: {prob:.4f}")

    print(f"\nTotal parameters: {count_parameters(model):,}")

    print("\nWeight-Tying Comparison")

    np.random.seed(42)

    model_no_tying = GPTModel(
        vocab_size=1000,
        d_model=256,
        num_layers=2,
        num_heads=8,
        d_ff=1024,
        weight_tying=False
    )
    params_no_tying = count_parameters(model_no_tying)

    model_with_tying = GPTModel(
        vocab_size=1000,
        d_model=256,
        num_layers=2,
        num_heads=8,
        d_ff=1024,
        weight_tying=True
    )
    params_with_tying = count_parameters(model_with_tying)

    param_reduction = params_no_tying - params_with_tying
    reduction_pct = (param_reduction / params_no_tying) * 100

    print(f"- Without weight tying: {params_no_tying:,} parameters")
    print(f"- With weight tying:    {params_with_tying:,} parameters")
    print(f"- Reduction:            {param_reduction:,} params ({reduction_pct:.1f}%)")

    print("\nFunctionality Test:")
    test_tokens = np.array([[1, 2, 3, 4, 5]])

    output_no_tying = model_no_tying.forward(test_tokens)
    output_with_tying = model_with_tying.forward(test_tokens)

    shape_match = output_no_tying['logits'].shape == output_with_tying['logits'].shape

    print(f" - Output shape (no tying):   {output_no_tying['logits'].shape}")
    print(f" - Output shape (with tying): {output_with_tying['logits'].shape}")
    print(f" - Shapes match: {shape_match}")

if __name__ == "__main__":
    main()
