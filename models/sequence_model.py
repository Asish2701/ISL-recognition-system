"""
ISL Sequence Classifier — Bidirectional LSTM with Temporal Attention.

Input: [Batch, 30, 258] keypoint sequences (33 pose × 4 + 21 left-hand × 3 + 21 right-hand × 3).
Output: [Batch, num_classes] logits.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ISLSequenceClassifier(nn.Module):
    """Bidirectional LSTM with temporal attention pooling for ISL sign classification."""

    def __init__(
        self,
        input_size: int = 258,
        hidden_size: int = 256,
        num_classes: int = 50,
        num_layers: int = 2,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_classes = num_classes
        self.num_layers = num_layers

        # --- 1. Input projection with LayerNorm ---
        self.input_proj = nn.Linear(input_size, hidden_size)
        self.input_norm = nn.LayerNorm(hidden_size)

        # --- 2. Bidirectional LSTM ---
        self.lstm = nn.LSTM(
            input_size=hidden_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )

        # --- 3. Temporal Attention Pooling ---
        # Maps each BiLSTM output (2*hidden_size) → scalar attention score
        self.attn_linear = nn.Linear(2 * hidden_size, 1)

        # --- 4. Classification Head ---
        self.head_norm = nn.LayerNorm(2 * hidden_size)
        self.head_dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(2 * hidden_size, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor of shape [B, T, 258]  (T=30 frames, 258 features)

        Returns:
            logits: Tensor of shape [B, num_classes]
        """
        # 1. Input projection  [B, T, 258] → [B, T, hidden_size]
        x = self.input_proj(x)
        x = self.input_norm(x)
        x = F.relu(x)

        # 2. BiLSTM  [B, T, hidden_size] → [B, T, 2*hidden_size]
        lstm_out, _ = self.lstm(x)

        # 3. Temporal Attention Pooling
        # attn_scores: [B, T, 1]
        attn_scores = self.attn_linear(lstm_out)
        attn_weights = F.softmax(attn_scores, dim=1)  # [B, T, 1]

        # Weighted sum → context vector [B, 2*hidden_size]
        context = (attn_weights * lstm_out).sum(dim=1)

        # 4. Classification head
        context = self.head_norm(context)
        context = self.head_dropout(context)
        logits = self.classifier(context)

        return logits


def get_model(num_classes: int = 50, **kwargs) -> ISLSequenceClassifier:
    """Factory helper to instantiate ISLSequenceClassifier with sensible defaults."""
    return ISLSequenceClassifier(num_classes=num_classes, **kwargs)


if __name__ == "__main__":
    # Quick smoke test
    model = get_model(num_classes=50)
    dummy = torch.randn(4, 30, 258)
    out = model(dummy)
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Input shape:  {dummy.shape}")
    print(f"Output shape: {out.shape}")
