
import torch
import torch.nn as nn
from multiprocessing import freeze_support


class VisionTransformer(nn.Module):

    def __init__(
        self,
        image_size=224,
        patch_size=16,
        embed_dim=768,
        num_heads=12,
        num_layers=12,
        num_classes=1000
    ):
        super().__init__()

        num_patches = (image_size // patch_size) ** 2

        # Patch extraction and linear projection
        self.patch_embedding = nn.Conv2d(
            in_channels=3,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        # Learnable classification token
        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        # Learnable positional embeddings
        self.pos_embedding = nn.Parameter(
            torch.zeros(
                1, num_patches + 1, embed_dim
            )
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=4 * embed_dim,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.head = nn.Linear(
            embed_dim, num_classes
        )

    def forward(self, x):

        # (B, 3, 224, 224)
        x = self.patch_embedding(x)

        # (B, 768, 14, 14)
        x = x.flatten(2).transpose(1, 2)

        # (B, 196, 768)
        cls = self.cls_token.expand(
            x.shape[0], -1, -1
        )

        x = torch.cat([cls, x], dim=1)

        # (B, 197, 768)
        x = x + self.pos_embedding

        x = self.encoder(x)

        # Extract global image representation
        x = self.norm(x[:, 0])

        # (B, 768)
        logits = self.head(x)

        return logits


if __name__ == '__main__':
    freeze_support()
    # --------------------------------------------------
    # 1. Select Device
    # --------------------------------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using Device:", device)

    model = VisionTransformer()

    print(model.pos_embedding.shape)
    # torch.Size([1, 197, 768])

    print(model.pos_embedding.requires_grad)
    # True

    print(model.pos_embedding.numel())
    # 151296

    # CLS positional embedding
    print(model.pos_embedding[0, 0, :])

    # First image patch positional embedding
    print(model.pos_embedding[0, 1, :])
    # torch.Size([2, 1000])

    # Lets generate 2 random images
    images = torch.randn(2, 3, 224, 224)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.001
    )

    criterion = nn.CrossEntropyLoss()

    images = torch.randn(2, 3, 224, 224)
    labels = torch.tensor([10, 25])

    model.train()

    # Clear previous gradients
    optimizer.zero_grad()

    # Forward pass
    logits = model(images)
    print(logits.shape)

    # Calculate loss
    loss = criterion(logits, labels)

    # Calculate gradients
    loss.backward()

    # Update trainable parameters
    optimizer.step()


    torch.set_printoptions(
        precision=12,
        sci_mode=False
    )

    # Inspect the updated positional embeddings
    print("CLS position:")
    print(model.pos_embedding[0, 0, :])

    print("First patch position:")
    print(model.pos_embedding[0, 20, :])