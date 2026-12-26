import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import text, encode, decode, vocab_size
from data_loader import DataLoader


class BigramLanguageModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()

        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):

        logits = self.token_embedding_table(idx)

        loss = None

        if targets is not None:

            B, T, C = logits.shape

            flat_logits = logits.reshape(B * T, C)
            flat_targets = targets.reshape(B * T)

            loss = F.cross_entropy(flat_logits, flat_targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):

        for _ in range(max_new_tokens):

            logits, _ = self(idx[:, -1:])

            logits = logits[:, -1, :]

            probs = F.softmax(logits, dim=-1)

            idx_next = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, idx_next), dim=1)

        return idx


@torch.no_grad()
def estimate_loss(model, loader, eval_iters):

    results = {}

    model.eval()

    for split in ["train", "val"]:

        losses = []

        for _ in range(eval_iters):

            x, y = loader.get_batch(split)

            _, loss = model(x, y)

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


if __name__ == "__main__":

    torch.manual_seed(1337)

    batch_size = 4
    block_size = 8
    learning_rate = 0.01
    max_iters = 5000
    eval_interval = 500
    eval_iters = 100
    device = "cpu"

    data = torch.tensor(encode(text), dtype=torch.long)

    loader = DataLoader(data=data, block_size=block_size, batch_size=batch_size, device=device)

    model = BigramLanguageModel(vocab_size)
    model = model.to(device)

    total_parameters = sum(p.numel() for p in model.parameters())

    print("Parameters:", total_parameters)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)

    context = torch.tensor([encode("\n")], dtype=torch.long, device=device)

    print("\nBefore training:")

    generated = model.generate(context, max_new_tokens=200)

    print(decode(generated[0].tolist()))

    losses = estimate_loss(model, loader, eval_iters)

    print(f"Step 0 | " f"Train: {losses['train']:.4f} | " f"Validation: {losses['val']:.4f}")

    for step in range(1, max_iters + 1):

        x, y = loader.get_batch("train")

        logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)

        loss.backward()

        optimizer.step()

        if step % eval_interval == 0:

            losses = estimate_loss(model, loader,eval_iters)

            print(f"Step {step} | " f"Train: {losses['train']:.4f} | " f"Validation: {losses['val']:.4f}")

    model.eval()

    print("\nAfter training:")

    generated = model.generate(context, max_new_tokens=500)

    print(decode(generated[0].tolist()))