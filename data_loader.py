import torch

from tokenizer import text, encode, decode

class DataLoader:
    def __init__(self, data, block_size, batch_size, device):
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

        n = int(len(data) * 0.9)
        self.train_data = data[:n]
        self.val_data = data[n:]
    
    def get_batch(self, split):

        if split == "train":
            data = self.train_data

        elif split == "val":
            data = self.val_data

        else:
            raise ValueError("Split must be 'train' or 'val'")

        idx = torch.randint(0,len(data) - self.block_size, (self.batch_size,))
        
        inputs = []
        targets = []

        for i in idx:
            inputs.append(
                data[i:i + self.block_size]
            )

            targets.append(
                data[i + 1:i + self.block_size + 1]
            )

        x = torch.stack(inputs)
        y = torch.stack(targets)

        x = x.to(self.device)
        y = y.to(self.device)

        return x, y

if __name__ == "__main__":
    torch.manual_seed(1337)
    batch_size = 4
    block_size = 8
    device = "cpu"
    data = torch.tensor(encode(text), dtype=torch.long)
    loader = DataLoader(data, block_size, batch_size, device)
    x, y = loader.get_batch("train")

    assert x.shape == (batch_size, block_size)
    assert y.shape == (batch_size, block_size)

    assert torch.equal(x[:, 1:], y[:, :-1])

    print("Input:", decode(x[0].tolist()))
    print("Target:", decode(y[0].tolist()))

    print("Data loader verification passed.")