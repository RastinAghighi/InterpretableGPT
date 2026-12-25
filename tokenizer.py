with open("data/input.txt", "r", encoding="utf-8") as file:
    text = file.read()

chars = sorted(set(text))


vocab_size = len(chars)

stoi = { ch:i for i, ch in enumerate(chars) }
itos = { i:ch for i, ch in enumerate(chars) }


def encode(s):
    return [stoi[c] for c in s]

def decode(l):
    return "".join([itos[i] for i in l])

sentence = "hello world"
encoded = encode(sentence)
decoded = decode(encoded)

print(len(stoi))
print(len(itos))
print(sentence)
print(encoded)
print(decoded)
print(True) if sentence == decoded else False