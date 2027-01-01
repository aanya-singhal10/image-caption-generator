import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision.models import resnet50, ResNet50_Weights

class Attention(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.start_memory = nn.Linear(2048, 512)
        self.embed = nn.Embedding(vocab, 256)
        self.look_image = nn.Linear(2048, 512)
        self.look_memory = nn.Linear(512, 512)
        self.score = nn.Linear(512, 1)
        self.lstm = nn.LSTMCell(256 + 2048, 512)
        self.drop = nn.Dropout(0.5)
        self.out = nn.Linear(512, vocab)

    def forward(self, regions, words):
        h = torch.tanh(self.start_memory(regions.mean(1)))
        c = torch.zeros_like(h)
        vectors = self.embed(words)
        keys = self.look_image(regions)
        outputs = []
        for t in range(words.shape[1]):
            score = self.score(torch.tanh(keys + self.look_memory(h).unsqueeze(1)))
            weight = torch.softmax(score, dim=1)
            focus = (regions * weight).sum(1)
            h, c = self.lstm(torch.cat([vectors[:, t], focus], dim=1), (h, c))
            outputs.append(self.out(self.drop(h)))
        return torch.stack(outputs, dim=1)

@st.cache_resource          # load the models only once
def load():
    saved = torch.load("captioner.pt", map_location="cpu")
    word2idx = saved["word2idx"]
    decoder = Attention(len(word2idx))
    decoder.load_state_dict(saved["model"])
    decoder.eval()
    weights = ResNet50_Weights.DEFAULT
    cnn = nn.Sequential(*list(resnet50(weights=weights).children())[:-2])
    cnn.eval()
    return cnn, decoder, weights.transforms(), word2idx

cnn, decoder, prepare, word2idx = load()
idx2word = {number: word for word, number in word2idx.items()}

st.title("Image Caption Generator")
file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if file:
    img = Image.open(file).convert("RGB")
    st.image(img)

    with torch.no_grad():
        regions = cnn(prepare(img).unsqueeze(0)).reshape(2048, 49).T.reshape(1, 49, 2048)
        sentence = [word2idx["start"]]
        for i in range(30):
            output = decoder(regions, torch.tensor([sentence]))
            output[0, -1, word2idx["unk"]] = -1e9     # never pick unk
            number = output[0][-1].argmax().item()
            if idx2word[number] == "end":
                break
            sentence.append(number)

    st.subheader(" ".join(idx2word[n] for n in sentence[1:]))
