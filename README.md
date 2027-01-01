# Image Caption Generator with Visual Attention
 
Generates a one-sentence description of a photo using a pretrained CNN and an LSTM decoder.
 
**Live demo:** (https://image-caption-generator-self-project-aanya-singhal.streamlit.app/)
 
![App screenshot](images/demo.png)
 
## How it works
 
1. A pretrained **ResNet50** (frozen) turns each image into a 7×7 grid of features, giving 49 regions.
2. **Bahdanau attention** scores the 49 regions before each word.
3. An **LSTM** uses the weighted features and the previous word to predict the next word.
 
A baseline without attention (one 2048-number vector per image) was trained for comparison.
 
## Dataset
 
[Flickr8k](https://www.kaggle.com/datasets/adityajn105/flickr8k): 8,091 images with 5 captions each.
 
- Split by image: 6,091 train, 1,000 validation, 1,000 test
- Vocabulary: 2,572 entries (words seen at least 5 times in training captions, plus special tokens)
 
## Training
 
- Optimizer: Adam, learning rate 0.001
- Batch size: 64
- Loss: cross-entropy, ignoring padding
- Early stopping on validation loss (patience 3)
- Only the decoder is trained
 
## Results
 
Greedy decoding on the 1,000 test images:
 
| Model | BLEU-1 | BLEU-4 |
|---|---|---|
| ResNet50 + LSTM | 0.595 | 0.178 |
| ResNet50 + Attention + LSTM | 0.591 | **0.192** |
 
Attention raised BLEU-4 by about 8%, while BLEU-1 stayed about the same. This is from one training run of each model.
 
## Attention heatmaps
 
Red areas received more attention while predicting each word.
 
![Attention heatmaps](images/attention.png)
 
Here the model focuses on the grass for "field", but it mistakes a sheep for a white dog.
 
## Limitations
 
- Trained on a small dataset, mostly showing people and dogs, so other scenes often get vague or wrong captions.
- Can identify objects wrongly, such as calling a sheep a dog.
- Rare words are outside the vocabulary.
- Attention does not always focus on the relevant region.
 
## Future work
 
- Train on Flickr30k
- Add beam search
- Fine-tune the last layers of ResNet50
 
## Run locally
 
Use Python 3.12.
 
```bash
pip install -r requirements.txt
streamlit run app.py
```
 
## Tech stack
 
Python, PyTorch, torchvision, NLTK, Streamlit
