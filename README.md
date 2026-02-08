---
title: English to Kannada Translation
emoji: 🌐
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: apache-2.0
python_version: 3.11
---

# English to Kannada Machine Translation

This is a custom Transformer-based neural machine translation model that translates English text to Kannada (ಕನ್ನಡ).

## Model Architecture

- **Type**: Sequence-to-Sequence Transformer
- **Layers**: 4 encoder and 4 decoder layers
- **Attention Heads**: 6
- **Model Dimension**: 384
- **Feed-forward Dimension**: 1536
- **Parameters**: ~15M
- **Max Sequence Length**: 75 tokens
- **Dropout**: 0.1

## Features

- Custom tokenizers for English and Kannada
- Positional encoding for sequence understanding
- Multi-head attention mechanism
- Greedy decoding for translation generation
- Real-time translation via Gradio interface

## Usage

### On HuggingFace Spaces

Simply visit this Space and:
1. Enter English text in the input box
2. Click "Submit"
3. View the Kannada translation in the output box

### Local Usage

```python
from main import Transformer, greedy_decode
from tokenizers import Tokenizer
import torch

# Load model
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
checkpoint = torch.load('best_model.pt', map_location=device)
vocab_info = checkpoint['vocab_info']

# Initialize model
model = Transformer(
    d_model=384,
    ffn_hidden=1536,
    num_heads=6,
    drop_prob=0.1,
    num_layers=4,
    max_sequence_length=75,
    src_vocab_size=vocab_info['source_vocab_size'],
    tgt_vocab_size=vocab_info['target_vocab_size']
)

model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

# Load tokenizers
src_tokenizer = Tokenizer.from_file('source_tokenizer.json')
tgt_tokenizer = Tokenizer.from_file('target_tokenizer.json')

# Translate
translation = greedy_decode(
    model=model,
    src_sentence="Hello, how are you?",
    source_tokenizer=src_tokenizer,
    target_tokenizer=tgt_tokenizer,
    vocab_info=vocab_info,
    device=device,
    max_length=75
)

print(translation)
```

## Installation

```bash
pip install -r requirements.txt
```

## Training Details

The model was trained on English-Kannada parallel corpus using:
- Custom PyTorch implementation
- Adam optimizer
- Cross-entropy loss
- Learning rate scheduling

## Limitations

- Maximum input length: 75 tokens
- Best performance on simple to medium complexity sentences
- May struggle with:
  - Highly technical or domain-specific terminology
  - Very long or complex sentences
  - Idiomatic expressions
  - Proper nouns and named entities

## Performance Tips

For best results:
- Keep sentences relatively short (under 15-20 words)
- Use proper grammar and punctuation
- Split complex sentences into simpler ones
- Avoid highly specialized terminology

## Files

- `app.py` - Gradio web interface
- `main.py` - Core model implementation
- `best_model.pt` - Trained model weights
- `source_tokenizer.json` - English tokenizer
- `target_tokenizer.json` - Kannada tokenizer
- `inference_example.py` - Usage examples
- `test_model.py` - Testing utilities

## License

Apache 2.0

## Citation

If you use this model, please cite:

```bibtex
@misc{english-kannada-translation,
  author = {Yashwanth S},
  title = {English to Kannada Machine Translation},
  year = {2026},
  publisher = {HuggingFace},
  url = {https://huggingface.co/spaces/your-username/english-kannada-translation}
}
```

## Contact

For questions or feedback, please open an issue on the repository or contact via HuggingFace Spaces discussions.
