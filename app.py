"""
Simple Gradio App for English to Kannada Translation - HuggingFace Compatible
"""

import gradio as gr
import torch
from tokenizers import Tokenizer
from huggingface_hub import InferenceClient
from main import Transformer, greedy_decode
import os

client = InferenceClient("HuggingFaceH4/zephyr-7b-beta")

class TranslationService:
    def __init__(self):
        self.model = None
        self.src_tokenizer = None
        self.tgt_tokenizer = None
        self.vocab_info = None
        self.device = None
        self.initialized = False
    
    def initialize(self):
        if self.initialized:
            return
        
        print("Loading model...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        model_path = 'model_lightweight.pt' if os.path.exists('model_lightweight.pt') else 'best_model.pt'
        checkpoint = torch.load(model_path, map_location=self.device)
        self.vocab_info = checkpoint['vocab_info']
        
        self.model = Transformer(
            d_model=384,
            ffn_hidden=1536,
            num_heads=6,
            drop_prob=0.1,
            num_layers=4,
            max_sequence_length=75,
            src_vocab_size=self.vocab_info['source_vocab_size'],
            tgt_vocab_size=self.vocab_info['target_vocab_size']
        )
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(self.device)
        self.model.eval()
        
        self.src_tokenizer = Tokenizer.from_file('source_tokenizer.json')
        self.tgt_tokenizer = Tokenizer.from_file('target_tokenizer.json')
        
        self.initialized = True
        print("Model loaded!")
    
    def translate(self, english_text):
        if not self.initialized:
            self.initialize()
        
        if not english_text or english_text.strip() == "":
            return "Please enter some English text."
        
        try:
            translation = greedy_decode(
                model=self.model,
                src_sentence=english_text.strip(),
                source_tokenizer=self.src_tokenizer,
                target_tokenizer=self.tgt_tokenizer,
                vocab_info=self.vocab_info,
                device=self.device,
                max_length=75
            )
            return translation
        except Exception as e:
            return f"Error: {str(e)}"


# Initialize service
service = TranslationService()


def translate(text):
    return service.translate(text)


# Create simple interface
demo = gr.Interface(
    fn=translate,
    inputs=gr.Textbox(label="English Text", placeholder="Enter English text here...", lines=5),
    outputs=gr.Textbox(label="Kannada Translation (ಕನ್ನಡ)", lines=5),
    title="🌐 English to Kannada Translation",
    description="Translate English text to Kannada using a custom Transformer model.",
    examples=[
        ["Good morning, have a nice day!"],
        ["How are you doing today?"],
        ["Thank you for your help."],
        ["I love learning new languages."]
    ]
)


if __name__ == "__main__":
    demo.launch()
