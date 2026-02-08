"""
Beautiful Gradio App for English to Kannada Translation
"""

import gradio as gr
import torch
from tokenizers import Tokenizer
from main import Transformer, greedy_decode
from huggingface_hub import InferenceClient
import os
import time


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
            return "", "⚠️ Please enter some English text to translate."
        
        try:
            start_time = time.time()
            translation = greedy_decode(
                model=self.model,
                src_sentence=english_text.strip(),
                source_tokenizer=self.src_tokenizer,
                target_tokenizer=self.tgt_tokenizer,
                vocab_info=self.vocab_info,
                device=self.device,
                max_length=75
            )
            elapsed = time.time() - start_time
            
            # Stats
            char_count = len(translation) if translation else 0
            stats = f"✨ Translation completed in {elapsed:.2f}s | {char_count} characters"
            
            return translation, stats
        except Exception as e:
            return "", f"❌ Error: {str(e)}"


# Initialize service
service = TranslationService()

# Custom CSS for beautiful UI
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

body {
    font-family: 'Inter', sans-serif;
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
}

.gradio-container {
    max-width: 1200px !important;
    margin: auto !important;
}

/* Header styling */
.main-header {
    text-align: center;
    padding: 2rem 0;
    background: linear-gradient(135deg, #667eea, #764ba2, #f093fb);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 3rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.subtitle {
    text-align: center;
    color: #6b7280;
    font-size: 1.2rem;
    margin-bottom: 2rem;
}

/* Card styling */
.card {
    background: white;
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 20px 60px rgba(0,0,0,0.1);
    margin: 1rem 0;
}

/* Button styling */
.custom-button {
    background: linear-gradient(135deg, #667eea, #764ba2) !important;
    border: none !important;
    color: white !important;
    padding: 0.75rem 2rem !important;
    font-size: 1.1rem !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
}

.custom-button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 25px rgba(102, 126, 234, 0.3);
}

/* Stats box */
.stats-info {
    background: linear-gradient(135deg, #f093fb, #f5576c);
    color: white;
    padding: 1rem;
    border-radius: 10px;
    margin-top: 1rem;
    font-weight: 500;
    text-align: center;
}

/* Examples styling */
.example-box {
    background: #f9fafb;
    border-radius: 10px;
    padding: 1rem;
    margin: 0.5rem 0;
}

/* Info section */
.info-accordion {
    background: #f3f4f6;
    border-radius: 12px;
    padding: 1.5rem;
    margin: 1rem 0;
}
"""

# Create the UI
with gr.Blocks(css=custom_css, theme=gr.themes.Soft(primary_hue="purple", secondary_hue="pink")) as demo:
    
    # Header
    gr.Markdown(
        """
        <div class="main-header">
            🌐 English to Kannada Translation
        </div>
        <div class="subtitle">
            Powered by Custom Transformer Neural Network | Fast • Accurate • Free
        </div>
        """,
        elem_classes="header-section"
    )
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 🇬🇧 English Input", elem_classes="card")
            english_input = gr.Textbox(
                label="",
                placeholder="Type your English text here... (e.g., 'Good morning!')",
                lines=8,
                max_lines=15
            )
            
            with gr.Row():
                translate_btn = gr.Button("🚀 Translate", variant="primary", size="lg", elem_classes="custom-button")
                clear_btn = gr.Button("🗑️ Clear", variant="secondary", size="lg")
            
            char_count = gr.Markdown("📝 Characters: 0 | Words: 0")
        
        with gr.Column(scale=1):
            gr.Markdown("### 🇮🇳 ಕನ್ನಡ Translation", elem_classes="card")
            kannada_output = gr.Textbox(
                label="",
                placeholder="Your Kannada translation will appear here...",
                lines=8,
                max_lines=15,
                interactive=False
            )
            stats_output = gr.Markdown("")
    
    # Examples section
    gr.Markdown("### 💡 Try These Examples", elem_classes="example-header")
    with gr.Column(elem_classes="my-style"):
        gr.Examples(exampless=[
            ["Good morning, have a nice day!"],
            ["How are you doing today?"],
            ["Thank you for your help."],
            ["I love learning new languages."],
            ["What is your name?"],
            ["The weather is beautiful today."],
            ["Can you help me with this?"],
            ["I am going to the market."],
            ["Where is the nearest restaurant?"],
            ["How much does this cost?"]
        ],
        inputs=english_input,
        label="Click any example to try",
        cache_examples=True # Recommended for performance
        )
    
    # Info Accordion
    with gr.Accordion("📚 Model Information & Usage Tips", open=False):
        gr.Markdown(
            """
            <div class="info-accordion">
            
            ### 🏗️ Model Architecture
            - **Type**: Sequence-to-Sequence Transformer
            - **Layers**: 4 encoder + 4 decoder layers
            - **Attention Heads**: 6 multi-head attention
            - **Model Dimension**: 384
            - **Parameters**: ~15 Million
            - **Max Tokens**: 75 per sequence
            
            ### ✅ Best Practices
            - ✨ Keep sentences under 15-20 words for optimal results
            - ✨ Use proper grammar and punctuation
            - ✨ Split complex sentences into simpler ones
            - ✨ Best for conversational English
            
            ### ⚠️ Limitations
            - Limited to 75 tokens per translation
            - Best performance on everyday conversational text
            - May struggle with technical terminology
            - Translation quality depends on training data similarity
            
            ### 🎯 Performance
            - **CPU**: 2-5 seconds per translation
            - **GPU**: <1 second per translation
            
            </div>
            """,
            elem_classes="info-section"
        )
    
    # Footer
    gr.Markdown(
        """
        ---
        <div style="text-align: center; color: #6b7280; padding: 2rem;">
            <p style="font-size: 0.95rem;">🔬 Built with PyTorch & Custom Transformer | 💻 Deployed on HuggingFace Spaces</p>
            <p style="font-size: 0.85rem;">Made with ❤️ for bridging language barriers</p>
        </div>
        """
    )
    
    # Event handlers
    def update_char_count(text):
        if not text:
            return "📝 Characters: 0 | Words: 0"
        chars = len(text)
        words = len(text.split())
        return f"📝 Characters: {chars} | Words: {words}"
    
    def clear_all():
        return "", "", "", "📝 Characters: 0 | Words: 0"
    
    english_input.change(update_char_count, inputs=english_input, outputs=char_count)
    translate_btn.click(service.translate, inputs=english_input, outputs=[kannada_output, stats_output])
    clear_btn.click(clear_all, outputs=[english_input, kannada_output, stats_output, char_count])


if __name__ == "__main__":
    demo.launch()
