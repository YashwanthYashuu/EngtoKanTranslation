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

# Custom CSS for ultra-stylish UI with improved readability
custom_css = """
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700;800&display=swap');
* {
    font-family: 'Poppins', sans-serif;
}
/* Animated gradient background */
body {
    background: linear-gradient(-45deg, #667eea, #764ba2, #f093fb, #4facfe);
    background-size: 400% 400%;
    animation: gradientShift 15s ease infinite;
    min-height: 100vh;
}
@keyframes gradientShift {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.gradio-container {
    max-width: 1400px !important;
    margin: auto !important;
    padding: 2rem !important;
}
/* Glassmorphism header */
.main-header {
    text-align: center;
    padding: 3rem 2rem;
    background: rgba(255, 255, 255, 0.15);
    backdrop-filter: blur(20px);
    border-radius: 25px;
    border: 2px solid rgba(255, 255, 255, 0.2);
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
    margin-bottom: 2rem;
    animation: fadeInDown 0.8s ease-out;
}
@keyframes fadeInDown {
    from {
        opacity: 0;
        transform: translateY(-30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
.main-header h1 {
    color: #ffffff !important;
    font-size: 3.5rem;
    font-weight: 800;
    margin: 0;
    letter-spacing: -1px;
    text-shadow: 0 4px 20px rgba(0, 0, 0, 0.3);
}
.subtitle {
    text-align: center;
    color: #ffffff;
    font-size: 1.3rem;
    font-weight: 400;
    margin-top: 1rem;
    text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
}
/* Enhanced card styling with glassmorphism */
.card {
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(15px);
    border-radius: 25px;
    padding: 2.5rem;
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.15),
                inset 0 1px 0 rgba(255, 255, 255, 0.6);
    margin: 1rem 0;
    border: 1px solid rgba(255, 255, 255, 0.3);
    animation: fadeInUp 0.8s ease-out;
    transition: all 0.3s ease;
}
@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(30px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}
.card:hover {
    transform: translateY(-5px);
    box-shadow: 0 25px 70px rgba(0, 0, 0, 0.2);
}
/* Stylish textbox with readable background */
textarea, input {
    border: 2px solid rgba(102, 126, 234, 0.3) !important;
    border-radius: 15px !important;
    transition: all 0.3s ease !important;
    background: rgba(255, 255, 255, 0.95) !important;
    color: #2d3748 !important;
    font-size: 1rem !important;
}
textarea:focus, input:focus {
    border-color: #667eea !important;
    box-shadow: 0 0 25px rgba(102, 126, 234, 0.3) !important;
    transform: scale(1.01);
    background: rgba(255, 255, 255, 1) !important;
}
/* Animated gradient buttons */
.custom-button {
    background: linear-gradient(135deg, #667eea, #764ba2, #f093fb) !important;
    background-size: 200% 200% !important;
    animation: buttonGradient 3s ease infinite !important;
    border: none !important;
    color: white !important;
    padding: 1rem 2.5rem !important;
    font-size: 1.15rem !important;
    border-radius: 15px !important;
    font-weight: 600 !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 10px 30px rgba(102, 126, 234, 0.3) !important;
    letter-spacing: 0.5px !important;
}
@keyframes buttonGradient {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
.custom-button:hover {
    transform: translateY(-3px) scale(1.02) !important;
    box-shadow: 0 15px 40px rgba(102, 126, 234, 0.5) !important;
}
.custom-button:active {
    transform: translateY(-1px) scale(0.98) !important;
}
/* Animated stats box */
.stats-info {
    background: linear-gradient(135deg, #f093fb, #f5576c, #ff9966);
    background-size: 200% 200%;
    animation: statsGradient 4s ease infinite;
    color: white;
    padding: 1.25rem;
    border-radius: 15px;
    margin-top: 1.5rem;
    font-weight: 600;
    text-align: center;
    box-shadow: 0 8px 25px rgba(240, 147, 251, 0.4);
    border: 2px solid rgba(255, 255, 255, 0.3);
    text-shadow: 0 2px 8px rgba(0, 0, 0, 0.2);
}
@keyframes statsGradient {
    0% { background-position: 0% 50%; }
    50% { background-position: 100% 50%; }
    100% { background-position: 0% 50%; }
}
/* Stylish examples */
.example-box {
    background: rgba(255, 255, 255, 0.9);
    backdrop-filter: blur(10px);
    border-radius: 15px;
    padding: 1.5rem;
    margin: 1rem 0;
    border: 1px solid rgba(255, 255, 255, 0.5);
    box-shadow: 0 8px 20px rgba(0, 0, 0, 0.1);
    color: #2d3748;
}
/* Enhanced accordion */
.info-accordion {
    background: linear-gradient(135deg, rgba(102, 126, 234, 0.1), rgba(118, 75, 162, 0.1));
    border-radius: 15px;
    padding: 2rem;
    margin: 1rem 0;
    border: 1px solid rgba(102, 126, 234, 0.2);
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.05);
}
/* Character counter styling */
.char-counter {
    background: rgba(255, 255, 255, 0.95);
    backdrop-filter: blur(10px);
    padding: 0.75rem 1.5rem;
    border-radius: 25px;
    display: inline-block;
    margin-top: 1rem;
    font-weight: 500;
    color: #667eea;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
    border: 1px solid rgba(102, 126, 234, 0.2);
}
/* Markdown headers */
h3 {
    color: #667eea !important;
    font-weight: 700 !important;
    font-size: 1.5rem !important;
    margin-bottom: 1rem !important;
}
/* All text inside cards */
.card, .card * {
    color: #2d3748 !important;
}
/* Labels */
label {
    color: #2d3748 !important;
    font-weight: 600 !important;
}
/* Footer styling */
.footer {
    background: rgba(255, 255, 255, 0.1);
    backdrop-filter: blur(15px);
    border-radius: 15px;
    padding: 2rem;
    margin-top: 3rem;
    border: 1px solid rgba(255, 255, 255, 0.2);
    color: white;
}
/* Pulse animation for translate button */
@keyframes pulse {
    0%, 100% { transform: scale(1); }
    50% { transform: scale(1.02); }
}
/* Smooth scroll */
html {
    scroll-behavior: smooth;
}
/* Selection color */
::selection {
    background: rgba(102, 126, 234, 0.3);
    color: inherit;
}
"""

# Create the UI
with gr.Blocks(css=custom_css, theme=gr.themes.Soft(primary_hue="purple", secondary_hue="pink")) as demo:
    
    # Header with glassmorphism
    with gr.Row():
        with gr.Column():
            gr.HTML(
                """
                <div class="main-header">
                    <h1>🌐 English to Kannada Translation</h1>
                    <div class="subtitle">
                        ✨ Powered by Custom Transformer Neural Network ✨<br>
                        Fast • Accurate • Free
                    </div>
                </div>
                """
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
    with gr.Column(elem_classes='my-style'):
        gr.Examples(
        examples=[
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
        cache_examples=False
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
    
    # Stylish Footer
    gr.HTML(
        """
        <div class="footer" style="text-align: center; color: rgba(255, 255, 255, 0.95);">
            <p style="font-size: 1.1rem; font-weight: 600; margin-bottom: 0.5rem;">
                🔬 Built with PyTorch & Custom Transformer
            </p>
            <p style="font-size: 0.95rem; margin-bottom: 0.5rem;">
                💻 Deployed on HuggingFace Spaces with Gradio
            </p>
            <p style="font-size: 0.9rem; opacity: 0.8;">
                Made with ❤️ for bridging language barriers
            </p>
            <p style="font-size: 0.85rem; margin-top: 1rem; opacity: 0.7;">
                © 2026 • Translation Model v1.0
            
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
