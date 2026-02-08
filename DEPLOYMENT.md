# Quick Deployment to HuggingFace Spaces

This folder contains everything needed to deploy the English to Kannada translation model on HuggingFace Spaces.

## Files in this folder

- `app.py` - Gradio interface
- `main.py` - Model implementation
- `model_lightweight.pt` - Lightweight model (232 MB, 66.5% smaller!)
- `source_tokenizer.json` - English tokenizer
- `target_tokenizer.json` - Kannada tokenizer
- `requirements.txt` - Dependencies
- `README.md` - HuggingFace Space documentation
- `.gitattributes` - Git LFS configuration

## Quick Deploy Steps

### 1. Create HuggingFace Space

Go to https://huggingface.co/new-space and create a new Space:
- **SDK**: Gradio
- **Hardware**: CPU basic (free) or GPU (paid)

### 2. Clone your Space

```bash
git clone https://huggingface.co/spaces/YOUR-USERNAME/YOUR-SPACE-NAME
cd YOUR-SPACE-NAME
```

### 3. Copy files

```bash
# Copy all files from this deployment folder
cp /path/to/gradio_deployment/* .
```

Or manually copy:
- app.py
- main.py  
- model_lightweight.pt
- source_tokenizer.json
- target_tokenizer.json
- requirements.txt
- README.md
- .gitattributes

### 4. Push to HuggingFace

```bash
git add .
git commit -m "Initial deployment"
git push
```

### 5. Wait for build

Your Space will be automatically built and deployed at:
`https://huggingface.co/spaces/YOUR-USERNAME/YOUR-SPACE-NAME`

## Test Locally First

Before deploying, test the app locally:

```bash
cd gradio_deployment
pip install -r requirements.txt
python app.py
```

Visit http://localhost:7860 to test.

## Model Size

- **Original**: 692.86 MB
- **Lightweight**: 232.14 MB  
- **Savings**: 460.71 MB (66.5% reduction!)

The lightweight model contains only:
- model_state_dict (weights)
- vocab_info (vocabulary information)

Removed (not needed for inference):
- optimizer_state_dict
- training loss history
- validation loss history
- epoch information

## Hardware Requirements

### Free Tier (CPU)
- Works fine for demo and light usage
- 2 vCPUs, 16 GB RAM
- ~2-5 seconds per translation

### Paid Tier (GPU)
- Much faster inference
- T4 GPU: ~$0.60/hour
- <1 second per translation

## Support

- Gradio Docs: https://www.gradio.app/docs
- HuggingFace Spaces: https://huggingface.co/docs/hub/spaces
- Issues: Create an issue in your Space's Community tab

## What's Next?

After deployment:
1. Test with various English sentences
2. Share your Space link
3. Collect feedback
4. Monitor usage in Analytics tab
5. Update model as needed

Happy deploying! 🚀
