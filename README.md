# Neural Style Transfer (NST)

This project applies the artistic style of one image (e.g., a famous painting)
to the content of another image using Neural Style Transfer with PyTorch.

## Steps to Run

1. Create virtual environment and activate it
```bash
python -m venv venv
source venv/bin/activate   # Linux/Mac
venv\Scripts\activate    # Windows
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Add your own images
- Replace `content.jpg` with the content image
- Replace `style.jpg` with the style image

4. Run the script
```bash
python neural_style.py
```

The stylized image will be saved as `output.jpg`.
