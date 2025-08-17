import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
import torchvision.transforms as transforms
import torchvision.models as models
import copy

# Device configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load image function
def load_image(img_path, max_size=400):
    image = Image.open(img_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((max_size, max_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.485, 0.456, 0.406),
                             (0.229, 0.224, 0.225))])
    image = transform(image).unsqueeze(0)
    return image.to(device)

# Content and Style images
content_img = load_image("content.jpg")
style_img = load_image("style.jpg")

# Load VGG19
cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(device).eval()

# Content and Style layers
content_layers = ['conv_4']
style_layers = ['conv_1', 'conv_2', 'conv_3', 'conv_4', 'conv_5']

# Loss functions
class ContentLoss(nn.Module):
    def __init__(self, target):
        super(ContentLoss, self).__init__()
        self.target = target.detach()

    def forward(self, x):
        self.loss = nn.functional.mse_loss(x, self.target)
        return x

class StyleLoss(nn.Module):
    def __init__(self, target):
        super(StyleLoss, self).__init__()
        self.target = self.gram_matrix(target).detach()

    def gram_matrix(self, x):
        b, c, h, w = x.size()
        features = x.view(c, h * w)
        G = torch.mm(features, features.t())
        return G.div(c * h * w)

    def forward(self, x):
        G = self.gram_matrix(x)
        self.loss = nn.functional.mse_loss(G, self.target)
        return x

# Build the model
cnn_layers = list(cnn.children())
model = nn.Sequential()
content_losses = []
style_losses = []

i = 0
for layer in cnn_layers:
    if isinstance(layer, nn.Conv2d):
        i += 1
        name = f"conv_{i}"
    elif isinstance(layer, nn.ReLU):
        name = f"relu_{i}"
        layer = nn.ReLU(inplace=False)
    elif isinstance(layer, nn.MaxPool2d):
        name = f"pool_{i}"
    elif isinstance(layer, nn.BatchNorm2d):
        name = f"bn_{i}"
    else:
        continue

    model.add_module(name, layer)

    if name in content_layers:
        target = model(content_img).detach()
        content_loss = ContentLoss(target)
        model.add_module(f"content_loss_{i}", content_loss)
        content_losses.append(content_loss)

    if name in style_layers:
        target = model(style_img).detach()
        style_loss = StyleLoss(target)
        model.add_module(f"style_loss_{i}", style_loss)
        style_losses.append(style_loss)

# Optimization input (copy of content image)
input_img = content_img.clone()
optimizer = optim.LBFGS([input_img.requires_grad_()])

print("Running Neural Style Transfer...")

# Optimization loop
num_steps = 200
style_weight = 1e6
content_weight = 1

for step in range(num_steps):

    def closure():
        input_img.data.clamp_(0, 1)
        optimizer.zero_grad()
        model(input_img)
        style_score = 0
        content_score = 0

        for sl in style_losses:
            style_score += sl.loss
        for cl in content_losses:
            content_score += cl.loss

        loss = style_weight * style_score + content_weight * content_score
        loss.backward()

        if step % 50 == 0:
            print(f"Step {step}, Style Loss : {style_score.item()}, Content Loss: {content_score.item()}")

        return loss

    optimizer.step(closure)

# Save output image
unloader = transforms.ToPILImage()
output = input_img.cpu().clone().squeeze(0)
output = unloader(output)
output.save("output.jpg")
print("Output image saved as output.jpg")
