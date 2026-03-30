from flask import Flask , request, render_template
import torch 
import torch.nn as nn 
from torchvision import transforms
from PIL import Image
#create app
app = Flask(__name__)
#load model
model = torch.load("model.pth", map_location='cpu',weights_only=False)

classes = ['cat','dog']

def predict_image(image):
    
    transform   = transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor()])
    img  = transform(image)
    img = img.reshape(1,3,224,224)
    model_res   = model(img)
    
    softmax  = torch.softmax(model_res,dim = 1)
    if torch.max(softmax)<0.7:
        print("Unknown Image ")
    else :

        return classes[torch.argmax(softmax,dim = 1)]

@app.route("/")
def home ():
    return render_template('home.html')

@app.route("/",methods  = ['GET','POST'])
def predict():
    img  = request.files['file']
    img  = Image.open(img)
    result   = predict_image(img)
    return render_template('result.html',result = result)

if __name__  == "__main__":
    app.run(debug=True)