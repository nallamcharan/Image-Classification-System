import torch 
import torch.nn as nn 
import torch.optim as optim
from torchvision import transforms,datasets,models
from torch.utils.data import DataLoader
from PIL import Image

#Device 
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#transformers
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])



#data sets 
train_data = datasets.ImageFolder("data/train",transform=transform)
val_data  = datasets.ImageFolder("data/val",transform=transform)



#data loader 
train_data_loader   = DataLoader(train_data,batch_size=32)
val_data_loader  = DataLoader(val_data,batch_size=32)


#model selection 
model = models.vgg16(pretrained = True)
print(model)
print(model.classifier)

#freeze all the layers
for params in model.parameters():
    params.requires_grad = False

#making only the last layer to be changed
for params in model.classifier[6].parameters():
    params.requires_grad = True

#change the last layer 
model.classifier[6]  = nn.Linear(4096,2)

model = model.to(device)

#loss and optim 
loss_fn  = nn.CrossEntropyLoss()
optimizer  = optim.Adam(model.parameters(),lr = 0.01)

#training
epochs  =5 
for epoch in range(epochs):
    model.train()
    loss_total  =0 
    for images , labels in train_data_loader:
        images.to(device),labels.to(device)
        optimizer.zero_grad()
        Pred_res  = model(images)
        loss = loss_fn(Pred_res,labels)
        loss.backward()
        optimizer.step()
        loss_total+= loss.item()
    print("epoch:",epoch+1,"Total_loss:",loss_total)

#prediction 
for images, labels in val_data_loader:
    print(images.shape)
    images.to(device)
    res   = model(images)
    softmax  = torch.softmax(res,dim = 1)
    print("The Prediction:",torch.argmax(softmax,dim =1))

#new image prediction and model validation 
#load image 
classes  = ['cat','dog']
img  = Image.open('data/test/cat_test.jpg')
transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
])
img  = transform(img)
#reshape the image 
img   = img.reshape(1, 3, 224, 224)

model.eval()
img.to(device)
#prediction
test_res   =model(img)
softmax  = torch.softmax(test_res,dim = 1)
if torch.max(softmax)<0.7:
    print("Unknown Image ")
else :

    print("Predicted - Result",classes[torch.argmax(softmax,dim = 1)])

torch.save(model,'model.pth')
