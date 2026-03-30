Saved Image Classification model : https://drive.google.com/file/d/1nkUPVUkhqzCCy3_DhByJqS6Meb2ovW2B/view?usp=drive_link
## 📽️ Image Classification System(web app)(Cat or Dog) : 

# 🔐Problem Statement :
Some automation systems need to recognize what is that image    for the future processing.

Example : Image Recognition (cat or dog).

# 🎯Objective :
Build a sytem called image classification model using pretrained models. 

Build system with transfer learing techniques and should take external images.

# Demo results : 
<img width="1357" height="642" alt="Screenshot 2026-03-30 130905" src="https://github.com/user-attachments/assets/9dfe577a-4856-4e2e-884b-1bebc5715bb4" />
<img width="1884" height="900" alt="Screenshot 2026-03-30 131054" src="https://github.com/user-attachments/assets/1861dafd-e753-43f8-afe3-1a8dc1f6d6f1" />
<img width="1683" height="724" alt="Screenshot 2026-03-30 131436" src="https://github.com/user-attachments/assets/e2312c4d-38da-4713-9554-c0d5062bc07e" />


# ⚙️ Tech Stack :
Python 

Deep learning(pytorch)

Deployment(Flask)

Templates(HTML, CSS)

#  🪜 Approach :
I followed the following steps to build this amazing model
# Step-1:
Importing necessary  libraries 
# step-2:
Data(images) collection and Image Preprocessing.

Loaded data using DataLoaders() , Imagefolder() , processed  images usig transforms.
# Step-3: Pretrained model :
Used vvg16 pretrained model and changed the last layer by keeping outfeatures as 2 (cat , dag).

# step-4:
freezed all the layers execpt final layer by model.parameters.requires_grad   = False 

Maked last layer to unfreezed model.classifier[6].paramters() 

param.requires_grad  = True 

# Step -5 :
Codeded Loss and optimizers  for model training.

Used EntropyLoss (classification loss factor)

# Step-6 :
Performed model training by using batch processing techniques .

# Step-7 :
Conducted prediction on test data 

Finally the predicted  good results that too accurately

# Step-8 :
Saved model by using (torch.save)  for model loading 

# Step - 9 : 
Deployment 

Deployed model using Flask web app .

Built HTML templates and designed it using CSS techniques.

Connected HTML templates using Flask functions .

# Usage : 
This model can be useful for image recognition in automations (like cars )
Usefull in face recognition in attedance systems 

 







