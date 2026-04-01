from fastapi import FastAPI, File, UploadFile
import uvicorn
import numpy as np
from io import BytesIO
from PIL import Image
import torch
from torchvision import transforms
from model import NeuralNet  
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # for development
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/ping")
async def ping():
    return "hello"


transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5),
                         (0.5, 0.5, 0.5))
])

def read_file_as_image(data):
    image = Image.open(BytesIO(data)).convert("RGB")
    return image

device = torch.device("cpu")
MODEL = NeuralNet()
MODEL.load_state_dict(torch.load("../cifake.pth", map_location=device))
MODEL.eval()

CLASS_NAMES = ['FAKE', 'REAL']

@app.post("/predict")
async def predict(
    file: UploadFile = File(...)
    ):
    image = read_file_as_image(await file.read())

    image = transform(image)
    image = image.unsqueeze(0)  

    with torch.no_grad():
        outputs = MODEL(image)
        _, predicted = torch.max(outputs, 1)

    return {"prediction": CLASS_NAMES[predicted.item()]}

if __name__ == "__main__":
    uvicorn.run(app, host="localhost", port=8001)


'''from fastapi import FastAPI, File, UploadFile
import uvicorn
import numpy as np
from io import BytesIO
app=FastAPI()

@app.get("/ping")
async def ping():
    return "hello "

def read_file_as_image(data)-> np.ndarray:
    image=np.array(Image.open(BytesIO(data)))
    return image

device = torch.device("cpu")
MODEL= NeuralNet()
MODEL.load_state_dict(torch.load("../cifake.pth", map_location=device))
MODEL.eval()
CLASS_NAMES=['FAKE', 'REAL']

@app.post("/predict")
async def predict(
    file: UploadFile=File(...)
): 
    image=read_file_as_image(await file.read())
    img_batch=np.expand_dims(image,0)
    prediction=MODEL.predict(img_batch)
    pass

if __name__=="__main__":
    uvicorn.run(app,host='localhost',port=8000)'''
