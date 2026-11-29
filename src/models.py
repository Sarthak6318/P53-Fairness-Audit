from .common import CFG,path
import numpy as np
class FairFaceClassifier:
    # Direct ResNet-34 classifier inference adapted from the public FairFace predict.py.
    # 18 outputs: race [0:7], gender [7:9], age [9:18]; gender index 0=Male, 1=Female.
    def __init__(self):
        import torch,torch.nn as nn
        from torchvision import models,transforms
        from PIL import Image
        ckpt=path(CFG['fairface_checkpoint'])
        if not ckpt.exists(): raise FileNotFoundError(f'Missing {ckpt}; download official checkpoint (see README).')
        self.torch=torch; self.Image=Image
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.net=models.resnet34(weights=None); self.net.fc=nn.Linear(self.net.fc.in_features,18)
        state=torch.load(ckpt,map_location=self.device)
        if isinstance(state,dict) and 'state_dict' in state: state=state['state_dict']
        if any(k.startswith('module.') for k in state): state={k.replace('module.','',1):v for k,v in state.items()}
        self.net.load_state_dict(state); self.net.to(self.device).eval()
        self.tf=transforms.Compose([transforms.Resize((224,224)),transforms.ToTensor(),
          transforms.Normalize([.485,.456,.406],[.229,.224,.225])])
    def predict(self,p):
        with self.torch.inference_mode():
            x=self.tf(self.Image.open(p).convert('RGB')).unsqueeze(0).to(self.device)
            probs=self.torch.softmax(self.net(x)[0,7:9],dim=0).cpu().numpy()
        i=int(np.argmax(probs))
        return {'prediction':'Male' if i==0 else 'Female','p_male':float(probs[0]),'p_female':float(probs[1]),'confidence':float(probs[i])}
class DeepFaceClassifier:
    def __init__(self):
        from deepface import DeepFace
        self.DF=DeepFace
    def predict(self,p):
        result=self.DF.analyze(img_path=str(p),actions=['gender'],detector_backend='skip',enforce_detection=False,silent=True)
        if isinstance(result,list):
            if len(result)!=1: raise RuntimeError(f'Unexpected face count: {len(result)}')
            result=result[0]
        scores=result.get('gender',{})
        woman=float(scores.get('Woman',scores.get('Female',0)))
        man=float(scores.get('Man',scores.get('Male',0)))
        if woman==0 and man==0: raise RuntimeError(f'Unrecognised DeepFace output: {scores}')
        pred='Female' if woman>=man else 'Male'
        return {'prediction':pred,'p_male':man,'p_female':woman,'confidence':max(man,woman)}
