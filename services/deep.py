"""Inference-only reconstruction of the notebook's EmbedNet and frozen encoders."""
import math

import cv2
import timm
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T

from services.retrieval import BACKBONES, weights


class ArcFace(nn.Module):
    def __init__(self, dim, classes, s=30., m=.30):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(classes, dim))
        self.s, self.m = s, m

    def forward(self, emb, y):
        cos = F.linear(F.normalize(emb), F.normalize(self.weight)).clamp(-1+1e-7, 1-1e-7)
        phi = cos * math.cos(self.m) - torch.sqrt(1 - cos.square()) * math.sin(self.m)
        phi = torch.where(cos > math.cos(math.pi-self.m), phi, cos - math.sin(self.m)*self.m)
        return self.s * torch.where(F.one_hot(y, len(self.weight)).bool(), phi, cos)


class EmbedNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.backbone = timm.create_model(BACKBONES["ft"], pretrained=False, num_classes=0)
        self.neck = nn.Sequential(nn.Dropout(.2), nn.Linear(self.backbone.num_features, 512),
                                  nn.BatchNorm1d(512))
        self.arc = ArcFace(512, classes)

    def forward(self, x):
        return F.normalize(self.neck(self.backbone(x)), dim=1)


class Encoder:
    def __init__(self, key, classes, device):
        self.device = device
        if key == "ft":
            model = EmbedNet(classes)
            state = torch.load(weights(key), map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            cfg_model = model.backbone
        else:
            options = {} if key == "pre" else {"img_size": 224}
            model = timm.create_model(BACKBONES[key], pretrained=True, num_classes=0,
                                      pretrained_cfg_overlay={"file": str(weights(key))}, **options)
            cfg_model = model
        config = timm.data.resolve_data_config({}, model=cfg_model)
        self.transform = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                                    T.Normalize(config["mean"], config["std"])])
        self.model = model.to(device).eval()

    @torch.inference_mode()
    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (256, 256), interpolation=cv2.INTER_AREA)
        x = self.transform(Image.fromarray(rgb)).unsqueeze(0).to(self.device)
        views = torch.cat((x, x.flip(3)))
        e = F.normalize(self.model(views).float(), dim=1)
        return F.normalize(e.sum(0), dim=0).cpu().numpy()