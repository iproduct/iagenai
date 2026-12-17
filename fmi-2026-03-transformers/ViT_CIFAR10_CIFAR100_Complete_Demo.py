# %% [markdown]
# # Vision Transformer: CIFAR-10 / CIFAR-100
# Complete supervised training from scratch in PyTorch. Select either dataset below. Use a GPU runtime in Colab or Jupyter. Install compatible PyTorch/torchvision builds plus matplotlib, pandas, scikit-learn and seaborn if needed. Dataset download requires internet. No pretrained weights are used. The test set is reserved for final evaluation; the best checkpoint is selected using validation accuracy.

# %%
import random, time, json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay

DATASET = 'CIFAR10'  # change to 'CIFAR100'
EPOCHS = 30
BATCH_SIZE = 128
LR = 3e-4
SEED = 42
NUM_WORKERS = 2  # set to 0 if notebook multiprocessing fails
assert DATASET in ('CIFAR10', 'CIFAR100')
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
out = Path('vit_runs') / DATASET
out.mkdir(parents=True, exist_ok=True)
print(device, out)

# %% [markdown]
# ## Data preparation
# Use a stratified 45,000/5,000 training/validation split. Apply augmentation only to training images. The official 10,000-image test set is untouched until final evaluation.

# %%
Dataset = getattr(datasets, DATASET)
mean, std = ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)) if DATASET == 'CIFAR10' else ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
train_tf = transforms.Compose([transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor(), transforms.Normalize(mean, std)])
eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
base = Dataset('./data', train=True, download=True, transform=eval_tf)
aug = Dataset('./data', train=True, download=False, transform=train_tf)
test = Dataset('./data', train=False, download=True, transform=eval_tf)
classes = base.classes
train_idx, val_idx = train_test_split(np.arange(len(base)), test_size=5000, random_state=SEED, stratify=base.targets)
kwargs = dict(batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, pin_memory=device.type=='cuda')
train_loader = DataLoader(Subset(aug, train_idx), shuffle=True, generator=torch.Generator().manual_seed(SEED), **kwargs)
val_loader = DataLoader(Subset(base, val_idx), shuffle=False, **kwargs)
test_loader = DataLoader(test, shuffle=False, **kwargs)
print(len(train_idx), len(val_idx), len(test), len(classes))

def display_image(x):
    return (x.cpu()*torch.tensor(std)[:,None,None]+torch.tensor(mean)[:,None,None]).clamp(0,1).permute(1,2,0)
fig, axes = plt.subplots(2, 5, figsize=(12,5))
for ax, idx in zip(axes.flat, train_idx[:10]):
    x,y = base[int(idx)]; ax.imshow(display_image(x)); ax.set_title(classes[y]); ax.axis('off')
fig.tight_layout(); fig.savefig(out/'dataset_examples.png', dpi=150); plt.show()

# %% [markdown]
# ## ViT architecture
# 32×32 RGB → 64 patches of 4×4 → 64 vectors of dimension 192 → prepend CLS → add learned positions → six pre-LN encoder blocks → final CLS normalization → 10 or 100 logits. CrossEntropyLoss consumes raw logits.

# %%
class VisionTransformer(nn.Module):
    def __init__(self, image_size=32, patch_size=4, embed_dim=192, num_heads=6, num_layers=6, num_classes=10, dropout=0.1):
        super().__init__()
        assert image_size % patch_size == 0 and embed_dim % num_heads == 0
        n = (image_size // patch_size)**2
        self.patch_embedding = nn.Conv2d(3, embed_dim, patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1,1,embed_dim))
        self.pos_embedding = nn.Parameter(torch.zeros(1,n+1,embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, dim_feedforward=4*embed_dim, dropout=dropout, activation='gelu', batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers, enable_nested_tensor=False)
        # Encoder clones start identical; independently initialize matrix weights.
        for block in self.encoder.layers:
            for param in block.parameters():
                if param.ndim > 1: nn.init.xavier_uniform_(param)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim,num_classes)
    def forward(self,x):
        x = self.patch_embedding(x).flatten(2).transpose(1,2)
        x = torch.cat([self.cls_token.expand(x.size(0),-1,-1),x],dim=1)
        x = self.dropout(x+self.pos_embedding)
        x = self.encoder(x)
        return self.head(self.norm(x[:,0]))

config = dict(image_size=32, patch_size=4, embed_dim=192, num_heads=6, num_layers=6, num_classes=len(classes), dropout=0.1)
model = VisionTransformer(**config).to(device)
print('Trainable parameters:', sum(p.numel() for p in model.parameters() if p.requires_grad))
print('Position shape:', model.pos_embedding.shape)
model.eval()
with torch.no_grad(): print('Logits:', model(torch.randn(2,3,32,32,device=device)).shape)

# %% [markdown]
# ## Training and validation
# AdamW, cosine learning-rate schedule with a short warmup, gradient clipping. Loss is averaged over samples; accuracy is the fraction of correct predictions. Save the best validation checkpoint and the final weights separately.

# %%
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
warmup = min(5, max(1,EPOCHS//5))
def lr_factor(epoch):
    if epoch < warmup: return (epoch+1)/warmup
    return 0.5*(1+np.cos(np.pi*(epoch-warmup)/max(1,EPOCHS-warmup)))
scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

def run_epoch(model, loader, training=False, collect=False):
    model.train(training)
    loss_sum = correct = top5 = count = 0
    ys, preds = [], []
    with torch.set_grad_enabled(training):
        for x,y in loader:
            x,y = x.to(device),y.to(device)
            if training: optimizer.zero_grad(set_to_none=True)
            logits = model(x); loss = criterion(logits,y)
            if training:
                loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),1.0); optimizer.step()
            pred = logits.argmax(1)
            count += y.size(0); loss_sum += loss.item()*y.size(0)
            correct += (pred==y).sum().item()
            top5 += (logits.topk(5,dim=1).indices==y[:,None]).any(1).sum().item()
            if collect: ys.extend(y.cpu().tolist()); preds.extend(pred.cpu().tolist())
    return dict(loss=loss_sum/count, accuracy=correct/count, top5=top5/count), ys, preds

history=[]; best=-1.0
for epoch in range(EPOCHS):
    start=time.perf_counter(); lr=optimizer.param_groups[0]['lr']
    tr,_,_=run_epoch(model,train_loader,True)
    va,_,_=run_epoch(model,val_loader)
    scheduler.step()
    row=dict(epoch=epoch+1, lr=lr, seconds=time.perf_counter()-start, **{'train_'+k:v for k,v in tr.items()}, **{'val_'+k:v for k,v in va.items()})
    history.append(row); pd.DataFrame(history).to_csv(out/'history.csv',index=False)
    if va['accuracy']>best:
        best=va['accuracy']
        torch.save(dict(model_state=model.state_dict(), config=config, classes=classes, mean=mean, std=std, epoch=epoch+1, val_accuracy=best),out/'best_checkpoint.pt')
    print(f"Epoch {epoch+1:02d}/{EPOCHS} | train loss {tr['loss']:.4f}, acc {tr['accuracy']:.2%} | val loss {va['loss']:.4f}, acc {va['accuracy']:.2%}")
torch.save(model.state_dict(),out/'last_weights.pt')
print('Best validation accuracy:',best)

# %% [markdown]
# ## Learning curves
# Charts use measured epoch history, not simulated results.

# %%
df=pd.read_csv(out/'history.csv')
for metric, ylabel in [('loss','Cross-entropy'),('accuracy','Top-1 accuracy'),('top5','Top-5 accuracy')]:
    fig,ax=plt.subplots(figsize=(8,4))
    for split in ['train','val']: ax.plot(df.epoch,df[f'{split}_{metric}'],label=split)
    ax.set(xlabel='Epoch',ylabel=ylabel,title=f'{DATASET}: {ylabel}'); ax.legend(); ax.grid(alpha=.25)
    fig.tight_layout(); fig.savefig(out/f'{metric}_curve.png',dpi=150); plt.show()
fig,ax=plt.subplots(); ax.plot(df.epoch,df.lr); ax.set(xlabel='Epoch',ylabel='Learning rate'); fig.tight_layout(); fig.savefig(out/'lr_curve.png',dpi=150); plt.show()

# %% [markdown]
# ## Final test evaluation and checkpoint reload
# Load the best validation model, evaluate on the official test set, and calculate precision, recall, F1, top-1 and top-5 accuracy. Save all metrics and plots.

# %%
checkpoint=torch.load(out/'best_checkpoint.pt',map_location=device,weights_only=True)
best_model=VisionTransformer(**checkpoint['config']).to(device)
best_model.load_state_dict(checkpoint['model_state'])
best_model.eval()
metrics,y_true,y_pred=run_epoch(best_model,test_loader,collect=True)
report=classification_report(y_true,y_pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)
metrics.update(macro_precision=report['macro avg']['precision'],macro_recall=report['macro avg']['recall'],macro_f1=report['macro avg']['f1-score'],weighted_f1=report['weighted avg']['f1-score'])
print(json.dumps(metrics,indent=2))
(out/'test_metrics.json').write_text(json.dumps(metrics,indent=2))
pd.DataFrame(report).T.to_csv(out/'classification_report.csv')
torch.save(best_model.state_dict(),out/'best_weights.pt')
cm=confusion_matrix(y_true,y_pred,labels=list(range(len(classes))))
np.save(out/'confusion_matrix.npy',cm)
fig,ax=plt.subplots(figsize=(10,9) if len(classes)==10 else (16,14))
ConfusionMatrixDisplay(cm,display_labels=classes if len(classes)==10 else np.arange(len(classes))).plot(ax=ax,include_values=len(classes)==10,xticks_rotation=90,cmap='Blues')
if len(classes)==100:
    ax.set_xticks(np.arange(0,100,5)); ax.set_yticks(np.arange(0,100,5))
ax.set_title(DATASET+' test confusion matrix'); fig.tight_layout(); fig.savefig(out/'confusion_matrix.png',dpi=150); plt.show()
per_class=pd.DataFrame(report).T.loc[classes].sort_values('f1-score')
fig,ax=plt.subplots(figsize=(10,max(4,len(classes)*.19)))
per_class['f1-score'].plot.barh(ax=ax); ax.set(xlim=(0,1),xlabel='F1 score',title='Test F1 by class'); fig.tight_layout(); fig.savefig(out/'class_f1.png',dpi=150); plt.show()

# %% [markdown]
# ## Visualize predictions and learned positions
# Green titles indicate correct predictions; red titles indicate errors. Position similarity is computed from the trained checkpoint.

# %%
x,y=next(iter(test_loader))
with torch.inference_mode(): probs=best_model(x[:12].to(device)).softmax(-1).cpu()
conf,pred=probs.max(1)
fig,axes=plt.subplots(3,4,figsize=(13,9))
for i,ax in enumerate(axes.flat):
    ax.imshow(display_image(x[i])); ax.set_title(f'True: {classes[y[i]]}\nPred: {classes[pred[i]]} ({conf[i]:.0%})',color='green' if pred[i]==y[i] else 'red',fontsize=9); ax.axis('off')
fig.tight_layout(); fig.savefig(out/'predictions.png',dpi=150); plt.show()
pos=best_model.pos_embedding.detach().cpu()[0,1:]
pos=nn.functional.normalize(pos,dim=-1)
sim=pos@pos.T
fig,axes=plt.subplots(1,3,figsize=(10,3))
for ax,i in zip(axes,[0,27,63]):
    im=ax.imshow(sim[i].reshape(8,8),vmin=-1,vmax=1,cmap='coolwarm'); ax.set_title(f'Patch {i}'); ax.set_xlabel('Column'); ax.set_ylabel('Row')
fig.colorbar(im,ax=axes.tolist(),shrink=.8); fig.savefig(out/'position_similarity.png',dpi=150,bbox_inches='tight'); plt.show()
print('Saved files:',*[str(f) for f in sorted(out.iterdir())],sep='\n')

# %% [markdown]
# ## Suggested experiments
# Repeat with CIFAR100, compare test metrics and parameter counts, vary patch size (2, 4, 8), compare zero and random positional initialization, and compare learned positions with no positions. Use validation data for tuning; do not repeatedly select models on the test set. For more robust comparisons repeat with several seeds. Thirty epochs is a teaching baseline, not a claim of state-of-the-art accuracy.