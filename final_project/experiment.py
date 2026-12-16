from test import Test
import numpy as np
import math
lab=Test()
m=lab.model
with np.load('demo_data/reference.npz') as ref:
    for key, arr in [('image_embeddings',lab.images),('text_embeddings',lab.texts)]:
        print(key, float(abs(arr-ref[key]).max()))
p=lab.root/'demo_data'/lab.gallery[7]['image']
x=m.preprocess_image(p)
enc=m.image_encoder
patch=enc.patchify
try:
    enc.patchify=lambda a:a.reshape(a.shape[0],49,3072)
    bad=enc(x)
finally:
    enc.patchify=patch
q=m.encode_text('a giant panda')
for feat in [lab.images[7:8],bad]:
    print('panda',float((feat@q.T)[0,0]),'top caption',lab.gallery[int(m.rank((feat@lab.texts.T)[0])[0])]['headline'])
print('max difference',float(abs(bad-lab.images[7]).max()))
a=np.array([[1.,0.],[0.,1.]])
b=np.array([[1.,0.],[0.6,0.8]])
scale=float(np.exp(m.weights['logit_scale']))
expected=sum(math.log1p(math.exp(scale*d)) for d in [-.4,-.8,-1.,-.2])/4
assert math.isclose(m.contrastive_loss(a,b),expected,abs_tol=1e-12)
print('asymmetric example PASS')
