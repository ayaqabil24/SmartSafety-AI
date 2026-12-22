"""Augmentation facultative, avant normalisation, exclusivement sur train."""
import cv2
import numpy as np

def augment(image, boxes, split, rng):
    if split!="train":
        return image, boxes
    scale=rng.uniform(.90,1.)
    flip=rng.random()<.5
    gain=rng.uniform(.90,1.10)
    offset=rng.uniform(-14,14)
    pixels=np.clip((image.astype(np.float32)-128)*gain+128+offset,0,255).astype(np.uint8)
    h,w=image.shape[:2]
    transform=cv2.getRotationMatrix2D(((w-1)/2,(h-1)/2),0,scale)
    out=cv2.warpAffine(pixels,transform,(w,h),borderValue=(114,114,114))
    result=[]
    for k,x,y,bw,bh in boxes:
        x=.5+scale*(x-.5)
        result.append([k,1-x if flip else x,.5+scale*(y-.5),bw*scale,bh*scale])
    return (cv2.flip(out,1) if flip else out),result
