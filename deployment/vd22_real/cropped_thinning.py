"""Exact sparse-mask optimization: zero exterior is unchanged by thinning."""
import numpy as np


def install():
    from crack_trajectory import centerline
    original=centerline.thin_zhang_suen
    if getattr(original,'cropped_exact',False):return
    def cropped(mask,max_iterations=256):
        rows,cols=np.nonzero(mask>0)
        if not len(rows):return original(mask,max_iterations)
        y0,y1=rows.min(),rows.max()+1
        x0,x1=cols.min(),cols.max()+1
        result=np.zeros(mask.shape,dtype=np.uint8)
        result[y0:y1,x0:x1]=original(mask[y0:y1,x0:x1],max_iterations)
        return result
    cropped.cropped_exact=True
    centerline.thin_zhang_suen=cropped
