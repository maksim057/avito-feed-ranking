"""Нормирование оценок внутри ленты и объединение прогнозов для бинарной релевантности."""
import numpy as np


def cut_by_count(counts):
    return np.r_[0, np.cumsum(counts)]


def metric(y,s,counts):
    cut=cut_by_count(counts)
    disc=1/np.log2(np.arange(counts.max())+2)
    ideal=np.r_[0.,np.cumsum(disc)]
    output=np.ones(len(counts))
    for i,(a,b) in enumerate(zip(cut[:-1],cut[1:])):
        clicked=y[a:b]
        if clicked.any():
            order=np.argsort(-s[a:b], kind="stable")
            output[i]=clicked[order] @ disc[:b-a]/ideal[int(clicked.sum())]
    return output


def scale(score,counts,*,clip=True):
    out=np.empty(len(score),dtype='float32')
    edges=cut_by_count(counts)
    for a,b in zip(edges[:-1],edges[1:]):
        values=score[a:b]
        out[a:b]=(values-values.mean(dtype='float64'))/max(values.std(dtype='float64'),1e-8)
    return out.clip(-5,5,out=out) if clip else out


def mix(scores,weights):
    attention,cross = weights
    return (1-attention-cross)*scores[0]+attention*scores[1]+cross*scores[2]
