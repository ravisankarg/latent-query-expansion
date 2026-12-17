"""Frozen DIFF with the same normalization and tie order as before."""
import numpy as np

def diff(q,F,lam=1.0,feedback_limit=0.785398,update_limit=0.261799):
    """NumPy implementation of DIFF using the released code's defaults.
    See https://anonymous.4open.science/r/DIFF/src/retrieve.py and
    https://arxiv.org/abs/2610.29464. q and the rows of F are unit vectors.
    """
    score = np.clip(F @ q, -1, 1)
    residual = F - score[:, None]*q
    norm = np.linalg.norm(residual, axis=1)
    ok = norm > 1e-12
    if not ok.any():
        return q
    unit = (residual / (norm[:,None] + 1e-12)) * ok[:,None]
    distance = np.minimum(norm, np.sin(feedback_limit))*ok
    obs = distance[:,None]*unit
    dev = score.astype('float64') - np.median(score[ok])
    scale = 0.001 + 1.482602 * float(np.median(np.abs(score[ok] - np.median(score[ok]))))
    weight = ok / (1 + np.exp(-np.clip(dev/scale, -4., 4.)))
    center = obs.mean(axis=0)
    strength = center @ center
    noise = np.mean(np.sum((obs-center)**2,axis=1))
    if strength == 0:
        return q
    g = strength / (strength + noise/len(F)) * weight[ok].mean()
    w = np.sqrt(g*weight)
    gram = np.clip(unit @ unit.T, -1., 1.)
    rhs = w*distance
    coef = w*np.linalg.solve(lam*np.eye(len(F)) + gram*np.outer(w,w), rhs)
    delta = coef @ unit
    delta -= (delta @ q)*q
    mag = np.linalg.norm(delta)
    if mag <= 1e-12:
        return q
    step = min(g*update_limit, mag)
    adjusted = np.cos(step)*q + np.sin(step)*delta/(mag+1e-12)
    return (adjusted/np.linalg.norm(adjusted)).astype('float32')


def top(s,k=15):
    return np.argsort(-s,kind='stable')[:k]
def unit(x):
    return x/np.linalg.norm(x[None],axis=1,keepdims=True)[0,0]
