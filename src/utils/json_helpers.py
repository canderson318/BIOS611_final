import numpy as np

clean_key = lambda k: k.item() if isinstance(k, np.generic) else k   # numpy keys also break json

def clean_dict(o, nd=2):
    if isinstance(o, dict):                 return {clean_key(k): clean_dict(v, nd) for k, v in o.items()}
    if isinstance(o, (list, tuple)):        return [clean_dict(v, nd) for v in o]
    if isinstance(o, np.ndarray):           return clean_dict(o.tolist(), nd)
    if isinstance(o, (float, np.floating)): return round(float(o), nd)
    if isinstance(o, (int, np.integer)):    return int(o)
    if isinstance(o, np.bool_):             return bool(o)
    return o
