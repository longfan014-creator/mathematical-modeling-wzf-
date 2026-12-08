"""Read every numeric cell explicitly; preserve timestamps and input hashes."""
from pathlib import Path
import numpy as np
import pandas as pd
import json, hashlib
from .paths import ROOT, DATA, RESULTS
ATT=DATA
def read_data():
    one=pd.read_excel(ATT/'附件1.xlsx',header=None)
    assert one.shape==(145,4)
    a=one.iloc[1:,1:].to_numpy(float)
    arrays={}
    for key,file,sheet in [('load','附件2.xlsx',0),('pv','附件2.xlsx',1),('price','附件4.xlsx',0)]:
        f=pd.read_excel(ATT/file,sheet_name=sheet,header=None)
        assert f.shape==(366,145)
        dates=pd.to_datetime(f.iloc[1:,0])
        assert np.array_equal(dates.to_numpy(),pd.date_range('2025-01-01','2025-12-31').to_numpy())
        arrays[key]=f.iloc[1:,1:].to_numpy(float)
    f=pd.read_excel(ATT/'附件3.xlsx',header=None)
    assert f.shape==(1461,26)
    dates=pd.to_datetime(f.iloc[1:,0].ffill())
    assert np.array_equal(dates.to_numpy()[::4],pd.date_range('2025-01-01','2025-12-31').to_numpy())
    assert f.iloc[1:,1].tolist()==['0:00','6:00','12:00','18:00']*365
    arrays['forecast']=f.iloc[1:,2:].to_numpy(float).reshape(365,4,24)
    arrays['one']=a
    for key,v in arrays.items():
        assert np.isfinite(v).all(),key
        assert (v>=0).all(),key
    return arrays

