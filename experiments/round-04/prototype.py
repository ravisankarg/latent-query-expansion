"""Train the primary experiment on a local document matrix. Research use only."""
import sys,tempfile,subprocess
from pathlib import Path
import bank,synthetic,extract,learning
from policy import *
from dictionary import build

def train_index(documents,destination):
    """Use a fresh directory for all intermediate files. Pass float32 unit rows."""
    X=np.asarray(documents,dtype='float32',order='C')
    if X.ndim!=2 or X.shape[1]!=384 or len(X)<1200 or not np.allclose(np.linalg.norm(X,axis=1),1.,atol=1e-5):
        raise ValueError('This demo expects a unit-normalized matrix of at least 1200 document vectors of width 384.')
    dest=Path(destination).resolve()
    if dest.exists() or dest.suffix!='.npz':raise ValueError('Choose a new .npz path.')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for path in ['corpus','models','features','pairs']:(root/path).mkdir()
        np.save(root/'corpus'/'local.npy',X)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'fit',str(dest)],cwd=tmp,check=True)

def _fit(output):
    build();task=('local',0); name='local_0'
    m,receipt=bank.task(task)
    Path('banks.json').write_text(json.dumps({m:receipt}))
    m,receipt=synthetic.worker(task)
    Path('corruption.json').write_text(json.dumps({m:receipt}))
    Path('features.json').write_text(json.dumps(extract.run(task)))
    m,receipt=learning.learn(task)
    Path('learned.json').write_text(json.dumps({m:receipt}))
    export(name,np.load('corpus/local.npy'),output)
def export(name,X,dest):
    state=model(name);p=checkpoint(name)
    np.savez_compressed(dest,X=X,**state,w=p['w_mask'],tau=p['tau_mask'])

class Retriever:
    def __init__(self,archive):
        with np.load(archive,allow_pickle=False) as f:
            self.gallery=Gallery(f['X'],f)
            self.w=f['w']; self.tau=float(f['tau'])
    def expand(self,query):
        q=np.asarray(query,dtype='float32')
        if q.shape!=(384,) or not np.isfinite(q).all() or np.linalg.norm(q)<1e-8:
            raise ValueError('Use a nonzero, finite query vector of length 384.')
        I,F,_,z,_=self.gallery.extract(q)
        a,b,g,_=ordering(F,self.w)
        r,v,_=apply_plan(self.gallery.X,z,I,-1,(a,b,int(g[0]>self.tau)),{})
        return v,r
if __name__=='__main__' and len(sys.argv)==3 and sys.argv[1]=='fit':
    _fit(sys.argv[2])
