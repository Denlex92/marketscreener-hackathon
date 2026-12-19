"""Only trusted, local weights. Neither the engine nor the trading simulator can send orders."""
import sys
import joblib
import numpy as np
from src.common import digest,read,MIN
from src.features.builder import NAMES
from src.extended.models import probability,classify
from src.extended.features import build_features,build_turn_features
from src.extended.fusion import features_from_outputs
from src.extended.aggregate import aggregate_arrays,model_series
from PatternLab.patterns import patterns,NAMES as PN
from team97.features import features,ALL
from team97.vladimir import matrix,base
from hybrid97.policy import CFG
from rdnext.lag import model
from src.models.core import choose
from regime3.policy import regime
from resilience.features import micro
from resilience.train import infer,load


def trusted(path,sha):
    if digest(path)!=sha:
        raise ValueError('Weight checksum: '+path.name)
    return joblib.load(path)


class Bank:
    def __init__(self,project):
        w=project/'work'
        lab=w/'team97'
        rd=w/'rd-next'
        dec=rd/'dec20'
        rel=w/'oot-dec/MarketScreener-Git'
        art=rel/'artifacts'
        m=read(rel/'manifests/model-manifest.json')
        self.original=trusted(art/m['artifact'],m['sha256'])
        self.ext={k:trusted(art/(k+'-v2.joblib'),v['sha256'])
                  for k,v in read(rel/'manifests/extended-models.json')['models'].items()}
        self.pat={k:trusted(rel/'PatternLab/artifacts'/(k+'.joblib'),v)
                  for k,v in read(rel/'PatternLab/locked.json')['artifact_hashes'].items()}
        self.meta=read(w/'adaptive-1m/artifacts/adaptive-model.json')
        self.adapt=trusted(w/'adaptive-1m/artifacts'/self.meta['artifact'],self.meta['sha256'])
        self.tclean=trusted(lab/'turn_clean.joblib',read(lab/'turn_clean.json')['sha256'])
        self.rules=read(project/'outputs/Team97/locked.json')
        self.models={k:model(lab,k) for k in self.rules}
        self.post={k:trusted(rd/(k+'.joblib'),read(project/'outputs/RD-next'/(k+'.json'))['sha256'])
                   for k in ('pilot','shadow17')}
        self.cols=read(lab/'columns.json')
        sys.path.insert(0,str(dec))
        from ms_stack import Stack,design
        from ms_features import build_extra
        if digest(dec/'artifacts/dec20.joblib')!=CFG['stack_hash']:
            raise ValueError('Stack checksum')
        from anna.model import Anna
        self.anna=Anna(w/'anna18')
        if digest(w/'rd-resilience/split.joblib')!='95b51278d8ce671b36a3bc3cbd1ac38f3a8cb31f023c585ced82150d0dce45a0':
            raise ValueError('Split checksum')
        self.split=load(w/'rd-resilience',['split'])
        self.bundles=Stack().bundles
        self.design,self.extra=design,build_extra
        for b in self.bundles:
            assert list(b['meta'].classes_)==[-1,0,1] and len(b['trees'])+len(b['nets'])==20

    def predict(self,a):
        t=int(a[-1,0])
        x=a[-64:,1:]
        i=np.array([63])
        full=features(a[-64:],i)
        v=matrix(base(a[-64:],i),full)
        team=v[:,self.cols['keep']]
        core=full[:,:46]
        direction,event=self.anna.predict(x,[t])
        result=dict(anna=direction[0].tolist(),anna_turn=event[0].tolist())
        for k,(m,names) in self.models.items():
            src,keys=(team,self.cols['names']) if k.startswith('V') else (full,ALL)
            result[k]=m.predict_proba(src[:,[keys.index(n) for n in names]])[0].tolist()
        for k,m in self.post.items():
            result[k]=m.predict_proba(team)[0].tolist()
        z=np.column_stack([v,self.extra(x)])
        for k,b in zip(('stack_turn','stack20'),self.bundles):
            result[k]=b['meta'].predict_proba(self.design(b,z,x[None]))[0].tolist()
        micro_x=micro(a[-64:,:7],i)
        result['mode3']=int(regime(micro_x)[0])
        result['split3']=infer(micro_x,None,self.split)['split'][0].tolist()
        orig=probability(self.original,core)
        result['original']=orig[0].tolist()
        clean=self.ext['direction-1m-no_rd']
        result['original_clean']=probability(clean,core[:,clean['main_indices']])[0].tolist()
        result['adaptive']=self.adapt.predict_proba(core)[0].tolist()
        pf=patterns(x)
        for k,b in self.pat.items():
            m=np.column_stack([core[:,[NAMES.index(n) for n in b['base_features']]],
                               pf[:,[PN.index(n) for n in b['extra_features']]]])
            result['pat_'+k]=int(choose(b['model'].predict_proba(m),b['weight'])[0])
        tx=np.column_stack([build_features(x),build_turn_features(x)])
        turn=probability(self.ext['turn-1m'],tx)
        result['turn']=int(classify('turn-1m',turn,self.ext['turn-1m']['tau'])[0])
        result['turn_clean']=int(classify('turn-1m',probability(self.tclean,tx),self.tclean['tau'])[0])
        higher={}
        for tf,n in [('5m',5),('15m',15),('1h',60)]:
            if len(a)<64*n:
                continue
            h=model_series(aggregate_arrays(a[:,0].astype('int64'),a[:,1:],n),n)
            if len(h['x'])<64 or h['seg'][-1]!=h['seg'][-64]:
                continue
            win=h['x'][-64:]
            f=build_features(win)
            key='direction-'+tf
            b=self.ext[key]
            p=probability(b,f)
            age=(t+MIN-h['ts'][-1]-n*MIN)//MIN
            if age<0 or age>=n:
                continue
            higher[tf]=(p,np.array([age]))
            if age==0:
                result[key]=int(classify(key,p,b['tau'])[0])
                k='turn-'+tf
                b=self.ext[k]
                g=np.column_stack([f,build_turn_features(win)])
                result[k]=int(classify(k,probability(b,g),b['tau'])[0])
        b=self.ext['decision']
        f=features_from_outputs(orig,turn,higher)
        result['decision']=int(classify('decision',probability(b,f),b['tau'])[0])
        return result
