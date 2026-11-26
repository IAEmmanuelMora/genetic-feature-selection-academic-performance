#!/usr/bin/env python3
"""Estudio de caso de selección genética de características, UCI Student Performance.

Reproducible sobre student-por.csv y student-mat.csv. No contiene resultados precomputados.
Usar:
  python experimento_jmshh.py --dataset datos/student-por.csv --modo rapido --salida prueba
  python experimento_jmshh.py --dataset datos/student-por.csv --modo completo --salida resultados_por
  python experimento_jmshh.py --demo-sintetica --modo rapido --salida PRUEBA_SINTETICA

IMPORTANTE: la demo sintética SOLO comprueba la implementación, no es investigación educativa.
"""
from __future__ import annotations
import argparse
from tqdm.auto import tqdm
import hashlib
import io
import json
import platform
import random
import time
import urllib.request
import zipfile
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE, SelectKBest, mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder

SEED = 2026


class ColumnPicker(BaseEstimator, TransformerMixin):
    """Selecciona variables ORIGINALES antes de codificar categóricas."""
    def __init__(self, columns):
        self.columns = columns
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X.loc[:, list(self.columns)].copy()


class FeatureRanker(BaseEstimator, TransformerMixin):
    """Ranking con codificación ordinal solo para el selector; dentro de cada fold."""
    def __init__(self, n_keep=10, method='kbest'):
        self.n_keep, self.method = n_keep, method
    def fit(self, X, y):
        numeric = list(X.select_dtypes(include=np.number).columns)
        categ = [c for c in X.columns if c not in numeric]
        prep = ColumnTransformer([
            ('num', SimpleImputer(strategy='median'), numeric),
            ('cat', Pipeline([('imp', SimpleImputer(strategy='most_frequent')),
                              ('ord', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1))]), categ)
        ])
        matrix = prep.fit_transform(X)
        ordered_cols = numeric + categ
        if self.method == 'kbest':
            discrete = np.asarray([False] * len(numeric) + [True] * len(categ))
            fn = lambda a,b: mutual_info_classif(a,b,discrete_features=discrete,random_state=SEED)
            selector = SelectKBest(score_func=fn, k=min(self.n_keep,len(ordered_cols)))
        elif self.method == 'rfe':
            selector = RFE(estimator=RandomForestClassifier(n_estimators=20, min_samples_leaf=2,
                                                           class_weight='balanced',random_state=SEED,n_jobs=1),
                           n_features_to_select=min(self.n_keep,len(ordered_cols)),step=0.25)
        else:
            raise ValueError('Selector no reconocido')
        selector.fit(matrix,y)
        self.chosen_ = tuple(c for c, chosen in zip(ordered_cols,selector.get_support()) if chosen)
        return self
    def transform(self, X):
        return X.loc[:,list(self.chosen_)].copy()


def preprocessing():
    return ColumnTransformer([
        ('numeric',SimpleImputer(strategy='median'),make_column_selector(dtype_include=np.number)),
        ('categoric',Pipeline([('imp',SimpleImputer(strategy='most_frequent')),
                               ('oh',OneHotEncoder(handle_unknown='ignore'))]),
         make_column_selector(dtype_exclude=np.number)),
    ])


def rf(n_trees):
    return RandomForestClassifier(n_estimators=n_trees,min_samples_leaf=2,
                                  class_weight='balanced',random_state=SEED,n_jobs=1)


def classifier(n_trees, columns=None):
    steps=[]
    if columns is not None:
        steps.append(('subset',ColumnPicker(tuple(columns))))
    steps.extend([('prep',preprocessing()),('model',rf(n_trees))])
    return Pipeline(steps)


def filter_classifier(method,k,n_trees):
    return Pipeline([('rank',FeatureRanker(n_keep=k,method=method)),
                     ('prep',preprocessing()),('model',rf(n_trees))])


def eval_metrics(y_true,y_pred):
    return {'f1_macro':float(f1_score(y_true,y_pred,average='macro',zero_division=0)),
            'recall_reprobacion':float(recall_score(y_true,y_pred,pos_label=0,zero_division=0)),
            'precision_reprobacion':float(precision_score(y_true,y_pred,pos_label=0,zero_division=0)),
            'exactitud_balanceada':float(balanced_accuracy_score(y_true,y_pred))}


def jaccard(a,b):
    aa,bb=set(a),set(b)
    return len(aa&bb)/len(aa|bb) if aa|bb else 1.


def mask_cols(mask,columns):
    return tuple(c for c,bit in zip(columns,mask) if bit)


def make_fitness(X,y,columns,cv,lam,n_trees):
    cache={}; stats={'unicas':0}
    def fitness(mask):
        mask=tuple(int(v) for v in mask)
        if mask not in cache:
            kept=mask_cols(mask,columns)
            if not kept: value=-1.
            else:
                score=cross_val_score(classifier(n_trees,kept),X,y,
                                      scoring='f1_macro',cv=cv,n_jobs=1).mean()
                value=float(score-lam*len(kept)/len(columns))
            cache[mask]=value
            stats['unicas']+=1
        return cache[mask]
    return fitness,stats


def genetic_search(X,y,columns,cv,lam,seed,population,generations,n_trees):
    rng=random.Random(seed); n=len(columns)
    fitness,stats=make_fitness(X,y,columns,cv,lam,n_trees)
    def rand_mask():
        mask=[rng.randint(0,1) for _ in range(n)]
        if not any(mask): mask[rng.randrange(n)]=1
        return tuple(mask)
    pop=[rand_mask() for _ in range(population)]
    history=[]
    for generation in tqdm(range(generations), desc=f"AG λ={lam:g} · semilla={seed}", unit="gen", leave=False, position=1, dynamic_ncols=True):
        for p in pop: fitness(p)
        elite=sorted(pop,key=fitness,reverse=True)[:min(2,population)]
        children=[]
        def tournament():
            return max(rng.choices(pop,k=3),key=fitness)
        while len(children)<population-len(elite):
            a,b=tournament(),tournament()
            aa,bb=list(a),list(b)
            if rng.random()<0.8:
                for k in range(n):
                    if rng.random()<0.5:aa[k],bb[k]=bb[k],aa[k]
            for child in (aa,bb):
                for k in range(n):
                    if rng.random()<1/n: child[k]=1-child[k]
                if not any(child):child[rng.randrange(n)]=1
                children.append(tuple(child))
                if len(children)>=population-len(elite):break
        pop=elite+children
        for p in pop: fitness(p)
        history.append({'generacion':generation+1,'mejor_fitness':max(fitness(p) for p in pop)})
    best=max(pop,key=fitness)
    return mask_cols(best,columns),float(fitness(best)),stats['unicas'],history


def random_search(X,y,columns,cv,lam,seed,unique_budget,n_trees):
    rng=np.random.default_rng(seed)
    fitness,stats=make_fitness(X,y,columns,cv,lam,n_trees)
    best=None; best_score=-np.inf
    with tqdm(total=unique_budget, desc=f"Aleatoria λ={lam:g} · semilla={seed}", unit="eval", leave=False, position=1, dynamic_ncols=True) as barra:
      while stats['unicas']<unique_budget:
        antes=stats['unicas']
        mask=tuple(int(x) for x in rng.integers(0,2,len(columns)))
        if not any(mask):continue
        v=fitness(mask)
        if v>best_score:best,best_score=mask,v
        barra.update(stats['unicas']-antes)
    return mask_cols(best,columns),float(best_score)


def choose_k(method, X,y,cv,k_grid,n_trees):
    options=[]
    for k in k_grid:
        cv_f1=cross_val_score(filter_classifier(method,k,n_trees),X,y,
                              scoring='f1_macro',cv=cv,n_jobs=1).mean()
        options.append((float(cv_f1),k))
    return sorted(options,key=lambda x:(-x[0],x[1]))[0][1]


def synthetic_csv(dest):
    """Datos ficticios: solo para comprobar el flujo, nunca para las tablas del artículo."""
    rng=np.random.default_rng(SEED);n=160
    df=pd.DataFrame({'school':rng.choice(['GP','MS'],n),
                     'sex':rng.choice(['F','M'],n),
                     'age':rng.integers(15,20,n),
                     'Medu':rng.integers(0,5,n),
                     'Fedu':rng.integers(0,5,n),
                     'Mjob':rng.choice(['teacher','other','health','services'],n),
                     'studytime':rng.integers(1,5,n),
                     'failures':rng.choice([0,0,0,1,2],n),
                     'famsup':rng.choice(['yes','no'],n),
                     'internet':rng.choice(['yes','no'],n),
                     'absences':rng.integers(0,25,n)})
    score=8+df.studytime*1.4-df.failures*2.1-df.absences*.07+rng.normal(0,3,n)
    df['G1']=np.clip(np.round(score),0,20).astype(int)
    df['G2']=np.clip(np.round(score+0.6),0,20).astype(int)
    df['G3']=np.clip(np.round(score+rng.normal(0,1,n)),0,20).astype(int)
    dest.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(dest,sep=';',index=False)


def retrieve_originals(dest):
    """Descarga opcional en un equipo CON acceso HTTP; archivos UCI CC BY 4.0."""
    url='https://archive.ics.uci.edu/static/public/320/student%2Bperformance.zip'
    dest.mkdir(parents=True,exist_ok=True)
    try:
        with urllib.request.urlopen(url,timeout=30) as res:
            raw=res.read()
        with zipfile.ZipFile(io.BytesIO(raw)) as zouter:
            files={n:zouter.read(n) for n in zouter.namelist()}
        if any(k.endswith('student.zip') for k in files):
            nested=next(v for k,v in files.items() if k.endswith('student.zip'))
            with zipfile.ZipFile(io.BytesIO(nested)) as zipf:
                files.update({n:zipf.read(n) for n in zipf.namelist()})
        saved=[]
        for name in ('student-por.csv','student-mat.csv'):
            match=next((v for k,v in files.items() if k.endswith(name)),None)
            if match is None:raise RuntimeError(f'No se encontró {name} en el archivo UCI')
            (dest/name).write_bytes(match);saved.append(str(dest/name))
        print('Descargados:',*saved,sep='\n')
    except Exception as exc:
        raise SystemExit('No pudo descargarse el dataset UCI. Descárgalo manualmente de '
                         'https://archive.ics.uci.edu/dataset/320/student+performance y '
                         f'coloca ambos CSV en datos/. Detalle: {exc}')


def run(args):
    out=Path(args.salida);out.mkdir(parents=True,exist_ok=True)
    if args.descargar:
        retrieve_originals(Path('datos'));return
    path=Path(args.dataset)
    if args.demo_sintetica:
        path=out/'DEMO_NO_USAR_EN_ARTICULO.csv';synthetic_csv(path)
    if not path.is_file():
        raise SystemExit(f'No existe {path}. Se requieren los CSV REALES de UCI. '
                         'Usa --descargar con internet o copia los archivos a datos/.')
    data=path.read_bytes()
    df=pd.read_csv(path,sep=';')
    if 'G3' not in df:raise ValueError('La columna de calificación G3 no existe')
    if not args.demo_sintetica and (df.shape[0],df.shape[1]) not in [(649,33),(395,33)]:
        raise ValueError('Dimensiones inesperadas: verificar archivos originales (649/395 filas y 33 columnas).')
    y=(df.G3>=10).astype(int)
    X=df.drop(columns=['G3','G1','G2']) if args.escenario=='A' else df.drop(columns=['G3'])
    cols=list(X.columns)
    Xdev,Xtest,ydev,ytest=train_test_split(X,y,train_size=.8,stratify=y,random_state=SEED)
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    quick=args.modo=='rapido'
    trees=18 if quick else 50
    pop_n=6 if quick else 12
    gens=2 if quick else 10
    runs=1 if quick else 8
    lambdas=[0.05] if quick else [0.0,0.05]
    k_grid=[3,5] if quick else [5,10,15,20,25]
    metrics=[]; masks=[]; histories=[]; matrices=[]
    def final_eval(method,selected,seed,elapsed,fit=np.nan,lam=None,unique=None):
        start=time.perf_counter()
        chosen=tuple(selected) if selected is not None else None
        pipe=classifier(trees,chosen)
        pipe.fit(Xdev,ydev)
        pred=pipe.predict(Xtest)
        row={'asignatura':path.stem,'escenario':args.escenario,'metodo':method,
             'semilla':int(seed),'lambda':lam,'n_caracteristicas':len(chosen) if chosen is not None else len(cols),
             'reduccion_pct':100*(1-(len(chosen)/len(cols) if chosen is not None else 1)),
             'tiempo_busqueda_s':float(elapsed),'tiempo_ajuste_final_s':float(time.perf_counter()-start),
             'fitness_cv':fit,'evaluaciones_unicas':unique,**eval_metrics(ytest,pred)}
        metrics.append(row)
        masks.append({'metodo':method,'semilla':seed,'lambda':lam,
                      'caracteristicas':';'.join(chosen if chosen is not None else cols)})
        matrices.append({'metodo':method,'semilla':seed,'lambda':lam,
                         'matriz_confusion_0_1':confusion_matrix(ytest,pred,labels=[0,1]).tolist()})
    def flush():
        pd.DataFrame(metrics).to_csv(out/'metricas_prueba.csv',index=False)
        pd.DataFrame(masks).to_csv(out/'mascaras.csv',index=False)
        pd.DataFrame(histories).to_csv(out/'convergencia.csv',index=False)
        (out/'matrices_confusion.json').write_text(json.dumps(matrices,indent=2,ensure_ascii=False),encoding='utf8')
    tqdm.write('Etapa 1/3: modelo base con todas las variables...')
    final_eval('Todas',None,SEED,0.)
    for meth in tqdm(('kbest','rfe'), desc='Etapa 2/3: selectores convencionales', unit='método', dynamic_ncols=True):
        tic=time.perf_counter()
        k=choose_k(meth,Xdev,ydev,cv,k_grid,trees)
        clf=filter_classifier(meth,k,trees)
        clf.fit(Xdev,ydev)
        chosen=clf.named_steps['rank'].chosen_
        final_eval('SelectKBest' if meth=='kbest' else 'RFE',chosen,SEED,time.perf_counter()-tic)
    flush()
    with tqdm(total=len(lambdas)*runs, desc="Etapa 3/3: AG + aleatoria", unit="repetición", position=0, dynamic_ncols=True) as progreso:
      for lam in lambdas:
        for i in range(runs):
            seed=SEED+i
            tic=time.perf_counter()
            chosen,fit,budget,curve=genetic_search(Xdev,ydev,cols,cv,lam,seed,pop_n,gens,trees)
            final_eval(f'AG_lambda_{lam:g}',chosen,seed,time.perf_counter()-tic,fit,lam,budget)
            histories.extend([dict(v,semilla=seed,lambda_val=lam) for v in curve])
            tic=time.perf_counter()
            rand_chosen,rand_fit=random_search(Xdev,ydev,cols,cv,lam,seed,budget,trees)
            final_eval(f'Aleatoria_lambda_{lam:g}',rand_chosen,seed,time.perf_counter()-tic,rand_fit,lam,budget)
            flush()
            progreso.update(1)
            progreso.set_postfix_str(f'λ={lam:g}, semilla={seed}, eval. AG={budget}')
    metric_df=pd.DataFrame(metrics)
    summary=metric_df.groupby('metodo',as_index=False).agg(
        f1_media=('f1_macro','mean'),f1_sd=('f1_macro','std'),
        recall_reprobacion=('recall_reprobacion','mean'),
        exactitud_balanceada=('exactitud_balanceada','mean'),
        variables_medias=('n_caracteristicas','mean'),
        reduccion_media_pct=('reduccion_pct','mean'),
        tiempo_busqueda_medio_s=('tiempo_busqueda_s','mean'),n=('semilla','size'))
    summary.to_csv(out/'tabla_resumen.csv',index=False)
    stab=[];freq=[]
    for method,g in pd.DataFrame(masks).groupby('metodo'):
        selections=[set(str(x).split(';')) for x in g.caracteristicas]
        comps=[jaccard(a,b) for a,b in combinations(selections,2)]
        stab.append({'metodo':method,'jaccard_medio':float(np.mean(comps)) if comps else np.nan,'pares':len(comps)})
        for c in cols:
            freq.append({'metodo':method,'caracteristica':c,'frecuencia':float(np.mean([c in s for s in selections]))})
    pd.DataFrame(stab).to_csv(out/'estabilidad.csv',index=False)
    pd.DataFrame(freq).to_csv(out/'frecuencia_seleccion.csv',index=False)
    if histories:
        fig,ax=plt.subplots(figsize=(7.5,4.2))
        for lam,g in pd.DataFrame(histories).groupby('lambda_val'):
            curve=g.groupby('generacion').mejor_fitness.mean()
            ax.plot(curve.index,curve.values,marker='o',markersize=2.5,label=f'λ={lam:g}')
        ax.set(xlabel='Generación',ylabel='Mejor aptitud media',title='Evolución de la función de aptitud')
        ax.legend();fig.tight_layout();fig.savefig(out/'convergencia.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.5,4.2))
    for _,g in summary.iterrows():
        ax.scatter(g.variables_medias,g.f1_media,s=50)
        ax.annotate(g.metodo,(g.variables_medias,g.f1_media),xytext=(4,4),textcoords='offset points',fontsize=7)
    ax.set(xlabel='Número medio de características originales',ylabel='F1-macro en prueba',title='Compromiso entre variables y desempeño')
    fig.tight_layout();fig.savefig(out/'comparacion.png',dpi=300);plt.close(fig)
    manifest={'tipo':'DIAGNOSTICO SINTETICO - NO CITABLE' if args.demo_sintetica else 'DATOS ORIGINALES UCI',
              'fuente':str(path),'sha256':hashlib.sha256(data).hexdigest(),
              'filas':len(df),'columnas_totales':len(df.columns),
              'n_desarrollo':len(Xdev),'n_prueba':len(Xtest),
              'distribucion_total':{str(k):int(v) for k,v in y.value_counts().sort_index().items()},
              'distribucion_desarrollo':{str(k):int(v) for k,v in ydev.value_counts().sort_index().items()},
              'distribucion_prueba':{str(k):int(v) for k,v in ytest.value_counts().sort_index().items()},
              'caracteristicas_candidatas':cols,'semilla_division':SEED,
              'semillas':list(range(SEED,SEED+runs)),
              'validacion_interna':'StratifiedKFold(3, shuffle=True, random_state=2026)',
              'poblacion':pop_n,'generaciones':gens,'lambda':lambdas,
              'algoritmo':'AG binario / torneo 3 / cruce uniforme p=0.8 / mutacion p=1/n / 2 elite',
              'arboles_rf':trees,'max_leaf':'min_samples_leaf=2',
              'clase_0':'reprobacion (G3<10)','clase_1':'aprobacion (G3>=10)',
              'version_python':platform.python_version(),'version_sklearn':sklearn.__version__,
              'nota':'Presupuesto ejecutado reducido (8 semillas x 12 individuos x 10 generaciones x 50 arboles) con respecto al plan original (20 x 30 x 40 x 100). Las semillas NO son muestras independientes. La prueba final es fija; no ajustar después de verla.'}
    (out/'configuracion.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    (out/'AVISO_SOBRE_RESULTADOS.txt').write_text(
        'PRUEBA SINTÉTICA: NO INCLUIR EN EL ARTÍCULO.\n' if args.demo_sintetica else
        'Datos UCI: confirmar la procedencia y el archivo sha256 antes de informar resultados.\n',encoding='utf8')
    print('\nResumen descriptivo:\n',summary.to_string(index=False),'\nArchivos:',out,flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--dataset',default='datos/student-por.csv')
    ap.add_argument('--escenario',choices=['A','B'],default='A')
    ap.add_argument('--modo',choices=['rapido','completo'],default='rapido')
    ap.add_argument('--salida',default='resultados')
    ap.add_argument('--descargar',action='store_true',help='Descargar los archivos originales desde UCI cuando exista conexión')
    ap.add_argument('--demo-sintetica',action='store_true',help='Prueba funcional con datos falsos; no es un resultado de la investigación')
    run(ap.parse_args())
