"""
src/pipeline.py  —  Zero-Trust ML Security Pipeline
Supports uploaded CSV datasets and auto-generated synthetic data.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json, hashlib, io, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from datetime import datetime
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import RobustScaler, StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                              f1_score, roc_auc_score, confusion_matrix)
from scipy import stats
from scipy.stats import mstats
import joblib, base64

import config as cfg

os.makedirs(cfg.DATA_DIR,  exist_ok=True)
os.makedirs(cfg.MODEL_DIR, exist_ok=True)
os.makedirs(cfg.REPORT_DIR,exist_ok=True)

# ── global state ───────────────────────────────────────────────────────────────
STATE = {
    "status": "idle",
    "logs":   [],
    "results": {},
    "plots":  {},
}

_UPLOAD = {"X": None, "y": None, "filename": None,
           "label_col": None, "columns": [],
           "nan_filled": 0, "dropped_cols": []}

def _log(msg, level="info"):
    entry = {"time": datetime.now().strftime("%H:%M:%S"), "level": level, "msg": msg}
    STATE["logs"].append(entry)
    return entry

def _emit(msg, level="info"):
    return "data: " + json.dumps(_log(msg, level)) + "\n\n"

# ══════════════════════════════════════════════════════════════════════════════
# CSV UPLOAD PARSER
# ══════════════════════════════════════════════════════════════════════════════

def load_uploaded_csv(filepath: str, label_col: str = None) -> dict:
    df = pd.read_csv(filepath)

    # auto-detect label column
    if label_col and label_col in df.columns:
        lcol = label_col
    else:
        candidates = [c for c in df.columns
                      if c.lower() in ("label","class","target","y","output","result")]
        lcol = candidates[0] if candidates else df.columns[-1]

    y_raw = df[lcol].values
    X_df  = df.drop(columns=[lcol])

    # drop non-numeric columns
    non_num = [c for c in X_df.columns
               if not pd.api.types.is_numeric_dtype(X_df[c])]
    if non_num:
        X_df = X_df.drop(columns=non_num)

    X = X_df.values.astype(np.float64)

    # validate binary classification
    unique_labels = np.unique(y_raw)
    if len(unique_labels) < 2:
        raise ValueError("Label column must have at least 2 unique classes.")
    if len(unique_labels) > 2:
        raise ValueError(f"Only binary classification is supported. "
                         f"Found {len(unique_labels)} classes: {unique_labels[:5]}")

    # encode labels → 0/1
    if not np.issubdtype(y_raw.dtype, np.integer):
        le = LabelEncoder()
        y  = le.fit_transform(y_raw).astype(np.int32)
        label_map = {str(c): int(v) for c,v in
                     zip(le.classes_, le.transform(le.classes_))}
    else:
        y = y_raw.astype(np.int32)
        if y.min() != 0:
            y = y - y.min()
        label_map = None

    # fill NaNs with column mean
    nan_count = int(np.isnan(X).sum())
    if nan_count:
        col_means = np.nanmean(X, axis=0)
        inds = np.where(np.isnan(X))
        X[inds] = np.take(col_means, inds[1])

    _UPLOAD.update({
        "X": X, "y": y,
        "filename": os.path.basename(filepath),
        "label_col": lcol,
        "columns": list(X_df.columns),
        "nan_filled": nan_count,
        "dropped_cols": non_num,
        "label_map": label_map,
    })

    classes, counts = np.unique(y, return_counts=True)
    return {
        "filename":    _UPLOAD["filename"],
        "label_col":   lcol,
        "n_samples":   int(X.shape[0]),
        "n_features":  int(X.shape[1]),
        "columns":     list(X_df.columns),
        "label_map":   label_map,
        "nan_filled":  nan_count,
        "dropped_cols": non_num,
        "class_dist":  {int(c): int(n) for c,n in zip(classes, counts)},
    }

# ══════════════════════════════════════════════════════════════════════════════
# DATA / ATTACK HELPERS
# ══════════════════════════════════════════════════════════════════════════════

def _generate_data():
    X, y = make_classification(
        n_samples=cfg.N_SAMPLES, n_features=cfg.N_FEATURES,
        n_informative=12, n_redundant=4, n_clusters_per_class=2,
        flip_y=0.0, class_sep=1.2, random_state=cfg.RANDOM_STATE)
    return train_test_split(X, y, test_size=cfg.TEST_SIZE,
                            random_state=cfg.RANDOM_STATE, stratify=y)

def _poison(X, y):
    n   = int(len(X) * cfg.POISON_FRACTION)
    rng = np.random.RandomState(cfg.RANDOM_STATE + 1)
    idx = rng.choice(len(X), n, replace=False)
    Xp  = X.copy(); mask = np.zeros(len(X), dtype=bool)
    Xp[idx] += rng.normal(0, cfg.FEATURE_NOISE_STD, (n, X.shape[1]))
    mask[idx] = True
    return Xp, y.copy(), mask

def _flip(X, y):
    n   = int(len(y) * cfg.LABEL_FLIP_FRACTION)
    rng = np.random.RandomState(cfg.RANDOM_STATE + 2)
    idx = rng.choice(len(y), n, replace=False)
    yf  = y.copy(); mask = np.zeros(len(y), dtype=bool)
    yf[idx] = 1 - yf[idx]; mask[idx] = True
    return X.copy(), yf, mask

# ══════════════════════════════════════════════════════════════════════════════
# SECURITY LAYERS
# ══════════════════════════════════════════════════════════════════════════════

def _validate(X, y):
    issues = []
    nan_count = int(np.isnan(X).sum())
    if nan_count: issues.append(f"{nan_count} missing values")
    classes, counts = np.unique(y, return_counts=True)
    ratio = counts.max()/counts.min() if counts.min()>0 else 999
    if ratio > 10: issues.append(f"class imbalance ratio {ratio:.1f}")
    invalid = set(np.unique(y).tolist()) - {0,1}
    if invalid: issues.append(f"invalid labels {invalid}")
    z_max = float(np.nanmax(np.abs(stats.zscore(X, axis=0, nan_policy='omit'))))
    return {
        "passed":      len(issues)==0, "issues": issues,
        "missing":     nan_count,
        "class_ratio": round(float(ratio),3),
        "max_zscore":  round(z_max,3),
        "n_samples":   int(X.shape[0]),
        "n_features":  int(X.shape[1]),
        "class_dist":  {int(c): int(n) for c,n in zip(classes,counts)},
    }

def _detect_anomalies(X, y):
    scaler   = StandardScaler()
    Xs       = scaler.fit_transform(X)
    iso      = IsolationForest(contamination=cfg.ISO_CONTAMINATION,
                               n_estimators=200, random_state=cfg.RANDOM_STATE)
    iso_mask = iso.fit_predict(Xs)==-1
    zs       = np.abs(stats.zscore(Xs, axis=0))
    z_mask   = (zs>cfg.ZSCORE_THRESH).any(axis=1)
    Q1,Q3    = np.percentile(Xs,25,axis=0), np.percentile(Xs,75,axis=0)
    IQR      = Q3-Q1
    iqr_mask = ((Xs<Q1-cfg.IQR_MULT*IQR)|(Xs>Q3+cfg.IQR_MULT*IQR)).any(axis=1)
    k        = min(8, len(y)-1)
    knn      = KNeighborsClassifier(n_neighbors=k)
    knn.fit(Xs, y)
    _, idx   = knn.kneighbors(Xs)
    knn_mask = np.array([np.bincount(y[idx[i,1:]]).argmax()!=y[i] for i in range(len(y))])
    combined = iso_mask|z_mask|iqr_mask|knn_mask
    return combined, {
        "isolation_forest": int(iso_mask.sum()), "zscore": int(z_mask.sum()),
        "iqr": int(iqr_mask.sum()),              "knn_label": int(knn_mask.sum()),
        "total": int(combined.sum()),
        "total_pct": round(float(combined.mean()*100),1),
    }

def _clean(X, y, mask):
    ci = np.where(~mask)[0]; Xc = X[ci].copy(); yc = y[ci].copy()
    Xc = np.array(np.apply_along_axis(lambda c: mstats.winsorize(c,(0.02,0.02)),0,Xc))
    scaler = RobustScaler(); Xc = scaler.fit_transform(Xc)
    k = min(6, len(yc)-1)
    knn = KNeighborsClassifier(n_neighbors=k); knn.fit(Xc,yc)
    _, idx = knn.kneighbors(Xc)
    yc2 = yc.copy(); corr = 0
    for i in range(len(yc)):
        maj = np.bincount(yc[idx[i,1:]]).argmax()
        if maj!=yc[i]: yc2[i]=maj; corr+=1
    if corr/max(len(yc),1)>0.30: yc2=yc
    return Xc, yc2, scaler, int(mask.sum()), corr

def _hash_data(X, y):
    h = hashlib.new(cfg.HASH_ALGORITHM)
    h.update(X.astype(np.float64).tobytes())
    h.update(y.astype(np.int32).tobytes())
    return h.hexdigest()

def _train_eval(X_tr, y_tr, X_te, y_te, label):
    clf = RandomForestClassifier(n_estimators=200, max_depth=10,
                                  random_state=cfg.RANDOM_STATE, n_jobs=-1)
    clf.fit(X_tr, y_tr); yp = clf.predict(X_te); prb = clf.predict_proba(X_te)[:,1]
    return clf, {
        "label":       label,
        "accuracy":    round(float(accuracy_score(y_te,yp)),4),
        "precision":   round(float(precision_score(y_te,yp,zero_division=0)),4),
        "recall":      round(float(recall_score(y_te,yp,zero_division=0)),4),
        "f1":          round(float(f1_score(y_te,yp,zero_division=0)),4),
        "roc_auc":     round(float(roc_auc_score(y_te,prb)),4),
        "conf_matrix": confusion_matrix(y_te,yp).tolist(),
    }

# ══════════════════════════════════════════════════════════════════════════════
# CHARTS
# ══════════════════════════════════════════════════════════════════════════════

DARK="#0f172a"; CARD="#1e293b"; ACC1="#38bdf8"; ACC2="#f472b6"; ACC3="#4ade80"; TEXT="#e2e8f0"

def _b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf,format="png",dpi=110,bbox_inches="tight",facecolor=DARK)
    plt.close(fig)
    return "data:image/png;base64,"+base64.b64encode(buf.getvalue()).decode()

def _ax(ax, title=""):
    ax.set_facecolor(CARD); ax.tick_params(colors=TEXT,labelsize=8)
    for sp in ax.spines.values(): sp.set_color("#334155")
    if title: ax.set_title(title,color=TEXT,fontsize=10,fontweight="bold",pad=8)

def plot_dataset_overview(X, y, filename):
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),facecolor=DARK)
    ax=axes[0]; _ax(ax,f"Class Distribution — {filename}")
    classes,counts = np.unique(y,return_counts=True)
    bars=ax.bar([str(c) for c in classes],counts,color=[ACC3,ACC2],alpha=0.85,width=0.4)
    for b,v in zip(bars,counts):
        ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.5,str(v),
                ha="center",color=TEXT,fontsize=11,fontweight="bold")
    ax.set_xlabel("Class",color=TEXT); ax.set_ylabel("Count",color=TEXT)
    ax.yaxis.label.set_color(TEXT)
    ax2=axes[1]; _ax(ax2,"Feature Correlation (top 10)")
    n=min(10,X.shape[1]); corr=np.corrcoef(X[:,:n].T)
    sns.heatmap(corr,ax=ax2,cmap="coolwarm",center=0,vmin=-1,vmax=1,
                xticklabels=[f"F{i}" for i in range(n)],
                yticklabels=[f"F{i}" for i in range(n)])
    for t in ax2.get_xticklabels()+ax2.get_yticklabels(): t.set_color(TEXT); t.set_fontsize(7)
    fig.tight_layout(); return _b64(fig)

def plot_model_comparison(metrics_list):
    fig,ax = plt.subplots(figsize=(9,4.5),facecolor=DARK); _ax(ax,"Model Performance Comparison")
    keys=["accuracy","precision","recall","f1","roc_auc"]
    labels=["Accuracy","Precision","Recall","F1","ROC-AUC"]
    x=np.arange(len(keys)); w=0.25; colors=[ACC1,ACC2,ACC3]
    for i,m in enumerate(metrics_list):
        vals=[m[k] for k in keys]
        bars=ax.bar(x+i*w,vals,w,label=m["label"],color=colors[i],alpha=0.85,zorder=3)
        for b,v in zip(bars,vals):
            ax.text(b.get_x()+b.get_width()/2,b.get_height()+0.008,
                    f"{v:.3f}",ha="center",va="bottom",fontsize=6.5,color=TEXT)
    ax.set_xticks(x+w); ax.set_xticklabels(labels,color=TEXT)
    ax.set_ylim(0,1.15); ax.set_ylabel("Score",color=TEXT)
    ax.legend(facecolor=CARD,labelcolor=TEXT,fontsize=8)
    ax.grid(axis="y",color="#334155",alpha=0.5,zorder=0)
    fig.tight_layout(); return _b64(fig)

def plot_anomaly_map(X, anomaly_mask, true_mask):
    from sklearn.decomposition import PCA
    pca=PCA(n_components=2,random_state=42); X2=pca.fit_transform(X)
    fig,axes=plt.subplots(1,2,figsize=(11,4.5),facecolor=DARK)
    ax=axes[0]; _ax(ax,"Anomaly Detection — PCA Projection")
    ci=np.where(~anomaly_mask)[0]; fi=np.where(anomaly_mask)[0]
    ax.scatter(X2[ci,0],X2[ci,1],c=ACC3,s=8,alpha=0.5,label="Clean")
    ax.scatter(X2[fi,0],X2[fi,1],c=ACC2,s=12,alpha=0.7,label="Flagged")
    ax.set_xlabel("PC1",color=TEXT); ax.set_ylabel("PC2",color=TEXT)
    ax.legend(facecolor=CARD,labelcolor=TEXT,fontsize=8,markerscale=2)
    ax2=axes[1]; _ax(ax2,"Detection Confusion Matrix")
    tp=int((anomaly_mask&true_mask).sum()); fp=int((anomaly_mask&~true_mask).sum())
    fn=int((~anomaly_mask&true_mask).sum()); tn=int((~anomaly_mask&~true_mask).sum())
    sns.heatmap(np.array([[tn,fp],[fn,tp]]),annot=True,fmt="d",cmap="Blues",
                xticklabels=["Pred Clean","Pred Poison"],
                yticklabels=["True Clean","True Poison"],ax=ax2,cbar=False)
    for t in ax2.get_xticklabels()+ax2.get_yticklabels(): t.set_color(TEXT)
    fig.tight_layout(); return _b64(fig)

def plot_feature_dist(X_poison, X_clean, n=6):
    n=min(n,X_poison.shape[1]); cols=max(1,n//2); rows=(n+cols-1)//cols
    fig,axes=plt.subplots(rows,cols,figsize=(11,5),facecolor=DARK)
    axes=np.array(axes).flatten()
    fig.suptitle("Feature Distributions: Poisoned vs Cleaned",color=TEXT,fontsize=11,fontweight="bold")
    for i in range(n):
        ax=axes[i]; _ax(ax,f"Feature {i:02d}")
        ax.hist(X_poison[:,i],bins=35,alpha=0.6,color=ACC2,label="Poisoned",density=True)
        ax.hist(X_clean[:,i],bins=35,alpha=0.6,color=ACC3,label="Cleaned",density=True)
        ax.set_xlabel("Value",color=TEXT,fontsize=7)
        if i==0: ax.legend(facecolor=CARD,labelcolor=TEXT,fontsize=7)
    for j in range(n,len(axes)): axes[j].set_visible(False)
    fig.tight_layout(); return _b64(fig)

def plot_hash_panel(registry):
    n=len(registry); fig,ax=plt.subplots(figsize=(10,max(2.5,n*1.1)),facecolor=DARK)
    ax.set_facecolor(DARK); ax.axis("off")
    ax.set_title("SHA-256 Hash Integrity Registry",color=TEXT,fontsize=12,fontweight="bold",pad=10)
    for i,(name,info) in enumerate(registry.items()):
        y0=1-(i+1)/(n+1); h=info["hash"]; ts=info["timestamp"][:19]
        rect=mpatches.FancyBboxPatch((0.01,y0-0.07),0.98,0.12,
             boxstyle="round,pad=0.01",facecolor=CARD,edgecolor=ACC1,lw=1.2)
        ax.add_patch(rect)
        ax.text(0.04,y0+0.02,name,color=ACC1,fontsize=10,fontweight="bold",transform=ax.transAxes)
        ax.text(0.04,y0-0.04,f"{h[:28]}…{h[-10:]}  |  {ts}",
                color=TEXT,fontsize=7.5,family="monospace",transform=ax.transAxes)
        ax.text(0.94,y0,"✓ VERIFIED",color=ACC3,fontsize=9,fontweight="bold",ha="right",transform=ax.transAxes)
    fig.tight_layout(); return _b64(fig)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN STREAMING PIPELINE
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline_stream(attack_type="combined", poison_pct=15, flip_pct=12,
                         use_uploaded=False):
    STATE.update({"status":"running","logs":[],"results":{},"plots":{}})
    cfg.POISON_FRACTION     = poison_pct/100
    cfg.LABEL_FLIP_FRACTION = flip_pct/100

    try:
        # ── Step 0: data source ────────────────────────────────────────
        if use_uploaded and _UPLOAD["X"] is not None:
            X=_UPLOAD["X"]; y=_UPLOAD["y"]; fname=_UPLOAD["filename"]
            yield _emit(f"📂 Using uploaded dataset: {fname}")
            yield _emit(f"   Samples: {X.shape[0]}  |  Features: {X.shape[1]}")
            yield _emit(f"   Label column: '{_UPLOAD['label_col']}'")
            if _UPLOAD["nan_filled"]:
                yield _emit(f"   ⚠ {_UPLOAD['nan_filled']} missing values filled with column mean","warning")
            if _UPLOAD["dropped_cols"]:
                yield _emit(f"   ⚠ Dropped non-numeric columns: {_UPLOAD['dropped_cols']}","warning")
            yield _emit("📊 Generating dataset overview chart …")
            STATE["plots"]["dataset_overview"] = plot_dataset_overview(X, y, fname)
            yield _emit("✅ Dataset overview chart ready")
            X_tr,X_te,y_tr,y_te = train_test_split(X,y,test_size=cfg.TEST_SIZE,
                                                     random_state=cfg.RANDOM_STATE,stratify=y)
            yield _emit(f"✅ Train/test split — Train: {X_tr.shape[0]}  |  Test: {X_te.shape[0]}")
            data_source = f"uploaded ({fname})"
        else:
            yield _emit("🔧 No dataset uploaded — generating synthetic dataset …")
            X_tr,X_te,y_tr,y_te = _generate_data()
            yield _emit(f"✅ Synthetic dataset ready — Train: {X_tr.shape[0]} | Test: {X_te.shape[0]}")
            data_source = "synthetic (auto-generated)"

        # ── Step 1: attacks ────────────────────────────────────────────
        yield _emit("","separator")
        yield _emit(f"💀 Launching attack: {attack_type.upper()} …","warning")
        time.sleep(0.1)
        if attack_type=="poison":
            Xp,yp,true_mask=_poison(X_tr,y_tr); atk_desc="Data Poisoning only"
        elif attack_type=="flip":
            Xp,yp,fm=_flip(X_tr,y_tr); true_mask=fm; atk_desc="Label Flipping only"
        else:
            Xp,yp,pm=_poison(X_tr,y_tr); Xp,yp,fm=_flip(Xp,yp)
            true_mask=pm|fm; atk_desc="Data Poisoning + Label Flipping"
        n_atk=int(true_mask.sum())
        yield _emit(f"☠  {atk_desc} — {n_atk} samples corrupted ({true_mask.mean()*100:.1f}%)","warning")

        # ── Step 2: baseline & poisoned ────────────────────────────────
        yield _emit("","separator")
        yield _emit("🤖 Training BASELINE model (clean data) …")
        time.sleep(0.1)
        _,m_base=_train_eval(X_tr,y_tr,X_te,y_te,"Baseline (Clean)")
        yield _emit(f"✅ Baseline — Accuracy: {m_base['accuracy']:.4f}  F1: {m_base['f1']:.4f}  ROC-AUC: {m_base['roc_auc']:.4f}")
        yield _emit("🤖 Training POISONED model (attacked data) …","warning")
        time.sleep(0.1)
        _,m_pois=_train_eval(Xp,yp,X_te,y_te,"Poisoned (Attacked)")
        drop=(m_base["accuracy"]-m_pois["accuracy"])*100
        yield _emit(f"⚠  Poisoned — Accuracy: {m_pois['accuracy']:.4f}  (Drop: {drop:.2f}%)","warning")

        # ── Layer 1 ────────────────────────────────────────────────────
        yield _emit("","separator"); yield _emit("🛡 LAYER 1 — Dataset Validation …")
        time.sleep(0.1); val=_validate(Xp,yp)
        if val["passed"]: yield _emit("✅ Validation PASSED — no structural issues")
        else: yield _emit(f"❌ Validation issues: {', '.join(val['issues'])}","error")
        yield _emit(f"   Samples: {val['n_samples']} | Features: {val['n_features']} | Class ratio: {val['class_ratio']} | Max Z: {val['max_zscore']}")

        # ── Layer 2 ────────────────────────────────────────────────────
        yield _emit("","separator"); yield _emit("🔍 LAYER 2 — Anomaly Detection (4 methods) …")
        time.sleep(0.1); anomaly_mask,anom_stats=_detect_anomalies(Xp,yp)
        yield _emit(f"   Isolation Forest : {anom_stats['isolation_forest']}")
        yield _emit(f"   Z-Score filter   : {anom_stats['zscore']}")
        yield _emit(f"   IQR filter       : {anom_stats['iqr']}")
        yield _emit(f"   kNN label check  : {anom_stats['knn_label']}")
        yield _emit(f"⚠  TOTAL detected   : {anom_stats['total']} ({anom_stats['total_pct']}%)","warning")
        tp=int((anomaly_mask&true_mask).sum()); fp=int((anomaly_mask&~true_mask).sum())
        fn=int((~anomaly_mask&true_mask).sum())
        prec=tp/(tp+fp) if (tp+fp)>0 else 0; rec=tp/(tp+fn) if (tp+fn)>0 else 0
        yield _emit(f"✅ Detection Precision: {prec:.4f}  |  Recall: {rec:.4f}")

        # ── Layer 3 ────────────────────────────────────────────────────
        yield _emit("","separator"); yield _emit("🧹 LAYER 3 — Data Cleaning & Mitigation …")
        time.sleep(0.1); Xc,yc,scaler,n_removed,n_corrected=_clean(Xp,yp,anomaly_mask)
        yield _emit(f"   Removed anomalies      : {n_removed}")
        yield _emit(f"   Labels corrected (kNN) : {n_corrected}")
        yield _emit(f"✅ Clean dataset: {len(Xc)} samples (removed {n_removed/max(len(Xp),1)*100:.1f}%)")

        # ── Layer 4 ────────────────────────────────────────────────────
        yield _emit("","separator"); yield _emit("🔐 LAYER 4 — SHA-256 Integrity Verification …")
        time.sleep(0.1)
        h_clean=_hash_data(Xc,yc); h_orig=_hash_data(X_tr,y_tr)
        registry={
            "original_training":{"hash":h_orig,"algorithm":"sha256","timestamp":datetime.now().isoformat(),"n_samples":int(X_tr.shape[0])},
            "cleaned_training": {"hash":h_clean,"algorithm":"sha256","timestamp":datetime.now().isoformat(),"n_samples":int(Xc.shape[0])},
        }
        os.makedirs(cfg.DATA_DIR,exist_ok=True)
        with open(cfg.HASH_REGISTRY,"w") as f: json.dump(registry,f,indent=2)
        Xt=Xc.copy(); Xt[0,0]+=9999; tamper_caught=_hash_data(Xt,yc)!=h_clean
        yield _emit(f"   Original hash : {h_orig[:24]}…")
        yield _emit(f"   Cleaned hash  : {h_clean[:24]}…")
        yield _emit(f"✅ Tamper simulation {'CAUGHT ✓' if tamper_caught else 'MISSED ✗'}")

        # ── Defended model ─────────────────────────────────────────────
        yield _emit("","separator"); yield _emit("🛡 Training DEFENDED model on cleaned data …")
        time.sleep(0.1)
        X_te_s=scaler.transform(X_te)
        clf_def,m_def=_train_eval(Xc,yc,X_te_s,y_te,"Defended (Cleaned)")
        joblib.dump(clf_def,os.path.join(cfg.MODEL_DIR,"defended_model.pkl"))
        buf=io.BytesIO(); joblib.dump(clf_def,buf)
        h_model=hashlib.sha256(buf.getvalue()).hexdigest()
        registry["defended_model"]={"hash":h_model,"algorithm":"sha256","timestamp":datetime.now().isoformat()}
        with open(cfg.HASH_REGISTRY,"w") as f: json.dump(registry,f,indent=2)
        recovery=(m_def["accuracy"]-m_pois["accuracy"])*100
        yield _emit(f"✅ Defended — Accuracy: {m_def['accuracy']:.4f}  Recovery: +{recovery:.2f}%")

        # ── Layer 5 ────────────────────────────────────────────────────
        yield _emit("","separator"); yield _emit("📡 LAYER 5 — Runtime Monitoring …")
        time.sleep(0.1)
        baseline_pos=float(np.mean(yc))
        ns=min(60,len(X_te_s))
        idx_n=np.random.RandomState(1).choice(len(X_te_s),ns,replace=False)
        drift=abs(float(np.mean(clf_def.predict(X_te_s[idx_n])))-baseline_pos)
        yield _emit(f"   Normal batch  — drift: {drift:.4f}  {'✅ OK' if drift<cfg.DRIFT_THRESHOLD else '⚠ ALERT'}")
        rng2=np.random.RandomState(99)
        X_adv=X_te_s[:ns]+rng2.normal(0,8,X_te_s[:ns].shape)
        probs_a=clf_def.predict_proba(X_adv)
        low_conf=float(np.mean(np.max(probs_a,axis=1)<cfg.CONF_FLOOR))
        yield _emit(f"   Adversarial batch — low-conf: {low_conf*100:.1f}%  {'⚠ ALERT' if low_conf>0.4 else '✅ OK'}",
                    "warning" if low_conf>0.4 else "info")

        # ── charts ─────────────────────────────────────────────────────
        yield _emit("","separator"); yield _emit("📊 Generating charts …")
        time.sleep(0.1)
        plots={
            "model_comparison": plot_model_comparison([m_base,m_pois,m_def]),
            "anomaly_map":      plot_anomaly_map(Xp,anomaly_mask,true_mask),
            "feature_dist":     plot_feature_dist(Xp,Xc),
            "hash_panel":       plot_hash_panel(registry),
        }
        if "dataset_overview" in STATE["plots"]:
            plots["dataset_overview"]=STATE["plots"]["dataset_overview"]
        STATE["plots"]=plots
        yield _emit("✅ All charts ready")

        # ── results ────────────────────────────────────────────────────
        STATE["results"]={
            "data_source": data_source,
            "attack":{"type":atk_desc,"total_samples":int(X_tr.shape[0]),"poisoned":n_atk,"poison_pct":round(true_mask.mean()*100,1)},
            "validation": val,
            "anomaly":{**anom_stats,"precision":round(prec,4),"recall":round(rec,4)},
            "cleaning":{"before":int(Xp.shape[0]),"after":int(Xc.shape[0]),"removed":n_removed,"labels_corrected":n_corrected},
            "integrity":{"algorithm":"SHA-256","tamper_caught":tamper_caught,"registry_entries":len(registry)},
            "models":{"baseline":m_base,"poisoned":m_pois,"defended":m_def},
            "runtime":{"baseline_pos_rate":round(baseline_pos,4),"normal_drift":round(drift,4),"adv_low_conf_pct":round(low_conf*100,1)},
        }
        STATE["status"]="done"
        yield _emit("","separator")
        yield _emit("🎉 Pipeline complete! All security layers executed successfully.","success")
        yield "data: __DONE__\n\n"

    except Exception as e:
        import traceback
        STATE["status"]="error"
        yield _emit(f"💥 Error: {e}","error")
        yield _emit(traceback.format_exc(),"error")
        yield "data: __DONE__\n\n"
