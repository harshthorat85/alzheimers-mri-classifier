# Exported from project_start_to_finish.ipynb (same code, cell by cell)


# # ICAAD 2026, Paper 668: the whole project, start to finish
# 
# One notebook: raw OASIS-1 download → slice extraction → all 36 cross-validated training runs → final model → every table, figure and number in the paper, checked against the draft.
# 
# **Where to run each part**
# 
# | Stage | Where | Time | Needs |
# |---|---|---|---|
# | 1 Extract slices | Your laptop (where the OASIS discs are) | ~30–60 min | the 12 `oasis_cross-sectional_disc*.tar.gz` files + the spreadsheet |
# | 2–3 Train 36 runs + final model | Colab, **T4 GPU** | ~1.5 h | `oasis1_slices_1ch_all436.npz` (≈20 MB) + spreadsheet, in Google Drive |
# | 4–12 Analysis, figures, ledger | Anywhere | a few minutes | spreadsheet + the `.npy` files in `runs/` |
# 
# You can run it all in one place, but training on a laptop CPU takes roughly 10 hours. Easiest path: run the notebook on the laptop until the npz exists,
# upload the npz and spreadsheet to `MyDrive/icaad668/` in Google Drive, then open the same notebook in Colab and choose Runtime → Run all.
# 
# **Every step is resumable.** If the npz exists, extraction is skipped. If a run's `.npy` file exists in `RUNS`, it is loaded, not retrained. In Colab, `RUNS` lives in Drive,
# so a disconnect loses at most the run in progress: reconnect and choose Run all again.
# 
# **Fresh runs vs the paper's runs.** GPU training is not bit-reproducible, so a fresh retrain will differ from the paper's runs by a few thousandths.
# The ledger (section 11) then shows small FAILs. That is expected, and it is itself the reproducibility result. The paper's numbers come from the archived runs.
# To re-check those, copy the archived `.npy` files into `RUNS` and nothing is retrained.
# 
# | Section | Paper |
# |---|---|
# | 0 Configuration | — |
# | 1 Slice extraction (was `01_extract.py`) | 2.1–2.2 |
# | 2 Cohorts and data checks | 2.1, Table 2 |
# | 3 Model, training, all runs | 2.2–2.3 |
# | 4 Original run audit | 2.4, 3.1 |
# | 5 Table 3, age confound | 3.2 |
# | 6 Table 4, class weighting | 3.3 |
# | 7 Learning curve | 3.4 |
# | 8 Errors, stacking, collapsed binary | 3.2–3.4, Table 5 |
# | 9 Seed-42 run | 2.5, 3.2 |
# | 10 Figures | 3.2 |
# | 11 Paper-number ledger | everything |
# | 12 Release files and final model | Declarations |
# 
# Not part of this pipeline (archived experiments, not in the paper): `ai_project_improvement.ipynb`, `aineuro2.ipynb` (3-channel variants), and the separately trained binary model.


# ## 0. Configuration


import os, sys, time
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_predict, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, recall_score, confusion_matrix
import sklearn

import shutil, tarfile, glob
from pathlib import Path

# ---- configuration: the only cell you should need to edit --------------------------------------
IN_COLAB = 'google.colab' in sys.modules
if IN_COLAB:
    from google.colab import drive; drive.mount('/content/drive')
    ROOT = '/content/drive/MyDrive/icaad668'           # upload the npz and the spreadsheet here
    RAW  = ROOT                                        # (the raw discs are not needed in Colab once the npz exists)
else:
    ROOT = r'C:\icaad668'                              # outputs: npz, runs, figures, ledger
    RAW  = r'C:\AI Project\Datasets\OASIS-1'           # folder with oasis_cross-sectional_disc1..12.tar.gz and the spreadsheet
ROOT = os.environ.get('ICAAD_ROOT', ROOT); RAW = os.environ.get('ICAAD_RAW', RAW)
RUNS = os.path.join(ROOT, 'runs')                       # every run's out-of-fold predictions (.npy). Empty = train from scratch.
os.makedirs(RUNS, exist_ok=True)

XLSX_NAME = 'oasis_cross-sectional-5708aa0a98d82080.xlsx'
XLSX = next((p for p in [os.path.join(ROOT, XLSX_NAME), os.path.join(RAW, XLSX_NAME)] if os.path.exists(p)), os.path.join(ROOT, XLSX_NAME))
NPZ  = os.path.join(ROOT, 'oasis1_slices_1ch_all436.npz')
SEEDS = [0, 1, 2, 3, 4]
FRACS = [0.25, 0.5, 0.75, 1.0]
BOOT_ITERS   = int(os.environ.get('ICAAD_BOOT', 2000))
RUN_TRAINING = os.environ.get('ICAAD_TRAIN', '1') == '1'     # train any run whose .npy file is missing
ALLOW_CPU_TRAINING = os.environ.get('ICAAD_ALLOW_CPU', '0') == '1'   # set True only if you accept ~10 h of CPU training
# testing hooks only (leave alone): epoch scale and pretrained weights
EPOCH_SCALE = float(os.environ.get('ICAAD_EPOCH_SCALE', 1.0)); PRETRAINED = os.environ.get('ICAAD_PRETRAINED', '1') == '1'

print('ROOT', ROOT, '| RUNS', RUNS, '| spreadsheet found:', os.path.exists(XLSX))
print('python', sys.version.split()[0], '| numpy', np.__version__, '| pandas', pd.__version__, '| scikit-learn', sklearn.__version__)
try:
    import torch, torchvision
    print('torch', torch.__version__, '| torchvision', torchvision.__version__)
except Exception:
    print('torch not installed (fine for analysis-only runs)')


# ## 1. Slice extraction (paper Sections 2.1–2.2; replaces `01_extract.py`)
# Reads the 12 OASIS-1 discs, takes each session's atlas-registered, skull-stripped volume (`*_111_t88_masked_gfc`), keeps the middle axial slice,
# resizes it to 224 × 224 with anti-aliasing, rescales it to 0–255 per slice, and saves all 436 slices in one npz in sorted-ID order.
# The npz is skipped if it already exists. A temporary folder is used per disc and deleted afterwards.


if os.path.exists(NPZ):
    print('npz already exists, extraction skipped:', NPZ)
else:
    import nibabel as nib
    from skimage.transform import resize
    keep = set(pd.read_excel(XLSX)['ID'].dropna())
    discs = sorted(glob.glob(os.path.join(RAW, 'oasis_cross-sectional_disc*.tar.gz')), key=lambda p: int(p.split('disc')[-1].split('.')[0]))
    assert discs, f'no oasis_cross-sectional_disc*.tar.gz in {RAW}. In Colab, upload the npz instead (see the table above).'
    TMP = Path(ROOT) / '_extract_tmp'
    AXIS = 2                                                        # axial
    slices = {}
    for arc in discs:
        if TMP.exists(): shutil.rmtree(TMP)
        TMP.mkdir()
        with tarfile.open(arc) as t:
            mem = [m for m in t.getmembers() if '111_t88_masked_gfc.' in m.name and len(m.name.split('/')) > 1 and m.name.split('/')[1] in keep]
            t.extractall(TMP, members=mem, filter='data')
        for hdr in TMP.rglob('*111_t88_masked_gfc.hdr'):
            sid = hdr.name.split('_mpr')[0]
            if sid not in keep or sid in slices: continue
            vol = np.squeeze(nib.load(str(hdr)).get_fdata())
            sl  = np.take(vol, vol.shape[AXIS] // 2, axis=AXIS).T
            sl  = resize(sl, (224, 224), anti_aliasing=True)
            rng = sl.max() - sl.min()
            slices[sid] = ((sl - sl.min()) / (rng if rng else 1) * 255).astype(np.uint8)
        print(f'{Path(arc).name}  ->  {len(slices)} / {len(keep)}')
    if TMP.exists(): shutil.rmtree(TMP)
    missing = keep - set(slices)
    assert not missing, f'{len(missing)} sessions missing, e.g. {sorted(missing)[:5]}'
    ids = sorted(slices)
    np.savez_compressed(NPZ, ids=np.array(ids), imgs=np.stack([slices[i] for i in ids]))
    print(f'saved {NPZ}: {len(ids)} slices, {os.path.getsize(NPZ) / 1e6:.1f} MB')



# ## 2. Cohorts and data checks (paper Section 2.1, Table 2)


# ---- cohorts -----------------------------------------------------------------
if os.path.exists(NPZ):
    d = np.load(NPZ, allow_pickle=True); IMGS, npz_ids = d['imgs'], d['ids']
    assert list(npz_ids) == sorted(npz_ids), 'npz must be in sorted-ID order'
else:   # analysis-only runs (no MRI volumes, no npz) need just the spreadsheet and the .npy prediction files
    assert not RUN_TRAINING, f'{NPZ} not found: run 01_extract.py first (images are only needed for training and sample figures)'
    IMGS, npz_ids = None, None

df = pd.read_excel(XLSX)
df = df[df['ID'].notna()].copy()
if npz_ids is None: npz_ids = np.array(sorted(df['ID']))        # the real npz is in sorted-ID order
pos = {sid: i for i, sid in enumerate(npz_ids)}
assert set(df['ID']) == set(pos), 'npz and metadata hold different sessions'
# IMPORTANT: keep the spreadsheet's own row order. Every saved OOF .npy file is in this order.
# (The npz is in sorted-ID order; scoring OOF files against sorted labels gives wrong numbers, e.g. acc 0.631 instead of 0.757.)
df['img_idx'] = df['ID'].map(pos)
df['subject'] = df['ID'].str.extract(r'(OAS1_\d{4})')[0]
to_label = lambda c: 0 if (pd.isna(c) or c == 0) else (1 if c == 0.5 else 2)    # blank CDR -> CN is cohort A's confound
df['label'] = df['CDR'].apply(to_label)

A = df.reset_index(drop=True)                               # cohort A, confounded: 436 sessions
B = df[df['CDR'].notna()].reset_index(drop=True)            # cohort B, corrected: 235 CDR-rated participants
yA, yB = A['label'].values, B['label'].values
rated_mask_A = A['CDR'].notna().values                       # CDR-rated rows of cohort A

cvA = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(A, yA, groups=A['subject']))
cvB = list(StratifiedKFold(5, shuffle=True, random_state=42).split(B, yB))

# ---- checks that the paper's Section 2.1 / Table 2 rest on ---------------
unr = A[A['CDR'].isna()]
assert len(A) == 436 and A['subject'].nunique() == 416
assert len(B) == 235 and B['subject'].nunique() == 235
assert list(np.bincount(yA)) == [336, 70, 30] and list(np.bincount(yB)) == [135, 70, 30]
assert len(unr) == 201 and unr['subject'].nunique() == 181 and (unr['Age'].between(18, 58)).all()
assert B['Age'].min() == 33 and B['Age'].max() == 96 and int((B['Age'] < 60).sum()) == 37
assert set(B.loc[B['Age'] < 60, 'label']) == {0}, 'all 37 rated participants under 60 are CN'
assert A.loc[A['subject'].isin(A.loc[A['ID'].str.endswith('MR2'), 'subject'])].pipe(lambda x: x['CDR'].isna().all()), 'all rescanned people are unrated'
print('cohort checks passed')
for name, C in [('A', A), ('B', B)]:
    print(name, len(C), 'sessions,', C['subject'].nunique(), 'participants, majority baseline %.4f' % (np.bincount(C['label']).max() / len(C)))
    print(C.groupby('label')['Age'].agg(['count', 'mean', 'std']).round(1))
print('unrated sessions mean age %.1f, rated %.1f' % (unr['Age'].mean(), B['Age'].mean()))
print('CDR values in B:', B['CDR'].value_counts().sort_index().to_dict())


# ## 3. Model, training and all runs (paper Sections 2.2–2.3)
# One training function for every experiment. Defaults reproduce the main model: square-root class weights, label smoothing 0.05,
# 25 epochs head-only then 15 epochs fine-tuning, `drop_last=True`, `conv1`/`bn1` never in an optimizer (their running statistics still update in train mode).
# `weighting` is `'sqrt'`, `'full'` or `'none'`; `e1`/`e2` are only changed for the learning curve.


# model code (also needed for the final model in section 12)
if RUN_TRAINING:
    import torch, torch.nn as nn
    from torch.utils.data import Dataset, DataLoader
    from torchvision import models, transforms

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
    train_tf = transforms.Compose([transforms.ToPILImage(), transforms.RandomHorizontalFlip(),
        transforms.RandomAffine(degrees=7, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    eval_tf = transforms.Compose([transforms.ToPILImage(), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

    class DS(Dataset):
        def __init__(self, img_idx, y, tf): self.i, self.y, self.tf = img_idx, y, tf
        def __len__(self): return len(self.i)
        def __getitem__(self, k):
            img = np.repeat(IMGS[self.i[k]][:, :, None], 3, axis=2)       # grey -> 3 identical channels
            return self.tf(img), torch.tensor(int(self.y[k]))

    def train_model(img_idx, y, ncls=3, seed=42, weighting='sqrt', e1=25, e2=15):
        torch.manual_seed(seed)
        dl = DataLoader(DS(img_idx, y, train_tf), batch_size=16, shuffle=True, drop_last=True)
        m = models.resnet18(weights='IMAGENET1K_V1' if PRETRAINED else None); m.fc = nn.Linear(m.fc.in_features, ncls); m = m.to(device)
        base = len(y) / (ncls * np.bincount(y, minlength=ncls))                       # N / (K * n_c)
        w = {'sqrt': np.sqrt(base), 'full': base, 'none': None}[weighting]
        w = torch.tensor(w, dtype=torch.float32, device=device) if w is not None else None
        crit = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
        def go(ep, o):
            s = torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=ep)
            for _ in range(ep):
                m.train()
                for x, t in dl:
                    x, t = x.to(device), t.to(device); o.zero_grad(); crit(m(x), t).backward(); o.step()
                s.step()
        for p in m.parameters(): p.requires_grad = False
        for p in m.fc.parameters(): p.requires_grad = True
        go(max(1, round(e1 * EPOCH_SCALE)), torch.optim.AdamW(m.fc.parameters(), lr=1e-3, weight_decay=1e-4))                       # stage 1: head only
        for p in m.parameters(): p.requires_grad = True
        go(max(1, round(e2 * EPOCH_SCALE)), torch.optim.AdamW([{'params': m.layer1.parameters(), 'lr': 1e-6}, {'params': m.layer2.parameters(), 'lr': 1e-6},
                                  {'params': m.layer3.parameters(), 'lr': 1e-5}, {'params': m.layer4.parameters(), 'lr': 1e-5},
                                  {'params': m.fc.parameters(), 'lr': 1e-4}], weight_decay=1e-4))      # stage 2 (conv1/bn1 not optimized)
        return m.eval()

    def predict(m, img_idx):
        dl = DataLoader(DS(img_idx, np.zeros(len(img_idx), int), eval_tf), batch_size=32)
        with torch.no_grad():
            return np.concatenate([torch.softmax(m(x.to(device)), 1).cpu().numpy() for x, _ in dl])
else:
    print('RUN_TRAINING is False: model code skipped (not needed to analyse the saved .npy files)')


# ### Runs
# All runs use the same folds (seed 42). Files written to `RUNS`:
# `lc_B_f{25,50,75,100}_s{0-4}.npy` (cohort B, square-root weights; `f100` is the main model), `ab_B_full_s*.npy`, `ab_B_none_s*.npy`, `ab_A_sqrt_s*.npy`,
# and `oof_B_3class_1ch.npy` (main configuration, seed 42). That is 36 runs: about 1.8 min per cohort-B run and 3.5 min per cohort-A run on a T4.
# Rows follow the spreadsheet order of cohorts `A` and `B`.


def oof_file(tag, wt, seed, frac=1.0):
    if tag == 'B' and wt == 'sqrt' and seed == 42:
        return os.path.join(RUNS, 'oof_B_3class_1ch.npy')
    if tag == 'B' and wt == 'sqrt':
        return os.path.join(RUNS, f'lc_B_f{int(round(frac * 100))}_s{seed}.npy')
    assert frac == 1.0, 'subsampling was only run for cohort B, square-root weights'
    return os.path.join(RUNS, f'ab_{tag}_{wt}_s{seed}.npy')

def run_oof(tag, wt, seed, frac=1.0):
    fn = oof_file(tag, wt, seed, frac)
    if os.path.exists(fn): return np.load(fn)
    if not RUN_TRAINING: raise FileNotFoundError(fn)
    C, folds, y = (A, cvA, yA) if tag == 'A' else (B, cvB, yB)
    P = np.zeros((len(C), 3)); t0 = time.time()
    for tr, te in folds:
        sub = tr if frac >= 1.0 else train_test_split(tr, train_size=frac, stratify=y[tr], random_state=seed)[0]
        sc  = (len(tr) // 16) / max(len(sub) // 16, 1) if frac < 1.0 else 1.0      # keep gradient steps ~constant
        m = train_model(C['img_idx'].values[sub], y[sub], 3, seed, wt, round(25 * sc), round(15 * sc))
        P[te] = predict(m, C['img_idx'].values[te])
    np.save(fn, P)
    print(f'{tag} {wt} frac {frac} seed {seed}: AUC {roc_auc_score(y, P, multi_class="ovr", average="macro"):.3f} ({(time.time()-t0)/60:.1f} min)')
    return P

JOBS  = [('B', 'sqrt', s, f) for f in FRACS for s in SEEDS]            # main model (f=1.0) + learning curve
JOBS += [('B', 'full', s, 1.0) for s in SEEDS] + [('B', 'none', s, 1.0) for s in SEEDS] + [('A', 'sqrt', s, 1.0) for s in SEEDS]
JOBS += [('B', 'sqrt', 42, 1.0)]                                         # seed-42 run (Section 2.5)
todo = [j for j in JOBS if not os.path.exists(oof_file(*j))]
print(f'{len(JOBS) - len(todo)} of {len(JOBS)} runs already saved; {len(todo)} to train')
if todo:
    assert RUN_TRAINING, 'runs are missing and RUN_TRAINING is False'
    assert IMGS is not None, f'training needs {NPZ}'
    assert torch.cuda.is_available() or ALLOW_CPU_TRAINING, ('no GPU: open this notebook in Colab with a T4 GPU (Runtime > Change runtime type), '
                                                              'or set ALLOW_CPU_TRAINING = True and expect about 10 hours')
t_all = time.time()
for job in JOBS: run_oof(*job)
print(f'all runs done ({(time.time() - t_all) / 60:.1f} min this session)')
print(len(JOBS), 'runs available in', RUNS)


auc = lambda y, P: roc_auc_score(y, P, multi_class='ovr', average='macro')
_clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))      # default L2, C = 1
def lr_oof(X, y, folds): return cross_val_predict(_clf, X, y, cv=folds, method='predict_proba')
def load(tag, wt, frac=1.0): return [np.load(oof_file(tag, wt, s, frac)) for s in SEEDS]

PB, PBfull, PBnone, PA = load('B', 'sqrt'), load('B', 'full'), load('B', 'none'), load('A', 'sqrt')
LC = {f: load('B', 'sqrt', f) for f in FRACS}
assert all(P.shape == (235, 3) for P in PB + PBfull + PBnone) and all(P.shape == (436, 3) for P in PA)
A_age = lr_oof(A[['Age']].values, yA, cvA)         # age-only baselines, same folds as the imaging models
B_age = lr_oof(B[['Age']].values, yB, cvB)
R = {}                                             # every computed number, for the ledger


# ## 4. Original run audit (paper Sections 2.4 and 3.1)
# Rebuilds the original 305/65/66 split (sorted IDs, random state 42) from metadata alone: no images needed.
# The accuracy, macro F1 and AUC of the original run (79%, 0.638, 0.811; confusion [[45,5,1],[6,5,0],[2,0,2]]) come from the printed outputs in `aitool.pdf` / `original_model.ipynb`, not from this notebook.


m0  = df.copy()
ids = sorted(m0['ID']); lab = [dict(zip(m0['ID'], m0['label']))[s] for s in ids]    # the original walked sorted folder names
tr, tmp, _, tmp_l = train_test_split(ids, lab, test_size=0.30, stratify=lab, random_state=42)
va, te, _, _      = train_test_split(tmp, tmp_l, test_size=0.50, stratify=tmp_l, random_state=42)
part = pd.Series({**{i: 'train' for i in tr}, **{i: 'val' for i in va}, **{i: 'test' for i in te}})
nsplit = int((part.groupby(part.index.str[:9]).nunique() > 1).sum())
leak = [i for i in te if i[:9] in {j[:9] for j in tr + va}]
R['orig_split'] = (len(tr), len(va), len(te)); R['orig_people_split'] = nsplit; R['orig_test_leak'] = len(leak)
print('split sizes', R['orig_split'], '| people split across partitions:', nsplit, 'of the 20 rescanned | test scans whose person is also in train/val:', len(leak))
conf = np.array([[45, 5, 1], [6, 5, 0], [2, 0, 2]])                  # from the original printout
print('original test: acc %.4f (%d/%d), majority baseline %.4f (51/66)' % (np.trace(conf) / conf.sum(), np.trace(conf), conf.sum(), 51 / 66))


# ## 5. Table 3: age-only baseline vs imaging model (paper Section 3.2)


def boot_seeds(y, age_P, Ps, idx=None, groups=None, mask=None, rng=None, iters=BOOT_ITERS):
    # Participant-level paired bootstrap. In each resample the imaging AUC is averaged over the seeds, then the age-only AUC is subtracted.
    # idx: restrict to a subset of rows (cohort B, age >= 60). groups: resample participants, not sessions (cohort A). mask: rescoring subset.
    rng = np.random.default_rng(0) if rng is None else rng
    if groups is None:
        units = np.arange(len(y)) if idx is None else idx
        take  = lambda pick: pick
    else:
        units = np.unique(groups); rows = {u: np.where(groups == u)[0] for u in units}
        take  = lambda pick: np.concatenate([rows[u] for u in pick])
    a, mm, dd = [], [], []
    for _ in range(iters):
        s = take(rng.choice(units, len(units)))
        if mask is not None: s = s[mask[s]]
        if len(np.unique(y[s])) < 3: continue
        ag = auc(y[s], age_P[s]); mr = np.mean([auc(y[s], P[s]) for P in Ps])
        a.append(ag); mm.append(mr); dd.append(mr - ag)
    ci = lambda v: tuple(np.percentile(v, [2.5, 97.5]))
    return ci(a), ci(mm), ci(dd)

def t3(key, label, y, age_P, Ps, sel=None, **kw):
    sel = np.arange(len(y)) if sel is None else sel
    ag  = auc(y[sel], age_P[sel]); per = [auc(y[sel], P[sel]) for P in Ps]
    ca, cm, cd = boot_seeds(y, age_P, Ps, **kw)
    R[key] = dict(age=ag, age_ci=ca, mri=np.mean(per), mri_ci=cm, mri_sd=np.std(per, ddof=1), per_seed=per,
                  diff=np.mean(per) - ag, diff_ci=cd)
    print(f'{label:<34} age {ag:.3f} [{ca[0]:.3f},{ca[1]:.3f}]   MRI {np.mean(per):.3f} [{cm[0]:.3f},{cm[1]:.3f}]   '
          f'diff {np.mean(per)-ag:+.3f} [{cd[0]:+.3f},{cd[1]:+.3f}]   (MRI per seed {np.round(per, 3)}, SD {np.std(per, ddof=1):.3f})')

rng_B = np.random.default_rng(0)       # one stream for cohort B, used in this order: all 235, then age >= 60 (matches the original run)
t3('A all',   'A confounded (436)',           yA, A_age, PA, groups=A['subject'].values)
t3('A rated', 'A rescored, CDR-rated only',   yA, A_age, PA, sel=np.where(rated_mask_A)[0], groups=A['subject'].values, mask=rated_mask_A)
t3('B all',   'B corrected (235)',            yB, B_age, PB, rng=rng_B)
m60 = np.where(B['Age'].values >= 60)[0]
t3('B 60',    f'B age >= 60 (n={len(m60)})',  yB, B_age, PB, sel=m60, idx=m60, rng=rng_B)
R['B60_classes'] = list(np.bincount(yB[m60]))
accA = [accuracy_score(yA, P.argmax(1)) for P in PA]
R['A_acc_per_seed'] = accA
R['A_age_share_of_margin'] = (R['A all']['age'] - 0.5) / (R['A all']['mri'] - 0.5)
print('\ncohort A accuracy per seed', np.round(accA, 3), '(majority baseline %.4f)' % (np.bincount(yA).max() / len(yA)))
print('age alone reproduces %.0f%% of the model margin over chance' % (100 * R['A_age_share_of_margin']))
print('B accuracy (mean of seeds) %.3f, majority baseline %.4f' % (np.mean([accuracy_score(yB, P.argmax(1)) for P in PB]), np.bincount(yB).max() / len(yB)))


# ## 6. Table 4: class weighting (paper Section 3.3)


T4 = {}
for name, Ps in [('full', PBfull), ('sqrt', PB), ('none', PBnone)]:
    pr  = [P.argmax(1) for P in Ps]
    met = dict(acc=[accuracy_score(yB, p) for p in pr], f1=[f1_score(yB, p, average='macro') for p in pr],
               auc=[auc(yB, P) for P in Ps], ad=[recall_score(yB, p, average=None)[2] for p in pr])
    T4[name] = {k: (np.mean(v), np.std(v, ddof=1)) for k, v in met.items()}
    r = T4[name]
    print(f'{name:<5} acc {r["acc"][0]:.3f}±{r["acc"][1]:.3f}  F1 {r["f1"][0]:.3f}±{r["f1"][1]:.3f}  AUC {r["auc"][0]:.3f}±{r["auc"][1]:.3f}  '
          f'AD recall {r["ad"][0]:.3f}±{r["ad"][1]:.3f} ({r["ad"][0]*30:.1f}/30)')
R['T4'] = T4
R['acc_range_pts'] = 100 * (max(v['acc'][0] for v in T4.values()) - min(v['acc'][0] for v in T4.values()))
R['auc_range']     = max(v['auc'][0] for v in T4.values()) - min(v['auc'][0] for v in T4.values())
print(f'\nrange of mean accuracy {R["acc_range_pts"]:.1f} points; range of mean AUC {R["auc_range"]:.3f}')


# ## 7. Learning curve (paper Section 3.4)


M = {}
print('frac  n/fold  AUC mean ± SD (5 seeds)   macroF1  AD recall')
for f in FRACS:
    a  = np.array([auc(yB, P) for P in LC[f]]); M[f] = a
    f1 = np.mean([f1_score(yB, P.argmax(1), average='macro') for P in LC[f]])
    ad = np.mean([recall_score(yB, P.argmax(1), average=None)[2] for P in LC[f]])
    print(f'{f:<5} {int(188 * f):<7} {a.mean():.3f} ± {a.std(ddof=1):.3f}            {f1:.3f}    {ad:.3f}')
    R[f'LC{int(f*100)}'] = (a.mean(), a.std(ddof=1), f1, ad)
def gain(hi, lo):
    dlt = M[hi].mean() - M[lo].mean()
    se  = np.sqrt(M[hi].var(ddof=1) / len(M[hi]) + M[lo].var(ddof=1) / len(M[lo]))
    return dlt, se, dlt / se
for hi, lo in [(1.0, 0.5), (1.0, 0.75)]:
    dlt, se, z = gain(hi, lo); R[f'gain{int(lo*100)}'] = (dlt, se, z)
    print(f'gain {int(lo*100)}% -> 100%: {dlt:+.3f}  SE {se:.3f}  z = {z:.1f}')


# ## 8. Errors, stacking, collapsed binary (paper Sections 3.2-3.4, Table 5)


def err_report(name, y, Ps):
    cms = np.array([confusion_matrix(y, P.argmax(1)) for P in Ps])
    f1s = np.array([f1_score(y, P.argmax(1), average=None) for P in Ps])
    rec = np.array([recall_score(y, P.argmax(1), average=None) for P in Ps])
    adj = [(c[0, 1] + c[1, 0] + c[1, 2] + c[2, 1]) / (c.sum() - np.trace(c)) for c in cms]
    print(f'\n{name}: mean confusion matrix over {len(Ps)} seeds (rows true, cols predicted)'); print(np.round(cms.mean(0), 1))
    print('per-class F1    ', np.round(f1s.mean(0), 3), '±', np.round(f1s.std(0, ddof=1), 3))
    print('per-class recall', np.round(rec.mean(0), 3), '±', np.round(rec.std(0, ddof=1), 3))
    print('macro F1 from per-class means: %.3f' % f1s.mean(0).mean())
    print('share of errors between adjacent classes: %.3f ± %.3f' % (np.mean(adj), np.std(adj, ddof=1)))
    return dict(cm=cms.mean(0), f1=f1s.mean(0), f1_sd=f1s.std(0, ddof=1), rec=rec.mean(0), adj=(np.mean(adj), np.std(adj, ddof=1)))
R['errA'] = err_report('A (436)', yA, PA)
R['errB'] = err_report('B (235)', yB, PB)
gap = R['errA']['f1'].mean() - R['errB']['f1'].mean()
R['gap_share'] = (R['errA']['f1'] - R['errB']['f1']) / 3 / gap
print('\nmacro-F1 gap A - B = %.3f; share from CN / MCI / AD = %s' % (gap, np.round(R['gap_share'], 2)))

# stacking (log-probabilities), per seed
age_B = B[['Age']].values; st = []
for P in PB:
    lp   = np.log(P + 1e-6)
    only = auc(yB, lr_oof(lp, yB, cvB)); both = auc(yB, lr_oof(np.column_stack([age_B, lp]), yB, cvB))
    st.append((auc(yB, P), only, both))
st = np.array(st); R['stack'] = st
print('\nstacking (mean over seeds): raw MRI %.3f | LR on log-probs %.3f | LR on age+log-probs %.3f | age added %+.3f (per seed %s)'
      % (*st.mean(0), (st[:, 2] - st[:, 1]).mean(), np.round(st[:, 2] - st[:, 1], 3)))

# 3-class predictions collapsed to CN vs impaired, no retraining
yB2 = (yB > 0).astype(int)
f1c = [f1_score(yB2, (P.argmax(1) > 0).astype(int), average='macro') for P in PB]
auc_c = [roc_auc_score(yB2, 1 - P[:, 0]) for P in PB]
R['collapsed'] = (np.mean(f1c), np.std(f1c, ddof=1), np.mean(auc_c), np.std(auc_c, ddof=1))
print('collapsed to binary: macro F1 %.3f ± %.3f | AUC %.3f ± %.3f' % R['collapsed'])


# ## 9. Seed-42 run (paper Section 2.5 and the fold-spread sentence in 3.2)
# Only used to state that seed 42 was a favourable draw (AUC 0.722, above all five new seeds) and for the fold-to-fold spread. Not used for any headline number.


f42 = oof_file('B', 'sqrt', 42)
if os.path.exists(f42):
    P42 = np.load(f42)
    fold = [auc(yB[te], P42[te]) for _, te in cvB]
    R['s42'] = dict(auc=auc(yB, P42), ad=recall_score(yB, P42.argmax(1), average=None)[2], folds=fold, spread=max(fold) - min(fold))
    print('seed 42: pooled AUC %.3f, AD recall %.3f, fold AUCs %s (range %.3f)' % (R['s42']['auc'], R['s42']['ad'], np.round(fold, 3), R['s42']['spread']))
    print('five new seeds pooled AUC:', np.round([auc(yB, P) for P in PB], 3), '-> seed 42 is above all of them:', all(R['s42']['auc'] > auc(yB, P) for P in PB))
else:
    print('seed-42 file not found; skipping')


# ## 10. Figures
# Figure 1: macro AUC, age-only vs imaging (five-seed values). Then a grid of example input slices per class (axial-orientation evidence; optional figure).


import matplotlib.pyplot as plt
rows_ = [('Confounded cohort\n(all 436 sessions)', R['A all']),
         ('Confounded-cohort model,\nCDR-rated only (235)', R['A rated']),
         ('Corrected cohort\n(235 participants)', R['B all'])]
INK, MUTED, GRID, C_MRI, C_AGE = '#0b0b0b', '#52514e', '#e4e3df', '#2a78d6', '#eb6834'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9})
fig, ax = plt.subplots(figsize=(6.3, 2.9), dpi=300)
for i, (name, r) in enumerate(rows_):
    yy = len(rows_) - 1 - i
    for val, c, col, off, lbl in [(r['age'], r['age_ci'], C_AGE, 0.13, 'Age only'), (r['mri'], r['mri_ci'], C_MRI, -0.13, 'Imaging model (mean of 5 seeds)')]:
        ax.plot(c, [yy + off] * 2, color=col, lw=2, solid_capstyle='round', zorder=2)
        ax.plot(val, yy + off, 'o', ms=8, color=col, mec='white', mew=2, zorder=3, label=lbl if i == 0 else None)
        ax.text(c[1] + 0.008, yy + off, f'{val:.3f}', va='center', fontsize=8, color=INK)
ax.axvline(0.5, color=MUTED, lw=1, ls=(0, (3, 3)), zorder=1)
ax.text(0.503, len(rows_) - 0.45, 'chance', fontsize=7.5, color=MUTED, va='bottom')
ax.set_yticks(range(len(rows_))); ax.set_yticklabels([n for n, _ in rows_][::-1], color=INK)
ax.set_xlim(0.48, 0.96); ax.set_ylim(-0.6, len(rows_) - 0.35)
ax.set_xlabel('Macro AUC (95% bootstrap CI)', color=MUTED); ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ['top', 'right', 'left']: ax.spines[s].set_visible(False)
ax.spines['bottom'].set_color(GRID); ax.tick_params(colors=MUTED, length=0)
ax.legend(frameon=False, loc='lower center', bbox_to_anchor=(0.62, 1.0), ncol=2, fontsize=8, handletextpad=0.3)
plt.tight_layout(); plt.savefig(f'{ROOT}/figure1_auc.png', dpi=300); plt.savefig(f'{ROOT}/figure1_auc.pdf'); plt.show()


if IMGS is not None:
    names = ['CN', 'MCI (CDR 0.5)', 'AD (CDR ≥ 1)']
    fig, ax = plt.subplots(3, 4, figsize=(6.3, 5.0), dpi=300)
    for r_ in range(3):
        for c_, idx in enumerate(B.index[B['label'] == r_][:4]):
            ax[r_, c_].imshow(IMGS[B.loc[idx, 'img_idx']], cmap='gray')
            ax[r_, c_].set_xticks([]); ax[r_, c_].set_yticks([])
            for s in ax[r_, c_].spines.values(): s.set_visible(False)
        ax[r_, 0].set_ylabel(names[r_], fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(ROOT, 'figure_slices.png'), dpi=300); plt.show()
else:
    print('npz not present here: slice figure skipped')


# ## 11. Paper-number ledger
# `PAPER` holds the number as currently written in the draft. PASS means the notebook reproduces it to the precision printed in the paper (±0.0006 for 3-decimal values). Edit `PAPER` when you edit the paper.


CH = []
def chk(label, got, paper, tol=0.0006):
    CH.append((label, float(got), float(paper), abs(got - paper) <= tol))

# ---- Table 2 / Section 2.1 -------------------------------------------------
t2 = {'A': A.groupby('label')['Age'].agg(['mean', 'std']), 'B': B.groupby('label')['Age'].agg(['mean', 'std'])}
for coh, rows in [('A', [(0, 43.8, 23.8), (1, 76.2, 7.2), (2, 78.0, 6.9)]), ('B', [(0, 69.1, 13.9), (1, 76.2, 7.2), (2, 78.0, 6.9)])]:
    for k, mu, sd in rows:
        chk(f'Table 2 {coh} class {k} mean age', t2[coh].loc[k, 'mean'], mu, 0.05); chk(f'Table 2 {coh} class {k} SD age', t2[coh].loc[k, 'std'], sd, 0.05)
chk('majority baseline B', np.bincount(yB).max() / len(yB), 0.574); chk('majority baseline A', np.bincount(yA).max() / len(yA), 0.771)

# ---- Section 2.4 / 3.1 ------------------------------------------------------
chk('original split train', R['orig_split'][0], 305, 0); chk('original split val', R['orig_split'][1], 65, 0); chk('original split test', R['orig_split'][2], 66, 0)
chk('original: people split across partitions', R['orig_people_split'], 7, 0); chk('original: test scans with person in train/val', R['orig_test_leak'], 3, 0)

# ---- Table 3 ----------------------------------------------------------------
PAPER3 = {  # key: (age, age_ci, mri, mri_ci, diff, diff_ci)
 'A all':   (.826, (.793, .857), .847, (.815, .878), .021, (-.010, .051)),
 'A rated': (.617, (.557, .672), .693, (.636, .749), .076, (.018, .132)),
 'B all':   (.628, (.567, .686), .693, (.642, .744), .065, (.012, .122)),
 'B 60':    (.519, (.457, .586), .623, (.569, .680), .104, (.035, .171))}
for k, (ag, agc, mr, mrc, df_, dfc) in PAPER3.items():
    r = R[k]
    chk(f'T3 {k} age', r['age'], ag); chk(f'T3 {k} age CI lo', r['age_ci'][0], agc[0]); chk(f'T3 {k} age CI hi', r['age_ci'][1], agc[1])
    chk(f'T3 {k} MRI', r['mri'], mr);  chk(f'T3 {k} MRI CI lo', r['mri_ci'][0], mrc[0]); chk(f'T3 {k} MRI CI hi', r['mri_ci'][1], mrc[1])
    chk(f'T3 {k} diff', r['diff'], df_); chk(f'T3 {k} diff CI lo', r['diff_ci'][0], dfc[0]); chk(f'T3 {k} diff CI hi', r['diff_ci'][1], dfc[1])
chk('B age>=60 CN count', R['B60_classes'][0], 98, 0); chk('B age>=60 MCI count', R['B60_classes'][1], 70, 0); chk('B age>=60 AD count', R['B60_classes'][2], 30, 0)
chk('A MRI SD across seeds', R['A all']['mri_sd'], .007); chk('B MRI SD across seeds', R['B all']['mri_sd'], .011)
chk('B MRI seed min', min(R['B all']['per_seed']), .677); chk('B MRI seed max', max(R['B all']['per_seed']), .705)
chk('A accuracy min over seeds', min(R['A_acc_per_seed']), .748); chk('A accuracy max over seeds', max(R['A_acc_per_seed']), .768)
chk('A: age share of margin (94%)', 100 * R['A_age_share_of_margin'], 94, 0.5)
chk('B accuracy (mean of seeds)', np.mean([accuracy_score(yB, P.argmax(1)) for P in PB]), .556); chk('B macro F1 (3.2 text)', R['T4']['sqrt']['f1'][0], .439)

# ---- Table 4 ----------------------------------------------------------------
PAPER4 = {'full': dict(acc=(.504, .019), f1=(.435, .020), auc=(.685, .013), ad=(.473, .049)),
          'sqrt': dict(acc=(.556, .016), f1=(.439, .022), auc=(.693, .011), ad=(.227, .055)),
          'none': dict(acc=(.573, .014), f1=(.396, .025), auc=(.698, .010), ad=(.073, .043))}
for w, mets in PAPER4.items():
    for k, (mu, sd) in mets.items():
        chk(f'T4 {w} {k} mean', R['T4'][w][k][0], mu); chk(f'T4 {w} {k} SD', R['T4'][w][k][1], sd)
chk('accuracy range across schemes (pts)', R['acc_range_pts'], 6.9, 0.06); chk('AUC range across schemes', R['auc_range'], .013)
chk('AD identified, none (of 30)', R['T4']['none']['ad'][0] * 30, 2, 0.5); chk('AD identified, full (of 30)', R['T4']['full']['ad'][0] * 30, 14, 0.5)

# ---- Learning curve -----------------------------------------------------------
for f, (mu, sd, f1, ad) in {25: (.650, .031, .442, .267), 50: (.674, .020, .450, .300), 75: (.690, .013, .451, .300), 100: (.693, .011, .439, .227)}.items():
    r = R[f'LC{f}']; chk(f'LC {f}% AUC', r[0], mu); chk(f'LC {f}% SD', r[1], sd); chk(f'LC {f}% macro F1', r[2], f1); chk(f'LC {f}% AD recall', r[3], ad)
chk('gain 50->100', R['gain50'][0], .019); chk('gain 50->100 SE', R['gain50'][1], .010); chk('gain 50->100 z', R['gain50'][2], 1.9, 0.05); chk('gain 75->100', R['gain75'][0], .003)

# ---- Table 5 / error structure -------------------------------------------------
for (i, j), v in {(0, 0): 98.6, (0, 1): 26.0, (0, 2): 10.4, (1, 0): 31.0, (1, 1): 25.2, (1, 2): 13.8, (2, 0): 9.0, (2, 1): 14.2, (2, 2): 6.8}.items():
    chk(f'Table 5 B [{i},{j}]', R['errB']['cm'][i, j], v, 0.05)
for k, v in enumerate([.721, .371, .224]): chk(f'B per-class F1 {k}', R['errB']['f1'][k], v)
for k, v in enumerate([.880, .454, .246]): chk(f'A per-class F1 {k}', R['errA']['f1'][k], v)
chk('B adjacent-error share', R['errB']['adj'][0], .814); chk('A adjacent-error share', R['errA']['adj'][0], .825)
chk('B macro F1 (per-class mean)', R['errB']['f1'].mean(), .439); chk('A macro F1 (per-class mean)', R['errA']['f1'].mean(), .527)
chk('gap share CN (~60%)', 100 * R['gap_share'][0], 60, 2); chk('gap share MCI (~30%)', 100 * R['gap_share'][1], 30, 2)

# ---- stacking, collapsed, seed 42 -------------------------------------------------
chk('stack raw MRI', R['stack'][:, 0].mean(), .693); chk('stack LR on log-probs', R['stack'][:, 1].mean(), .684); chk('stack LR on age+log-probs', R['stack'][:, 2].mean(), .663)
dd = R['stack'][:, 2] - R['stack'][:, 1]; chk('stack age effect mean', dd.mean(), -.021); chk('stack age effect min', dd.max(), -.018); chk('stack age effect max', dd.min(), -.025)
chk('collapsed macro F1', R['collapsed'][0], .666); chk('collapsed F1 SD', R['collapsed'][1], .025); chk('collapsed AUC', R['collapsed'][2], .739)
if 's42' in R:
    chk('seed-42 pooled AUC', R['s42']['auc'], .722); chk('seed-42 fold spread', R['s42']['spread'], .127); chk('seed-42 AD recall', R['s42']['ad'], .367)
    chk('seed-42 fold AUC min', min(R['s42']['folds']), .665); chk('seed-42 fold AUC max', max(R['s42']['folds']), .792)

bad = [c for c in CH if not c[3]]
print(f'{len(CH) - len(bad)} / {len(CH)} numbers reproduce the paper draft')
for lab, got, paper, ok in bad: print(f'  FAIL  {lab}: computed {got:.4f}, paper {paper}')
with open(f'{ROOT}/numbers_ledger.md', 'w') as fh:
    fh.write('| number | computed | paper draft | status |\n|---|---|---|---|\n')
    for lab, got, paper, ok in CH: fh.write(f'| {lab} | {got:.4f} | {paper} | {"PASS" if ok else "FAIL"} |\n')
print('wrote', f'{ROOT}/numbers_ledger.md')


# ## 12. Release files and checkpoint metadata (paper Declarations)
# Writes (a) one `.npz` with participant IDs, labels, fold assignments and all five-seed predictions; (b) a CSV with cohort membership and folds;
# (c) patches the metadata of the released checkpoint **without retraining** (same weights; removes "age-matched"; replaces the seed-42 CV numbers with the five-seed means).
# Confirm which `.pt` the public demo loads: it must be the single-slice v3 model, not the 3-channel v2 files from `aineuro2.ipynb`.


def fold_ids(folds, n):
    f = np.full(n, -1)
    for k, (_, te) in enumerate(folds): f[te] = k
    return f
fA, fB = fold_ids(cvA, len(A)), fold_ids(cvB, len(B))
np.savez_compressed(f'{ROOT}/oof_release_five_seeds.npz',
    ids_A=A['ID'].values, labels_A=yA, fold_A=fA, ids_B=B['ID'].values, labels_B=yB, fold_B=fB, seeds=np.array(SEEDS),
    A_sqrt=np.stack(PA), B_sqrt=np.stack(PB), B_full=np.stack(PBfull), B_none=np.stack(PBnone),
    **{f'B_sqrt_frac{int(f * 100)}': np.stack(LC[f]) for f in FRACS if f < 1.0})
cohort = A[['ID', 'subject', 'Age', 'CDR', 'label']].rename(columns={'label': 'label_A'}).assign(fold_A=fA)
cohort['in_cohort_B'] = A['CDR'].notna().values
cohort['label_B'] = np.where(A['CDR'].notna(), yA, -1)
bmap = dict(zip(B['ID'], fB)); cohort['fold_B'] = cohort['ID'].map(bmap).fillna(-1).astype(int)
cohort.to_csv(f'{ROOT}/cohorts_and_folds.csv', index=False)
print('wrote oof_release_five_seeds.npz and cohorts_and_folds.csv;  rows A/B:', len(A), len(B))


# final released model: main configuration, seed 42, trained on all 235 cohort-B participants (no held-out estimate; its expected
# performance is the cross-validated five-seed mean). Trained here if missing; otherwise its metadata is refreshed. Same weights either way.
import importlib.util
CK = os.path.join(ROOT, 'alz_resnet18_3class_v3.pt')
T = R['T4']['sqrt']
META = dict(arch='resnet18', classes=['CN', 'MCI', 'AD'], n_classes=3, n_train=len(B),
            cv={'accuracy': float(round(T['acc'][0], 3)), 'macro_f1': float(round(T['f1'][0], 3)), 'auc': float(round(T['auc'][0], 3)),
                'auc_sd_over_seeds': float(round(T['auc'][1], 3)), 'folds': 5, 'seeds': 5,
                'note': 'mean of five seeds, cross-validated on the 235 CDR-rated participants'},
            cohort=('OASIS-1, CDR-rated participants only (n=235: 135 CN, 70 MCI, 30 AD). MCI = CDR 0.5 proxy, not a clinical diagnosis. '
                    'Not age-matched (mean age CN 69.1, MCI 76.2, AD 78.0).'),
            input='single middle axial T1 slice, T88 atlas-registered, skull-stripped, 224x224, grey copied to 3 channels, ImageNet normalisation',
            note='Research prototype. Not a diagnostic tool.')
if importlib.util.find_spec('torch') is None:
    print('torch not installed here: final-model step skipped')
else:
    import torch
    if os.path.exists(CK):
        ck = torch.load(CK, map_location='cpu', weights_only=False); ck.update(META)
        torch.save(ck, CK.replace('.pt', '_meta5seed.pt')); print('metadata refreshed ->', CK.replace('.pt', '_meta5seed.pt'))
    elif RUN_TRAINING and IMGS is not None and (torch.cuda.is_available() or ALLOW_CPU_TRAINING):
        final = train_model(B['img_idx'].values, yB, 3, 42, 'sqrt')
        sd = {k: v.cpu() for k, v in final.state_dict().items()}
        torch.save({'state_dict': sd, **META}, CK); print('trained and saved', CK)
        if PRETRAINED:   # check the Section 2.2 claim: stem weights never change, its BN running statistics do
            ref = models.resnet18(weights='IMAGENET1K_V1').state_dict()
            for k in ['conv1.weight', 'bn1.weight', 'bn1.bias', 'bn1.running_mean']:
                print(f'{k:<18}', 'unchanged' if torch.equal(sd[k], ref[k]) else 'changed')
    else:
        print('final model not trained here (needs the npz and a GPU, or ALLOW_CPU_TRAINING)')
    if os.path.exists(CK): print(META['cv'])
