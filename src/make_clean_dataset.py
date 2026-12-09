"""
make_clean_dataset.py
Deduplicate the Indonesian-English code-mixed cyberbullying corpus and build a
leakage-free (source-disjoint at the text level) stratified split.

Input : train/val/test .xlsx with columns
        [tweet_clean, tweet_clean_codemixed, lang_per_word, tweet_for_model, label]
Output: clean_dataset/{train,val,test}_clean.xlsx  +  clean_dataset/dataset_clean_full.csv
"""
import pandas as pd, numpy as np, os
from sklearn.model_selection import train_test_split

KEY='tweet_clean_codemixed'          # dedup key (matches the duplicate audit reported in the paper)
SEED=42
RATIO=(0.64,0.16,0.20)               # train/val/test, same as the original study

def main(train='train.xlsx',val='val.xlsx',test='test.xlsx',outdir='clean_dataset'):
    os.makedirs(outdir,exist_ok=True)
    df=pd.concat([pd.read_excel(train),pd.read_excel(val),pd.read_excel(test)],ignore_index=True)
    n0=len(df)
    df[KEY]=df[KEY].fillna('').astype(str).str.strip()

    # 1) drop exact duplicates on the text key (keep first occurrence)
    df=df.drop_duplicates(subset=KEY,keep='first').reset_index(drop=True)
    n1=len(df)

    # 2) drop texts with conflicting labels (same text, both classes)
    confl=df.groupby(KEY)['label'].nunique()
    bad=set(confl[confl>1].index)
    df=df[~df[KEY].isin(bad)].reset_index(drop=True)
    n2=len(df)

    # 3) stratified, text-disjoint re-split (texts are now unique -> no leakage possible)
    tr,tmp=train_test_split(df,test_size=1-RATIO[0],stratify=df['label'],random_state=SEED)
    rel=RATIO[2]/(RATIO[1]+RATIO[2])
    va,te=train_test_split(tmp,test_size=rel,stratify=tmp['label'],random_state=SEED)

    # 4) verify zero cross-split overlap
    s=lambda d:set(d[KEY])
    assert not (s(tr)&s(va)) and not (s(tr)&s(te)) and not (s(va)&s(te)), 'leakage remains!'

    for name,d in [('train',tr),('val',va),('test',te)]:
        d.reset_index(drop=True).to_excel(f'{outdir}/{name}_clean.xlsx',index=False)
    df.to_csv(f'{outdir}/dataset_clean_full.csv',index=False)

    print(f'original rows            : {n0}')
    print(f'after exact dedup        : {n1}  (removed {n0-n1} duplicate copies)')
    print(f'after label-conflict drop: {n2}  (removed {n1-n2} conflicting-label rows)')
    print(f'final split  train/val/test = {len(tr)}/{len(va)}/{len(te)}')
    for name,d in [('train',tr),('val',va),('test',te)]:
        b=d['label'].value_counts(normalize=True).round(4).to_dict()
        print(f'  {name:5s}: n={len(d):5d}  balance={b}')
    print('cross-split text overlap : 0 (verified)')

if __name__=='__main__':
    main()
