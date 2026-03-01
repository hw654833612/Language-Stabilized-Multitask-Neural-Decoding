#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 14 13:33:30 2019

@author: lembert
"""
import sys
import json
import numpy as np

from MTD_parameters import PARAMS

sys.path.append("../../Task00_Functions")

from hwdlbox_20200606.py001_Mkdir import mkdir

vocabs = {'category': {}, 'semantic': {}, 'caption': {}}


# =============================================================
# =============================================================
""" 读取：image category (from coco) """
path = r"../../Task00_dataset/Natural-Scenes-Dataset/NSD-Code/step00_cocodataset" \
       r"/annotations_trainval2017/annotations/instances_val2017.json"

coco_cat = json.load(open(path, "r", encoding="utf-8"))
coco_cat = coco_cat['categories']

# -----------------------------------------------------------
id2cat = [x['supercategory'] for i, x in enumerate(coco_cat)]  # 'supercategory', 'name'
print(id2cat)
id2cat = PARAMS['ID2CAT']


cat2id = [(v, k) for k, v in id2cat.items()]
cat2id = dict(cat2id)

vocabs['category']['coco_cat'] = coco_cat
vocabs['category']['id2cat'] = id2cat
vocabs['category']['cat2id'] = cat2id
vocabs['category']['cat_size'] = len(cat2id)

# -----------------------------------------------------------
id2smt = []
[id2smt.append(x['name']) for x in coco_cat if x['name'] not in id2smt]  # 'supercategory', 'name'

id2smt = [(i, x) for i, x in enumerate(id2smt)]
id2smt = dict(id2smt)

smt2id = [(v, k) for k, v in id2smt.items()]
smt2id = dict(smt2id)

vocabs['semantic']['coco_cat'] = coco_cat
vocabs['semantic']['id2smt'] = id2smt
vocabs['semantic']['smt2id'] = smt2id
vocabs['semantic']['smt_size'] = len(smt2id)

# =============================================================
# =============================================================
""" 读取：image caption """
data_text = []
for i in range(8):
    try:
        path_root = f"../../Task00_dataset/Natural-Scenes-Dataset/NSD-Code/step02_readData/subj{i+1:02d}"
        temp = list(np.load(f'{path_root}/cap/data_cap.npy', allow_pickle=True))
        data_text.extend(temp)
    except Exception as err:
        print(f"err: {err}")


""" 获取：特殊符号 """
com_chars = [x for x in " abcdefghijklmnopqrstuvwxyz"]
spe_chars = []
for texts in data_text:
    for text in texts:
        text = text.replace("\n", ' ')
        text = ' '.join(text.split())
        text = text.lower()
        spe_chars.extend([x for x in text if x not in com_chars])

temp = []
[temp.append(x) for x in spe_chars if x not in temp]
spe_chars = temp


spe_chars.sort()
vocabs['caption']['com_chars'] = com_chars
vocabs['caption']['spe_chars'] = spe_chars


""" 读取：按照特殊字符，标准化 data_text """
data_text_norm = []
for texts in data_text:
    temp = []
    for text in texts:
        for sc in spe_chars:
            if sc in text:
                text = text.replace(sc, f' {sc} ')
        text = ' '.join(text.split())
        temp.append(text)
    data_text_norm.append(temp)


""" 统计：单词次数 """
counter = {}
for texts in data_text_norm:
    for text in texts:
        text = ' '.join(text.split())
        for word in text.split():
            if word in counter.keys():
                counter[word.lower()] += 1
            else:
                counter[word.lower()] = 1
counter_spe_chars = [(k, v) for k, v in counter.items() if k in spe_chars]
counter_spe_chars = sorted(counter_spe_chars, key=lambda a: a[0])
counter_spe_chars = dict(counter_spe_chars)

counter_words = [(k, v) for k, v in counter.items() if k not in spe_chars]
counter_words = sorted(counter_words, key=lambda a: a[1], reverse=True)
counter_words = dict(counter_words)

vocabs['caption']['counter_spe_chars'] = counter_spe_chars
vocabs['caption']['counter_words'] = counter_words
vocabs['caption']['counter_tokens'] = dict(**{'<unk>': 0, '<sos>': 0, '<eos>': 0,
                                              '<subj>': 0, '<cls>': 0, '<smt>': 0, '<rcs>': 0, '<lgg>': 0},
                                              **counter_spe_chars,
                                              **counter_words)


id2tokens = dict([(i, k) for i, k in enumerate(vocabs['caption']['counter_tokens'].keys())])
tokens2id = dict([(v, k) for k, v in id2tokens.items()])
vocabs['caption']['id2tokens'] = id2tokens
vocabs['caption']['tokens2id'] = tokens2id
vocabs['caption']['tokens_size'] = len(tokens2id)


# =============================================================
# =============================================================
""" 保存：dict """
path = mkdir('./results/prepared_data')
json.dump(vocabs, open(PARAMS['PATH_VOCAB'], 'w', encoding='utf-8'))


print("done")
