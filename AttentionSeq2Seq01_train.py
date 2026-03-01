#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 14 16:21:16 2019

@author: wei huang
"""

import sys
import codecs
import os
import random

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from MTD_BaseFunctions import get_batch_datasets, get_Tbatch_datasets, is_readback_data
from MTD_StandFunctions import stand_datasets
from MTD_functions import mAP
from MTD_models import MTD_MODEL
from MTD_parameters import PARAMS

sys.path.append("../../Task00_Functions")

from hwdlbox_20200606.py001_Mkdir import mkdir

config = tf.ConfigProto()
config.gpu_options.allow_growth = True


os.environ['CUDA_VISIBLE_DEVICES'] = '1'
slim = tf.contrib.slim


# # =========================================================================
# # =========================================================================
# # 构建词典
# if not os.path.exists(PARAMS['PATH_VOCAB']):
#     print("构建词典：开始...")
#     os.system('/home/lembert/anaconda3/envs/MTVD2/bin/python step01_GenerateVocab.py')
#     print("构建词典：完成！！！")
# else:
#     print("已存在字典，不需要重复构建！！！")


def visualization(batch_img, batch_cat, batch_smt, batch_cap):
    PATH_visualization = mkdir('./visualization')
    for i in range(len(batch_img)):
        plt.subplot(221)
        plt.title(f"cat: {batch_cat[i]}")

        plt.subplot(222)
        plt.title(f"smt: {', '.join(batch_smt[i])}")

        plt.subplot(223)
        plt.title(f"sent: {batch_cap[i]}")

        plt.subplot(224)
        plt.imshow(batch_img[i])

        plt.axis('off')
        plt.xticks([])
        plt.yticks([])

        plt.savefig(f'{PATH_visualization}/pic-{i:05d}.png')

        plt.close()
    return


def get_data(params, subjs):
    # 随机读取批量数据
    batch_subj, batch_beta, batch_img, batch_cat, batch_smt, batch_cap, batch_img_emb, batch_text_emb, batch_ldm_c \
        = get_batch_datasets(params, subjs)

    # # 可视化
    # visualization(batch_img, batch_cat, batch_smt, batch_cap)

    # 标准化数据
    batch_subj, batch_beta, batch_beta_size, \
    batch_img, batch_cat, batch_smt, \
    batch_cap, batch_cap_label, batch_cap_size, vocab, \
    batch_img_emb, batch_text_emb, batch_ldm_c \
        = stand_datasets(batch_subj, batch_beta, batch_img, batch_cat, batch_smt, batch_cap, batch_img_emb, batch_text_emb, batch_ldm_c)

    """ Multitasking torken """
    batch_mt = np.zeros([batch_beta.shape[0], 5])
    batch_mt[:, 0] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<subj>']]
    batch_mt[:, 1] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<cls>']]
    batch_mt[:, 2] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<smt>']]
    batch_mt[:, 3] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<rcs>']]
    batch_mt[:, 4] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<lgg>']]
    batch_mt = np.int32(batch_mt)

    return batch_subj, batch_beta, batch_beta_size, \
           batch_img, batch_cat, batch_smt, \
           batch_cap, batch_cap_label, batch_cap_size, vocab, \
           batch_img_emb, batch_text_emb, \
           batch_mt, batch_ldm_c


def get_test_data(params, subjs):
    # 随机读取批量数据
    batch_subj, batch_beta, batch_img, batch_cat, batch_smt, batch_cap, batch_img_emb, batch_text_emb, batch_ldm_c \
        = get_Tbatch_datasets(params, subjs)

    # # 可视化
    # visualization(batch_img, batch_cat, batch_smt, batch_cap)

    # 标准化数据
    batch_subj, batch_beta, batch_beta_size, \
    batch_img, batch_cat, batch_smt, \
    batch_cap, batch_cap_label, batch_cap_size, vocab, \
    batch_img_emb, batch_text_emb, batch_ldm_c \
        = stand_datasets(batch_subj, batch_beta, batch_img, batch_cat, batch_smt, batch_cap, batch_img_emb, batch_text_emb, batch_ldm_c)

    """ Multitasking torken """
    batch_mt = np.zeros([batch_beta.shape[0], 5])
    batch_mt[:, 0] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<subj>']]
    batch_mt[:, 1] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<cls>']]
    batch_mt[:, 2] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<smt>']]
    batch_mt[:, 3] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<rcs>']]
    batch_mt[:, 4] = batch_beta.shape[0] * [vocab['caption']['tokens2id']['<lgg>']]
    batch_mt = np.int32(batch_mt)

    return batch_subj, batch_beta, batch_beta_size, \
           batch_img, batch_cat, batch_smt, \
           batch_cap, batch_cap_label, batch_cap_size, vocab, \
           batch_img_emb, batch_text_emb, \
           batch_mt, batch_ldm_c


# 读取样本
print(f"== TRAIN_DATA ==")
batch_subj, batch_beta, batch_beta_size, \
    batch_img, batch_cat, batch_smt, \
    batch_cap, batch_cap_label, batch_cap_size, vocab, \
    batch_img_emb, batch_text_emb, \
    batch_mt, batch_ldm_c = get_data(params=PARAMS, subjs=PARAMS['SUBJ'])


TEST_DATA = {}
for subj in PARAMS['SUBJ']:
    print(f"== TEST_DATA: {subj} ==")
    TEST_DATA[subj] = get_test_data(params=PARAMS, subjs=[subj])


print("读取批量数据：完成！！！")


"""========================================================================="""
"""========================================================================="""
subj = tf.placeholder(tf.int32, [None], name='subj')
image = tf.placeholder(tf.float32, [None, PARAMS['IMG_SHAPE'][0], PARAMS['IMG_SHAPE'][1], 3], name='image')
noise = tf.placeholder(tf.float32, [None, 256], name='noise')
fmri = tf.placeholder(tf.float32, [None, batch_beta.shape[1], PARAMS['BETA_LENGTH']], name='fmri')
fmri_size = tf.placeholder(tf.int32, [None], name='fmri_size')
sentence = tf.placeholder(tf.int32, [None, None], name='sentence')
sentence_label = tf.placeholder(tf.int32, [None, None], name='sentence_label')
sentence_size = tf.placeholder(tf.int32, [None], name='sentence_size')
multitasking = tf.placeholder(tf.int32, [None, 5], name='multitasking')
cat_label = tf.placeholder(tf.float32, [None, batch_cat.shape[1]], name='cat_label')
smt_label = tf.placeholder(tf.float32, [None, batch_smt.shape[1]], name='smt_label')
ldm_c = tf.placeholder(tf.float32, [None, batch_ldm_c.shape[1], batch_ldm_c.shape[2]], name='ldm_c')

Tsubj = tf.placeholder(tf.int32, [None], name='Tsubj')
Timage = tf.placeholder(tf.float32, [None, PARAMS['IMG_SHAPE'][0], PARAMS['IMG_SHAPE'][1], 3], name='Timage')
Tnoise = tf.placeholder(tf.float32, [None, 256], name='Tnoise')
Tfmri = tf.placeholder(tf.float32, [None, batch_beta.shape[1], PARAMS['BETA_LENGTH']], name='Tfmri')
Tfmri_size = tf.placeholder(tf.int32, [None], name='Tfmri_size')
Tmultitasking = tf.placeholder(tf.int32, [None, 5], name='Tmultitasking')
Tcat_label = tf.placeholder(tf.float32, [None, batch_cat.shape[1]], name='Tcat_label')
Tsmt_label = tf.placeholder(tf.float32, [None, batch_smt.shape[1]], name='Tsmt_label')
Tldm_c = tf.placeholder(tf.float32, [None, batch_ldm_c.shape[1], batch_ldm_c.shape[2]], name='Tldm_c')


with tf.variable_scope('mtd_model', reuse=None, initializer=tf.random_uniform_initializer(-0.05, 0.05)):
    model = MTD_MODEL(fmri_time=batch_beta.shape[1],
                      fmri_space=PARAMS['BETA_LENGTH'],
                      hidden_size=PARAMS['HIDDEN_SIZE'],
                      num_layers=PARAMS['NUM_LAYERS'],
                      src_vocab_size=PARAMS['SRC_VOCAB_SIZE'],
                      trg_vocab_size=PARAMS['TRG_VOCAB_SIZE'],
                      keep_prob=PARAMS['KEEP_PROB'],
                      max_grad_norm=PARAMS['MAX_GRAD_NORM'],
                      maxlen2=PARAMS['maxlen2'],
                      num_blocks_decoder=PARAMS['num_blocks_decoder'],
                      num_heads=PARAMS['num_heads'],
                      training=True,
                      d_ff=PARAMS['d_ff'],
                      lr=PARAMS['lr'],
                      warmup_steps=PARAMS['warmup_steps'],
                      sos_id=PARAMS['SOS_ID'],
                      eos_id=PARAMS['EOS_ID'])
wt, \
Tcost_cls, Tacc_cls, Tdec_cls_label, \
Tcost_smt, Tdec_smt_label, \
Tcost_rcs, \
Tdec_ldm_c, Tcost_ldm_c, Tmes_ldm_c, Tloss_mean, Tloss_var, \
tvars_all, optim, g_optim, d_optim, \
cost, \
cost_cls, acc_cls, \
cost_smt, dec_smt_label, \
cost_rcs_g, cost_rcs_d, cost_rcs, \
dec_ldm_c, cost_ldm_c, mes_ldm_c, loss_mean, loss_var, \
cost_lgg = model.forward(Tsubj, Timage, Tnoise, Tfmri, Tfmri_size, Tmultitasking, Tcat_label, Tsmt_label, Tldm_c,
                         subj, image, noise, fmri, fmri_size, sentence, sentence_label, sentence_size, multitasking,
                         cat_label, smt_label, ldm_c)


"""%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"""
checkpoint_exclude_scopes = 'mtd_model,image_latent_extractor'
exclusions = None
if checkpoint_exclude_scopes:
    exclusions = [scope.strip() for scope in checkpoint_exclude_scopes.split(',')]
variables_to_restore = []
for var in slim.get_model_variables():
    excluded = False
    for exclusion in exclusions:
        if var.op.name.startswith(exclusion):
            excluded = True
    if not excluded:
        variables_to_restore.append(var)


"""%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%"""
sess = tf.Session(config=config)
saver = tf.train.Saver(max_to_keep=20)

PATH_subj = '-'.join(PARAMS['SUBJ'])

PATH_model = mkdir("./models/{}/{}/{}".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
ckpt = tf.train.get_checkpoint_state(PATH_model)
if ckpt and tf.train.checkpoint_exists(ckpt.model_checkpoint_path):
    print('Reloading model parameters.')
    saver = tf.train.Saver()
    saver.restore(sess, ckpt.model_checkpoint_path)
    print('complete reload.')
else:
    print('Created new model parameters.')
    sess.run(tf.global_variables_initializer())
    saver.save(sess, '{}/{}_ckpt'.format(PATH_model, PARAMS['MODEL']), global_step=0)
    print('Complete create.')


"""========================================================================="""
"""========================================================================="""
PATH_results = mkdir("./results/{}/{}/{}".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
PATH_results_CLS = mkdir("./results/{}/{}/{}/CLS".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
PATH_results_CLS_FIG_ACC = mkdir("./results/{}/{}/{}/CLS/FIG_ACC".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
PATH_results_SMT = mkdir("./results/{}/{}/{}/SMT".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
PATH_results_SMT_FIG_mAP = mkdir("./results/{}/{}/{}/SMT/FIG_mAP".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
PATH_results_RCS = mkdir("./results/{}/{}/{}/RCS".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
PATH_results_WOT = mkdir("./results/{}/{}/{}/WOT".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
PATH_results_WOT_FIG_WT = mkdir("./results/{}/{}/{}/WOT/FIG_WT".format(PATH_subj, PARAMS['ROI'], PARAMS['MODEL']))
NISD_train_results = codecs.open("{}/Step01_NISD_train_results.txt".format(PATH_results), 'a')


Tbatch_subj, Tbatch_beta, Tbatch_beta_size, \
    Tbatch_img, Tbatch_cat, Tbatch_smt, \
    Tbatch_cap, Tbatch_cap_label, Tbatch_cap_size, Tvocab, \
    Tbatch_img_emb, Tbatch_text_emb, \
    Tbatch_mt, Tbatch_ldm_c = TEST_DATA[PARAMS['SUBJ'][0]]  # &&&&&&&&&&&& 特别注意 &&&&&&&&&&&&&&&&&&&&&&&&&&


num_step, TEST_CLS_ACC, TEST_CLS_DECLAB, TEST_SMT_mAP, TEST_SMT_DECLAB, WT_TRAING = is_readback_data()


for epoch in range(num_step, 50000+1):
    """ number """
    batch_subj, batch_beta, batch_beta_size, \
    batch_img, batch_cat, batch_smt, \
    batch_cap, batch_cap_label, batch_cap_size, vocab, \
    batch_img_emb, batch_text_emb, \
    batch_mt, batch_ldm_c = get_data(PARAMS, subjs=PARAMS['SUBJ'])

    """ batch """
    Tbatch_noise = np.random.normal(loc=0.0, scale=1.0, size=(np.shape(Tbatch_img)[0], 256)).astype(np.float32)

    batch_subj = batch_subj
    batch_img = batch_img
    batch_noise = np.random.normal(loc=0.0, scale=1.0, size=(PARAMS['BATCH_SIZE'], 256)).astype(np.float32)
    batch_fMRI = batch_beta
    batch_fMRI_size = batch_beta_size
    batch_multitaking = batch_mt
    batch_cat_label = batch_cat
    batch_smt_label = batch_smt
    N_sub = random.randrange(5)
    batch_sentences = batch_cap
    batch_sentences_label = batch_cap_label
    batch_sentences_size = batch_cap_size
    batch_ldm_c = batch_ldm_c

    """ run """
    feed_dict = {Tsubj: Tbatch_subj, Timage: Tbatch_img, Tnoise: Tbatch_noise,
                 Tfmri: Tbatch_beta, Tfmri_size: Tbatch_beta_size,
                 Tmultitasking: Tbatch_mt,
                 Tcat_label: Tbatch_cat,
                 Tsmt_label: Tbatch_smt,
                 Tldm_c: Tbatch_ldm_c,
                 subj: batch_subj, image: batch_img, noise: batch_noise,
                 fmri: batch_fMRI, fmri_size: batch_fMRI_size,
                 sentence: batch_sentences, sentence_label: batch_sentences_label,
                 sentence_size: batch_sentences_size,
                 multitasking: batch_multitaking,
                 cat_label: batch_cat_label,
                 smt_label: batch_smt_label,
                 ldm_c: batch_ldm_c}

    _ = sess.run(optim,   feed_dict=feed_dict)
    # _, _ = sess.run([g_optim, d_optim], feed_dict=feed_dict)

    """ print """
    if epoch % 1 == 0:

        for subj_name in PARAMS['SUBJ']:
            Tbatch_noise = np.random.normal(loc=0.0, scale=1.0, size=(np.shape(Tbatch_img)[0], 256)).astype(np.float32)
            Tbatch_subj, Tbatch_beta, Tbatch_beta_size, \
                Tbatch_img, Tbatch_cat, Tbatch_smt, \
                Tbatch_cap, Tbatch_cap_label, Tbatch_cap_size, Tvocab, \
                Tbatch_img_emb, Tbatch_text_emb, \
                Tbatch_mt, Tbatch_ldm_c = TEST_DATA[subj_name]

            feed_dict = {Tsubj: Tbatch_subj, Timage: Tbatch_img, Tnoise: Tbatch_noise,
                         Tfmri: Tbatch_beta, Tfmri_size: Tbatch_beta_size,
                         Tmultitasking: Tbatch_mt,
                         Tcat_label: Tbatch_cat,
                         Tsmt_label: Tbatch_smt,
                         Tldm_c: Tbatch_ldm_c,
                         subj: batch_subj, image: batch_img, noise: batch_noise,
                         fmri: batch_fMRI, fmri_size: batch_fMRI_size,
                         sentence: batch_sentences, sentence_label: batch_sentences_label,
                         sentence_size: batch_sentences_size,
                         multitasking: batch_multitaking,
                         cat_label: batch_cat_label,
                         smt_label: batch_smt_label,
                         ldm_c: batch_ldm_c}

            WT, \
                TCc, TAc, Tdcl, \
                TCs, Tdsl, \
                TCr, \
                Tdlc, TClc, Tlmc, Tlm, Tlv, \
                C, \
                Cc, Ac, \
                Cs, dsl, \
                Crg, Crd, Cr, \
                dlc, Clc, lmc, lm, lv, \
                Cl \
                = sess.run([wt,
                            Tcost_cls, Tacc_cls, Tdec_cls_label,
                            Tcost_smt, Tdec_smt_label,
                            Tcost_rcs,
                            Tdec_ldm_c, Tcost_ldm_c, Tmes_ldm_c, Tloss_mean, Tloss_var,
                            cost,
                            cost_cls, acc_cls,
                            cost_smt, dec_smt_label,
                            cost_rcs_g, cost_rcs_d, cost_rcs,
                            dec_ldm_c, cost_ldm_c, mes_ldm_c, loss_mean, loss_var,
                            cost_lgg],
                feed_dict=feed_dict)

            WT_TRAING[subj_name].append(WT)

            """cls"""
            TEST_CLS_ACC[subj_name].append(TAc)
            TEST_CLS_DECLAB[subj_name].append(Tdcl)

            """smt"""
            mAPV = mAP(dsl, batch_smt_label)
            TmAPV = mAP(Tdsl, Tbatch_smt)
            TEST_SMT_mAP[subj_name].append(TmAPV)
            TEST_SMT_DECLAB[subj_name].append(Tdsl)

            # 'rcs-{:0.4f}-{:0.4f}-{:0.4f}-{:0.4f} | ' \
            # Crg, Crd, Cr, TCr,
            record = '{:03d}, {}, C={:0.4f} | ' \
                     'cls-{:0.4f}-{:0.4f}-{:0.4f}-{:0.4f} | ' \
                     'smt-{:0.4f}-{:0.4f}-{:0.4f}-{:0.4f} | ' \
                     'ldm_c-{:0.4f}-{:0.4f} {:0.4f}-{:0.4f} {:0.4f}-{:0.4f} {:0.4f}-{:0.4f} | ' \
                     'lgg-{:0.4f}'.format(epoch, subj_name, C,
                                          Cc, TCc, Ac, TAc,
                                          Cs, TCs, mAPV, TmAPV,
                                          Clc, TClc, lmc, Tlmc, lm, Tlm, lv, Tlv,
                                          Cl)
            NISD_train_results.writelines(record)
            NISD_train_results.write('\n')
            print(record)

            if epoch % 100 == 0:
                plt.plot(WT_TRAING[subj_name][-1][:, 0], lw=2)
                plt.grid(True, linestyle="--", alpha=0.5)
                plt.xlabel("Time")
                plt.ylabel("Weights")
                plt.savefig("{}/{}-WT_TRAING_{:03d}.png".format(PATH_results_WOT_FIG_WT, subj_name, epoch), dpi=100)
                plt.close()

                plt.plot(np.array(TEST_CLS_ACC[subj_name]), lw=2)
                plt.grid(True, linestyle="--", alpha=0.5)
                plt.xlabel("Epochs")
                plt.ylabel("Accuracy")
                plt.title("CLS")
                plt.savefig("{}/{}-TEST_CLS_ACC_{:03d}.png".format(PATH_results_CLS_FIG_ACC, subj_name, epoch), dpi=100)
                plt.close()

                plt.plot(np.array(TEST_SMT_mAP[subj_name]), lw=2)
                plt.grid(True, linestyle="--", alpha=0.5)
                plt.xlabel("Epochs")
                plt.ylabel("mAP")
                plt.title("SMT")
                plt.savefig("{}/{}-TEST_SMT_mAP_{:03d}.png".format(PATH_results_SMT_FIG_mAP, subj_name, epoch), dpi=100)
                plt.close()

    if epoch % 5000 == 0 and num_step != epoch:
        saver.save(sess, '{}/{}_ckpt'.format(PATH_model, PARAMS['MODEL']), global_step=epoch)

        np.save("{}/TEST_CLS_ACC.npy".format(PATH_results_CLS), TEST_CLS_ACC)
        np.save("{}/TEST_CLS_DECLAB.npy".format(PATH_results_CLS), TEST_CLS_DECLAB)
        np.save("{}/TEST_CLS_LAB.npy".format(PATH_results_CLS), Tbatch_cat)
        np.save("{}/TEST_SMT_mAP.npy".format(PATH_results_SMT), TEST_SMT_mAP)
        np.save("{}/TEST_SMT_DECLAB.npy".format(PATH_results_SMT), TEST_SMT_DECLAB)
        np.save("{}/TEST_SMT_LAB.npy".format(PATH_results_SMT), Tbatch_smt)
        np.save("{}/WT_TRAING.npy".format(PATH_results_WOT), WT_TRAING)
