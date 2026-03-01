#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Thu Jan  3 15:18:36 2019

@author: lembert
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn import metrics
from tensorflow.python.keras.utils import losses_utils
from tqdm import tqdm
import sys
sys.path.append("../../Task00_Functions")
from hwdlbox_20200606.tf007_SequenceModel import multihead_attention, ff
from hwdlbox_20200606.tf007_SequenceModel import positional_encoding, positional_encoding_encoder
from hwtensorlayer_20190103.activation import lrelu
from hwtensorlayer_20190103.cost import sigmoid_cross_entropy
from hwtensorlayer_20190103.layers import ConcatLayer, ReshapeLayer, ElementwiseLayer, UpSampling2dLayer
from hwtensorlayer_20190103.layers import ExpandDimsLayer, TileLayer, InputLayer, Conv2d, BatchNormLayer, DenseLayer
from hwtensorlayer_20190103.layers import set_name_reuse


def BiGRU(src_input, src_size, keep_prob, training, enc_cell_fw, enc_cell_bw):
    with tf.variable_scope("fmri_latent_extractor", reuse=tf.AUTO_REUSE):
        fmribiGRU = src_input
        fmribiGRU = tf.layers.dropout(fmribiGRU, rate=keep_prob, training=training)
        fmribiGRU_outputs, fmribiGRU_state = tf.nn.bidirectional_dynamic_rnn(enc_cell_fw, enc_cell_bw, fmribiGRU,
                                                                             src_size, dtype=tf.float32)
        fmri_feature0 = tf.concat([fmribiGRU_outputs[0], fmribiGRU_outputs[1]], -1)
        return fmri_feature0


def BERT(fmri_feature0, trg_embedding, multitasking, hidden_size, a_fmri, maxlen2, keep_prob, num_heads, training,
         d_ff):
    mt_emb = tf.nn.embedding_lookup(trg_embedding, multitasking)  # multitasking torken embbeding (N, T2, d_model)
    with tf.variable_scope('fmri_feature_encoder'):
        src_emb = tf.concat([mt_emb, fmri_feature0], 1)
        src_masks_fmri = tf.math.equal(src_emb, 0)  # (N, T1),  not used
        src_emb *= 2 * hidden_size ** 0.5  # scale  fmri
        src_emb += a_fmri * positional_encoding_encoder(src_emb, maxlen2)
        src_emb = tf.layers.dropout(src_emb, keep_prob, training=training)
        for i in range(3):
            with tf.variable_scope("num_blocks_{}".format(i), reuse=tf.AUTO_REUSE):
                src_emb = multihead_attention(queries=src_emb, keys=src_emb, values=src_emb,
                                              key_masks=src_masks_fmri, mask_key=False, num_heads=num_heads,
                                              dropout_rate=keep_prob, training=training, causality=False,
                                              scope="fmri_attention")
                src_emb = ff(src_emb, num_units=[d_ff, 2 * hidden_size], scope="fmri_feed_forward_network")
        fmri_feature = src_emb
        return fmri_feature


def FCsubj(fmri_feature, num_units):
    dec_subj_in = fmri_feature
    with tf.variable_scope('subject_decoder', reuse=tf.AUTO_REUSE):
        dec_subj = ff(dec_subj_in, num_units=num_units)
        dec_subj = tf.nn.sigmoid(dec_subj)
        return dec_subj


def FCldm_c(fmri_feature, num_units):
    dec_cls_in = fmri_feature
    with tf.variable_scope('ldm_c_decoder', reuse=tf.AUTO_REUSE):
        dec_cls = ff(dec_cls_in, num_units=num_units)
        dec_cls = 35 * tf.nn.tanh(dec_cls)
        return dec_cls


def FCcls(fmri_feature, num_units):
    dec_cls_in = fmri_feature
    with tf.variable_scope('classification_decoder', reuse=tf.AUTO_REUSE):
        dec_cls = ff(dec_cls_in, num_units=num_units)
        dec_cls = tf.nn.sigmoid(dec_cls)
        return dec_cls

def FCsmt(fmri_feature, num_units):
    dec_smt_in = fmri_feature
    with tf.variable_scope('semantic_decoder', reuse=tf.AUTO_REUSE):
        dec_smt = ff(dec_smt_in, num_units=num_units)
        dec_smt = tf.nn.sigmoid(dec_smt)
        return dec_smt


def mAP(predict, target):
    """这里的输入是所有测试样本对应的预测标签和真实标签，每一行对应一个样本"""
    class_num = target.shape[1]
    seg = np.concatenate((predict, target), axis=1)
    gt_label = seg[:, class_num:].astype(np.int32)
    num_target = np.sum(gt_label, axis=1, keepdims=True)
    threshold = 1 / (num_target + 1e-6)
    predict_result = seg[:, 0:class_num] > threshold
    sample_num = len(gt_label)
    tp = np.zeros(sample_num)
    fp = np.zeros(sample_num)
    aps = []
    recall = []
    precise = []
    for class_id in range(class_num):
        confidence = seg[:, class_id]
        sorted_ind = np.argsort(-confidence)
        sorted_scores = np.sort(-confidence)
        sorted_label = [gt_label[x][class_id] for x in sorted_ind]
        for i in range(sample_num):
            tp[i] = (sorted_label[i] > 0)
            fp[i] = (sorted_label[i] <= 0)
        true_num = sum(tp)
        fp = np.cumsum(fp)
        tp = np.cumsum(tp)
        if true_num == 0:
            rec = tp / 1000000
        else:
            rec = tp / float(true_num)
        prec = tp / np.maximum(tp + fp, np.finfo(np.float64).eps)
        recall += [rec]
        precise += [prec]
        ap = voc_ap(rec, prec, true_num)
        aps += [ap]
    np.set_printoptions(precision=3, suppress=True)

    mAPvalue = np.mean(aps)
    return mAPvalue


def voc_ap(rec, prec, true_num):
    mrec = np.concatenate(([0.], rec, [1.]))
    mpre = np.concatenate(([0.], prec, [0.]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = np.maximum(mpre[i - 1], mpre[i])
    i = np.where(mrec[1:] != mrec[:-1])[0]
    ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
    return ap


def generator(noise, c=None, is_train=True, reuse=False):
    s = 64
    s2, s4, s8, s16 = int(s / 2), int(s / 4), int(s / 8), int(s / 16)
    gf_dim = 128
    w_init = tf.random_normal_initializer(stddev=0.02)
    gamma_init = tf.random_normal_initializer(1., 0.02)
    with tf.variable_scope("generator", reuse=reuse):
        set_name_reuse(reuse)
        net_in = InputLayer(noise, name='g_noise')
        if c is not None:
            net_txt = InputLayer(c, name='g_condition')
            net_txt = DenseLayer(net_txt, n_units=1024, act=lambda x: lrelu(x, 0.2), W_init=w_init,
                                 name='g_reduce_text/dense')
            # net_txt = DropoutLayer(net_txt, keep=0.5, is_fix=False, is_train=is_train, name='dropout_layer1')
            net_in = ConcatLayer([net_in, net_txt], concat_dim=1, name='g_concat_z_txt')
        net_h0 = DenseLayer(net_in, gf_dim * 8 * s16 * s16, act=tf.identity, W_init=w_init, b_init=None,
                            name='g_h0/dense')
        # net_h0 = DropoutLayer(net_h0, keep=0.5, is_fix=False, is_train=is_train, name='dropout_layer2')
        net_h0 = BatchNormLayer(net_h0, is_train=is_train, gamma_init=gamma_init, name='g_h0/batch_norm')
        net_h0 = ReshapeLayer(net_h0, [-1, s16, s16, gf_dim * 8], name='g_h0/reshape')
        net = Conv2d(net_h0, gf_dim * 2, (1, 1), (1, 1), padding='VALID', act=None, W_init=w_init, b_init=None,
                     name='g_h1_res/conv2d')
        net = BatchNormLayer(net, act=tf.nn.relu, is_train=is_train, gamma_init=gamma_init,
                             name='g_h1_res/batch_norm')
        net = Conv2d(net, gf_dim * 2, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, b_init=None,
                     name='g_h1_res/conv2d2')
        net = BatchNormLayer(net, act=tf.nn.relu, is_train=is_train, gamma_init=gamma_init,
                             name='g_h1_res/batch_norm2')
        net = Conv2d(net, gf_dim * 8, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, b_init=None,
                     name='g_h1_res/conv2d3')
        net = BatchNormLayer(net, is_train=is_train, gamma_init=gamma_init, name='g_h1_res/batch_norm3')
        net_h1 = ElementwiseLayer(layer=[net_h0, net], combine_fn=tf.add, name='g_h1_res/add')
        net_h1.outputs = tf.nn.relu(net_h1.outputs)
        net_h2 = UpSampling2dLayer(net_h1, size=[s8, s8], is_scale=False, method=1, align_corners=False,
                                   name='g_h2/upsample2d')
        net_h2 = Conv2d(net_h2, gf_dim * 4, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, b_init=None,
                        name='g_h2/conv2d')
        net_h2 = BatchNormLayer(net_h2, is_train=is_train, gamma_init=gamma_init, name='g_h2/batch_norm')
        net = Conv2d(net_h2, gf_dim, (1, 1), (1, 1), padding='VALID', act=None, W_init=w_init, b_init=None,
                     name='g_h3_res/conv2d')
        net = BatchNormLayer(net, act=tf.nn.relu, is_train=is_train, gamma_init=gamma_init,
                             name='g_h3_res/batch_norm')
        net = Conv2d(net, gf_dim, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, b_init=None,
                     name='g_h3_res/conv2d2')
        net = BatchNormLayer(net, act=tf.nn.relu, is_train=is_train, gamma_init=gamma_init,
                             name='g_h3_res/batch_norm2')
        net = Conv2d(net, gf_dim * 4, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, b_init=None,
                     name='g_h3_res/conv2d3')
        net = BatchNormLayer(net, is_train=is_train, gamma_init=gamma_init, name='g_h3_res/batch_norm3')
        net_h3 = ElementwiseLayer(layer=[net_h2, net], combine_fn=tf.add, name='g_h3/add')
        net_h3.outputs = tf.nn.relu(net_h3.outputs)
        net_h4 = UpSampling2dLayer(net_h3, size=[s4, s4], is_scale=False, method=1, align_corners=False,
                                   name='g_h4/upsample2d')
        net_h4 = Conv2d(net_h4, gf_dim * 2, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, b_init=None,
                        name='g_h4/conv2d')
        net_h4 = BatchNormLayer(net_h4, act=tf.nn.relu, is_train=is_train, gamma_init=gamma_init,
                                name='g_h4/batch_norm')
        net_h5 = UpSampling2dLayer(net_h4, size=[s2, s2], is_scale=False, method=1, align_corners=False,
                                   name='g_h5/upsample2d')
        net_h5 = Conv2d(net_h5, gf_dim, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, b_init=None,
                        name='g_h5/conv2d')
        net_h5 = BatchNormLayer(net_h5, act=tf.nn.relu, is_train=is_train, gamma_init=gamma_init,
                                name='g_h5/batch_norm')
        net_ho = UpSampling2dLayer(net_h5, size=[s, s], is_scale=False, method=1, align_corners=False,
                                   name='g_ho/upsample2d')
        net_ho = Conv2d(net_ho, 3, (3, 3), (1, 1), padding='SAME', act=None, W_init=w_init, name='g_ho/conv2d')
        logits = net_ho.outputs
        net_ho.outputs = tf.nn.tanh(net_ho.outputs)
    return net_ho, logits


def discriminator(image, c=None, is_train=True, reuse=False):
    w_init = tf.random_normal_initializer(stddev=0.02)
    gamma_init = tf.random_normal_initializer(1., 0.02)
    df_dim = 64
    s = 64
    s16 = int(s / 16)
    with tf.variable_scope("discriminator", reuse=reuse):
        set_name_reuse(reuse)
        net_in = InputLayer(image, name='d_input/images')
        net_h0 = Conv2d(net_in, df_dim, (3, 3), (2, 2), act=lambda x: lrelu(x, 0.2), padding='SAME', W_init=w_init,
                        name='d_h0/conv2d')
        net_h1 = Conv2d(net_h0, df_dim * 2, (3, 3), (2, 2), act=None, padding='SAME', W_init=w_init, b_init=None,
                        name='d_h1/conv2d')
        net_h1 = BatchNormLayer(net_h1, act=lambda x: lrelu(x, 0.2), is_train=is_train, gamma_init=gamma_init,
                                name='d_h1/batchnorm')
        net_h2 = Conv2d(net_h1, df_dim * 4, (3, 3), (2, 2), act=None, padding='SAME', W_init=w_init, b_init=None,
                        name='d_h2/conv2d')
        net_h2 = BatchNormLayer(net_h2, act=lambda x: lrelu(x, 0.2), is_train=is_train, gamma_init=gamma_init,
                                name='d_h2/batchnorm')
        net_h3 = Conv2d(net_h2, df_dim * 8, (3, 3), (2, 2), act=None, padding='SAME', W_init=w_init, b_init=None,
                        name='d_h3/conv2d')
        net_h3 = BatchNormLayer(net_h3, is_train=is_train, gamma_init=gamma_init, name='d_h3/batchnorm')
        net = Conv2d(net_h3, df_dim * 2, (1, 1), (1, 1), act=None, padding='VALID', W_init=w_init, b_init=None,
                     name='d_h4_res/conv2d')
        net = BatchNormLayer(net, act=lambda x: lrelu(x, 0.2), is_train=is_train, gamma_init=gamma_init,
                             name='d_h4_res/batchnorm')
        net = Conv2d(net, df_dim * 2, (3, 3), (1, 1), act=None, padding='SAME', W_init=w_init, b_init=None,
                     name='d_h4_res/conv2d2')
        net = BatchNormLayer(net, act=lambda x: lrelu(x, 0.2), is_train=is_train, gamma_init=gamma_init,
                             name='d_h4_res/batchnorm2')
        net = Conv2d(net, df_dim * 8, (3, 3), (1, 1), act=None, padding='SAME', W_init=w_init, b_init=None,
                     name='d_h4_res/conv2d3')
        net = BatchNormLayer(net, is_train=is_train, gamma_init=gamma_init, name='d_h4_res/batchnorm3')
        net_h4 = ElementwiseLayer(layer=[net_h3, net], combine_fn=tf.add, name='d_h4/add')
        net_h4.outputs = lrelu(net_h4.outputs, 0.2)
        if c is not None:
            net_txt = InputLayer(c, name='d_condition')
            net_txt = DenseLayer(net_txt, n_units=1024, act=lambda x: lrelu(x, 0.2), W_init=w_init,
                                 name='d_reduce_txt/dense')
            # net_txt = DropoutLayer(net_txt, keep=0.5, is_fix=False, is_train=is_train, name='dropout_layer3')
            net_txt = ExpandDimsLayer(net_txt, 1, name='d_txt/expanddim1')
            net_txt = ExpandDimsLayer(net_txt, 1, name='d_txt/expanddim2')
            net_txt = TileLayer(net_txt, [1, 4, 4, 1], name='d_txt/tile')
            net_h4_concat = ConcatLayer([net_h4, net_txt], concat_dim=3, name='d_h3_concat')
            net_h4 = Conv2d(net_h4_concat, df_dim * 8, (1, 1), (1, 1), padding='VALID', W_init=w_init, b_init=None,
                            name='d_h3/conv2d_2')
            net_h4 = BatchNormLayer(net_h4, act=lambda x: lrelu(x, 0.2), is_train=is_train, gamma_init=gamma_init,
                                    name='d_h3/batch_norm_2')
        net_ho = Conv2d(net_h4, 1, (s16, s16), (s16, s16), padding='VALID', W_init=w_init, name='d_ho/conv2d')
        logits = net_ho.outputs
        net_ho.outputs = tf.nn.sigmoid(net_ho.outputs)
    return net_ho, logits


def EoTlgg_training(fmri_feature, trg_input, src_input, trg_embedding, hidden_size, b, maxlen2, keep_prob, training,
                    num_heads, d_ff, softmax_weight, softmax_bias):
    memory = fmri_feature
    with tf.variable_scope('language_decoder', reuse=tf.AUTO_REUSE):
        tgt_masks = tf.math.equal(trg_input, 0)  # (N, T2)
        src_masks_fmri = tf.math.equal(src_input, 0)  # (N, T1),  not used
        dec = tf.nn.embedding_lookup(trg_embedding, trg_input)  # (N, T2, d_model)
        dec *= hidden_size ** 0.5  # scale
        dec += b * positional_encoding(dec, maxlen2)
        dec = tf.layers.dropout(dec, keep_prob, training=training)
        for i in range(3):
            with tf.variable_scope("num_blocks_{}".format(i), reuse=tf.AUTO_REUSE):
                dec = multihead_attention(queries=dec, keys=dec, values=dec, key_masks=tgt_masks, mask_key=True,
                                          num_heads=num_heads, dropout_rate=keep_prob, training=training,
                                          causality=True, scope="self_attention")
                dec = multihead_attention(queries=dec, keys=memory, values=memory, key_masks=src_masks_fmri,
                                          mask_key=False, num_heads=num_heads, dropout_rate=keep_prob,
                                          training=training, causality=False, scope="vanilla_attention")
                dec = ff(dec, num_units=[d_ff, hidden_size])
        output = tf.reshape(dec, [-1, hidden_size])
        logits = tf.matmul(output, softmax_weight) + softmax_bias
        return logits


def EoTlgg_test(fmri_feature, src_input, maxlen2, trg_embedding, hidden_size, b, num_heads, keep_prob, training,
                d_ff, softmax_weight, softmax_bias):
    memory = fmri_feature
    with tf.variable_scope("language_decoder", reuse=tf.AUTO_REUSE):
        decoder_input = tf.ones((tf.shape(src_input)[0], 1), tf.int32)  # decoder_inputs = [N,1]
        trg_input = decoder_input
        for _ in tqdm(range(maxlen2)):
            tgt_masks = tf.math.equal(trg_input, 0)  # (N, T2)
            src_masks_fmri = tf.math.equal(src_input, 0)  # (N, T1),  N:batch_size,T1:sequence_length
            dec = tf.nn.embedding_lookup(trg_embedding, trg_input)  # (N, T2, d_model)
            dec *= hidden_size ** 0.5  # scale
            dec += b * positional_encoding(dec, 100)
            for i in range(3):
                with tf.variable_scope("num_blocks_{}".format(i), reuse=tf.AUTO_REUSE):
                    dec = multihead_attention(queries=dec, keys=dec, values=dec, key_masks=tgt_masks, mask_key=True,
                                              num_heads=num_heads, dropout_rate=keep_prob, training=training,
                                              causality=True, scope="self_attention")
                    dec = multihead_attention(queries=dec, keys=memory, values=memory, key_masks=src_masks_fmri,
                                              mask_key=False, num_heads=num_heads, dropout_rate=keep_prob,
                                              training=training, causality=False, scope="vanilla_attention")
                    dec = ff(dec, num_units=[d_ff, hidden_size])
            output = tf.reshape(dec, [-1, hidden_size])
            logits = tf.matmul(output, softmax_weight) + softmax_bias
            y_hat = tf.argmax(logits, axis=-1, output_type=tf.int32)
            y_hat = tf.expand_dims(y_hat, axis=0)
            trg_input = tf.concat((decoder_input, y_hat),
                                  1)  # decoder_input从[N,1]--[N,2]--[N,3]-------[N,hp.maxlen2]
        y_hat = tf.squeeze(y_hat, 0)
        return y_hat


"""############################################################################"""
"""############################################################################"""


def Weights_time_sapce0(fmri, wt, ws):
    fb = tf.to_float(tf.shape(fmri)[0])
    ft = fmri.get_shape()[1].value
    fv = fmri.get_shape()[2].value
    fmri_ = tf.transpose(fmri, [1, 0, 2])
    fmri_ = tf.reshape(fmri_, [ft, -1])
    fmri_ = tf.multiply(wt, fmri_)
    fmri_ = tf.reshape(fmri_, [ft, fb, fv])
    fmri_ = tf.transpose(fmri_, [1, 0, 2])
    fmri_ = tf.transpose(fmri_, [2, 0, 1])
    fmri_ = tf.reshape(fmri_, [fv, -1])
    fmri_ = tf.multiply(ws, fmri_)
    fmri_ = tf.reshape(fmri_, [fv, fb, ft])
    fmri_ = tf.transpose(fmri_, [1, 2, 0])
    return fmri_


def Weights_time_sapce(fmri, wt):
    fb = tf.to_float(tf.shape(fmri)[0])
    ft = fmri.get_shape()[1].value
    fv = fmri.get_shape()[2].value
    fmri_ = tf.transpose(fmri, [1, 0, 2])
    fmri_ = tf.reshape(fmri_, [ft, -1])
    fmri_ = tf.multiply(wt, fmri_)
    fmri_ = tf.reshape(fmri_, [ft, fb, fv])
    fmri_ = tf.transpose(fmri_, [1, 0, 2])
    return fmri_


def SUBJ_loss(fmri_feature, subj_label, hidden_size):
    dec_subj_label = FCsubj(fmri_feature, num_units=[2 * hidden_size, subj_label.get_shape()[-1].value])
    cor_subj = tf.equal(tf.argmax(dec_subj_label, 1), tf.argmax(subj_label, 1))
    acc_subj = tf.reduce_mean(tf.cast(cor_subj, tf.float32))
    loss_subj = tf.nn.softmax_cross_entropy_with_logits(logits=dec_subj_label, labels=subj_label)
    cost_subj = 10 * tf.reduce_sum(loss_subj) / tf.to_float(tf.shape(subj_label)[0])
    return dec_subj_label, acc_subj, cost_subj


def CLS_loss(fmri_feature, cls_label, hidden_size):
    dec_cls_label = FCcls(fmri_feature, num_units=[2 * hidden_size, cls_label.get_shape()[-1].value])
    cor_cls = tf.equal(tf.argmax(dec_cls_label, 1), tf.argmax(cls_label, 1))
    acc_cls = tf.reduce_mean(tf.cast(cor_cls, tf.float32))
    loss_cls = tf.nn.softmax_cross_entropy_with_logits(logits=dec_cls_label, labels=cls_label)
    cost_cls = 50 * tf.reduce_sum(loss_cls) / tf.to_float(tf.shape(cls_label)[0])
    return dec_cls_label, acc_cls, cost_cls


def SMT_loss(fmri_feature, smt_label, hidden_size):
    dec_smt_label = FCsmt(fmri_feature, num_units=[2 * hidden_size, smt_label.get_shape()[-1].value])
    loss_smt = tf.nn.sigmoid_cross_entropy_with_logits(logits=dec_smt_label, labels=smt_label)
    cost_smt = tf.reduce_sum(loss_smt) / tf.to_float(tf.shape(smt_label)[0])

    loss_smt1 = tf.nn.l2_loss(dec_smt_label - smt_label)
    cost_smt1 = loss_smt1 / tf.to_float(tf.shape(smt_label)[0])
    return dec_smt_label, cost_smt + cost_smt1


def RCS_loss(noise, fmri_feature, image, is_train):
    net_fake_image, _ = generator(noise, fmri_feature, is_train=is_train, reuse=tf.AUTO_REUSE)
    if is_train == True:
        net_g, _ = generator(noise, fmri_feature, is_train=False, reuse=tf.AUTO_REUSE)
        net_d, disc_fake_image_logits = discriminator(net_fake_image.outputs, fmri_feature, is_train=True,
                                                      reuse=tf.AUTO_REUSE)
        _, disc_real_image_logits = discriminator(image, fmri_feature, is_train=True, reuse=tf.AUTO_REUSE)
        cost_rcs_g = sigmoid_cross_entropy(disc_fake_image_logits, tf.ones_like(disc_fake_image_logits), name='g')
        d_loss1 = sigmoid_cross_entropy(disc_real_image_logits, tf.ones_like(disc_real_image_logits), name='d1')
        d_loss2 = sigmoid_cross_entropy(disc_fake_image_logits, tf.zeros_like(disc_fake_image_logits), name='d3')
        cost_rcs_d = d_loss1 + d_loss2
        cost_rcs = 0.001 * tf.reduce_sum(
            tf.reduce_sum(tf.abs(net_fake_image.outputs - image), [1, 2, 3])) / tf.to_float(tf.shape(image)[0])
        return cost_rcs_g, cost_rcs_d, cost_rcs
    else:
        cost_rcs = 0.001 * tf.reduce_sum(
            tf.reduce_sum(tf.abs(net_fake_image.outputs - image), [1, 2, 3])) / tf.to_float(tf.shape(image)[0])
        return net_fake_image.outputs, cost_rcs


def kl_divergence(p, q, method=2):
    if method:
        # 方法1
        p = tf.distributions.Categorical(probs=p)
        q = tf.distributions.Categorical(probs=q)
        kl = tf.distributions.kl_divergence(p, q)
    else:
        # 方法2
        kl = tf.keras.losses.KLDivergence(reduction=tf.keras.losses.Reduction.NONE)(p, q)

    return kl


def js_divergence(p, q):
    mm = [0.5 * (_p + _q) for (_p, _q) in zip(p, q)]
    js = tf.distributions.kl_divergence(p, mm) + tf.distributions.kl_divergence(q, mm)
    return 0.5 * js

def LDM_C_loss(fmri_feature, ldm_c, hidden_size):
    batch_size = tf.to_float(tf.shape(fmri_feature)[0])

    c_high = ldm_c.get_shape()[1].value
    c_weight = ldm_c.get_shape()[2].value

    dec_ldm_c = FCldm_c(fmri_feature, num_units=[2 * hidden_size, c_high * c_weight])
    dec_ldm_c = tf.reshape(dec_ldm_c, [batch_size, c_high, c_weight])

    # -----------------------------------------------------
    # KL散度 或者 JS散度
    aaa = tf.reshape(ldm_c, [batch_size * c_high, c_weight])
    bbb = tf.reshape(dec_ldm_c, [batch_size * c_high, c_weight])
    aaa = tf.nn.softmax(aaa + 35, axis=1)
    bbb = tf.nn.softmax(bbb + 35, axis=1)
    loss_kl = kl_divergence(aaa, bbb)
    loss_kl = tf.reshape(loss_kl, [batch_size, c_high])
    loss_kl = tf.reduce_sum(loss_kl, axis=1)
    loss_kl = tf.reduce_mean(loss_kl)

    # -----------------------------------------------------
    # 损失函数：MSE 或者 MAE
    # MSE = mean_squared_error
    # MAE = mean_absolute_error
    # MAPE = mean_absolute_percentage_error
    # MSLE = mean_squared_logarithmic_error
    # KLD = kullback_leibler_divergence
    # cosine_similarity = cosine_proximity

    mes_ldm_c = tf.keras.losses.MAE(ldm_c, dec_ldm_c)
    mes_ldm_c = tf.reduce_sum(mes_ldm_c, axis=1)
    mes_ldm_c = tf.reduce_mean(mes_ldm_c, axis=0)

    # 损失函数：均值和方差
    mean_dec_ldm_c, var_dec_ldm_c = tf.nn.moments(dec_ldm_c, axes=[1, 2])
    mean_ldm_c, var_ldm_c = tf.nn.moments(ldm_c, axes=[1, 2])

    loss_mean = tf.pow(mean_dec_ldm_c - mean_ldm_c, 2)
    loss_mean = tf.reduce_mean(loss_mean, axis=0)

    loss_var = tf.pow(var_dec_ldm_c - var_ldm_c, 2)
    loss_var = tf.reduce_mean(loss_var, axis=0)

    cost_ldm_c = (mes_ldm_c + loss_kl + loss_var) / 10

    return dec_ldm_c, cost_ldm_c, mes_ldm_c, loss_kl, loss_var


def LGG_loss(fmri_feature, sentence, sentence_label, sentence_size, fmri, trg_embedding, hidden_size, b, maxlen2,
             keep_prob, training, num_heads, d_ff, softmax_weight, softmax_bias):
    if training == True:
        dec_lgg = EoTlgg_training(fmri_feature, sentence, fmri, trg_embedding, hidden_size, b, maxlen2, keep_prob,
                                  training, num_heads, d_ff, softmax_weight, softmax_bias)
        loss_lgg = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=tf.reshape(sentence_label, [-1]),
                                                                  logits=dec_lgg)
        label_weights = tf.sequence_mask(sentence_size, maxlen=tf.shape(sentence_label)[1], dtype=tf.float32)
        label_weights = tf.reshape(label_weights, [-1])
        cost_lgg = tf.reduce_sum(loss_lgg * label_weights) / tf.to_float(tf.shape(sentence)[0])
        return cost_lgg
    else:
        y_hat = EoTlgg_test(fmri_feature, fmri, maxlen2, trg_embedding, hidden_size, b, num_heads, keep_prob,
                            training, d_ff, softmax_weight, softmax_bias)
        return y_hat


"""############################################################################"""
"""############################################################################"""


def confusion_matrix(y_true, y_pred, isaccuracy=False):
    if isaccuracy:
        a = metrics.confusion_matrix(y_true, y_pred)
        n = np.shape(a)
        b = np.repeat(np.reshape(np.sum(a, axis=1), (n[0], 1)), n[1], axis=1)
        output = 1.0 * a / b
    else:
        output = metrics.confusion_matrix(y_true, y_pred)
    return output


def confusion_matrix_heatmap_pd(matrix_data, xlabels, ylabels, title_name, path):
    figure = plt.figure(facecolor='w', figsize=(10, 9))
    ax = figure.add_subplot(1, 1, 1, position=[-1.1, -1.1, 0.8, 0.8])

    ax.set_yticklabels(ylabels, fontsize=10, fontweight='bold')
    ax.set_xticklabels(xlabels, fontsize=10, fontweight='bold')

    for tick in ax.get_xticklabels():
        tick.set_rotation(20)

    ax.set_yticks(range(len(ylabels)))
    ax.set_xticks(range(len(xlabels)))

    ax.spines['right'].set_color('black')
    ax.spines['top'].set_color('black')

    matrix_data_pd = pd.DataFrame(matrix_data, index=xlabels, columns=ylabels)

    sns.heatmap(matrix_data_pd, annot=True, annot_kws={'size': 7, 'weight': 'bold'}, ax=ax, cmap="YlGnBu", fmt='.2f',
                linewidths=1, vmax=1.0, vmin=0.0)

    plt.title(title_name, fontsize=10, fontweight='bold', color='black', loc='center', verticalalignment='bottom',
              rotation=0, fontstyle='italic', bbox=dict(facecolor='gray', edgecolor='gray', alpha=0.01))

    # color bar 调节
    cbar = ax.collections[0].colorbar
    cbar.ax.tick_params(labelsize=10, width=2)

    plt.savefig(path, dpi=1000)
    plt.show()
    plt.close()


def confusion_matrix_scatterplot_heatmap(matrix_data, xlabels, ylabels, title_name, path):
    figure = plt.figure(facecolor='w', figsize=(10, 9))
    sns.set_theme(style="whitegrid")

    level_0 = []
    level_1 = []
    correlation = []

    for i in range(12):
        for j in range(12):
            level_0.append(xlabels[i])
            level_1.append(ylabels[j])
            correlation.append(matrix_data[j][i])

    corr_mat = {"level_0": level_0, "level_1": level_1, "ACC": correlation}
    corr_mat = pd.DataFrame(corr_mat)

    # Draw each cell as a scatter point with varying size and color
    # palette='crest'
    # palette='viridis_r'
    # palette='vlag'
    # palette='Spectral'
    # palette='twilight_r'
    g = sns.relplot(data=corr_mat,
                    x="level_0", y="level_1", hue="ACC", size="ACC",
                    palette="vlag", hue_norm=(-1, 1), edgecolor=".9",
                    height=4, sizes=(1, 300), size_norm=(-.2, .8),)

    # Tweak the figure to finalize
    g.set(xlabel="", ylabel="", aspect="equal")
    g.despine(left=True, bottom=True)
    g.ax.margins(.02)
    for label in g.ax.get_xticklabels():
        label.set_rotation(90)
    for artist in g.legend.legendHandles:
        artist.set_edgecolor(".7")

    plt.savefig(path, dpi=1000)
    plt.show()
    plt.close()
