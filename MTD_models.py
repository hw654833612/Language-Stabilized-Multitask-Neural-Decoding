#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""
Created on Sun Jul 14 13:33:30 2019

@author: lembert
"""

import tensorflow as tf

from MTD_functions import BiGRU, BERT
from MTD_functions import Weights_time_sapce, CLS_loss, SMT_loss, RCS_loss, LDM_C_loss, LGG_loss
from MTD_parameters import PARAMS

slim = tf.contrib.slim


class MTD_MODEL(object):
    def __init__(self, fmri_time, fmri_space, hidden_size, num_layers, src_vocab_size, trg_vocab_size, keep_prob,
                 max_grad_norm, maxlen2, num_heads, num_blocks_decoder, sos_id, eos_id, training, d_ff, lr,
                 warmup_steps):
        self.fmri_time = fmri_time
        self.fmri_space = fmri_space
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.src_vocab_size = src_vocab_size
        self.trg_vocab_size = trg_vocab_size
        self.keep_prob = keep_prob
        self.max_grad_norm = max_grad_norm
        self.maxlen2 = maxlen2
        self.num_heads = num_heads
        self.num_blocks_decoder = num_blocks_decoder
        self.sos_id = sos_id
        self.eos_id = eos_id
        self.training = training
        self.d_ff = d_ff
        self.lr = lr
        self.warmup_steps = warmup_steps
        self.ble_cell_fw = tf.nn.rnn_cell.GRUCell(self.hidden_size / 2)
        self.ble_cell_bw = tf.nn.rnn_cell.GRUCell(self.hidden_size / 2)
        self.enc_cell_fw = tf.nn.rnn_cell.GRUCell(self.hidden_size / 2)
        self.enc_cell_bw = tf.nn.rnn_cell.GRUCell(self.hidden_size / 2)
        self.dec_cell = tf.nn.rnn_cell.MultiRNNCell(
            [tf.nn.rnn_cell.GRUCell(self.hidden_size / 2) for _ in range(self.num_layers)])
        self.a_img = tf.Variable(tf.zeros([1]), name="pos_learning_img")
        self.a_fmri = tf.Variable(tf.zeros([1]), name="pos_learning_fmri")
        self.b = tf.Variable(tf.zeros([1]), name="pos_learning")
        self.Wtime = tf.Variable(tf.ones([1, self.fmri_time]), name="Wtime")
        self.Wspace = tf.Variable(tf.ones([1, self.fmri_space]), name="Wspace")

        self.trg_embedding = tf.get_variable('trg_emb', [self.trg_vocab_size, self.hidden_size])
        self.subj_embedding = tf.get_variable('subj_emb', [8, 1024])

        self.softmax_weight = tf.get_variable('softmax_weight', [self.hidden_size, self.trg_vocab_size])
        self.softmax_bias = tf.get_variable('softmax_bias', [self.trg_vocab_size])

    def forward(self, Tsubj, Timage, Tnoise, Tfmri, Tfmri_size, Tmultitasking, Tcat_label, Tsmt_label, Tldm_c,
                subj, image, noise, fmri, fmri_size, sentence, sentence_label, sentence_size, multitasking,
                cat_label, smt_label, ldm_c):

        """ Weights (Time and Space) """
        wt = tf.reshape(self.Wtime, [-1, 1])
        fmri = Weights_time_sapce(fmri, wt)
        Tfmri = Weights_time_sapce(Tfmri, wt)

        if len(PARAMS['SUBJ']) > 1:
            aa = tf.nn.embedding_lookup(self.subj_embedding, subj)
            aa = tf.expand_dims(aa, axis=1)
            aa = tf.tile(aa, multiples=[1, 10, 1])

            Taa = tf.nn.embedding_lookup(self.subj_embedding, Tsubj)
            Taa = tf.expand_dims(Taa, axis=1)
            Taa = tf.tile(Taa, multiples=[1, 10, 1])

            fmri += aa
            Tfmri += Taa

        """ Bi-GRU """
        fmri_feature0 = BiGRU(fmri, fmri_size, self.keep_prob, self.training, self.enc_cell_fw, self.enc_cell_bw)
        Tfmri_feature0 = BiGRU(Tfmri, Tfmri_size, self.keep_prob, False, self.enc_cell_fw, self.enc_cell_bw)

        """ BERT """
        fmri_feature = BERT(fmri_feature0, self.trg_embedding, multitasking, self.hidden_size, self.a_fmri,
                            self.maxlen2, self.keep_prob, self.num_heads, self.training, self.d_ff)
        Tfmri_feature = BERT(Tfmri_feature0, self.trg_embedding, Tmultitasking, self.hidden_size, self.a_fmri,
                             self.maxlen2, self.keep_prob, self.num_heads, False, self.d_ff)

        """  category  """
        dec_cls_label, acc_cls, cost_cls = CLS_loss(fmri_feature[:, 1, :], cat_label, self.hidden_size)
        Tdec_cls_label, Tacc_cls, Tcost_cls = CLS_loss(Tfmri_feature[:, 1, :], Tcat_label, self.hidden_size)

        """ semantic  """
        dec_smt_label, cost_smt = SMT_loss(fmri_feature[:, 2, :], smt_label, self.hidden_size)
        Tdec_smt_label, Tcost_smt = SMT_loss(Tfmri_feature[:, 2, :], Tsmt_label, self.hidden_size)

        """ reconstruction  """
        cost_rcs_g, cost_rcs_d, cost_rcs = RCS_loss(noise, fmri_feature[:, 3, :], image, is_train=True)
        Timg_fake, Tcost_rcs = RCS_loss(Tnoise, Tfmri_feature[:, 3, :], Timage, is_train=False)

        dec_ldm_c, cost_ldm_c, mes_ldm_c, loss_mean, loss_var = LDM_C_loss(fmri_feature[:, 3, :], ldm_c, self.hidden_size)
        Tdec_ldm_c, Tcost_ldm_c, Tmes_ldm_c, Tloss_mean, Tloss_var = LDM_C_loss(Tfmri_feature[:, 3, :], Tldm_c, self.hidden_size)

        """ language  """
        cost_lgg = LGG_loss(fmri_feature[:, 4:, :], sentence, sentence_label, sentence_size, fmri,
                            self.trg_embedding, self.hidden_size, self.b, self.maxlen2, self.keep_prob,
                            self.training, self.num_heads, self.d_ff, self.softmax_weight, self.softmax_bias)

        # ======================================================================
        """ variables, Optimizer, return """
        tvars_all = tf.trainable_variables()  # tvars_ffex = tf.trainable_variables("fmri_latent_extractor")
        tvars1 = tf.trainable_variables("mtd_model")
        tvars2 = tf.trainable_variables("fmri_latent_extractor")
        tvars3 = tf.trainable_variables("fmri_feature_encoder")
        tvars4 = tf.trainable_variables("classification_decoder")
        tvars5 = tf.trainable_variables("semantic_decoder")
        tvars6 = tf.trainable_variables("language_decoder")
        tvars7 = tf.trainable_variables("ldm_c_decoder")

        g_vars = tf.trainable_variables("generator")
        d_vars = tf.trainable_variables("discriminator")

        tvars = tvars1 + tvars2 + tvars3 + tvars4 + tvars5 + tvars6
        cost = cost_cls + cost_smt + cost_lgg

        grads = tf.gradients(cost, tvars)
        grads, _ = tf.clip_by_global_norm(grads, self.max_grad_norm)
        optim = tf.train.AdamOptimizer(0.0001).apply_gradients(zip(grads, tvars))

        # d_vars = get_variables_with_name('discriminator', True, True)
        # g_vars = get_variables_with_name('generator', True, True)
        # d_optim = tf.train.AdamOptimizer(0.0001, beta1=0.5).minimize(cost_rcs_d, var_list=d_vars )
        # g_optim = tf.train.AdamOptimizer(0.0001, beta1=0.5).minimize(cost_rcs_g, var_list=g_vars )

        g_grads = tf.gradients(cost_rcs_g, g_vars)
        g_grads, _ = tf.clip_by_global_norm(g_grads, self.max_grad_norm)
        g_optim = tf.train.AdamOptimizer(0.0001).apply_gradients(zip(g_grads, g_vars))

        d_grads = tf.gradients(cost_rcs_d, d_vars)
        d_grads, _ = tf.clip_by_global_norm(d_grads, self.max_grad_norm)
        d_optim = tf.train.AdamOptimizer(0.0001).apply_gradients(zip(d_grads, d_vars))

        return wt, \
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
            cost_lgg

    def inference(self, noise, fmri, fmri_size, subj, image, multitasking, cat_label, smt_label, ldm_c):
        """ Weights (Time and Space) """
        wt = tf.reshape(self.Wtime, [-1, 1])
        fmri = Weights_time_sapce(fmri, wt) + tf.nn.embedding_lookup(self.subj_embedding, subj)

        """ Bi-GRU """
        fmri_feature0 = BiGRU(fmri, fmri_size, self.keep_prob, False, self.enc_cell_fw, self.enc_cell_bw)

        """ BERT """
        # multitasking = np.int32([[3, 4, 5, 6, 7]])
        fmri_feature = BERT(fmri_feature0, self.trg_embedding, multitasking, self.hidden_size, self.a_fmri,
                            self.maxlen2, self.keep_prob, self.num_heads, False, self.d_ff)

        # """ classification """
        # dec_cls_label, acc_cls, cost_cls = CLS_loss(fmri_feature[:, 1, :], cat_label, self.hidden_size)
        #
        # """ semantic  """
        # dec_smt_label, cost_smt = SMT_loss(fmri_feature[:, 2, :], smt_label, self.hidden_size)
        #
        # """ reconstruction """
        # img_fake, cost_rcs = RCS_loss(noise, fmri_feature[:, 3, :], image, is_train=False)

        dec_ldm_c, cost_ldm_c, mes_ldm_c, loss_mean, loss_var = LDM_C_loss(fmri_feature[:, 3, :], ldm_c, self.hidden_size)

        """ language  """
        y_hat = LGG_loss(fmri_feature[:, 4:, :], None, None, None, fmri, self.trg_embedding, self.hidden_size,
                         self.b, self.maxlen2, self.keep_prob, False, self.num_heads, self.d_ff,
                         self.softmax_weight, self.softmax_bias)

        return y_hat, dec_ldm_c


