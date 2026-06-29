import os
import sys
import torch
import torch.nn as nn
import math

from src.models.components.EEGFeatureExtractor import EEGFeatureExtractor
from src.models.base_eegnet import BaseEEGNetGRL

from typing import List, Callable, Dict, Optional

class EEGNetLNL(BaseEEGNetGRL):
    def __init__(self,nb_classes=2, domain_classes=3, norm_rate=0.25, lr=1e-3, 
                 scheduler_name='ReduceLROnPlateau', target_monitor='val_target_macro_acc', domain_monitor='val_domain_macro_acc',
                 Chans=64, Samples=128, kernLength=64, F1=8, D=2, F2=16, 
                 grl_lambda=0.3, lnl_lambda=0.01,
                 dropoutType='Dropout', dropoutRate=0.5, class_weight=None, lnl_lambda_learnable=False,
                 channel_norm=True,
                 **kwargs):
        super(EEGNetLNL, self).__init__(nb_classes=nb_classes, domain_classes=domain_classes, norm_rate=norm_rate, lr=lr, grl_lambda=grl_lambda,
                                        scheduler_name=scheduler_name, target_monitor=target_monitor, domain_monitor=domain_monitor, channel_norm=channel_norm,
                                        class_weight=class_weight)
        self.save_hyperparameters()

        self.grl_lambda = grl_lambda
        self.lnl_lambda_learnable = lnl_lambda_learnable
        if self.lnl_lambda_learnable:
            self.lnl_lambda = nn.Parameter(
                torch.full((nb_classes,), lnl_lambda, dtype=torch.float)
            )
        else:
            self.lnl_lambda = lnl_lambda

        self.domain_softmax = nn.Softmax(dim=-1)

        self.feature_extractor = EEGFeatureExtractor(
            Chans=Chans, Samples=Samples, dropoutRate=dropoutRate,
            kernLength=kernLength, F1=F1, D=D, F2=F2, dropoutType=dropoutType
        )

        self.target_classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(F2 * (Samples // 32), nb_classes, bias=True)
        )

        self.domain_classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(F2 * (Samples // 32), domain_classes, bias=True)
        )

        self.apply(self.weight_init)
    
    def _calc_first_step_loss(self, target_loss, loss_pseudo_pred_domain):
        if isinstance(self.lnl_lambda, torch.nn.Parameter):
            return target_loss + loss_pseudo_pred_domain
        else:
            return target_loss + self.lnl_lambda*loss_pseudo_pred_domain

    def forward(self, x, second_step=False):
        x = x.permute(0, 3, 1, 2)
        if self.channel_norm_layer is not None:
            x = self.channel_norm_layer(x)

        features = self.feature_extractor(x)

        target_output = self.target_classifier(features)
        
        if second_step:
            features = self.grl(features)
        domain_output = self.domain_classifier(features)
        
        return target_output, domain_output
