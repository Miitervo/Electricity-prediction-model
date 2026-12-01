#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from neural_network_prototype import PATIENCE, build_model
from model_support.training import (
    ConsumptionMetrics, fit_target_transform, restore_consumption_output,
    train_experiment as train_configuration
)

# ================================================================================================
# Use the same trainer as the normal model, preserving the comparison runner's interface
# ================================================================================================

def train_experiment(view, prepared, settings, feature_metadata, seed, epochs,
                     history_file, verbose=0):

    return train_configuration(
        view, prepared, settings, feature_metadata, seed, epochs, history_file,
        verbose=verbose, model_builder=build_model, patience=PATIENCE
    )
