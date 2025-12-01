"""flower-tutorial: A Flower / PyTorch app."""

import csv
import os
from typing import List, Tuple, Dict, Optional, Union

import torch
from flwr.common import (
    Context, 
    ndarrays_to_parameters, 
    parameters_to_ndarrays, 
    Metrics, 
    Parameters, 
    Scalar
)
from flwr.server import ServerApp, ServerAppComponents, ServerConfig
from flwr.server.strategy import FedAvg
from flower_tutorial.task import Net, get_weights

CSV_FILE = "metrics.csv"

class SaveModelAndMetricsStrategy(FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Add new columns to CSV header
        with open(CSV_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["round", "loss", "global_accuracy", "personalized_accuracy", "global_f1", "personalized_f1"])

    def aggregate_fit(self, server_round, results, failures):
        aggregated_parameters, aggregated_metrics = super().aggregate_fit(server_round, results, failures)
        
        if aggregated_parameters is not None:
            print(f"Saving round {server_round} model...")
            ndarrays = parameters_to_ndarrays(aggregated_parameters)
            filename = f"model_round_{server_round}.pth"
            torch.save(ndarrays, filename)
            
        return aggregated_parameters, aggregated_metrics

    def aggregate_evaluate(self, server_round, results, failures):
        loss, metrics = super().aggregate_evaluate(server_round, results, failures)

        if loss is not None and metrics is not None:
            # Extract metrics
            g_acc = metrics.get("global_accuracy", 0)
            p_acc = metrics.get("personalized_accuracy", 0)
            g_f1 = metrics.get("global_f1", 0)
            p_f1 = metrics.get("personalized_f1", 0)
            
            print(f"Round {server_round} - Loss: {loss:.4f} | Global Acc: {g_acc:.4f} | Personal Acc: {p_acc:.4f}")
            
            with open(CSV_FILE, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([server_round, loss, g_acc, p_acc, g_f1, p_f1])
        
        return loss, metrics

# Generic weighted average function for any metric
def weighted_average(metrics: List[Tuple[int, Metrics]]) -> Metrics:
    # 1. Collect all keys present in the first metric dictionary (e.g., accuracy, recall, etc.)
    if not metrics:
        return {}
    
    metric_keys = metrics[0][1].keys()
    aggregated_metrics = {}

    # 2. Calculate total examples
    total_examples = sum([num_examples for num_examples, _ in metrics])

    # 3. Aggregate each metric
    for key in metric_keys:
        weighted_sum = sum([num_examples * m[key] for num_examples, m in metrics])
        aggregated_metrics[key] = weighted_sum / total_examples

    return aggregated_metrics

def server_fn(context: Context):
    num_rounds = context.run_config["num-server-rounds"]
    fraction_fit = context.run_config["fraction-fit"]

    ndarrays = get_weights(Net())
    parameters = ndarrays_to_parameters(ndarrays)

    strategy = SaveModelAndMetricsStrategy(
        fraction_fit=fraction_fit,
        fraction_evaluate=1.0,
        min_available_clients=2,
        initial_parameters=parameters,
        evaluate_metrics_aggregation_fn=weighted_average,
    )
    
    config = ServerConfig(num_rounds=num_rounds)

    return ServerAppComponents(strategy=strategy, config=config)

app = ServerApp(server_fn=server_fn)