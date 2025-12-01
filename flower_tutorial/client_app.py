"""flower-tutorial: A Flower / PyTorch app."""

import torch
from flwr.client import NumPyClient, ClientApp
from flwr.common import Context

from flower_tutorial.task import (
    Net,
    load_data,
    get_weights,
    set_weights,
    train,
    test,
)


# Define Flower Client and client_fn
class FlowerClient(NumPyClient):
    def __init__(self, net, trainloader, valloader, local_epochs):
        self.net = net
        self.trainloader = trainloader
        self.valloader = valloader
        self.local_epochs = local_epochs
        if torch.cuda.is_available():
            self.device = torch.device("cuda:0")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")
        self.net.to(self.device)

    def fit(self, parameters, config):
        set_weights(self.net, parameters)
        train_loss = train(
            self.net,
            self.trainloader,
            self.local_epochs,
            self.device,
        )
        return get_weights(self.net), len(self.trainloader.dataset), {"train_loss": train_loss}

    def evaluate(self, parameters, config):
        # 1. Global Evaluation
        set_weights(self.net, parameters)
        loss, accuracy, precision, recall, f1 = test(self.net, self.valloader, self.device)
        
        global_metrics = {
            "global_accuracy": accuracy,
            "global_precision": precision,
            "global_recall": recall,
            "global_f1": f1
        }

        # 2. Personalization (Fine-tuning)
        # Train the model on local data for 1 epoch (or more, could be config driven)
        # We use the existing train function.
        # Note: This modifies self.net in-place, which is fine because 
        # evaluate() is typically the last step or weights are reset next time.
        train(self.net, self.trainloader, epochs=1, device=self.device)

        # 3. Personalized Evaluation
        p_loss, p_accuracy, p_precision, p_recall, p_f1 = test(self.net, self.valloader, self.device)
        
        personalized_metrics = {
            "personalized_accuracy": p_accuracy,
            "personalized_precision": p_precision,
            "personalized_recall": p_recall,
            "personalized_f1": p_f1
        }

        # Merge metrics
        metrics = {**global_metrics, **personalized_metrics}

        # Return global loss (usually what we want to track for convergence) 
        # and the combined metrics
        return loss, len(self.valloader.dataset), metrics


def client_fn(context: Context):
    # Load model and data
    net = Net()
    partition_id = context.node_config["partition-id"]
    num_partitions = context.node_config["num-partitions"]
    trainloader, valloader = load_data(partition_id, num_partitions)
    local_epochs = context.run_config["local-epochs"]

    # Return Client instance
    return FlowerClient(net, trainloader, valloader, local_epochs).to_client()


# Flower ClientApp
app = ClientApp(
    client_fn,
)
