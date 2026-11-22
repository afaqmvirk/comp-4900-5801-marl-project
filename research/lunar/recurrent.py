"""GRU policy using only the current sensor cone, pose, time and radio links."""
import torch
from torch import nn

from .learn import Policy


class RecurrentActor(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.hidden = hidden
        self.encoder = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh())
        self.gru = nn.GRU(hidden, hidden)
        self.head = nn.Linear(hidden, 4)
        nn.init.orthogonal_(self.encoder[0].weight, 2**0.5)
        nn.init.zeros_(self.encoder[0].bias)
        for key, parameter in self.gru.named_parameters():
            if "weight" in key:
                # PyTorch stacks reset, update, and candidate gates along axis 0.
                for gate in parameter.chunk(3, dim=0):
                    nn.init.orthogonal_(gate)
            else:
                nn.init.zeros_(parameter)
        nn.init.orthogonal_(self.head.weight, .01)
        nn.init.zeros_(self.head.bias)

    def step(self, x, hidden):
        shape = x.shape[:-1]
        embedded = self.encoder(x).reshape(1, -1, self.hidden)
        output, next_hidden = self.gru(embedded, hidden.reshape(1, -1, self.hidden))
        return self.head(output).reshape(*shape, 4), next_hidden.reshape(*shape, self.hidden)

    def sequence(self, x, hidden, starts):
        """Backpropagate through contiguous sequence segments, cutting at episode resets."""
        embedded = self.encoder(x)
        boundaries = torch.nonzero(starts.any(dim=1)).flatten().tolist()
        cuts = sorted({0, *boundaries, len(x)})
        outputs = []
        for left, right in zip(cuts, cuts[1:]):
            hidden = hidden.masked_fill(starts[left, :, None], 0)
            output, next_hidden = self.gru(embedded[left:right], hidden.unsqueeze(0).contiguous())
            outputs.append(output)
            hidden = next_hidden.squeeze(0)
        return self.head(torch.cat(outputs))


class RecurrentPolicy(Policy):
    recurrent = True

    def __init__(self, actor):
        super().__init__(actor)
        self.hidden = None

    @torch.inference_mode()
    def reset(self, done=None):
        if done is None:
            self.hidden = None
        elif self.hidden is not None:
            self.hidden[torch.as_tensor(done, dtype=torch.bool)] = 0

    def scores(self, local, mask):
        if self.hidden is None:
            self.hidden = local.new_zeros((*local.shape[:-1], self.actor.hidden))
        scores, self.hidden = self.actor.step(local, self.hidden)
        return scores.masked_fill(~mask, -1e9)


def sequence_minibatches(actor, data, minibatch):
    length, lanes = data["action"].shape
    # Shuffle agent trajectories and preserve temporal order within each one.
    for indices in torch.randperm(lanes).split(max(1, minibatch // length)):
        batch = {k: v[:, indices] for k, v in data.items() if k != "h0"}
        scores = actor.sequence(batch["local"], data["h0"][indices], batch["starts"])
        yield scores.masked_fill(~batch["mask"], -1e9), batch
